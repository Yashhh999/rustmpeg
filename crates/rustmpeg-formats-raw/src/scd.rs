//! Square Enix SCD demuxer - port of `libavformat/scd.c` (`ff_scd_demuxer`,
//! FFmpeg release/9.1).
//!
//! Big-endian container:
//!
//! ```text
//! [0..8)    "SEDBSSCF" magic
//! [8..12)   version (only 3 is handled)
//! [12..14)  unknown (260 in Drakengard 3, 1024 in FFXIV)
//! [14..16)  header size
//! [16..20)  file size (ignored)
//! ...       header_size bytes total, then the offset header:
//!           u16 count0, u16 count1, u16 count2, u16 unk2,
//!           u32 off0, u32 off1, u32 off2, u32 unk3, u32 unk4
//! ```
//!
//! Each offset table is `count` big-endian u32 entries followed by padding
//! to a 512-entry boundary. Table 1 points at 32-byte track headers:
//!
//! ```text
//! u32 length, u32 channels, u32 sample_rate, u32 data_type,
//! u32 loop_start, u32 loop_end, u32 data_offset, u32 aux_count
//! ```
//!
//! Track data starts at `track_offset + 32 + data_offset`. Streams are not
//! interleaved, so packets are served round-robin. Demuxing is marked
//! experimental upstream: it only runs with `-strict -2` (or lower), which
//! the local port exposes as [`ScdDemuxer::with_strict`].
//!
//! There is no SCD muxer in FFmpeg 9.1, so fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.
//!
//! Limit: the MP3 track's `need_parsing = AVSTREAM_PARSE_FULL_RAW` has no
//! local `AVStream` field; the codec id and time base are still set exactly.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVPacket, AVRational, av_reduce};

use crate::avio_ext::avio_skip;
use crate::pcm::av_get_packet;

/// `AVERROR_EXPERIMENTAL` (libavutil/error.h; not re-exported by the root).
pub const AVERROR_EXPERIMENTAL: i32 = -0x2bb2_afa8;

/// `SCD_MAGIC`: `MKBETAG('S','E','D','B') << 32 | MKBETAG('S','S','C','F')`.
const SCD_MAGIC: u64 = 0x5345_4442_5353_4346;
const SCD_MIN_HEADER_SIZE: i64 = 20;
const SCD_OFFSET_HEADER_SIZE: usize = 28;
const SCD_TRACK_HEADER_SIZE: usize = 32;

const SCD_TRACK_ID_PCM: u32 = 0;
/// OGG Vorbis track id (codec id left NONE, like the C default arm).
#[allow(dead_code)]
const SCD_TRACK_ID_OGG: u32 = 6;
const SCD_TRACK_ID_MP3: u32 = 7;
/// MS ADPCM track id (codec id left NONE, like the C default arm).
#[allow(dead_code)]
const SCD_TRACK_ID_MS_ADPCM: u32 = 12;

/// `FF_COMPLIANCE_EXPERIMENTAL` boundary: with default compliance (0) the
/// demuxer refuses to run.
const STRICT_REFUSED: i32 = AVERROR_EXPERIMENTAL;

/// `ffio_read_size` (aviobuf.c): read exactly `buf.len()` bytes, else
/// `AVERROR_INVALIDDATA` (or the read error).
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => return Err(AVERROR_INVALIDDATA),
            Ok(n) => filled += n,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// `avpriv_set_pts_info`: reduce the rational, keep 0/1 when invalid.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `scd_probe`: 64-bit big-endian magic. The C probe buffer is zero-padded,
/// so short reads see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let mut magic = 0u64;
    for i in 0..8 {
        magic = (magic << 8) | u64::from(b(i));
    }
    if magic != SCD_MAGIC { 0 } else { 100 }
}

/// `SCDOffsetTable`.
#[derive(Debug, Default, Clone)]
struct ScdOffsetTable {
    count: u16,
    offset: u32,
    entries: Vec<u32>,
}

/// `SCDTrackHeader`.
#[derive(Debug, Default, Clone)]
struct ScdTrackHeader {
    length: u32,
    num_channels: u32,
    sample_rate: u32,
    data_type: u32,
    loop_start: u32,
    loop_end: u32,
    data_offset: u32,
    /// Parsed but only logged upstream; kept for header fidelity.
    #[allow(dead_code)]
    aux_count: u32,
    absolute_offset: u32,
    bytes_read: u32,
}

/// Square Enix SCD demuxer (`ff_scd_demuxer`).
#[derive(Debug, Default)]
pub struct ScdDemuxer {
    version: u32,
    header_size: u16,
    table0: ScdOffsetTable,
    table1: ScdOffsetTable,
    table2: ScdOffsetTable,
    tracks: Vec<ScdTrackHeader>,
    current_track: usize,
    /// Port stand-in for `s->strict_std_compliance <= FF_COMPLIANCE_EXPERIMENTAL`:
    /// `true` allows demuxing (upstream `-strict -2`).
    pub strict: bool,
}

impl ScdDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct with the experimental demuxing gate answered like
    /// `-strict -2` (`FF_COMPLIANCE_EXPERIMENTAL`).
    #[must_use]
    pub fn with_strict(strict: bool) -> Self {
        Self {
            strict,
            ..Self::default()
        }
    }

    /// `scd_read_table`.
    fn read_table(io: &mut dyn AvioRead, table: &mut ScdOffsetTable) -> Result<(), i32> {
        io.avio_seek(i64::from(table.offset), 0)?;

        // av_calloc(count, 4) then avio_read into it: a short read leaves the
        // calloc zeros in the tail, and only a negative result aborts.
        let mut raw = vec![0u8; table.count as usize * 4];
        let ret = io.avio_read(&mut raw);
        if let Err(e) = ret {
            return Err(e);
        }
        table.entries.clear();
        for chunk in raw.chunks_exact(4) {
            table
                .entries
                .push(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(())
    }

    /// `scd_read_offsets`.
    fn read_offsets(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = [0u8; SCD_OFFSET_HEADER_SIZE];
        ffio_read_size(io, &mut buf)?;

        self.table0.count = u16::from_be_bytes([buf[0], buf[1]]);
        self.table1.count = u16::from_be_bytes([buf[2], buf[3]]);
        self.table2.count = u16::from_be_bytes([buf[4], buf[5]]);
        self.table0.offset = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        self.table1.offset = u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]);
        self.table2.offset = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);

        let mut t0 = std::mem::take(&mut self.table0);
        let mut t1 = std::mem::take(&mut self.table1);
        let mut t2 = std::mem::take(&mut self.table2);
        let r = Self::read_table(io, &mut t0)
            .and_then(|()| Self::read_table(io, &mut t1))
            .and_then(|()| Self::read_table(io, &mut t2));
        self.table0 = t0;
        self.table1 = t1;
        self.table2 = t2;
        r
    }

    /// `scd_read_track`.
    fn read_track(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        index: usize,
    ) -> Result<(), i32> {
        if !self.strict {
            return Err(STRICT_REFUSED);
        }

        let hoffset = self.table1.entries[index];
        io.avio_seek(i64::from(hoffset), 0)?;

        let mut buf = [0u8; SCD_TRACK_HEADER_SIZE];
        ffio_read_size(io, &mut buf)?;

        let mut track = ScdTrackHeader {
            length: u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]),
            num_channels: u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]),
            sample_rate: u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]),
            data_type: u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]),
            loop_start: u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]),
            loop_end: u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]),
            data_offset: u32::from_be_bytes([buf[24], buf[25], buf[26], buf[27]]),
            aux_count: u32::from_be_bytes([buf[28], buf[29], buf[30], buf[31]]),
            ..ScdTrackHeader::default()
        };

        if track.num_channels == 0
            || track.num_channels > 8
            || track.sample_rate >= 192_000
            || track.loop_start > track.loop_end
        {
            return Err(AVERROR_INVALIDDATA);
        }

        track.absolute_offset = hoffset
            .wrapping_add(SCD_TRACK_HEADER_SIZE as u32)
            .wrapping_add(track.data_offset);
        track.bytes_read = 0;

        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.ch_layout.nb_channels = track.num_channels as i32;
        st.codecpar.sample_rate = track.sample_rate as i32;
        st.index = index as i32;
        st.start_time = 0;

        if track.data_type == SCD_TRACK_ID_MP3 {
            st.codecpar.sample_rate += 1;
        }

        st.time_base = set_pts_info(1, st.codecpar.sample_rate);

        st.metadata
            .push(("start".to_string(), track.absolute_offset.to_string()));
        st.metadata
            .push(("loop_start".to_string(), track.loop_start.to_string()));
        st.metadata
            .push(("loop_end".to_string(), track.loop_end.to_string()));

        match track.data_type {
            SCD_TRACK_ID_PCM => {
                st.codecpar.codec_id = AV_CODEC_ID_PCM_S16BE;
                st.codecpar.bits_per_coded_sample = 16;
                st.codecpar.block_align =
                    st.codecpar.bits_per_coded_sample * st.codecpar.ch_layout.nb_channels / 8;
            }
            SCD_TRACK_ID_MP3 => {
                st.codecpar.codec_id = AV_CODEC_ID_MP3;
            }
            // OGG (6), MS_ADPCM (12) and anything else: codec id stays NONE
            // (avpriv_request_sample only logs).
            _ => {
                st.codecpar.codec_id = AV_CODEC_ID_NONE;
            }
        }

        self.tracks.push(track);
        Ok(())
    }
}

impl InputFormat for ScdDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "scd"
    }

    fn long_name(&self) -> &'static str {
        "Square Enix SCD"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut buf = [0u8; SCD_MIN_HEADER_SIZE as usize];
        ffio_read_size(io, &mut buf)?;

        let magic = u64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        self.version = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
        self.header_size = u16::from_be_bytes([buf[14], buf[15]]);

        if magic != SCD_MAGIC {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.version != 3 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if self.header_size < SCD_MIN_HEADER_SIZE as u16 {
            return Err(AVERROR_INVALIDDATA);
        }

        avio_skip(io, i64::from(self.header_size) - SCD_MIN_HEADER_SIZE);

        self.read_offsets(io)?;

        for i in 0..self.table1.count as usize {
            self.read_track(ctx, io, i)?;
        }

        if self.table1.count == 0 {
            ctx.format_name = "scd".to_string();
            ctx.format_long_name = "Square Enix SCD".to_string();
            return Ok(());
        }

        io.avio_seek(i64::from(self.tracks[0].absolute_offset), 0)?;

        ctx.format_name = "scd".to_string();
        ctx.format_long_name = "Square Enix SCD".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let count = self.table1.count as usize;
        for _ in 0..count {
            self.current_track %= count;

            let track_index = self.current_track;
            let (trk_length, trk_bytes_read, trk_data_type, trk_absolute_offset) = {
                let trk = &self.tracks[track_index];
                (
                    trk.length,
                    trk.bytes_read,
                    trk.data_type,
                    trk.absolute_offset,
                )
            };
            let par = &ctx.streams[track_index].codecpar;

            if trk_bytes_read >= trk_length {
                continue;
            }

            io.avio_seek(
                i64::from(trk_absolute_offset) + i64::from(trk_bytes_read),
                0,
            )?;

            let size = match trk_data_type {
                SCD_TRACK_ID_PCM => par.block_align,
                _ => (trk_length - trk_bytes_read).min(4096) as i32,
            };

            let mut pkt = match av_get_packet(io, size) {
                Ok(pkt) => pkt,
                Err(e) if e == rustmpeg_util::AVERROR_EOF => {
                    self.tracks[track_index].length = trk_bytes_read;
                    continue;
                }
                Err(e) => return Err(e),
            };

            if trk_data_type == SCD_TRACK_ID_PCM {
                let div = par.ch_layout.nb_channels * 2;
                pkt.pts = i64::from(trk_bytes_read) / i64::from(div);
                pkt.duration = i64::from(size) / i64::from(div);
            }

            let ret = pkt.size() as u32;
            self.tracks[track_index].bytes_read += ret;
            pkt.flags &= !rustmpeg_util::pkt_flag::CORRUPT;
            pkt.stream_index = track_index as i32;
            pkt.time_base = ctx.streams[track_index].time_base;

            self.current_track += 1;
            return Ok(pkt);
        }

        Err(rustmpeg_util::AVERROR_EOF)
    }

    fn read_seek(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        if ts != 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        for trk in &mut self.tracks {
            trk.bytes_read = 0;
        }
        Ok(())
    }
}
