//! AAX demuxer — literal port of `libavformat/aaxdec.c` (FFmpeg release/9.1).
//!
//! CRI AAX is a table-driven container around CRI ADX audio:
//!
//! ```text
//! 0x00 u32be '@UTF' magic
//! 0x04 u32be table_size - 8
//! 0x08 u16be version (probe rejects > 1)
//! 0x0A u16be rows_offset - 8
//! 0x0C u32be strings_offset - 8
//! 0x10 u32be data_offset - 8
//! 0x14 u32be name_offset (codec name offset inside the string table)
//! 0x18 u16be columns
//! 0x1A u16be row_width
//! 0x1C u32be nb_segments
//! 0x20 schema: per column { u8 info = (flag << 4) | type, u32be name_offset }
//!      followed by the value bytes of DEFAULT columns
//! rows:    nb_segments rows of row_width bytes (ROW columns)
//! strings: strings_size = data_offset - strings_offset bytes
//! data:    segment payloads (ADX header + ADPCM blocks)
//! ```
//!
//! The demuxer scans the schema for a column named `"data"` of type VLDATA
//! (0x0b) flagged ROW (0x4) or DEFAULT (0x2); each row/value holds a
//! big-endian `(start, size)` pair relative to the data region. Segments
//! must be non-empty and non-overlapping (each against its predecessor).
//! The codec name (string table + `name_offset`) must be `"AAX"`; the
//! payload is ADPCM ADX, so every segment starts with an ADX header
//! (`0x8000` magic, channel count at byte 7, sample rate at bytes 8..12)
//! which becomes the stream extradata.
//!
//! Packets are `18 * channels` bytes. `get_pts` sums the whole previous
//! segments' `(end - start) / size` plus the offset inside the current
//! segment, so timestamps count packets. When a read crosses into the next
//! segment, the new segment's ADX header is attached to the first packet as
//! `AV_PKT_DATA_NEW_EXTRADATA` side data. The trailing `(end - start) % size`
//! bytes of each segment are never emitted.
//!
//! Upstream quirks reproduced:
//! * `version` is checked only by the probe, never by `read_header` (a
//!   version-2 file still demuxes when the format is forced by extension).
//! * `avio_feof` is checked before the segment walk; the walk itself returns
//!   `AVERROR_EOF` when the last segment is exhausted.
//! * `aax_read_packet` returns the positive packet size (or 0 when side data
//!   was added) on success; the local `InputFormat` trait models success as
//!   `Ok(pkt)`.
//! * `avpriv_set_pts_info(st, 64, 32, sample_rate)` → time base
//!   `32 / sample_rate` reduced by `av_reduce`, and `st->pts_wrap_bits = 64`.
//! * The segment-overlap test only compares against the previous segment
//!   (`r > 0`), exactly like the C loop.
//!
//! Not modelled (no local analogue): `AVFMT_GENERIC_INDEX`,
//! `FF_INFMT_FLAG_INIT_CLEANUP`, the `extensions = "aax"` hint and
//! `aax_read_close` (the three arrays are Rust `Vec`s dropped with the
//! demuxer). ENOMEM paths are unreachable (Rust allocation is infallible);
//! the `AV_INPUT_BUFFER_PADDING_SIZE` tail of the extradata buffers is not
//! stored (readers zero-fill past the end, see `rustmpeg-util` `codec_par`).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_ADX};
use rustmpeg_codec_core::packet::av_packet_add_side_data;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, AV_PKT_DATA_NEW_EXTRADATA, av_reduce,
};

use crate::avio_ext::{avio_r8, avio_rb16, avio_rb32, avio_skip};
use crate::pcm::av_get_packet;

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `MKBETAG('@','U','T','F')` — the big-endian AAX magic.
const MKBETAG_UTF: u32 = 0x4055_5446;
/// `COLUMN_FLAG_NAME` (aaxdec.c).
const COLUMN_FLAG_NAME: u8 = 0x1;
/// `COLUMN_FLAG_DEFAULT` (aaxdec.c).
const COLUMN_FLAG_DEFAULT: u8 = 0x2;
/// `COLUMN_FLAG_ROW` (aaxdec.c).
const COLUMN_FLAG_ROW: u8 = 0x4;
/// `COLUMN_TYPE_VLDATA` (aaxdec.c).
const COLUMN_TYPE_VLDATA: u8 = 0x0b;
/// `schema_offset` (aaxdec.c): the schema starts right after the 32-byte
/// fixed header.
const SCHEMA_OFFSET: i64 = 0x20;
/// ADX block size: one packet is `18 * channels` bytes (aaxdec.c).
const ADX_BLOCK_SIZE: i32 = 18;

/// `AAXColumn` (aaxdec.c).
#[derive(Debug, Clone, Copy, Default)]
pub struct AaxColumn {
    /// `flag` — high nibble of the schema info byte (`COLUMN_FLAG_*`).
    pub flag: u8,
    /// `type` — low nibble of the schema info byte (`COLUMN_TYPE_*`).
    pub type_: u8,
    /// `name` — offset into the string table when `COLUMN_FLAG_NAME` is set.
    /// C keeps a `const char *` into `string_table`; the table is only filled
    /// after the schema is parsed, so the offset is stored instead.
    pub name: Option<u32>,
    /// `offset` — row-relative (`COLUMN_FLAG_ROW`) or schema-relative
    /// (`COLUMN_FLAG_DEFAULT`) value offset.
    pub offset: u32,
    /// `size` — value size in bytes.
    pub size: i32,
}

/// `AAXSegment` (aaxdec.c).
#[derive(Debug, Clone, Copy, Default)]
pub struct AaxSegment {
    /// `start` — absolute file offset of the segment payload.
    pub start: i64,
    /// `end` — absolute file offset just past the segment payload.
    pub end: i64,
}

/// `AAXContext` + `ff_aax_demuxer` (aaxdec.c).
#[derive(Debug, Default)]
pub struct AaxDemuxer {
    table_size: i64,
    version: u16,
    rows_offset: i64,
    strings_offset: i64,
    data_offset: i64,
    name_offset: i64,
    columns: u16,
    row_width: u16,
    nb_segments: u32,
    schema_offset: i64,
    strings_size: i64,
    string_table: Vec<u8>,
    current_segment: u32,
    xcolumns: Vec<AaxColumn>,
    segments: Vec<AaxSegment>,
}

impl AaxDemuxer {
    /// `avformat_alloc_context` + zeroed `priv_data`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// NUL-terminated string at `off` inside `string_table`. Every stored
    /// offset is `< strings_size` and the table carries one trailing NUL
    /// byte (`av_calloc(strings_size + 1)`), so the terminator always exists.
    #[must_use]
    fn string_at(&self, off: u32) -> &[u8] {
        let start = off as usize;
        let end = self.string_table[start..]
            .iter()
            .position(|&b| b == 0)
            .map_or(self.string_table.len(), |p| start + p);
        &self.string_table[start..end]
    }

    /// `get_pts` (aaxdec.c): packet-index timestamp of `pos`.
    #[allow(clippy::needless_range_loop)] // literal port: the C loop indexes segments by integer
    fn get_pts(&self, pos: i64, size: i32) -> i64 {
        let mut pts: i64 = 0;
        for seg in 0..self.current_segment as usize {
            pts += (self.segments[seg].end - self.segments[seg].start) / i64::from(size);
        }
        pts += (pos - self.segments[self.current_segment as usize].start) / i64::from(size);
        pts
    }
}

/// The `value_size` switch of `aax_read_header` (aaxdec.c). `None` is the
/// C `default:` case (`AVERROR_INVALIDDATA`): UINT64/SINT64/DOUBLE and the
/// undefined types 0x0d..=0x0f are rejected.
#[must_use]
fn column_value_size(typ: u8) -> Option<i32> {
    match typ {
        0x00 | 0x01 => Some(0x01),               // UINT8 / SINT8
        0x02 | 0x03 => Some(0x02),               // UINT16 / SINT16
        0x04 | 0x05 | 0x08 | 0x0a => Some(0x04), // UINT32 / SINT32 / FLOAT / STRING
        0x0b => Some(0x08),                      // VLDATA
        0x0c => Some(0x10),                      // UINT128 (GUIDs)
        _ => None,
    }
}

/// `ffio_read_size` (aviobuf.c): fill the buffer or fail.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match io.avio_read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e != AVERROR_EOF => return Err(e),
            Err(_) => break,
        }
    }
    if filled == buf.len() {
        Ok(())
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

/// `ff_get_extradata` (demux_utils.c): read exactly `size` bytes. C allocates
/// `size + AV_INPUT_BUFFER_PADDING_SIZE` and zero-fills the tail; the Rust
/// `Vec<u8>` stores the logical `size` bytes.
#[allow(clippy::cast_sign_loss)] // size is checked >= 0 above
fn get_extradata(io: &mut dyn AvioRead, size: i32) -> Result<Vec<u8>, i32> {
    if size < 0 {
        return Err(-22); // AVERROR(EINVAL)
    }
    let mut extradata = vec![0u8; size as usize];
    ffio_read_size(io, &mut extradata)?;
    Ok(extradata)
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, pts_num, pts_den)` (avformat.c):
/// the reduced time base and wrap bits are installed whenever the reduced
/// num/den are positive; `av_reduce`'s exactness flag only gates a debug log
/// upstream (C rejects with `new_tb.num <= 0 || new_tb.den <= 0`).
fn set_pts_info(st: &mut AVStream, pts_wrap_bits: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = pts_wrap_bits;
    }
}

/// `aax_probe`.
///
/// The C probe buffer is zero-padded (`AVPROBE_PADDING_SIZE`), so reads past
/// `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rb16 = |off: usize| (u32::from(b(off)) << 8) | u32::from(b(off + 1));
    let rb32 = |off: usize| {
        (u32::from(b(off)) << 24)
            | (u32::from(b(off + 1)) << 16)
            | (u32::from(b(off + 2)) << 8)
            | u32::from(b(off + 3))
    };

    if rb32(0) != MKBETAG_UTF {
        return 0;
    }
    if rb32(4) == 0 {
        return 0;
    }
    if rb16(8) > 1 {
        return 0;
    }
    if rb32(28) < 1 {
        return 0;
    }

    AVPROBE_SCORE_MAX
}

impl InputFormat for AaxDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "aax"
    }

    fn long_name(&self) -> &'static str {
        "CRI AAX"
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap, clippy::too_many_lines)] // C integer conversions and the long header parser are part of the bit-exact port
    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // avio_skip(pb, 4)
        avio_skip(io, 4);
        self.table_size = i64::from(avio_rb32(io)) + 8;
        self.version = avio_rb16(io) as u16;
        self.rows_offset = i64::from(avio_rb16(io)) + 8;
        self.strings_offset = i64::from(avio_rb32(io)) + 8;
        self.data_offset = i64::from(avio_rb32(io)) + 8;
        self.name_offset = i64::from(avio_rb32(io));
        self.columns = avio_rb16(io) as u16;
        self.row_width = avio_rb16(io) as u16;
        self.nb_segments = avio_rb32(io);

        if self.nb_segments < 1 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.schema_offset = SCHEMA_OFFSET;
        self.strings_size = self.data_offset - self.strings_offset;

        if self.rows_offset > self.table_size
            || self.strings_offset > self.table_size
            || self.data_offset > self.table_size
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.strings_size <= 0
            || self.name_offset >= self.strings_size
            || self.strings_size > i64::from(u16::MAX)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.columns == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.segments = vec![AaxSegment::default(); self.nb_segments as usize];
        self.xcolumns = vec![AaxColumn::default(); self.columns as usize];
        self.string_table = vec![0u8; self.strings_size as usize + 1];

        let mut column_offset: i64 = 0;
        for c in 0..self.columns as usize {
            let info = avio_r8(io) as u8;
            let offset = avio_rb32(io);

            if i64::from(offset) >= self.strings_size {
                return Err(AVERROR_INVALIDDATA);
            }

            let flag = info >> 4;
            let typ = info & 0x0F;
            let value_size = column_value_size(typ).ok_or(AVERROR_INVALIDDATA)?;

            let col = &mut self.xcolumns[c];
            col.flag = flag;
            col.type_ = typ;
            col.size = value_size;

            if flag & COLUMN_FLAG_NAME != 0 {
                col.name = Some(offset);
            }

            if flag & COLUMN_FLAG_DEFAULT != 0 {
                /* data is found relative to columns start */
                col.offset = (io.avio_tell() - self.schema_offset) as u32;
                avio_skip(io, i64::from(value_size));
            }

            if flag & COLUMN_FLAG_ROW != 0 {
                /* data is found relative to row start */
                col.offset = column_offset as u32;
                column_offset += i64::from(value_size);
            }
        }

        // ret = ret64 = avio_seek(pb, a->strings_offset, SEEK_SET);
        io.avio_seek(self.strings_offset, 0)?;
        // ret = ffio_read_size(pb, a->string_table, a->strings_size);
        ffio_read_size(io, &mut self.string_table)?;

        for c in 0..self.columns as usize {
            let (typ, flag, col_offset, is_data) = {
                let col = &self.xcolumns[c];
                let is_data = col
                    .name
                    .is_some_and(|off| self.string_at(off) == &b"data"[..]);
                (col.type_, col.flag, i64::from(col.offset), is_data)
            };
            if !is_data {
                continue;
            }

            for r in 0..self.nb_segments as usize {
                let data_offset = if flag & COLUMN_FLAG_DEFAULT != 0 {
                    self.schema_offset + col_offset
                } else if flag & COLUMN_FLAG_ROW != 0 {
                    self.rows_offset + r as i64 * i64::from(self.row_width) + col_offset
                } else {
                    return Err(AVERROR_INVALIDDATA);
                };

                io.avio_seek(data_offset, 0)?;

                if typ == COLUMN_TYPE_VLDATA {
                    let start = i64::from(avio_rb32(io));
                    let size = i64::from(avio_rb32(io));
                    if size == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.segments[r].start = start + self.data_offset;
                    self.segments[r].end = self.segments[r].start + size;
                    if r > 0
                        && self.segments[r].start < self.segments[r - 1].end
                        && self.segments[r].end > self.segments[r - 1].start
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        if self.segments[0].end == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.new_stream();
        let st = ctx.streams.last_mut().unwrap();
        st.start_time = 0;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        let codec = self.string_at(self.name_offset as u32);
        if codec != &b"AAX"[..] {
            return Err(AVERROR_INVALIDDATA);
        }
        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_ADX;
        // ret64 = avio_seek(pb, a->segments[0].start, SEEK_SET);
        // if (ret64 < 0 || avio_rb16(pb) != 0x8000) return AVERROR_INVALIDDATA;
        if io.avio_seek(self.segments[0].start, 0).is_err() || avio_rb16(io) != 0x8000 {
            return Err(AVERROR_INVALIDDATA);
        }
        let extradata_size = avio_rb16(io) as i32 + 4;
        if extradata_size < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = io.avio_seek(-4, 1);
        let extradata = get_extradata(io, extradata_size)?;
        let channels = i32::from(extradata[7]);
        let sample_rate = i32::from_be_bytes([
            extradata[8],
            extradata[9],
            extradata[10],
            extradata[11],
        ]);
        if channels == 0 || sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        st.codecpar.extradata = extradata;
        st.codecpar.ch_layout.nb_channels = channels;
        st.codecpar.sample_rate = sample_rate;
        set_pts_info(st, 64, 32, sample_rate as u32);

        ctx.format_name = "aax".to_string();
        ctx.format_long_name = "CRI AAX".to_string();
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)] // C integer conversions are part of the bit-exact port
    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let codec_id = ctx.streams[0].codecpar.codec_id;
        let channels = ctx.streams[0].codecpar.ch_layout.nb_channels;
        let size = ADX_BLOCK_SIZE * channels;
        if size <= 0 {
            // Upstream would divide by zero in get_pts; reject instead.
            // Unreachable after a successful read_header (channels >= 1).
            return Err(AVERROR_INVALIDDATA);
        }
        let mut extradata: Option<Vec<u8>> = None;
        let mut skip: i64 = 0;

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        let pos = io.avio_tell();

        for seg in 0..self.nb_segments as usize {
            let start = self.segments[seg].start;
            let end = self.segments[seg].end;

            if pos >= start && pos <= end {
                self.current_segment = seg as u32;
                if codec_id == AV_CODEC_ID_ADPCM_ADX {
                    skip = (end - start) - ((end - start) / i64::from(size)) * i64::from(size);
                }
                break;
            }
        }

        if pos >= self.segments[self.current_segment as usize].end - skip {
            if self.current_segment + 1 == self.nb_segments {
                return Err(AVERROR_EOF);
            }
            self.current_segment += 1;
            // avio_seek(pb, a->segments[a->current_segment].start, SEEK_SET);
            // (the return value is ignored upstream)
            let _ = io.avio_seek(self.segments[self.current_segment as usize].start, 0);

            if codec_id == AV_CODEC_ID_ADPCM_ADX {
                if avio_rb16(io) != 0x8000 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let extradata_size = avio_rb16(io) as i32 + 4;
                let _ = io.avio_seek(-4, 1);
                if extradata_size < 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                // av_malloc(extradata_size + AV_INPUT_BUFFER_PADDING_SIZE) +
                // memset padding: the Vec holds the logical extradata_size
                // bytes (see the module-level documented limits).
                let mut ext = vec![0u8; extradata_size as usize];
                ffio_read_size(io, &mut ext)?;
                extradata = Some(ext);
            }
        }

        let mut pkt = av_get_packet(io, size)?;
        if pkt.size() != size as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt.duration = 1;
        pkt.stream_index = 0;
        pkt.pts = self.get_pts(pkt.pos, size);

        if let Some(ext) = extradata {
            let ret = av_packet_add_side_data(&mut pkt, AV_PKT_DATA_NEW_EXTRADATA, ext);
            if ret < 0 {
                return Err(ret);
            }
        }

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::AVFormatContext;

    fn be16(v: u16) -> [u8; 2] {
        v.to_be_bytes()
    }

    fn be32(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    /// Minimal ADX header: `0x8000`, size field 18 (extradata 22 bytes),
    /// format 3, block 18, sample 4, channels, rate, "(c)CRI".
    fn adx_header(channels: u8, rate: u32) -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(&be16(0x8000));
        h.extend_from_slice(&be16(18));
        h.extend_from_slice(&[3, 18, 4, channels]);
        h.extend_from_slice(&be32(rate));
        h.extend_from_slice(&[0, 0, 0, 0]);
        h.extend_from_slice(b"(c)CRI");
        h
    }

    /// One-segment mono AAX: a single NAME|ROW VLDATA "data" column, one
    /// row, strings `"data\0AAX\0"`.
    #[allow(clippy::cast_possible_truncation)] // usize -> u32 header fields
    fn build_mono_1seg(payload: &[u8]) -> Vec<u8> {
        let mut seg = adx_header(1, 44100);
        seg.extend_from_slice(payload);
        let strings = b"data\0AAX\0";
        let schema: [u8; 5] = [0x5b, 0, 0, 0, 0];
        let mut row = [0u8; 8];
        row[4..].copy_from_slice(&(seg.len() as u32).to_be_bytes());
        let rows_off = 0x20 + schema.len();
        let strings_off = rows_off + row.len();
        let data_off = strings_off + strings.len();
        let total = data_off + seg.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"@UTF");
        out.extend_from_slice(&(total as u32 - 8).to_be_bytes());
        out.extend_from_slice(&be16(0));
        out.extend_from_slice(&be16(rows_off as u16 - 8));
        out.extend_from_slice(&be32(strings_off as u32 - 8));
        out.extend_from_slice(&be32(data_off as u32 - 8));
        out.extend_from_slice(&be32(5)); // name_offset of "AAX"
        out.extend_from_slice(&be16(1)); // columns
        out.extend_from_slice(&be16(8)); // row_width
        out.extend_from_slice(&be32(1)); // nb_segments
        out.extend_from_slice(&schema);
        out.extend_from_slice(&row);
        out.extend_from_slice(strings);
        out.extend_from_slice(&seg);
        out
    }

    #[test]
    fn probe_edges() {
        let mut ok = vec![0u8; 64];
        ok[0..4].copy_from_slice(b"@UTF");
        ok[4..8].copy_from_slice(&1u32.to_be_bytes());
        ok[8..10].copy_from_slice(&0u16.to_be_bytes());
        ok[28..32].copy_from_slice(&1u32.to_be_bytes());
        assert_eq!(probe_bytes(&ok), AVPROBE_SCORE_MAX);

        let mut bad = ok.clone();
        bad[0] = b'X';
        assert_eq!(probe_bytes(&bad), 0);
        let mut bad = ok.clone();
        bad[4..8].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(probe_bytes(&bad), 0);
        let mut bad = ok.clone();
        bad[8..10].copy_from_slice(&2u16.to_be_bytes());
        assert_eq!(probe_bytes(&bad), 0);
        let mut bad = ok.clone();
        bad[28..32].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(probe_bytes(&bad), 0);

        // Reads past the end see the zero padding of AVProbeData.
        assert_eq!(probe_bytes(&[]), 0);
        assert_eq!(probe_bytes(b"@UTF"), 0);
        assert_eq!(probe_bytes(&ok[..8]), 0);
        assert_eq!(probe_bytes(&ok[..10]), 0);
        assert_eq!(probe_bytes(&ok[..28]), 0);
        assert_eq!(probe_bytes(&ok[..32]), AVPROBE_SCORE_MAX);
    }

    #[test]
    fn column_value_sizes() {
        assert_eq!(column_value_size(0x00), Some(1));
        assert_eq!(column_value_size(0x01), Some(1));
        assert_eq!(column_value_size(0x02), Some(2));
        assert_eq!(column_value_size(0x03), Some(2));
        assert_eq!(column_value_size(0x04), Some(4));
        assert_eq!(column_value_size(0x05), Some(4));
        assert_eq!(column_value_size(0x06), None); // UINT64
        assert_eq!(column_value_size(0x07), None); // SINT64
        assert_eq!(column_value_size(0x08), Some(4)); // FLOAT
        assert_eq!(column_value_size(0x09), None); // DOUBLE
        assert_eq!(column_value_size(0x0a), Some(4)); // STRING
        assert_eq!(column_value_size(0x0b), Some(8)); // VLDATA
        assert_eq!(column_value_size(0x0c), Some(16)); // UINT128
        assert_eq!(column_value_size(0x0d), None);
        assert_eq!(column_value_size(0x0f), None);
    }

    #[test]
    fn get_pts_math() {
        let mut d = AaxDemuxer {
            segments: vec![
                AaxSegment { start: 100, end: 172 }, // 72 bytes -> 4 packets of 18
                AaxSegment { start: 200, end: 290 }, // 90 bytes -> 5 packets
            ],
            ..Default::default()
        };
        assert_eq!(d.get_pts(100, 18), 0);
        assert_eq!(d.get_pts(118, 18), 1);
        assert_eq!(d.get_pts(172, 18), 4);
        d.current_segment = 1;
        assert_eq!(d.get_pts(200, 18), 4);
        assert_eq!(d.get_pts(218, 18), 5);
        assert_eq!(d.get_pts(290, 18), 9);
    }

    #[test]
    fn smoke_demux() {
        let payload: Vec<u8> = (0..36u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        let data = build_mono_1seg(&payload);
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);

        let mut demux = AaxDemuxer::new();
        let mut ctx = AVFormatContext::new("aax");
        let mut io = MemoryIo::from_slice(&data);
        demux
            .read_header(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_header: {e}"));

        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_ADPCM_ADX);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        assert_eq!(st.time_base, AVRational::new(8, 11025));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.start_time, 0);
        assert_eq!(st.codecpar.extradata.len(), 22);
        assert_eq!(&st.codecpar.extradata[..2], &be16(0x8000));
        assert_eq!(ctx.format_name, "aax");
        assert_eq!(ctx.format_long_name, "CRI AAX");

        // 22-byte ADX header + 36 payload = 58-byte segment; packet size 18.
        // skip = 58 % 18 = 4; the header consumes 22 bytes, so two packets
        // (pts 1, 2) are emitted before the trailing 4 bytes are dropped.
        let p1 = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_packet 1: {e}"));
        assert_eq!(p1.pts, 1);
        assert_eq!(p1.size(), 18);
        assert_eq!(p1.duration, 1);
        assert_eq!(p1.stream_index, 0);
        assert_eq!(p1.pos, 76);
        let p2 = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("read_packet 2: {e}"));
        assert_eq!(p2.pts, 2);
        assert_eq!(p2.size(), 18);
        assert!(matches!(
            demux.read_packet(&mut ctx, &mut io),
            Err(AVERROR_EOF)
        ));
    }

    #[test]
    fn header_errors() {
        // nb_segments = 0 -> probe 0 and read_header INVALIDDATA.
        let mut data = build_mono_1seg(&[0u8; 36]);
        data[28..32].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(probe_bytes(&data), 0);
        let mut demux = AaxDemuxer::new();
        let mut ctx = AVFormatContext::new("aax");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );

        // columns = 0 -> INVALIDDATA (probe still 100).
        let mut data = build_mono_1seg(&[0u8; 36]);
        data[24..26].copy_from_slice(&0u16.to_be_bytes());
        assert_eq!(probe_bytes(&data), AVPROBE_SCORE_MAX);
        let mut demux = AaxDemuxer::new();
        let mut ctx = AVFormatContext::new("aax");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );

        // codec name != "AAX" -> INVALIDDATA after the stream is created.
        let mut data = build_mono_1seg(&[0u8; 36]);
        // strings live at 0x20 + schema(5) + row(8); "AAX" is at offset 5.
        let str_start = 0x20 + 5 + 8;
        data[str_start + 5] = b'H';
        let mut demux = AaxDemuxer::new();
        let mut ctx = AVFormatContext::new("aax");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io),
            Err(AVERROR_INVALIDDATA)
        );
        assert_eq!(ctx.streams.len(), 1);
    }
}
