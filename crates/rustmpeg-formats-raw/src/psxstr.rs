//! Sony PlayStation STR demuxer - port of `libavformat/psxstr.c`
//! (`ff_str_demuxer`, FFmpeg release/9.1).
//!
//! STR files are concatenations of raw 2352-byte CD-XA sectors, optionally
//! preceded by a 0x2C-byte RIFF/CDXA header. Video sectors carry MDEC
//! frames split over `sector_count` sectors of 0x7E0 bytes each (frame
//! header at sector offset 0x38); audio sectors carry 2304 bytes of
//! ADPCM-XA. Up to 32 interleaved channels are tracked, each with its own
//! lazily created video/audio stream (`AVFMTCTX_NOHEADER`).
//!
//! No FFmpeg muxer writes this container in 9.1, so fixtures are crafted
//! from the C logic and checked against ffprobe 9.1.
//!
//! Documented limits: `AVFMTCTX_NOHEADER` and `AVFMT_NO_BYTE_SEEK` have no
//! local model; the ffprobe `codec_tag_string` for tag 0 is a probe-level
//! annotation. The per-channel temporary packets are owned Rust buffers
//! (`Option<TmpPacket>`), the equivalent of the C `AVPacket tmp_pkt` whose
//! `data`/`buf` are reset after a frame is handed off; truncating the
//! accumulated frame to `frame_size` is modelled by handing out
//! `AVPacket::new(&buf[..frame_size])`.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{av_reduce, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational};

use crate::avio_ext::EofTracked;

pub const RIFF_TAG: u32 = u32::from_le_bytes(*b"RIFF");
pub const CDXA_TAG: u32 = u32::from_le_bytes(*b"CDXA");

pub const RAW_CD_SECTOR_SIZE: usize = 2352;
pub const RAW_CD_SECTOR_DATA_SIZE: usize = 2304;
pub const VIDEO_DATA_CHUNK_SIZE: usize = 0x7E0;
pub const VIDEO_DATA_HEADER_SIZE: usize = 0x38;
pub const RIFF_HEADER_SIZE: usize = 0x2C;

pub const CDXA_TYPE_MASK: u8 = 0x0E;
pub const CDXA_TYPE_DATA: u8 = 0x08;
pub const CDXA_TYPE_AUDIO: u8 = 0x04;
pub const CDXA_TYPE_VIDEO: u8 = 0x02;

const SYNC_HEADER: [u8; 12] = [
    0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00,
];

/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

fn rl16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rl32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// `avpriv_set_pts_info(st, 64, num, den)`: the reduced time base, or the
/// stream default 0/1 when the reduction is not a valid rational.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// `str_probe`: CD-XA sync structure validation over whole sectors.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < RAW_CD_SECTOR_SIZE {
        return 0;
    }

    let mut sector = 0usize;
    if rl32(data, 0) == RIFF_TAG && rl32(data, 8) == CDXA_TAG {
        // RIFF header seen; skip 0x2C bytes
        sector += RIFF_HEADER_SIZE;
    }

    let mut aud = 0i32;
    let mut vid = 0i32;
    while data.len().saturating_sub(sector) >= RAW_CD_SECTOR_SIZE {
        let s = &data[sector..sector + RAW_CD_SECTOR_SIZE];
        // look for CD sync header (00, 0xFF x 10, 00)
        if s[..12] != SYNC_HEADER {
            return 0;
        }
        if s[0x11] >= 32 {
            return 0;
        }
        match s[0x12] & CDXA_TYPE_MASK {
            CDXA_TYPE_DATA | CDXA_TYPE_VIDEO => {
                let current_sector = i32::from(rl16(s, 0x1C));
                let sector_count = i32::from(rl16(s, 0x1E));
                let frame_size = rl32(s, 0x24) as i32;
                if !(frame_size >= 0
                    && current_sector < sector_count
                    && sector_count.wrapping_mul(VIDEO_DATA_CHUNK_SIZE as i32) >= frame_size)
                {
                    return 0;
                }
                vid += 1;
            }
            CDXA_TYPE_AUDIO => {
                if s[0x13] & 0x2A != 0 {
                    return 0;
                }
                aud += 1;
            }
            _ => {
                if s[0x12] & CDXA_TYPE_MASK != 0 {
                    return 0;
                }
            }
        }
        sector += RAW_CD_SECTOR_SIZE;
    }
    // MPEG files (like those ripped from VCDs) can also look like this; only
    // return half certainty.
    if vid + aud > 3 {
        AVPROBE_SCORE_EXTENSION
    } else if vid + aud != 0 {
        1
    } else {
        0
    }
}

/// Accumulated video frame (`AVPacket tmp_pkt` while it is being filled).
#[derive(Debug, Clone)]
pub struct TmpPacket {
    pub data: Vec<u8>,
    pub pos: i64,
    pub stream_index: i32,
}

/// `StrChannel`.
#[derive(Debug, Default)]
pub struct StrChannel {
    pub video_stream_index: i32,
    pub tmp_pkt: Option<TmpPacket>,
    pub audio_stream_index: i32,
}

/// `StrDemuxContext`.
#[derive(Debug)]
pub struct StrDemuxer {
    /// A STR file can contain up to 32 channels of data.
    channels: [StrChannel; 32],
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
}

impl Default for StrDemuxer {
    fn default() -> Self {
        Self {
            channels: std::array::from_fn(|_| StrChannel::default()),
            eof: false,
        }
    }
}

impl StrDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `ffio_read_size`: exactly `size` bytes or `AVERROR_INVALIDDATA`
/// (EOF included), propagating other errors.
fn read_exact(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    let size = buf.len();
    match io.avio_read(buf) {
        Ok(n) if n == size => Ok(()),
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) if e == AVERROR_EOF => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

impl InputFormat for StrDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "psxstr"
    }

    fn long_name(&self) -> &'static str {
        "Sony Playstation STR"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut sector = [0u8; RAW_CD_SECTOR_SIZE];
        read_exact(io, &mut sector[..RIFF_HEADER_SIZE])?;
        let start = if rl32(&sector, 0) == RIFF_TAG {
            RIFF_HEADER_SIZE
        } else {
            0
        };
        // avio_seek(pb, start, SEEK_SET) - return value ignored upstream.
        let _ = io.avio_seek(start as i64, 0);

        for ch in &mut self.channels {
            ch.video_stream_index = -1;
            ch.audio_stream_index = -1;
        }

        // s->ctx_flags |= AVFMTCTX_NOHEADER - not modelled locally.
        ctx.format_name = "psxstr".to_string();
        ctx.format_long_name = "Sony Playstation STR".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut pb = EofTracked::new(io, &mut self.eof);
        loop {
            let mut sector = [0u8; RAW_CD_SECTOR_SIZE];
            let read = match pb.avio_read(&mut sector) {
                // avio_read returns AVERROR_EOF at end of file; the local
                // MemoryIo returns a zero-length read.
                Ok(0) => AVERROR_EOF,
                Ok(n) => n as i32,
                Err(e) => e,
            };
            if read == AVERROR_EOF {
                return Err(AVERROR_EOF);
            }
            if read != RAW_CD_SECTOR_SIZE as i32 {
                return Err(if read < 0 { read } else { AVERROR_INVALIDDATA });
            }

            let channel = sector[0x11] as usize;
            if channel >= 32 {
                return Err(AVERROR_INVALIDDATA);
            }

            match sector[0x12] & CDXA_TYPE_MASK {
                CDXA_TYPE_DATA | CDXA_TYPE_VIDEO => {
                    let current_sector = i32::from(rl16(&sector, 0x1C));
                    let sector_count = i32::from(rl16(&sector, 0x1E));
                    let frame_size = rl32(&sector, 0x24) as i32;

                    if !(frame_size >= 0
                        && current_sector < sector_count
                        && sector_count.wrapping_mul(VIDEO_DATA_CHUNK_SIZE as i32) >= frame_size)
                    {
                        // av_log(AV_LOG_ERROR, "Invalid parameters ...")
                        // then break out of the switch and keep scanning.
                    } else {
                        if self.channels[channel].video_stream_index < 0 {
                            let st = ctx.new_stream();
                            st.time_base = set_pts_info(1, 15);
                            self.channels[channel].video_stream_index = st.index;
                            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                            st.codecpar.codec_id = AV_CODEC_ID_MDEC;
                            st.codecpar.codec_tag = 0; // no fourcc
                            st.codecpar.width = i32::from(rl16(&sector, 0x28));
                            st.codecpar.height = i32::from(rl16(&sector, 0x2A));
                        }

                        let want = (sector_count as usize)
                            .wrapping_mul(VIDEO_DATA_CHUNK_SIZE);
                        let mismatch = match &self.channels[channel].tmp_pkt {
                            Some(tmp) => tmp.data.len() != want,
                            None => true,
                        };
                        if mismatch {
                            // if (pkt->data) av_log(... "mismatching sector_count")
                            self.channels[channel].tmp_pkt = Some(TmpPacket {
                                data: vec![0u8; want],
                                pos: pb.avio_tell() - RAW_CD_SECTOR_SIZE as i64,
                                stream_index: self.channels[channel].video_stream_index,
                            });
                        }

                        if let Some(tmp) = &mut self.channels[channel].tmp_pkt {
                            let start = (current_sector as usize)
                                .wrapping_mul(VIDEO_DATA_CHUNK_SIZE);
                            let src = &sector[VIDEO_DATA_HEADER_SIZE
                                ..VIDEO_DATA_HEADER_SIZE + VIDEO_DATA_CHUNK_SIZE];
                            if start + VIDEO_DATA_CHUNK_SIZE <= tmp.data.len() {
                                tmp.data[start..start + VIDEO_DATA_CHUNK_SIZE]
                                    .copy_from_slice(src);
                            }

                            if current_sector == sector_count - 1 {
                                let mut pkt =
                                    AVPacket::new(&tmp.data[..frame_size as usize]);
                                pkt.pos = tmp.pos;
                                pkt.stream_index = tmp.stream_index;
                                self.channels[channel].tmp_pkt = None;
                                return Ok(pkt);
                            }
                        }
                    }
                }

                CDXA_TYPE_AUDIO => {
                    if self.channels[channel].audio_stream_index < 0 {
                        let fmt = sector[0x13];
                        let st = ctx.new_stream();
                        self.channels[channel].audio_stream_index = st.index;
                        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
                        st.codecpar.codec_id = AV_CODEC_ID_ADPCM_XA;
                        st.codecpar.codec_tag = 0; // no fourcc
                        // av_channel_layout_default(&ch_layout, (fmt & 1) + 1)
                        let nch = i32::from(fmt & 1) + 1;
                        st.codecpar.ch_layout = ChannelLayout::from_mask(if nch == 1 {
                            // AV_CH_LAYOUT_MONO = AV_CH_FRONT_CENTER
                            0x4
                        } else {
                            // AV_CH_LAYOUT_STEREO = FL | FR
                            0x3
                        });
                        st.codecpar.sample_rate = if fmt & 4 != 0 { 18900 } else { 37800 };
                        st.codecpar.block_align = 128;
                        let rate = st.codecpar.sample_rate;
                        st.time_base = set_pts_info(18 * 224 / nch, rate);
                        st.start_time = 0;
                    }
                    let mut pkt = AVPacket::new(&sector[24..24 + RAW_CD_SECTOR_DATA_SIZE]);
                    pkt.stream_index = self.channels[channel].audio_stream_index;
                    pkt.duration = 1;
                    return Ok(pkt);
                }
                // CD-ROM XA, May 1991, 4.3.2.3: also catches 0x80 (EOF bit)
                // because of CDXA_TYPE_MASK.
                0 => {}
                _ => {
                    // av_log(AV_LOG_WARNING, "Unknown sector type %02X")
                    // drop the sector and move on
                }
            }

            if pb.avio_eof() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // str_read_close: unref the per-channel temporary packets.
        for ch in &mut self.channels {
            ch.tmp_pkt = None;
        }
        Ok(())
    }
}
