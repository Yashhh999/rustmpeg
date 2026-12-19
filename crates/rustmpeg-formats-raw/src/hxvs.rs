//! HXVF/HXVS IP camera demuxer - port of `libavformat/hxvs.c`
//! (`ff_hxvs_demuxer`, FFmpeg release/9.1).
//!
//! File layout:
//!
//! ```text
//! u32le "HXVS" (H.264) or "HXVT" (H.265)
//! u32le width, u32le height, 4 bytes padding
//! repeated frames:
//!   u32le "HXVF" | "HXAF"
//!   u32le bytes
//!   u32le timestamp
//!   u32le flags                (video: 1 == keyframe)
//!   u8    data[bytes]          (audio: first 4 bytes are skipped)
//! optional trailing "HXFI" RAP index table (200016 bytes):
//!   u32le "HXFI", u32le bytes, u32le duration, u32le flags,
//!   25000 * (u32le offset, u32le time)
//! ```
//!
//! The index is only used by the C demuxer to fill the video stream duration
//! and start time; packets are read sequentially. There is no HXVS muxer in
//! FFmpeg 9.1, so fixtures are crafted from the format layout and checked
//! against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, pkt_flag};

use crate::avio_ext::{avio_rl32, avio_skip};
use crate::pcm::av_get_packet;

/// `MKTAG('H','X','V','S')` (little-endian fourcc).
const HXVS: u32 = u32::from_le_bytes(*b"HXVS");
/// `MKTAG('H','X','V','T')`.
const HXVT: u32 = u32::from_le_bytes(*b"HXVT");
/// `MKTAG('H','X','V','F')`.
const HXVF: u32 = u32::from_le_bytes(*b"HXVF");
/// `MKTAG('H','X','A','F')`.
const HXAF: u32 = u32::from_le_bytes(*b"HXAF");
/// `MKTAG('H','X','F','I')`.
const HXFI: u32 = u32::from_le_bytes(*b"HXFI");

/// `HXFI_TABLE_SIZE`.
const HXFI_TABLE_SIZE: i64 = 200_000;
/// `HXFI_TABLE_SIZE / 8`.
const HXFI_TABLE_COUNT: i32 = 25_000;

/// `hxvs_probe`, reading the zero-padded probe buffer like the C code does.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |i: usize| u32::from_le_bytes([b(i), b(i + 1), b(i + 2), b(i + 3)]);

    let mut flag: u32 = 0;
    let mut i: usize = 0;
    while i < data.len() {
        let tag = rl32(i);

        // first four bytes must begin with HXVS/HXVT
        if i == 0 {
            if tag != HXVS && tag != HXVT {
                return 0;
            }
            flag |= 1;
            i += 16;
            continue;
        }

        // Got RAP index at the end
        if tag == HXFI {
            if flag == 7 {
                return 100; // AVPROBE_SCORE_MAX
            }
            break;
        }

        i += 4;
        if tag == HXVF || tag == HXAF {
            let bytes = rl32(i);
            if 12u64 + u64::from(bytes) > (i32::MAX as u64).wrapping_sub(i as u64) {
                return 0;
            }
            i += 12 + bytes as usize;
            flag |= if tag == HXVF { 2 } else { 4 };
            continue;
        }

        return 0;
    }

    // Get audio and video
    if flag == 7 {
        return 50 + 10; // AVPROBE_SCORE_EXTENSION + 10
    }
    // Get video only
    if flag == 3 {
        return 50 + 2;
    }

    0
}

/// HXVS demuxer (`ff_hxvs_demuxer`).
#[derive(Debug, Default)]
pub struct HxvsDemuxer {
    video_index: i32,
    audio_index: i32,
}

impl HxvsDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `hxvs_create_video_stream`: the tag has already been consumed.
fn create_video_stream(ctx: &mut AVFormatContext, io: &mut dyn AvioRead, codec_id: i32) -> i32 {
    let index = ctx.streams.len() as i32;
    let st = ctx.new_stream();
    st.id = 0;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = codec_id;
    st.codecpar.width = avio_rl32(io) as i32;
    st.codecpar.height = avio_rl32(io) as i32;
    avpriv_set_pts_info(st, 32, 1, 1000);
    // ffstream(vt)->need_parsing = AVSTREAM_PARSE_FULL -- a demux-core concern.

    // skip padding
    avio_skip(io, 4);

    index
}

/// `hxvs_create_audio_stream`.
fn create_audio_stream(ctx: &mut AVFormatContext) -> i32 {
    let index = ctx.streams.len() as i32;
    let st = ctx.new_stream();
    st.id = 1;
    st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
    st.codecpar.codec_id = AV_CODEC_ID_PCM_ALAW;
    st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(0x4); // AV_CHANNEL_LAYOUT_MONO
    st.codecpar.sample_rate = 8000;
    avpriv_set_pts_info(st, 32, 1, 1000);
    index
}

/// `hxvs_build_index`: fills the video stream duration/start time from the
/// trailing RAP index. Index entries themselves have no Rust-side consumer
/// (the local `AVStream` has no index array), so only the observable stream
/// fields and the error checks are reproduced.
fn build_index(
    ctx: &mut AVFormatContext,
    io: &mut dyn AvioRead,
    video_index: i32,
) -> Result<(), i32> {
    let size = io.avio_size();
    if size < 0 {
        return Err(size as i32);
    }
    // Don't return error when HXFI is missing.
    let Ok(_pos) = io.avio_seek(size - (HXFI_TABLE_SIZE + 16), 0) else {
        return Ok(());
    };

    let tag = avio_rl32(io);
    if tag != HXFI {
        return Ok(());
    }
    avio_skip(io, 4);
    ctx.streams[video_index as usize].duration = i64::from(avio_rl32(io));
    avio_skip(io, 4);

    let mut prev_time: u32 = 0;
    for i in 0..HXFI_TABLE_COUNT {
        let offset = avio_rl32(io);
        // pts = first_frame_pts + time
        let time = avio_rl32(io);
        if offset == 0 {
            break;
        }

        if i == 0 {
            // Get first frame timestamp
            let save_pos = io.avio_tell();
            if let Err(e) = io.avio_seek(i64::from(offset), 0) {
                return Err(e);
            }
            let tag = avio_rl32(io);
            if tag != HXVF {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(io, 4);
            // save first frame timestamp to stream start_time
            let start_time = i64::from(avio_rl32(io));
            ctx.streams[video_index as usize].start_time = start_time;
            if let Err(e) = io.avio_seek(save_pos, 0) {
                return Err(e);
            }
        } else if time == prev_time {
            // hxvs put SPS, PPS and slice into separate entries with the same
            // timestamp. Only record the first entry.
            continue;
        }
        prev_time = time;
    }

    Ok(())
}

impl InputFormat for HxvsDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "hxvs"
    }

    fn long_name(&self) -> &'static str {
        "HXVF/HXVS IP camera format"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = avio_rl32(io);
        let codec_id = if tag == HXVS {
            AV_CODEC_ID_H264
        } else if tag == HXVT {
            AV_CODEC_ID_HEVC
        } else {
            return Err(AVERROR_INVALIDDATA);
        };

        self.video_index = create_video_stream(ctx, io, codec_id);
        self.audio_index = create_audio_stream(ctx);

        // pb->seekable & AVIO_SEEKABLE_NORMAL: the local AVIO sources are
        // seekable unless the underlying stream refuses the seek.
        let pos = io.avio_tell();
        build_index(ctx, io, self.video_index)?;
        // C: `pos = avio_seek(...); if (pos < 0) return ret;` where ret is the
        // (successful) build_index result -- restoring can only fail on a
        // non-seekable source.
        let _ = io.avio_seek(pos, 0);

        ctx.format_name = "hxvs".to_string();
        ctx.format_long_name = "HXVF/HXVS IP camera format".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let pos = io.avio_tell();
        let tag = avio_rl32(io);

        if io.avio_eof() || tag == HXFI {
            return Err(AVERROR_EOF);
        }

        if tag != HXVF && tag != HXAF {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut bytes = avio_rl32(io);
        if bytes < 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let timestamp = avio_rl32(io);
        let mut key_flag = 0;
        let index;
        if tag == HXVF {
            if avio_rl32(io) == 1 {
                key_flag = pkt_flag::KEY;
            }
            index = self.video_index;
        } else {
            avio_skip(io, 8);
            index = self.audio_index;
            bytes -= 4;
        }

        let mut pkt = av_get_packet(io, bytes as i32)?;
        pkt.pts = i64::from(timestamp);
        pkt.pos = pos;
        pkt.stream_index = index;
        pkt.flags |= key_flag;

        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> Vec<u8> {
        let mut d = b"HXVS".to_vec();
        d.extend_from_slice(&320u32.to_le_bytes());
        d.extend_from_slice(&240u32.to_le_bytes());
        d.extend_from_slice(&[0u8; 4]);
        d
    }

    fn frame(tag: &[u8; 4], ts: u32, flags: u32, payload: &[u8]) -> Vec<u8> {
        let mut d = tag.to_vec();
        d.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        d.extend_from_slice(&ts.to_le_bytes());
        d.extend_from_slice(&flags.to_le_bytes());
        d.extend_from_slice(payload);
        d
    }

    #[test]
    fn probe_scores() {
        // Header alone: only the magic bit is set.
        assert_eq!(probe_bytes(&header()), 0);

        let mut d = header();
        d.extend(frame(b"HXVF", 1, 1, &[1, 2, 3, 4]));
        assert_eq!(probe_bytes(&d), 52); // AVPROBE_SCORE_EXTENSION + 2

        d.extend(frame(b"HXAF", 2, 0, &[5, 6, 7, 8, 9]));
        assert_eq!(probe_bytes(&d), 60); // AVPROBE_SCORE_EXTENSION + 10

        d.extend_from_slice(b"HXFI");
        assert_eq!(probe_bytes(&d), 100);
    }

    #[test]
    fn probe_rejects_garbage() {
        let mut d = header();
        d.extend_from_slice(b"JUNK");
        assert_eq!(probe_bytes(&d), 0);

        assert_eq!(probe_bytes(b"HXVT"), 0); // no frames after the magic

        let mut d = b"HXVT".to_vec();
        d.extend_from_slice(&[0u8; 12]);
        d.extend(frame(b"HXVF", 0, 0, &[0; 3]));
        assert_eq!(probe_bytes(&d), 52);
    }
}
