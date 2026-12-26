//! CCTV DAT demuxer - port of `libavformat/luodatdec.c` (`ff_luodat_demuxer`,
//! `FFmpeg` release/9.1), the "Video CCTV DAT" format (extension `dat`,
//! `AVFMT_GENERIC_INDEX`).
//!
//! The file starts with 8 KiB of opaque data; the first packet header sits at
//! `0x2000` and each following header directly follows the previous payload:
//!
//! ```text
//! [0..4)     "liu " (big-endian tag)
//! [4..8)     stream id (little-endian)
//! [8..12)    width
//! [12..16)   height
//! [16..20)   fps (stream time base 1/fps)
//! [20..36)   skipped
//! [36..40)   key flag (1 = key)
//! [40..44)   skipped
//! [44..48)   index
//! [48..52)   skipped
//! [52..60)   pts (64-bit little-endian)
//! [60..64)   packet size
//! [64..128)  skipped
//! [128..)    payload
//! ```
//!
//! `AVFMTCTX_NOHEADER`: streams are created from the first packet carrying a
//! new stream id (video, H.264, with the size and time base from that
//! packet). The probe also wants `"luo "` at the file start, `" oulliu "` at
//! `0x1ffc`, a non-zero stream id at `0x2004` and `" uil"` at `0x207c`.
//!
//! Two upstream details are easy to get wrong:
//!
//! * `avpriv_set_pts_info(st, 64, 1, fps)` only stores the reduced time base
//!   and the 64-bit wrap when the reduction is a valid rational. For
//!   `fps == 0` the reduction is `1/0`, so C logs "Ignoring attempt to set
//!   invalid timebase" and returns early: the stream keeps its `0/1` time
//!   base and 33-bit wrap default.
//! * C's `av_get_packet()` returns `0` (an empty, unref'd packet) when
//!   `avio_read()` immediately hits EOF, not `AVERROR_EOF`; the demuxer then
//!   still fills `pos`/`pts`/`stream_index`/`KEY` and returns success. The
//!   local `crate::pcm::av_get_packet` reports that case as
//!   `Err(AVERROR_EOF)`, so `read_packet` maps it back to the empty packet.
//!
//! There is no luodat muxer in `FFmpeg` 9.1: fixtures are crafted from the
//! header logic and checked against ffprobe 9.1.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, AVRational, av_reduce, pkt_flag};

use crate::avio_ext::{avio_rb32, avio_rl32, avio_rl64, avio_skip, EofTracked};
use crate::pcm::av_get_packet;

/// `MKBETAG('l','i','u',' ')`.
const LIU_TAG: u32 = u32::from_be_bytes(*b"liu ");

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;

/// `dat_probe`.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 0x2080 {
        return 0;
    }
    let at = |off: usize, magic: &[u8]| data[off..].starts_with(magic);
    if !at(0, b"luo ") {
        return 0;
    }
    if !at(0x1ffc, b" oulliu ") {
        return 0;
    }
    // AV_RL32(p->buf + 0x2004)
    let stream_id = u32::from_le_bytes(data[0x2004..0x2008].try_into().unwrap());
    if stream_id == 0 {
        return 0;
    }
    if !at(0x207c, b" uil") {
        return 0;
    }
    AVPROBE_SCORE_MAX
}

/// `avpriv_set_pts_info(st, 64, 1, fps)` (libavformat/avformat.c).
///
/// The reduced time base and the 64-bit wrap are only stored when the
/// reduction is a valid rational; an invalid one (e.g. `fps == 0`, which
/// reduces to `1/0`) makes the C function log and return early, leaving the
/// stream at its `0/1` time base and 33-bit wrap default.
fn set_pts_info(st: &mut AVStream, fps: u32) {
    let (n, d, _exact) = av_reduce(1, i64::from(fps), i64::from(i32::MAX));
    if n <= 0 || d <= 0 {
        return;
    }
    st.time_base = AVRational::new(n, d);
    st.pts_wrap_bits = 64;
}

/// CCTV DAT demuxer (`ff_luodat_demuxer`).
#[derive(Debug, Default)]
pub struct LuodatDecDemuxer {
    /// Sticky `AVIOContext.eof_reached`.
    eof: bool,
}

impl LuodatDecDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Alias for [`LuodatDecDemuxer`], matching the `luodat` format name.
pub type LuodatDemuxer = LuodatDecDemuxer;

/// Alias for [`LuodatDecDemuxer`], matching the C file name.
pub type LuodatdecDemuxer = LuodatDecDemuxer;

impl InputFormat for LuodatDecDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "luodat"
    }

    fn long_name(&self) -> &'static str {
        "Video CCTV DAT"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        ctx.format_name = "luodat".to_string();
        ctx.format_long_name = "Video CCTV DAT".to_string();
        // s->ctx_flags |= AVFMTCTX_NOHEADER: streams are created lazily, and
        // the local AVFormatContext has no ctx_flags field.
        // avio_seek()'s return value is ignored upstream.
        let _ = io.avio_seek(0x2000, 0);
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let mut io = EofTracked::new(io, &mut self.eof);

        // int64_t pts, pos = avio_tell(pb); - pos is captured before the EOF
        // check.
        let pos = io.avio_tell();

        if io.avio_eof() {
            return Err(AVERROR_EOF);
        }

        if avio_rb32(&mut io) != LIU_TAG {
            return Err(AVERROR_INVALIDDATA);
        }
        let stream_id = avio_rl32(&mut io) as i32;
        let width = avio_rl32(&mut io) as i32;
        let height = avio_rl32(&mut io) as i32;
        let fps = avio_rl32(&mut io);
        avio_skip(&mut io, 16);
        let key = avio_rl32(&mut io) == 1;
        avio_skip(&mut io, 4);
        let index = avio_rl32(&mut io) as i32;
        avio_skip(&mut io, 4);
        let pts = avio_rl64(&mut io) as i64;
        let pkt_size = avio_rl32(&mut io) as i32;
        avio_skip(&mut io, 64);

        if pkt_size == 0 {
            return Err(AVERROR_EOF);
        }

        let mut stream_index = 0usize;
        while stream_index < ctx.streams.len() {
            if ctx.streams[stream_index].id == stream_id {
                break;
            }
            stream_index += 1;
        }

        if stream_index == ctx.streams.len() {
            // avformat_new_stream(s, NULL) only fails on ENOMEM, which the
            // infallible local AVFormatContext::new_stream() cannot report.
            let st = ctx.new_stream();
            st.id = stream_id;
            st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
            st.codecpar.codec_id = AV_CODEC_ID_H264;
            st.codecpar.width = width;
            st.codecpar.height = height;
            set_pts_info(st, fps);
        }

        // if (index >= s->nb_streams)
        //     av_log(s, AV_LOG_WARNING, "Stream index out of range.\n");
        // (a log-only side effect, not modelled)
        let _ = index;

        let mut pkt = match av_get_packet(&mut io, pkt_size) {
            Ok(pkt) => pkt,
            // C's av_get_packet() returns 0 (an empty, unref'd packet) when
            // avio_read() immediately hits EOF; the local helper reports that
            // as AVERROR_EOF, so map it back to the empty packet the C caller
            // would still annotate below.
            Err(AVERROR_EOF) => AVPacket::new(&[]),
            Err(e) => return Err(e),
        };
        pkt.pos = pos;
        pkt.pts = pts;
        pkt.stream_index = stream_index as i32;
        if key {
            pkt.flags |= pkt_flag::KEY;
        }

        // The demuxer returns av_get_packet()'s byte count; the local harness
        // returns the packet itself.
        Ok(pkt)
    }
}