//! Flash Compatible Streaming Format demuxer — port of `libavformat/swfdec.c`
//! (`ff_swf_demuxer`, FFmpeg release/9.1), with the shared `swf.h` surface in
//! [`crate::swf`].
//!
//! The header is `FWS` (raw) or `CWS` (zlib-compressed body), a version byte,
//! a dummy file length, the RECT, the 8.8 frame rate and a dummy frame count.
//! Streams are created on demand (`AVFMTCTX_NOHEADER`): `VideoStream` tags
//! create video streams, `StreamHead`/`StreamHead2`/`DefineSound` create audio
//! streams, `DefineBitmapLossless` creates a raw-video stream (id -3) and
//! `JPEG2` an MJPEG stream (id -2). Packets come from `VideoFrame` (pts =
//! frame number), `DefineSound`, `StreamBlock`, `JPEG2` and the zlib-inflated
//! `DefineBitmapLossless`/`DefineBitmapLossless2` raw bitmaps.
//!
//! # Documented limits
//!
//! * The C port streams a `CWS` body through a 4 KiB `zlib_refill` callback
//!   (`inflate` + `AVIOContext`). The local port inflates the whole remaining
//!   input up front with [`rustmpeg_bitstream::inflate_zlib`] and serves the
//!   inflated bytes from a [`MemoryIo`] cursor. Valid `CWS` files produce
//!   byte-identical packets; a corrupt/truncated body surfaces the inflate
//!   error from `read_header` instead of from the failing `read_packet`, and
//!   trailing bytes after the zlib stream are rejected (C ignores them).
//! * `ffstream(ast)->need_parsing = AVSTREAM_PARSE_FULL` (audio) and
//!   `s->ctx_flags |= AVFMTCTX_NOHEADER` are `demux.c` consumer concerns, not
//!   modeled on the local `AVStream`/`AVFormatContext`; the oracle test
//!   accounts for the MP3 parser layer explicitly.
//! * `ffstream(ast)->skip_samples` (`DefineSound` MP3 records) is read and
//!   discarded: the local `AVStream` has no `skip_samples` field.
//! * `uncompress()`'s output-size cap is reproduced by rejecting an inflated
//!   bitmap larger than the computed `out_len` (C returns `Z_BUF_ERROR`).
//! * The crate's `inflate_zlib` zero-fills truncated DEFLATE streams (it
//!   returns partial/garbage output where zlib's `uncompress` returns
//!   `Z_DATA_ERROR`), so a truncated `DefineBitmapLossless` bitmap is decoded
//!   rather than skipped; corrupt zlib headers still error out.

use rustmpeg_bitstream::{GetBitContext, inflate_zlib};
use rustmpeg_codec_core::avcodec::av_image_check_size2;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::packet::{av_packet_add_side_data, av_packet_new_side_data, av_shrink_packet};
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::demux_utils::ff_add_param_change_bytes;
use rustmpeg_util::{
    AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, pkt_flag,
    codec_par::{AV_PKT_DATA_PARAM_CHANGE, AV_PKT_DATA_PALETTE},
    pixfmt::{AV_PIX_FMT_ARGB, AV_PIX_FMT_NONE, AV_PIX_FMT_0RGB, AV_PIX_FMT_PAL8, AV_PIX_FMT_RGB555},
};

use crate::avio_ext::{EofTracked, avio_r8, avio_rb32, avio_rl16, avio_rl32, avio_skip};
use crate::pcm::av_get_packet;
use crate::swf::*;
use crate::xmd::channel_layout_default;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVPROBE_SCORE_EXTENSION`.
const AVPROBE_SCORE_EXTENSION: i32 = 50;

/// `MKBETAG('C','W','S',0)` / `MKBETAG('F','W','S',0)`.
const CWS_TAG: u32 = 0x4357_5300;
const FWS_TAG: u32 = 0x4657_5300;

/// `AVPALETTE_COUNT` / `AVPALETTE_SIZE` (libavutil/pixfmt.h).
const AVPALETTE_COUNT: usize = 256;
const AVPALETTE_SIZE: usize = AVPALETTE_COUNT * 4;

/// `FLV_VIDEO_FRAMETYPE_MASK` / `FLV_FRAME_KEY` (flv.h).
const FLV_VIDEO_FRAMETYPE_MASK: u32 = 0x70;
const FLV_FRAME_KEY: u32 = 0x10;

/// `swf_audio_codec_tags` (swfdec.c): audio codec id -> SWF sound format.
const SWF_AUDIO_CODEC_TAGS: &[(i32, u32)] = &[
    (AV_CODEC_ID_PCM_S16LE, 0x00),
    (AV_CODEC_ID_ADPCM_SWF, 0x01),
    (AV_CODEC_ID_MP3, 0x02),
    (AV_CODEC_ID_PCM_S16LE, 0x03),
    (AV_CODEC_ID_NELLYMOSER, 0x06),
];

/// `ff_codec_get_id(swf_audio_codec_tags, tag)`.
#[must_use]
fn swf_audio_codec_get_id(tag: u32) -> i32 {
    for &(id, t) in SWF_AUDIO_CODEC_TAGS {
        if t == tag {
            return id;
        }
    }
    AV_CODEC_ID_NONE
}

/// `get_swf_tag`: read a tag header into `(tag, len)`.
///
/// `avio_feof` first (sticky flag via `EofTracked`), then the 16-bit header;
/// a 0x3f length field is followed by a 32-bit length.
fn get_swf_tag(pb: &mut dyn AvioRead) -> Result<(i32, i32), i32> {
    if pb.avio_eof() {
        return Err(AVERROR_EOF);
    }
    let tag = avio_rl16(pb);
    let mut len = (tag & 0x3f) as i32;
    let tag = (tag >> 6) as i32;
    if len == 0x3f {
        len = avio_rl32(pb) as i32;
    }
    Ok((tag, len))
}

/// `swf_probe`: literal port. The probe buffer is zero padded (the local
/// `GetBitContext` zero-fills past the slice, matching C's padding).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.len() < 15 {
        return 0;
    }
    let rb24 = |o: usize| {
        (u32::from(data[o]) << 16) | (u32::from(data[o + 1]) << 8) | u32::from(data[o + 2])
    };
    let cws = rb24(0) == 0x435753;
    let fws = rb24(0) == 0x465753;
    if !cws && !fws {
        return 0;
    }
    if cws && data[3] <= 20 {
        return AVPROBE_SCORE_MAX / 4 + 1;
    }

    let mut gb = GetBitContext::init_get_bits(&data[8..]);
    let len = gb.get_bits(5) as i32;
    if len == 0 {
        return 0;
    }
    // get_bits_long returns unsigned; assigned to C `int` (len <= 31 so the
    // bit pattern always fits a non-negative i32).
    let xmin = gb.get_bits_long(len) as i32;
    let xmax = gb.get_bits_long(len) as i32;
    let ymin = gb.get_bits_long(len) as i32;
    let ymax = gb.get_bits_long(len) as i32;
    if xmin != 0 || ymin != 0 || xmax == 0 || ymax == 0 {
        return 0;
    }
    if data[3] >= 20 || xmax < 16 || ymax < 16 {
        return AVPROBE_SCORE_MAX / 4;
    }
    AVPROBE_SCORE_EXTENSION + 1
}

/// `AV_RB24` over a byte slice (0 past the end, like the probe's zero fill).
fn rb24(data: &[u8], off: usize) -> u32 {
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    (u32::from(b(off)) << 16) | (u32::from(b(off + 1)) << 8) | u32::from(b(off + 2))
}

/// SWF demuxer (`SWFDecContext`).
#[derive(Debug, Default)]
pub struct SwfDemuxer {
    /// `samples_per_frame` (written by `StreamHead`, never read upstream).
    samples_per_frame: i32,
    /// `frame_rate` (8.8 fixed point).
    frame_rate: i32,
    /// `SWFDecContext.zpb`: inflated `CWS` body cursor (`None` for `FWS`).
    zpb: Option<MemoryIo>,
    /// Sticky `AVIOContext.eof_reached` of the active `pb` (C's `avio_feof`).
    eof: bool,
}

impl SwfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `create_new_audio_stream`: appends an audio stream and returns its index.
    fn create_new_audio_stream(ctx: &mut AVFormatContext, id: i32, info: i32) -> i32 {
        let ast = ctx.new_stream();
        ast.id = id;
        // av_channel_layout_default(&ast->codecpar->ch_layout, 1 + (info & 1))
        ast.codecpar.ch_layout = channel_layout_default(1 + (info & 1));
        ast.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        ast.codecpar.codec_id = swf_audio_codec_get_id((info >> 4 & 15) as u32);
        // ffstream(ast)->need_parsing = AVSTREAM_PARSE_FULL: demux.c layer,
        // not modeled (see module docs).
        let sample_rate_code = info >> 2 & 3;
        let sample_size_code = info >> 1 & 1;
        if sample_size_code == 0 && ast.codecpar.codec_id == AV_CODEC_ID_PCM_S16LE {
            ast.codecpar.codec_id = AV_CODEC_ID_PCM_U8;
        }
        ast.codecpar.sample_rate = 44100 >> (3 - sample_rate_code);
        avpriv_set_pts_info(ast, 64, 1, ast.codecpar.sample_rate as u32);
        ast.index
    }
}

impl InputFormat for SwfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "swf"
    }

    fn long_name(&self) -> &'static str {
        "SWF (ShockWave Flash)"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let tag = avio_rb32(io) & 0xffffff00;
        avio_rl32(io);

        if tag == CWS_TAG {
            // av_log INFO "SWF compressed file detected"
            // C streams the body through zlib_refill; the local port inflates
            // the whole remaining input up front (documented limit).
            let mut comp = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                match io.avio_read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => comp.extend_from_slice(&buf[..n]),
                    Err(e) => return Err(e),
                }
            }
            let inflated = inflate_zlib(&comp).map_err(|_| AVERROR_INVALIDDATA)?;
            self.zpb = Some(MemoryIo::from_slice(&inflated));
        } else if tag != FWS_TAG {
            return Err(AVERROR_INVALIDDATA);
        }

        // skip rectangle size (from the active pb: the file for FWS, the
        // inflated cursor for CWS)
        let pb: &mut dyn AvioRead = match self.zpb.as_mut() {
            Some(z) => z,
            None => io,
        };
        let nbits = (avio_r8(pb) >> 3) as i32;
        let len = (4 * nbits - 3 + 7) / 8;
        avio_skip(pb, i64::from(len));
        self.frame_rate = avio_rl16(pb) as i32; /* 8.8 fixed */
        avio_rl16(pb); /* frame count */

        self.samples_per_frame = 0;
        // s->ctx_flags |= AVFMTCTX_NOHEADER: not modeled (see module docs).
        ctx.format_name = "swf".to_string();
        ctx.format_long_name = "SWF (ShockWave Flash)".to_string();
        Ok(())
    }

    fn read_packet(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
        let mut eof = self.eof;
        let result = if let Some(z) = self.zpb.as_mut() {
            let mut tr = EofTracked::new(z, &mut eof);
            swf_read_packet(ctx, &mut tr, &mut self.samples_per_frame, self.frame_rate)
        } else {
            let mut tr = EofTracked::new(io, &mut eof);
            swf_read_packet(ctx, &mut tr, &mut self.samples_per_frame, self.frame_rate)
        };
        self.eof = eof;
        result
    }
}

/// `swf_read_packet`: the literal tag loop. `pb` is the active AVIO (the
/// `CWS` cursor when compressed).
fn swf_read_packet(
    ctx: &mut AVFormatContext,
    pb: &mut dyn AvioRead,
    samples_per_frame: &mut i32,
    frame_rate: i32,
) -> Result<AVPacket, i32> {
    loop {
        let pos = pb.avio_tell();
        let (tag, mut len) = get_swf_tag(pb)?;
        if len < 0 {
            // av_log ERROR "invalid tag length"
            return Err(AVERROR_INVALIDDATA);
        }

        if tag == TAG_VIDEOSTREAM {
            let ch_id = avio_rl16(pb) as i32;
            len -= 2;
            if !ctx
                .streams
                .iter()
                .any(|st| st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO && st.id == ch_id)
            {
                avio_rl16(pb);
                avio_rl16(pb);
                avio_rl16(pb);
                avio_r8(pb);
                let vst = ctx.new_stream();
                vst.id = ch_id;
                vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                vst.codecpar.codec_id = swf_codec_get_id(avio_r8(pb));
                avpriv_set_pts_info(vst, 16, 256, frame_rate as u32);
                len -= 8;
            }
        } else if tag == TAG_STREAMHEAD || tag == TAG_STREAMHEAD2 {
            if !ctx
                .streams
                .iter()
                .any(|st| st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.id == -1)
            {
                avio_r8(pb);
                let v = avio_r8(pb);
                *samples_per_frame = avio_rl16(pb) as i32;
                let _ast = SwfDemuxer::create_new_audio_stream(ctx, -1, v as i32);
                len -= 4;
            }
        } else if tag == TAG_DEFINESOUND {
            let ch_id = avio_rl16(pb) as i32;
            if !ctx
                .streams
                .iter()
                .any(|st| st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.id == ch_id)
            {
                let v = avio_r8(pb) as i32;
                let ast = SwfDemuxer::create_new_audio_stream(ctx, ch_id, v);
                ctx.streams[ast as usize].duration = avio_rl32(pb) as i64; // samples
                if (v >> 4) & 15 == 2 {
                    // MP3 sound data record: ffstream(ast)->skip_samples
                    avio_rl16(pb);
                    len -= 2;
                }
                len -= 7;
                let mut pkt = av_get_packet(pb, len)?;
                pkt.pos = pos;
                pkt.stream_index = ast;
                pkt.time_base = ctx.streams[ast as usize].time_base;
                return Ok(pkt);
            }
        } else if tag == TAG_VIDEOFRAME {
            'videoframe: {
                let ch_id = avio_rl16(pb) as i32;
                len -= 2;
                let Some(st_idx) = ctx
                    .streams
                    .iter()
                    .position(|st| st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO && st.id == ch_id)
                else {
                    break 'videoframe;
                };
                let mut pkt_flags = 0;
                let frame = avio_rl16(pb) as i64;
                len -= 2;
                if len <= 0 {
                    break 'videoframe;
                }
                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_FLASHSV {
                    let flags = avio_r8(pb);
                    len -= 1;
                    if len <= 0 {
                        break 'videoframe;
                    }
                    if flags & FLV_VIDEO_FRAMETYPE_MASK == FLV_FRAME_KEY {
                        pkt_flags |= pkt_flag::KEY;
                    }
                }
                let mut pkt = av_get_packet(pb, len)?;
                pkt.pos = pos;
                pkt.pts = frame;
                pkt.stream_index = st_idx as i32;
                pkt.flags |= pkt_flags;
                pkt.time_base = ctx.streams[st_idx].time_base;
                return Ok(pkt);
            }
        } else if tag == TAG_DEFINEBITSLOSSLESS || tag == TAG_DEFINEBITSLOSSLESS2 {
            'bitmap: {
                let alpha_bmp = tag == TAG_DEFINEBITSLOSSLESS2;
                let colormapbpp = 3 + i32::from(alpha_bmp);
                let mut colormapsize = 0i32;

                let ch_id = avio_rl16(pb) as i32;
                let bmp_fmt = avio_r8(pb) as i32;
                let width = avio_rl16(pb) as i32;
                let height = avio_rl16(pb) as i32;
                let _ch_id = ch_id;

                len -= 2 + 1 + 2 + 2;

                let mut linesize;
                match bmp_fmt {
                    3 => {
                        // PAL-8
                        linesize = width;
                        colormapsize = avio_r8(pb) as i32 + 1;
                        len -= 1;
                    }
                    4 => {
                        // RGB15
                        linesize = width * 2;
                    }
                    5 => {
                        // RGB24 (0RGB)
                        linesize = width * 4;
                    }
                    _ => {
                        // av_log ERROR "invalid bitmap format"
                        break 'bitmap;
                    }
                }

                linesize = (linesize + 3) & !3; // FFALIGN(linesize, 4)

                if av_image_check_size2(width as u32, height as u32, i64::MAX, AV_PIX_FMT_NONE) < 0
                    || linesize >= i32::MAX / height
                    || i64::from(linesize) * i64::from(height)
                        >= i64::from(i32::MAX) - i64::from(colormapsize) * i64::from(colormapbpp)
                {
                    // av_log ERROR "invalid frame size"
                    break 'bitmap;
                }

                let out_len =
                    i64::from(colormapsize) * i64::from(colormapbpp) + i64::from(linesize) * i64::from(height);

                if i64::from(len) * 17373 < out_len {
                    break 'bitmap;
                }

                let mut zbuf = vec![0u8; len as usize];
                let n = match pb.avio_read(&mut zbuf) {
                    Ok(n) => n,
                    Err(_) => break 'bitmap,
                };
                zbuf.truncate(n);

                let data = match inflate_zlib(&zbuf) {
                    Ok(d) => d,
                    Err(_) => {
                        // av_log WARNING "Failed to uncompress one bitmap"
                        break 'bitmap;
                    }
                };
                // uncompress() with a fixed out_len buffer: Z_BUF_ERROR when
                // the inflated bitmap exceeds it.
                if data.len() > out_len as usize {
                    break 'bitmap;
                }

                // find or create the raw-video stream (id -3)
                let st_idx = match ctx
                    .streams
                    .iter()
                    .position(|st| st.codecpar.codec_id == AV_CODEC_ID_RAWVIDEO && st.id == -3)
                {
                    Some(i) => i,
                    None => {
                        let vst = ctx.new_stream();
                        vst.id = -3;
                        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                        vst.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
                        avpriv_set_pts_info(vst, 64, 256, frame_rate as u32);
                        vst.index as usize
                    }
                };

                let pkt_size = data.len() - colormapsize as usize * colormapbpp as usize;
                let mut pkt = AVPacket::with_capacity(pkt_size);
                if ctx.streams[st_idx].codecpar.width == 0 && ctx.streams[st_idx].codecpar.height == 0 {
                    ctx.streams[st_idx].codecpar.width = width;
                    ctx.streams[st_idx].codecpar.height = height;
                } else {
                    let bytes = ff_add_param_change_bytes(None, None, None, Some(width), Some(height));
                    let _ = av_packet_add_side_data(&mut pkt, AV_PKT_DATA_PARAM_CHANGE, bytes);
                }
                pkt.pos = pos;
                pkt.stream_index = st_idx as i32;

                if i64::from(linesize) * i64::from(height) > pkt_size as i64 {
                    return Err(AVERROR_INVALIDDATA);
                }

                let pix_fmt = match bmp_fmt {
                    3 => {
                        let mut colormap = [0u32; AVPALETTE_COUNT];
                        for i in 0..colormapsize as usize {
                            colormap[i] = if alpha_bmp {
                                (u32::from(data[3]) << 24) | rb24(&data, 4 * i)
                            } else {
                                (0xffu32 << 24) | rb24(&data, 3 * i)
                            };
                        }
                        if let Some(pal) =
                            av_packet_new_side_data(&mut pkt, AV_PKT_DATA_PALETTE, AVPALETTE_SIZE)
                        {
                            for (i, chunk) in pal.chunks_exact_mut(4).enumerate() {
                                chunk.copy_from_slice(&colormap[i].to_le_bytes());
                            }
                        }
                        AV_PIX_FMT_PAL8
                    }
                    4 => AV_PIX_FMT_RGB555,
                    5 => {
                        if alpha_bmp {
                            AV_PIX_FMT_ARGB
                        } else {
                            AV_PIX_FMT_0RGB
                        }
                    }
                    _ => unreachable!("bmp_fmt validated above"),
                };
                let st_format = ctx.streams[st_idx].codecpar.format;
                if st_format != AV_PIX_FMT_NONE && st_format != pix_fmt {
                    // av_log ERROR "pixel format change unsupported"
                } else {
                    ctx.streams[st_idx].codecpar.format = pix_fmt;
                }

                {
                    let dst = pkt.make_writable();
                    let start = colormapsize as usize * colormapbpp as usize;
                    dst.copy_from_slice(&data[start..start + linesize as usize * height as usize]);
                }
                pkt.time_base = ctx.streams[st_idx].time_base;
                return Ok(pkt);
            }
        } else if tag == TAG_STREAMBLOCK {
            if let Some(st_idx) = ctx
                .streams
                .iter()
                .position(|st| st.codecpar.codec_type == AVMEDIA_TYPE_AUDIO && st.id == -1)
            {
                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_MP3 {
                    avio_skip(pb, 4);
                    len -= 4;
                }
                // ADPCM, PCM: no skip. len <= 0 -> skip (goto skip).
                if len > 0 {
                    let mut pkt = av_get_packet(pb, len)?;
                    pkt.pos = pos;
                    pkt.stream_index = st_idx as i32;
                    pkt.time_base = ctx.streams[st_idx].time_base;
                    return Ok(pkt);
                }
            }
        } else if tag == TAG_JPEG2 {
            'jpeg2: {
                let st_idx = match ctx
                    .streams
                    .iter()
                    .position(|st| st.codecpar.codec_id == AV_CODEC_ID_MJPEG && st.id == -2)
                {
                    Some(i) => i,
                    None => {
                        let vst = ctx.new_stream();
                        vst.id = -2;
                        vst.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
                        vst.codecpar.codec_id = AV_CODEC_ID_MJPEG;
                        avpriv_set_pts_info(vst, 64, 256, frame_rate as u32);
                        vst.index as usize
                    }
                };
                avio_rl16(pb); /* BITMAP_ID */
                len -= 2;
                if len < 4 {
                    break 'jpeg2;
                }
                let mut pkt = AVPacket::with_capacity(len as usize);
                let mut hdr = [0u8; 4];
                if pb.avio_read(&mut hdr).ok() != Some(4) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let be = u32::from_be_bytes(hdr);
                let soi = be == 0xffd8_ffd9 || be == 0xffd9_ffd8;
                let res: i64;
                {
                    let data = pkt.make_writable();
                    if soi {
                        // old SWF files containing SOI/EOI as data start
                        let new_size = len as usize - 4;
                        data[new_size..].copy_from_slice(&[0u8; 4]);
                        res = match pb.avio_read(&mut data[..new_size]) {
                            Ok(n) => n as i64,
                            Err(e) => i64::from(e),
                        };
                    } else {
                        data[..4].copy_from_slice(&hdr);
                        res = match pb.avio_read(&mut data[4..]) {
                            Ok(n) => n as i64 + 4,
                            Err(e) => i64::from(e),
                        };
                    }
                }
                // C does pkt->size -= 4 in the SOI/EOI case *before* the
                // res comparison; the local packet keeps the allocated size
                // until av_shrink_packet, so shrink it here first.
                if soi {
                    av_shrink_packet(&mut pkt, len - 4);
                }
                if res != pkt.size() as i64 {
                    if res < 0 {
                        return Err(res as i32);
                    }
                    av_shrink_packet(&mut pkt, res as i32);
                }
                pkt.pos = pos;
                pkt.stream_index = st_idx as i32;
                pkt.time_base = ctx.streams[st_idx].time_base;
                return Ok(pkt);
            }
        } else {
            // av_log DEBUG "Unknown tag: %d"
        }

        // skip:
        if len < 0 {
            // av_log WARNING "Clipping len %d"
        }
        let len = len.max(0);
        // C's avio_skip(0) == avio_seek(0, SEEK_CUR) returns early without
        // clearing eof_reached; the local EofTracked clears it on any
        // successful seek, so a zero skip must not go through avio_skip
        // (it would loop forever at EOF). A positive skip is a no-op for the
        // EOF flag mid-stream, matching C.
        if len > 0 {
            avio_skip(pb, i64::from(len));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fws_body(version: u8, nbits: u8, xmin: u32, xmax: u32, ymin: u32, ymax: u32, rate: u16, frames: u16) -> Vec<u8> {
        // RECT: 5-bit nbits then 4*nbits bits, MSB first.
        let mut bits: Vec<u8> = Vec::new();
        let push = |v: u32, n: u32, bits: &mut Vec<u8>| {
            for i in (0..n).rev() {
                bits.push(((v >> i) & 1) as u8);
            }
        };
        push(u32::from(nbits), 5, &mut bits);
        push(xmin, u32::from(nbits), &mut bits);
        push(xmax, u32::from(nbits), &mut bits);
        push(ymin, u32::from(nbits), &mut bits);
        push(ymax, u32::from(nbits), &mut bits);
        let mut rect = Vec::new();
        for chunk in bits.chunks(8) {
            let mut b = 0u8;
            for (i, &bit) in chunk.iter().enumerate() {
                b |= bit << (7 - i);
            }
            rect.push(b);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"FWS");
        out.push(version);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&rect);
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&frames.to_le_bytes());
        out
    }

    #[test]
    fn probe_scores() {
        // 320x200 twips = 6400x4000 -> nbits 14 (6400 < 2^13? no, 2^13=8192,
        // 6400 needs 13 bits; use 14 to be safe), version 6.
        let d = fws_body(6, 14, 0, 6400, 0, 4000, 2560, 100);
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_EXTENSION + 1);
        // version >= 20 -> MAX/4
        let d = fws_body(20, 14, 0, 6400, 0, 4000, 2560, 100);
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_MAX / 4);
        // xmax < 16 -> MAX/4
        let d = fws_body(6, 14, 0, 8, 0, 4000, 2560, 100);
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_MAX / 4);
        // bad magic
        let mut d = fws_body(6, 14, 0, 6400, 0, 4000, 2560, 100);
        d[0] = b'X';
        assert_eq!(probe_bytes(&d), 0);
        // too short
        assert_eq!(probe_bytes(b"FWS"), 0);
        // CWS version <= 20 -> MAX/4 + 1
        let mut d = fws_body(6, 14, 0, 6400, 0, 4000, 2560, 100);
        d[0] = b'C';
        d[3] = 10;
        assert_eq!(probe_bytes(&d), AVPROBE_SCORE_MAX / 4 + 1);
        // zero nbits
        let d = fws_body(6, 0, 0, 0, 0, 0, 2560, 100);
        assert_eq!(probe_bytes(&d), 0);
        // xmin != 0
        let d = fws_body(6, 14, 1, 6400, 0, 4000, 2560, 100);
        assert_eq!(probe_bytes(&d), 0);
    }

    #[test]
    fn header_roundtrip() {
        let d = fws_body(6, 14, 0, 6400, 0, 4000, 2560, 100);
        let mut demux = SwfDemuxer::new();
        let mut ctx = AVFormatContext::new("swf");
        let mut io = MemoryIo::from_slice(&d);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(demux.frame_rate, 2560);
        assert_eq!(ctx.format_name, "swf");
        // no tags -> EOF
        let err = demux.read_packet(&mut ctx, &mut io).err();
        assert_eq!(err, Some(AVERROR_EOF));
    }

    #[test]
    fn audio_codec_tags() {
        assert_eq!(swf_audio_codec_get_id(0x00), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(swf_audio_codec_get_id(0x01), AV_CODEC_ID_ADPCM_SWF);
        assert_eq!(swf_audio_codec_get_id(0x02), AV_CODEC_ID_MP3);
        assert_eq!(swf_audio_codec_get_id(0x03), AV_CODEC_ID_PCM_S16LE);
        assert_eq!(swf_audio_codec_get_id(0x06), AV_CODEC_ID_NELLYMOSER);
        assert_eq!(swf_audio_codec_get_id(0x04), AV_CODEC_ID_NONE);
    }
}
