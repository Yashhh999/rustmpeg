//! AviSynth(+) script demuxer — literal port of `libavformat/avisynth.c`
//! (`ff_avisynth_demuxer`, FFmpeg release/9.1).
//!
//! # What is ported
//!
//! Everything except the dynamic loader. The C demuxer `dlopen`s
//! `libavisynth` at runtime and resolves 28 `AVSC_NO_DECLSPEC` function
//! pointers; the crate `#![forbid(unsafe_code)]` makes an FFI loader
//! impossible, so the function table is modelled by the
//! [`AviSynthLibrary`] trait. A host injects an implementation with
//! [`AviSynthDemuxer::with_library`]; [`load_library`] returns
//! `AVERROR_UNKNOWN` exactly like a failed `dlopen`.
//!
//! The C opaque pointers (`AVS_ScriptEnvironment *`, `AVS_Clip *`,
//! `AVS_VideoFrame *`, `AVS_Map *`) become [`AvsHandle`] (a `usize`), so the
//! demuxer stays `Send` and every operation is safe. The library
//! implementation owns the objects. `AVS_VideoInfo` is copied into the
//! context (C keeps a pointer to library-owned immutable data). `AVS_Value`
//! is an owned Rust value instead of the C fat pointer.
//!
//! # Documented limits / deviations
//!
//! * The 14 optional symbols the C loader resolves with `continue_on_fail=1`
//!   are all required by the trait. The only C-side NULL check
//!   (`avs_get_error` in `avisynth_context_create`) is therefore
//!   unconditional.
//! * `avs_get_frame` returning NULL crashes C (`avs_get_frame_props_ro` /
//!   the plane getters dereference it). The port maps NULL to
//!   `AVERROR_UNKNOWN` instead.
//! * On the `avs_clip_get_error` failure path the C leaks the video frame
//!   (no `avs_release_video_frame`); the port matches that leak.
//! * `avisynth_read_seek`'s C signature has `stream_index` and `flags`; the
//!   local [`InputFormat::read_seek`] trait has neither. The full signature
//!   is exposed as [`AviSynthDemuxer::read_seek_stream`]; the trait method
//!   seeks stream 0 and maps `by_bytes` to `AVSEEK_FLAG_BYTE` (the C ignores
//!   flags).
//! * `av_log` is called with a `None` AVClass (the C passes the
//!   `AVFormatContext`); messages are otherwise identical.
//! * `dlclose` is a no-op: the library is owned by the host.
//!
//! # Bit-exactness notes
//!
//! * `pkt->size` is `int` in C: the `int64_t` size expression is truncated
//!   with `as i32` before the zero check and `av_new_packet`.
//! * `samples` in `avisynth_read_packet_audio` is `int`: every `int64_t`
//!   expression is truncated with `as i32` at the C assignment points.
//! * `fps_numerator` / `fps_denominator` are `unsigned` in C and wrap into
//!   the `i32` `AVRational` fields (`as i32`).
//! * `avpriv_set_pts_info` is the reduced-time-base form (see
//!   [`set_pts_info`]): it only assigns when the reduction is positive.
//! * All plane copies go through `avs_bit_blt`; the RGB flip negates the
//!   pitch and starts at `(planeheight - 1) * pitch` exactly like C.

use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE,
    AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24LE,
    AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_RAWVIDEO,
};
use rustmpeg_codec_core::codec_par::{color, field_order, ChannelLayout};
use rustmpeg_codec_core::packet::{av_new_packet, av_packet_unref};
use rustmpeg_format_core::avio::{AvioRead, AVSEEK_FLAG_BYTE};
use rustmpeg_format_core::context::{discard, AVFormatContext, InputFormat};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_TRACE};
use rustmpeg_util::error::AVERROR_UNKNOWN;
use rustmpeg_util::{
    av_reduce, av_rescale_q, AVRational, AVERROR_EOF, AVPacket,
};

use std::collections::BTreeMap;

/// `AV_PIX_FMT_NE(be, le)` (libavutil/pixfmt.h): the native-endian variant.
#[inline]
pub const fn pix_fmt_ne(be: i32, le: i32) -> i32 {
    if cfg!(target_endian = "big") {
        be
    } else {
        le
    }
}

/// Native-endian `AV_PIX_FMT_*` aliases used by the C switch. The C header
/// defines `AV_PIX_FMT_YUV444P10` etc. as the `AV_PIX_FMT_NE` of the LE/BE
/// pair; the crate only exposes the explicit-endian constants (plus two
/// formats it does not list, hardcoded from `libavutil/pixfmt.h`).
mod pix {
    use super::pix_fmt_ne;
    use rustmpeg_codec_core::raw::pix as p;

    pub const AV_PIX_FMT_BGR24: i32 = p::AV_PIX_FMT_BGR24;
    pub const AV_PIX_FMT_BGR48: i32 = pix_fmt_ne(p::AV_PIX_FMT_BGR48BE, p::AV_PIX_FMT_BGR48LE);
    pub const AV_PIX_FMT_BGRA64: i32 = pix_fmt_ne(p::AV_PIX_FMT_BGRA64BE, p::AV_PIX_FMT_BGRA64LE);
    pub const AV_PIX_FMT_RGB32: i32 = pix_fmt_ne(p::AV_PIX_FMT_ARGB, p::AV_PIX_FMT_BGRA);
    pub const AV_PIX_FMT_YUYV422: i32 = p::AV_PIX_FMT_YUYV422;
    pub const AV_PIX_FMT_YUV420P: i32 = p::AV_PIX_FMT_YUV420P;
    pub const AV_PIX_FMT_YUV422P: i32 = p::AV_PIX_FMT_YUV422P;
    pub const AV_PIX_FMT_YUV444P: i32 = p::AV_PIX_FMT_YUV444P;
    pub const AV_PIX_FMT_YUV411P: i32 = p::AV_PIX_FMT_YUV411P;
    pub const AV_PIX_FMT_GRAY8: i32 = p::AV_PIX_FMT_GRAY8;
    pub const AV_PIX_FMT_GRAY10: i32 = pix_fmt_ne(p::AV_PIX_FMT_GRAY10BE, p::AV_PIX_FMT_GRAY10LE);
    pub const AV_PIX_FMT_GRAY12: i32 = pix_fmt_ne(p::AV_PIX_FMT_GRAY12BE, p::AV_PIX_FMT_GRAY12LE);
    pub const AV_PIX_FMT_GRAY14: i32 = pix_fmt_ne(p::AV_PIX_FMT_GRAY14BE, p::AV_PIX_FMT_GRAY14LE);
    pub const AV_PIX_FMT_GRAY16: i32 = pix_fmt_ne(p::AV_PIX_FMT_GRAY16BE, p::AV_PIX_FMT_GRAY16LE);
    /// `AV_PIX_FMT_GRAYF32` (not in the crate's table): BE=182, LE=183.
    pub const AV_PIX_FMT_GRAYF32: i32 = pix_fmt_ne(182, 183);
    pub const AV_PIX_FMT_YUV420P10: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV420P10BE, p::AV_PIX_FMT_YUV420P10LE);
    pub const AV_PIX_FMT_YUV422P10: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV422P10BE, p::AV_PIX_FMT_YUV422P10LE);
    pub const AV_PIX_FMT_YUV444P10: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV444P10BE, p::AV_PIX_FMT_YUV444P10LE);
    pub const AV_PIX_FMT_YUV420P12: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV420P12BE, p::AV_PIX_FMT_YUV420P12LE);
    pub const AV_PIX_FMT_YUV422P12: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV422P12BE, p::AV_PIX_FMT_YUV422P12LE);
    pub const AV_PIX_FMT_YUV444P12: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV444P12BE, p::AV_PIX_FMT_YUV444P12LE);
    pub const AV_PIX_FMT_YUV420P14: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV420P14BE, p::AV_PIX_FMT_YUV420P14LE);
    pub const AV_PIX_FMT_YUV422P14: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV422P14BE, p::AV_PIX_FMT_YUV422P14LE);
    pub const AV_PIX_FMT_YUV444P14: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV444P14BE, p::AV_PIX_FMT_YUV444P14LE);
    pub const AV_PIX_FMT_YUV420P16: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV420P16BE, p::AV_PIX_FMT_YUV420P16LE);
    pub const AV_PIX_FMT_YUV422P16: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV422P16BE, p::AV_PIX_FMT_YUV422P16LE);
    pub const AV_PIX_FMT_YUV444P16: i32 = pix_fmt_ne(p::AV_PIX_FMT_YUV444P16BE, p::AV_PIX_FMT_YUV444P16LE);
    pub const AV_PIX_FMT_YUVA420P: i32 = p::AV_PIX_FMT_YUVA420P;
    pub const AV_PIX_FMT_YUVA422P: i32 = p::AV_PIX_FMT_YUVA422P;
    pub const AV_PIX_FMT_YUVA444P: i32 = p::AV_PIX_FMT_YUVA444P;
    pub const AV_PIX_FMT_YUVA420P10: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA420P10BE, p::AV_PIX_FMT_YUVA420P10LE);
    pub const AV_PIX_FMT_YUVA422P10: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA422P10BE, p::AV_PIX_FMT_YUVA422P10LE);
    pub const AV_PIX_FMT_YUVA444P10: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA444P10BE, p::AV_PIX_FMT_YUVA444P10LE);
    pub const AV_PIX_FMT_YUVA422P12: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA422P12BE, p::AV_PIX_FMT_YUVA422P12LE);
    pub const AV_PIX_FMT_YUVA444P16: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA444P16BE, p::AV_PIX_FMT_YUVA444P16LE);
    pub const AV_PIX_FMT_YUVA422P16: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA422P16BE, p::AV_PIX_FMT_YUVA422P16LE);
    pub const AV_PIX_FMT_YUVA420P16: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_YUVA420P16BE, p::AV_PIX_FMT_YUVA420P16LE);
    pub const AV_PIX_FMT_GBRP: i32 = p::AV_PIX_FMT_GBRP;
    pub const AV_PIX_FMT_GBRP10: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRP10BE, p::AV_PIX_FMT_GBRP10LE);
    pub const AV_PIX_FMT_GBRP12: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRP12BE, p::AV_PIX_FMT_GBRP12LE);
    pub const AV_PIX_FMT_GBRP14: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRP14BE, p::AV_PIX_FMT_GBRP14LE);
    pub const AV_PIX_FMT_GBRP16: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRP16BE, p::AV_PIX_FMT_GBRP16LE);
    pub const AV_PIX_FMT_GBRPF32: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRPF32BE, p::AV_PIX_FMT_GBRPF32LE);
    pub const AV_PIX_FMT_GBRAP: i32 = p::AV_PIX_FMT_GBRAP;
    pub const AV_PIX_FMT_GBRAP10: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRAP10BE, p::AV_PIX_FMT_GBRAP10LE);
    pub const AV_PIX_FMT_GBRAP12: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRAP12BE, p::AV_PIX_FMT_GBRAP12LE);
    pub const AV_PIX_FMT_GBRAP16: i32 = pix_fmt_ne(p::AV_PIX_FMT_GBRAP16BE, p::AV_PIX_FMT_GBRAP16LE);
    pub const AV_PIX_FMT_GBRAPF32: i32 =
        pix_fmt_ne(p::AV_PIX_FMT_GBRAPF32BE, p::AV_PIX_FMT_GBRAPF32LE);
}

// ---------------------------------------------------------------------------
// AviSynth C API constants (avs_c/avisynth_c.h)
// ---------------------------------------------------------------------------

/// `AVS_SAMPLE_INT8` etc. (`enum AvsSampleType`).
pub mod sample_type {
    pub const INT8: i32 = 1 << 0;
    pub const INT16: i32 = 1 << 1;
    pub const INT24: i32 = 1 << 2;
    pub const INT32: i32 = 1 << 3;
    pub const FLOAT: i32 = 1 << 4;
}

/// `AVS_PLANAR_*` plane selectors (bit flags, `enum AvsPlane`).
pub mod plane {
    pub const DEFAULT: i32 = 0;
    pub const Y: i32 = 1 << 0;
    pub const U: i32 = 1 << 1;
    pub const V: i32 = 1 << 2;
    pub const ALIGNED: i32 = 1 << 3;
    pub const Y_ALIGNED: i32 = Y | ALIGNED;
    pub const U_ALIGNED: i32 = U | ALIGNED;
    pub const V_ALIGNED: i32 = V | ALIGNED;
    pub const A: i32 = 1 << 4;
    pub const R: i32 = 1 << 5;
    pub const G: i32 = 1 << 6;
    pub const B: i32 = 1 << 7;
    pub const A_ALIGNED: i32 = A | ALIGNED;
    pub const R_ALIGNED: i32 = R | ALIGNED;
    pub const G_ALIGNED: i32 = G | ALIGNED;
    pub const B_ALIGNED: i32 = B | ALIGNED;
}

/// `AVS_CS_*` colorspace properties (`enum` in avisynth_c.h). The values are
/// the exact C enum integers (negative where `AVS_CS_PLANAR = 1 << 31`).
pub mod cs {
    pub const YUVA: i32 = 1 << 27;
    pub const BGR: i32 = 1 << 28;
    pub const YUV: i32 = 1 << 29;
    pub const INTERLEAVED: i32 = 1 << 30;
    pub const PLANAR: i32 = 1 << 31;

    pub const SHIFT_SUB_WIDTH: u32 = 0;
    pub const SHIFT_SUB_HEIGHT: u32 = 8;
    pub const SHIFT_SAMPLE_BITS: u32 = 16;

    pub const SUB_WIDTH_MASK: i32 = 7 << SHIFT_SUB_WIDTH;
    pub const SUB_WIDTH_1: i32 = 3 << SHIFT_SUB_WIDTH;
    pub const SUB_WIDTH_2: i32 = 0 << SHIFT_SUB_WIDTH;
    pub const SUB_WIDTH_4: i32 = 1 << SHIFT_SUB_WIDTH;

    pub const VPLANEFIRST: i32 = 1 << 3;
    pub const UPLANEFIRST: i32 = 1 << 4;

    pub const SUB_HEIGHT_MASK: i32 = 7 << SHIFT_SUB_HEIGHT;
    pub const SUB_HEIGHT_1: i32 = 3 << SHIFT_SUB_HEIGHT;
    pub const SUB_HEIGHT_2: i32 = 0 << SHIFT_SUB_HEIGHT;
    pub const SUB_HEIGHT_4: i32 = 1 << SHIFT_SUB_HEIGHT;

    pub const SAMPLE_BITS_MASK: i32 = 7 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_8: i32 = 0 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_10: i32 = 5 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_12: i32 = 6 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_14: i32 = 7 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_16: i32 = 1 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_32: i32 = 2 << SHIFT_SAMPLE_BITS;
    pub const SAMPLE_BITS_F16: i32 = 3 << SHIFT_SAMPLE_BITS;

    pub const PLANAR_MASK: i32 = PLANAR
        | INTERLEAVED
        | YUV
        | BGR
        | YUVA
        | SAMPLE_BITS_MASK
        | SUB_WIDTH_MASK
        | SUB_HEIGHT_MASK;
    pub const PLANAR_FILTER: i32 = !(VPLANEFIRST | UPLANEFIRST);

    pub const RGB_TYPE: i32 = 1 << 0;
    pub const RGBA_TYPE: i32 = 1 << 1;

    pub const GENERIC_YUV444: i32 =
        PLANAR | YUV | VPLANEFIRST | SUB_WIDTH_1 | SUB_HEIGHT_1;
    pub const GENERIC_YUV422: i32 =
        PLANAR | YUV | VPLANEFIRST | SUB_WIDTH_2 | SUB_HEIGHT_1;
    pub const GENERIC_YUV420: i32 =
        PLANAR | YUV | VPLANEFIRST | SUB_WIDTH_2 | SUB_HEIGHT_2;
    pub const GENERIC_YUV411: i32 =
        PLANAR | YUV | VPLANEFIRST | SUB_WIDTH_4 | SUB_HEIGHT_1;
    pub const GENERIC_YUV410: i32 =
        PLANAR | YUV | VPLANEFIRST | SUB_WIDTH_4 | SUB_HEIGHT_4;
    pub const GENERIC_Y: i32 = PLANAR | INTERLEAVED | YUV;
    pub const GENERIC_YA: i32 = PLANAR | INTERLEAVED | YUVA;
    pub const GENERIC_RGBP: i32 = PLANAR | BGR | RGB_TYPE;
    pub const GENERIC_RGBAP: i32 = PLANAR | BGR | RGBA_TYPE;
    pub const GENERIC_YUVA444: i32 =
        PLANAR | YUVA | VPLANEFIRST | SUB_WIDTH_1 | SUB_HEIGHT_1;
    pub const GENERIC_YUVA422: i32 =
        PLANAR | YUVA | VPLANEFIRST | SUB_WIDTH_2 | SUB_HEIGHT_1;
    pub const GENERIC_YUVA420: i32 =
        PLANAR | YUVA | VPLANEFIRST | SUB_WIDTH_2 | SUB_HEIGHT_2;

    pub const UNKNOWN: i32 = 0;
    pub const BGR24: i32 = RGB_TYPE | BGR | INTERLEAVED;
    pub const BGR32: i32 = RGBA_TYPE | BGR | INTERLEAVED;
    pub const YUY2: i32 = (1 << 2) | YUV | INTERLEAVED;
    pub const RAW32: i32 = (1 << 5) | INTERLEAVED;

    pub const YV24: i32 = GENERIC_YUV444 | SAMPLE_BITS_8;
    pub const YV16: i32 = GENERIC_YUV422 | SAMPLE_BITS_8;
    pub const YV12: i32 = GENERIC_YUV420 | SAMPLE_BITS_8;
    pub const I420: i32 =
        PLANAR | YUV | SAMPLE_BITS_8 | UPLANEFIRST | SUB_WIDTH_2 | SUB_HEIGHT_2;
    pub const YV411: i32 = GENERIC_YUV411 | SAMPLE_BITS_8;
    pub const YUV9: i32 = GENERIC_YUV410 | SAMPLE_BITS_8;
    pub const Y8: i32 = GENERIC_Y | SAMPLE_BITS_8;

    pub const YUV444P10: i32 = GENERIC_YUV444 | SAMPLE_BITS_10;
    pub const YUV422P10: i32 = GENERIC_YUV422 | SAMPLE_BITS_10;
    pub const YUV420P10: i32 = GENERIC_YUV420 | SAMPLE_BITS_10;
    pub const Y10: i32 = GENERIC_Y | SAMPLE_BITS_10;

    pub const YUV444P12: i32 = GENERIC_YUV444 | SAMPLE_BITS_12;
    pub const YUV422P12: i32 = GENERIC_YUV422 | SAMPLE_BITS_12;
    pub const YUV420P12: i32 = GENERIC_YUV420 | SAMPLE_BITS_12;
    pub const Y12: i32 = GENERIC_Y | SAMPLE_BITS_12;

    pub const YUV444P14: i32 = GENERIC_YUV444 | SAMPLE_BITS_14;
    pub const YUV422P14: i32 = GENERIC_YUV422 | SAMPLE_BITS_14;
    pub const YUV420P14: i32 = GENERIC_YUV420 | SAMPLE_BITS_14;
    pub const Y14: i32 = GENERIC_Y | SAMPLE_BITS_14;

    pub const YUV444P16: i32 = GENERIC_YUV444 | SAMPLE_BITS_16;
    pub const YUV422P16: i32 = GENERIC_YUV422 | SAMPLE_BITS_16;
    pub const YUV420P16: i32 = GENERIC_YUV420 | SAMPLE_BITS_16;
    pub const Y16: i32 = GENERIC_Y | SAMPLE_BITS_16;

    pub const YUV444PS: i32 = GENERIC_YUV444 | SAMPLE_BITS_32;
    pub const YUV422PS: i32 = GENERIC_YUV422 | SAMPLE_BITS_32;
    pub const YUV420PS: i32 = GENERIC_YUV420 | SAMPLE_BITS_32;
    pub const Y32: i32 = GENERIC_Y | SAMPLE_BITS_32;

    pub const BGR48: i32 = RGB_TYPE | BGR | INTERLEAVED | SAMPLE_BITS_16;
    pub const BGR64: i32 = RGBA_TYPE | BGR | INTERLEAVED | SAMPLE_BITS_16;

    pub const RGBP: i32 = GENERIC_RGBP | SAMPLE_BITS_8;
    pub const RGBP10: i32 = GENERIC_RGBP | SAMPLE_BITS_10;
    pub const RGBP12: i32 = GENERIC_RGBP | SAMPLE_BITS_12;
    pub const RGBP14: i32 = GENERIC_RGBP | SAMPLE_BITS_14;
    pub const RGBP16: i32 = GENERIC_RGBP | SAMPLE_BITS_16;
    pub const RGBPS: i32 = GENERIC_RGBP | SAMPLE_BITS_32;

    pub const RGBAP: i32 = GENERIC_RGBAP | SAMPLE_BITS_8;
    pub const RGBAP10: i32 = GENERIC_RGBAP | SAMPLE_BITS_10;
    pub const RGBAP12: i32 = GENERIC_RGBAP | SAMPLE_BITS_12;
    pub const RGBAP16: i32 = GENERIC_RGBAP | SAMPLE_BITS_16;
    pub const RGBAPS: i32 = GENERIC_RGBAP | SAMPLE_BITS_32;

    pub const YUVA444: i32 = GENERIC_YUVA444 | SAMPLE_BITS_8;
    pub const YUVA422: i32 = GENERIC_YUVA422 | SAMPLE_BITS_8;
    pub const YUVA420: i32 = GENERIC_YUVA420 | SAMPLE_BITS_8;

    pub const YUVA444P10: i32 = GENERIC_YUVA444 | SAMPLE_BITS_10;
    pub const YUVA422P10: i32 = GENERIC_YUVA422 | SAMPLE_BITS_10;
    pub const YUVA420P10: i32 = GENERIC_YUVA420 | SAMPLE_BITS_10;

    pub const YUVA444P12: i32 = GENERIC_YUVA444 | SAMPLE_BITS_12;
    pub const YUVA422P12: i32 = GENERIC_YUVA422 | SAMPLE_BITS_12;
    pub const YUVA420P12: i32 = GENERIC_YUVA420 | SAMPLE_BITS_12;

    pub const YUVA444P14: i32 = GENERIC_YUVA444 | SAMPLE_BITS_14;
    pub const YUVA422P14: i32 = GENERIC_YUVA422 | SAMPLE_BITS_14;
    pub const YUVA420P14: i32 = GENERIC_YUVA420 | SAMPLE_BITS_14;

    pub const YUVA444P16: i32 = GENERIC_YUVA444 | SAMPLE_BITS_16;
    pub const YUVA422P16: i32 = GENERIC_YUVA422 | SAMPLE_BITS_16;
    pub const YUVA420P16: i32 = GENERIC_YUVA420 | SAMPLE_BITS_16;

    pub const YUVA444PS: i32 = GENERIC_YUVA444 | SAMPLE_BITS_32;
    pub const YUVA422PS: i32 = GENERIC_YUVA422 | SAMPLE_BITS_32;
    pub const YUVA420PS: i32 = GENERIC_YUVA420 | SAMPLE_BITS_32;
}

/// `AVS_IT_*` image-type flags (`AvsImageTypeFlags`).
pub mod image_type {
    pub const BFF: i32 = 1 << 0;
    pub const TFF: i32 = 1 << 1;
    pub const FIELDBASED: i32 = 1 << 2;
    pub const HAS_CHANNELMASK: i32 = 1 << 3;
}

/// `AVS_PROPTYPE_*` frame-property types (`enum` in avisynth_c.h).
pub mod proptype {
    pub const UNSET: u8 = b'u';
    pub const INT: u8 = b'i';
    pub const FLOAT: u8 = b'f';
    pub const DATA: u8 = b's';
    pub const CLIP: u8 = b'c';
    pub const FRAME: u8 = b'v';
}

/// `AVISYNTH_FRAMEPROP_*` (`avisynth_flags` AVOption bits).
pub const AVISYNTH_FRAMEPROP_FIELD_ORDER: u32 = 1 << 0;
pub const AVISYNTH_FRAMEPROP_RANGE: u32 = 1 << 1;
pub const AVISYNTH_FRAMEPROP_PRIMARIES: u32 = 1 << 2;
pub const AVISYNTH_FRAMEPROP_TRANSFER: u32 = 1 << 3;
pub const AVISYNTH_FRAMEPROP_MATRIX: u32 = 1 << 4;
pub const AVISYNTH_FRAMEPROP_CHROMA_LOCATION: u32 = 1 << 5;
pub const AVISYNTH_FRAMEPROP_SAR: u32 = 1 << 6;
/// `AVISYNTH_FRAMEPROP_DEFAULT` (everything but SAR).
pub const AVISYNTH_FRAMEPROP_DEFAULT: u32 = AVISYNTH_FRAMEPROP_FIELD_ORDER
    | AVISYNTH_FRAMEPROP_RANGE
    | AVISYNTH_FRAMEPROP_PRIMARIES
    | AVISYNTH_FRAMEPROP_TRANSFER
    | AVISYNTH_FRAMEPROP_MATRIX
    | AVISYNTH_FRAMEPROP_CHROMA_LOCATION;

/// `AVS_VideoInfo` (layout identical to the C struct, `avs_c/avisynth_c.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct AviSynthVideoInfo {
    pub width: i32,
    pub height: i32,
    pub fps_numerator: u32,
    pub fps_denominator: u32,
    pub num_frames: i32,
    pub pixel_type: i32,
    pub audio_samples_per_second: i32,
    pub sample_type: i32,
    pub num_audio_samples: i64,
    pub nchannels: i32,
    pub image_type: i32,
}

/// `avs_has_video` (inline): `width != 0`.
#[inline]
#[must_use]
pub fn avs_has_video(vi: &AviSynthVideoInfo) -> bool {
    vi.width != 0
}

/// `avs_has_audio` (inline): `audio_samples_per_second != 0`.
#[inline]
#[must_use]
pub fn avs_has_audio(vi: &AviSynthVideoInfo) -> bool {
    vi.audio_samples_per_second != 0
}

/// `avs_is_field_based` (inline): `image_type & AVS_IT_FIELDBASED`.
#[inline]
#[must_use]
pub fn avs_is_field_based(vi: &AviSynthVideoInfo) -> bool {
    vi.image_type & image_type::FIELDBASED != 0
}

/// `avs_is_bff` (inline): `image_type & AVS_IT_BFF`.
#[inline]
#[must_use]
pub fn avs_is_bff(vi: &AviSynthVideoInfo) -> bool {
    vi.image_type & image_type::BFF != 0
}

/// `avs_is_tff` (inline): `image_type & AVS_IT_TFF`.
#[inline]
#[must_use]
pub fn avs_is_tff(vi: &AviSynthVideoInfo) -> bool {
    vi.image_type & image_type::TFF != 0
}

/// `avs_bytes_per_channel_sample` (inline).
#[inline]
#[must_use]
pub fn avs_bytes_per_channel_sample(vi: &AviSynthVideoInfo) -> i32 {
    match vi.sample_type {
        sample_type::INT8 => 1,
        sample_type::INT16 => 2,
        sample_type::INT24 => 3,
        sample_type::INT32 => 4,
        sample_type::FLOAT => 4,
        _ => 0,
    }
}

/// `AVS_Value` type tags (`enum` in avisynth_c.h).
pub mod value_type {
    pub const UNDEFINED: u8 = b'v';
    pub const BOOL: u8 = b'b';
    pub const INT: u8 = b'i';
    pub const LONG: u8 = b'l';
    pub const FLOAT: u8 = b'f';
    pub const DOUBLE: u8 = b'd';
    pub const STRING: u8 = b's';
    pub const CLIP: u8 = b'c';
    pub const FUNCTION: u8 = b'n';
    pub const ARRAY: u8 = b'a';
    pub const ERROR: u8 = b'e';
}

/// Owned model of the C `AVS_Value` fat pointer. The demuxer only builds
/// strings/bools/arrays and tests the clip/error tags; the payload is kept
/// owned so no lifetime escapes the call.
#[derive(Debug, Clone, PartialEq)]
pub struct AvsValue {
    pub type_: u8,
    pub array_size: i16,
    pub d: AvsValueData,
}

/// Payload of [`AvsValue`]. (No `Eq`: the payload holds `f32`/`f64`.)
#[derive(Debug, Clone, PartialEq)]
pub enum AvsValueData {
    Void,
    Bool(u8),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    /// String / error message bytes (C stores a borrowed `const char *`).
    String(String),
    Clip(AvsHandle),
    Array(Vec<AvsValue>),
    Function(AvsHandle),
}

impl AvsValue {
    /// `avs_void`.
    #[must_use]
    pub const fn void() -> Self {
        Self {
            type_: value_type::UNDEFINED,
            array_size: 0,
            d: AvsValueData::Void,
        }
    }

    /// `avs_new_value_string`: `type = 's'`, payload the (owned) string.
    #[must_use]
    pub fn string(s: &str) -> Self {
        Self {
            type_: value_type::STRING,
            array_size: 0,
            d: AvsValueData::String(s.to_string()),
        }
    }

    /// `avs_new_value_bool`: `type = 'b'`, payload normalised to 0/1.
    #[must_use]
    pub fn bool_(v: i32) -> Self {
        Self {
            type_: value_type::BOOL,
            array_size: 0,
            d: AvsValueData::Bool(if v == 0 { 0 } else { 1 }),
        }
    }

    /// `avs_new_value_array`: `type = 'a'`, `array_size = (short)size`.
    #[must_use]
    pub fn array(items: Vec<AvsValue>) -> Self {
        let array_size = items.len() as i16;
        Self {
            type_: value_type::ARRAY,
            array_size,
            d: AvsValueData::Array(items),
        }
    }

    /// `avs_is_error`: `type == 'e'`.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.type_ == value_type::ERROR
    }

    /// `avs_as_error`: the error string payload.
    #[must_use]
    pub fn as_error(&self) -> Option<&str> {
        match &self.d {
            AvsValueData::String(s) => Some(s),
            _ => None,
        }
    }

    /// `avs_is_clip`: `type == 'c'`.
    #[must_use]
    pub fn is_clip(&self) -> bool {
        self.type_ == value_type::CLIP
    }

    /// The clip handle payload (`avs_take_clip` input).
    #[must_use]
    pub fn clip(&self) -> Option<AvsHandle> {
        match &self.d {
            AvsValueData::Clip(c) => Some(*c),
            _ => None,
        }
    }
}

/// Opaque handle to an AviSynth C API object (`AVS_ScriptEnvironment *`,
/// `AVS_Clip *`, `AVS_VideoFrame *`). The library implementation owns the
/// object; the demuxer only passes the handle around.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AvsHandle(pub usize);

/// Opaque frame-property map (C `AVS_Map`). The demuxer only passes it to
/// `avs_prop_get_type` / `avs_prop_get_int`; the concrete contents are
/// library-owned. The mock library uses the `BTreeMap` directly.
#[derive(Debug, Default, Clone)]
pub struct AvsMap {
    pub props: BTreeMap<String, i64>,
}

/// The 28 function pointers FFmpeg resolves from `libavisynth`
/// (`AVSC_NO_DECLSPEC` + `LOAD_AVS_FUNC`). All methods are `&self`; the
/// implementation owns the C objects. Object-safe so it can be boxed.
pub trait AviSynthLibrary: Send {
    fn avs_bit_blt(
        &self,
        env: AvsHandle,
        dstp: *mut u8,
        dst_pitch: i32,
        srcp: *const u8,
        src_pitch: i32,
        row_size: i32,
        height: i32,
    );
    fn avs_clip_get_error(&self, clip: AvsHandle) -> Option<&str>;
    fn avs_check_version(&self, env: AvsHandle, version: i32) -> i32;
    fn avs_create_script_environment(&self, version: i32) -> Option<AvsHandle>;
    fn avs_delete_script_environment(&self, env: AvsHandle);
    fn avs_get_audio(&self, clip: AvsHandle, buf: *mut u8, start: i64, count: i64) -> i32;
    fn avs_get_channel_mask(&self, vi: &AviSynthVideoInfo) -> u32;
    fn avs_get_error(&self, env: AvsHandle) -> Option<&str>;
    fn avs_get_frame(&self, clip: AvsHandle, n: i32) -> Option<AvsHandle>;
    fn avs_get_version(&self, clip: AvsHandle) -> i32;
    fn avs_get_video_info(&self, clip: AvsHandle) -> &AviSynthVideoInfo;
    fn avs_invoke(
        &self,
        env: AvsHandle,
        name: &str,
        args: &AvsValue,
        arg_names: *const *const u8,
    ) -> AvsValue;
    fn avs_is_color_space(&self, vi: &AviSynthVideoInfo, c_space: i32) -> i32;
    fn avs_release_clip(&self, clip: AvsHandle);
    fn avs_release_value(&self, value: &AvsValue);
    fn avs_release_video_frame(&self, frame: AvsHandle);
    fn avs_take_clip(&self, value: &AvsValue, env: AvsHandle) -> Option<AvsHandle>;
    fn avs_bits_per_pixel(&self, vi: &AviSynthVideoInfo) -> i32;
    fn avs_get_height_p(&self, frame: AvsHandle, plane: i32) -> i32;
    fn avs_get_pitch_p(&self, frame: AvsHandle, plane: i32) -> i32;
    fn avs_get_read_ptr_p(&self, frame: AvsHandle, plane: i32) -> *const u8;
    fn avs_get_row_size_p(&self, frame: AvsHandle, plane: i32) -> i32;
    fn avs_is_planar_rgb(&self, vi: &AviSynthVideoInfo) -> i32;
    fn avs_is_planar_rgba(&self, vi: &AviSynthVideoInfo) -> i32;
    fn avs_get_frame_props_ro(&self, env: AvsHandle, frame: AvsHandle) -> &AvsMap;
    fn avs_prop_get_int(
        &self,
        env: AvsHandle,
        map: &AvsMap,
        key: &str,
        index: i32,
        error: &mut i32,
    ) -> i64;
    fn avs_prop_get_type(&self, env: AvsHandle, map: &AvsMap, key: &str) -> u8;
    fn avs_get_env_property(&self, env: AvsHandle, avs_aep_prop: i32) -> usize;
}

/// `avisynth_load_library`: the C `dlopen(AVISYNTH_LIB, RTLD_NOW | RTLD_LOCAL)`
/// plus the `dlsym` table. The crate forbids `unsafe_code`, so the FFI
/// boundary cannot be crossed; a failed load is reported exactly like the C
/// `dlopen` failure (`AVERROR_UNKNOWN`). Hosts inject a library with
/// [`AviSynthDemuxer::with_library`].
#[must_use]
pub fn load_library() -> Result<Box<dyn AviSynthLibrary>, i32> {
    Err(AVERROR_UNKNOWN)
}

/// `avpriv_set_pts_info(st, pts_wrap_bits, num, den)`: assigns the reduced
/// time base (and wrap bits) when the reduction is positive, otherwise
/// leaves the stream untouched.
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, pts_wrap_bits: i32, num: u32, den: u32) {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = pts_wrap_bits;
    }
}

/// The `switch (avs->vi->pixel_type)` body of `avisynth_create_stream_video`:
/// returns `(codecpar.format, planar)` or `None` for the unknown-colorspace
/// error path. `planar`: 0 packed, 1 YUV, 2 Y8, 3 Planar RGB, 4 YUVA,
/// 5 Planar RGBA.
fn pixel_type_to_format(pixel_type: i32) -> Option<(i32, u8)> {
    let (format, planar) = match pixel_type {
        // 10~16-bit YUV pix_fmts (AviSynth+)
        cs::YUV444P10 => (pix::AV_PIX_FMT_YUV444P10, 1),
        cs::YUV422P10 => (pix::AV_PIX_FMT_YUV422P10, 1),
        cs::YUV420P10 => (pix::AV_PIX_FMT_YUV420P10, 1),
        cs::YUV444P12 => (pix::AV_PIX_FMT_YUV444P12, 1),
        cs::YUV422P12 => (pix::AV_PIX_FMT_YUV422P12, 1),
        cs::YUV420P12 => (pix::AV_PIX_FMT_YUV420P12, 1),
        cs::YUV444P14 => (pix::AV_PIX_FMT_YUV444P14, 1),
        cs::YUV422P14 => (pix::AV_PIX_FMT_YUV422P14, 1),
        cs::YUV420P14 => (pix::AV_PIX_FMT_YUV420P14, 1),
        cs::YUV444P16 => (pix::AV_PIX_FMT_YUV444P16, 1),
        cs::YUV422P16 => (pix::AV_PIX_FMT_YUV422P16, 1),
        cs::YUV420P16 => (pix::AV_PIX_FMT_YUV420P16, 1),
        // 8~16-bit YUV pix_fmts with Alpha (AviSynth+)
        cs::YUVA444 => (pix::AV_PIX_FMT_YUVA444P, 4),
        cs::YUVA422 => (pix::AV_PIX_FMT_YUVA422P, 4),
        cs::YUVA420 => (pix::AV_PIX_FMT_YUVA420P, 4),
        cs::YUVA444P10 => (pix::AV_PIX_FMT_YUVA444P10, 4),
        cs::YUVA422P10 => (pix::AV_PIX_FMT_YUVA422P10, 4),
        cs::YUVA420P10 => (pix::AV_PIX_FMT_YUVA420P10, 4),
        cs::YUVA422P12 => (pix::AV_PIX_FMT_YUVA422P12, 4),
        cs::YUVA444P16 => (pix::AV_PIX_FMT_YUVA444P16, 4),
        cs::YUVA422P16 => (pix::AV_PIX_FMT_YUVA422P16, 4),
        cs::YUVA420P16 => (pix::AV_PIX_FMT_YUVA420P16, 4),
        // Planar RGB pix_fmts (AviSynth+)
        cs::RGBP => (pix::AV_PIX_FMT_GBRP, 3),
        cs::RGBP10 => (pix::AV_PIX_FMT_GBRP10, 3),
        cs::RGBP12 => (pix::AV_PIX_FMT_GBRP12, 3),
        cs::RGBP14 => (pix::AV_PIX_FMT_GBRP14, 3),
        cs::RGBP16 => (pix::AV_PIX_FMT_GBRP16, 3),
        // Single precision floating point Planar RGB (AviSynth+)
        cs::RGBPS => (pix::AV_PIX_FMT_GBRPF32, 3),
        // Planar RGB pix_fmts with Alpha (AviSynth+)
        cs::RGBAP => (pix::AV_PIX_FMT_GBRAP, 5),
        cs::RGBAP10 => (pix::AV_PIX_FMT_GBRAP10, 5),
        cs::RGBAP12 => (pix::AV_PIX_FMT_GBRAP12, 5),
        cs::RGBAP16 => (pix::AV_PIX_FMT_GBRAP16, 5),
        // Single precision floating point Planar RGB with Alpha (AviSynth+)
        cs::RGBAPS => (pix::AV_PIX_FMT_GBRAPF32, 5),
        // 10~16-bit gray pix_fmts (AviSynth+)
        cs::Y10 => (pix::AV_PIX_FMT_GRAY10, 2),
        cs::Y12 => (pix::AV_PIX_FMT_GRAY12, 2),
        cs::Y14 => (pix::AV_PIX_FMT_GRAY14, 2),
        cs::Y16 => (pix::AV_PIX_FMT_GRAY16, 2),
        // Single precision floating point gray (AviSynth+)
        cs::Y32 => (pix::AV_PIX_FMT_GRAYF32, 2),
        // pix_fmts added in AviSynth 2.6
        cs::YV24 => (pix::AV_PIX_FMT_YUV444P, 1),
        cs::YV16 => (pix::AV_PIX_FMT_YUV422P, 1),
        cs::YV411 => (pix::AV_PIX_FMT_YUV411P, 1),
        cs::Y8 => (pix::AV_PIX_FMT_GRAY8, 2),
        // 16-bit packed RGB pix_fmts (AviSynth+)
        cs::BGR48 => (pix::AV_PIX_FMT_BGR48, 0),
        cs::BGR64 => (pix::AV_PIX_FMT_BGRA64, 0),
        // AviSynth 2.5 pix_fmts
        cs::BGR24 => (pix::AV_PIX_FMT_BGR24, 0),
        cs::BGR32 => (pix::AV_PIX_FMT_RGB32, 0),
        cs::YUY2 => (pix::AV_PIX_FMT_YUYV422, 0),
        cs::YV12 => (pix::AV_PIX_FMT_YUV420P, 1),
        cs::I420 => (pix::AV_PIX_FMT_YUV420P, 1),
        _ => return None,
    };
    Some((format, planar))
}

/// The `switch (planar)` body of `avisynth_create_stream_video`:
/// `(n_planes, planes)`.
fn planes_for_planar(planar: u8) -> (usize, &'static [i32]) {
    match planar {
        5 => (4, &[plane::G, plane::B, plane::R, plane::A]), // Planar RGB + Alpha
        4 => (4, &[plane::Y, plane::U, plane::V, plane::A]), // YUV + Alpha
        3 => (3, &[plane::G, plane::B, plane::R]),           // Planar RGB
        2 => (1, &[plane::Y]),                               // Y8
        1 => (3, &[plane::Y, plane::U, plane::V]),           // YUV
        _ => (1, &[0]),                                      // packed
    }
}

/// `PCM(format)` macro: the native-endian PCM codec id.
#[inline]
fn pcm(be: i32, le: i32) -> i32 {
    pix_fmt_ne(be, le)
}

/// The `switch (avs->vi->sample_type)` body of `avisynth_create_stream_audio`.
fn sample_type_to_codec_id(sample_type: i32) -> Option<i32> {
    match sample_type {
        sample_type::INT8 => Some(AV_CODEC_ID_PCM_U8),
        sample_type::INT16 => Some(pcm(AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE)),
        sample_type::INT24 => Some(pcm(AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24LE)),
        sample_type::INT32 => Some(pcm(AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE)),
        sample_type::FLOAT => Some(pcm(AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE)),
        _ => None,
    }
}

/// `_FieldBased` -> `AVFieldOrder` (C switch, default UNKNOWN).
fn field_order_from_prop(v: i64) -> i32 {
    match v {
        0 => field_order::PROGRESSIVE,
        1 => field_order::BB,
        2 => field_order::TT,
        _ => field_order::UNKNOWN,
    }
}

/// `_ColorRange` -> `AVColorRange` (C switch, default UNSPECIFIED).
fn color_range_from_prop(v: i64) -> i32 {
    match v {
        0 => color::RANGE_JPEG,
        1 => color::RANGE_MPEG,
        _ => color::RANGE_UNSPECIFIED,
    }
}

/// `_Primaries` -> `AVColorPrimaries` (C switch, default UNSPECIFIED).
fn primaries_from_prop(v: i64) -> i32 {
    match v {
        1 => color::PRIM_BT709,
        2 => color::PRIM_UNSPECIFIED,
        4 => color::PRIM_BT470M,
        5 => color::PRIM_BT470BG,
        6 => color::PRIM_SMPTE170M,
        7 => color::PRIM_SMPTE240M,
        8 => color::PRIM_FILM,
        9 => color::PRIM_BT2020,
        10 => color::PRIM_SMPTEST428_1,
        11 => color::PRIM_SMPTE431,
        12 => color::PRIM_SMPTE432,
        22 => color::PRIM_JPEG,
        _ => color::PRIM_UNSPECIFIED,
    }
}

/// `AVColorTransferCharacteristic` values 6/7 are missing from the crate's
/// `codec_par::color` module (`TRC_SMPTE170M` / `TRC_SMPTE240M`); the C
/// switch uses them, so they are defined here with their ABI values.
const TRC_SMPTE170M: i32 = 6;
const TRC_SMPTE240M: i32 = 7;

/// `_Transfer` -> `AVColorTransferCharacteristic` (C switch, default
/// UNSPECIFIED).
fn transfer_from_prop(v: i64) -> i32 {
    match v {
        1 => color::TRC_BT709,
        2 => color::TRC_UNSPECIFIED,
        4 => color::TRC_BT470M,
        5 => color::TRC_BT470BG,
        6 => TRC_SMPTE170M,
        7 => TRC_SMPTE240M,
        8 => color::TRC_LINEAR,
        9 => color::TRC_LOG100,
        10 => color::TRC_LOG316,
        11 => color::TRC_IEC61966_2_4,
        12 => color::TRC_BT1361E,
        13 => color::TRC_IEC61966_2_1,
        14 => color::TRC_BT2020_10,
        15 => color::TRC_BT2020_12,
        16 => color::TRC_SMPTE2084,
        17 => color::TRC_SMPTEST428_1,
        18 => color::TRC_ARIB_STD_B67,
        _ => color::TRC_UNSPECIFIED,
    }
}

/// `_Matrix` -> `AVColorSpace` (C switch, default UNSPECIFIED).
fn matrix_from_prop(v: i64) -> i32 {
    match v {
        0 => color::SPC_RGB,
        1 => color::SPC_BT709,
        2 => color::SPC_UNSPECIFIED,
        4 => color::SPC_FCC,
        5 => color::SPC_BT470BG,
        6 => color::SPC_SMPTE170M,
        7 => color::SPC_SMPTE240M,
        8 => color::SPC_YCGCO,
        9 => color::SPC_BT2020_NCL,
        10 => color::SPC_BT2020_CL,
        11 => color::SPC_SMPTE2085,
        12 => color::SPC_CHROMA_DERIVED_NCL,
        13 => color::SPC_CHROMA_DERIVED_CL,
        14 => color::SPC_ICTCP,
        _ => color::SPC_UNSPECIFIED,
    }
}

/// `_ChromaLocation` -> `AVChromaLocation` (C switch, default UNSPECIFIED).
fn chroma_location_from_prop(v: i64) -> i32 {
    match v {
        0 => color::CHROMA_LOC_LEFT,
        1 => color::CHROMA_LOC_CENTER,
        2 => color::CHROMA_LOC_TOPLEFT,
        3 => color::CHROMA_LOC_TOP,
        4 => color::CHROMA_LOC_BOTTOMLEFT,
        5 => color::CHROMA_LOC_BOTTOM,
        _ => color::CHROMA_LOC_UNSPECIFIED,
    }
}

/// `AviSynthContext` (the C `priv_data`) plus the injected library.
///
/// The C struct keeps `const AVS_VideoInfo *vi` pointing at library-owned
/// immutable data; the port copies it into `vi` (the struct is `Copy`).
pub struct AviSynthDemuxer {
    /// `AviSynthLibrary.library` (the loaded function table).
    lib: Option<Box<dyn AviSynthLibrary>>,
    /// `AviSynthContext.env`.
    pub env: Option<AvsHandle>,
    /// `AviSynthContext.clip`.
    pub clip: Option<AvsHandle>,
    /// `AviSynthContext.vi` (copied from the library).
    pub vi: Option<AviSynthVideoInfo>,
    /// `AviSynthContext.n_planes`.
    pub n_planes: usize,
    /// `AviSynthContext.planes`.
    pub planes: &'static [i32],
    /// `AviSynthContext.curr_stream`.
    pub curr_stream: i32,
    /// `AviSynthContext.curr_frame`.
    pub curr_frame: i32,
    /// `AviSynthContext.curr_sample`.
    pub curr_sample: i64,
    /// `AviSynthContext.error`.
    pub error: i32,
    /// `AviSynthContext.flags` (`avisynth_flags` AVOption).
    pub flags: u32,
}

impl core::fmt::Debug for AviSynthDemuxer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AviSynthDemuxer")
            .field("lib", &self.lib.is_some())
            .field("env", &self.env)
            .field("clip", &self.clip)
            .field("vi", &self.vi)
            .field("n_planes", &self.n_planes)
            .field("planes", &self.planes)
            .field("curr_stream", &self.curr_stream)
            .field("curr_frame", &self.curr_frame)
            .field("curr_sample", &self.curr_sample)
            .field("error", &self.error)
            .field("flags", &self.flags)
            .finish()
    }
}

impl Default for AviSynthDemuxer {
    fn default() -> Self {
        Self {
            lib: None,
            env: None,
            clip: None,
            vi: None,
            n_planes: 0,
            planes: &[],
            curr_stream: 0,
            curr_frame: 0,
            curr_sample: 0,
            error: 0,
            flags: AVISYNTH_FRAMEPROP_DEFAULT,
        }
    }
}

impl AviSynthDemuxer {
    /// Zeroed `priv_data` (no library): `read_header` then fails with
    /// `AVERROR_UNKNOWN` exactly like a failed `dlopen`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Demuxer with an injected function table (the host's `dlopen`/
    /// `dlsym` equivalent).
    #[must_use]
    pub fn with_library(lib: Box<dyn AviSynthLibrary>) -> Self {
        Self {
            lib: Some(lib),
            ..Self::default()
        }
    }

    /// `avisynth_flags` AVOption setter.
    pub fn set_flags(&mut self, flags: u32) {
        self.flags = flags;
    }

    /// The injected library (panics if `read_header` was not reached through
    /// [`AviSynthDemuxer::with_library`]).
    fn library(&self) -> &dyn AviSynthLibrary {
        self.lib
            .as_deref()
            .expect("AviSynth library not loaded")
    }

    /// Reset the runtime state (the C `priv_data` is zeroed at open). The
    /// injected library and `flags` are host state and are preserved.
    fn reset_state(&mut self) {
        self.env = None;
        self.clip = None;
        self.vi = None;
        self.n_planes = 0;
        self.planes = &[];
        self.curr_stream = 0;
        self.curr_frame = 0;
        self.curr_sample = 0;
        self.error = 0;
    }

    /// `avisynth_context_create`.
    fn context_create(&mut self, _ctx: &mut AVFormatContext) -> Result<(), i32> {
        if self.lib.is_none() {
            // avisynth_load_library() failed (dlopen/dlsym).
            return Err(AVERROR_UNKNOWN);
        }
        let env = self.library().avs_create_script_environment(3);
        self.env = env;
        // C checks avs_get_error for NULL; the trait always resolves it.
        if let Some(env) = env {
            if let Some(error) = self.library().avs_get_error(env) {
                av_log(None, AV_LOG_ERROR, &format!("{error}\n"));
                return Err(AVERROR_UNKNOWN);
            }
        }
        Ok(())
    }

    /// `avisynth_context_destroy`.
    fn context_destroy(&mut self) {
        if let Some(clip) = self.clip.take() {
            self.library().avs_release_clip(clip);
        }
        if let Some(env) = self.env.take() {
            self.library().avs_delete_script_environment(env);
        }
    }

    /// `avisynth_create_stream_video`.
    fn create_stream_video(
        &mut self,
        ctx: &mut AVFormatContext,
        st_idx: usize,
    ) -> Result<(), i32> {
        let vi = *self.vi.as_ref().expect("video info");
        let st = &mut ctx.streams[st_idx];

        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_RAWVIDEO;
        st.codecpar.width = vi.width;
        st.codecpar.height = vi.height;

        st.avg_frame_rate = AVRational::new(vi.fps_numerator as i32, vi.fps_denominator as i32);
        st.start_time = 0;
        st.duration = i64::from(vi.num_frames);
        st.nb_frames = i64::from(vi.num_frames);
        // avpriv_set_pts_info(st, 32, fps_denominator, fps_numerator)
        set_pts_info(st, 32, vi.fps_denominator, vi.fps_numerator);

        let (format, planar) = match pixel_type_to_format(vi.pixel_type) {
            Some(x) => x,
            None => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("unknown AviSynth colorspace {}\n", vi.pixel_type),
                );
                self.error = 1;
                return Err(AVERROR_UNKNOWN);
            }
        };
        st.codecpar.format = format;

        let (n_planes, planes) = planes_for_planar(planar);
        self.n_planes = n_planes;
        self.planes = planes;

        self.apply_frame_props(st);
        Ok(())
    }

    /// The frame-property block of `avisynth_create_stream_video` (C
    /// `avs_get_version(clip) >= 9` branch plus the classic field-order
    /// fallback).
    fn apply_frame_props(&self, st: &mut rustmpeg_format_core::context::AVStream) {
        let vi = *self.vi.as_ref().expect("video info");
        let env = self.env.expect("env");
        let clip = self.clip.expect("clip");
        let lib = self.library();
        let mut error: i32 = 0;

        if lib.avs_get_version(clip) >= 9 {
            // C does not check the frame for NULL; the port skips the block.
            let Some(frame) = lib.avs_get_frame(clip, 0) else {
                return;
            };
            let avsmap = lib.avs_get_frame_props_ro(env, frame);

            /* Field order */
            if self.flags & AVISYNTH_FRAMEPROP_FIELD_ORDER != 0 {
                if lib.avs_prop_get_type(env, avsmap, "_FieldBased") == proptype::UNSET {
                    st.codecpar.field_order = field_order::UNKNOWN;
                } else {
                    st.codecpar.field_order = field_order_from_prop(
                        lib.avs_prop_get_int(env, avsmap, "_FieldBased", 0, &mut error),
                    );
                }
            }

            /* Color Range */
            if self.flags & AVISYNTH_FRAMEPROP_RANGE != 0 {
                if lib.avs_prop_get_type(env, avsmap, "_ColorRange") == proptype::UNSET {
                    st.codecpar.color_range = color::RANGE_UNSPECIFIED;
                } else {
                    st.codecpar.color_range = color_range_from_prop(
                        lib.avs_prop_get_int(env, avsmap, "_ColorRange", 0, &mut error),
                    );
                }
            }

            /* Color Primaries */
            if self.flags & AVISYNTH_FRAMEPROP_PRIMARIES != 0 {
                st.codecpar.color_primaries = primaries_from_prop(
                    lib.avs_prop_get_int(env, avsmap, "_Primaries", 0, &mut error),
                );
            }

            /* Color Transfer Characteristics */
            if self.flags & AVISYNTH_FRAMEPROP_TRANSFER != 0 {
                st.codecpar.color_trc = transfer_from_prop(
                    lib.avs_prop_get_int(env, avsmap, "_Transfer", 0, &mut error),
                );
            }

            /* Matrix coefficients */
            if self.flags & AVISYNTH_FRAMEPROP_MATRIX != 0 {
                if lib.avs_prop_get_type(env, avsmap, "_Matrix") == proptype::UNSET {
                    st.codecpar.color_space = color::SPC_UNSPECIFIED;
                } else {
                    st.codecpar.color_space = matrix_from_prop(
                        lib.avs_prop_get_int(env, avsmap, "_Matrix", 0, &mut error),
                    );
                }
            }

            /* Chroma Location */
            if self.flags & AVISYNTH_FRAMEPROP_CHROMA_LOCATION != 0 {
                if lib.avs_prop_get_type(env, avsmap, "_ChromaLocation") == proptype::UNSET {
                    st.codecpar.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
                } else {
                    st.codecpar.chroma_location = chroma_location_from_prop(
                        lib.avs_prop_get_int(env, avsmap, "_ChromaLocation", 0, &mut error),
                    );
                }
            }

            /* Sample aspect ratio */
            let (mut sar_num, mut sar_den) = (1i32, 1i32);
            if self.flags & AVISYNTH_FRAMEPROP_SAR != 0 {
                sar_num = lib
                    .avs_prop_get_int(env, avsmap, "_SARNum", 0, &mut error)
                    as i32;
                sar_den = lib
                    .avs_prop_get_int(env, avsmap, "_SARDen", 0, &mut error)
                    as i32;
                st.sample_aspect_ratio = AVRational::new(sar_num, sar_den);
            }

            lib.avs_release_video_frame(frame);
        } else {
            st.codecpar.field_order = field_order::UNKNOWN;
            /* AviSynth works with frame-based video, detecting field order can
             * only work when avs_is_field_based returns 'false'. */
            av_log(
                None,
                AV_LOG_TRACE,
                &format!("avs_is_field_based: {}\n", avs_is_field_based(&vi) as i32),
            );
            if !avs_is_field_based(&vi) {
                if avs_is_tff(&vi) {
                    st.codecpar.field_order = field_order::TT;
                } else if avs_is_bff(&vi) {
                    st.codecpar.field_order = field_order::BB;
                }
            }
        }
    }

    /// `avisynth_create_stream_audio`.
    fn create_stream_audio(
        &mut self,
        ctx: &mut AVFormatContext,
        st_idx: usize,
    ) -> Result<(), i32> {
        let vi = *self.vi.as_ref().expect("video info");
        let clip = self.clip.expect("clip");
        let st = &mut ctx.streams[st_idx];

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.sample_rate = vi.audio_samples_per_second;
        st.codecpar.ch_layout.nb_channels = vi.nchannels;
        st.duration = vi.num_audio_samples;
        // avpriv_set_pts_info(st, 64, 1, audio_samples_per_second)
        set_pts_info(st, 64, 1, vi.audio_samples_per_second as u32);

        if self.library().avs_get_version(clip) >= 10 {
            let mask = self.library().avs_get_channel_mask(&vi);
            // av_channel_layout_from_mask leaves the layout untouched on 0.
            if mask != 0 {
                st.codecpar.ch_layout = ChannelLayout::from_mask(u64::from(mask));
            }
        }

        match sample_type_to_codec_id(vi.sample_type) {
            Some(codec_id) => st.codecpar.codec_id = codec_id,
            None => {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("unknown AviSynth sample type {}\n", vi.sample_type),
                );
                self.error = 1;
                return Err(AVERROR_UNKNOWN);
            }
        }
        Ok(())
    }

    /// `avisynth_create_stream`.
    fn create_stream(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        let vi = *self.vi.as_ref().expect("video info");
        let mut id = 0;
        if avs_has_video(&vi) {
            ctx.new_stream();
            let idx = ctx.streams.len() - 1;
            ctx.streams[idx].id = id;
            id += 1;
            self.create_stream_video(ctx, idx)?;
        }
        if avs_has_audio(&vi) {
            ctx.new_stream();
            let idx = ctx.streams.len() - 1;
            ctx.streams[idx].id = id;
            id += 1;
            self.create_stream_audio(ctx, idx)?;
        }
        Ok(())
    }

    /// `avisynth_open_file`.
    fn open_file(&mut self, ctx: &mut AVFormatContext) -> Result<(), i32> {
        self.context_create(ctx)?;

        let env = self.env.expect("env");
        let check = self.library().avs_check_version(env, 7);
        let val = if check == 0 {
            // Pre-interface-7: Import(filename, utf8=true)
            let args = AvsValue::array(vec![
                AvsValue::string(&ctx.url),
                AvsValue::bool_(1), // filename is in UTF-8
            ]);
            self.library().avs_invoke(env, "Import", &args, core::ptr::null())
        } else {
            self.library().avs_invoke(
                env,
                "Import",
                &AvsValue::string(&ctx.url),
                core::ptr::null(),
            )
        };

        if val.is_error() {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("{}\n", val.as_error().unwrap_or_default()),
            );
            self.context_destroy();
            return Err(AVERROR_UNKNOWN);
        }
        if !val.is_clip() {
            av_log(
                None,
                AV_LOG_ERROR,
                "AviSynth script did not return a clip\n",
            );
            self.context_destroy();
            return Err(AVERROR_UNKNOWN);
        }

        let clip = match self.library().avs_take_clip(&val, env) {
            Some(c) => c,
            // C would crash on the NULL clip; report it instead.
            None => {
                self.context_destroy();
                return Err(AVERROR_UNKNOWN);
            }
        };
        self.clip = Some(clip);
        let vi = *self.library().avs_get_video_info(clip);
        self.vi = Some(vi);

        /* On Windows, FFmpeg supports AviSynth interface version 6 or higher.
         * This includes AviSynth 2.6 RC1 or higher, and AviSynth+ r1718 or
         * higher, and excludes 2.5 and the 2.6 alphas. */
        if self.library().avs_get_version(clip) < 6 {
            av_log(
                None,
                AV_LOG_ERROR,
                "AviSynth version is too old. Please upgrade to either AviSynth 2.6 >= RC1 or AviSynth+ >= r1718.\n",
            );
            self.context_destroy();
            return Err(AVERROR_UNKNOWN);
        }

        /* Release the AVS_Value as it will go out of scope. */
        self.library().avs_release_value(&val);

        if let Err(ret) = self.create_stream(ctx) {
            self.context_destroy();
            return Err(ret);
        }
        Ok(())
    }

    /// `avisynth_next_stream` (the C `pkt` parameter is unused).
    fn next_stream(&mut self, ctx: &mut AVFormatContext) -> (i32, i32) {
        self.curr_stream = self.curr_stream.wrapping_add(1);
        self.curr_stream %= ctx.streams.len() as i32;
        let st = &ctx.streams[self.curr_stream as usize];
        let discard = if st.discard == discard::ALL { 1 } else { 0 };
        (self.curr_stream, discard)
    }

    /// `avisynth_read_packet_video`.
    fn read_packet_video(
        &mut self,
        _ctx: &mut AVFormatContext,
        discard: i32,
    ) -> Result<AVPacket, i32> {
        let vi = *self.vi.as_ref().expect("video info");

        if self.curr_frame >= vi.num_frames {
            return Err(AVERROR_EOF);
        }

        /* This must happen even if the stream is discarded to prevent desync. */
        let n = self.curr_frame;
        self.curr_frame += 1;
        if discard != 0 {
            return Ok(AVPacket::default());
        }

        let bits = self.library().avs_bits_per_pixel(&vi);

        /* Without the cast to int64_t, calculation overflows at about 9k x 9k
         * resolution. */
        let size = ((i64::from(vi.width) * i64::from(vi.height)) * i64::from(bits)) / 8;
        // C: pkt->size is int.
        let size = size as i32;
        if size == 0 {
            return Err(AVERROR_UNKNOWN);
        }

        let mut pkt = AVPacket::default();
        let ret = av_new_packet(&mut pkt, size);
        if ret < 0 {
            return Err(ret);
        }

        pkt.pts = i64::from(n);
        pkt.dts = i64::from(n);
        pkt.duration = 1;
        pkt.stream_index = self.curr_stream;

        let env = self.env.expect("env");
        let clip = self.clip.expect("clip");
        let frame = match self.library().avs_get_frame(clip, n) {
            Some(f) => f,
            // C dereferences the NULL frame; report it instead.
            None => {
                av_packet_unref(&mut pkt);
                return Err(AVERROR_UNKNOWN);
            }
        };
        if let Some(error) = self.library().avs_clip_get_error(clip) {
            av_log(None, AV_LOG_ERROR, &format!("{error}\n"));
            self.error = 1;
            // C leaks the frame here (no avs_release_video_frame).
            av_packet_unref(&mut pkt);
            return Err(AVERROR_UNKNOWN);
        }

        /* Flip RGB video. */
        let is_bgr = self.library().avs_is_color_space(&vi, cs::BGR) != 0
            || self
                .library()
                .avs_is_color_space(&vi, cs::BGR48)
                != 0
            || self
                .library()
                .avs_is_color_space(&vi, cs::BGR64)
                != 0;

        let mut dst_p = pkt.make_writable().as_mut_ptr();
        for &plane in &self.planes[..self.n_planes] {
            let mut src_p = self.library().avs_get_read_ptr_p(frame, plane);
            let mut pitch = self.library().avs_get_pitch_p(frame, plane);

            let rowsize = self.library().avs_get_row_size_p(frame, plane);
            let planeheight = self.library().avs_get_height_p(frame, plane);

            if is_bgr {
                src_p = src_p.wrapping_offset(i32::wrapping_mul(planeheight - 1, pitch) as isize);
                pitch = pitch.wrapping_neg();
            }

            self.library()
                .avs_bit_blt(env, dst_p, rowsize, src_p, pitch, rowsize, planeheight);
            dst_p = dst_p.wrapping_offset(i32::wrapping_mul(rowsize, planeheight) as isize);
        }

        self.library().avs_release_video_frame(frame);
        Ok(pkt)
    }

    /// `avisynth_read_packet_audio`.
    fn read_packet_audio(
        &mut self,
        _ctx: &mut AVFormatContext,
        discard: i32,
    ) -> Result<AVPacket, i32> {
        let vi = *self.vi.as_ref().expect("video info");

        if self.curr_sample >= vi.num_audio_samples {
            return Err(AVERROR_EOF);
        }

        let fps = AVRational::new(vi.fps_numerator as i32, vi.fps_denominator as i32);
        let samplerate = AVRational::new(vi.audio_samples_per_second, 1);

        // C: int samples; the int64_t expressions truncate at assignment.
        let samples = if avs_has_video(&vi) {
            if self.curr_frame < vi.num_frames {
                av_rescale_q(i64::from(self.curr_frame), samplerate, fps) - self.curr_sample
            } else {
                av_rescale_q(1, samplerate, fps)
            }
        } else {
            1000
        };
        let mut samples = samples as i32;

        /* After seeking, audio may catch up with video. */
        if samples <= 0 {
            // pkt->size = 0; pkt->data = NULL; return 0;
            return Ok(AVPacket::default());
        }

        if self.curr_sample + i64::from(samples) > vi.num_audio_samples {
            samples = (vi.num_audio_samples - self.curr_sample) as i32;
        }

        /* This must happen even if the stream is discarded to prevent desync. */
        let n = self.curr_sample;
        self.curr_sample += i64::from(samples);
        if discard != 0 {
            return Ok(AVPacket::default());
        }

        let size = avs_bytes_per_channel_sample(&vi)
            .wrapping_mul(samples)
            .wrapping_mul(vi.nchannels);
        if size == 0 {
            return Err(AVERROR_UNKNOWN);
        }

        let mut pkt = AVPacket::default();
        let ret = av_new_packet(&mut pkt, size);
        if ret < 0 {
            return Err(ret);
        }

        pkt.pts = n;
        pkt.dts = n;
        pkt.duration = i64::from(samples);
        pkt.stream_index = self.curr_stream;

        let clip = self.clip.expect("clip");
        let data = pkt.make_writable().as_mut_ptr();
        self.library()
            .avs_get_audio(clip, data, n, i64::from(samples));
        if let Some(error) = self.library().avs_clip_get_error(clip) {
            av_log(None, AV_LOG_ERROR, &format!("{error}\n"));
            self.error = 1;
            av_packet_unref(&mut pkt);
            return Err(AVERROR_UNKNOWN);
        }
        Ok(pkt)
    }

    /// `avisynth_read_seek` with the full C signature (`stream_index`,
    /// `flags`). The C ignores `flags`.
    pub fn read_seek_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_index: i32,
        timestamp: i64,
        _flags: i32,
    ) -> Result<(), i32> {
        if self.error != 0 {
            return Err(AVERROR_UNKNOWN);
        }

        let vi = *self.vi.as_ref().expect("video info");
        let fps = AVRational::new(vi.fps_numerator as i32, vi.fps_denominator as i32);
        let samplerate = AVRational::new(vi.audio_samples_per_second, 1);

        let st = &ctx.streams[stream_index as usize];
        if st.codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
            /* AviSynth frame counts are signed int. */
            if timestamp >= i64::from(vi.num_frames)
                || timestamp > i64::from(i32::MAX)
                || timestamp < 0
            {
                return Err(AVERROR_EOF);
            }
            self.curr_frame = timestamp as i32;
            if avs_has_audio(&vi) {
                self.curr_sample = av_rescale_q(timestamp, samplerate, fps);
            }
        } else {
            if timestamp >= vi.num_audio_samples || timestamp < 0 {
                return Err(AVERROR_EOF);
            }
            /* Force frame granularity for seeking. */
            if avs_has_video(&vi) {
                self.curr_frame = av_rescale_q(timestamp, fps, samplerate) as i32;
                self.curr_sample = av_rescale_q(i64::from(self.curr_frame), samplerate, fps);
            } else {
                self.curr_sample = timestamp;
            }
        }
        Ok(())
    }

    /// `avisynth_read_close` (the `dlclose` half is a no-op).
    fn read_close(&mut self) {
        if self.lib.is_some() {
            self.context_destroy();
        }
    }
}

impl InputFormat for AviSynthDemuxer {
    /// The C demuxer has no probe function.
    fn probe(&self, _data: &[u8]) -> i32 {
        0
    }

    fn name(&self) -> &'static str {
        "avisynth"
    }

    fn long_name(&self) -> &'static str {
        "AviSynth script"
    }

    /// `avisynth_read_header`.
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.reset_state();
        self.open_file(ctx)?;
        ctx.format_name = "avisynth".to_string();
        ctx.format_long_name = "AviSynth script".to_string();
        Ok(())
    }

    /// `avisynth_read_packet`.
    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        if self.error != 0 {
            return Err(AVERROR_UNKNOWN);
        }

        let vi = *self.vi.as_ref().expect("video info");

        /* If either stream reaches EOF, try to read the other one before
         * giving up. */
        let (st_idx, discard) = self.next_stream(ctx);
        let is_video = ctx.streams[st_idx as usize].codecpar.codec_type == AVMEDIA_TYPE_VIDEO;
        if is_video {
            let ret = self.read_packet_video(ctx, discard);
            if let Err(AVERROR_EOF) = ret {
                if avs_has_audio(&vi) {
                    let (_, discard) = self.next_stream(ctx);
                    return self.read_packet_audio(ctx, discard);
                }
            }
            ret
        } else {
            let ret = self.read_packet_audio(ctx, discard);
            if let Err(AVERROR_EOF) = ret {
                if avs_has_video(&vi) {
                    let (_, discard) = self.next_stream(ctx);
                    return self.read_packet_video(ctx, discard);
                }
            }
            ret
        }
    }

    /// `avisynth_read_seek` over stream 0 (the local trait has no
    /// `stream_index`); `by_bytes` models `AVSEEK_FLAG_BYTE`.
    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        by_bytes: bool,
    ) -> Result<(), i32> {
        let flags = if by_bytes { AVSEEK_FLAG_BYTE } else { 0 };
        self.read_seek_stream(ctx, 0, ts, flags)
    }

    /// `avisynth_read_close`.
    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.read_close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{
        AV_CODEC_ID_PCM_F32LE, AV_CODEC_ID_PCM_S16LE, AV_CODEC_ID_PCM_S24LE,
        AV_CODEC_ID_PCM_S32LE, AV_CODEC_ID_PCM_U8, AV_CODEC_ID_RAWVIDEO,
    };
    use rustmpeg_format_core::context::AVFormatContext;

    fn vi(pixel_type: i32) -> AviSynthVideoInfo {
        AviSynthVideoInfo {
            width: 16,
            height: 16,
            fps_numerator: 25,
            fps_denominator: 1,
            num_frames: 25,
            pixel_type,
            audio_samples_per_second: 44100,
            sample_type: sample_type::INT16,
            num_audio_samples: 44100,
            nchannels: 2,
            image_type: 0,
        }
    }

    #[test]
    fn colorspace_mapping_covers_every_switch_case() {
        let cases: &[(i32, i32, u8)] = &[
            (cs::YUV444P10, pix::AV_PIX_FMT_YUV444P10, 1),
            (cs::YUV422P10, pix::AV_PIX_FMT_YUV422P10, 1),
            (cs::YUV420P10, pix::AV_PIX_FMT_YUV420P10, 1),
            (cs::YUV444P12, pix::AV_PIX_FMT_YUV444P12, 1),
            (cs::YUV422P12, pix::AV_PIX_FMT_YUV422P12, 1),
            (cs::YUV420P12, pix::AV_PIX_FMT_YUV420P12, 1),
            (cs::YUV444P14, pix::AV_PIX_FMT_YUV444P14, 1),
            (cs::YUV422P14, pix::AV_PIX_FMT_YUV422P14, 1),
            (cs::YUV420P14, pix::AV_PIX_FMT_YUV420P14, 1),
            (cs::YUV444P16, pix::AV_PIX_FMT_YUV444P16, 1),
            (cs::YUV422P16, pix::AV_PIX_FMT_YUV422P16, 1),
            (cs::YUV420P16, pix::AV_PIX_FMT_YUV420P16, 1),
            (cs::YUVA444, pix::AV_PIX_FMT_YUVA444P, 4),
            (cs::YUVA422, pix::AV_PIX_FMT_YUVA422P, 4),
            (cs::YUVA420, pix::AV_PIX_FMT_YUVA420P, 4),
            (cs::YUVA444P10, pix::AV_PIX_FMT_YUVA444P10, 4),
            (cs::YUVA422P10, pix::AV_PIX_FMT_YUVA422P10, 4),
            (cs::YUVA420P10, pix::AV_PIX_FMT_YUVA420P10, 4),
            (cs::YUVA422P12, pix::AV_PIX_FMT_YUVA422P12, 4),
            (cs::YUVA444P16, pix::AV_PIX_FMT_YUVA444P16, 4),
            (cs::YUVA422P16, pix::AV_PIX_FMT_YUVA422P16, 4),
            (cs::YUVA420P16, pix::AV_PIX_FMT_YUVA420P16, 4),
            (cs::RGBP, pix::AV_PIX_FMT_GBRP, 3),
            (cs::RGBP10, pix::AV_PIX_FMT_GBRP10, 3),
            (cs::RGBP12, pix::AV_PIX_FMT_GBRP12, 3),
            (cs::RGBP14, pix::AV_PIX_FMT_GBRP14, 3),
            (cs::RGBP16, pix::AV_PIX_FMT_GBRP16, 3),
            (cs::RGBPS, pix::AV_PIX_FMT_GBRPF32, 3),
            (cs::RGBAP, pix::AV_PIX_FMT_GBRAP, 5),
            (cs::RGBAP10, pix::AV_PIX_FMT_GBRAP10, 5),
            (cs::RGBAP12, pix::AV_PIX_FMT_GBRAP12, 5),
            (cs::RGBAP16, pix::AV_PIX_FMT_GBRAP16, 5),
            (cs::RGBAPS, pix::AV_PIX_FMT_GBRAPF32, 5),
            (cs::Y10, pix::AV_PIX_FMT_GRAY10, 2),
            (cs::Y12, pix::AV_PIX_FMT_GRAY12, 2),
            (cs::Y14, pix::AV_PIX_FMT_GRAY14, 2),
            (cs::Y16, pix::AV_PIX_FMT_GRAY16, 2),
            (cs::Y32, pix::AV_PIX_FMT_GRAYF32, 2),
            (cs::YV24, pix::AV_PIX_FMT_YUV444P, 1),
            (cs::YV16, pix::AV_PIX_FMT_YUV422P, 1),
            (cs::YV411, pix::AV_PIX_FMT_YUV411P, 1),
            (cs::Y8, pix::AV_PIX_FMT_GRAY8, 2),
            (cs::BGR48, pix::AV_PIX_FMT_BGR48, 0),
            (cs::BGR64, pix::AV_PIX_FMT_BGRA64, 0),
            (cs::BGR24, pix::AV_PIX_FMT_BGR24, 0),
            (cs::BGR32, pix::AV_PIX_FMT_RGB32, 0),
            (cs::YUY2, pix::AV_PIX_FMT_YUYV422, 0),
            (cs::YV12, pix::AV_PIX_FMT_YUV420P, 1),
            (cs::I420, pix::AV_PIX_FMT_YUV420P, 1),
        ];
        for &(pixel_type, format, planar) in cases {
            assert_eq!(
                pixel_type_to_format(pixel_type),
                Some((format, planar)),
                "pixel_type {pixel_type:#x}"
            );
        }
        // Formats deliberately absent from the C switch (e.g. YUVA444P12,
        // YUVA*P14, YUV*PS, RGBAP14, YUV9, YAH) hit the error path.
        for absent in [
            cs::YUVA444P12,
            cs::YUVA422P12,
            cs::YUVA420P12,
            cs::YUVA444P14,
            cs::YUVA422P14,
            cs::YUVA420P14,
            cs::YUVA444PS,
            cs::YUV444PS,
            cs::YUV422PS,
            cs::YUV420PS,
            cs::GENERIC_RGBAP | cs::SAMPLE_BITS_14, // RGBAP14 (no constant; absent from switch)
            cs::YUV9,
            cs::UNKNOWN,
            0x1234_5678,
        ] {
            assert_eq!(pixel_type_to_format(absent), None, "absent {absent:#x}");
        }
    }

    #[test]
    fn plane_selection_matches_c_switch() {
        assert_eq!(planes_for_planar(0), (1, &[0i32][..]));
        assert_eq!(
            planes_for_planar(1),
            (3, &[plane::Y, plane::U, plane::V][..])
        );
        assert_eq!(planes_for_planar(2), (1, &[plane::Y][..]));
        assert_eq!(
            planes_for_planar(3),
            (3, &[plane::G, plane::B, plane::R][..])
        );
        assert_eq!(
            planes_for_planar(4),
            (4, &[plane::Y, plane::U, plane::V, plane::A][..])
        );
        assert_eq!(
            planes_for_planar(5),
            (4, &[plane::G, plane::B, plane::R, plane::A][..])
        );
        // C plane constants are bit flags.
        assert_eq!(plane::Y, 1);
        assert_eq!(plane::U, 2);
        assert_eq!(plane::V, 4);
        assert_eq!(plane::A, 16);
        assert_eq!(plane::R, 32);
        assert_eq!(plane::G, 64);
        assert_eq!(plane::B, 128);
    }

    #[test]
    fn sample_type_mapping() {
        assert_eq!(sample_type_to_codec_id(sample_type::INT8), Some(AV_CODEC_ID_PCM_U8));
        assert_eq!(
            sample_type_to_codec_id(sample_type::INT16),
            Some(pcm(AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_PCM_S16LE))
        );
        assert_eq!(
            sample_type_to_codec_id(sample_type::INT24),
            Some(pcm(AV_CODEC_ID_PCM_S24BE, AV_CODEC_ID_PCM_S24LE))
        );
        assert_eq!(
            sample_type_to_codec_id(sample_type::INT32),
            Some(pcm(AV_CODEC_ID_PCM_S32BE, AV_CODEC_ID_PCM_S32LE))
        );
        assert_eq!(
            sample_type_to_codec_id(sample_type::FLOAT),
            Some(pcm(AV_CODEC_ID_PCM_F32BE, AV_CODEC_ID_PCM_F32LE))
        );
        assert_eq!(sample_type_to_codec_id(0), None);
        assert_eq!(sample_type_to_codec_id(0x7fff_ffff), None);
    }

    #[test]
    fn frame_prop_value_mappings() {
        // _FieldBased
        assert_eq!(field_order_from_prop(0), field_order::PROGRESSIVE);
        assert_eq!(field_order_from_prop(1), field_order::BB);
        assert_eq!(field_order_from_prop(2), field_order::TT);
        assert_eq!(field_order_from_prop(3), field_order::UNKNOWN);
        // _ColorRange (0 = JPEG, 1 = MPEG)
        assert_eq!(color_range_from_prop(0), color::RANGE_JPEG);
        assert_eq!(color_range_from_prop(1), color::RANGE_MPEG);
        assert_eq!(color_range_from_prop(2), color::RANGE_UNSPECIFIED);
        // _Primaries
        assert_eq!(primaries_from_prop(1), color::PRIM_BT709);
        assert_eq!(primaries_from_prop(2), color::PRIM_UNSPECIFIED);
        assert_eq!(primaries_from_prop(4), color::PRIM_BT470M);
        assert_eq!(primaries_from_prop(5), color::PRIM_BT470BG);
        assert_eq!(primaries_from_prop(6), color::PRIM_SMPTE170M);
        assert_eq!(primaries_from_prop(7), color::PRIM_SMPTE240M);
        assert_eq!(primaries_from_prop(8), color::PRIM_FILM);
        assert_eq!(primaries_from_prop(9), color::PRIM_BT2020);
        assert_eq!(primaries_from_prop(10), color::PRIM_SMPTEST428_1);
        assert_eq!(primaries_from_prop(11), color::PRIM_SMPTE431);
        assert_eq!(primaries_from_prop(12), color::PRIM_SMPTE432);
        assert_eq!(primaries_from_prop(22), color::PRIM_JPEG);
        assert_eq!(primaries_from_prop(3), color::PRIM_UNSPECIFIED);
        // _Transfer
        assert_eq!(transfer_from_prop(1), color::TRC_BT709);
        assert_eq!(transfer_from_prop(2), color::TRC_UNSPECIFIED);
        assert_eq!(transfer_from_prop(4), color::TRC_BT470M);
        assert_eq!(transfer_from_prop(5), color::TRC_BT470BG);
        assert_eq!(transfer_from_prop(6), TRC_SMPTE170M);
        assert_eq!(transfer_from_prop(7), TRC_SMPTE240M);
        assert_eq!(transfer_from_prop(8), color::TRC_LINEAR);
        assert_eq!(transfer_from_prop(9), color::TRC_LOG100);
        assert_eq!(transfer_from_prop(10), color::TRC_LOG316);
        assert_eq!(transfer_from_prop(11), color::TRC_IEC61966_2_4);
        assert_eq!(transfer_from_prop(12), color::TRC_BT1361E);
        assert_eq!(transfer_from_prop(13), color::TRC_IEC61966_2_1);
        assert_eq!(transfer_from_prop(14), color::TRC_BT2020_10);
        assert_eq!(transfer_from_prop(15), color::TRC_BT2020_12);
        assert_eq!(transfer_from_prop(16), color::TRC_SMPTE2084);
        assert_eq!(transfer_from_prop(17), color::TRC_SMPTEST428_1);
        assert_eq!(transfer_from_prop(18), color::TRC_ARIB_STD_B67);
        assert_eq!(transfer_from_prop(3), color::TRC_UNSPECIFIED);
        // _Matrix
        assert_eq!(matrix_from_prop(0), color::SPC_RGB);
        assert_eq!(matrix_from_prop(1), color::SPC_BT709);
        assert_eq!(matrix_from_prop(2), color::SPC_UNSPECIFIED);
        assert_eq!(matrix_from_prop(4), color::SPC_FCC);
        assert_eq!(matrix_from_prop(5), color::SPC_BT470BG);
        assert_eq!(matrix_from_prop(6), color::SPC_SMPTE170M);
        assert_eq!(matrix_from_prop(7), color::SPC_SMPTE240M);
        assert_eq!(matrix_from_prop(8), color::SPC_YCGCO);
        assert_eq!(matrix_from_prop(9), color::SPC_BT2020_NCL);
        assert_eq!(matrix_from_prop(10), color::SPC_BT2020_CL);
        assert_eq!(matrix_from_prop(11), color::SPC_SMPTE2085);
        assert_eq!(matrix_from_prop(12), color::SPC_CHROMA_DERIVED_NCL);
        assert_eq!(matrix_from_prop(13), color::SPC_CHROMA_DERIVED_CL);
        assert_eq!(matrix_from_prop(14), color::SPC_ICTCP);
        assert_eq!(matrix_from_prop(3), color::SPC_UNSPECIFIED);
        // _ChromaLocation
        assert_eq!(chroma_location_from_prop(0), color::CHROMA_LOC_LEFT);
        assert_eq!(chroma_location_from_prop(1), color::CHROMA_LOC_CENTER);
        assert_eq!(chroma_location_from_prop(2), color::CHROMA_LOC_TOPLEFT);
        assert_eq!(chroma_location_from_prop(3), color::CHROMA_LOC_TOP);
        assert_eq!(chroma_location_from_prop(4), color::CHROMA_LOC_BOTTOMLEFT);
        assert_eq!(chroma_location_from_prop(5), color::CHROMA_LOC_BOTTOM);
        assert_eq!(
            chroma_location_from_prop(6),
            color::CHROMA_LOC_UNSPECIFIED
        );
    }

    #[test]
    fn inline_helpers() {
        let v = vi(cs::YV12);
        assert!(avs_has_video(&v));
        assert!(avs_has_audio(&v));
        assert!(!avs_is_field_based(&v));
        assert!(!avs_is_tff(&v));
        assert!(!avs_is_bff(&v));
        assert_eq!(avs_bytes_per_channel_sample(&v), 2);

        let mut v = v;
        v.image_type = image_type::FIELDBASED | image_type::TFF;
        assert!(avs_is_field_based(&v));
        assert!(avs_is_tff(&v));
        assert!(!avs_is_bff(&v));
        v.image_type = image_type::FIELDBASED | image_type::BFF;
        assert!(avs_is_bff(&v));
        assert!(!avs_is_tff(&v));

        for (st, bytes) in [
            (sample_type::INT8, 1),
            (sample_type::INT16, 2),
            (sample_type::INT24, 3),
            (sample_type::INT32, 4),
            (sample_type::FLOAT, 4),
            (0, 0),
        ] {
            let mut v = v;
            v.sample_type = st;
            assert_eq!(avs_bytes_per_channel_sample(&v), bytes);
        }

        let mut v = vi(cs::YV12);
        v.width = 0;
        assert!(!avs_has_video(&v));
        v.width = 16;
        v.audio_samples_per_second = 0;
        assert!(!avs_has_audio(&v));
    }

    #[test]
    fn set_pts_info_reduces_and_rejects_invalid() {
        let mut ctx = AVFormatContext::new("x.avs");
        ctx.new_stream();
        let st = &mut ctx.streams[0];
        // 25/1 fps -> time base 1/25, wrap bits 32.
        set_pts_info(st, 32, 1, 25);
        assert_eq!(st.time_base, AVRational::new(1, 25));
        assert_eq!(st.pts_wrap_bits, 32);
        // 30000/1001 -> reduced 30000/1001 (no common factor).
        set_pts_info(st, 32, 1001, 30000);
        assert_eq!(st.time_base, AVRational::new(1001, 30000));
        // 0 numerator is rejected, stream untouched.
        let tb = st.time_base;
        set_pts_info(st, 64, 0, 44100);
        assert_eq!(st.time_base, tb);
        assert_eq!(st.pts_wrap_bits, 32);
        // 1/44100 audio time base.
        set_pts_info(st, 64, 1, 44100);
        assert_eq!(st.time_base, AVRational::new(1, 44100));
        assert_eq!(st.pts_wrap_bits, 64);
    }

    #[test]
    fn avs_value_helpers() {
        let s = AvsValue::string("hello");
        assert_eq!(s.type_, value_type::STRING);
        assert_eq!(s.array_size, 0);
        assert!(!s.is_error());
        assert!(!s.is_clip());
        assert_eq!(s.as_error(), None);

        let e = AvsValue {
            type_: value_type::ERROR,
            array_size: 0,
            d: AvsValueData::String("boom".to_string()),
        };
        assert!(e.is_error());
        assert_eq!(e.as_error(), Some("boom"));

        let b = AvsValue::bool_(5);
        assert_eq!(b.type_, value_type::BOOL);
        assert_eq!(b.d, AvsValueData::Bool(1));
        let b0 = AvsValue::bool_(0);
        assert_eq!(b0.d, AvsValueData::Bool(0));

        let a = AvsValue::array(vec![s.clone(), b.clone()]);
        assert_eq!(a.type_, value_type::ARRAY);
        assert_eq!(a.array_size, 2);
        match &a.d {
            AvsValueData::Array(items) => {
                assert_eq!(items.len(), 2);
                assert_eq!(items[0], s);
                assert_eq!(items[1], b);
            }
            _ => panic!("array payload"),
        }

        let c = AvsValue {
            type_: value_type::CLIP,
            array_size: 0,
            d: AvsValueData::Clip(AvsHandle(0x1234)),
        };
        assert!(c.is_clip());
        assert_eq!(c.clip(), Some(AvsHandle(0x1234)));
        assert!(!c.is_error());
        assert_eq!(AvsValue::void().type_, value_type::UNDEFINED);
    }

    #[test]
    fn demuxer_defaults_and_loader() {
        let d = AviSynthDemuxer::new();
        assert_eq!(d.flags, AVISYNTH_FRAMEPROP_DEFAULT);
        assert_eq!(d.curr_stream, 0);
        assert_eq!(d.curr_frame, 0);
        assert_eq!(d.curr_sample, 0);
        assert_eq!(d.error, 0);
        assert!(d.env.is_none());
        assert!(d.clip.is_none());
        assert!(d.vi.is_none());
        assert_eq!(d.n_planes, 0);
        assert!(d.planes.is_empty());
        assert_eq!(load_library().err(), Some(AVERROR_UNKNOWN));
        assert_eq!(AVISYNTH_FRAMEPROP_DEFAULT, 0x3f);
        assert_eq!(AVISYNTH_FRAMEPROP_SAR, 1 << 6);
    }

    #[test]
    fn demuxer_without_library_fails_like_dlopen() {
        let mut d = AviSynthDemuxer::new();
        let mut ctx = AVFormatContext::new("x.avs");
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(&[]);
        assert_eq!(
            d.read_header(&mut ctx, &mut io),
            Err(AVERROR_UNKNOWN)
        );
        assert_eq!(d.name(), "avisynth");
        assert_eq!(d.long_name(), "AviSynth script");
        assert_eq!(d.probe(&[]), 0);
    }

    #[test]
    fn rawvideo_codec_id_constant() {
        assert_eq!(AV_CODEC_ID_RAWVIDEO, 13);
    }
}