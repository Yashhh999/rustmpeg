//! Port of `libavfilter/vsrc_testsrc.c` (FFmpeg release/9.1): the
//! miscellaneous test-source filters.
//!
//! Clean-room, literal port of the whole C file (2289 lines).  Every
//! function keeps its upstream name and shape; integer arithmetic uses
//! `wrapping_*` wherever C's `-fwrapv` wraps, and floating-point
//! expressions are transcribed in the exact source order (no FMA, no
//! reassociation — the oracle is built with `gcc -O2 -fwrapv
//! -ffp-contract=off`).
//!
//! # Layout / ownership differences (forced by safe Rust)
//!
//! * The C `AVFrame *` is replaced by the local [`Frame`] type: four
//!   owned plane `Vec<u8>` buffers plus `linesize[4]`, `width`, `height`
//!   and `format`.  The C pointer arithmetic (`data[p] + y*linesize + x`)
//!   becomes bounds-checked indexing; absent planes are empty `Vec`s
//!   (the C `data[p] == NULL` sentinel).  This keeps the crate's
//!   `#![forbid(unsafe_code)]` invariant while reproducing the C byte
//!   for byte.
//! * `AVFilterContext *ctx` is replaced by `&mut TestSourceContext`
//!   (the C `ctx->priv`); the only other context fields the file reads
//!   are `ctx->outputs[0]->format`, which the per-filter config methods
//!   take explicitly.  `ff_get_video_buffer()` / `av_frame_clone()`
//!   become [`Frame::alloc`] / [`Frame::deep_clone`].
//! * The C `TestSourceContext.picref` cache is `Option<Frame>`;
//!   `fill_picture_fn` / `fill_slice_fn` are `Option<fn(...)>`.
//! * `av_assert0` maps to `panic!` (crate convention).
//! * The C `AVOption` tables are not ported as runtime option machinery;
//!   [`TestSourceContext::new`] seeds the upstream defaults and the
//!   per-filter constructors wire the fill function.  Option parsing
//!   lives in the graph/CLI layer.
//!
//! # Oracle
//!
//! `tests/oracle_filter_vsrc_testsrc.rs` replays the transcript produced
//! by a C harness that `#include`s the **verbatim** upstream
//! `vsrc_testsrc.c` and links the release/9.1 static
//! `libavfilter`/`libavutil` (`gcc -O2 -fwrapv -ffp-contract=off`).
//! Every plane of every generated frame is compared byte-for-byte (small
//! frames as hex, the 4096x4096 `allyuv`/`allrgb` frames as a 64-bit
//! FNV-1a hash plus samples).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    clippy::unreadable_literal,
    clippy::excessive_precision
)]

use rustmpeg_util::imgutils::{av_image_fill_linesizes, av_pix_fmt_count_planes};
use rustmpeg_util::mathematics::{av_rescale, av_rescale_q, av_rescale_rnd, AvRounding};
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::xga_font_data::avpriv_vga16_font_get;

use crate::drawutils::{
    ff_blend_mask, ff_blend_rectangle, ff_draw_color, ff_draw_init, ff_draw_round_to_sub,
    ff_draw_supported_pixel_formats, ff_fill_rectangle, ff_fill_ayuv_map, ff_fill_rgba_map,
    FFDrawColor, FFDrawContext,
};

// ------------------------------------------------------------------ constants

/// `AV_TIME_BASE_Q` (libavutil/mathematics.h).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;
/// `AVERROR(ENOMEM)`.
#[allow(dead_code)]
const ENOMEM: i32 = -12;

/// `AV_FRAME_FLAG_KEY` (libavutil/frame.h).
const AV_FRAME_FLAG_KEY: i32 = 1 << 0;
/// `AV_FRAME_FLAG_INTERLACED` (libavutil/frame.h).
const AV_FRAME_FLAG_INTERLACED: i32 = 1 << 1;
/// `AV_PICTURE_TYPE_I` (libavutil/pixfmt.h).
const AV_PICTURE_TYPE_I: i32 = 1;

/// `GRADIENT_SIZE` (vsrc_testsrc.c).
const GRADIENT_SIZE: i32 = 6 * 256;

// `AVPixelFormat` values missing from the util crate's exported `pub const`
// subset (pixfmt.rs).  Numeric values are the release/9.1 enum.
#[allow(dead_code)]
const AV_PIX_FMT_0BGR: i32 = 120;
#[allow(dead_code)]
const AV_PIX_FMT_RGB0: i32 = 119;
#[allow(dead_code)]
const AV_PIX_FMT_BGR0: i32 = 121;
const AV_PIX_FMT_BGR444: i32 = 52;
const AV_PIX_FMT_RGB444: i32 = 53;
const AV_PIX_FMT_BGR555: i32 = 42;
const AV_PIX_FMT_BGR565: i32 = 40;
const AV_PIX_FMT_BGR48LE: i32 = 58;
const AV_PIX_FMT_RGBA64LE: i32 = 105;
const AV_PIX_FMT_BGRA64LE: i32 = 107;
const AV_PIX_FMT_GBRP9LE: i32 = 73;
const AV_PIX_FMT_GBRP12LE: i32 = 135;
const AV_PIX_FMT_GBRAP12LE: i32 = 161;
const AV_PIX_FMT_GBRP14LE: i32 = 137;
const AV_PIX_FMT_GBRAP14LE: i32 = 226;
#[allow(dead_code)]
const AV_PIX_FMT_GBRPF32LE: i32 = 175;
const AV_PIX_FMT_X2RGB10LE: i32 = 193;
const AV_PIX_FMT_X2BGR10LE: i32 = 195;
const AV_PIX_FMT_YUV444P9LE: i32 = 66;
const AV_PIX_FMT_YUV444P12LE: i32 = 131;
const AV_PIX_FMT_YUV444P14LE: i32 = 133;
const AV_PIX_FMT_YUV444P16LE: i32 = 49;
const AV_PIX_FMT_VYU444: i32 = 230;
const AV_PIX_FMT_YUVA444P9LE: i32 = 85;
const AV_PIX_FMT_YUVA444P10LE: i32 = 91;
const AV_PIX_FMT_YUVA444P12LE: i32 = 187;
const AV_PIX_FMT_YUVA444P16LE: i32 = 97;
const AV_PIX_FMT_YUV444P10MSBLE: i32 = 259;
const AV_PIX_FMT_YUV444P12MSBLE: i32 = 261;
const AV_PIX_FMT_AYUV: i32 = 228;
const AV_PIX_FMT_UYVA: i32 = 229;
const AV_PIX_FMT_AYUV64LE: i32 = 155;
const AV_PIX_FMT_VUYA: i32 = 205;
const AV_PIX_FMT_VUYX: i32 = 208;
const AV_PIX_FMT_XV48LE: i32 = 242;
const AV_PIX_FMT_XV30LE: i32 = 214;
const AV_PIX_FMT_V30XLE: i32 = 232;
const AV_PIX_FMT_XV36LE: i32 = 216;
const AV_PIX_FMT_NV24: i32 = 188;
const AV_PIX_FMT_NV42: i32 = 189;
const AV_PIX_FMT_P410LE: i32 = 200;
const AV_PIX_FMT_P412LE: i32 = 224;
const AV_PIX_FMT_P416LE: i32 = 204;

// --------------------------------------------------------------- descriptors

/// `av_pix_fmt_desc_get()` with the release/9.1 compatibility patch.
///
/// The crate's `rustmpeg-util::pixdesc_data` table is derived from
/// `libavutil/pixdesc.c @ 6f15ff6`, which deviates from release/9.1 for
/// 24 formats whose `flags` lost `AV_PIX_FMT_FLAG_ALPHA` / `RGB` /
/// `FLOAT` (component arrays match 9.1).  `ff_fill_rgba_map()` asserts
/// `nb_components == 3 + !!ALPHA`, so the `gbrap` family used by
/// `haldclutsrc`/`rgbtestsrc` needs the patch.  Same table as
/// `crate::drawutils` (kept local so this module is self-contained).
fn desc_get(fmt: i32) -> Option<&'static PixDesc> {
    /// (fmt, release/9.1 `flags`) for the 24 formats whose `flags` differ
    /// in the crate's `pixdesc_data` table.  Component arrays match 9.1.
    const FLAGS_PATCH: &[(i32, u64)] = &[
        (111, 176),  // gbrap: PLANAR | RGB | ALPHA
        (112, 177),  // gbrap16be: BE | PLANAR | RGB | ALPHA
        (113, 176),  // gbrap16le
        (160, 177),  // gbrap12be
        (161, 176),  // gbrap12le
        (162, 177),  // gbrap10be
        (163, 176),  // gbrap10le
        (174, 561),  // gbrpf32be: BE | PLANAR | RGB | FLOAT
        (176, 689),  // gbrapf32be: BE | PLANAR | RGB | ALPHA | FLOAT
        (177, 688),  // gbrapf32le: PLANAR | RGB | ALPHA | FLOAT
        (206, 673),  // rgbaf16be: BE | RGB | ALPHA | FLOAT
        (207, 672),  // rgbaf16le: RGB | ALPHA | FLOAT
        (217, 545),  // rgbf32be: BE | RGB | FLOAT
        (219, 673),  // rgbaf32be: BE | RGB | ALPHA | FLOAT
        (220, 672),  // rgbaf32le: RGB | ALPHA | FLOAT
        (225, 177),  // gbrap14be
        (226, 176),  // gbrap14le
        (233, 545),  // rgbf16be: BE | RGB | FLOAT
        (235, 161),  // rgba128be: BE | RGB | ALPHA
        (243, 561),  // gbrpf16be: BE | PLANAR | RGB | FLOAT
        (245, 689),  // gbrapf16be: BE | PLANAR | RGB | ALPHA | FLOAT
        (246, 688),  // gbrapf16le: PLANAR | RGB | ALPHA | FLOAT
        (256, 177),  // gbrap32be
        (257, 176),  // gbrap32le
    ];

    let desc = av_pix_fmt_desc_get(fmt)?;
    if !FLAGS_PATCH.iter().any(|&(f, _)| f == fmt) {
        return Some(desc);
    }
    static PATCHED: std::sync::OnceLock<Vec<PixDesc>> = std::sync::OnceLock::new();
    let patched = PATCHED.get_or_init(|| {
        FLAGS_PATCH
            .iter()
            .map(|&(f, flags)| {
                let mut d = *av_pix_fmt_desc_get(f).expect("vsrc_testsrc flags patch format");
                d.flags = flags;
                d
            })
            .collect()
    });
    patched.iter().find(|d| d.fmt == fmt)
}

// ------------------------------------------------------------------ helpers

/// `av_image_check_size()` (the `AV_PIX_FMT_NONE` path of
/// `av_image_check_size2()`).
fn av_image_check_size(w: u32, h: u32) -> i32 {
    // av_image_get_linesize(AV_PIX_FMT_NONE, w, 0) returns AVERROR(EINVAL)
    // (< 0), so the C falls back to `stride = 8LL*w`.
    let mut stride: i64 = 8i64 * w as i64;
    stride += 128 * 8;
    if w == 0
        || h == 0
        || w > i32::MAX as u32
        || h > i32::MAX as u32
        || stride >= i32::MAX as i64
        || stride.wrapping_mul(h as i64 + 128) >= i32::MAX as i64
    {
        return EINVAL;
    }
    0
}

/// `av_clip_uintp2_c()`.
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `av_clip_uint8_c()`.
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((!a) >> 31) as u8
    } else {
        a as u8
    }
}

/// `av_clip_uint16_c()`.
fn av_clip_uint16(a: i32) -> u16 {
    if a & !0xFFFF != 0 {
        ((!a) >> 31) as u16
    } else {
        a as u16
    }
}

/// `av_clipf_c()` — `FFMIN(FFMAX(a, amin), amax)` (NaN -> `amin`).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let t = if a > amin { a } else { amin };
    if t > amax { amax } else { t }
}

/// `ff_exp10()` (libavutil/ffmath.h): `exp2(M_LOG2_10 * x)`.
fn ff_exp10(x: f64) -> f64 {
    (std::f64::consts::LOG2_10 * x).exp2()
}

/// `lrintf()` — round to nearest, ties to even (the default C rounding
/// mode), returning `long`.
fn lrintf(x: f32) -> i64 {
    x.round_ties_even() as i64
}

/// `AV_CEIL_RSHIFT(a, b)`.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// `FFALIGN(x, a)`.
fn ffalign(x: i32, a: i32) -> i32 {
    (x + a - 1) & !(a - 1)
}

/// `FFMIN` / `FFMAX` for i32.
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `AV_RB24(p)`.
fn av_rb24(p: &[u8]) -> u32 {
    ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | p[2] as u32
}

/// `AV_WN16A` / little-endian `u16` store.
fn put_u16le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

/// `AV_WL24` — little-endian 24-bit store.
fn put_u24le(buf: &mut [u8], off: usize, v: u32) {
    buf[off] = v as u8;
    buf[off + 1] = (v >> 8) as u8;
    buf[off + 2] = (v >> 16) as u8;
}

/// `AV_WL32A` — little-endian `u32` store.
fn put_u32le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// `AV_RL16` — little-endian `u16` load.
fn get_u16le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

// -------------------------------------------------------------------- Frame

/// Safe-Rust replacement for the C `AVFrame *` used by this file: four
/// owned plane buffers plus the metadata the fill functions read.
///
/// Plane `p` is absent (C `data[p] == NULL`) iff `data[p].is_empty()`.
/// `linesize[p]` is the unaligned row stride (the C harness allocates
/// with `av_image_fill_linesizes`, so no padding bytes are ever read or
/// written).
#[derive(Clone, Debug)]
pub struct Frame {
    /// `uint8_t *data[4]`.
    pub data: [Vec<u8>; 4],
    /// `int linesize[4]`.
    pub linesize: [i32; 4],
    /// `int width`.
    pub width: i32,
    /// `int height`.
    pub height: i32,
    /// `enum AVPixelFormat format`.
    pub format: i32,
    /// `int64_t pts`.
    pub pts: i64,
    /// `int64_t duration`.
    pub duration: i64,
    /// `int flags`.
    pub flags: i32,
    /// `enum AVPictureType pict_type`.
    pub pict_type: i32,
    /// `AVRational sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
}

impl Frame {
    /// `ff_get_video_buffer(outlink, w, h)` for the local pixel formats:
    /// one zeroed plane buffer per plane with the unaligned linesizes.
    pub fn alloc(fmt: i32, w: i32, h: i32) -> Result<Frame, i32> {
        if av_image_check_size(w as u32, h as u32) < 0 {
            return Err(EINVAL);
        }
        let _desc = desc_get(fmt).ok_or(EINVAL)?;
        let nb_planes = av_pix_fmt_count_planes(fmt).map_err(|e| e.0)?;
        let ls = av_image_fill_linesizes(fmt, w).map_err(|e| e.0)?;
        let mut data = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut linesize = [0i32; 4];
        for p in 0..nb_planes.max(0) as usize {
            let size = ls[p].max(0) as usize * h.max(0) as usize;
            data[p] = vec![0u8; size];
            linesize[p] = ls[p];
        }
        Ok(Frame {
            data,
            linesize,
            width: w,
            height: h,
            format: fmt,
            pts: 0,
            duration: 0,
            flags: 0,
            pict_type: 0,
            sample_aspect_ratio: AVRational::new(0, 1),
        })
    }

    /// The four plane slices as `&mut [&mut [u8]]` for the drawutils
    /// rectangle engines (absent planes are empty slices).
    fn dst_slices(&mut self) -> [&mut [u8]; 4] {
        let [a, b, c, d] = &mut self.data;
        [&mut a[..], &mut b[..], &mut c[..], &mut d[..]]
    }

    /// Deep copy (the C `av_frame_clone()` shares the buffer; the source
    /// picture is never mutated afterwards, so a deep copy is
    /// observationally equivalent).
    pub fn deep_clone(&self) -> Frame {
        Frame {
            data: [
                self.data[0].clone(),
                self.data[1].clone(),
                self.data[2].clone(),
                self.data[3].clone(),
            ],
            linesize: self.linesize,
            width: self.width,
            height: self.height,
            format: self.format,
            pts: self.pts,
            duration: self.duration,
            flags: self.flags,
            pict_type: self.pict_type,
            sample_aspect_ratio: self.sample_aspect_ratio,
        }
    }
}

// ------------------------------------------------------- TestSourceContext

/// `void (*fill_picture_fn)(AVFilterContext *ctx, AVFrame *frame)`.
pub type FillPictureFn = fn(&mut TestSourceContext, &mut Frame);
/// `int (*fill_slice_fn)(AVFilterContext *ctx, void *arg, int job, int nb_jobs)`.
pub type FillSliceFn = fn(&TestSourceContext, &mut Frame, i32, i32) -> i32;

/// `typedef struct TestSourceContext` (vsrc_testsrc.c).
///
/// Field order and types match the C struct.  `type` is a Rust keyword,
/// so the C `int type` is [`TestSourceContext::type_`].
#[derive(Clone, Debug)]
#[allow(non_snake_case)] // kU / kV are the upstream field names
pub struct TestSourceContext {
    /// `int w, h`.
    pub w: i32,
    pub h: i32,
    /// `int pw, ph`.
    pub pw: i32,
    pub ph: i32,
    /// `unsigned int nb_frame`.
    pub nb_frame: u32,
    /// `AVRational time_base, frame_rate`.
    pub time_base: AVRational,
    pub frame_rate: AVRational,
    /// `int64_t pts`.
    pub pts: i64,
    /// `int64_t duration` (microseconds).
    pub duration: i64,
    /// `AVRational sar`.
    pub sar: AVRational,
    /// `int draw_once`.
    pub draw_once: i32,
    /// `int draw_once_reset`.
    pub draw_once_reset: i32,
    /// `AVFrame *picref`.
    pub picref: Option<Frame>,
    /// `void (*fill_picture_fn)(...)`.
    pub fill_picture_fn: Option<FillPictureFn>,
    /// `int nb_decimals` (testsrc).
    pub nb_decimals: i32,
    /// `int alpha` (testsrc2).
    pub alpha: i32,
    /// `uint8_t ayuv_map[4]` (yuvtest).
    pub ayuv_map: [u8; 4],
    /// `int type` (colorspectrum / colorchart).
    pub type_: i32,
    /// `FFDrawContext draw` (color / testsrc2 / colorchart).
    pub draw: Option<FFDrawContext>,
    /// `FFDrawColor color`.
    pub color: FFDrawColor,
    /// `uint8_t color_rgba[4]`.
    pub color_rgba: [u8; 4],
    /// `uint8_t rgba_map[4]` (rgbtest / allrgb).
    pub rgba_map: [u8; 4],
    /// `int complement` (rgbtest).
    pub complement: i32,
    /// `int depth` (rgbtest).
    pub depth: i32,
    /// `int level` (haldclutsrc).
    pub level: i32,
    /// zoneplate phases.
    pub k0: i32,
    pub kx: i32,
    pub ky: i32,
    pub kt: i32,
    pub kxt: i32,
    pub kyt: i32,
    pub kxy: i32,
    pub kx2: i32,
    pub ky2: i32,
    pub kt2: i32,
    pub xo: i32,
    pub yo: i32,
    pub to: i32,
    pub kU: i32,
    pub kV: i32,
    /// `int lut_precision`.
    pub lut_precision: i32,
    /// `uint8_t *lut`.
    pub lut: Vec<u8>,
    /// `int (*fill_slice_fn)(...)`.
    pub fill_slice_fn: Option<FillSliceFn>,
}

impl Default for TestSourceContext {
    fn default() -> Self {
        Self::new()
    }
}

impl TestSourceContext {
    /// Zeroed context with the upstream `AVOption` defaults applied
    /// (`size=320x240`, `rate=25`, `duration=-1`, `sar=1/1`,
    /// `decimals=0`, `alpha=255`, `level=6`, `type=0`, `patch_size=64x64`,
    /// `precision=10`, `color=black`).
    pub fn new() -> Self {
        Self {
            w: 320,
            h: 240,
            pw: 64,
            ph: 64,
            nb_frame: 0,
            time_base: AVRational::new(1, 25),
            frame_rate: AVRational::new(25, 1),
            pts: 0,
            duration: -1,
            sar: AVRational::new(1, 1),
            draw_once: 0,
            draw_once_reset: 0,
            picref: None,
            fill_picture_fn: None,
            nb_decimals: 0,
            alpha: 255,
            ayuv_map: [0; 4],
            type_: 0,
            draw: None,
            color: FFDrawColor::default(),
            color_rgba: [0, 0, 0, 255],
            rgba_map: [0; 4],
            complement: 0,
            depth: 0,
            level: 6,
            k0: 0,
            kx: 0,
            ky: 0,
            kt: 0,
            kxt: 0,
            kyt: 0,
            kxy: 0,
            kx2: 0,
            ky2: 0,
            kt2: 0,
            xo: 0,
            yo: 0,
            to: 0,
            kU: 0,
            kV: 0,
            lut_precision: 10,
            lut: Vec::new(),
            fill_slice_fn: None,
        }
    }

    /// `static av_cold int init(AVFilterContext *ctx)`.
    pub fn init(&mut self) {
        self.time_base = self.frame_rate.inv_q();
        self.nb_frame = 0;
        self.pts = 0;
    }

    /// `static av_cold void uninit(AVFilterContext *ctx)`.
    pub fn uninit(&mut self) {
        self.picref = None;
        self.lut.clear();
    }

    /// `static int config_props(AVFilterLink *outlink)` — the common
    /// outlink setup.  The Rust API has no outlink; the observable
    /// effect (time_base / frame_rate / sar / dimensions) is already in
    /// the context, so this is the identity.
    pub fn config_props(&self) {}

    // ------------------------------------------------------------ constructors

    /// `ff_vsrc_color` wiring (`color_init`).
    pub fn color() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(color_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_haldclutsrc` wiring (`haldclutsrc_init`).
    pub fn haldclutsrc() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(haldclutsrc_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_nullsrc` wiring (`nullsrc_init`).
    pub fn nullsrc() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(nullsrc_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_testsrc` wiring (`test_init`).
    pub fn testsrc() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(test_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_testsrc2` wiring (`test2_init`).
    pub fn testsrc2() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(test2_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_rgbtestsrc` wiring (`rgbtest_init`).
    pub fn rgbtestsrc() -> Self {
        let mut s = Self::new();
        s.draw_once = 1;
        s.fill_picture_fn = if s.complement != 0 {
            Some(rgbtest_fill_picture_complement)
        } else {
            Some(rgbtest_fill_picture)
        };
        s.init();
        s
    }

    /// `ff_vsrc_yuvtestsrc` wiring (`yuvtest_init`).
    pub fn yuvtestsrc() -> Self {
        let mut s = Self::new();
        s.draw_once = 1;
        s.fill_picture_fn = Some(yuvtest_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_pal75bars` wiring (`pal75bars_init`).
    pub fn pal75bars() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(pal75bars_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_pal100bars` wiring (`pal100bars_init`).
    pub fn pal100bars() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(pal100bars_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_smptebars` wiring (`smptebars_init`).
    pub fn smptebars() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(smptebars_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_smptehdbars` wiring (`smptehdbars_init`).
    pub fn smptehdbars() -> Self {
        let mut s = Self::new();
        s.fill_picture_fn = Some(smptehdbars_fill_picture);
        s.draw_once = 1;
        s.init();
        s
    }

    /// `ff_vsrc_allyuv` wiring (`allyuv_init`).
    pub fn allyuv() -> Self {
        let mut s = Self::new();
        s.w = 4096;
        s.h = 4096;
        s.draw_once = 1;
        s.fill_picture_fn = Some(allyuv_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_allrgb` wiring (`allrgb_init`).
    pub fn allrgb() -> Self {
        let mut s = Self::new();
        s.w = 4096;
        s.h = 4096;
        s.draw_once = 1;
        s.fill_picture_fn = Some(allrgb_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_colorspectrum` wiring (`colorspectrum_init`).
    pub fn colorspectrum() -> Self {
        let mut s = Self::new();
        s.draw_once = 1;
        s.fill_picture_fn = Some(colorspectrum_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_colorchart` wiring (`colorchart_init`).
    pub fn colorchart() -> Self {
        let mut s = Self::new();
        let preset = s.type_;
        let (pw, ph) = colorchart_preset_size(preset);
        s.w = pw * s.pw;
        s.h = ph * s.ph;
        s.draw_once = 1;
        s.fill_picture_fn = Some(colorchart_fill_picture);
        s.init();
        s
    }

    /// `ff_vsrc_zoneplate` wiring (`init`).
    pub fn zoneplate() -> Self {
        let mut s = Self::new();
        s.init();
        s
    }

    /// `static av_cold int colorchart_init(AVFilterContext *ctx)`.
    pub fn colorchart_init(&mut self) {
        let (w, h) = colorchart_preset_size(self.type_);
        self.w = w * self.pw;
        self.h = h * self.ph;
        self.draw_once = 1;
        self.fill_picture_fn = Some(colorchart_fill_picture);
        self.init();
    }

    // ------------------------------------------------------------- config_props

    /// `static int color_config_props(AVFilterLink *inlink)`.
    pub fn color_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        self.draw = Some(ff_draw_init(fmt, 0)?);
        ff_draw_color(self.draw.as_ref().unwrap(), &mut self.color, &self.color_rgba);
        if av_image_check_size(self.w as u32, self.h as u32) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int haldclutsrc_config_props(AVFilterLink *outlink)`.
    pub fn haldclutsrc_config_props(&mut self) {
        self.w = self.level * self.level * self.level;
        self.h = self.w;
    }

    /// `static int test2_config_props(AVFilterLink *inlink)`.
    pub fn test2_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        self.draw = Some(ff_draw_init(fmt, 0)?);
        self.w = ff_draw_round_to_sub(self.draw.as_ref().unwrap(), 0, -1, self.w);
        self.h = ff_draw_round_to_sub(self.draw.as_ref().unwrap(), 1, -1, self.h);
        if av_image_check_size(self.w as u32, self.h as u32) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int rgbtest_config_props(AVFilterLink *outlink)`.
    pub fn rgbtest_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        let desc = desc_get(fmt).ok_or(EINVAL)?;
        self.depth = desc.comp[0].depth;
        if ff_fill_rgba_map(&mut self.rgba_map, fmt) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int yuvtest_config_props(AVFilterLink *outlink)`.
    pub fn yuvtest_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        if ff_fill_ayuv_map(&mut self.ayuv_map, fmt) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int allrgb_config_props(AVFilterLink *outlink)`.
    pub fn allrgb_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        if ff_fill_rgba_map(&mut self.rgba_map, fmt) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int colorchart_config_props(AVFilterLink *inlink)`.
    pub fn colorchart_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        self.draw = Some(ff_draw_init(fmt, 0)?);
        if av_image_check_size(self.w as u32, self.h as u32) < 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `static int zoneplate_config_props(AVFilterLink *outlink)`.
    pub fn zoneplate_config_props(&mut self, fmt: i32) -> Result<(), i32> {
        if av_image_check_size(self.w as u32, self.h as u32) < 0 {
            return Err(EINVAL);
        }
        let desc = desc_get(fmt).ok_or(EINVAL)?;
        let lut_size = 1usize << self.lut_precision;
        let depth = desc.comp[0].depth;
        let elem = ((depth + 7) / 8) as usize;
        let mut lut = vec![0u8; lut_size * elem];
        if depth == 8 {
            for i in 0..lut_size {
                // C: sinf((2.f * M_PI * i) / lut_size) — the product is
                // computed in double (M_PI) and rounded to float for sinf.
                let arg = ((2.0f64 * std::f64::consts::PI * i as f64) / lut_size as f64) as f32;
                let v = lrintf(255.0f32 * (0.5f32 + 0.5f32 * arg.sin()));
                lut[i] = v as u8;
            }
        } else {
            for i in 0..lut_size {
                let arg = ((2.0f64 * std::f64::consts::PI * i as f64) / lut_size as f64) as f32;
                let v = lrintf(
                    ((1 << depth) - 1) as f32 * (0.5f32 + 0.5f32 * arg.sin()),
                );
                put_u16le(&mut lut, i * 2, v as u16);
            }
        }
        self.lut = lut;
        self.draw_once = 0;
        self.fill_picture_fn = Some(zoneplate_fill_picture);
        self.fill_slice_fn = Some(match depth {
            8 => zoneplate_fill_slice_8,
            9 => zoneplate_fill_slice_9,
            10 => zoneplate_fill_slice_10,
            12 => zoneplate_fill_slice_12,
            14 => zoneplate_fill_slice_14,
            16 => zoneplate_fill_slice_16,
            _ => zoneplate_fill_slice_8,
        });
        Ok(())
    }

    // ---------------------------------------------------------------- activate

    /// `static int activate(AVFilterContext *ctx)`.
    ///
    /// Returns `None` on EOF (duration exhausted), else the next frame.
    /// `format` is the output link's pixel format (the C
    /// `outlink->format`).
    pub fn activate(&mut self, format: i32) -> Option<Frame> {
        if self.duration >= 0
            && av_rescale_q(self.pts, self.time_base, AV_TIME_BASE_Q) >= self.duration
        {
            return None;
        }

        let mut frame = if self.draw_once != 0 {
            if self.draw_once_reset != 0 {
                self.picref = None;
                self.draw_once_reset = 0;
            }
            if self.picref.is_none() {
                let mut f = Frame::alloc(format, self.w, self.h).ok()?;
                let fill = self.fill_picture_fn?;
                fill(self, &mut f);
                self.picref = Some(f);
            }
            self.picref.as_ref().unwrap().deep_clone()
        } else {
            Frame::alloc(format, self.w, self.h).ok()?
        };

        frame.pts = self.pts;
        frame.duration = 1;
        frame.flags |= AV_FRAME_FLAG_KEY;
        frame.flags &= !AV_FRAME_FLAG_INTERLACED;
        frame.pict_type = AV_PICTURE_TYPE_I;
        frame.sample_aspect_ratio = self.sar;
        if self.draw_once == 0 {
            let fill = self.fill_picture_fn?;
            fill(self, &mut frame);
        }

        self.pts += 1;
        self.nb_frame += 1;
        Some(frame)
    }
}

// -------------------------------------------------------------------- color

/// `static void color_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn color_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let draw = test.draw.as_ref().expect("color: draw not initialized");
    let ls = frame.linesize;
    let mut dst = frame.dst_slices();
    ff_fill_rectangle(
        draw,
        &test.color,
        &mut dst,
        &ls,
        0,
        0,
        test.w,
        test.h,
    );
}

// --------------------------------------------------------------- haldclutsrc

/// `static void haldclutsrc_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn haldclutsrc_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let w = frame.width;
    let h = frame.height;
    assert!(w == h && w == test.level * test.level * test.level);
    let data = &mut frame.data;
    let linesize = frame.linesize;
    let desc = desc_get(frame.format).expect("haldclutsrc: invalid format");
    let depth = desc.comp[0].depth;
    let planar = desc.flags & rustmpeg_util::pixfmt::AV_PIX_FMT_FLAG_PLANAR != 0;
    let planes = av_pix_fmt_count_planes(frame.format).expect("haldclutsrc: planes");
    let mut rgba_map = [0u8; 4];
    ff_fill_rgba_map(&mut rgba_map, frame.format);

    let alpha: u32 = (1u32 << depth) - 1;
    let is16bit = depth > 8;

    let step = rustmpeg_util::pixscore::av_get_padded_bits_per_pixel(desc.fmt)
        >> (3 + i32::from(is16bit));
    let scale = (alpha as f32) / ((test.level * test.level - 1) as f32);

    let level = test.level * test.level;
    let mut x: i32 = 0;
    let mut y: i32 = 0;
    for k in 0..level {
        for j in 0..level {
            for i in 0..level {
                if !planar {
                    if !is16bit {
                        // LOAD_CLUT(8)
                        let off = (y * linesize[0]) as usize + (x * step) as usize;
                        let dst = &mut data[0][off..];
                        dst[rgba_map[0] as usize] = av_clip_uint8(((i as f32) * scale) as i32);
                        dst[rgba_map[1] as usize] = av_clip_uint8(((j as f32) * scale) as i32);
                        dst[rgba_map[2] as usize] = av_clip_uint8(((k as f32) * scale) as i32);
                        if step == 4 {
                            dst[rgba_map[3] as usize] = alpha as u8;
                        }
                    } else {
                        // LOAD_CLUT(16)
                        let off = (y * linesize[0]) as usize + (x * step * 2) as usize;
                        let dst = &mut data[0][off..];
                        put_u16le(
                            dst,
                            rgba_map[0] as usize * 2,
                            av_clip_uint16(((i as f32) * scale) as i32),
                        );
                        put_u16le(
                            dst,
                            rgba_map[1] as usize * 2,
                            av_clip_uint16(((j as f32) * scale) as i32),
                        );
                        put_u16le(
                            dst,
                            rgba_map[2] as usize * 2,
                            av_clip_uint16(((k as f32) * scale) as i32),
                        );
                        if step == 4 {
                            put_u16le(dst, rgba_map[3] as usize * 2, alpha as u16);
                        }
                    }
                } else {
                    // LOAD_CLUT_PLANAR
                    match depth {
                        8 => {
                            let off2 = (y * linesize[2]) as usize + x as usize;
                            let off0 = (y * linesize[0]) as usize + x as usize;
                            let off1 = (y * linesize[1]) as usize + x as usize;
                            data[2][off2] = av_clip_uintp2(((i as f32) * scale) as i32, 8) as u8;
                            data[0][off0] = av_clip_uintp2(((j as f32) * scale) as i32, 8) as u8;
                            data[1][off1] = av_clip_uintp2(((k as f32) * scale) as i32, 8) as u8;
                            if planes == 4 {
                                // C uses the local `linesize` (= linesize[0])
                                // for the alpha plane offset, not linesize[3].
                                let off3 = (y * linesize[0]) as usize + x as usize;
                                data[3][off3] = alpha as u8;
                            }
                        }
                        9 | 10 | 12 | 14 | 16 => {
                            let off2 = (y * linesize[2]) as usize + x as usize * 2;
                            let off0 = (y * linesize[0]) as usize + x as usize * 2;
                            let off1 = (y * linesize[1]) as usize + x as usize * 2;
                            put_u16le(
                                &mut data[2],
                                off2,
                                av_clip_uintp2(((i as f32) * scale) as i32, depth) as u16,
                            );
                            put_u16le(
                                &mut data[0],
                                off0,
                                av_clip_uintp2(((j as f32) * scale) as i32, depth) as u16,
                            );
                            put_u16le(
                                &mut data[1],
                                off1,
                                av_clip_uintp2(((k as f32) * scale) as i32, depth) as u16,
                            );
                            if planes == 4 {
                                // C uses the local `linesize` (= linesize[0]).
                                let off3 = (y * linesize[0]) as usize + x as usize * 2;
                                put_u16le(&mut data[3], off3, alpha as u16);
                            }
                        }
                        _ => {}
                    }
                }
                x += 1;
                if x == w {
                    x = 0;
                    y += 1;
                }
            }
        }
    }
}

// ------------------------------------------------------------------ nullsrc

/// `static void nullsrc_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn nullsrc_fill_picture(_test: &mut TestSourceContext, _frame: &mut Frame) {}

// ------------------------------------------------------------------- testsrc

/// `static void draw_rectangle(unsigned val, uint8_t *dst, ptrdiff_t dst_linesize, int segment_width, int x, int y, int w, int h)`.
fn draw_rectangle(
    val: u32,
    dst: &mut [u8],
    dst_linesize: i32,
    segment_width: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    let step = 3;
    let mut off = (segment_width * (step * x + y * dst_linesize)) as usize;
    let w = w * segment_width * step;
    let h = h * segment_width;
    for _ in 0..h {
        dst[off..off + w as usize].fill(val as u8);
        off += dst_linesize as usize;
    }
}

/// `static void draw_digit(int digit, uint8_t *dst, ptrdiff_t dst_linesize, int segment_width)`.
fn draw_digit(digit: i32, dst: &mut [u8], dst_linesize: i32, segment_width: i32) {
    /// `struct segments { int x, y, w, h; } segments[]`.
    const SEGMENTS: [(i32, i32, i32, i32); 7] = [
        (1, 0, 5, 1),  // TOP_HBAR
        (1, 6, 5, 1),  // MID_HBAR
        (1, 12, 5, 1), // BOT_HBAR
        (0, 1, 1, 5),  // LEFT_TOP_VBAR
        (0, 7, 1, 5),  // LEFT_BOT_VBAR
        (6, 1, 1, 5),  // RIGHT_TOP_VBAR
        (6, 7, 1, 5),  // RIGHT_BOT_VBAR
    ];
    /// `static const unsigned char masks[10]`.
    const MASKS: [u8; 10] = [
        0x01 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40, // 0
        0x20 | 0x40,                             // 1
        0x01 | 0x02 | 0x04 | 0x10 | 0x20,        // 2
        0x01 | 0x02 | 0x04 | 0x20 | 0x40,        // 3
        0x02 | 0x08 | 0x20 | 0x40,               // 4
        0x01 | 0x04 | 0x02 | 0x08 | 0x40,        // 5
        0x01 | 0x04 | 0x02 | 0x08 | 0x10 | 0x40, // 6
        0x01 | 0x20 | 0x40,                      // 7
        0x01 | 0x04 | 0x02 | 0x08 | 0x10 | 0x20 | 0x40, // 8
        0x01 | 0x04 | 0x02 | 0x08 | 0x20 | 0x40, // 9
    ];

    let mask = MASKS[digit as usize];
    draw_rectangle(0, dst, dst_linesize, segment_width, 0, 0, 8, 13);
    for (i, &(sx, sy, sw, sh)) in SEGMENTS.iter().enumerate() {
        if mask & (1 << i) != 0 {
            draw_rectangle(255, dst, dst_linesize, segment_width, sx, sy, sw, sh);
        }
    }
}

/// `static void test_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn test_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let width = frame.width;
    let height = frame.height;
    let linesize = frame.linesize[0];
    let data = &mut frame.data[0];

    /* draw colored bars and circle */
    let radius = (width + height) / 4;
    let mut quad0 = width.wrapping_mul(width) / 4 + height.wrapping_mul(height) / 4
        - radius.wrapping_mul(radius);
    let mut dquad_y = 1 - height;
    let mut p0: usize = 0;
    for _y in 0..height {
        let mut p = p0;
        let mut color: i32 = 0;
        let mut color_rest: i32 = 0;
        let mut quad = quad0;
        let mut dquad_x = 1 - width;
        for _x in 0..width {
            let mut icolor = color;
            if quad < 0 {
                icolor ^= 7;
            }
            quad = quad.wrapping_add(dquad_x);
            dquad_x = dquad_x.wrapping_add(2);
            data[p] = if icolor & 1 != 0 { 255 } else { 0 };
            data[p + 1] = if icolor & 2 != 0 { 255 } else { 0 };
            data[p + 2] = if icolor & 4 != 0 { 255 } else { 0 };
            p += 3;
            color_rest += 8;
            if color_rest >= width {
                color_rest -= width;
                color += 1;
            }
        }
        quad0 = quad0.wrapping_add(dquad_y);
        dquad_y = dquad_y.wrapping_add(2);
        p0 += linesize as usize;
    }

    /* draw sliding color line */
    let p0_off = linesize as usize * ((height * 3 / 4) as usize);
    let mut grad = (256u32
        .wrapping_mul(test.nb_frame)
        .wrapping_mul(test.time_base.num as u32)
        .wrapping_div(test.time_base.den as u32))
        % GRADIENT_SIZE as u32;
    let mut rgrad: i32 = 0;
    let dgrad = GRADIENT_SIZE / width;
    let drgrad = GRADIENT_SIZE % width;
    let mut p = p0_off;
    for _x in 0..width {
        let g = grad as i32;
        data[p] = if g < 256 || g >= 5 * 256 {
            255
        } else if g >= 2 * 256 && g < 4 * 256 {
            0
        } else if g < 2 * 256 {
            (2 * 256 - 1 - g) as u8
        } else {
            (g - 4 * 256) as u8
        };
        data[p + 1] = if g >= 4 * 256 {
            0
        } else if g >= 1 * 256 && g < 3 * 256 {
            255
        } else if g < 1 * 256 {
            g as u8
        } else {
            (4 * 256 - 1 - g) as u8
        };
        data[p + 2] = if g < 2 * 256 {
            0
        } else if g >= 3 * 256 && g < 5 * 256 {
            255
        } else if g < 3 * 256 {
            (g - 2 * 256) as u8
        } else {
            (6 * 256 - 1 - g) as u8
        };
        p += 3;
        grad = grad.wrapping_add(dgrad as u32);
        rgrad += drgrad;
        if rgrad >= GRADIENT_SIZE {
            grad = grad.wrapping_add(1);
            rgrad -= GRADIENT_SIZE;
        }
        if grad >= GRADIENT_SIZE as u32 {
            grad -= GRADIENT_SIZE as u32;
        }
    }
    p = p0_off;
    for _y in (0..height / 8).rev() {
        // memcpy(p + linesize, p, 3 * width)
        let src = p;
        let dst = p + linesize as usize;
        let n = 3 * width as usize;
        data.copy_within(src..src + n, dst);
        p += linesize as usize;
    }

    /* draw digits */
    let seg_size = width / 80;
    if seg_size >= 1 && height >= 13 * seg_size {
        let mut p10decimals: i64 = 1;
        let time = test.time_base.q2d() * f64::from(test.nb_frame)
            * ff_exp10(f64::from(test.nb_decimals));
        if time >= i32::MAX as f64 {
            return;
        }

        for _ in 0..test.nb_decimals {
            p10decimals *= 10;
        }

        // C: `test->nb_frame * test->time_base.num` is unsigned 32-bit
        // arithmetic (nb_frame is `unsigned int`), then zero-extended to
        // int64_t for av_rescale_rnd().
        let nb_num = test
            .nb_frame
            .wrapping_mul(test.time_base.num as u32) as i64;
        let mut second = av_rescale_rnd(
            nb_num,
            p10decimals,
            i64::from(test.time_base.den),
            AvRounding::Zero,
        ) as i32;
        let x = width - (width - seg_size * 64) / 2;
        let y = (height - seg_size * 13) / 2;
        let mut p = (x * 3 + y * linesize) as usize;
        for _i in 0..8 {
            p -= (3 * 8 * seg_size) as usize;
            draw_digit(second % 10, &mut data[p..], linesize, seg_size);
            second /= 10;
            if second == 0 {
                break;
            }
        }
    }
}

// ----------------------------------------------------------------- testsrc2

/// `static uint32_t color_gradient(unsigned index)`.
fn color_gradient(index: u32) -> u32 {
    let si = index & 0xFF;
    let sd = 0xFF - si;
    match index >> 8 {
        0 => 0xFF0000 + (si << 8),
        1 => 0x00FF00 + (sd << 16),
        2 => 0x00FF00 + si,
        3 => 0x0000FF + (sd << 8),
        4 => 0x0000FF + (si << 16),
        5 => 0xFF0000 + sd,
        _ => panic!("color_gradient: invalid index"),
    }
}

/// `static av_unused void set_color(TestSourceContext *s, FFDrawColor *color, uint32_t argb)`.
fn set_color(s: &TestSourceContext, color: &mut FFDrawColor, argb: u32) {
    let rgba = [
        ((argb >> 16) & 0xFF) as u8,
        ((argb >> 8) & 0xFF) as u8,
        (argb & 0xFF) as u8,
        ((argb >> 24) & 0xFF) as u8,
    ];
    ff_draw_color(
        s.draw
            .as_ref()
            .expect("set_color: draw not initialized"),
        color,
        &rgba,
    );
}

/// `static void draw_text(TestSourceContext *s, AVFrame *frame, FFDrawColor *color, int x0, int y0, const uint8_t *text)`.
fn draw_text(
    s: &TestSourceContext,
    frame: &mut Frame,
    color: &FFDrawColor,
    x0: i32,
    y0: i32,
    text: &[u8],
) {
    let vga16_font = avpriv_vga16_font_get();
    let mut x = x0;
    let mut y = y0;
    for &ch in text {
        if ch == b'\n' {
            x = x0;
            y += 16;
            continue;
        }
        let glyph = &vga16_font[ch as usize * 16..][..16];
        let ls = frame.linesize;
        let (fw, fh) = (frame.width, frame.height);
        let mut dst = frame.dst_slices();
        ff_blend_mask(
            s.draw
                .as_ref()
                .expect("draw_text: draw not initialized"),
            color,
            &mut dst,
            &ls,
            fw,
            fh,
            glyph,
            1,
            8,
            16,
            0,
            0,
            x,
            y,
        );
        x += 8;
    }
}

/// `ff_fill_rectangle()` wrapper over the local [`Frame`].
fn fill_rect(
    s: &TestSourceContext,
    frame: &mut Frame,
    color: &FFDrawColor,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    let draw = s
        .draw
        .as_ref()
        .expect("fill_rect: draw not initialized");
    let ls = frame.linesize;
    let mut dst = frame.dst_slices();
    ff_fill_rectangle(draw, color, &mut dst, &ls, x, y, w, h);
}

/// `static void test2_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn test2_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let alpha = (test.alpha as u32) << 24;

    /* colored background */
    {
        let fh = frame.height;
        let mut x: u32 = 0;
        for i in 1..7u32 {
            let mut x2 = av_rescale(i as i64, test.w as i64, 6) as u32;
            x2 = ff_draw_round_to_sub(
                test.draw.as_ref().expect("testsrc2: draw not initialized"),
                0,
                0,
                x2 as i32,
            ) as u32;
            let mut color = FFDrawColor::default();
            set_color(
                test,
                &mut color,
                ((i & 1 != 0) as u32 * 0xFF0000)
                    | ((i & 2 != 0) as u32 * 0x00FF00)
                    | ((i & 4 != 0) as u32 * 0x0000FF)
                    | alpha,
            );
            fill_rect(test, frame, &color, x as i32, 0, x2 as i32 - x as i32, fh);
            x = x2;
        }
    }

    /* oblique gradient */
    /* note: too slow if using blending */
    if test.h >= 64 {
        let draw = test
            .draw
            .as_ref()
            .expect("testsrc2: draw not initialized");
        let dx = ff_draw_round_to_sub(draw, 0, 1, 1) as u32;
        let y0 = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(2, test.h - 16),
        ) as u32;
        let g0 = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(1, 128),
        ) as u32;
        let mut x: u32 = 0;
        while x < test.w as u32 {
            let g = (av_rescale(x as i64, 6 * 256, test.w as i64) as u32)
                .wrapping_add(g0)
                % (6 * 256);
            let mut color = FFDrawColor::default();
            set_color(test, &mut color, color_gradient(g) | alpha);
            let mut y = y0.wrapping_add(av_rescale(
                x as i64,
                (test.h / 2) as i64,
                test.w as i64,
            ) as u32);
            y %= 2 * (test.h - 16) as u32;
            if y > (test.h - 16) as u32 {
                y = 2 * (test.h - 16) as u32 - y;
            }
            let y = ff_draw_round_to_sub(draw, 1, 0, y as i32);
            fill_rect(test, frame, &color, x as i32, y, dx as i32, 16);
            x += dx;
        }
    }

    /* top right: draw clock hands */
    if test.w >= 64 && test.h >= 64 {
        let l = (ffmin(test.w, test.h) - 32) >> 1;
        let steps = ffmax(4, l >> 5);
        let xc = (test.w >> 2) + (test.w >> 1);
        let yc = test.h >> 2;
        let cycle = l << 2;
        for c in 0..3i32 {
            let mut color = FFDrawColor::default();
            set_color(
                test,
                &mut color,
                (0xBBBBBB ^ (0xFF << (c << 3))) | alpha,
            );
            // C: `int pos = av_rescale_q(...) % cycle;` (int64 -> int
            // truncation).
            let pos = (av_rescale_q(
                test.pts,
                test.time_base,
                AVRational::make_q(64 >> (c << 1), cycle),
            ) % cycle as i64) as i32;
            let xh = if pos < 1 * l {
                pos
            } else if pos < 2 * l {
                l
            } else if pos < 3 * l {
                3 * l - pos
            } else {
                0
            };
            let yh = if pos < 1 * l {
                0
            } else if pos < 2 * l {
                pos - l
            } else if pos < 3 * l {
                l
            } else {
                cycle - pos
            };
            let xh = xh - (l >> 1);
            let yh = yh - (l >> 1);
            for i in 1..=steps {
                let x = av_rescale(xh as i64, i as i64, steps as i64) + xc as i64;
                let y = av_rescale(yh as i64, i as i64, steps as i64) + yc as i64;
                let x = ff_draw_round_to_sub(
                    test.draw.as_ref().expect("testsrc2: draw not initialized"),
                    0,
                    -1,
                    x as i32,
                );
                let y = ff_draw_round_to_sub(
                    test.draw.as_ref().expect("testsrc2: draw not initialized"),
                    1,
                    -1,
                    y as i32,
                );
                fill_rect(test, frame, &color, x, y, 8, 8);
            }
        }
    }

    /* bottom left: beating rectangles */
    if test.w >= 64 && test.h >= 64 {
        let l = (ffmin(test.w, test.h) - 16) >> 2;
        let cycle = l << 3;
        let xc = test.w >> 2;
        let yc = (test.h >> 2) + (test.h >> 1);
        let draw = test
            .draw
            .as_ref()
            .expect("testsrc2: draw not initialized");
        let xm1 = ff_draw_round_to_sub(draw, 0, -1, xc - 8);
        let xm2 = ff_draw_round_to_sub(draw, 0, 1, xc + 8);
        let ym1 = ff_draw_round_to_sub(draw, 1, -1, yc - 8);
        let ym2 = ff_draw_round_to_sub(draw, 1, 1, yc + 8);
        let mut size = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(4, cycle),
        ) as i32;
        let mut step = size / l;
        size %= l;
        if step & 1 != 0 {
            size = l - size;
        }
        step = (step >> 1) & 3;
        let mut color = FFDrawColor::default();
        set_color(test, &mut color, 0xFF808080);
        let x1 = ff_draw_round_to_sub(draw, 0, -1, xc - 4 - size);
        let x2 = ff_draw_round_to_sub(draw, 0, 1, xc + 4 + size);
        let y1 = ff_draw_round_to_sub(draw, 1, -1, yc - 4 - size);
        let y2 = ff_draw_round_to_sub(draw, 1, 1, yc + 4 + size);
        if step == 0 || step == 2 {
            fill_rect(test, frame, &color, x1, ym1, x2 - x1, ym2 - ym1);
        }
        if step == 1 || step == 2 {
            fill_rect(test, frame, &color, xm1, y1, xm2 - xm1, y2 - y1);
        }
        if step == 3 {
            fill_rect(test, frame, &color, x1, y1, x2 - x1, y2 - y1);
        }
    }

    /* bottom right: checker with random noise */
    {
        let xmin = av_rescale(5, test.w as i64, 8) as u32;
        let xmax = av_rescale(7, test.w as i64, 8) as u32;
        let ymin = av_rescale(5, test.h as i64, 8) as u32;
        let ymax = av_rescale(7, test.h as i64, 8) as u32;
        let mut r = test.pts as u32;
        let mut y = ymin;
        while y.wrapping_add(15) < ymax {
            let mut x = xmin;
            while x.wrapping_add(15) < xmax {
                if (x ^ y) & 16 != 0 {
                    x = x.wrapping_add(16);
                    continue;
                }
                let mut mask = [0u8; 256];
                for b in mask.iter_mut() {
                    r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (r >> 24) as u8;
                }
                let mut color = FFDrawColor::default();
                set_color(test, &mut color, 0xFF00FF80);
                let ls = frame.linesize;
                let (fw, fh) = (frame.width, frame.height);
                let mut dst = frame.dst_slices();
                ff_blend_mask(
                    test.draw
                        .as_ref()
                        .expect("testsrc2: draw not initialized"),
                    &color,
                    &mut dst,
                    &ls,
                    fw,
                    fh,
                    &mask,
                    16,
                    16,
                    16,
                    3,
                    0,
                    x as i32,
                    y as i32,
                );
                x = x.wrapping_add(16);
            }
            y = y.wrapping_add(16);
        }
    }

    /* bouncing square */
    if test.w >= 16 && test.h >= 16 {
        let w = (test.w - 8) as u32;
        let h = (test.h - 8) as u32;
        let mut x = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(233, 55 * (test.w - 8)),
        ) as u32
            % (w << 1);
        let mut y = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(233, 89 * (test.h - 8)),
        ) as u32
            % (h << 1);
        if x > w {
            x = (w << 1) - x;
        }
        if y > h {
            y = (h << 1) - y;
        }
        let draw = test
            .draw
            .as_ref()
            .expect("testsrc2: draw not initialized");
        let x = ff_draw_round_to_sub(draw, 0, -1, x as i32);
        let y = ff_draw_round_to_sub(draw, 1, -1, y as i32);
        let mut color = FFDrawColor::default();
        set_color(test, &mut color, 0xFF8000FF);
        fill_rect(test, frame, &color, x, y, 8, 8);
    }

    /* top right: draw frame time and frame number */
    {
        let time = av_rescale_q(
            test.pts,
            test.time_base,
            AVRational::make_q(1, 1000),
        ) as u32
            % 86400000;
        let mut color = FFDrawColor::default();
        set_color(test, &mut color, 0xC0000000);
        let ls = frame.linesize;
        let (fw, fh) = (frame.width, frame.height);
        let mut dst = frame.dst_slices();
        ff_blend_rectangle(
            test.draw
                .as_ref()
                .expect("testsrc2: draw not initialized"),
            &color,
            &mut dst,
            &ls,
            fw,
            fh,
            2,
            2,
            100,
            36,
        );
        set_color(test, &mut color, 0xFFFF8000);
        // snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d\n%12"PRIi64, ...)
        let buf = format!(
            "{:02}:{:02}:{:02}.{:03}\n{:12}",
            time / 3600000,
            (time / 60000) % 60,
            (time / 1000) % 60,
            time % 1000,
            test.pts
        );
        draw_text(test, frame, &color, 4, 4, buf.as_bytes());
    }
}

// ----------------------------------------------------------------- rgbtestsrc

/// `#define R 0`, `G 1`, `B 2`, `A 3`.
const R: usize = 0;
const G: usize = 1;
const B: usize = 2;
const A: usize = 3;

/// `static void rgbtest_put_pixel(uint8_t *dstp[4], int dst_linesizep[4], int x, int y, unsigned r, unsigned g, unsigned b, unsigned a, enum AVPixelFormat fmt, uint8_t rgba_map[4])`.
fn rgbtest_put_pixel(
    frame: &mut Frame,
    x: i32,
    y: i32,
    r: u32,
    g: u32,
    b: u32,
    a: u32,
    fmt: i32,
    rgba_map: &[u8; 4],
) {
    let desc = desc_get(fmt).expect("rgbtest: invalid format");
    let ls = frame.linesize;
    let x = x as usize;
    let y = y as usize;
    match fmt {
        AV_PIX_FMT_BGR444 => {
            let v = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_RGB444 => {
            let v = ((b >> 4) << 8) | ((g >> 4) << 4) | (r >> 4);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_BGR555 => {
            let v = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_RGB555 => {
            let v = ((b >> 3) << 10) | ((g >> 3) << 5) | (r >> 3);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_BGR565 => {
            let v = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_RGB565 => {
            let v = ((b >> 3) << 11) | ((g >> 2) << 5) | (r >> 3);
            put_u16le(&mut frame.data[0], y * ls[0] as usize + x * 2, v as u16);
        }
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => {
            let v = (r << (rgba_map[R] as u32 * 8))
                + (g << (rgba_map[G] as u32 * 8))
                + (b << (rgba_map[B] as u32 * 8));
            put_u24le(&mut frame.data[0], y * ls[0] as usize + 3 * x, v);
        }
        AV_PIX_FMT_RGB48LE | AV_PIX_FMT_BGR48LE => {
            let v16 = (u64::from(r) << (rgba_map[R] as u32 * 16))
                + (u64::from(g) << (rgba_map[G] as u32 * 16))
                + (u64::from(b) << (rgba_map[B] as u32 * 16));
            let off = y * ls[0] as usize + 6 * x;
            put_u16le(&mut frame.data[0], off, (v16 >> 32) as u16);
            put_u16le(&mut frame.data[0], off + 2, (v16 >> 16) as u16);
            put_u16le(&mut frame.data[0], off + 4, v16 as u16);
        }
        AV_PIX_FMT_RGBA64LE | AV_PIX_FMT_BGRA64LE => {
            let v16 = (u64::from(r) << (rgba_map[R] as u32 * 16))
                + (u64::from(g) << (rgba_map[G] as u32 * 16))
                + (u64::from(b) << (rgba_map[B] as u32 * 16));
            let off = y * ls[0] as usize + 8 * x;
            put_u16le(&mut frame.data[0], off, (v16 >> 32) as u16);
            put_u16le(&mut frame.data[0], off + 2, (v16 >> 16) as u16);
            put_u16le(&mut frame.data[0], off + 4, v16 as u16);
            put_u16le(&mut frame.data[0], off + 6, a as u16);
        }
        AV_PIX_FMT_RGBA | AV_PIX_FMT_BGRA | AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR => {
            let v = (r << (rgba_map[R] as u32 * 8))
                + (g << (rgba_map[G] as u32 * 8))
                + (b << (rgba_map[B] as u32 * 8))
                + (a << (rgba_map[A] as u32 * 8));
            put_u32le(&mut frame.data[0], y * ls[0] as usize + 4 * x, v);
        }
        AV_PIX_FMT_X2RGB10LE | AV_PIX_FMT_X2BGR10LE => {
            let v = (r << ((desc.comp[0].offset * 8) + desc.comp[0].shift) as u32)
                + (g << ((desc.comp[1].offset * 8) + desc.comp[1].shift) as u32)
                + (b << ((desc.comp[2].offset * 8) + desc.comp[2].shift) as u32)
                + (3u32 << ((desc.comp[3].offset * 8) + desc.comp[3].shift) as u32);
            put_u32le(&mut frame.data[0], y * ls[0] as usize + 4 * x, v);
        }
        AV_PIX_FMT_GBRAP => {
            frame.data[3][x + y * ls[3] as usize] = a as u8;
            frame.data[0][x + y * ls[0] as usize] = g as u8;
            frame.data[1][x + y * ls[1] as usize] = b as u8;
            frame.data[2][x + y * ls[2] as usize] = r as u8;
        }
        AV_PIX_FMT_GBRP => {
            frame.data[0][x + y * ls[0] as usize] = g as u8;
            frame.data[1][x + y * ls[1] as usize] = b as u8;
            frame.data[2][x + y * ls[2] as usize] = r as u8;
        }
        AV_PIX_FMT_GBRAP10LE | AV_PIX_FMT_GBRAP12LE | AV_PIX_FMT_GBRAP14LE
        | AV_PIX_FMT_GBRAP16LE => {
            put_u16le(&mut frame.data[3], x * 2 + y * ls[3] as usize, a as u16);
            put_u16le(&mut frame.data[0], x * 2 + y * ls[0] as usize, g as u16);
            put_u16le(&mut frame.data[1], x * 2 + y * ls[1] as usize, b as u16);
            put_u16le(&mut frame.data[2], x * 2 + y * ls[2] as usize, r as u16);
        }
        AV_PIX_FMT_GBRP9LE | AV_PIX_FMT_GBRP10LE | AV_PIX_FMT_GBRP12LE
        | AV_PIX_FMT_GBRP14LE | AV_PIX_FMT_GBRP16LE => {
            put_u16le(&mut frame.data[0], x * 2 + y * ls[0] as usize, g as u16);
            put_u16le(&mut frame.data[1], x * 2 + y * ls[1] as usize, b as u16);
            put_u16le(&mut frame.data[2], x * 2 + y * ls[2] as usize, r as u16);
        }
        _ => {}
    }
}

/// `static void rgbtest_fill_picture_complement(AVFilterContext *ctx, AVFrame *frame)`.
pub fn rgbtest_fill_picture_complement(test: &mut TestSourceContext, frame: &mut Frame) {
    let w = frame.width;
    let h = frame.height;
    let fmt = frame.format;
    let rgba_map = test.rgba_map;
    let depth = test.depth;
    for y in 0..h {
        for x in 0..w {
            let c = (1i32 << ffmax(depth, 8)).wrapping_mul(x) / w;
            let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
            if 6 * y < h {
                r = c;
            } else if 6 * y < 2 * h {
                g = c;
                b = c;
            } else if 6 * y < 3 * h {
                g = c;
            } else if 6 * y < 4 * h {
                r = c;
                b = c;
            } else if 6 * y < 5 * h {
                b = c;
            } else {
                r = c;
                g = c;
            }
            rgbtest_put_pixel(
                frame,
                x,
                y,
                r as u32,
                g as u32,
                b as u32,
                c as u32,
                fmt,
                &rgba_map,
            );
        }
    }
}

/// `static void rgbtest_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn rgbtest_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let w = frame.width;
    let h = frame.height;
    let fmt = frame.format;
    let rgba_map = test.rgba_map;
    let depth = test.depth;
    for y in 0..h {
        for x in 0..w {
            let c = (1i32 << ffmax(depth, 8)).wrapping_mul(x) / w;
            let (mut r, mut g, mut b) = (0i32, 0i32, 0i32);
            if 3 * y < h {
                r = c;
            } else if 3 * y < 2 * h {
                g = c;
            } else {
                b = c;
            }
            rgbtest_put_pixel(
                frame,
                x,
                y,
                r as u32,
                g as u32,
                b as u32,
                c as u32,
                fmt,
                &rgba_map,
            );
        }
    }
}

// ----------------------------------------------------------------- yuvtestsrc

/// `#define Y 0`, `U 1`, `V 2`, `A 3`.
const Y: usize = 0;
const U: usize = 1;
const V: usize = 2;

/// `static void yuvtest_put_pixel(uint8_t *dstp[4], int dst_linesizep[4], int i, int j, unsigned y, unsigned u, unsigned v, unsigned a, enum AVPixelFormat fmt, uint8_t ayuv_map[4])`.
fn yuvtest_put_pixel(
    frame: &mut Frame,
    i: i32,
    j: i32,
    y: u32,
    u: u32,
    v: u32,
    a: u32,
    fmt: i32,
    ayuv_map: &[u8; 4],
) {
    let desc = desc_get(fmt).expect("yuvtest: invalid format");
    let ls = frame.linesize;
    let i = i as usize;
    let j = j as usize;
    match fmt {
        AV_PIX_FMT_VYU444 => {
            let n = (y << (ayuv_map[Y] as u32 * 8))
                + (u << (ayuv_map[U] as u32 * 8))
                + (v << (ayuv_map[V] as u32 * 8));
            put_u24le(&mut frame.data[0], i * 3 + j * ls[0] as usize, n);
        }
        AV_PIX_FMT_V30XLE | AV_PIX_FMT_XV30LE => {
            let n = (y << ((desc.comp[0].offset * 8) + desc.comp[0].shift) as u32)
                + (u << ((desc.comp[1].offset * 8) + desc.comp[1].shift) as u32)
                + (v << ((desc.comp[2].offset * 8) + desc.comp[2].shift) as u32)
                + (3u32 << ((desc.comp[3].offset * 8) + desc.comp[3].shift) as u32);
            put_u32le(&mut frame.data[0], i * 4 + j * ls[0] as usize, n);
        }
        AV_PIX_FMT_XV36LE | AV_PIX_FMT_XV48LE => {
            let a = u32::from(u16::MAX);
            let off = i * 8 + j * ls[0] as usize;
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[Y] as usize * 2,
                (y << desc.comp[0].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[U] as usize * 2,
                (u << desc.comp[1].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[V] as usize * 2,
                (v << desc.comp[2].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[3] as usize * 2,
                (a << desc.comp[3].shift as u32) as u16,
            );
        }
        AV_PIX_FMT_AYUV64LE => {
            let off = i * 8 + j * ls[0] as usize;
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[Y] as usize * 2,
                (y << desc.comp[0].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[U] as usize * 2,
                (u << desc.comp[1].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[V] as usize * 2,
                (v << desc.comp[2].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[0],
                off + ayuv_map[3] as usize * 2,
                (a << desc.comp[3].shift as u32) as u16,
            );
        }
        AV_PIX_FMT_VUYX => {
            let a = u32::from(u8::MAX);
            let n = (y << (ayuv_map[Y] as u32 * 8))
                + (u << (ayuv_map[U] as u32 * 8))
                + (v << (ayuv_map[V] as u32 * 8))
                + (a << (ayuv_map[3] as u32 * 8));
            put_u32le(&mut frame.data[0], i * 4 + j * ls[0] as usize, n);
        }
        AV_PIX_FMT_UYVA | AV_PIX_FMT_VUYA | AV_PIX_FMT_AYUV => {
            let n = (y << (ayuv_map[Y] as u32 * 8))
                + (u << (ayuv_map[U] as u32 * 8))
                + (v << (ayuv_map[V] as u32 * 8))
                + (a << (ayuv_map[3] as u32 * 8));
            put_u32le(&mut frame.data[0], i * 4 + j * ls[0] as usize, n);
        }
        AV_PIX_FMT_YUVA444P => {
            frame.data[3][i + j * ls[3] as usize] = a as u8;
            frame.data[0][i + j * ls[0] as usize] = y as u8;
            frame.data[1][i + j * ls[1] as usize] = u as u8;
            frame.data[2][i + j * ls[2] as usize] = v as u8;
        }
        AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUVJ444P => {
            frame.data[0][i + j * ls[0] as usize] = y as u8;
            frame.data[1][i + j * ls[1] as usize] = u as u8;
            frame.data[2][i + j * ls[2] as usize] = v as u8;
        }
        AV_PIX_FMT_YUVA444P9LE | AV_PIX_FMT_YUVA444P10LE | AV_PIX_FMT_YUVA444P12LE
        | AV_PIX_FMT_YUVA444P16LE => {
            put_u16le(&mut frame.data[3], i * 2 + j * ls[3] as usize, a as u16);
            put_u16le(&mut frame.data[0], i * 2 + j * ls[0] as usize, y as u16);
            put_u16le(&mut frame.data[1], i * 2 + j * ls[1] as usize, u as u16);
            put_u16le(&mut frame.data[2], i * 2 + j * ls[2] as usize, v as u16);
        }
        AV_PIX_FMT_YUV444P9LE | AV_PIX_FMT_YUV444P10LE | AV_PIX_FMT_YUV444P12LE
        | AV_PIX_FMT_YUV444P14LE | AV_PIX_FMT_YUV444P16LE => {
            put_u16le(&mut frame.data[0], i * 2 + j * ls[0] as usize, y as u16);
            put_u16le(&mut frame.data[1], i * 2 + j * ls[1] as usize, u as u16);
            put_u16le(&mut frame.data[2], i * 2 + j * ls[2] as usize, v as u16);
        }
        AV_PIX_FMT_YUV444P10MSBLE | AV_PIX_FMT_YUV444P12MSBLE => {
            put_u16le(
                &mut frame.data[0],
                i * 2 + j * ls[0] as usize,
                (y << desc.comp[0].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[1],
                i * 2 + j * ls[1] as usize,
                (u << desc.comp[1].shift as u32) as u16,
            );
            put_u16le(
                &mut frame.data[2],
                i * 2 + j * ls[2] as usize,
                (v << desc.comp[2].shift as u32) as u16,
            );
        }
        AV_PIX_FMT_NV24 => {
            frame.data[0][i + j * ls[0] as usize] = y as u8;
            frame.data[1][i * 2 + j * ls[1] as usize] = u as u8;
            frame.data[1][i * 2 + j * ls[1] as usize + 1] = v as u8;
        }
        AV_PIX_FMT_NV42 => {
            frame.data[0][i + j * ls[0] as usize] = y as u8;
            frame.data[1][i * 2 + j * ls[1] as usize + 1] = u as u8;
            frame.data[1][i * 2 + j * ls[1] as usize] = v as u8;
        }
        AV_PIX_FMT_P410LE | AV_PIX_FMT_P412LE | AV_PIX_FMT_P416LE => {
            put_u16le(
                &mut frame.data[0],
                i * 2 + j * ls[0] as usize,
                (y << (16 - desc.comp[0].depth) as u32) as u16,
            );
            put_u16le(
                &mut frame.data[1],
                i * 4 + j * ls[1] as usize,
                (u << (16 - desc.comp[1].depth) as u32) as u16,
            );
            put_u16le(
                &mut frame.data[1],
                i * 4 + j * ls[1] as usize + 2,
                (v << (16 - desc.comp[1].depth) as u32) as u16,
            );
        }
        _ => {}
    }
}

/// `static void yuvtest_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn yuvtest_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let w = frame.width;
    let h = frame.height;
    let fmt = frame.format;
    let desc = desc_get(fmt).expect("yuvtest: invalid format");
    let factor: i32 = 1 << desc.comp[0].depth;
    let mid = 1 << (desc.comp[0].depth - 1);
    let ayuv_map = test.ayuv_map;
    for j in 0..h {
        for i in 0..w {
            let c = factor.wrapping_mul(i) / w;
            let (mut y, mut u, mut v) = (mid, mid, mid);
            if 3 * j < h {
                y = c;
            } else if 3 * j < 2 * h {
                u = c;
            } else {
                v = c;
            }
            yuvtest_put_pixel(
                frame,
                i,
                j,
                y as u32,
                u as u32,
                v as u32,
                c as u32,
                fmt,
                &ayuv_map,
            );
        }
    }
}

// --------------------------------------------------------------------- bars

/// `static const uint8_t rainbow[7][4]`.
static RAINBOW: [[u8; 4]; 7] = [
    [180, 128, 128, 255], // 75% white
    [162, 44, 142, 255],  // 75% yellow
    [131, 156, 44, 255],  // 75% cyan
    [112, 72, 58, 255],   // 75% green
    [84, 184, 198, 255],  // 75% magenta
    [65, 100, 212, 255],  // 75% red
    [35, 212, 114, 255],  // 75% blue
];

/// `static const uint8_t rainbow100[7][4]`.
static RAINBOW100: [[u8; 4]; 7] = [
    [235, 128, 128, 255], // 100% white
    [210, 16, 146, 255],  // 100% yellow
    [170, 166, 16, 255],  // 100% cyan
    [145, 54, 34, 255],   // 100% green
    [106, 202, 222, 255], // 100% magenta
    [81, 90, 240, 255],   // 100% red
    [41, 240, 110, 255],  // 100% blue
];

/// `static const uint8_t rainbowhd[7][4]`.
static RAINBOWHD: [[u8; 4]; 7] = [
    [180, 128, 128, 255], // 75% white
    [168, 44, 136, 255],  // 75% yellow
    [145, 147, 44, 255],  // 75% cyan
    [133, 63, 52, 255],   // 75% green
    [63, 193, 204, 255],  // 75% magenta
    [51, 109, 212, 255],  // 75% red
    [28, 212, 120, 255],  // 75% blue
];

/// `static const uint8_t wobnair[7][4]`.
static WOBNAIR: [[u8; 4]; 7] = [
    [35, 212, 114, 255],  // 75% blue
    [19, 128, 128, 255],  // 7.5% intensity black
    [84, 184, 198, 255],  // 75% magenta
    [19, 128, 128, 255],  // 7.5% intensity black
    [131, 156, 44, 255],  // 75% cyan
    [19, 128, 128, 255],  // 7.5% intensity black
    [180, 128, 128, 255], // 75% white
];

/// `static const uint8_t white[4]`.
static WHITE: [u8; 4] = [235, 128, 128, 255];
/// pluge pulses.
static NEG4IRE: [u8; 4] = [7, 128, 128, 255];
static POS4IRE: [u8; 4] = [24, 128, 128, 255];
/// fudged Q/-I.
static I_PIXEL: [u8; 4] = [57, 156, 97, 255];
static Q_PIXEL: [u8; 4] = [44, 171, 147, 255];

static GRAY40: [u8; 4] = [104, 128, 128, 255];
static GRAY15: [u8; 4] = [49, 128, 128, 255];
static CYAN: [u8; 4] = [188, 154, 16, 255];
static YELLOW: [u8; 4] = [219, 16, 138, 255];
static BLUE: [u8; 4] = [32, 240, 118, 255];
static RED: [u8; 4] = [63, 102, 240, 255];
static BLACK0: [u8; 4] = [16, 128, 128, 255];
static BLACK2: [u8; 4] = [20, 128, 128, 255];
static BLACK4: [u8; 4] = [25, 128, 128, 255];
static NEG2: [u8; 4] = [12, 128, 128, 255];

/// `static void draw_bar(TestSourceContext *test, const uint8_t color[4], int x, int y, int w, int h, AVFrame *frame)`.
fn draw_bar(
    test: &TestSourceContext,
    color: &[u8; 4],
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    frame: &mut Frame,
) {
    let desc = desc_get(frame.format).expect("draw_bar: invalid format");
    let mut x = ffmin(x, test.w - 1);
    let mut y = ffmin(y, test.h - 1);
    let mut w = ffmax(ffmin(w, test.w - x), 0);
    let mut h = ffmax(ffmin(h, test.h - y), 0);

    assert!(x + w <= test.w);
    assert!(y + h <= test.h);

    let mut plane = 0usize;
    while plane < 4 && !frame.data[plane].is_empty() {
        let c = color[plane];
        let linesize = frame.linesize[plane];
        let (px, pw, py, ph) = if plane == 1 || plane == 2 {
            (
                x >> desc.log2_chroma_w,
                ceil_rshift(w, desc.log2_chroma_w),
                y >> desc.log2_chroma_h,
                ceil_rshift(h, desc.log2_chroma_h),
            )
        } else {
            (x, w, y, h)
        };

        let p0 = py as usize * linesize as usize + px as usize;
        frame.data[plane][p0..p0 + pw as usize].fill(c);
        let row = frame.data[plane][p0..p0 + pw as usize].to_vec();
        for i in 1..ph {
            let off = p0 + i as usize * linesize as usize;
            frame.data[plane][off..off + pw as usize].copy_from_slice(&row);
        }
        plane += 1;
    }
    let _ = (&mut x, &mut y, &mut w, &mut h);
}

/// `static void pal75bars_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn pal75bars_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let desc = desc_get(frame.format).expect("pal75bars: invalid format");
    let mut r_w = (test.w + 7) / 8;
    r_w = ffalign(r_w, 1 << desc.log2_chroma_w);

    let mut x = 0;
    draw_bar(test, &WHITE, x, 0, r_w, test.h, frame);
    x += r_w;
    for i in 1..7 {
        draw_bar(test, &RAINBOW[i], x, 0, r_w, test.h, frame);
        x += r_w;
    }
    draw_bar(test, &BLACK0, x, 0, r_w, test.h, frame);
}

/// `static void pal100bars_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn pal100bars_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let desc = desc_get(frame.format).expect("pal100bars: invalid format");
    let mut r_w = (test.w + 7) / 8;
    r_w = ffalign(r_w, 1 << desc.log2_chroma_w);

    let mut x = 0;
    for i in 0..7 {
        draw_bar(test, &RAINBOW100[i], x, 0, r_w, test.h, frame);
        x += r_w;
    }
    draw_bar(test, &BLACK0, x, 0, r_w, test.h, frame);
}

/// `static void smptebars_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn smptebars_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let desc = desc_get(frame.format).expect("smptebars: invalid format");
    let mut r_w = (test.w + 6) / 7;
    r_w = ffalign(r_w, 1 << desc.log2_chroma_w);
    let mut r_h = test.h * 2 / 3;
    r_h = ffalign(r_h, 1 << desc.log2_chroma_h);
    let mut w_h = test.h * 3 / 4 - r_h;
    w_h = ffalign(w_h, 1 << desc.log2_chroma_h);
    let mut p_w = r_w * 5 / 4;
    p_w = ffalign(p_w, 1 << desc.log2_chroma_w);
    let p_h = test.h - w_h - r_h;

    let mut x = 0;
    for i in 0..7 {
        draw_bar(test, &RAINBOW[i], x, 0, r_w, r_h, frame);
        draw_bar(test, &WOBNAIR[i], x, r_h, r_w, w_h, frame);
        x += r_w;
    }
    x = 0;
    draw_bar(test, &I_PIXEL, x, r_h + w_h, p_w, p_h, frame);
    x += p_w;
    draw_bar(test, &WHITE, x, r_h + w_h, p_w, p_h, frame);
    x += p_w;
    draw_bar(test, &Q_PIXEL, x, r_h + w_h, p_w, p_h, frame);
    x += p_w;
    let mut tmp = ffalign(5 * r_w - x, 1 << desc.log2_chroma_w);
    draw_bar(test, &BLACK0, x, r_h + w_h, tmp, p_h, frame);
    x += tmp;
    tmp = ffalign(r_w / 3, 1 << desc.log2_chroma_w);
    draw_bar(test, &NEG4IRE, x, r_h + w_h, tmp, p_h, frame);
    x += tmp;
    draw_bar(test, &BLACK0, x, r_h + w_h, tmp, p_h, frame);
    x += tmp;
    draw_bar(test, &POS4IRE, x, r_h + w_h, tmp, p_h, frame);
    x += tmp;
    draw_bar(test, &BLACK0, x, r_h + w_h, test.w - x, p_h, frame);
}

/// `static void smptehdbars_fill_picture(AVFilterContext *ctx, AVFrame *picref)`.
pub fn smptehdbars_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let desc = desc_get(frame.format).expect("smptehdbars: invalid format");
    let mut d_w = test.w / 8;
    d_w = ffalign(d_w, 1 << desc.log2_chroma_w);
    let mut r_h = test.h * 7 / 12;
    r_h = ffalign(r_h, 1 << desc.log2_chroma_h);
    let mut x = 0;
    let mut y: i32;
    draw_bar(test, &GRAY40, x, 0, d_w, r_h, frame);
    x += d_w;

    let mut r_w = (((test.w + 3) / 4) * 3) / 7;
    r_w = ffalign(r_w, 1 << desc.log2_chroma_w);
    for i in 0..7 {
        draw_bar(test, &RAINBOWHD[i], x, 0, r_w, r_h, frame);
        x += r_w;
    }
    draw_bar(test, &GRAY40, x, 0, test.w - x, r_h, frame);
    y = r_h;
    r_h = ffalign(test.h / 12, 1 << desc.log2_chroma_h);
    draw_bar(test, &CYAN, 0, y, d_w, r_h, frame);
    x = d_w;
    draw_bar(test, &I_PIXEL, x, y, r_w, r_h, frame);
    x += r_w;
    let mut tmp = r_w * 6;
    draw_bar(test, &RAINBOWHD[0], x, y, tmp, r_h, frame);
    x += tmp;
    let l_w = x;
    draw_bar(test, &BLUE, x, y, test.w - x, r_h, frame);
    y += r_h;
    draw_bar(test, &YELLOW, 0, y, d_w, r_h, frame);
    x = d_w;
    draw_bar(test, &Q_PIXEL, x, y, r_w, r_h, frame);
    x += r_w;

    let mut i = 0;
    while i < tmp {
        let mut yramp = [0u8; 4];
        yramp[0] = (i * 255 / tmp) as u8;
        yramp[1] = 128;
        yramp[2] = 128;
        yramp[3] = 255;
        draw_bar(
            test,
            &yramp,
            x,
            y,
            1 << desc.log2_chroma_w,
            r_h,
            frame,
        );
        x += 1 << desc.log2_chroma_w;
        i += 1 << desc.log2_chroma_w;
    }
    draw_bar(test, &RED, x, y, test.w - x, r_h, frame);
    y += r_h;
    draw_bar(test, &GRAY15, 0, y, d_w, test.h - y, frame);
    x = d_w;
    tmp = ffalign(r_w * 3 / 2, 1 << desc.log2_chroma_w);
    draw_bar(test, &BLACK0, x, y, tmp, test.h - y, frame);
    x += tmp;
    tmp = ffalign(r_w * 2, 1 << desc.log2_chroma_w);
    draw_bar(test, &WHITE, x, y, tmp, test.h - y, frame);
    x += tmp;
    tmp = ffalign(r_w * 5 / 6, 1 << desc.log2_chroma_w);
    draw_bar(test, &BLACK0, x, y, tmp, test.h - y, frame);
    x += tmp;
    tmp = ffalign(r_w / 3, 1 << desc.log2_chroma_w);
    draw_bar(test, &NEG2, x, y, tmp, test.h - y, frame);
    x += tmp;
    draw_bar(test, &BLACK0, x, y, tmp, test.h - y, frame);
    x += tmp;
    draw_bar(test, &BLACK2, x, y, tmp, test.h - y, frame);
    x += tmp;
    draw_bar(test, &BLACK0, x, y, tmp, test.h - y, frame);
    x += tmp;
    draw_bar(test, &BLACK4, x, y, tmp, test.h - y, frame);
    x += tmp;
    let r_w = l_w - x;
    draw_bar(test, &BLACK0, x, y, r_w, test.h - y, frame);
    x += r_w;
    draw_bar(test, &GRAY15, x, y, test.w - x, test.h - y, frame);
}

// ------------------------------------------------------------------- allyuv

/// `static void allyuv_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn allyuv_fill_picture(_test: &mut TestSourceContext, frame: &mut Frame) {
    let ys = frame.linesize[0];
    let us = frame.linesize[2];
    let vs = frame.linesize[1];
    for y in 0..4096i32 {
        for x in 0..2048i32 {
            frame.data[0][y as usize * ys as usize + x as usize] = ((x / 8) % 256) as u8;
            frame.data[0][y as usize * ys as usize + 4095 - x as usize] = ((x / 8) % 256) as u8;
        }

        let mut x = 0i32;
        while x < 2048 {
            for j in 0..8i32 {
                frame.data[1][vs as usize * y as usize + x as usize + j as usize] =
                    (y % 16 + (j % 8) * 16) as u8;
                frame.data[1]
                    [vs as usize * y as usize + 4095 - x as usize - j as usize] =
                    (128 + y % 16 + (j % 8) * 16) as u8;
            }
            x += 8;
        }

        for x in 0..4096i32 {
            frame.data[2][y as usize * us as usize + x as usize] = (256 * y / 4096) as u8;
        }
    }
}

// ------------------------------------------------------------------- allrgb

/// `static void allrgb_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn allrgb_fill_picture(_test: &mut TestSourceContext, frame: &mut Frame) {
    let linesize = frame.linesize[0];
    for y in 0..4096i32 {
        let mut dst = y as usize * linesize as usize;
        for x in 0..4096i32 {
            frame.data[0][dst] = x as u8;
            frame.data[0][dst + 1] = y as u8;
            frame.data[0][dst + 2] = ((x >> 8) | ((y >> 8) << 4)) as u8;
            dst += 3;
        }
    }
}

// -------------------------------------------------------------- colorspectrum

/// `static inline float mix(float a, float b, float mix)`.
fn mix(a: f32, b: f32, mix: f32) -> f32 {
    a * mix + b * (1.0 - mix)
}

/// `static void hsb2rgb(const float *c, float *rgb)`.
fn hsb2rgb(c: &[f32; 4], rgb: &mut [f32; 3]) {
    rgb[0] = av_clipf(((c[0] * 6.0 + 0.0) % 6.0 - 3.0).abs() - 1.0, 0.0, 1.0);
    rgb[1] = av_clipf(((c[0] * 6.0 + 4.0) % 6.0 - 3.0).abs() - 1.0, 0.0, 1.0);
    rgb[2] = av_clipf(((c[0] * 6.0 + 2.0) % 6.0 - 3.0).abs() - 1.0, 0.0, 1.0);
    rgb[0] = mix(c[3], rgb[0] * rgb[0] * (3.0 - 2.0 * rgb[0]), c[1]) * c[2];
    rgb[1] = mix(c[3], rgb[1] * rgb[1] * (3.0 - 2.0 * rgb[1]), c[1]) * c[2];
    rgb[2] = mix(c[3], rgb[2] * rgb[2] * (3.0 - 2.0 * rgb[2]), c[1]) * c[2];
}

/// `static void colorspectrum_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn colorspectrum_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let w = frame.width as f32 - 1.0;
    let h = frame.height as f32 - 1.0;
    let type_ = test.type_;
    let mut c = [0.0f32; 4];
    let mut rgb = [0.0f32; 3];
    for y in 0..frame.height {
        let yh = y as f32 / h;
        c[1] = if type_ == 2 {
            if yh > 0.5 {
                2.0 * (yh - 0.5)
            } else {
                1.0 - 2.0 * yh
            }
        } else if type_ == 1 {
            1.0 - yh
        } else {
            yh
        };
        c[2] = 1.0;
        c[3] = if type_ == 1 {
            1.0
        } else if type_ == 2 {
            if yh > 0.5 { 0.0 } else { 1.0 }
        } else {
            0.0
        };
        for x in 0..frame.width {
            c[0] = x as f32 / w;
            hsb2rgb(&c, &mut rgb);
            let off = y as usize * frame.linesize[2] as usize + x as usize * 4;
            frame.data[2][off..off + 4].copy_from_slice(&rgb[0].to_le_bytes());
            let off = y as usize * frame.linesize[0] as usize + x as usize * 4;
            frame.data[0][off..off + 4].copy_from_slice(&rgb[1].to_le_bytes());
            let off = y as usize * frame.linesize[1] as usize + x as usize * 4;
            frame.data[1][off..off + 4].copy_from_slice(&rgb[2].to_le_bytes());
        }
    }
}

// ----------------------------------------------------------------- colorchart

/// `static const uint8_t reference_colors[][3]`.
static REFERENCE_COLORS: [[u8; 3]; 24] = [
    [115, 82, 68],   // dark skin
    [194, 150, 130], // light skin
    [98, 122, 157],  // blue sky
    [87, 108, 67],   // foliage
    [133, 128, 177], // blue flower
    [103, 189, 170], // bluish green
    [214, 126, 44],  // orange
    [80, 91, 166],   // purple red
    [193, 90, 99],   // moderate red
    [94, 60, 108],   // purple
    [157, 188, 64],  // yellow green
    [224, 163, 46],  // orange yellow
    [56, 61, 150],   // blue
    [70, 148, 73],   // green
    [175, 54, 60],   // red
    [231, 199, 31],  // yellow
    [187, 86, 149],  // magenta
    [8, 133, 161],   // cyan
    [243, 243, 242], // white
    [200, 200, 200], // neutral 8
    [160, 160, 160], // neutral 65
    [122, 122, 121], // neutral 5
    [85, 85, 85],    // neutral 35
    [52, 52, 52],    // black
];

/// `static const uint8_t skintones_colors[][3]`.
static SKINTONES_COLORS: [[u8; 3]; 24] = [
    [54, 38, 43],
    [105, 43, 42],
    [147, 43, 43],
    [77, 41, 42],
    [134, 43, 41],
    [201, 134, 118],
    [59, 41, 41],
    [192, 103, 76],
    [208, 156, 141],
    [152, 82, 61],
    [162, 132, 118],
    [212, 171, 150],
    [205, 91, 31],
    [164, 100, 55],
    [204, 136, 95],
    [178, 142, 116],
    [210, 152, 108],
    [217, 167, 131],
    [206, 166, 126],
    [208, 163, 97],
    [245, 180, 0],
    [212, 184, 125],
    [179, 165, 150],
    [196, 184, 105],
];

/// `typedef struct ColorChartPreset { int w, h; const uint8_t (*colors)[3]; }`.
fn colorchart_preset_size(preset: i32) -> (i32, i32) {
    match preset {
        0 => (6, 4),
        1 => (6, 4),
        _ => panic!("colorchart: invalid preset"),
    }
}

fn colorchart_colors(preset: i32) -> &'static [[u8; 3]; 24] {
    match preset {
        0 => &REFERENCE_COLORS,
        1 => &SKINTONES_COLORS,
        _ => panic!("colorchart: invalid preset"),
    }
}

/// `static void colorchart_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
pub fn colorchart_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let preset = test.type_;
    let (w, h) = colorchart_preset_size(preset);
    let pw = test.pw;
    let ph = test.ph;
    let colors = colorchart_colors(preset);
    for y in 0..h {
        for x in 0..w {
            let pc = av_rb24(&colors[y as usize * w as usize + x as usize]);
            let mut color = FFDrawColor::default();
            set_color(test, &mut color, pc);
            fill_rect(test, frame, &color, x * pw, y * ph, pw, ph);
        }
    }
}

// ------------------------------------------------------------------ zoneplate

/// `static void zoneplate_fill_picture(AVFilterContext *ctx, AVFrame *frame)`.
///
/// The C runs `ff_filter_execute(ctx, fill_slice_fn, frame, NULL,
/// FFMIN(frame->height, ff_filter_get_nb_threads(ctx)))`; the crate has
/// no thread pool here, so this is the single-job (`nb_jobs = 1`) slice.
pub fn zoneplate_fill_picture(test: &mut TestSourceContext, frame: &mut Frame) {
    let slice = test
        .fill_slice_fn
        .expect("zoneplate: fill_slice_fn not set");
    slice(test, frame, 0, 1);
}

/// The `ZONEPLATE_SLICE(name, type)` macro body, parameterised by the
/// element size (1 for `uint8_t`, 2 for `uint16_t`).
#[allow(non_snake_case)] // kU / kV are the upstream variable names
fn zoneplate_fill_slice_impl(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
    elem_size: usize,
) -> i32 {
    let w = frame.width;
    let h = frame.height;
    let kxt = test.kxt;
    let kyt = test.kyt;
    let kx2 = test.kx2;
    let t = test.pts.wrapping_add(test.to as i64) as i32;
    let k0 = test.k0;
    let kt = test.kt;
    let kt2 = test.kt2;
    let ky2 = test.ky2;
    let ky = test.ky;
    let kx = test.kx;
    let kxy = test.kxy;
    let lut_mask = (1i32 << test.lut_precision) - 1;
    let nkt2t = kt2.wrapping_mul(t).wrapping_mul(t);
    let nktt = kt.wrapping_mul(t);
    let start = (h as i64 * job as i64 / nb_jobs as i64) as i32;
    let end = (h as i64 * (job + 1) as i64 / nb_jobs as i64) as i32;
    let ylinesize = frame.linesize[0] / elem_size as i32;
    let ulinesize = frame.linesize[1] / elem_size as i32;
    let vlinesize = frame.linesize[2] / elem_size as i32;
    let xreset = -(w / 2) - test.xo;
    let yreset = -(h / 2) - test.yo + start;
    let kU = test.kU;
    let kV = test.kV;
    let skxy = 0xffff / (w / 2);
    let skx2 = 0xffff / w;
    let dkxt = kxt.wrapping_mul(t);
    // C: `type *ydst = ((type *)frame->data[0]) + start * ylinesize;`
    // (byte offset = start * (linesize / sizeof(type)) * sizeof(type)).
    let mut ydst = start as usize * ylinesize as usize * elem_size;
    let mut udst = start as usize * ulinesize as usize * elem_size;
    let mut vdst = start as usize * vlinesize as usize * elem_size;
    let lut = &test.lut;
    let mut aky = start.wrapping_mul(ky);
    let mut akyt = start.wrapping_mul(kyt).wrapping_mul(t);
    let mut y = yreset;

    for _j in start..end {
        let dkxy = kxy.wrapping_mul(y).wrapping_mul(skxy);
        let nky2kt2 = ky2.wrapping_mul(y).wrapping_mul(y) / h + (nkt2t >> 1);
        let mut akxy = dkxy.wrapping_mul(xreset);
        let mut akx = 0i32;
        let mut akxt = 0i32;
        aky = aky.wrapping_add(ky);
        akyt = akyt.wrapping_add(kyt.wrapping_mul(t));

        let mut x = xreset;
        for i in 0..w {
            let mut phase = k0;
            let mut uphase = kU;
            let mut vphase = kV;

            akx = akx.wrapping_add(kx);
            phase = phase
                .wrapping_add(akx)
                .wrapping_add(aky)
                .wrapping_add(nktt);

            akxt = akxt.wrapping_add(dkxt);
            akxy = akxy.wrapping_add(dkxy);
            phase = phase.wrapping_add(akxt).wrapping_add(akyt);
            phase = phase.wrapping_add(akxy >> 16);
            phase = phase.wrapping_add(
                kx2.wrapping_mul(x)
                    .wrapping_mul(x)
                    .wrapping_mul(skx2)
                    >> 16,
            );
            phase = phase.wrapping_add(nky2kt2);
            uphase = uphase.wrapping_add(phase);
            vphase = vphase.wrapping_add(phase);

            let yidx = (phase & lut_mask) as usize;
            let uidx = (uphase & lut_mask) as usize;
            let vidx = (vphase & lut_mask) as usize;
            if elem_size == 1 {
                frame.data[0][ydst + i as usize] = lut[yidx];
                frame.data[1][udst + i as usize] = lut[uidx];
                frame.data[2][vdst + i as usize] = lut[vidx];
            } else {
                put_u16le(
                    &mut frame.data[0],
                    ydst + i as usize * 2,
                    get_u16le(lut, yidx * 2),
                );
                put_u16le(
                    &mut frame.data[1],
                    udst + i as usize * 2,
                    get_u16le(lut, uidx * 2),
                );
                put_u16le(
                    &mut frame.data[2],
                    vdst + i as usize * 2,
                    get_u16le(lut, vidx * 2),
                );
            }
            x = x.wrapping_add(1);
        }

        ydst += ylinesize as usize * elem_size;
        udst += ulinesize as usize * elem_size;
        vdst += vlinesize as usize * elem_size;
        y = y.wrapping_add(1);
    }

    0
}

/// `ZONEPLATE_SLICE(8, uint8_t)`.
pub fn zoneplate_fill_slice_8(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 1)
}
/// `ZONEPLATE_SLICE(9, uint16_t)`.
pub fn zoneplate_fill_slice_9(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 2)
}
/// `ZONEPLATE_SLICE(10, uint16_t)`.
pub fn zoneplate_fill_slice_10(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 2)
}
/// `ZONEPLATE_SLICE(12, uint16_t)`.
pub fn zoneplate_fill_slice_12(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 2)
}
/// `ZONEPLATE_SLICE(14, uint16_t)`.
pub fn zoneplate_fill_slice_14(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 2)
}
/// `ZONEPLATE_SLICE(16, uint16_t)`.
pub fn zoneplate_fill_slice_16(
    test: &TestSourceContext,
    frame: &mut Frame,
    job: i32,
    nb_jobs: i32,
) -> i32 {
    zoneplate_fill_slice_impl(test, frame, job, nb_jobs, 2)
}

// ------------------------------------------------------------- format lists

/// `static const enum AVPixelFormat haldclutsrc_pix_fmts[]`.
pub const HALDCLUTSRCT_PIX_FMTS: &[i32] = &[
    AV_PIX_FMT_RGB24,
    AV_PIX_FMT_BGR24,
    AV_PIX_FMT_RGBA,
    AV_PIX_FMT_BGRA,
    AV_PIX_FMT_ARGB,
    AV_PIX_FMT_ABGR,
    AV_PIX_FMT_0RGB,
    AV_PIX_FMT_0BGR,
    AV_PIX_FMT_RGB0,
    AV_PIX_FMT_BGR0,
    AV_PIX_FMT_RGB48LE,
    AV_PIX_FMT_BGR48LE,
    AV_PIX_FMT_RGBA64LE,
    AV_PIX_FMT_BGRA64LE,
    AV_PIX_FMT_GBRP,
    AV_PIX_FMT_GBRAP,
    AV_PIX_FMT_GBRP9LE,
    AV_PIX_FMT_GBRP10LE,
    AV_PIX_FMT_GBRAP10LE,
    AV_PIX_FMT_GBRP12LE,
    AV_PIX_FMT_GBRAP12LE,
    AV_PIX_FMT_GBRP14LE,
    AV_PIX_FMT_GBRP16LE,
    AV_PIX_FMT_GBRAP16LE,
];

/// `static const enum AVPixelFormat rgbtest_pix_fmts[]`.
pub const RGBTEST_PIX_FMTS: &[i32] = &[
    AV_PIX_FMT_RGBA,
    AV_PIX_FMT_ARGB,
    AV_PIX_FMT_BGRA,
    AV_PIX_FMT_ABGR,
    AV_PIX_FMT_BGR24,
    AV_PIX_FMT_RGB24,
    AV_PIX_FMT_RGB444,
    AV_PIX_FMT_BGR444,
    AV_PIX_FMT_RGB565,
    AV_PIX_FMT_BGR565,
    AV_PIX_FMT_RGB555,
    AV_PIX_FMT_BGR555,
    AV_PIX_FMT_RGB48LE,
    AV_PIX_FMT_BGR48LE,
    AV_PIX_FMT_RGBA64LE,
    AV_PIX_FMT_BGRA64LE,
    AV_PIX_FMT_GBRP,
    AV_PIX_FMT_GBRP9LE,
    AV_PIX_FMT_GBRP10LE,
    AV_PIX_FMT_GBRP12LE,
    AV_PIX_FMT_GBRP14LE,
    AV_PIX_FMT_GBRP16LE,
    AV_PIX_FMT_GBRAP,
    AV_PIX_FMT_GBRAP10LE,
    AV_PIX_FMT_GBRAP12LE,
    AV_PIX_FMT_GBRAP14LE,
    AV_PIX_FMT_GBRAP16LE,
    AV_PIX_FMT_X2RGB10LE,
    AV_PIX_FMT_X2BGR10LE,
];

/// `static const enum AVPixelFormat yuvtest_pix_fmts[]`.
pub const YUVTEST_PIX_FMTS: &[i32] = &[
    AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_YUV444P9LE,
    AV_PIX_FMT_YUV444P10LE,
    AV_PIX_FMT_YUV444P12LE,
    AV_PIX_FMT_YUV444P14LE,
    AV_PIX_FMT_YUV444P16LE,
    AV_PIX_FMT_VYU444,
    AV_PIX_FMT_YUVA444P,
    AV_PIX_FMT_YUVA444P9LE,
    AV_PIX_FMT_YUVA444P10LE,
    AV_PIX_FMT_YUVA444P12LE,
    AV_PIX_FMT_YUVA444P16LE,
    AV_PIX_FMT_YUV444P10MSBLE,
    AV_PIX_FMT_YUV444P12MSBLE,
    AV_PIX_FMT_AYUV,
    AV_PIX_FMT_UYVA,
    AV_PIX_FMT_AYUV64LE,
    AV_PIX_FMT_VUYA,
    AV_PIX_FMT_VUYX,
    AV_PIX_FMT_XV48LE,
    AV_PIX_FMT_XV30LE,
    AV_PIX_FMT_V30XLE,
    AV_PIX_FMT_XV36LE,
    AV_PIX_FMT_NV24,
    AV_PIX_FMT_NV42,
    AV_PIX_FMT_P410LE,
    AV_PIX_FMT_P412LE,
    AV_PIX_FMT_P416LE,
];

/// `static const enum AVPixelFormat smptebars_pix_fmts[]`.
pub const SMPTEBARS_PIX_FMTS: &[i32] = &[
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV440P,
    AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV410P,
    AV_PIX_FMT_YUV411P,
];

/// `static const enum AVPixelFormat zoneplate_pix_fmts[]`.
pub const ZONEPLATE_PIX_FMTS: &[i32] = &[
    AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P9LE,
    AV_PIX_FMT_YUV444P10LE,
    AV_PIX_FMT_YUV444P12LE,
    AV_PIX_FMT_YUV444P14LE,
    AV_PIX_FMT_YUV444P16LE,
];

/// `static int color_query_formats(...)` — the supported pixel formats.
pub fn color_query_formats() -> Vec<i32> {
    ff_draw_supported_pixel_formats(0)
}

/// `static int test2_query_formats(...)` — the supported pixel formats.
pub fn test2_query_formats() -> Vec<i32> {
    ff_draw_supported_pixel_formats(0)
}

/// `smptebars_query_formats()`'s colorspace choice: BT709 for
/// `smptehdbars`, BT470BG otherwise.
pub fn smptebars_colorspace(is_hdbars: bool) -> i32 {
    if is_hdbars {
        rustmpeg_util::csp::AVCOL_SPC_BT709
    } else {
        rustmpeg_util::csp::AVCOL_SPC_BT470BG
    }
}

/// `zoneplate_query_formats()`'s color range: `AVCOL_RANGE_JPEG`.
pub const ZONEPLATE_COLOR_RANGE: i32 = 2; // AVCOL_RANGE_JPEG
