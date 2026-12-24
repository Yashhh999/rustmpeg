//! `libavformat/dvdclut.c` + `libavformat/dvdclut.h` -- DVD-Video
//! subpicture CLUT (Color Lookup Table) utilities (FFmpeg release/9.1).
//!
//! Ported literally:
//! - `FF_DVDCLUT_EXTRADATA_SIZE`, `FF_DVDCLUT_CLUT_LEN`,
//!   `FF_DVDCLUT_CLUT_SIZE` (`dvdclut.h`) as [`FF_DVDCLUT_EXTRADATA_SIZE`],
//!   [`FF_DVDCLUT_CLUT_LEN`], [`FF_DVDCLUT_CLUT_SIZE`]
//! - `ff_dvdclut_palette_extradata_cat` as
//!   [`ff_dvdclut_palette_extradata_cat`]
//! - `ff_dvdclut_yuv_to_rgb` as [`ff_dvdclut_yuv_to_rgb`]
//! - the `YUV_TO_RGB1_CCIR` / `FIX` / `SCALEBITS` / `ONE_HALF` macros from
//!   `libavutil/colorspace.h` (inlined with their exact expressions)
//! - the helper `ff_bprint_to_codecpar_extradata` (`libavformat/utils.c`) as
//!   the private [`ff_bprint_to_codecpar_extradata`]
//!
//! # Rust model
//!
//! * `const uint32_t *clut, const size_t clut_size` and
//!   `uint32_t *clut, const size_t clut_size` become `&[u32]` / `&mut [u32]`:
//!   the C size parameter is `clut.len() * sizeof(uint32_t)` (checked against
//!   `FF_DVDCLUT_CLUT_SIZE`, so any slice whose byte length is not 64 returns
//!   `AVERROR(EINVAL)` just like the C check).
//! * `AVCodecParameters *par` is `&mut AVCodecParameters`; the local struct
//!   has no separate `extradata_size` field, so the `Vec<u8>` length is the
//!   C `extradata_size` and does NOT include the NUL terminator (see
//!   `codec_par.rs`).
//! * `AVBPrint` is [`rustmpeg_util::bprint::AVBPrint`] and `av_clip_uint8` is
//!   [`rustmpeg_util::av_clip_uint8`].
//!
//! # Documented skips
//!
//! * `av_log` calls do not exist in `dvdclut.c`; there are none to skip.
//! * Network/protocol servers are out of scope for this port; `dvdclut.c` is
//!   pure-CPU helper code used by the DVD-Video demuxer and subtitle decoder.
//!
//! # Traps
//!
//! * `ff_dvdclut_yuv_to_rgb` takes the input CLUT words as `(y << 16) |
//!   (cr << 8) | cb` (note the byte order: CR then CB) and writes
//!   `(r << 16) | (g << 8) | b`.
//! * `FIX(x)` truncates `(x * 1024 + 0.5)` to `int`; `SCALEBITS` is 10 and
//!   the subtraction of 1024 happens before the `>> 10`.
//! * The palette extradata string is exactly `"palette: "` + 16 lowercase
//!   `%06x` values separated by `", "` + `"\n"` (136 bytes, without NUL).
//!   `av_bprint_init(0, FF_DVDCLUT_EXTRADATA_SIZE == 137)` fits a normal
//!   16-entry CLUT, but a value needing more than 6 hex digits makes the
//!   bprint incomplete: `ff_bprint_to_codecpar_extradata` returns
//!   `AVERROR(ENOMEM)` and leaves `par.extradata` untouched.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::explicit_counter_loop,
    clippy::if_not_else,
    clippy::manual_slice_size_calculation,
    clippy::must_use_candidate,
    clippy::needless_range_loop
)]

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::av_clip_uint8;
use rustmpeg_util::bprint::AVBPrint;

use crate::errno::{EINVAL, ENOMEM};

/// `FF_DVDCLUT_EXTRADATA_SIZE` (`dvdclut.h`):
/// `("palette: ") + ("rrggbb, "*15) + ("rrggbb") + \n + \0`
/// = `9 + (8 * 15) + 6 + 1 + 1` = 137.
pub const FF_DVDCLUT_EXTRADATA_SIZE: usize = 9 + (8 * 15) + 6 + 1 + 1;
/// `FF_DVDCLUT_CLUT_LEN` (`dvdclut.h`).
pub const FF_DVDCLUT_CLUT_LEN: usize = 16;
/// `FF_DVDCLUT_CLUT_SIZE` (`dvdclut.h`) = `FF_DVDCLUT_CLUT_LEN * sizeof(uint32_t)`.
pub const FF_DVDCLUT_CLUT_SIZE: usize = FF_DVDCLUT_CLUT_LEN * 4;

/// `SCALEBITS` (`libavutil/colorspace.h`).
const SCALEBITS: i32 = 10;
/// `ONE_HALF` (`libavutil/colorspace.h`) = `(1 << (SCALEBITS - 1))`.
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

/// `FIX(x)` (`libavutil/colorspace.h`) = `((int) ((x) * (1<<SCALEBITS) + 0.5))`.
const fn fix(x: f64) -> i32 {
    (x * (1u32 << SCALEBITS) as f64 + 0.5) as i32
}

/// `ff_bprint_to_codecpar_extradata(AVCodecParameters *par,
/// struct AVBPrint *buf)` (`libavformat/utils.c`).
///
/// Finalizes `buf` and stores its content as `par->extradata` with
/// `extradata_size = buf->len` (no NUL terminator counted).
fn ff_bprint_to_codecpar_extradata(par: &mut AVCodecParameters, buf: &mut AVBPrint) -> i32 {
    let mut out: Option<Vec<u8>> = None;
    // ret = av_bprint_finalize(buf, &str);
    let ret = buf.av_bprint_finalize(Some(&mut out));
    if ret < 0 {
        return ret;
    }
    // if (!av_bprint_is_complete(buf)) {
    //     av_free(str);
    //     return AVERROR(ENOMEM);
    // }
    if !buf.av_bprint_is_complete() {
        return -ENOMEM;
    }
    // par->extradata = str;
    // par->extradata_size = buf->len;
    let mut str_bytes = out.unwrap_or_default();
    str_bytes.truncate(buf.len() as usize);
    par.extradata = str_bytes;
    0
}

/// `ff_dvdclut_palette_extradata_cat(const uint32_t *clut,
/// const size_t clut_size, AVCodecParameters *par)` (`dvdclut.c`).
///
/// Builds the printable palette extradata (`"palette: rrggbb, ...\n"`) and
/// stores it in `par.extradata`. Returns `0` on success, `AVERROR(EINVAL)`
/// when the CLUT byte length is not [`FF_DVDCLUT_CLUT_SIZE`], or
/// `AVERROR(ENOMEM)` if the bprint is incomplete.
pub fn ff_dvdclut_palette_extradata_cat(
    clut: &[u32],
    par: &mut AVCodecParameters,
) -> i32 {
    let clut_size = clut.len() * core::mem::size_of::<u32>();
    // if (clut_size != FF_DVDCLUT_CLUT_SIZE)
    //     return AVERROR(EINVAL);
    if clut_size != FF_DVDCLUT_CLUT_SIZE {
        return -EINVAL;
    }

    // av_bprint_init(&bp, 0, FF_DVDCLUT_EXTRADATA_SIZE);
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, FF_DVDCLUT_EXTRADATA_SIZE as u32);

    // av_bprintf(&bp, "palette: ");
    bp.av_bprintf(format_args!("palette: "));

    // for (int i = 0; i < FF_DVDCLUT_CLUT_LEN; i++)
    //     av_bprintf(&bp, "%06"PRIx32"%s", clut[i],
    //                i != (FF_DVDCLUT_CLUT_LEN - 1) ? ", " : "");
    for i in 0..FF_DVDCLUT_CLUT_LEN {
        let sep = if i != FF_DVDCLUT_CLUT_LEN - 1 { ", " } else { "" };
        bp.av_bprintf(format_args!("{:06x}{}", clut[i], sep));
    }

    // av_bprintf(&bp, "\n");
    bp.av_bprintf(format_args!("\n"));

    // return ff_bprint_to_codecpar_extradata(par, &bp);
    ff_bprint_to_codecpar_extradata(par, &mut bp)
}

/// `ff_dvdclut_yuv_to_rgb(uint32_t *clut, const size_t clut_size)`
/// (`dvdclut.c`).
///
/// Converts each 16-entry `(y << 16) | (cr << 8) | cb` CLUT word in place
/// to `(r << 16) | (g << 8) | b` using the BT.601/CCIR matrix. Returns `0`
/// on success or `AVERROR(EINVAL)` when the CLUT byte length is not
/// [`FF_DVDCLUT_CLUT_SIZE`].
pub fn ff_dvdclut_yuv_to_rgb(clut: &mut [u32]) -> i32 {
    let clut_size = clut.len() * core::mem::size_of::<u32>();
    // if (clut_size != FF_DVDCLUT_CLUT_SIZE)
    //     return AVERROR(EINVAL);
    if clut_size != FF_DVDCLUT_CLUT_SIZE {
        return -EINVAL;
    }

    // for (int i = 0; i < FF_DVDCLUT_CLUT_LEN; i++) {
    for i in 0..FF_DVDCLUT_CLUT_LEN {
        // y  = (clut[i] >> 16) & 0xFF;
        // cr = (clut[i] >> 8)  & 0xFF;
        // cb = clut[i]         & 0xFF;
        let mut y = ((clut[i] >> 16) & 0xFF) as i32;
        let cr1 = ((clut[i] >> 8) & 0xFF) as i32;
        let cb1 = (clut[i] & 0xFF) as i32;

        // YUV_TO_RGB1_CCIR(cb, cr);
        let cb = cb1 - 128;
        let cr = cr1 - 128;
        let r_add = fix(1.40200 * 255.0 / 224.0) * cr + ONE_HALF;
        let g_add = -fix(0.34414 * 255.0 / 224.0) * cb
            - fix(0.71414 * 255.0 / 224.0) * cr
            + ONE_HALF;
        let b_add = fix(1.77200 * 255.0 / 224.0) * cb + ONE_HALF;

        // y = (y - 16) * FIX(255.0 / 219.0);
        y = (y - 16) * fix(255.0 / 219.0);
        // r = av_clip_uint8((y + r_add - 1024) >> SCALEBITS);
        // g = av_clip_uint8((y + g_add - 1024) >> SCALEBITS);
        // b = av_clip_uint8((y + b_add - 1024) >> SCALEBITS);
        let r = av_clip_uint8((y + r_add - 1024) >> SCALEBITS);
        let g = av_clip_uint8((y + g_add - 1024) >> SCALEBITS);
        let b = av_clip_uint8((y + b_add - 1024) >> SCALEBITS);

        // clut[i] = (r << 16) | (g << 8) | b;
        clut[i] = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
    }

    0
}
