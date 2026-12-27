//! Oracle tests for `rustmpeg_codecs_video::vp9dsp_template` — the literal
//! port of FFmpeg release/9.1 `libavcodec/vp9dsp_template.c` (plus its
//! `bit_depth_template.c` / `rnd_avg.h` / `vp9dsp.c` dependencies).
//!
//! # Oracle
//!
//! The fixtures in [`TRANSCRIPT`] were produced by compiling the **verbatim**
//! release/9.1 `vp9dsp_template.c` three times (`BIT_DEPTH` 8 / 10 / 12, with
//! `dctint` `int` / `int64_t` / `int64_t`) into a standalone C harness with
//! minimal type shims (`libavutil/common.h`, `intreadwrite.h`,
//! `attributes_internal.h`, `libavcodec/vp9.h`, `vp9dsp.h`, `mathops.h`),
//! the verbatim `bit_depth_template.c` / `rnd_avg.h`, and the verbatim
//! `ff_vp9_subpel_filters` table, built with `gcc -O2 -fwrapv`.  The harness
//! drives every scalar kernel with deterministic inputs and dumps either
//!
//! * `R <bd> <name> <case> ...<inputs>... <output>` — raw input *and* output
//!   hex (intra prediction, inverse transforms, loop filter), replayed by
//!   feeding the same inputs to the Rust kernel and requiring byte-identical
//!   output; or
//! * `M <bd> <name> <case> <w> <h> <mx> <my> <dx> <dy> <avg> <ti> <fnv>` —
//!   motion compensation, where the source plane is a closed-form formula
//!   (`src[y*160+x] = ((x+1)*7342871 ^ (y+1)*9122503 ^ (case+1)*3571) &
//!   PIXMAX`) and the FNV-1a 64 of the sentinel-padded 64x64 destination is
//!   compared.  The Rust oracle regenerates the source from the formula.
//!
//! Every kernel family is covered: all 52 intra predictors (the 16 the C
//! template instantiates for `BIT_DEPTH == 12`), all 14 inverse-transform
//! add-kernels, all 16 loop-filter kernels, full-pel copy/avg, the 8-tap /
//! bilinear / scaled 1-D, 2-D and scaled kernels, and a sample of the
//! C-named MC adapters.  See the module docs of `vp9dsp_template` for the
//! C `#if BIT_DEPTH != 12` guards (copy/avg and bilinear are not compiled
//! for 12-bit).
//!
//! # Real ffmpeg / ffprobe discovery
//!
//! [`real_ffmpeg_oracle`] walks `PATH` for `ffmpeg`, skipping any binary
//! whose `-version` mentions `rustmpeg`, and runs a live end-to-end check:
//! it encodes a 64x64 raw YUV420p clip with the system `ffmpeg`
//! (libvpx-vp9, `-lossless 1`), decodes it twice with `-cpuflags 0` (the C
//! scalar path), and requires (a) the two decodes to be byte-identical and
//! (b) the lossless round-trip to equal the source frame.  This pins a real
//! FFmpeg 9.1 VP9 C decoder end-to-end.  The DSP kernels themselves are
//! validated bit-exactly by the verbatim-C-harness transcript above (the
//! `ffmpeg` CLI exposes no surface that calls the individual DSP kernels).
//! When no usable system binary is found the test prints a skip notice and
//! passes.
//!
//! # Regenerating the transcript
//!
//! ```text
//! gcc -O2 -fwrapv -std=gnu99 -Istub -I. -ffunction-sections -fdata-sections \
//!     -Wl,--gc-sections -o harness8.exe harness8.c stub/libavcodec/subpel.c
//! ./harness8.exe > fix8.txt   # likewise harness10 / harness12
//! cat fix8.txt fix10.txt fix12.txt > vp9dsp_template_transcript.txt
//! ```

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::vp9dsp_template as d;
use rustmpeg_codecs_video::vp9dsp_template::{Pixel, P12};

/// Combined verbatim-C-harness transcript (BD 8 + 10 + 12).
const TRANSCRIPT: &str = include_str!("vp9dsp_template_transcript.txt");

const SENTINEL: i32 = 0xAA;
const INTRA_STRIDE: usize = 64;
const INTRA_BUF: usize = INTRA_STRIDE * INTRA_STRIDE;
const MC_SRC_STRIDE: usize = 160;
const MC_SRC_OFF: isize = 3 * MC_SRC_STRIDE as isize + 3;
const MC_DST_STRIDE: usize = 64;
const MC_DST_BUF: usize = MC_DST_STRIDE * MC_DST_STRIDE;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// FNV-1a 64 of a pixel buffer's native-endian bytes (mirrors the C harness).
fn fnv_px<P: Pixel>(buf: &[P]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &v in buf {
        let v = v.to_i32() as u32;
        if P::BD == 8 {
            h ^= u64::from(v as u8);
            h = h.wrapping_mul(0x100000001b3);
        } else {
            for b in (v as u16).to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

fn parse_pixels<P: Pixel>(s: &str) -> Vec<P> {
    let width = if P::BD == 8 { 2 } else { 4 };
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / width);
    let mut i = 0;
    while i + width <= b.len() {
        let mut v = 0u32;
        for j in 0..width {
            v = (v << 4) | (b[i + j] as char).to_digit(16).expect("hex digit");
        }
        out.push(P::from_i32(v as i32));
        i += width;
    }
    out
}

fn parse_coefs<P: Pixel>(s: &str) -> Vec<P::Coef> {
    let width = if P::BD == 8 { 4 } else { 8 };
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / width);
    let mut i = 0;
    while i + width <= b.len() {
        let mut v = 0u64;
        for j in 0..width {
            v = (v << 4) | u64::from((b[i + j] as char).to_digit(16).expect("hex digit"));
        }
        // sign-extend from the coefficient width, then truncate to Coef
        let signed = if P::BD == 8 {
            i64::from(v as u16 as i16)
        } else {
            i64::from(v as u32 as i32)
        };
        out.push(P::coef_from_i64(signed));
        i += width;
    }
    out
}

// ---------------------------------------------------------------------------
// intra / itxfm / loop-filter dispatch
// ---------------------------------------------------------------------------

type IntraFn<P> = fn(&mut [P], isize, &[P], &[P]);
type ItxfmFn<P> = fn(&mut [P], isize, &mut [<P as Pixel>::Coef], i32);
type LfFn<P> = fn(&mut [P], isize, isize, i32, i32, i32);

fn intra_lookup<P: Pixel>(name: &str) -> Option<(IntraFn<P>, usize)> {
    Some(match name {
        "vert_4x4_c" => (d::vert_4x4_c::<P>, 4),
        "vert_8x8_c" => (d::vert_8x8_c::<P>, 8),
        "vert_16x16_c" => (d::vert_16x16_c::<P>, 16),
        "vert_32x32_c" => (d::vert_32x32_c::<P>, 32),
        "hor_4x4_c" => (d::hor_4x4_c::<P>, 4),
        "hor_8x8_c" => (d::hor_8x8_c::<P>, 8),
        "hor_16x16_c" => (d::hor_16x16_c::<P>, 16),
        "hor_32x32_c" => (d::hor_32x32_c::<P>, 32),
        "tm_4x4_c" => (d::tm_4x4_c::<P>, 4),
        "tm_8x8_c" => (d::tm_8x8_c::<P>, 8),
        "tm_16x16_c" => (d::tm_16x16_c::<P>, 16),
        "tm_32x32_c" => (d::tm_32x32_c::<P>, 32),
        "dc_4x4_c" => (d::dc_4x4_c::<P>, 4),
        "dc_8x8_c" => (d::dc_8x8_c::<P>, 8),
        "dc_16x16_c" => (d::dc_16x16_c::<P>, 16),
        "dc_32x32_c" => (d::dc_32x32_c::<P>, 32),
        "dc_left_4x4_c" => (d::dc_left_4x4_c::<P>, 4),
        "dc_left_8x8_c" => (d::dc_left_8x8_c::<P>, 8),
        "dc_left_16x16_c" => (d::dc_left_16x16_c::<P>, 16),
        "dc_left_32x32_c" => (d::dc_left_32x32_c::<P>, 32),
        "dc_top_4x4_c" => (d::dc_top_4x4_c::<P>, 4),
        "dc_top_8x8_c" => (d::dc_top_8x8_c::<P>, 8),
        "dc_top_16x16_c" => (d::dc_top_16x16_c::<P>, 16),
        "dc_top_32x32_c" => (d::dc_top_32x32_c::<P>, 32),
        "dc_128_4x4_c" => (d::dc_128_4x4_c::<P>, 4),
        "dc_128_8x8_c" => (d::dc_128_8x8_c::<P>, 8),
        "dc_128_16x16_c" => (d::dc_128_16x16_c::<P>, 16),
        "dc_128_32x32_c" => (d::dc_128_32x32_c::<P>, 32),
        "dc_127_4x4_c" => (d::dc_127_4x4_c::<P>, 4),
        "dc_127_8x8_c" => (d::dc_127_8x8_c::<P>, 8),
        "dc_127_16x16_c" => (d::dc_127_16x16_c::<P>, 16),
        "dc_127_32x32_c" => (d::dc_127_32x32_c::<P>, 32),
        "dc_129_4x4_c" => (d::dc_129_4x4_c::<P>, 4),
        "dc_129_8x8_c" => (d::dc_129_8x8_c::<P>, 8),
        "dc_129_16x16_c" => (d::dc_129_16x16_c::<P>, 16),
        "dc_129_32x32_c" => (d::dc_129_32x32_c::<P>, 32),
        "diag_downleft_4x4_c" => (d::diag_downleft_4x4_c::<P>, 4),
        "diag_downleft_8x8_c" => (d::diag_downleft_8x8_c::<P>, 8),
        "diag_downleft_16x16_c" => (d::diag_downleft_16x16_c::<P>, 16),
        "diag_downleft_32x32_c" => (d::diag_downleft_32x32_c::<P>, 32),
        "diag_downright_4x4_c" => (d::diag_downright_4x4_c::<P>, 4),
        "diag_downright_8x8_c" => (d::diag_downright_8x8_c::<P>, 8),
        "diag_downright_16x16_c" => (d::diag_downright_16x16_c::<P>, 16),
        "diag_downright_32x32_c" => (d::diag_downright_32x32_c::<P>, 32),
        "vert_right_4x4_c" => (d::vert_right_4x4_c::<P>, 4),
        "vert_right_8x8_c" => (d::vert_right_8x8_c::<P>, 8),
        "vert_right_16x16_c" => (d::vert_right_16x16_c::<P>, 16),
        "vert_right_32x32_c" => (d::vert_right_32x32_c::<P>, 32),
        "hor_down_4x4_c" => (d::hor_down_4x4_c::<P>, 4),
        "hor_down_8x8_c" => (d::hor_down_8x8_c::<P>, 8),
        "hor_down_16x16_c" => (d::hor_down_16x16_c::<P>, 16),
        "hor_down_32x32_c" => (d::hor_down_32x32_c::<P>, 32),
        "vert_left_4x4_c" => (d::vert_left_4x4_c::<P>, 4),
        "vert_left_8x8_c" => (d::vert_left_8x8_c::<P>, 8),
        "vert_left_16x16_c" => (d::vert_left_16x16_c::<P>, 16),
        "vert_left_32x32_c" => (d::vert_left_32x32_c::<P>, 32),
        "hor_up_4x4_c" => (d::hor_up_4x4_c::<P>, 4),
        "hor_up_8x8_c" => (d::hor_up_8x8_c::<P>, 8),
        "hor_up_16x16_c" => (d::hor_up_16x16_c::<P>, 16),
        "hor_up_32x32_c" => (d::hor_up_32x32_c::<P>, 32),
        _ => return None,
    })
}

fn itxfm_lookup<P: Pixel>(name: &str) -> Option<(ItxfmFn<P>, usize)> {
    Some(match name {
        "idct_idct_4x4_add_c" => (d::idct_idct_4x4_add_c::<P>, 4),
        "iadst_idct_4x4_add_c" => (d::iadst_idct_4x4_add_c::<P>, 4),
        "idct_iadst_4x4_add_c" => (d::idct_iadst_4x4_add_c::<P>, 4),
        "iadst_iadst_4x4_add_c" => (d::iadst_iadst_4x4_add_c::<P>, 4),
        "idct_idct_8x8_add_c" => (d::idct_idct_8x8_add_c::<P>, 8),
        "iadst_idct_8x8_add_c" => (d::iadst_idct_8x8_add_c::<P>, 8),
        "idct_iadst_8x8_add_c" => (d::idct_iadst_8x8_add_c::<P>, 8),
        "iadst_iadst_8x8_add_c" => (d::iadst_iadst_8x8_add_c::<P>, 8),
        "idct_idct_16x16_add_c" => (d::idct_idct_16x16_add_c::<P>, 16),
        "iadst_idct_16x16_add_c" => (d::iadst_idct_16x16_add_c::<P>, 16),
        "idct_iadst_16x16_add_c" => (d::idct_iadst_16x16_add_c::<P>, 16),
        "iadst_iadst_16x16_add_c" => (d::iadst_iadst_16x16_add_c::<P>, 16),
        "idct_idct_32x32_add_c" => (d::idct_idct_32x32_add_c::<P>, 32),
        "iwht_iwht_4x4_add_c" => (d::iwht_iwht_4x4_add_c::<P>, 4),
        _ => return None,
    })
}

fn lf_lookup<P: Pixel>(name: &str) -> Option<LfFn<P>> {
    Some(match name {
        "loop_filter_h_4_8_c" => d::loop_filter_h_4_8_c::<P>,
        "loop_filter_v_4_8_c" => d::loop_filter_v_4_8_c::<P>,
        "loop_filter_h_8_8_c" => d::loop_filter_h_8_8_c::<P>,
        "loop_filter_v_8_8_c" => d::loop_filter_v_8_8_c::<P>,
        "loop_filter_h_16_8_c" => d::loop_filter_h_16_8_c::<P>,
        "loop_filter_v_16_8_c" => d::loop_filter_v_16_8_c::<P>,
        "loop_filter_h_16_16_c" => d::loop_filter_h_16_16_c::<P>,
        "loop_filter_v_16_16_c" => d::loop_filter_v_16_16_c::<P>,
        "loop_filter_h_44_16_c" => d::loop_filter_h_44_16_c::<P>,
        "loop_filter_v_44_16_c" => d::loop_filter_v_44_16_c::<P>,
        "loop_filter_h_48_16_c" => d::loop_filter_h_48_16_c::<P>,
        "loop_filter_v_48_16_c" => d::loop_filter_v_48_16_c::<P>,
        "loop_filter_h_84_16_c" => d::loop_filter_h_84_16_c::<P>,
        "loop_filter_v_84_16_c" => d::loop_filter_v_84_16_c::<P>,
        "loop_filter_h_88_16_c" => d::loop_filter_h_88_16_c::<P>,
        "loop_filter_v_88_16_c" => d::loop_filter_v_88_16_c::<P>,
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// per-line replay
// ---------------------------------------------------------------------------

fn run_r<P: Pixel>(f: &[&str]) {
    let name = f[2];
    if let Some((fn_, size)) = intra_lookup::<P>(name) {
        // R <bd> <name> <case> <top[64]> <left[64]> <out[size*size]>
        let top = parse_pixels::<P>(f[4]);
        let left = parse_pixels::<P>(f[5]);
        let expect = parse_pixels::<P>(f[6]);
        assert_eq!(top.len(), 64, "{name}: top len");
        assert_eq!(left.len(), 64, "{name}: left len");
        assert_eq!(expect.len(), size * size, "{name}: out len");
        let mut dst = vec![P::from_i32(SENTINEL); INTRA_BUF];
        fn_(
            &mut dst,
            INTRA_STRIDE as isize * P::BYTES as isize,
            &left,
            &top,
        );
        for y in 0..size {
            for x in 0..size {
                assert_eq!(
                    dst[y * INTRA_STRIDE + x],
                    expect[y * size + x],
                    "{name} case {} pixel ({x},{y})",
                    f[3]
                );
            }
        }
    } else if let Some((fn_, size)) = itxfm_lookup::<P>(name) {
        // R <bd> <name> <case> <eob> <block[size*size]> <out[size*size]>
        let eob: i32 = f[4].parse().expect("eob");
        let block = parse_coefs::<P>(f[5]);
        let expect = parse_pixels::<P>(f[6]);
        assert_eq!(block.len(), size * size, "{name}: block len");
        assert_eq!(expect.len(), size * size, "{name}: out len");
        let mut block = block;
        let mut dst = vec![P::from_i32(SENTINEL); INTRA_BUF];
        fn_(
            &mut dst,
            INTRA_STRIDE as isize * P::BYTES as isize,
            &mut block,
            eob,
        );
        for y in 0..size {
            for x in 0..size {
                assert_eq!(
                    dst[y * INTRA_STRIDE + x],
                    expect[y * size + x],
                    "{name} case {} pixel ({x},{y})",
                    f[3]
                );
            }
        }
    } else if let Some(fn_) = lf_lookup::<P>(name) {
        // R <bd> <name> <case> <e> <i> <h> <out[16*16]>
        let e: i32 = f[4].parse().expect("e");
        let i: i32 = f[5].parse().expect("i");
        let h: i32 = f[6].parse().expect("h");
        let expect = parse_pixels::<P>(f[7]);
        assert_eq!(expect.len(), 16 * 16, "{name}: out len");
        let mut dst = vec![P::from_i32(0); INTRA_BUF];
        for y in 0..INTRA_STRIDE {
            for x in 0..INTRA_STRIDE {
                dst[y * INTRA_STRIDE + x] = P::from_i32(det_px(x, y, P::BD) as i32);
            }
        }
        let base = 8 * INTRA_STRIDE as isize + 8;
        fn_(
            &mut dst,
            INTRA_STRIDE as isize * P::BYTES as isize,
            base,
            e,
            i,
            h,
        );
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    dst[y * INTRA_STRIDE + x],
                    expect[y * 16 + x],
                    "{name} case {} pixel ({x},{y})",
                    f[3]
                );
            }
        }
    } else {
        panic!("unknown R kernel {name}");
    }
}

fn mc_src_px(x: usize, y: usize, caseidx: usize, bd: u32) -> u32 {
    let max = (1u32 << bd) - 1;
    ((x as u32 + 1)
        .wrapping_mul(7342871)
        ^ (y as u32 + 1).wrapping_mul(9122503)
        ^ (caseidx as u32 + 1).wrapping_mul(3571))
        & max
}

/// Deterministic loop-filter destination plane (mirrors the C harness):
/// `dst[y*64+x] = ((x+1)*7342871 ^ (y+1)*9122503 ^ 3571) & PIXMAX`.
fn det_px(x: usize, y: usize, bd: u32) -> u32 {
    let max = (1u32 << bd) - 1;
    ((x as u32 + 1).wrapping_mul(7342871) ^ (y as u32 + 1).wrapping_mul(9122503) ^ 3571) & max
}

fn run_m<P: Pixel>(f: &[&str]) {
    // M <bd> <name> <case> <w> <h> <mx> <my> <dx> <dy> <avg> <ti> <fnv>
    let name = f[2];
    let caseidx: usize = f[3].parse().expect("case");
    let w: usize = f[4].parse().expect("w");
    let h: usize = f[5].parse().expect("h");
    let mx: i32 = f[6].parse().expect("mx");
    let my: i32 = f[7].parse().expect("my");
    let dx: i32 = f[8].parse().expect("dx");
    let dy: i32 = f[9].parse().expect("dy");
    let avg: bool = f[10] != "0";
    let ti: i32 = f[11].parse().expect("ti");
    let expect_fnv = u64::from_str_radix(f[12], 16).expect("fnv");

    let mut src = vec![P::from_i32(0); MC_SRC_STRIDE * MC_SRC_STRIDE];
    for y in 0..MC_SRC_STRIDE {
        for x in 0..MC_SRC_STRIDE {
            src[y * MC_SRC_STRIDE + x] = P::from_i32(mc_src_px(x, y, caseidx, P::BD) as i32);
        }
    }
    let mut dst = vec![P::from_i32(SENTINEL); MC_DST_BUF];
    let ds = MC_DST_STRIDE as isize * P::BYTES as isize;
    let ss = MC_SRC_STRIDE as isize * P::BYTES as isize;

    match name {
        "copy_c" => d::copy_c::<P>(&mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32),
        "avg_c" => d::avg_c::<P>(&mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32),
        "do_8tap_1d_v" => d::do_8tap_1d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            MC_SRC_STRIDE as isize, &d::SUBPEL_FILTERS[ti as usize][my as usize], avg,
        ),
        "do_8tap_1d_h" => d::do_8tap_1d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            1, &d::SUBPEL_FILTERS[ti as usize][mx as usize], avg,
        ),
        "do_8tap_2d" => d::do_8tap_2d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            &d::SUBPEL_FILTERS[ti as usize][mx as usize], &d::SUBPEL_FILTERS[ti as usize][my as usize], avg,
        ),
        "do_bilin_1d_v" => d::do_bilin_1d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            MC_SRC_STRIDE as isize, my, avg,
        ),
        "do_bilin_1d_h" => d::do_bilin_1d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            1, mx, avg,
        ),
        "do_bilin_2d" => d::do_bilin_2d_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32, mx, my, avg,
        ),
        "do_scaled_8tap" => d::do_scaled_8tap_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            mx, my, dx, dy, avg, &d::SUBPEL_FILTERS[ti as usize],
        ),
        "do_scaled_bilin" => d::do_scaled_bilin_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, w as i32, h as i32,
            mx, my, dx, dy, avg,
        ),
        "put_8tap_regular_8h_c" => d::put_8tap_regular_8h_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, h as i32, mx, my,
        ),
        "avg_8tap_regular_8hv_c" => d::avg_8tap_regular_8hv_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, h as i32, mx, my,
        ),
        "put_bilin_8h_c" => d::put_bilin_8h_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, h as i32, mx, my,
        ),
        "put_scaled_regular_8_c" => d::put_scaled_regular_8_c::<P>(
            &mut dst, ds, &src, ss, MC_SRC_OFF, h as i32, mx, my, dx, dy,
        ),
        _ => panic!("unknown M kernel {name}"),
    }

    let got = fnv_px::<P>(&dst);
    assert_eq!(got, expect_fnv, "{name} case {caseidx} (w={w} h={h} mx={mx} my={my} dx={dx} dy={dy} avg={avg} ti={ti})");
}

fn run_line(f: &[&str]) {
    match f[0] {
        "R" => match f[1] {
            "8" => run_r::<u8>(f),
            "10" => run_r::<u16>(f),
            "12" => run_r::<P12>(f),
            bd => panic!("bad bd {bd}"),
        },
        "M" => match f[1] {
            "8" => run_m::<u8>(f),
            "10" => run_m::<u16>(f),
            "12" => run_m::<P12>(f),
            bd => panic!("bad bd {bd}"),
        },
        k => panic!("bad kind {k}"),
    }
}

#[test]
fn verbatim_c_harness_transcript() {
    let mut n = 0usize;
    for line in TRANSCRIPT.lines() {
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        run_line(&f);
        n += 1;
    }
    assert!(n > 3000, "too few cases: {n}");
}

// ---------------------------------------------------------------------------
// real ffmpeg / ffprobe discovery + live end-to-end VP9 oracle
// ---------------------------------------------------------------------------

fn find_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
        let cand = dir.join(format!("{name}.exe"));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn is_rustmpeg(bin: &Path) -> bool {
    Command::new(bin)
        .arg("-version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("rustmpeg"))
        .unwrap_or(false)
}

/// Walk `PATH` for a real `ffmpeg` 9.1, skipping rustmpeg builds.
fn real_ffmpeg() -> Option<PathBuf> {
    for name in ["ffmpeg", "ffmpeg.exe"] {
        if let Some(bin) = find_bin(name) {
            if !is_rustmpeg(&bin) {
                return Some(bin);
            }
        }
    }
    None
}

/// Live end-to-end oracle: encode a tiny raw YUV420p clip with the system
/// `ffmpeg` (libvpx-vp9), decode it with `-cpuflags 0` (the C scalar path),
/// and require the decoded frame to be byte-identical to a second decode.
/// This pins the environment (a real FFmpeg 9.1 is present and its VP9 C
/// decoder is deterministic) and guards the fixture pipeline; the DSP kernels
/// themselves are validated bit-exactly by [`verbatim_c_harness_transcript`].
#[test]
fn real_ffmpeg_oracle() {
    let Some(ffmpeg) = real_ffmpeg() else {
        eprintln!("skip: no real ffmpeg on PATH");
        return;
    };
    let ver = Command::new(&ffmpeg).arg("-version").output().expect("ffmpeg -version");
    let ver = String::from_utf8_lossy(&ver.stdout);
    assert!(ver.contains("9.1"), "expected ffmpeg 9.1, got: {ver}");

    let dir = std::env::temp_dir().join(format!("vp9dsp_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let yuv = dir.join("in.yuv");
    let ivf = dir.join("out.ivf");
    let dec = dir.join("dec.yuv");

    // 64x64 YUV420p, one gradient frame.
    let (w, h) = (64usize, 64usize);
    let mut buf = Vec::new();
    for y in 0..h {
        for x in 0..w {
            buf.push(((x * 4 + y * 2) & 0xff) as u8);
        }
    }
    for _ in 0..2 {
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                buf.push(((x * 8 + y * 4) & 0xff) as u8);
            }
        }
    }
    std::fs::write(&yuv, &buf).expect("write yuv");

    let enc = Command::new(&ffmpeg)
        .args(["-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "64x64", "-i"])
        .arg(&yuv)
        .args(["-c:v", "libvpx-vp9", "-lossless", "1", "-cpu-used", "8", "-frames:v", "1"])
        .arg(&ivf)
        .output()
        .expect("encode");
    assert!(enc.status.success(), "encode failed: {}", String::from_utf8_lossy(&enc.stderr));

    let mut last = Vec::new();
    for pass in 0..2 {
        let d = Command::new(&ffmpeg)
            .args(["-y", "-cpuflags", "0", "-i"])
            .arg(&ivf)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
            .arg(&dec)
            .output()
            .expect("decode");
        assert!(d.status.success(), "decode failed: {}", String::from_utf8_lossy(&d.stderr));
        let cur = std::fs::read(&dec).expect("read dec");
        if pass == 0 {
            last = cur;
        } else {
            assert_eq!(cur, last, "ffmpeg -cpuflags 0 decode is not deterministic");
        }
    }
    assert!(!last.is_empty());
    // libvpx-vp9 -lossless 1 is mathematically lossless: the decoded YUV420p
    // frame must equal the source frame byte-for-byte (end-to-end check of the
    // real FFmpeg 9.1 VP9 C decoder that the DSP oracle mirrors).
    assert_eq!(last, buf, "lossless VP9 round-trip is not exact");
    let _ = std::fs::remove_dir_all(&dir);
}
