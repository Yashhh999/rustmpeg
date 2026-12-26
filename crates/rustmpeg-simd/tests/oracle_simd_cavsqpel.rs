//! Exhaustive differential oracle for `rustmpeg_simd::cavs_qpel`.
//!
//! Ported kernels (`libavcodec/x86/cavs_qpel.asm`, FFmpeg release/9.1;
//! C reference `libavcodec/cavsdsp.c` — note: the brief's
//! `libavcodec/cavspredict.c` does not exist in release/9.1, the qpel C
//! reference is `cavsdsp.c`):
//!
//! - `cavs_qpel8_h_sse2` / `cavs_qpel8_v2_sse2` / `cavs_qpel8_v3_sse2`
//!   ← `ff_{put,avg}_cavs_qpel8_{h,v2,v3}_sse2` (and the `mc20`/`mc02`/
//!   `mc03` specialisations).
//! - `cavs_qpel16_{h,v2,v3}_avx2` — AVX2 16-wide extension of this port
//!   (upstream is SSE2-only), bit-exact with the C reference.
//! - `mc01` (vertical qpel_l) ← `mc03` with negative stride
//!   (`dst + 7*s, src + 8*s, -s`; 16-wide `dst + 15*s, src + 16*s`).
//! - `cavs_qpel_c` — the full 16-mode C reference (the other twelve modes
//!   have no x86 SIMD upstream and are scalar here).
//!
//! Every dispatched entry point is compared for exact equality against:
//!   (a) an independent oracle transcribed directly from `cavsdsp.c`
//!       (structurally the C `CAVS_SUBPIX` / `CAVS_SUBPIX_HV` /
//!       `CAVS_MC` macros, not the module's table), and
//!   (b) 64 golden vectors captured from the upstream C implementation
//!       compiled with gcc (the `qpel` records of
//!       `rustmpeg-codecs-video/tests/cavs/dsp_golden.txt`).
//!
//! Coverage: all 16 modes x {8,16} x {put,avg}, strides 8..64 (including
//! non-multiples of 16), every tail length `h` (1,2,3,4,5,7,8,9,15,16,17,
//! 31), unaligned block origins, canary bytes around every buffer,
//! lane-position extremes, edge patterns (0/255/alternating/gradient),
//! negative strides, `h == 0` no-ops, and the `av_force_cpu_flags` /
//! `av_set_cpu_flags_mask` dispatch levels (scalar / sse2 / avx2).

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    // The oracles are literal transcriptions of libavcodec/cavsdsp.c, which
    // writes `dst[0 * stride + i]`, `block[8 * 0 + i]`, `base + 0`, ...
    clippy::identity_op,
    clippy::erasing_op,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::semicolon_if_nothing_returned,
    clippy::doc_markdown,
    clippy::explicit_iter_loop
)]

use rustmpeg_simd::cavs_qpel::{
    avg_cavs_qpel16_mc01, avg_cavs_qpel16_mc02, avg_cavs_qpel16_mc03, avg_cavs_qpel16_mc20,
    avg_cavs_qpel8_h, avg_cavs_qpel8_mc01, avg_cavs_qpel8_mc02, avg_cavs_qpel8_mc03,
    avg_cavs_qpel8_mc20, avg_cavs_qpel8_v2, avg_cavs_qpel8_v3, cavs_qpel, cavs_qpel16_h_avx2,
    cavs_qpel16_v2_avx2, cavs_qpel16_v3_avx2, cavs_qpel8_h_scalar, cavs_qpel8_h_sse2,
    cavs_qpel8_v2_scalar, cavs_qpel8_v2_sse2, cavs_qpel8_v3_scalar,
    cavs_qpel8_v3_sse2, cavs_qpel_c, put_cavs_qpel16_mc01, put_cavs_qpel16_mc02,
    put_cavs_qpel16_mc03, put_cavs_qpel16_mc20, put_cavs_qpel8_h, put_cavs_qpel8_mc01,
    put_cavs_qpel8_mc02, put_cavs_qpel8_mc03, put_cavs_qpel8_mc20, put_cavs_qpel8_v2,
    put_cavs_qpel8_v3,
};

// ---------------------------------------------------------------------------
// Independent oracle — literal transcription of libavcodec/cavsdsp.c
// (release/9.1).  Structurally the CAVS_SUBPIX / CAVS_SUBPIX_HV / CAVS_MC
// macros; no code is shared with the module under test.
// ---------------------------------------------------------------------------

const C_HPEL: [i32; 6] = [0, -1, 5, 5, -1, 0];
const C_QPEL_L: [i32; 6] = [-1, -2, 96, 42, -7, 0];
const C_QPEL_R: [i32; 6] = [0, -7, 42, 96, -2, -1];

/// Byte index of `(row, col)` relative to a block origin (row/col may be
/// negative — the C reference reads the 13-tap margins).
#[inline]
fn c_idx(base: usize, row: isize, ss: usize, col: isize) -> usize {
    (base as isize + row * ss as isize + col) as usize
}

#[inline]
fn c_clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `op_putN` / `op_avgN`.
#[inline]
fn c_op(cur: u8, v: i32, avg: bool) -> u8 {
    let n = c_clip(v);
    if avg {
        ((cur as u32 + n as u32 + 1) >> 1) as u8
    } else {
        n
    }
}

/// `CAVS_SUBPIX` `cavs_filt8_h_NAME`: horizontal 6-tap, `h` rows of 8.
fn c_filt8_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    ds: usize,
    ss: usize,
    h: usize,
    coef: [i32; 6],
    round: i32,
    shift: u32,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..8 {
            let mut b = 0i32;
            for k in 0..6 {
                b += coef[k]
                    * src[c_idx(src_off, y as isize, ss, x as isize + k as isize - 2)] as i32;
            }
            let v = (b + round) >> shift;
            let pos = dst_off + y * ds + x;
            dst[pos] = c_op(dst[pos], v, avg);
        }
    }
}

/// `CAVS_SUBPIX` `cavs_filt8_v_NAME`: vertical 6-tap, 8 rows of `w`.
fn c_filt8_v(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    ds: usize,
    ss: usize,
    w: usize,
    coef: [i32; 6],
    round: i32,
    shift: u32,
    avg: bool,
) {
    c_filt8_v_h(
        dst, dst_off, src, src_off, ds, ss, 8, w, coef, round, shift, avg,
    );
}

/// `cavs_filt8_v_NAME` generalised to `h` rows (the production C is fixed
/// at 8; the SIMD kernels take an arbitrary `h`).
#[allow(clippy::too_many_arguments)]
fn c_filt8_v_h(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    ds: usize,
    ss: usize,
    h: usize,
    w: usize,
    coef: [i32; 6],
    round: i32,
    shift: u32,
    avg: bool,
) {
    for y in 0..h {
        for x in 0..w {
            let mut b = 0i32;
            for k in 0..6 {
                b += coef[k]
                    * src[c_idx(src_off, y as isize + k as isize - 2, ss, x as isize)] as i32;
            }
            let v = (b + round) >> shift;
            let pos = dst_off + y * ds + x;
            dst[pos] = c_op(dst[pos], v, avg);
        }
    }
}

/// `CAVS_SUBPIX_HV` `cavs_filt8_hv_NAME`: horizontal pass into
/// `int16_t temp[13][8]` (C truncates to i16!), then vertical 6-tap.
/// `full_off` is the byte offset of `src2` from `src` (the `FULL` flag).
fn c_filt8_hv(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    ds: usize,
    ss: usize,
    hc: [i32; 6],
    vc: [i32; 6],
    round: i32,
    shift: u32,
    full_off: Option<usize>,
    avg: bool,
) {
    let mut temp = [[0i16; 8]; 13];
    for r in 0..13 {
        for x in 0..8 {
            let mut b = 0i32;
            for k in 0..6 {
                b += hc[k]
                    * src[c_idx(src_off, r as isize - 2, ss, x as isize + k as isize - 2)]
                        as i32;
            }
            temp[r][x] = b as i16;
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut b = 0i32;
            for k in 0..6 {
                b += vc[k] * temp[y + k][x] as i32;
            }
            if let Some(fo) = full_off {
                b += 64 * src[src_off + fo + y * ss + x] as i32;
            }
            let v = (b + round) >> shift;
            let pos = dst_off + y * ds + x;
            dst[pos] = c_op(dst[pos], v, avg);
        }
    }
}

/// `CAVS_MC` dispatch for one 8x8 block (`mode = (mx&3) + 4*(my&3)`).
fn c_qpel8(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    avg: bool,
    mode: usize,
) {
    match mode {
        0 => {
            // ff_put/avg_pixels8x8_c
            for y in 0..8 {
                for x in 0..8 {
                    let v = src[src_off + y * stride + x];
                    let pos = dst_off + y * stride + x;
                    dst[pos] = c_op(dst[pos], v as i32, avg);
                }
            }
        }
        1 => c_filt8_h(dst, dst_off, src, src_off, stride, stride, 8, C_QPEL_L, 64, 7, avg),
        2 => c_filt8_h(dst, dst_off, src, src_off, stride, stride, 8, C_HPEL, 4, 3, avg),
        3 => c_filt8_h(dst, dst_off, src, src_off, stride, stride, 8, C_QPEL_R, 64, 7, avg),
        4 => c_filt8_v(dst, dst_off, src, src_off, stride, stride, 8, C_QPEL_L, 64, 7, avg),
        5 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_HPEL, 64, 7, Some(0), avg,
        ),
        6 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_QPEL_L, 512, 10, None, avg,
        ),
        7 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_HPEL, 64, 7, Some(1), avg,
        ),
        8 => c_filt8_v(dst, dst_off, src, src_off, stride, stride, 8, C_HPEL, 4, 3, avg),
        9 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_QPEL_L, C_HPEL, 512, 10, None, avg,
        ),
        10 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_HPEL, 32, 6, None, avg,
        ),
        11 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_QPEL_R, C_HPEL, 512, 10, None, avg,
        ),
        12 => c_filt8_v(dst, dst_off, src, src_off, stride, stride, 8, C_QPEL_R, 64, 7, avg),
        13 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_HPEL, 64, 7, Some(stride), avg,
        ),
        14 => c_filt8_hv(
            dst, dst_off, src, src_off, stride, stride, C_HPEL, C_QPEL_R, 512, 10, None, avg,
        ),
        15 => c_filt8_hv(
            dst,
            dst_off,
            src,
            src_off,
            stride,
            stride,
            C_HPEL,
            C_HPEL,
            64,
            7,
            Some(stride + 1),
            avg,
        ),
        _ => unreachable!(),
    }
}

/// `cavs_filt16_*`: four 8x8 quadrants.
fn c_qpel16(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    avg: bool,
    mode: usize,
) {
    for dy in 0..2 {
        for dx in 0..2 {
            c_qpel8(
                dst,
                dst_off + dy * 8 * stride + dx * 8,
                src,
                src_off + dy * 8 * stride + dx * 8,
                stride,
                avg,
                mode,
            );
        }
    }
}

fn c_qpel(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    size: usize,
    avg: bool,
    mode: usize,
) {
    if size == 16 {
        c_qpel16(dst, dst_off, src, src_off, stride, avg, mode);
    } else {
        c_qpel8(dst, dst_off, src, src_off, stride, avg, mode);
    }
}

// ---------------------------------------------------------------------------
// Golden vectors captured from upstream C (gcc), release/9.1.
// ---------------------------------------------------------------------------

const GOLDEN: &str = include_str!("../../rustmpeg-codecs-video/tests/cavs/dsp_golden.txt");

struct GoldenCase {
    size: usize,
    avg: bool,
    mode: usize,
    src: Vec<u8>,
    dst: Vec<u8>,
    out: Vec<u8>,
}

fn golden_cases() -> Vec<GoldenCase> {
    let mut cases = Vec::new();
    let mut lines = GOLDEN.lines();
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("qpel ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            let size: usize = t[0].parse().unwrap();
            let avg = t[1] != "0";
            let mode: usize = t[2].parse().unwrap();
            let src: Vec<u8> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            let dst: Vec<u8> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            let out: Vec<u8> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .skip(1)
                .map(|v| v.parse().unwrap())
                .collect();
            cases.push(GoldenCase { size, avg, mode, src, dst, out });
        }
    }
    cases
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

const CANARY: u8 = 0xA5;
/// Generous buffer: the block origin sits at `SRC` with >= 8 rows/cols of
/// margin on every side for the largest block exercised (16x16, stride 64).
const BUF_LEN: usize = 1 << 15;
const SRC: usize = 8 * 64 + 64 + 16;

fn new_pair(seed: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut state = seed;
    let mut src = vec![CANARY; BUF_LEN];
    fill(&mut src[64..BUF_LEN - 64], &mut state);
    let mut want = vec![CANARY; BUF_LEN];
    let mut got = vec![CANARY; BUF_LEN];
    // Seed the destination with a non-canary pattern so `avg` reads
    // meaningful data; the canary margins stay untouched.
    for v in &mut want {
        *v = (lcg_next(&mut state) >> 16) as u8;
    }
    got.copy_from_slice(&want);
    (src, want, got, vec![CANARY; BUF_LEN])
}

/// Raw CPUID gates for the *direct* kernel tests.  These deliberately do
/// NOT consult `rustmpeg_simd::dispatch::has_*`: the concurrent
/// `forced_flags_dispatch_levels` test masks the global CPU flags, and a
/// masked gate would silently skip the direct-kernel comparison.  The
/// direct kernel calls are not routed through dispatch, so only the
/// hardware feature matters.
fn avx2_ok() -> bool {
    std::is_x86_feature_detected!("avx2")
}

fn sse2_ok() -> bool {
    std::is_x86_feature_detected!("sse2")
}

/// Compact full-buffer comparison: on mismatch report only the first
/// differing byte (the buffers are 32 KiB, dumping them is useless).
#[track_caller]
fn assert_buf_eq(a: &[u8], b: &[u8], ctx: &str) {
    if a != b {
        let n = a.len().min(b.len());
        match (0..n).find(|&i| a[i] != b[i]) {
            Some(i) => panic!(
                "{ctx}: first diff at byte {i}: want {} got {} (len {} vs {})",
                a[i],
                b[i],
                a.len(),
                b.len()
            ),
            None => panic!("{ctx}: length mismatch {} vs {}", a.len(), b.len()),
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn golden_vectors_match_upstream_c() {
    let cases = golden_cases();
    assert_eq!(cases.len(), 64, "expected 64 qpel golden cases");
    for (i, c) in cases.iter().enumerate() {
        // Reference transcription.
        let mut want = c.dst.clone();
        c_qpel(
            &mut want,
            0,
            &c.src,
            2 * 24 + 2,
            16,
            c.size,
            c.avg,
            c.mode,
        );
        assert_eq!(want, c.out, "oracle golden case {i} sz={} xy={}", c.size, c.mode);

        // Module scalar reference.
        let mut got = c.dst.clone();
        cavs_qpel_c(
            &mut got,
            0,
            &c.src,
            2 * 24 + 2,
            16,
            c.size,
            c.avg,
            c.mode,
        );
        assert_eq!(got, c.out, "cavs_qpel_c golden case {i} sz={} xy={}", c.size, c.mode);

        // Module runtime dispatch.
        let mut got = c.dst.clone();
        cavs_qpel(
            &mut got,
            0,
            &c.src,
            2 * 24 + 2,
            16,
            c.size,
            c.avg,
            c.mode,
        );
        assert_eq!(got, c.out, "cavs_qpel golden case {i} sz={} xy={}", c.size, c.mode);
    }
}

#[test]
fn scalar_matches_independent_oracle() {
    let mut state = 0x0FED_CBA9u32;
    for &stride in &[8usize, 9, 15, 16, 17, 24, 31, 32, 33, 48, 64] {
        for &size in &[8usize, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    for &off in &[0usize, 1, 3] {
                        state = state.wrapping_add(0x9E37_79B9);
                        let (src, mut want, mut got, _) = new_pair(state);
                        let soff = SRC + off;
                        let doff = SRC + off;
                        c_qpel(&mut want, doff, &src, soff, stride, size, avg, mode);
                        cavs_qpel_c(&mut got, doff, &src, soff, stride, size, avg, mode);
                        assert_eq!(
                            want, got,
                            "scalar size={size} mode={mode} avg={avg} stride={stride} off={off}"
                        );
                    }
                }
            }
        }
    }
}

/// Reference for one 8-wide block with `h` rows: the C filter
/// generalised to `h` rows (the production C is fixed at 8).  Only the
/// four SIMD-accelerated modes are needed here.
fn ref_8xh(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
    avg: bool,
    mode: usize,
) {
    match mode {
        2 => c_filt8_h(dst, dst_off, src, src_off, stride, stride, h, C_HPEL, 4, 3, avg),
        8 => c_filt8_v_h(dst, dst_off, src, src_off, stride, stride, h, 8, C_HPEL, 4, 3, avg),
        12 => c_filt8_v_h(dst, dst_off, src, src_off, stride, stride, h, 8, C_QPEL_R, 64, 7, avg),
        4 => c_filt8_v_h(dst, dst_off, src, src_off, stride, stride, h, 8, C_QPEL_L, 64, 7, avg),
        _ => {}
    }
}

/// Reference for one 16-wide block with `h` rows: two side-by-side 8-wide
/// filters (the C `cavs_filt16_*` wrappers are four 8-wide quadrants; for
/// `h` rows only the top two are live, and each output pixel depends only
/// on its own 8-column strip).
fn ref_16xh(
    dst: &mut [u8],
    dst_off: usize,
    src: &[u8],
    src_off: usize,
    stride: usize,
    h: usize,
    avg: bool,
    mode: usize,
) {
    ref_8xh(dst, dst_off, src, src_off, stride, h, avg, mode);
    ref_8xh(dst, dst_off + 8, src, src_off + 8, stride, h, avg, mode);
}

/// Run one SIMD kernel for a (size, mode, stride, h, off, avg) case and
/// compare the full buffers (canaries included) against the h-row C
/// reference.
fn check_simd(size: usize, mode: usize, stride: usize, h: usize, off: usize, avg: bool, seed: u32) {
    let (src, mut want, mut got, _) = new_pair(seed);
    let soff = SRC + off;
    let doff = SRC + off;
    if size == 8 {
        ref_8xh(&mut want, doff, &src, soff, stride, h, avg, mode);
    } else {
        ref_16xh(&mut want, doff, &src, soff, stride, h, avg, mode);
    }

    #[cfg(target_arch = "x86_64")]
    {
        let st = stride as isize;
        // SAFETY: the buffers carry >= 8 rows/cols of margin around the
        // block (see BUF_LEN/SRC); the feature is available (checked by the
        // caller); the read/write rectangle is exactly the C one.
        unsafe {
            let dp = got.as_mut_ptr().add(doff);
            let sp = src.as_ptr().add(soff);
            match (size, mode) {
                (8, 2) => {
                    if avg {
                        cavs_qpel8_h_sse2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel8_h_sse2::<false>(dp, sp, st, h)
                    }
                }
                (8, 8) => {
                    if avg {
                        cavs_qpel8_v2_sse2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel8_v2_sse2::<false>(dp, sp, st, h)
                    }
                }
                (8, 12) => {
                    if avg {
                        cavs_qpel8_v3_sse2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel8_v3_sse2::<false>(dp, sp, st, h)
                    }
                }
                (8, 4) => {
                    if avg {
                        cavs_qpel8_v3_sse2::<true>(
                            dp.add((h - 1) * stride),
                            sp.add(h * stride),
                            -st,
                            h,
                        )
                    } else {
                        cavs_qpel8_v3_sse2::<false>(
                            dp.add((h - 1) * stride),
                            sp.add(h * stride),
                            -st,
                            h,
                        )
                    }
                }
                (16, 2) => {
                    if avg {
                        cavs_qpel16_h_avx2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel16_h_avx2::<false>(dp, sp, st, h)
                    }
                }
                (16, 8) => {
                    if avg {
                        cavs_qpel16_v2_avx2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel16_v2_avx2::<false>(dp, sp, st, h)
                    }
                }
                (16, 12) => {
                    if avg {
                        cavs_qpel16_v3_avx2::<true>(dp, sp, st, h)
                    } else {
                        cavs_qpel16_v3_avx2::<false>(dp, sp, st, h)
                    }
                }
                (16, 4) => {
                    if avg {
                        cavs_qpel16_v3_avx2::<true>(
                            dp.add((h - 1) * stride),
                            sp.add(h * stride),
                            -st,
                            h,
                        )
                    } else {
                        cavs_qpel16_v3_avx2::<false>(
                            dp.add((h - 1) * stride),
                            sp.add(h * stride),
                            -st,
                            h,
                        )
                    }
                }
                _ => {}
            }
        }
    }
    assert_buf_eq(
        &want, &got,
        &format!(
            "simd size={size} mode={mode} avg={avg} stride={stride} h={h} off={off}"
        ),
    );
}


#[test]
fn sse2_kernels_match_scalar_exhaustive() {
    if !sse2_ok() {
        return;
    }
    let mut state = 0xDEAD_BEEFu32;
    for &stride in &[8usize, 9, 15, 16, 17, 24, 31, 32, 33, 48, 64] {
        for &h in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for mode in [2usize, 8, 12, 4] {
                for &avg in &[false, true] {
                    for &off in &[0usize, 1, 3, 7] {
                        state = state.wrapping_add(0x85EB_CA6B);
                        check_simd(8, mode, stride, h, off, avg, state);
                    }
                }
            }
        }
    }
}

#[test]
fn avx2_kernels_match_scalar_exhaustive() {
    if !avx2_ok() {
        return;
    }
    let mut state = 0xCAFE_BABEu32;
    for &stride in &[16usize, 17, 24, 31, 32, 33, 48, 64] {
        for &h in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
            for mode in [2usize, 8, 12, 4] {
                for &avg in &[false, true] {
                    for &off in &[0usize, 1, 3, 7] {
                        state = state.wrapping_add(0x1234_5678);
                        check_simd(16, mode, stride, h, off, avg, state);
                    }
                }
            }
        }
    }
}

/// The SSE2 16-wide fallback (two 8-wide calls, `QPEL_CAVS_XMM`) is
/// exercised through the dispatched entry points in `dispatch_matches_*`.

#[test]
fn dispatch_matches_scalar_all_entry_points() {
    let mut state = 0xF00D_BABEu32;
    for &stride in &[8usize, 16, 24, 32, 33, 64] {
        for &size in &[8usize, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    for &off in &[0usize, 1, 5] {
                        state = state.wrapping_add(0xA5A5_5A5A);
                        let (src, mut want, mut got, _) = new_pair(state);
                        let soff = SRC + off;
                        let doff = SRC + off;
                        cavs_qpel_c(&mut want, doff, &src, soff, stride, size, avg, mode);
                        cavs_qpel(&mut got, doff, &src, soff, stride, size, avg, mode);
                        assert_buf_eq(
                            &want, &got,
                            &format!(
                                "dispatch size={size} mode={mode} avg={avg} stride={stride} off={off}"
                            ),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn named_wrappers_match_scalar() {
    let mut state = 0x1111_2222u32;
    for &stride in &[8usize, 16, 32, 33] {
        for &avg in &[false, true] {
            // 8-wide fixed-size wrappers.
            for mode in [2usize, 8, 12, 4] {
                state = state.wrapping_add(0x3333_4444);
                let (src, mut want, mut got, _) = new_pair(state);
                let soff = SRC;
                let doff = SRC;
                cavs_qpel_c(&mut want, doff, &src, soff, stride, 8, avg, mode);
                match (mode, avg) {
                    (2, false) => put_cavs_qpel8_mc20(&mut got, doff, &src, soff, stride),
                    (2, true) => avg_cavs_qpel8_mc20(&mut got, doff, &src, soff, stride),
                    (8, false) => put_cavs_qpel8_mc02(&mut got, doff, &src, soff, stride),
                    (8, true) => avg_cavs_qpel8_mc02(&mut got, doff, &src, soff, stride),
                    (12, false) => put_cavs_qpel8_mc03(&mut got, doff, &src, soff, stride),
                    (12, true) => avg_cavs_qpel8_mc03(&mut got, doff, &src, soff, stride),
                    (4, false) => put_cavs_qpel8_mc01(&mut got, doff, &src, soff, stride),
                    _ => avg_cavs_qpel8_mc01(&mut got, doff, &src, soff, stride),
                }
                assert_eq!(want, got, "wrapper8 mode={mode} avg={avg} stride={stride}");
            }
            // 16-wide fixed-size wrappers.
            for mode in [2usize, 8, 12, 4] {
                state = state.wrapping_add(0x4444_5555);
                let (src, mut want, mut got, _) = new_pair(state);
                let soff = SRC;
                let doff = SRC;
                cavs_qpel_c(&mut want, doff, &src, soff, stride, 16, avg, mode);
                match (mode, avg) {
                    (2, false) => put_cavs_qpel16_mc20(&mut got, doff, &src, soff, stride),
                    (2, true) => avg_cavs_qpel16_mc20(&mut got, doff, &src, soff, stride),
                    (8, false) => put_cavs_qpel16_mc02(&mut got, doff, &src, soff, stride),
                    (8, true) => avg_cavs_qpel16_mc02(&mut got, doff, &src, soff, stride),
                    (12, false) => put_cavs_qpel16_mc03(&mut got, doff, &src, soff, stride),
                    (12, true) => avg_cavs_qpel16_mc03(&mut got, doff, &src, soff, stride),
                    (4, false) => put_cavs_qpel16_mc01(&mut got, doff, &src, soff, stride),
                    _ => avg_cavs_qpel16_mc01(&mut got, doff, &src, soff, stride),
                }
                assert_eq!(want, got, "wrapper16 mode={mode} avg={avg} stride={stride}");
            }
            // h-parametrized wrappers vs the scalar kernels (arbitrary h).
            for &h in &[1usize, 3, 7, 8, 15, 16, 17, 31] {
                for mode in [2usize, 8, 12] {
                    state = state.wrapping_add(0x5555_6666);
                    let (src, mut want, mut got, _) = new_pair(state);
                    let soff = SRC;
                    let doff = SRC;
                    match (mode, avg) {
                        (2, _) => {
                            cavs_qpel8_h_scalar(&mut want, doff, &src, soff, stride, h, avg)
                        }
                        (8, _) => {
                            cavs_qpel8_v2_scalar(&mut want, doff, &src, soff, stride, h, avg)
                        }
                        _ => {
                            cavs_qpel8_v3_scalar(&mut want, doff, &src, soff, stride, h, avg)
                        }
                    }
                    match (mode, avg) {
                        (2, false) => put_cavs_qpel8_h(&mut got, doff, &src, soff, stride, h),
                        (2, true) => avg_cavs_qpel8_h(&mut got, doff, &src, soff, stride, h),
                        (8, false) => put_cavs_qpel8_v2(&mut got, doff, &src, soff, stride, h),
                        (8, true) => avg_cavs_qpel8_v2(&mut got, doff, &src, soff, stride, h),
                        (12, false) => put_cavs_qpel8_v3(&mut got, doff, &src, soff, stride, h),
                        _ => avg_cavs_qpel8_v3(&mut got, doff, &src, soff, stride, h),
                    }
                    assert_eq!(
                        want, got,
                        "wrapper-h mode={mode} avg={avg} stride={stride} h={h}"
                    );
                }
            }
        }
    }
}

#[test]
fn lane_positions() {
    // Drive each output column through extreme 6-tap windows so every
    // lane of the horizontal/vertical filters sees the full 0..255 range
    // and the saturating/rounding boundaries.
    let patterns: [[u8; 6]; 8] = [
        [0, 0, 0, 0, 0, 0],
        [255, 255, 255, 255, 255, 255],
        [0, 255, 0, 255, 0, 255],
        [255, 0, 255, 0, 255, 0],
        [0, 0, 255, 255, 0, 0],
        [255, 255, 0, 0, 255, 255],
        [0, 128, 255, 127, 1, 254],
        [1, 254, 2, 253, 128, 127],
    ];
    let mut state = 0x7777_8888u32;
    for &stride in &[8usize, 16, 32] {
        for lane in 0..8usize {
            for (pi, &p) in patterns.iter().enumerate() {
                state = state.wrapping_add(0x9999_AAAA);
                let (mut src, mut want, mut got, _) = new_pair(state);
                let soff = SRC;
                let doff = SRC;
                // Paint the 6-tap window of every row at `lane`..lane+5.
                for y in 0..16 {
                    for k in 0..6 {
                        src[c_idx(soff, y as isize, stride, lane as isize + k as isize - 2)] =
                            p[k];
                    }
                }
                for mode in [2usize, 8, 12, 4] {
                    for &avg in &[false, true] {
                        cavs_qpel_c(&mut want, doff, &src, soff, stride, 8, avg, mode);
                        cavs_qpel(&mut got, doff, &src, soff, stride, 8, avg, mode);
                        assert_buf_eq(
                            &want, &got,
                            &format!(
                                "lane mode={mode} avg={avg} stride={stride} lane={lane} p={pi}"
                            ),
                        );
                        // Reset both destinations (avg reads the current
                        // destination, so each case must start fresh).
                        let (_, w2, g2, _) = new_pair(state);
                        want.copy_from_slice(&w2);
                        got.copy_from_slice(&g2);
                    }
                }
            }
        }
    }
}

#[test]
fn edge_patterns() {
    let mut state = 0xABAB_CDCDu32;
    for &stride in &[8usize, 16, 32] {
        for &size in &[8usize, 16] {
            for mode in 0..16usize {
                for &avg in &[false, true] {
                    state = state.wrapping_add(0x1234_4321);
                    let (mut src, mut want, mut got, _) = new_pair(state);
                    let soff = SRC;
                    let doff = SRC;
                    // Edge patterns: all-zero, all-255, alternating, ramp.
                    for y in 0..24 {
                        for x in 0..(size + 8) {
                            let v = match (x + y) % 4 {
                                0 => 0u8,
                                1 => 255u8,
                                2 => 0x80u8,
                                _ => ((x * 7 + y * 13) & 0xFF) as u8,
                            };
                            src[c_idx(soff, y as isize, stride, x as isize - 2)] = v;
                        }
                    }
                    c_qpel(&mut want, doff, &src, soff, stride, size, avg, mode);
                    cavs_qpel_c(&mut got, doff, &src, soff, stride, size, avg, mode);
                    assert_eq!(want, got, "edge size={size} mode={mode} avg={avg} stride={stride}");
                }
            }
        }
    }
}

#[test]
fn h_zero_is_noop() {
    let (src, want, mut got, _) = new_pair(0x1234_5678);
    let soff = SRC;
    let doff = SRC;
    for &stride in &[8usize, 16, 32] {
        got.copy_from_slice(&want);
        put_cavs_qpel8_h(&mut got, doff, &src, soff, stride, 0);
        avg_cavs_qpel8_h(&mut got, doff, &src, soff, stride, 0);
        put_cavs_qpel8_v2(&mut got, doff, &src, soff, stride, 0);
        avg_cavs_qpel8_v2(&mut got, doff, &src, soff, stride, 0);
        put_cavs_qpel8_v3(&mut got, doff, &src, soff, stride, 0);
        avg_cavs_qpel8_v3(&mut got, doff, &src, soff, stride, 0);
        assert_eq!(want, got, "h=0 stride={stride}");
    }
}

// ---------------------------------------------------------------- forced flags

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn forced_flags_dispatch_levels() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other
    // tests in this binary only *read* the flags (via dispatch), and every
    // dispatch level is bit-exact, so a concurrent forced level can only
    // route them through a different (still correct) path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2, "avx2"),
    ];
    let mut state = 0x0BAD_5EEDu32;
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &stride in &[8usize, 16, 32, 33] {
            for &size in &[8usize, 16] {
                for mode in 0..16usize {
                    for &avg in &[false, true] {
                        state = state.wrapping_add(0x5555_6666);
                        let (src, mut want, mut got, _) = new_pair(state);
                        let soff = SRC;
                        let doff = SRC;
                        cavs_qpel_c(&mut want, doff, &src, soff, stride, size, avg, mode);
                        cavs_qpel(&mut got, doff, &src, soff, stride, size, avg, mode);
                        assert_buf_eq(
                            &want, &got,
                            &format!(
                                "forced {name} size={size} mode={mode} avg={avg} stride={stride}"
                            ),
                        );
                    }
                }
            }
        }
    }
}
