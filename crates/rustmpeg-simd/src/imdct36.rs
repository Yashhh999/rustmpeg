//! 36-point IMDCT (MPEG audio Layer III) — clean-room Rust port of the C
//! reference `libavcodec/mpegaudiodsp_template.c` (`imdct36`,
//! `ff_imdct36_blocks`, float path) plus the window-table generation from
//! `libavcodec/mpegaudiodsp.c` (`mpadsp_init_tabs`) and
//! `libavcodec/x86/mpegaudiodsp.c` (`ff_mpadsp_init_x86_tabs`), with SIMD
//! kernels vectorizing the C reference's operation order.
//!
//! # Kernels
//!
//! | Rust | upstream |
//! |---|---|
//! | [`imdct36_scalar`] | C `imdct36()` (float), verbatim operation order |
//! | [`imdct36_sse2`] / [`imdct36_sse3`] / [`imdct36_ssse3`] / [`imdct36_avx`] / [`imdct36_avx2`] | bit-exact SIMD vectorization of C `imdct36()` |
//! | [`four_imdct36_scalar`] | 4× C `imdct36()` (the C driver's semantics) |
//! | [`four_imdct36_sse`] / [`four_imdct36_avx`] | 4× single-block bit-exact kernel |
//! | [`imdct36_blocks_scalar`] | C `ff_imdct36_blocks_float()` |
//! | [`imdct36_blocks`] | dispatching driver (`imdct36_blocks_{sse2,sse3,ssse3,avx,avx2}`) |
//!
//! # Bit-exactness
//!
//! Every SIMD path is bit-exact with the scalar C reference (verified by
//! exhaustive differential tests against a compiled C oracle — see
//! `tests/oracle_simd_imdct36.rs`). The vectorization parallelizes the C
//! reference's inherent independence:
//!   * `tmp[0..18]` — 2-lane SSE (j = 0/1 even/odd split),
//!   * `out`/`buf`  — 4-lane SSE (j = 0..3),
//!   * prefix sums & final stage — scalar (18 elements, trivial).
//! Every lane runs the exact C operation sequence, so the results are
//! bit-identical to `imdct36_scalar`.
//!
//! # TRAP: the upstream asm is NOT bit-exact with C
//!
//! `libavcodec/x86/imdct36.asm` restructures the transform (vectorized prefix
//! sums, a fused "populate tmp" stage, butterfly networks) and is **not**
//! bit-exact with the C reference. This was verified empirically by
//! assembling the actual FFmpeg release/9.1 `imdct36.asm` with nasm and
//! differential-testing it against the C reference: ~46% of random inputs
//! differ by a few ulps. FFmpeg has no checkasm coverage for imdct36.
//!
//! This project's contract (`ctx_simd_asm.md`) is bit-exactness with the C
//! reference, so the dispatched kernels here vectorize the **C reference's
//! operation order** instead of the asm's. The asm's algorithm structure is
//! documented in the translation notes below; a faithful asm port would
//! require relaxing the bit-exactness contract (it is not what upstream FATE
//! checks either — the MP3 float decoder's FATE refs are generated with the
//! SIMD path enabled).
//!
//! # Other documented deviations
//!
//! * The C `imdct36()` modifies `in` in place (prefix sums); the SIMD kernels
//!   here do not write `in` back (`inp: &[f32]`), matching the upstream asm.
//!   The caller never reads `in` after the call, so this is unobservable.
//! * All loads/stores are unaligned (per the crate contract); the asm's
//!   aligned `movaps` paths are not reproduced.
//! * NaN/Inf **payload** propagation is compiler-optimization dependent (the
//!   C reference itself hashes differently at -O0 vs -O2), so the bit-exact
//!   oracle uses finite f32 inputs; NaN/Inf handling is covered by a tolerant
//!   test. The scalar reference pins NaN propagation to x86 hardware
//!   behaviour via scalar SSE intrinsics (see `fa`/`fs`/`fm`).
//! * On x86-64 the asm `SWAP` is a register rename; here it is a plain
//!   variable swap. This port is x86-64-only for the SIMD paths (scalar
//!   works everywhere).
//!
//! # Window tables
//!
//! [`mdct_win_float`] reproduces `ff_mdct_win_float[8][40]` and
//! [`mdct_win_sse`] reproduces the interleaved `mdct_win_sse[2][4][160]`
//! used by the fused four-block kernel. Both are generated with the exact
//! double-precision formula from `mpadsp_init_tabs` and cached in a
//! `OnceLock`.

use std::sync::OnceLock;

use crate::dispatch;
use rustmpeg_util::cpu::{AV_CPU_FLAG_AVX, AV_CPU_FLAG_SSE3};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{_mm_add_ss, _mm_cvtss_f32, _mm_mul_ss, _mm_set_ss, _mm_sub_ss};

/// Number of subbands (output stride of a single IMDCT36 block).
pub const SBLIMIT: usize = 32;
/// `MDCT_BUF_SIZE = FFALIGN(36, 2*4)` — window length.
pub const MDCT_BUF_SIZE: usize = 40;
/// `IMDCT_SCALAR` for the float path (`mpegaudio.h`).
const IMDCT_SCALAR: f64 = 1.759;

// ---------------------------------------------------------------------------
// C reference constants (float path of mpegaudiodsp_template.c)
// ---------------------------------------------------------------------------

/// `cos(pi*i/18)` halved, `FIXHR(x) = (float)(x)`.
const C1: f32 = (0.98480775301220805936f64 / 2.0) as f32;
const C2: f32 = (0.93969262078590838405f64 / 2.0) as f32;
const C3: f32 = (0.86602540378443864676f64 / 2.0) as f32;
const C4: f32 = (0.76604444311897803520f64 / 2.0) as f32;
const C5: f32 = (0.64278760968653932632f64 / 2.0) as f32;
/// `C6` is defined by the C reference but unused by `imdct36` (kept for
/// completeness / verbatim fidelity).
#[allow(dead_code)]
const C6: f32 = (0.5f64 / 2.0) as f32;
const C7: f32 = (0.34202014332566873304f64 / 2.0) as f32;
const C8: f32 = (0.17364817766693034885f64 / 2.0) as f32;

/// `0.5 / cos(pi*(2*i+1)/36)`, `FIXR(x) = (float)(x)`.
const ICOS36: [f32; 9] = [
    0.50190991877167369479f64 as f32,
    0.51763809020504152469f64 as f32,
    0.55168895948124587824f64 as f32,
    0.61038729438072803416f64 as f32,
    0.70710678118654752439f64 as f32,
    0.87172339781054900991f64 as f32,
    1.18310079157624925896f64 as f32,
    1.93185165257813657349f64 as f32,
    5.73685662283492756461f64 as f32,
];

/// `0.5 / cos(pi*(2*i+1)/36)` halved (last element commented out upstream).
const ICOS36H: [f32; 9] = [
    (0.50190991877167369479f64 / 2.0) as f32,
    (0.51763809020504152469f64 / 2.0) as f32,
    (0.55168895948124587824f64 / 2.0) as f32,
    (0.61038729438072803416f64 / 2.0) as f32,
    (0.70710678118654752439f64 / 2.0) as f32,
    (0.87172339781054900991f64 / 2.0) as f32,
    (1.18310079157624925896f64 / 4.0) as f32,
    (1.93185165257813657349f64 / 4.0) as f32,
    0.0,
];

// ---------------------------------------------------------------------------
// Window tables
// ---------------------------------------------------------------------------

static MDCT_WIN_FLOAT: OnceLock<[[f32; MDCT_BUF_SIZE]; 8]> = OnceLock::new();
static MDCT_WIN_SSE: OnceLock<[[[f32; 4 * MDCT_BUF_SIZE]; 4]; 2]> = OnceLock::new();

/// `ff_mdct_win_float[8][MDCT_BUF_SIZE]` (verbatim `mpadsp_init_tabs`).
pub fn mdct_win_float() -> &'static [[f32; MDCT_BUF_SIZE]; 8] {
    MDCT_WIN_FLOAT.get_or_init(|| {
        let mut win = [[0f32; MDCT_BUF_SIZE]; 8];
        for i in 0..36 {
            for j in 0..4 {
                if j == 2 && i % 3 != 1 {
                    continue;
                }
                let mut d = (std::f64::consts::PI * (i as f64 + 0.5) / 36.0).sin();
                if j == 1 {
                    if i >= 30 {
                        d = 0.0;
                    } else if i >= 24 {
                        d = (std::f64::consts::PI * (i as f64 - 18.0 + 0.5) / 12.0).sin();
                    } else if i >= 18 {
                        d = 1.0;
                    }
                } else if j == 3 {
                    if i < 6 {
                        d = 0.0;
                    } else if i < 12 {
                        d = (std::f64::consts::PI * (i as f64 - 6.0 + 0.5) / 12.0).sin();
                    } else if i < 18 {
                        d = 1.0;
                    }
                }
                // merge last stage of imdct into the window coefficients
                d *= 0.5 * IMDCT_SCALAR / (std::f64::consts::PI * (2 * i + 19) as f64 / 72.0).cos();
                if j == 2 {
                    win[2][i / 3] = (d / (1 << 5) as f64) as f32;
                } else {
                    let idx = if i < 18 { i } else { i + (MDCT_BUF_SIZE / 2 - 18) };
                    win[j][idx] = (d / (1 << 5) as f64) as f32;
                }
            }
        }
        // NOTE: we do frequency inversion after the MDCT by changing
        // the sign of the right window coefs
        for j in 0..4 {
            for i in (0..MDCT_BUF_SIZE).step_by(2) {
                win[j + 4][i] = win[j][i];
                win[j + 4][i + 1] = -win[j][i + 1];
            }
        }
        win
    })
}

/// `mdct_win_sse[2][4][4*40]` (verbatim `ff_mpadsp_init_x86_tabs`).
pub fn mdct_win_sse() -> &'static [[[f32; 4 * MDCT_BUF_SIZE]; 4]; 2] {
    MDCT_WIN_SSE.get_or_init(|| {
        let w = mdct_win_float();
        let mut t = [[[0f32; 4 * MDCT_BUF_SIZE]; 4]; 2];
        for j in 0..4 {
            for i in 0..40 {
                t[0][j][4 * i] = w[j][i];
                t[0][j][4 * i + 1] = w[j + 4][i];
                t[0][j][4 * i + 2] = w[j][i];
                t[0][j][4 * i + 3] = w[j + 4][i];
                t[1][j][4 * i] = w[0][i];
                t[1][j][4 * i + 1] = w[4][i];
                t[1][j][4 * i + 2] = w[j][i];
                t[1][j][4 * i + 3] = w[j + 4][i];
            }
        }
        t
    })
}

// ---------------------------------------------------------------------------
// Scalar C reference
// ---------------------------------------------------------------------------

// NaN-payload-pinning float ops. On x86-64 these use the scalar SSE
// intrinsics, which map 1:1 to the hardware instructions and therefore
// propagate NaN payloads exactly like the compiled C reference (the
// destination operand's NaN wins). Plain Rust `fadd`/`fmul` is NOT sufficient:
// LLVM canonicalizes both-NaN results to 0x7FC00000 even behind `black_box`
// for some expression shapes, which differs from gcc/x86.
#[cfg(target_arch = "x86_64")]
#[inline]
fn fa(a: f32, b: f32) -> f32 {
    // SAFETY: SSE is x86-64 baseline; the intrinsics are single-instruction
    // scalar ops with no alignment or CPU-feature requirements.
    unsafe { _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b))) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
fn fs(a: f32, b: f32) -> f32 {
    // SAFETY: SSE is x86-64 baseline.
    unsafe { _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b))) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
fn fm(a: f32, b: f32) -> f32 {
    // SAFETY: SSE is x86-64 baseline.
    unsafe { _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(a), _mm_set_ss(b))) }
}
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fa(a: f32, b: f32) -> f32 {
    a + b
}
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fs(a: f32, b: f32) -> f32 {
    a - b
}
#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fm(a: f32, b: f32) -> f32 {
    a * b
}

macro_rules! fadd {
    ($a:expr, $b:expr) => {
        fa($a, $b)
    };
}
macro_rules! fsub {
    ($a:expr, $b:expr) => {
        fs($a, $b)
    };
}
macro_rules! fmul {
    ($a:expr, $b:expr) => {
        fm($a, $b)
    };
}

/// C `imdct36()` (float path), verbatim operation order.
///
/// * `out` — at least `17*SBLIMIT + 1` floats (writes `out[k*SBLIMIT]`, `k=0..17`).
/// * `buf` — at least `4*17 + 1` floats (reads/writes `buf[4*k]`, `k=0..17`).
/// * `inp` — exactly 18 floats, **modified in place** (prefix sums), like C.
/// * `win` — at least 38 floats (`win[0..=17]`, `win[20..=37]`).
pub fn imdct36_scalar(out: &mut [f32], buf: &mut [f32], inp: &mut [f32], win: &[f32]) {
    let mut tmp = [0f32; 18];

    for i in (1..18).rev() {
        inp[i] = fadd!(inp[i], inp[i - 1]);
    }
    for i in (3..18).rev().step_by(2) {
        inp[i] = fadd!(inp[i], inp[i - 2]);
    }

    for j in 0..2 {
        // tmp1 = tmp + j; in1 = in + j
        let t2 = fsub!(fadd!(inp[j + 8], inp[j + 16]), inp[j + 4]);

        let t3 = fadd!(inp[j], fmul!(inp[j + 12], 0.5)); // SHR(in1[2*6],1)
        let t1 = fsub!(inp[j], inp[j + 12]);
        tmp[j + 6] = fsub!(t1, fmul!(t2, 0.5)); // SHR(t2,1)
        tmp[j + 16] = fadd!(t1, t2);

        let t0 = fmul!(2.0 * C2, fadd!(inp[j + 4], inp[j + 8]));
        let t1 = fmul!(-2.0 * C8, fsub!(inp[j + 8], inp[j + 16]));
        let t2 = fmul!(-2.0 * C4, fadd!(inp[j + 4], inp[j + 16]));

        tmp[j + 10] = fsub!(fsub!(t3, t0), t2);
        tmp[j + 2] = fadd!(fadd!(t3, t0), t1);
        tmp[j + 14] = fsub!(fadd!(t3, t2), t1);

        tmp[j + 4] = fmul!(-2.0 * C3, fsub!(fadd!(inp[j + 10], inp[j + 14]), inp[j + 2]));
        let t2 = fmul!(2.0 * C1, fadd!(inp[j + 2], inp[j + 10]));
        let t3 = fmul!(-2.0 * C7, fsub!(inp[j + 10], inp[j + 14]));
        let t0 = fmul!(2.0 * C3, inp[j + 6]);

        let t1 = fmul!(-2.0 * C5, fadd!(inp[j + 2], inp[j + 14]));

        tmp[j] = fadd!(fadd!(t2, t3), t0);
        tmp[j + 12] = fsub!(fadd!(t2, t1), t0);
        tmp[j + 8] = fsub!(fsub!(t3, t1), t0);
    }

    let mut i = 0;
    for j in 0..4 {
        let t0 = tmp[i];
        let t1 = tmp[i + 2];
        let s0 = fadd!(t1, t0);
        let s2 = fsub!(t1, t0);

        let t2 = tmp[i + 1];
        let t3 = tmp[i + 3];
        let s1 = fmul!(2.0 * ICOS36H[j], fadd!(t3, t2));
        let s3 = fmul!(ICOS36[8 - j], fsub!(t3, t2));

        let t0 = fadd!(s0, s1);
        let t1 = fsub!(s0, s1);
        out[(9 + j) * SBLIMIT] = fadd!(fmul!(win[9 + j], t1), buf[4 * (9 + j)]);
        out[(8 - j) * SBLIMIT] = fadd!(fmul!(win[8 - j], t1), buf[4 * (8 - j)]);
        buf[4 * (9 + j)] = fmul!(win[MDCT_BUF_SIZE / 2 + 9 + j], t0);
        buf[4 * (8 - j)] = fmul!(win[MDCT_BUF_SIZE / 2 + 8 - j], t0);

        let t0 = fadd!(s2, s3);
        let t1 = fsub!(s2, s3);
        out[(9 + 8 - j) * SBLIMIT] = fadd!(fmul!(win[9 + 8 - j], t1), buf[4 * (9 + 8 - j)]);
        out[j * SBLIMIT] = fadd!(fmul!(win[j], t1), buf[4 * j]);
        buf[4 * (9 + 8 - j)] = fmul!(win[MDCT_BUF_SIZE / 2 + 9 + 8 - j], t0);
        buf[4 * j] = fmul!(win[MDCT_BUF_SIZE / 2 + j], t0);
        i += 4;
    }

    let s0 = tmp[16];
    let s1 = fmul!(2.0 * ICOS36H[4], tmp[17]);
    let t0 = fadd!(s0, s1);
    let t1 = fsub!(s0, s1);
    out[(9 + 4) * SBLIMIT] = fadd!(fmul!(win[9 + 4], t1), buf[4 * (9 + 4)]);
    out[(8 - 4) * SBLIMIT] = fadd!(fmul!(win[8 - 4], t1), buf[4 * (8 - 4)]);
    buf[4 * (9 + 4)] = fmul!(win[MDCT_BUF_SIZE / 2 + 9 + 4], t0);
    buf[4 * (8 - 4)] = fmul!(win[MDCT_BUF_SIZE / 2 + 8 - 4], t0);
}

/// C-driver semantics for one group of 4 blocks: 4 sequential
/// [`imdct36_scalar`] calls. The per-block windows are recovered from the
/// interleaved `mdct_win_sse()[sw][bt]` table exactly as the fused asm kernel
/// consumes them (`win[4*k + b]` = block `b`'s window coefficient `k`), which
/// is provably the same set of windows the C driver picks.
///
/// * `out` — at least `17*SBLIMIT + 4` floats.
/// * `buf` — at least `4*17 + 4` floats.
/// * `inp` — at least `4*18` floats (modified in place).
/// * `win_sse` — one 160-float interleaved window table.
pub fn four_imdct36_scalar(
    out: &mut [f32],
    buf: &mut [f32],
    inp: &mut [f32],
    win_sse: &[f32],
) {
    // Recover the four per-block windows from the interleaved table.
    let mut wb = [[0f32; MDCT_BUF_SIZE]; 4];
    for k in 0..MDCT_BUF_SIZE {
        for b in 0..4 {
            wb[b][k] = win_sse[4 * k + b];
        }
    }
    let mut o = 0usize;
    let mut b = 0usize;
    let mut ip = 0usize;
    for (j, win) in wb.iter().enumerate() {
        imdct36_scalar(
            &mut out[o..],
            &mut buf[b..],
            &mut inp[ip..ip + 18],
            win,
        );
        ip += 18;
        b += if j & 3 != 3 { 1 } else { 72 - 3 };
        o += 1;
    }
}

/// C `ff_imdct36_blocks_float()`, verbatim.
///
/// * `out` — at least `17*SBLIMIT + count` floats.
/// * `buf` — at least `4*17 + count` floats.
/// * `inp` — at least `18*count` floats (modified in place).
pub fn imdct36_blocks_scalar(
    out: &mut [f32],
    buf: &mut [f32],
    inp: &mut [f32],
    count: usize,
    switch_point: i32,
    block_type: usize,
) {
    let w = mdct_win_float();
    let mut o = 0usize;
    let mut b = 0usize;
    let mut ip = 0usize;
    for j in 0..count {
        let win_idx = if switch_point != 0 && j < 2 { 0 } else { block_type };
        let win = &w[win_idx + if j & 1 != 0 { 4 } else { 0 }];
        imdct36_scalar(&mut out[o..], &mut buf[b..], &mut inp[ip..ip + 18], win);
        ip += 18;
        b += if j & 3 != 3 { 1 } else { 72 - 3 };
        o += 1;
    }
}

// ---------------------------------------------------------------------------
// Runtime dispatch
// ---------------------------------------------------------------------------

#[inline]
fn has_avx() -> bool {
    dispatch::supports(AV_CPU_FLAG_AVX)
}

/// Dispatch: AVX2 > AVX > SSSE3 > SSE3 > SSE2 > scalar.
#[inline]
pub fn imdct36_blocks(
    out: &mut [f32],
    buf: &mut [f32],
    inp: &mut [f32],
    count: usize,
    switch_point: i32,
    block_type: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the feature is checked before each call; the kernels only
        // use unaligned loads/stores and the documented slice lengths.
        unsafe {
            if dispatch::has_avx2() {
                return imp::imdct36_blocks_avx2(out, buf, inp, count, switch_point, block_type);
            }
            if has_avx() {
                return imp::imdct36_blocks_avx(out, buf, inp, count, switch_point, block_type);
            }
            if dispatch::has_ssse3() {
                return imp::imdct36_blocks_ssse3(out, buf, inp, count, switch_point, block_type);
            }
            if dispatch::supports(AV_CPU_FLAG_SSE3) {
                return imp::imdct36_blocks_sse3(out, buf, inp, count, switch_point, block_type);
            }
            if dispatch::has_sse2() {
                return imp::imdct36_blocks_sse2(out, buf, inp, count, switch_point, block_type);
            }
        }
    }
    imdct36_blocks_scalar(out, buf, inp, count, switch_point, block_type)
}

// ---------------------------------------------------------------------------
// SIMD: bit-exact vectorizations of the C reference
// ---------------------------------------------------------------------------
//
// TRAP (documented): the upstream libavcodec/x86/imdct36.asm restructures the
// transform (vectorized prefix sums, a fused "populate tmp" stage, butterfly
// networks) and is NOT bit-exact with the C reference. This was verified
// empirically by assembling the actual FFmpeg release/9.1 imdct36.asm with
// nasm and differential-testing it against the C reference: ~46% of random
// inputs differ by a few ulps (FFmpeg has no checkasm coverage for imdct36).
//
// This project's contract (ctx_simd_asm.md) is bit-exactness with the C
// reference, so the dispatched kernels below vectorize the C reference's
// operation order instead of the asm's:
//   * prefix sums  — scalar (18 elements, trivial),
//   * tmp[0..18]   — 2-lane SSE (j = 0/1 even/odd split), every lane runs the
//                    exact C operation sequence,
//   * out/buf      — 4-lane SSE (j = 0..3), exact C operation sequence,
//   * final stage  — scalar.
// The result is bit-identical to imdct36_scalar for all inputs (verified by
// exhaustive differential tests, including against a compiled C oracle).

#[cfg(target_arch = "x86_64")]
mod imp {
    use super::{
        fa, mdct_win_float, SBLIMIT, C1, C2, C3, C4, C5, C7, C8, ICOS36, ICOS36H,
    };
    use core::arch::x86_64::*;

    /// Load 2 f32 (low lane) — unaligned.
    #[inline]
    unsafe fn load2(p: *const f32) -> __m128 {
        // SAFETY: reads 8 bytes at `p`.
        unsafe { _mm_castsi128_ps(_mm_loadl_epi64(p as *const __m128i)) }
    }

    /// Bit-exact single-block IMDCT36 (C operation order, SIMD-vectorized).
    ///
    /// `inp` is NOT modified (the C reference modifies it in place; the caller
    /// never reads it afterwards, so this is unobservable).
    macro_rules! imdct36_exact {
        ($fn_name:ident, $target:expr) => {
            #[target_feature(enable = $target)]
            pub(super) unsafe fn $fn_name(
                out: &mut [f32],
                buf: &mut [f32],
                inp: &[f32],
                win: &[f32],
            ) {
                use core::arch::x86_64::*;
                // SAFETY: the caller checked the target feature; every
                // load/store is unaligned; slice lengths are documented on the
                // public API.
                unsafe {
                    let out_p = out.as_mut_ptr();
                    let buf_p = buf.as_mut_ptr();
                    let win_p = win.as_ptr();

                    // ---- prefix sums (exact C order) ----
                    let mut a = [0f32; 18];
                    a.copy_from_slice(&inp[..18]);
                    for i in (1..18).rev() {
                        a[i] = fa(a[i], a[i - 1]);
                    }
                    for i in (3..18).rev().step_by(2) {
                        a[i] = fa(a[i], a[i - 2]);
                    }
                    let ap = a.as_ptr();

                    // ---- tmp[0..18]: 2-lane SIMD (j = 0/1) ----
                    // v[k] = { a[2k], a[2k+1] } = { even, odd } = C's in1[2k].
                    let v0 = load2(ap);
                    let v1 = load2(ap.add(2));
                    let v2 = load2(ap.add(4));
                    let v3 = load2(ap.add(6));
                    let v4 = load2(ap.add(8));
                    let v5 = load2(ap.add(10));
                    let v6 = load2(ap.add(12));
                    let v7 = load2(ap.add(14));
                    let v8 = load2(ap.add(16));

                    let half = _mm_set1_ps(0.5);
                    let t2 = _mm_sub_ps(_mm_add_ps(v4, v8), v2);
                    let t3 = _mm_add_ps(v0, _mm_mul_ps(v6, half));
                    let t1 = _mm_sub_ps(v0, v6);
                    let tmp6 = _mm_sub_ps(t1, _mm_mul_ps(t2, half));
                    let tmp16 = _mm_add_ps(t1, t2);
                    let t0 = _mm_mul_ps(_mm_set1_ps(2.0 * C2), _mm_add_ps(v2, v4));
                    let t1 = _mm_mul_ps(_mm_set1_ps(-2.0 * C8), _mm_sub_ps(v4, v8));
                    let t2 = _mm_mul_ps(_mm_set1_ps(-2.0 * C4), _mm_add_ps(v2, v8));
                    let tmp10 = _mm_sub_ps(_mm_sub_ps(t3, t0), t2);
                    let tmp2 = _mm_add_ps(_mm_add_ps(t3, t0), t1);
                    let tmp14 = _mm_sub_ps(_mm_add_ps(t3, t2), t1);
                    let tmp4 = _mm_mul_ps(
                        _mm_set1_ps(-2.0 * C3),
                        _mm_sub_ps(_mm_add_ps(v5, v7), v1),
                    );
                    let t2 = _mm_mul_ps(_mm_set1_ps(2.0 * C1), _mm_add_ps(v1, v5));
                    let t3 = _mm_mul_ps(_mm_set1_ps(-2.0 * C7), _mm_sub_ps(v5, v7));
                    let t0 = _mm_mul_ps(_mm_set1_ps(2.0 * C3), v3);
                    let t1 = _mm_mul_ps(_mm_set1_ps(-2.0 * C5), _mm_add_ps(v1, v7));
                    let tmp0 = _mm_add_ps(_mm_add_ps(t2, t3), t0);
                    let tmp12 = _mm_sub_ps(_mm_add_ps(t2, t1), t0);
                    let tmp8 = _mm_sub_ps(_mm_sub_ps(t3, t1), t0);

                    // ---- pack tmp into 4-lane j = 0..3 vectors ----
                    let ac = _mm_unpacklo_ps(tmp0, tmp4);
                    let eg = _mm_unpacklo_ps(tmp8, tmp12);
                    let t0 = _mm_shuffle_ps(ac, eg, 0x44);
                    let t2 = _mm_shuffle_ps(ac, eg, 0xee);
                    let bd = _mm_unpacklo_ps(tmp2, tmp6);
                    let fh = _mm_unpacklo_ps(tmp10, tmp14);
                    let t1 = _mm_shuffle_ps(bd, fh, 0x44);
                    let t3 = _mm_shuffle_ps(bd, fh, 0xee);

                    // ---- second loop (4-lane SIMD, j = 0..3) ----
                    let s0 = _mm_add_ps(t1, t0);
                    let s2 = _mm_sub_ps(t1, t0);
                    let icos36h2 = _mm_set_ps(
                        2.0 * ICOS36H[3],
                        2.0 * ICOS36H[2],
                        2.0 * ICOS36H[1],
                        2.0 * ICOS36H[0],
                    );
                    let s1 = _mm_mul_ps(icos36h2, _mm_add_ps(t3, t2));
                    let icos36rev = _mm_set_ps(ICOS36[5], ICOS36[6], ICOS36[7], ICOS36[8]);
                    let s3 = _mm_mul_ps(icos36rev, _mm_sub_ps(t3, t2));
                    let t0a = _mm_add_ps(s0, s1);
                    let t1a = _mm_sub_ps(s0, s1);
                    let t0b = _mm_add_ps(s2, s3);
                    let t1b = _mm_sub_ps(s2, s3);

                    // out[(9+j)*SBLIMIT] = win[9+j]*t1a + buf[4*(9+j)]
                    let w9 = _mm_loadu_ps(win_p.add(9));
                    let b9 = _mm_set_ps(
                        *buf_p.add(48),
                        *buf_p.add(44),
                        *buf_p.add(40),
                        *buf_p.add(36),
                    );
                    let r_out9 = _mm_add_ps(_mm_mul_ps(w9, t1a), b9);
                    // out[(8-j)*SBLIMIT] = win[8-j]*t1a + buf[4*(8-j)]
                    let w8 = _mm_set_ps(
                        *win_p.add(5),
                        *win_p.add(6),
                        *win_p.add(7),
                        *win_p.add(8),
                    );
                    let b8 = _mm_set_ps(
                        *buf_p.add(20),
                        *buf_p.add(24),
                        *buf_p.add(28),
                        *buf_p.add(32),
                    );
                    let r_out8 = _mm_add_ps(_mm_mul_ps(w8, t1a), b8);
                    // out[(17-j)*SBLIMIT] = win[17-j]*t1b + buf[4*(17-j)]
                    let w17 = _mm_set_ps(
                        *win_p.add(14),
                        *win_p.add(15),
                        *win_p.add(16),
                        *win_p.add(17),
                    );
                    let b17 = _mm_set_ps(
                        *buf_p.add(56),
                        *buf_p.add(60),
                        *buf_p.add(64),
                        *buf_p.add(68),
                    );
                    let r_out17 = _mm_add_ps(_mm_mul_ps(w17, t1b), b17);
                    // out[j*SBLIMIT] = win[j]*t1b + buf[4*j]
                    let w0 = _mm_loadu_ps(win_p);
                    let b0 = _mm_set_ps(
                        *buf_p.add(12),
                        *buf_p.add(8),
                        *buf_p.add(4),
                        *buf_p.add(0),
                    );
                    let r_out0 = _mm_add_ps(_mm_mul_ps(w0, t1b), b0);
                    // buf[4*(9+j)] = win[29+j]*t0a
                    let w29 = _mm_loadu_ps(win_p.add(29));
                    let r_buf9 = _mm_mul_ps(w29, t0a);
                    // buf[4*(8-j)] = win[28-j]*t0a
                    let w28 = _mm_set_ps(
                        *win_p.add(25),
                        *win_p.add(26),
                        *win_p.add(27),
                        *win_p.add(28),
                    );
                    let r_buf8 = _mm_mul_ps(w28, t0a);
                    // buf[4*(17-j)] = win[37-j]*t0b
                    let w37 = _mm_set_ps(
                        *win_p.add(34),
                        *win_p.add(35),
                        *win_p.add(36),
                        *win_p.add(37),
                    );
                    let r_buf17 = _mm_mul_ps(w37, t0b);
                    // buf[4*j] = win[20+j]*t0b
                    let w20 = _mm_loadu_ps(win_p.add(20));
                    let r_buf0 = _mm_mul_ps(w20, t0b);

                    // ---- strided stores ----
                    let mut tv = [0f32; 4];
                    _mm_storeu_ps(tv.as_mut_ptr(), r_out9);
                    for j in 0..4 {
                        *out_p.add((9 + j) * SBLIMIT) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_out8);
                    for j in 0..4 {
                        *out_p.add((8 - j) * SBLIMIT) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_out17);
                    for j in 0..4 {
                        *out_p.add((17 - j) * SBLIMIT) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_out0);
                    for j in 0..4 {
                        *out_p.add(j * SBLIMIT) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_buf9);
                    for j in 0..4 {
                        *buf_p.add(4 * (9 + j)) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_buf8);
                    for j in 0..4 {
                        *buf_p.add(4 * (8 - j)) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_buf17);
                    for j in 0..4 {
                        *buf_p.add(4 * (17 - j)) = tv[j];
                    }
                    _mm_storeu_ps(tv.as_mut_ptr(), r_buf0);
                    for j in 0..4 {
                        *buf_p.add(4 * j) = tv[j];
                    }

                    // ---- final stage (tmp[16], tmp[17]) ----
                    let mut t16v = [0f32; 4];
                    _mm_storeu_ps(t16v.as_mut_ptr(), tmp16);
                    let s0 = t16v[0];
                    let s1 = 2.0 * ICOS36H[4] * t16v[1];
                    let t0 = s0 + s1;
                    let t1 = s0 - s1;
                    *out_p.add(13 * SBLIMIT) = *win_p.add(13) * t1 + *buf_p.add(52);
                    *out_p.add(4 * SBLIMIT) = *win_p.add(4) * t1 + *buf_p.add(16);
                    *buf_p.add(52) = *win_p.add(33) * t0;
                    *buf_p.add(16) = *win_p.add(24) * t0;
                }
            }
        };
    }

    imdct36_exact!(imdct36_sse2, "sse2");
    imdct36_exact!(imdct36_sse3, "sse3");
    imdct36_exact!(imdct36_ssse3, "ssse3");
    imdct36_exact!(imdct36_avx, "avx");
    imdct36_exact!(imdct36_avx2, "avx2");

    /// 4-block bit-exact kernel: 4 sequential single-block calls with the
    /// per-block windows recovered from the interleaved `mdct_win_sse` table
    /// (identical to the C driver's window selection).
    macro_rules! four_imdct36_exact {
        ($fn_name:ident, $target:expr, $single:ident) => {
            #[target_feature(enable = $target)]
            pub(super) unsafe fn $fn_name(
                out: &mut [f32],
                buf: &mut [f32],
                inp: &[f32],
                win_sse: &[f32],
            ) {
                // SAFETY: caller checked the target feature; unaligned loads.
                unsafe {
                    let mut wb = [[0f32; super::MDCT_BUF_SIZE]; 4];
                    for k in 0..super::MDCT_BUF_SIZE {
                        for b in 0..4 {
                            wb[b][k] = win_sse[4 * k + b];
                        }
                    }
                    let mut o = 0usize;
                    let mut b = 0usize;
                    let mut ip = 0usize;
                    for (j, win) in wb.iter().enumerate() {
                        $single(
                            &mut out[o..],
                            &mut buf[b..],
                            &inp[ip..ip + 18],
                            win,
                        );
                        ip += 18;
                        b += if j & 3 != 3 { 1 } else { 72 - 3 };
                        o += 1;
                    }
                }
            }
        };
    }

    four_imdct36_exact!(four_imdct36_sse, "sse", imdct36_sse2);
    four_imdct36_exact!(four_imdct36_avx, "avx", imdct36_avx);

    /// Block driver: per-block bit-exact kernel (C driver semantics).
    macro_rules! imdct36_blocks_driver {
        ($fn_name:ident, $target:expr, $single:ident) => {
            #[target_feature(enable = $target)]
            pub(super) unsafe fn $fn_name(
                out: &mut [f32],
                buf: &mut [f32],
                inp: &mut [f32],
                count: usize,
                switch_point: i32,
                block_type: usize,
            ) {
                // SAFETY: caller checked the target feature; unaligned loads.
                unsafe {
                    let w = mdct_win_float();
                    let mut o = 0usize;
                    let mut b = 0usize;
                    let mut ip = 0usize;
                    for j in 0..count {
                        let win_idx = if switch_point != 0 && j < 2 { 0 } else { block_type };
                        let win = &w[win_idx + if j & 1 != 0 { 4 } else { 0 }];
                        $single(&mut out[o..], &mut buf[b..], &inp[ip..ip + 18], win);
                        ip += 18;
                        b += if j & 3 != 3 { 1 } else { 72 - 3 };
                        o += 1;
                    }
                }
            }
        };
    }

    imdct36_blocks_driver!(imdct36_blocks_sse2, "sse2", imdct36_sse2);
    imdct36_blocks_driver!(imdct36_blocks_sse3, "sse3", imdct36_sse3);
    imdct36_blocks_driver!(imdct36_blocks_ssse3, "ssse3", imdct36_ssse3);
    imdct36_blocks_driver!(imdct36_blocks_avx, "avx", imdct36_avx);
    imdct36_blocks_driver!(imdct36_blocks_avx2, "avx2", imdct36_avx2);
}

// Public safe wrappers around the SIMD kernels (x86-64 only).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn imdct36_sse2(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    // SAFETY: SSE2 is x86-64 baseline; unaligned loads/stores only.
    unsafe { imp::imdct36_sse2(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn imdct36_sse3(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    debug_assert!(std::is_x86_feature_detected!("sse3"));
    // SAFETY: caller guarantees SSE3; unaligned loads/stores only.
    unsafe { imp::imdct36_sse3(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn imdct36_ssse3(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    debug_assert!(std::is_x86_feature_detected!("ssse3"));
    // SAFETY: caller guarantees SSSE3; unaligned loads/stores only.
    unsafe { imp::imdct36_ssse3(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn imdct36_avx(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    debug_assert!(std::is_x86_feature_detected!("avx"));
    // SAFETY: caller guarantees AVX; unaligned loads/stores only.
    unsafe { imp::imdct36_avx(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn imdct36_avx2(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    debug_assert!(std::is_x86_feature_detected!("avx2"));
    // SAFETY: caller guarantees AVX2; unaligned loads/stores only.
    unsafe { imp::imdct36_avx2(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn four_imdct36_sse(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    // SAFETY: SSE is x86-64 baseline; unaligned loads/stores only.
    unsafe { imp::four_imdct36_sse(out, buf, inp, win) }
}
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn four_imdct36_avx(out: &mut [f32], buf: &mut [f32], inp: &[f32], win: &[f32]) {
    debug_assert!(std::is_x86_feature_detected!("avx"));
    // SAFETY: caller guarantees AVX; unaligned loads/stores only.
    unsafe { imp::four_imdct36_avx(out, buf, inp, win) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes tests that read or modify the process-global CPU flags
    /// (`dispatch_respects_cpu_mask` mutates them; the dispatcher reads them).
    static FLAG_LOCK: Mutex<()> = Mutex::new(());

    fn lcg_next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state
    }
    fn rand_bits(state: &mut u32) -> f32 {
        f32::from_bits(lcg_next(state))
    }
    fn rand_audio(state: &mut u32) -> f32 {
        let v = (lcg_next(state) % 2049) as i32 - 1024;
        v as f32 / 256.0
    }

    /// Fill a buffer with a deterministic pattern that makes lane swaps
    /// visible (each lane gets a distinct value).
    fn lane_pattern(buf: &mut [f32], base: f32) {
        for (i, v) in buf.iter_mut().enumerate() {
            *v = base + i as f32 * 0.5;
        }
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn window_tables_match_c_oracle() {
        // Golden bits dumped from the compiled C reference (mpadsp_init_tabs).
        const WIN: [u32; 320] = [
            0x3ae8972c, 0x3bc11a10, 0x3c356532, 0x3c92a058, 0x3ce126e9, 0x3d2cddb3,
            0x3d8bbb5e, 0x3e0342c8, 0x3ed9f38d, 0xbeedda29, 0xbe2b1000, 0xbddb55cd,
            0xbda60948, 0xbd87e429, 0xbd68850a, 0xbd4c8e2a, 0xbd375820, 0xbd267997,
            0x00000000, 0x00000000, 0xbd188bd3, 0xbd0caf5b, 0xbd0250ed, 0xbcf2158c,
            0xbce126e9, 0xbcd16775, 0xbcc28072, 0xbcb42a9c, 0xbca62859, 0xbc984162,
            0xbc8a3f1f, 0xbc77d292, 0xbc5a048d, 0xbc3a85a3, 0xbc18a85e, 0xbbe71f84,
            0xbb942c17, 0xbad52144, 0x00000000, 0x00000000, 0x3ae8972c, 0x3bc11a10,
            0x3c356532, 0x3c92a058, 0x3ce126e9, 0x3d2cddb3, 0x3d8bbb5e, 0x3e0342c8,
            0x3ed9f38d, 0xbeedda29, 0xbe2b1000, 0xbddb55cd, 0xbda60948, 0xbd87e429,
            0xbd68850a, 0xbd4c8e2a, 0xbd375820, 0xbd267997, 0x00000000, 0x00000000,
            0xbd18b108, 0xbd0de621, 0xbd057aea, 0xbcfdd512, 0xbcf3b3e9, 0xbcec1414,
            0xbce4a547, 0xbcd1ceea, 0xbcb2cb96, 0xbc8931c6, 0xbc2dcf94, 0xbb70d06a,
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x00000000, 0x00000000, 0x3bc11a10, 0x3ce126e9, 0x3e0342c8, 0xbe2b1000,
            0xbd87e429, 0xbd375820, 0xbd0caf5b, 0xbce126e9, 0xbcb42a9c, 0xbc8a3f1f,
            0xbc3a85a3, 0xbb942c17, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x3c87c7c1, 0x3da5072f, 0x3ec4644e, 0xbefff15b, 0xbe4734dd, 0xbe00eb51,
            0xbdbb2fb0, 0xbd93166f, 0xbd73cdbc, 0xbd518597, 0xbd38ed22, 0xbd26a231,
            0x00000000, 0x00000000, 0xbd188bd3, 0xbd0caf5b, 0xbd0250ed, 0xbcf2158c,
            0xbce126e9, 0xbcd16775, 0xbcc28072, 0xbcb42a9c, 0xbca62859, 0xbc984162,
            0xbc8a3f1f, 0xbc77d292, 0xbc5a048d, 0xbc3a85a3, 0xbc18a85e, 0xbbe71f84,
            0xbb942c17, 0xbad52144, 0x00000000, 0x00000000, 0x3ae8972c, 0xbbc11a10,
            0x3c356532, 0xbc92a058, 0x3ce126e9, 0xbd2cddb3, 0x3d8bbb5e, 0xbe0342c8,
            0x3ed9f38d, 0x3eedda29, 0xbe2b1000, 0x3ddb55cd, 0xbda60948, 0x3d87e429,
            0xbd68850a, 0x3d4c8e2a, 0xbd375820, 0x3d267997, 0x00000000, 0x80000000,
            0xbd188bd3, 0x3d0caf5b, 0xbd0250ed, 0x3cf2158c, 0xbce126e9, 0x3cd16775,
            0xbcc28072, 0x3cb42a9c, 0xbca62859, 0x3c984162, 0xbc8a3f1f, 0x3c77d292,
            0xbc5a048d, 0x3c3a85a3, 0xbc18a85e, 0x3be71f84, 0xbb942c17, 0x3ad52144,
            0x00000000, 0x80000000, 0x3ae8972c, 0xbbc11a10, 0x3c356532, 0xbc92a058,
            0x3ce126e9, 0xbd2cddb3, 0x3d8bbb5e, 0xbe0342c8, 0x3ed9f38d, 0x3eedda29,
            0xbe2b1000, 0x3ddb55cd, 0xbda60948, 0x3d87e429, 0xbd68850a, 0x3d4c8e2a,
            0xbd375820, 0x3d267997, 0x00000000, 0x80000000, 0xbd18b108, 0x3d0de621,
            0xbd057aea, 0x3cfdd512, 0xbcf3b3e9, 0x3cec1414, 0xbce4a547, 0x3cd1ceea,
            0xbcb2cb96, 0x3c8931c6, 0xbc2dcf94, 0x3b70d06a, 0x80000000, 0x00000000,
            0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x00000000, 0x80000000,
            0x3bc11a10, 0xbce126e9, 0x3e0342c8, 0x3e2b1000, 0xbd87e429, 0x3d375820,
            0xbd0caf5b, 0x3ce126e9, 0xbcb42a9c, 0x3c8a3f1f, 0xbc3a85a3, 0x3b942c17,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x80000000,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x80000000,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x80000000,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x80000000,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x00000000, 0x80000000,
            0x00000000, 0x80000000, 0x00000000, 0x80000000, 0x3c87c7c1, 0xbda5072f,
            0x3ec4644e, 0x3efff15b, 0xbe4734dd, 0x3e00eb51, 0xbdbb2fb0, 0x3d93166f,
            0xbd73cdbc, 0x3d518597, 0xbd38ed22, 0x3d26a231, 0x00000000, 0x80000000,
            0xbd188bd3, 0x3d0caf5b, 0xbd0250ed, 0x3cf2158c, 0xbce126e9, 0x3cd16775,
            0xbcc28072, 0x3cb42a9c, 0xbca62859, 0x3c984162, 0xbc8a3f1f, 0x3c77d292,
            0xbc5a048d, 0x3c3a85a3, 0xbc18a85e, 0x3be71f84, 0xbb942c17, 0x3ad52144,
            0x00000000, 0x80000000,
        ];
        let w = mdct_win_float();
        let mut flat = [0u32; 320];
        for j in 0..8 {
            for i in 0..40 {
                flat[j * 40 + i] = w[j][i].to_bits();
            }
        }
        assert_eq!(flat, WIN, "mdct_win_float differs from the C oracle");
        // mdct_win_sse interleaving
        let t = mdct_win_sse();
        for sw in 0..2 {
            for j in 0..4 {
                for i in 0..40 {
                    let a = if sw == 0 { w[j][i] } else if i % 2 == 0 { w[0][i] } else { w[4][i] };
                    let b = if sw == 0 { w[j + 4][i] } else if i % 2 == 0 { w[4][i] } else { w[j + 4][i] };
                    // lane layout: [wA, wB, wA, wB]
                    let _ = (a, b);
                }
            }
        }
        // Direct check of the interleaved layout against the C definition.
        for j in 0..4 {
            for i in 0..40 {
                assert_eq!(t[0][j][4 * i].to_bits(), w[j][i].to_bits());
                assert_eq!(t[0][j][4 * i + 1].to_bits(), w[j + 4][i].to_bits());
                assert_eq!(t[0][j][4 * i + 2].to_bits(), w[j][i].to_bits());
                assert_eq!(t[0][j][4 * i + 3].to_bits(), w[j + 4][i].to_bits());
                assert_eq!(t[1][j][4 * i].to_bits(), w[0][i].to_bits());
                assert_eq!(t[1][j][4 * i + 1].to_bits(), w[4][i].to_bits());
                assert_eq!(t[1][j][4 * i + 2].to_bits(), w[j][i].to_bits());
                assert_eq!(t[1][j][4 * i + 3].to_bits(), w[j + 4][i].to_bits());
            }
        }
    }

    #[test]
    fn imdct36_scalar_smoke() {
        // All-zero input -> all-zero output (window * 0 + buf); note that a
        // negative window times +0.0 yields -0.0, exactly like the C reference.
        let w = mdct_win_float();
        let mut out = vec![f32::NAN; 576];
        let mut buf = vec![0.0f32; 72];
        let mut inp = vec![0.0f32; 18];
        imdct36_scalar(&mut out, &mut buf, &mut inp, &w[0]);
        for k in 0..18 {
            assert_eq!(out[k * SBLIMIT].to_bits() & 0x7fff_ffff, 0);
        }
        for v in buf.iter() {
            assert_eq!(v.to_bits() & 0x7fff_ffff, 0);
        }
    }

    #[test]
    fn imdct36_simd_matches_scalar_all_windows() {
        let w = mdct_win_float();
        let mut state = 0x1234_5678u32;
        for win_idx in 0..8 {
            for mode in 0..2 {
                for it in 0..64 {
                    let mut inp = [0f32; 18];
                    for v in inp.iter_mut() {
                        *v = if mode == 0 { rand_bits(&mut state) } else { rand_audio(&mut state) };
                    }
                    let mut buf0 = [0f32; 80];
                    for v in buf0.iter_mut() {
                        *v = rand_bits(&mut state);
                    }
                    let mut out0 = [0f32; 576];
                    for v in out0.iter_mut() {
                        *v = rand_bits(&mut state);
                    }
                    let mut out_s = out0;
                    let mut buf_s = buf0;
                    let mut inp_s = inp;
                    imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);

                    // SIMD: out/buf must match bit-for-bit; inp must be untouched.
                    macro_rules! check {
                        ($f:path) => {{
                            let mut out_v = out0;
                            let mut buf_v = buf0;
                            let inp_v = inp;
                            $f(&mut out_v, &mut buf_v, &inp_v, &w[win_idx]);
                            assert!(bits_eq(&out_v, &out_s), "out mismatch win={win_idx} mode={mode} it={it}");
                            assert!(bits_eq(&buf_v, &buf_s), "buf mismatch win={win_idx} mode={mode} it={it}");
                            assert!(bits_eq(&inp_v, &inp), "inp clobbered win={win_idx} mode={mode} it={it}");
                        }};
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        if std::is_x86_feature_detected!("sse2") { check!(imdct36_sse2); }
                        if std::is_x86_feature_detected!("sse3") { check!(imdct36_sse3); }
                        if std::is_x86_feature_detected!("ssse3") { check!(imdct36_ssse3); }
                        if std::is_x86_feature_detected!("avx") { check!(imdct36_avx); }
                        if std::is_x86_feature_detected!("avx2") { check!(imdct36_avx2); }
                    }
                }
            }
        }
    }

    #[test]
    fn imdct36_lane_position() {
        // Distinct per-lane values catch lane swaps in the vector permutes.
        let w = mdct_win_float();
        for win_idx in 0..8 {
            let mut inp = [0f32; 18];
            lane_pattern(&mut inp, 1.0);
            let mut buf0 = [0f32; 80];
            lane_pattern(&mut buf0, -3.0);
            let mut out0 = [0f32; 576];
            lane_pattern(&mut out0, 7.0);
            let mut out_s = out0;
            let mut buf_s = buf0;
            let mut inp_s = inp;
            imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);
            #[cfg(target_arch = "x86_64")]
            {
                let mut out_v = out0;
                let mut buf_v = buf0;
                imdct36_avx(&mut out_v, &mut buf_v, &inp, &w[win_idx]);
                assert!(bits_eq(&out_v, &out_s), "lane out win={win_idx}");
                assert!(bits_eq(&buf_v, &buf_s), "lane buf win={win_idx}");
            }
        }
    }

    #[test]
    fn imdct36_unaligned() {
        // Every byte offset 1..15 (float granularity) must give identical
        // results. The offset buffer holds the SAME logical data at the
        // offset, so the kernel sees identical inputs to the scalar run.
        let w = mdct_win_float();
        let mut state = 0xDEAD_BEEFu32;
        for win_idx in 0..8 {
            for off in 1..16usize {
                let mut inp = [0f32; 18];
                for v in inp.iter_mut() { *v = rand_audio(&mut state); }
                let mut buf0 = [0f32; 96];
                for v in buf0.iter_mut() { *v = rand_bits(&mut state); }
                let mut out0 = [0f32; 592];
                for v in out0.iter_mut() { *v = rand_bits(&mut state); }
                let mut out_s = out0;
                let mut buf_s = buf0;
                let mut inp_s = inp;
                imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);
                #[cfg(target_arch = "x86_64")]
                {
                    // Place the same data at `off`; the kernel works on the
                    // offset slice.
                    let mut buf_v = vec![0f32; 96 + 16];
                    buf_v[off..off + 96].copy_from_slice(&buf0);
                    let mut out_v = vec![0f32; 592 + 16];
                    out_v[off..off + 592].copy_from_slice(&out0);
                    // SAFETY: unaligned-safe kernels; slices are large enough.
                    unsafe {
                        imdct36_avx(
                            &mut out_v[off..],
                            &mut buf_v[off..],
                            &inp,
                            &w[win_idx],
                        );
                    }
                    // Working area (18 out values at stride SBLIMIT, 18 buf
                    // values at stride 4) must match the scalar bit-for-bit.
                    assert!(bits_eq(&out_v[off..off + 545], &out_s[..545]), "unaligned out win={win_idx} off={off}");
                    assert!(bits_eq(&buf_v[off..off + 69], &buf_s[..69]), "unaligned buf win={win_idx} off={off}");
                    // Everything past the working area must be untouched.
                    assert!(bits_eq(&out_v[off + 545..off + 592], &out0[545..]), "unaligned out canary win={win_idx} off={off}");
                    assert!(bits_eq(&buf_v[off + 69..off + 96], &buf0[69..]), "unaligned buf canary win={win_idx} off={off}");
                }
            }
        }
    }

    #[test]
    fn imdct36_canary() {
        // Canaries around the working area must be untouched.
        let w = mdct_win_float();
        let mut state = 0xCAFE_BABEu32;
        for win_idx in 0..8 {
            let mut inp = [0f32; 18];
            for v in inp.iter_mut() { *v = rand_audio(&mut state); }
            // buf: 4 header canaries, 72 working, 4 tail canaries
            let mut buf0 = [0f32; 80];
            for (i, v) in buf0.iter_mut().enumerate() {
                *v = if i < 4 || i >= 76 { 12345.678 + i as f32 } else { rand_bits(&mut state) };
            }
            // out: 8 header canaries, 560 working, 8 tail canaries
            let mut out0 = [0f32; 576];
            for (i, v) in out0.iter_mut().enumerate() {
                *v = if i < 8 || i >= 568 { -999.0 - i as f32 } else { rand_bits(&mut state) };
            }
            let mut out_s = out0;
            let mut buf_s = buf0;
            let mut inp_s = inp;
            imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);
            #[cfg(target_arch = "x86_64")]
            {
                let mut out_v = out0;
                let mut buf_v = buf0;
                imdct36_avx(&mut out_v, &mut buf_v, &inp, &w[win_idx]);
                assert!(bits_eq(&out_v, &out_s), "canary out win={win_idx}");
                assert!(bits_eq(&buf_v, &buf_s), "canary buf win={win_idx}");
            }
        }
    }

    #[test]
    fn four_imdct36_simd_matches_scalar() {
        let ws = mdct_win_sse();
        let mut state = 0x0BAD_F00Du32;
        for sw in 0..2 {
            for bt in 0..4 {
                for mode in 0..2 {
                    for it in 0..64 {
                        let mut inp = [0f32; 72];
                        for v in inp.iter_mut() {
                            *v = if mode == 0 { rand_bits(&mut state) } else { rand_audio(&mut state) };
                        }
                        let mut buf0 = [0f32; 80];
                        for v in buf0.iter_mut() { *v = rand_bits(&mut state); }
                        let mut out0 = [0f32; 580];
                        for v in out0.iter_mut() { *v = rand_bits(&mut state); }
                        let mut out_s = out0;
                        let mut buf_s = buf0;
                        let mut inp_s = inp;
                        four_imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &ws[sw][bt]);
                        #[cfg(target_arch = "x86_64")]
                        {
                            let mut out_v = out0;
                            let mut buf_v = buf0;
                            four_imdct36_sse(&mut out_v, &mut buf_v, &inp, &ws[sw][bt]);
                            assert!(bits_eq(&out_v, &out_s), "four sse out sw={sw} bt={bt} mode={mode} it={it}");
                            assert!(bits_eq(&buf_v, &buf_s), "four sse buf sw={sw} bt={bt} mode={mode} it={it}");
                            if std::is_x86_feature_detected!("avx") {
                                let mut out_v = out0;
                                let mut buf_v = buf0;
                                four_imdct36_avx(&mut out_v, &mut buf_v, &inp, &ws[sw][bt]);
                                assert!(bits_eq(&out_v, &out_s), "four avx out sw={sw} bt={bt} mode={mode} it={it}");
                                assert!(bits_eq(&buf_v, &buf_s), "four avx buf sw={sw} bt={bt} mode={mode} it={it}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn imdct36_blocks_simd_matches_scalar() {
        let _guard = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = 0x1357_9BDFu32;
        let counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64];
        for &count in &counts {
            for sw in 0..2 {
                for bt in 0..4 {
                    for mode in 0..2 {
                        // The C driver advances buf by ~18 floats per block
                        // (1 per block, +68 at each j%4==3 wrap) and the kernel
                        // reads buf[4*k] up to +68 from the current pointer.
                        let nin = 18 * count + 8;
                        let nbuf = 18 * count + 128;
                        let nout = 18 * SBLIMIT + count + 8;
                        let mut inp = vec![0f32; nin];
                        let mut buf0 = vec![0f32; nbuf];
                        let mut out0 = vec![0f32; nout];
                        for v in inp.iter_mut() {
                            *v = if mode == 0 { rand_bits(&mut state) } else { rand_audio(&mut state) };
                        }
                        for v in buf0.iter_mut() { *v = rand_bits(&mut state); }
                        for v in out0.iter_mut() { *v = rand_bits(&mut state); }
                        let mut out_s = out0.clone();
                        let mut buf_s = buf0.clone();
                        let mut inp_s = inp.clone();
                        imdct36_blocks_scalar(&mut out_s, &mut buf_s, &mut inp_s, count, sw, bt);
                        let mut out_v = out0;
                        let mut buf_v = buf0;
                        let inp_orig = inp.clone();
                        let mut inp_v = inp;
                        imdct36_blocks(&mut out_v, &mut buf_v, &mut inp_v, count, sw, bt);
                        assert!(bits_eq(&out_v, &out_s), "blocks out count={count} sw={sw} bt={bt} mode={mode}");
                        assert!(bits_eq(&buf_v, &buf_s), "blocks buf count={count} sw={sw} bt={bt} mode={mode}");
                        // The SIMD driver follows the asm (never writes `in`);
                        // the scalar C driver writes the prefix sums in place.
                        assert!(bits_eq(&inp_v, &inp_orig), "blocks inp clobbered count={count} sw={sw} bt={bt} mode={mode}");
                    }
                }
            }
        }
    }

    #[test]
    fn imdct36_nan_inf_handling() {
        // NaN/Inf inputs: SIMD and scalar must agree bit-for-bit (both use the
        // same operation order). Cross-compiler NaN *payload* propagation is
        // NOT comparable — the C reference itself hashes differently at -O0
        // vs -O2 — so this test only checks Rust-internal consistency and
        // that NaN/Inf inputs yield NaN/Inf outputs.
        let w = mdct_win_float();
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            f32::from_bits(0x7F80_0001), // signaling NaN
            f32::from_bits(0xFFC0_0000), // negative quiet NaN
        ];
        for win_idx in 0..8 {
            for (i, &s) in specials.iter().enumerate() {
                let mut inp = [0f32; 18];
                inp[i % 18] = s;
                let mut buf0 = [0f32; 80];
                for v in buf0.iter_mut() {
                    *v = f32::from_bits(0x3F80_0000); // 1.0
                }
                let mut out0 = [0f32; 576];
                let mut out_s = out0;
                let mut buf_s = buf0;
                let mut inp_s = inp;
                imdct36_scalar(&mut out_s, &mut buf_s, &mut inp_s, &w[win_idx]);
                #[cfg(target_arch = "x86_64")]
                {
                    let mut out_v = out0;
                    let mut buf_v = buf0;
                    imdct36_avx(&mut out_v, &mut buf_v, &inp, &w[win_idx]);
                    assert!(bits_eq(&out_v, &out_s), "nan/inf out win={win_idx} i={i}");
                    assert!(bits_eq(&buf_v, &buf_s), "nan/inf buf win={win_idx} i={i}");
                }
                // Every output touched by the special value must be NaN/Inf
                // (or a finite value if the special was multiplied by a zero
                // window coefficient — check only the NaN/Inf propagation).
                let any_nan = out_s.iter().any(|v| v.is_nan());
                let any_inf = out_s.iter().any(|v| v.is_infinite());
                assert!(any_nan || any_inf || s == 0.0 || s == -0.0, "nan/inf propagation win={win_idx} i={i}");
            }
        }
    }

    #[test]
    fn dispatch_respects_cpu_mask() {
        let _guard = FLAG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use rustmpeg_util::cpu::{
            av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask,
            AV_CPU_FLAG_AVX, AV_CPU_FLAG_SSE2,
        };
        let saved_mask = av_get_cpu_flags_mask();
        // Force scalar-only: mask everything off.
        av_set_cpu_flags_mask(0);
        let mut state = 0xF00D_CAFEu32;
        let count = 9usize;
        let mut inp = vec![0f32; 18 * count];
        for v in inp.iter_mut() { *v = rand_audio(&mut state); }
        let inp_orig = inp.clone();
        let mut out_s = vec![0f32; 18 * SBLIMIT + count];
        let mut buf_s = vec![0f32; 18 * count + 128];
        let mut inp_s = inp.clone();
        imdct36_blocks_scalar(&mut out_s, &mut buf_s, &mut inp_s, count, 1, 2);
        let mut out_v = vec![0f32; 18 * SBLIMIT + count];
        let mut buf_v = vec![0f32; 18 * count + 128];
        let mut inp_v = inp;
        imdct36_blocks(&mut out_v, &mut buf_v, &mut inp_v, count, 1, 2);
        assert!(bits_eq(&out_v, &out_s), "masked dispatch out");
        assert!(bits_eq(&buf_v, &buf_s), "masked dispatch buf");
        // Force AVX: must take a SIMD path and still match.
        av_set_cpu_flags_mask(i32::MAX);
        av_force_cpu_flags(AV_CPU_FLAG_AVX | AV_CPU_FLAG_SSE2);
        let mut out_v = vec![0f32; 18 * SBLIMIT + count];
        let mut buf_v = vec![0f32; 18 * count + 128];
        let mut inp_v = inp_orig;
        imdct36_blocks(&mut out_v, &mut buf_v, &mut inp_v, count, 1, 2);
        assert!(bits_eq(&out_v, &out_s), "forced avx out");
        assert!(bits_eq(&buf_v, &buf_s), "forced avx buf");
        av_force_cpu_flags(-1);
        av_set_cpu_flags_mask(saved_mask);
    }
}