//! Exhaustive differential oracle for `rustmpeg_simd::synth_filter`
//! (`FFmpeg` `libavcodec/synth_filter.c` + `libavcodec/x86/synth_filter.asm`).
//!
//! Oracle = the scalar C reference port (`*_scalar`). Every SIMD kernel
//! (sse2 / avx / avx2) and every dispatched entry point must be
//! bit-identical (`f32::to_bits`) to it. Coverage:
//!
//! * **lane-position**: per-lane one-hot probes with hand-computed
//!   answers (every `i` lane 0..15, both output halves), plus
//!   full-buffer comparison (all 16 `i` lanes × 2 halves);
//! * **canary**: data arrays are subslices of larger `Vec`s; floats
//!   before/after every written region must stay untouched (full-Vec
//!   comparison);
//! * **unaligned**: pad ∈ {0,1,3,7,8,15,16,31} floats (0..124 byte
//!   offsets) — all loads/stores must be unaligned-safe;
//! * **edge**: all 16 legal offsets (0..=480 step 32) covering the
//!   direct window and the wrapped tail (0..7 wrapped 64-blocks);
//!   scale ∈ {0, ±1, ±0.5, -0.0}; data ∈ {zeros, ±1 alternating,
//!   denormals, ±inf/±max, random audio-range, full random bit patterns
//!   (NaN/Inf/denormal)};
//! * **all tails**: the j-loop wrapped tail is swept by the offset list
//!   (no per-sample tails exist — sizes are fixed); the sequential test
//!   walks the offset state machine (0 → 480 → … → 32 → 0) for 64 calls
//!   comparing complete state after every call;
//! * **independent model**: naive circular-buffer references (different
//!   indexing math: `(o + rel) % N` vs the C two-loop split) cross-check
//!   the scalar ports of all four variants;
//! * **forced flags**: `av_force_cpu_flags` / `av_set_cpu_flags_mask`
//!   sweep (scalar / sse2 / avx / avx2 / avx2-without-avx-bit) proving
//!   dispatch honors the libavutil CPU-flag mask like upstream.
//!
//! NaN note: NaN payload/sign propagation is *unspecified* — LLVM
//! canonicalizes scalar `fmul`/`fadd` operand order (which selects the
//! winning NaN payload on x86) while intrinsics pin it, so even two
//! compilations of the same C reference disagree on NaN payloads. The
//! oracle therefore compares NaN-aware (both-NaN = match, everything
//! else bit-exact: finite, ±inf, ±0, denormals) and additionally runs a
//! finite-only random-bit sweep (`fill_finite_f32`) where the strict bit
//! comparison is unambiguous. The scalar port and the SIMD kernels both
//! compute `a -= w * x` (the asm's mulps/subps spelling of the C
//! `a += w * (-synth_buf)`); the two spellings are bit-identical for
//! every input except the sign bit of a NaN result when the *window*
//! value is NaN, so the naive C-faithful neg-form reference is compared
//! on non-NaN data only.

// Clippy: the naive references are literal C-model ports (i32/usize
// index math, single-letter C variable names, u32->f32 LCG fills).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]

use rustmpeg_simd::synth_filter::{
    SYNTH_BANDS, SYNTH_BANDS64, SYNTH_BUF_SIZE, SYNTH_BUF64_SIZE, SynthFilterImdctFixedFn,
    SynthFilterImdctFixedFn64, SynthFilterImdctFn, SynthFilterImdctFn64, synth_filter_fixed,
    synth_filter_fixed_64, synth_filter_fixed_64_scalar, synth_filter_fixed_scalar,
    synth_filter_float, synth_filter_float_64, synth_filter_float_64_scalar,
    synth_filter_float_scalar, synth_filter_inner, synth_filter_inner_scalar,
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

/// DCA-like sample range [-0.5, 0.5) — no NaN/Inf/zero-sign hazards.
fn fill_audio_f32(buf: &mut [f32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) as f32) * (1.0 / 4294967296.0) - 0.5;
    }
}

/// Full random bit patterns: NaN/Inf/denormals everywhere.
fn fill_bits_f32(buf: &mut [f32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = f32::from_bits(lcg_next(state));
    }
}

/// Random bit patterns with the exponent field forced to <= 0xFE:
/// every value is finite (denormals and zeros allowed, no NaN/Inf), so
/// the strict bit comparison is unambiguous (no NaN-payload freedom).
fn fill_finite_f32(buf: &mut [f32], state: &mut u32) {
    for v in buf.iter_mut() {
        let mut bits = lcg_next(state) & 0x7F7F_FFFF;
        bits |= (lcg_next(state) & 1) << 31;
        *v = f32::from_bits(bits);
    }
}

fn fill_zero_f32(buf: &mut [f32], _state: &mut u32) {
    for v in buf.iter_mut() {
        *v = 0.0;
    }
}

fn fill_alt1_f32(buf: &mut [f32], state: &mut u32) {
    let s = lcg_next(state) & 1;
    for (i, v) in buf.iter_mut().enumerate() {
        *v = if (i as u32 + s) & 1 == 0 { 1.0 } else { -1.0 };
    }
}

fn fill_denorm_f32(buf: &mut [f32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = f32::from_bits(lcg_next(state) & 0x7FF);
    }
}

fn fill_inf_f32(buf: &mut [f32], _state: &mut u32) {
    for (i, v) in buf.iter_mut().enumerate() {
        *v = match i % 4 {
            0 => f32::INFINITY,
            1 => f32::NEG_INFINITY,
            2 => f32::MAX,
            _ => -f32::MAX,
        };
    }
}

fn fill_fixed_audio(buf: &mut [i32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) as i32) >> 8; // ±2^23, DCA-like
    }
}

fn fill_fixed_edge(buf: &mut [i32], state: &mut u32) {
    const PAT: [i32; 16] = [
        0,
        1,
        -1,
        2,
        -2,
        1 << 23,
        -(1 << 23),
        i32::MAX,
        i32::MIN,
        12345,
        -12345,
        i32::MAX - 1,
        i32::MIN + 1,
        1 << 20,
        -(1 << 20),
        7,
    ];
    for (i, v) in buf.iter_mut().enumerate() {
        *v = PAT[(lcg_next(state) as usize + i) % PAT.len()];
    }
}

type FillF32 = fn(&mut [f32], &mut u32);
type FillI32 = fn(&mut [i32], &mut u32);

const PADS: [usize; 8] = [0, 1, 3, 7, 8, 15, 16, 31];
const OFFSETS32: [i32; 16] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480,
];
const OFFSETS64: [i32; 16] = [
    0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960,
];
const SCALES: [f32; 8] = [1.0, 0.0, -1.0, 0.5, -3.75, -0.0, f32::INFINITY, f32::NAN];

/// Strict bit comparison. NaN-aware: when *both* sides are NaN the
/// comparison passes regardless of payload/sign — NaN payload
/// propagation is unspecified (LLVM canonicalizes scalar `fmul`/`fadd`
/// operand order; intrinsics pin it), so even two compilations of the
/// same C reference disagree on NaN payloads. All non-NaN values
/// (finite, ±inf, ±0, denormal) compare bit-exactly.
fn assert_vec_f32_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len");
    for i in 0..a.len() {
        let (x, y) = (a[i], b[i]);
        if x.is_nan() && y.is_nan() {
            continue;
        }
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: idx={i} ref={x:?} got={y:?}"
        );
    }
}

/// Distinctive canary value for padded-buffer regions (must be
/// exactly representable to avoid `excessive_precision` noise).
const CANARY: f32 = -12_345.679;

// ---------------------------------------------------------------------------
// deterministic stand-ins for the DCA IMDCT callbacks
// ---------------------------------------------------------------------------

fn fake_imdct_float(dst: &mut [f32], src: &[f32; 32]) {
    for k in 0..32 {
        dst[k] = src[(k * 5 + 3) % 32] * 1.5 + src[(k * 11 + 7) % 32] * -0.25 + k as f32 * 0.125;
    }
}

fn fake_imdct_float_64(dst: &mut [f32], src: &[f32; 64]) {
    for k in 0..64 {
        dst[k] = src[(k * 5 + 3) % 64] * 1.5 + src[(k * 11 + 7) % 64] * -0.25 + k as f32 * 0.125;
    }
}

fn fake_imdct_fixed(dst: &mut [i32], src: &[i32; 32]) {
    for k in 0..32 {
        dst[k] = src[(k * 5 + 3) % 32]
            .wrapping_mul(3)
            .wrapping_add(src[(k * 11 + 7) % 32] >> 4)
            .wrapping_add(k as i32);
    }
}

fn fake_imdct_fixed_64(dst: &mut [i32], src: &[i32; 64]) {
    for k in 0..64 {
        dst[k] = src[(k * 5 + 3) % 64]
            .wrapping_mul(3)
            .wrapping_add(src[(k * 11 + 7) % 64] >> 4)
            .wrapping_add(k as i32);
    }
}

/// One-hot probe imdct: dst[k] = k + 1 (hand-computable lane answers).
fn probe_imdct_fixed(dst: &mut [i32], _src: &[i32; 32]) {
    for (k, v) in dst.iter_mut().enumerate() {
        *v = k as i32 + 1;
    }
}

// ---------------------------------------------------------------------------
// independent naive references: circular-buffer model
//
// The C reference splits the j loop into a direct window (j < N - off)
// and a wrapped window (j - N). The naive model instead reads
// buf[(off + rel) % N] for every block: in the direct region off+rel < N
// so % is the identity; in the wrapped region N <= off+rel < 2N so %
// subtracts N exactly once. Same products, same order, different
// indexing math — a genuine cross-check of the port's transcription.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn naive_float_32(
    synth_buf_ptr: &mut [f32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS],
    window: &[f32; SYNTH_BUF_SIZE],
    out: &mut [f32; SYNTH_BANDS],
    input: &[f32; SYNTH_BANDS],
    scale: f32,
    imdct_fn: SynthFilterImdctFn,
) {
    let o = *synth_buf_offset;
    imdct_fn(&mut synth_buf_ptr[o as usize..o as usize + 32], input);
    let buf: &[f32; SYNTH_BUF_SIZE] = &*synth_buf_ptr;
    let ob = o as usize;
    for i in 0..16 {
        let mut a = synth_buf2[i];
        let mut b = synth_buf2[i + 16];
        let mut c = 0.0f32;
        let mut d = 0.0f32;
        for j in (0..SYNTH_BUF_SIZE).step_by(64) {
            // C-faithful neg form: a += window * (-synth_buf).
            let rd = |rel: usize| buf[(ob + rel) % SYNTH_BUF_SIZE];
            a += window[i + j] * -rd(15 - i + j);
            b += window[i + j + 16] * rd(i + j);
            c += window[i + j + 32] * rd(16 + i + j);
            d += window[i + j + 48] * rd(31 - i + j);
        }
        out[i] = a * scale;
        out[i + 16] = b * scale;
        synth_buf2[i] = c;
        synth_buf2[i + 16] = d;
    }
    *synth_buf_offset = (o - 32) & 511;
}

#[allow(clippy::too_many_arguments)]
fn naive_float_64(
    synth_buf_ptr: &mut [f32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [f32; SYNTH_BANDS64],
    window: &[f32; SYNTH_BUF64_SIZE],
    out: &mut [f32; SYNTH_BANDS64],
    input: &[f32; SYNTH_BANDS64],
    scale: f32,
    imdct_fn: SynthFilterImdctFn64,
) {
    let o = *synth_buf_offset;
    imdct_fn(&mut synth_buf_ptr[o as usize..o as usize + 64], input);
    let buf: &[f32; SYNTH_BUF64_SIZE] = &*synth_buf_ptr;
    let ob = o as usize;
    for i in 0..32 {
        let mut a = synth_buf2[i];
        let mut b = synth_buf2[i + 32];
        let mut c = 0.0f32;
        let mut d = 0.0f32;
        for j in (0..SYNTH_BUF64_SIZE).step_by(128) {
            let rd = |rel: usize| buf[(ob + rel) % SYNTH_BUF64_SIZE];
            a += window[i + j] * -rd(31 - i + j);
            b += window[i + j + 32] * rd(i + j);
            c += window[i + j + 64] * rd(32 + i + j);
            d += window[i + j + 96] * rd(63 - i + j);
        }
        out[i] = a * scale;
        out[i + 32] = b * scale;
        synth_buf2[i] = c;
        synth_buf2[i + 32] = d;
    }
    *synth_buf_offset = (o - 64) & 1023;
}

// dcamath.h helpers, re-derived independently in the test.
#[inline]
fn t_norm21(a: i64) -> i32 {
    ((a.wrapping_add(1i64 << 20)) >> 21) as i32
}
#[inline]
fn t_norm20(a: i64) -> i32 {
    ((a.wrapping_add(1i64 << 19)) >> 20) as i32
}
#[inline]
fn t_clip23(a: i32) -> i32 {
    a.clamp(-(1i32 << 23), (1i32 << 23) - 1)
}

#[allow(clippy::too_many_arguments)]
fn naive_fixed_32(
    imdct_half: SynthFilterImdctFixedFn,
    synth_buf_ptr: &mut [i32; SYNTH_BUF_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS],
    window: &[i32; SYNTH_BUF_SIZE],
    out: &mut [i32; SYNTH_BANDS],
    input: &[i32; SYNTH_BANDS],
) {
    let o = *synth_buf_offset;
    imdct_half(&mut synth_buf_ptr[o as usize..o as usize + 32], input);
    let buf: &[i32; SYNTH_BUF_SIZE] = &*synth_buf_ptr;
    let ob = o as usize;
    for i in 0..16 {
        let mut a = (synth_buf2[i] as i64).wrapping_mul(1i64 << 21);
        let mut b = (synth_buf2[i + 16] as i64).wrapping_mul(1i64 << 21);
        let mut c = 0i64;
        let mut d = 0i64;
        for j in (0..SYNTH_BUF_SIZE).step_by(64) {
            let rd = |rel: usize| buf[(ob + rel) % SYNTH_BUF_SIZE] as i64;
            // Fixed variant: a uses [i+j], b uses [15-i+j] (opposite of float).
            a = a.wrapping_add((window[i + j] as i64).wrapping_mul(rd(i + j)));
            b = b.wrapping_add((window[i + j + 16] as i64).wrapping_mul(rd(15 - i + j)));
            c = c.wrapping_add((window[i + j + 32] as i64).wrapping_mul(rd(16 + i + j)));
            d = d.wrapping_add((window[i + j + 48] as i64).wrapping_mul(rd(31 - i + j)));
        }
        out[i] = t_clip23(t_norm21(a));
        out[i + 16] = t_clip23(t_norm21(b));
        synth_buf2[i] = t_norm21(c);
        synth_buf2[i + 16] = t_norm21(d);
    }
    *synth_buf_offset = (o - 32) & 511;
}

#[allow(clippy::too_many_arguments)]
fn naive_fixed_64(
    imdct_half: SynthFilterImdctFixedFn64,
    synth_buf_ptr: &mut [i32; SYNTH_BUF64_SIZE],
    synth_buf_offset: &mut i32,
    synth_buf2: &mut [i32; SYNTH_BANDS64],
    window: &[i32; SYNTH_BUF64_SIZE],
    out: &mut [i32; SYNTH_BANDS64],
    input: &[i32; SYNTH_BANDS64],
) {
    let o = *synth_buf_offset;
    imdct_half(&mut synth_buf_ptr[o as usize..o as usize + 64], input);
    let buf: &[i32; SYNTH_BUF64_SIZE] = &*synth_buf_ptr;
    let ob = o as usize;
    for i in 0..32 {
        let mut a = (synth_buf2[i] as i64).wrapping_mul(1i64 << 20);
        let mut b = (synth_buf2[i + 32] as i64).wrapping_mul(1i64 << 20);
        let mut c = 0i64;
        let mut d = 0i64;
        for j in (0..SYNTH_BUF64_SIZE).step_by(128) {
            let rd = |rel: usize| buf[(ob + rel) % SYNTH_BUF64_SIZE] as i64;
            a = a.wrapping_add((window[i + j] as i64).wrapping_mul(rd(i + j)));
            b = b.wrapping_add((window[i + j + 32] as i64).wrapping_mul(rd(31 - i + j)));
            c = c.wrapping_add((window[i + j + 64] as i64).wrapping_mul(rd(32 + i + j)));
            d = d.wrapping_add((window[i + j + 96] as i64).wrapping_mul(rd(63 - i + j)));
        }
        out[i] = t_clip23(t_norm20(a));
        out[i + 32] = t_clip23(t_norm20(b));
        synth_buf2[i] = t_norm20(c);
        synth_buf2[i + 32] = t_norm20(d);
    }
    *synth_buf_offset = (o - 64) & 1023;
}

// ---------------------------------------------------------------------------
// inner-kernel differential harness (canary + unaligned + full compare)
// ---------------------------------------------------------------------------

fn inner_case(state: &mut u32, pad: usize, off: i32, scale: f32, fill: FillF32) {
    let mut buf_v = vec![CANARY; SYNTH_BUF_SIZE + 2 * pad];
    let mut b2_v = vec![CANARY; SYNTH_BANDS + 2 * pad];
    let mut win_v = vec![CANARY; SYNTH_BUF_SIZE + 2 * pad];
    let mut out_v = vec![CANARY; SYNTH_BANDS + 2 * pad];
    fill(&mut buf_v[pad..pad + SYNTH_BUF_SIZE], state);
    fill(&mut b2_v[pad..pad + SYNTH_BANDS], state);
    fill(&mut win_v[pad..pad + SYNTH_BUF_SIZE], state);
    for v in &mut out_v[pad..pad + SYNTH_BANDS] {
        *v = 777.0; // write-marker: must be gone after the call
    }
    let buf_v2 = buf_v.clone();
    let mut b2_v2 = b2_v.clone();
    let win_v2 = win_v.clone();
    let mut out_v2 = out_v.clone();

    {
        let buf: &[f32; SYNTH_BUF_SIZE] = buf_v[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
        let b2: &mut [f32; SYNTH_BANDS] = (&mut b2_v[pad..pad + SYNTH_BANDS]).try_into().unwrap();
        let win: &[f32; SYNTH_BUF_SIZE] = win_v[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
        let out: &mut [f32; SYNTH_BANDS] = (&mut out_v[pad..pad + SYNTH_BANDS]).try_into().unwrap();
        synth_filter_inner_scalar(buf, b2, win, out, off, scale);
    }
    {
        let buf: &[f32; SYNTH_BUF_SIZE] = buf_v2[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
        let b2: &mut [f32; SYNTH_BANDS] = (&mut b2_v2[pad..pad + SYNTH_BANDS]).try_into().unwrap();
        let win: &[f32; SYNTH_BUF_SIZE] = win_v2[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
        let out: &mut [f32; SYNTH_BANDS] =
            (&mut out_v2[pad..pad + SYNTH_BANDS]).try_into().unwrap();
        synth_filter_inner(buf, b2, win, out, off, scale);
    }

    let ctx = format!("inner pad={pad} off={off} scale={scale}");
    // Full-Vec compare: data regions must match bit-for-bit AND canary
    // regions (before/after every array) must be untouched.
    assert_vec_f32_bits_eq(&buf_v, &buf_v2, &format!("{ctx}: buf"));
    assert_vec_f32_bits_eq(&win_v, &win_v2, &format!("{ctx}: win"));
    assert_vec_f32_bits_eq(&b2_v, &b2_v2, &format!("{ctx}: b2"));
    assert_vec_f32_bits_eq(&out_v, &out_v2, &format!("{ctx}: out"));
    // Every out lane must have been written (no 777.0 marker left).
    for v in &out_v2[pad..pad + SYNTH_BANDS] {
        assert_ne!(*v, 777.0, "{ctx}: out lane not written");
    }
}

#[test]
fn oracle_synth_filter_inner_float() {
    let mut state = 0x5EED_5EEDu32;
    let fills: [FillF32; 7] = [
        fill_audio_f32,
        fill_bits_f32,
        fill_finite_f32,
        fill_zero_f32,
        fill_alt1_f32,
        fill_denorm_f32,
        fill_inf_f32,
    ];
    for &off in &OFFSETS32 {
        for &scale in &SCALES {
            for &pad in &PADS {
                for &fill in &fills {
                    inner_case(&mut state, pad, off, scale, fill);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// lane-position: one-hot window probes with hand-computed answers
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_inner_lane_position() {
    // window[i] = 1, all other window entries 0. Only the j = 0 a-term of
    // lane i survives (window[i] is not reachable as i'+j, i'+j+16,
    // i'+j+32 or i'+j+48 for any other lane/block). Hand-derived:
    //   out[i]   = (b2[i] - buf[off + 15 - i]) * scale
    //   out[k]   = b2[k] * scale        (k != i)
    //   b2_new[] = +0.0                 (c/d accumulate +0.0 only)
    let mut state = 0x1B0B_1B0Bu32;
    for i in 0..16 {
        for &off in &[0i32, 32, 96, 480] {
            for &scale in &[1.0f32, -2.5] {
                let mut buf = [0.0f32; SYNTH_BUF_SIZE];
                let mut win = [0.0f32; SYNTH_BUF_SIZE];
                let mut b2 = [0.0f32; SYNTH_BANDS];
                fill_audio_f32(&mut buf, &mut state);
                // b2 strictly nonzero (avoids -0.0/+0.0 add hazards).
                for (k, v) in b2.iter_mut().enumerate() {
                    *v = ((k % 7) as f32 + 1.0) * if k & 1 == 0 { 0.5 } else { -0.25 };
                }
                win[i] = 1.0;
                let b2_orig = b2;

                let mut out_s = [f32::NAN; SYNTH_BANDS];
                let mut b2_s = b2;
                synth_filter_inner_scalar(&buf, &mut b2_s, &win, &mut out_s, off, scale);

                let mut out_d = [f32::NAN; SYNTH_BANDS];
                let mut b2_d = b2;
                synth_filter_inner(&buf, &mut b2_d, &win, &mut out_d, off, scale);

                let ctx = format!("lane i={i} off={off} scale={scale}");
                assert_vec_f32_bits_eq(&out_s, &out_d, &format!("{ctx}: simd vs scalar"));
                assert_vec_f32_bits_eq(&b2_s, &b2_d, &format!("{ctx}: b2 simd vs scalar"));

                let mut expect = [0.0f32; SYNTH_BANDS];
                for k in 0..SYNTH_BANDS {
                    expect[k] = b2_orig[k] * scale;
                }
                expect[i] = (b2_orig[i] - buf[off as usize + 15 - i]) * scale;
                assert_vec_f32_bits_eq(&out_s, &expect, &format!("{ctx}: hand answer"));
                for v in &b2_s {
                    assert_eq!(v.to_bits(), 0.0f32.to_bits(), "{ctx}: b2 not zeroed");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// sequential full-function test: offset state machine + full state
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_float_sequential() {
    let mut state = 0x5E05_E05Eu32;
    for &pad in &PADS {
        for fill in [fill_audio_f32 as FillF32, fill_bits_f32, fill_finite_f32] {
            for &scale in &[1.0f32, -0.75] {
                let mut buf_s = vec![CANARY; SYNTH_BUF_SIZE + 2 * pad];
                let mut b2_s = vec![CANARY; SYNTH_BANDS + 2 * pad];
                let mut win_s = vec![CANARY; SYNTH_BUF_SIZE + 2 * pad];
                let mut out_s = vec![CANARY; SYNTH_BANDS + 2 * pad];
                let mut in_s = vec![CANARY; SYNTH_BANDS + 2 * pad];
                let mut buf_d = buf_s.clone();
                let mut b2_d = b2_s.clone();
                let mut win_d = win_s.clone();
                let mut out_d = out_s.clone();
                let mut in_d = in_s.clone();
                fill(&mut win_s[pad..pad + SYNTH_BUF_SIZE], &mut state);
                win_d[pad..pad + SYNTH_BUF_SIZE].copy_from_slice(&win_s[pad..pad + SYNTH_BUF_SIZE]);
                let mut off_s = 0i32;
                let mut off_d = 0i32;

                for step in 0..64u32 {
                    fill(&mut in_s[pad..pad + SYNTH_BANDS], &mut state);
                    in_d[pad..pad + SYNTH_BANDS].copy_from_slice(&in_s[pad..pad + SYNTH_BANDS]);
                    let input: &[f32; SYNTH_BANDS] =
                        in_s[pad..pad + SYNTH_BANDS].try_into().unwrap();

                    {
                        let buf: &mut [f32; SYNTH_BUF_SIZE] =
                            (&mut buf_s[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap();
                        let b2: &mut [f32; SYNTH_BANDS] =
                            (&mut b2_s[pad..pad + SYNTH_BANDS]).try_into().unwrap();
                        let win: &[f32; SYNTH_BUF_SIZE] =
                            win_s[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
                        let out: &mut [f32; SYNTH_BANDS] =
                            (&mut out_s[pad..pad + SYNTH_BANDS]).try_into().unwrap();
                        synth_filter_float_scalar(
                            buf,
                            &mut off_s,
                            b2,
                            win,
                            out,
                            input,
                            scale,
                            fake_imdct_float,
                        );
                    }
                    {
                        let buf: &mut [f32; SYNTH_BUF_SIZE] =
                            (&mut buf_d[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap();
                        let b2: &mut [f32; SYNTH_BANDS] =
                            (&mut b2_d[pad..pad + SYNTH_BANDS]).try_into().unwrap();
                        let win: &[f32; SYNTH_BUF_SIZE] =
                            win_d[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap();
                        let out: &mut [f32; SYNTH_BANDS] =
                            (&mut out_d[pad..pad + SYNTH_BANDS]).try_into().unwrap();
                        synth_filter_float(
                            buf,
                            &mut off_d,
                            b2,
                            win,
                            out,
                            input,
                            scale,
                            fake_imdct_float,
                        );
                    }

                    let ctx = format!("seq pad={pad} scale={scale} step={step}");
                    assert_eq!(off_s, off_d, "{ctx}: offset");
                    assert_eq!(
                        off_s,
                        (0i32 - 32 * (step as i32 + 1)) & 511,
                        "{ctx}: offset sequence"
                    );
                    assert_vec_f32_bits_eq(&buf_s, &buf_d, &format!("{ctx}: buf"));
                    assert_vec_f32_bits_eq(&b2_s, &b2_d, &format!("{ctx}: b2"));
                    assert_vec_f32_bits_eq(&win_s, &win_d, &format!("{ctx}: win"));
                    assert_vec_f32_bits_eq(&out_s, &out_d, &format!("{ctx}: out"));
                    assert_vec_f32_bits_eq(&in_s, &in_d, &format!("{ctx}: in"));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// naive-model cross-checks (all four C variants)
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_float_naive() {
    // Non-NaN data only: the naive reference uses the C-faithful neg form
    // (a += w * (-buf)) which differs from the port's sub form only in
    // the sign bit of a NaN result when the *window* value is NaN.
    let mut state = 0x5A17_1234u32;
    for &pad in &PADS {
        for &scale in &[1.0f32, -0.5] {
            for fill in [fill_audio_f32 as FillF32, fill_alt1_f32, fill_denorm_f32] {
                let mut buf_n = vec![0.0f32; SYNTH_BUF_SIZE + 2 * pad];
                let mut b2_n = vec![0.0f32; SYNTH_BANDS + 2 * pad];
                let mut win_n = vec![0.0f32; SYNTH_BUF_SIZE + 2 * pad];
                let mut out_n = vec![0.0f32; SYNTH_BANDS + 2 * pad];
                let mut in_n = vec![0.0f32; SYNTH_BANDS + 2 * pad];
                fill(&mut buf_n[pad..pad + SYNTH_BUF_SIZE], &mut state);
                fill(&mut b2_n[pad..pad + SYNTH_BANDS], &mut state);
                fill(&mut win_n[pad..pad + SYNTH_BUF_SIZE], &mut state);
                fill(&mut in_n[pad..pad + SYNTH_BANDS], &mut state);
                let mut buf_p = buf_n.clone();
                let mut b2_p = b2_n.clone();
                let win_p = win_n.clone();
                let mut out_p = out_n.clone();
                let input: &[f32; SYNTH_BANDS] = in_n[pad..pad + SYNTH_BANDS].try_into().unwrap();
                let mut off_n: i32;
                let mut off_p: i32;
                for step in 0..17u32 {
                    let o = OFFSETS32[step as usize % 16];
                    off_n = o;
                    off_p = o;
                    naive_float_32(
                        (&mut buf_n[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                        &mut off_n,
                        (&mut b2_n[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                        win_n[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                        (&mut out_n[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                        input,
                        scale,
                        fake_imdct_float,
                    );
                    synth_filter_float_scalar(
                        (&mut buf_p[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                        &mut off_p,
                        (&mut b2_p[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                        win_p[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                        (&mut out_p[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                        input,
                        scale,
                        fake_imdct_float,
                    );
                    let ctx = format!("naive32 pad={pad} scale={scale} step={step} off={o}");
                    assert_eq!(off_n, off_p, "{ctx}: offset");
                    assert_vec_f32_bits_eq(&buf_n, &buf_p, &format!("{ctx}: buf"));
                    assert_vec_f32_bits_eq(&b2_n, &b2_p, &format!("{ctx}: b2"));
                    assert_vec_f32_bits_eq(&out_n, &out_p, &format!("{ctx}: out"));
                }
            }
        }
    }
}

#[test]
fn oracle_synth_filter_float_64() {
    let mut state = 0xF10A_0064u32;
    for &pad in &PADS {
        for &scale in &[1.0f32, -0.5] {
            for fill in [fill_audio_f32 as FillF32, fill_bits_f32, fill_finite_f32] {
                let mut buf_n = vec![0.0f32; SYNTH_BUF64_SIZE + 2 * pad];
                let mut b2_n = vec![0.0f32; SYNTH_BANDS64 + 2 * pad];
                let mut win_n = vec![0.0f32; SYNTH_BUF64_SIZE + 2 * pad];
                let mut out_n = vec![0.0f32; SYNTH_BANDS64 + 2 * pad];
                let mut in_n = vec![0.0f32; SYNTH_BANDS64 + 2 * pad];
                fill(&mut buf_n[pad..pad + SYNTH_BUF64_SIZE], &mut state);
                fill(&mut b2_n[pad..pad + SYNTH_BANDS64], &mut state);
                fill(&mut win_n[pad..pad + SYNTH_BUF64_SIZE], &mut state);
                fill(&mut in_n[pad..pad + SYNTH_BANDS64], &mut state);
                let mut buf_p = buf_n.clone();
                let mut b2_p = b2_n.clone();
                let win_p = win_n.clone();
                let mut out_p = out_n.clone();
                let input: &[f32; SYNTH_BANDS64] =
                    in_n[pad..pad + SYNTH_BANDS64].try_into().unwrap();
                let mut off_n: i32;
                let mut off_p: i32;
                for step in 0..17u32 {
                    let o = OFFSETS64[step as usize % 16];
                    off_n = o;
                    off_p = o;
                    naive_float_64(
                        (&mut buf_n[pad..pad + SYNTH_BUF64_SIZE])
                            .try_into()
                            .unwrap(),
                        &mut off_n,
                        (&mut b2_n[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                        win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                        (&mut out_n[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                        input,
                        scale,
                        fake_imdct_float_64,
                    );
                    synth_filter_float_64_scalar(
                        (&mut buf_p[pad..pad + SYNTH_BUF64_SIZE])
                            .try_into()
                            .unwrap(),
                        &mut off_p,
                        (&mut b2_p[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                        win_p[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                        (&mut out_p[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                        input,
                        scale,
                        fake_imdct_float_64,
                    );
                    let ctx = format!("f64 pad={pad} scale={scale} step={step} off={o}");
                    assert_eq!(off_n, off_p, "{ctx}: offset");
                    assert_vec_f32_bits_eq(&buf_n, &buf_p, &format!("{ctx}: buf"));
                    assert_vec_f32_bits_eq(&b2_n, &b2_p, &format!("{ctx}: b2"));
                    assert_vec_f32_bits_eq(&out_n, &out_p, &format!("{ctx}: out"));
                }
                // alias must behave identically to the scalar reference
                // (fresh port twin from the same post-loop state).
                let mut off_a = 0i32;
                let mut buf_a = buf_n.clone();
                let mut b2_a = b2_n.clone();
                let mut out_a = out_n.clone();
                synth_filter_float_64(
                    (&mut buf_a[pad..pad + SYNTH_BUF64_SIZE])
                        .try_into()
                        .unwrap(),
                    &mut off_a,
                    (&mut b2_a[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                    (&mut out_a[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    input,
                    scale,
                    fake_imdct_float_64,
                );
                let mut off_q = 0i32;
                let mut buf_q = buf_n.clone();
                let mut b2_q = b2_n.clone();
                let mut out_q = out_n.clone();
                synth_filter_float_64_scalar(
                    (&mut buf_q[pad..pad + SYNTH_BUF64_SIZE])
                        .try_into()
                        .unwrap(),
                    &mut off_q,
                    (&mut b2_q[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                    (&mut out_q[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    input,
                    scale,
                    fake_imdct_float_64,
                );
                assert_eq!(off_a, off_q, "f64 alias offset");
                assert_vec_f32_bits_eq(&buf_a, &buf_q, "f64 alias buf");
                assert_vec_f32_bits_eq(&b2_a, &b2_q, "f64 alias b2");
                assert_vec_f32_bits_eq(&out_a, &out_q, "f64 alias out");
            }
        }
    }
}

#[test]
fn oracle_synth_filter_fixed() {
    let mut state = 0xF1EE_0032u32;
    for &pad in &PADS {
        for fill in [fill_fixed_audio as FillI32, fill_fixed_edge] {
            let mut buf_n = vec![0i32; SYNTH_BUF_SIZE + 2 * pad];
            let mut b2_n = vec![0i32; SYNTH_BANDS + 2 * pad];
            let mut win_n = vec![0i32; SYNTH_BUF_SIZE + 2 * pad];
            let mut out_n = vec![0i32; SYNTH_BANDS + 2 * pad];
            let mut in_n = vec![0i32; SYNTH_BANDS + 2 * pad];
            fill(&mut buf_n[pad..pad + SYNTH_BUF_SIZE], &mut state);
            fill(&mut b2_n[pad..pad + SYNTH_BANDS], &mut state);
            fill(&mut win_n[pad..pad + SYNTH_BUF_SIZE], &mut state);
            fill(&mut in_n[pad..pad + SYNTH_BANDS], &mut state);
            let mut buf_p = buf_n.clone();
            let mut b2_p = b2_n.clone();
            let win_p = win_n.clone();
            let mut out_p = out_n.clone();
            let input: &[i32; SYNTH_BANDS] = in_n[pad..pad + SYNTH_BANDS].try_into().unwrap();
            let mut off_n: i32;
            let mut off_p: i32;
            for step in 0..17u32 {
                let o = OFFSETS32[step as usize % 16];
                off_n = o;
                off_p = o;
                naive_fixed_32(
                    fake_imdct_fixed,
                    (&mut buf_n[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                    &mut off_n,
                    (&mut b2_n[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                    win_n[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                    (&mut out_n[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                    input,
                );
                synth_filter_fixed_scalar(
                    fake_imdct_fixed,
                    (&mut buf_p[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                    &mut off_p,
                    (&mut b2_p[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                    win_p[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                    (&mut out_p[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                    input,
                );
                let ctx = format!("fixed pad={pad} step={step} off={o}");
                assert_eq!(off_n, off_p, "{ctx}: offset");
                assert_eq!(buf_n, buf_p, "{ctx}: buf");
                assert_eq!(b2_n, b2_p, "{ctx}: b2");
                assert_eq!(out_n, out_p, "{ctx}: out");
            }
            // alias (dispatched entry point) == scalar (fresh port twin)
            let mut off_a = 0i32;
            let mut buf_a = buf_n.clone();
            let mut b2_a = b2_n.clone();
            let mut out_a = out_n.clone();
            synth_filter_fixed(
                fake_imdct_fixed,
                (&mut buf_a[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                &mut off_a,
                (&mut b2_a[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                win_n[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                (&mut out_a[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                input,
            );
            let mut off_q = 0i32;
            let mut buf_q = buf_n.clone();
            let mut b2_q = b2_n.clone();
            let mut out_q = out_n.clone();
            synth_filter_fixed_scalar(
                fake_imdct_fixed,
                (&mut buf_q[pad..pad + SYNTH_BUF_SIZE]).try_into().unwrap(),
                &mut off_q,
                (&mut b2_q[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                win_n[pad..pad + SYNTH_BUF_SIZE].try_into().unwrap(),
                (&mut out_q[pad..pad + SYNTH_BANDS]).try_into().unwrap(),
                input,
            );
            assert_eq!(off_a, off_q, "fixed alias offset");
            assert_eq!(buf_a, buf_q, "fixed alias buf");
            assert_eq!(b2_a, b2_q, "fixed alias b2");
            assert_eq!(out_a, out_q, "fixed alias out");
        }
    }
}

#[test]
fn oracle_synth_filter_fixed_64() {
    let mut state = 0xF1EE_0064u32;
    for &pad in &PADS {
        for fill in [fill_fixed_audio as FillI32, fill_fixed_edge] {
            let mut buf_n = vec![0i32; SYNTH_BUF64_SIZE + 2 * pad];
            let mut b2_n = vec![0i32; SYNTH_BANDS64 + 2 * pad];
            let mut win_n = vec![0i32; SYNTH_BUF64_SIZE + 2 * pad];
            let mut out_n = vec![0i32; SYNTH_BANDS64 + 2 * pad];
            let mut in_n = vec![0i32; SYNTH_BANDS64 + 2 * pad];
            fill(&mut buf_n[pad..pad + SYNTH_BUF64_SIZE], &mut state);
            fill(&mut b2_n[pad..pad + SYNTH_BANDS64], &mut state);
            fill(&mut win_n[pad..pad + SYNTH_BUF64_SIZE], &mut state);
            fill(&mut in_n[pad..pad + SYNTH_BANDS64], &mut state);
            let mut buf_p = buf_n.clone();
            let mut b2_p = b2_n.clone();
            let win_p = win_n.clone();
            let mut out_p = out_n.clone();
            let input: &[i32; SYNTH_BANDS64] = in_n[pad..pad + SYNTH_BANDS64].try_into().unwrap();
            let mut off_n: i32;
            let mut off_p: i32;
            for step in 0..17u32 {
                let o = OFFSETS64[step as usize % 16];
                off_n = o;
                off_p = o;
                naive_fixed_64(
                    fake_imdct_fixed_64,
                    (&mut buf_n[pad..pad + SYNTH_BUF64_SIZE])
                        .try_into()
                        .unwrap(),
                    &mut off_n,
                    (&mut b2_n[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                    (&mut out_n[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    input,
                );
                synth_filter_fixed_64_scalar(
                    fake_imdct_fixed_64,
                    (&mut buf_p[pad..pad + SYNTH_BUF64_SIZE])
                        .try_into()
                        .unwrap(),
                    &mut off_p,
                    (&mut b2_p[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    win_p[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                    (&mut out_p[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                    input,
                );
                let ctx = format!("fixed64 pad={pad} step={step} off={o}");
                assert_eq!(off_n, off_p, "{ctx}: offset");
                assert_eq!(buf_n, buf_p, "{ctx}: buf");
                assert_eq!(b2_n, b2_p, "{ctx}: b2");
                assert_eq!(out_n, out_p, "{ctx}: out");
            }
            let mut off_a = 0i32;
            let mut buf_a = buf_n.clone();
            let mut b2_a = b2_n.clone();
            let mut out_a = out_n.clone();
            synth_filter_fixed_64(
                fake_imdct_fixed_64,
                (&mut buf_a[pad..pad + SYNTH_BUF64_SIZE])
                    .try_into()
                    .unwrap(),
                &mut off_a,
                (&mut b2_a[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                (&mut out_a[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                input,
            );
            let mut off_q = 0i32;
            let mut buf_q = buf_n.clone();
            let mut b2_q = b2_n.clone();
            let mut out_q = out_n.clone();
            synth_filter_fixed_64_scalar(
                fake_imdct_fixed_64,
                (&mut buf_q[pad..pad + SYNTH_BUF64_SIZE])
                    .try_into()
                    .unwrap(),
                &mut off_q,
                (&mut b2_q[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                win_n[pad..pad + SYNTH_BUF64_SIZE].try_into().unwrap(),
                (&mut out_q[pad..pad + SYNTH_BANDS64]).try_into().unwrap(),
                input,
            );
            assert_eq!(off_a, off_q, "fixed64 alias offset");
            assert_eq!(buf_a, buf_q, "fixed64 alias buf");
            assert_eq!(b2_a, b2_q, "fixed64 alias b2");
            assert_eq!(out_a, out_q, "fixed64 alias out");
        }
    }
}

// ---------------------------------------------------------------------------
// fixed lane-position: one-hot window probes, hand-computed answers
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_fixed_lane_position() {
    // window[i] = 1 only, probe imdct writes dst[k] = k + 1. Fixed
    // a-term: a += window[i+j] * buf[i+j] → only j = 0 lane i survives:
    //   out[i]   = clip23(norm21((b2[i] << 21) + (i + 1)))
    //   out[k]   = clip23(norm21(b2[k] << 21))   (k != i)
    //   b2_new[] = norm21(0) = 0
    let mut state = 0xF1E3_D00Du32;
    for i in 0..16 {
        for &off in &[0i32, 96, 480] {
            let mut buf = [0i32; SYNTH_BUF_SIZE];
            let mut win = [0i32; SYNTH_BUF_SIZE];
            let mut b2 = [0i32; SYNTH_BANDS];
            fill_fixed_audio(&mut buf, &mut state);
            for (k, v) in b2.iter_mut().enumerate() {
                *v = ((k % 5) as i32 + 1) * if k & 1 == 0 { 1000 } else { -2000 };
            }
            win[i] = 1;
            let b2_orig = b2;

            let mut out_s = [i32::MIN; SYNTH_BANDS];
            let mut b2_s = b2;
            let mut off_s = off;
            synth_filter_fixed_scalar(
                probe_imdct_fixed,
                &mut buf,
                &mut off_s,
                &mut b2_s,
                &win,
                &mut out_s,
                &[0i32; SYNTH_BANDS],
            );
            let mut out_d = [i32::MIN; SYNTH_BANDS];
            let mut b2_d = b2;
            let mut buf_d = buf;
            let mut off_d = off;
            synth_filter_fixed(
                probe_imdct_fixed,
                &mut buf_d,
                &mut off_d,
                &mut b2_d,
                &win,
                &mut out_d,
                &[0i32; SYNTH_BANDS],
            );

            let ctx = format!("fixed lane i={i} off={off}");
            assert_eq!(out_s, out_d, "{ctx}: alias vs scalar");
            assert_eq!(b2_s, b2_d, "{ctx}: b2 alias vs scalar");
            assert_eq!(off_s, (off - 32) & 511, "{ctx}: offset update");

            let mut expect = [0i32; SYNTH_BANDS];
            for k in 0..SYNTH_BANDS {
                expect[k] = t_clip23(t_norm21((b2_orig[k] as i64) << 21));
            }
            expect[i] = t_clip23(t_norm21(((b2_orig[i] as i64) << 21) + (i as i64 + 1)));
            assert_eq!(out_s, expect, "{ctx}: hand answer");
            assert_eq!(b2_s, [0i32; SYNTH_BANDS], "{ctx}: b2 not zeroed");
        }
    }
}

// ---------------------------------------------------------------------------
// forced CPU flags: dispatch must honor av_force_cpu_flags / mask
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_synth_filter_forced_flags() {
    use rustmpeg_util::cpu::{
        AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2, av_force_cpu_flags,
        av_get_cpu_flags_mask, av_set_cpu_flags_mask,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other
    // tests in this binary only *read* the flags (via dispatch), and
    // every dispatch level is bit-exact, so a concurrent forced level can
    // only route them through a different (still correct) path.
    let guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 5] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX2, "avx2-no-avx-bit"),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let mut state = 0xF00Du32 ^ (flags as u32);
        for &off in &[0i32, 96, 480] {
            for &scale in &[1.0f32, -0.5] {
                for &pad in &[0usize, 1, 16] {
                    inner_case(&mut state, pad, off, scale, fill_audio_f32);
                    inner_case(&mut state, pad, off, scale, fill_bits_f32);
                    inner_case(&mut state, pad, off, scale, fill_finite_f32);
                }
            }
        }
        // Full-function differential at this level too.
        let mut buf_s = vec![0.0f32; SYNTH_BUF_SIZE];
        let mut b2_s = vec![0.0f32; SYNTH_BANDS];
        let mut win_s = vec![0.0f32; SYNTH_BUF_SIZE];
        let mut out_s = vec![0.0f32; SYNTH_BANDS];
        let mut in_s = vec![0.0f32; SYNTH_BANDS];
        fill_audio_f32(&mut buf_s, &mut state);
        fill_audio_f32(&mut b2_s, &mut state);
        fill_audio_f32(&mut win_s, &mut state);
        fill_audio_f32(&mut in_s, &mut state);
        let mut buf_d = buf_s.clone();
        let mut b2_d = b2_s.clone();
        let mut out_d = out_s.clone();
        let mut off_s = 0i32;
        let mut off_d = 0i32;
        for step in 0..40u32 {
            let input: &[f32; SYNTH_BANDS] = in_s[..].try_into().unwrap();
            synth_filter_float_scalar(
                (&mut buf_s[..]).try_into().unwrap(),
                &mut off_s,
                (&mut b2_s[..]).try_into().unwrap(),
                win_s[..].try_into().unwrap(),
                (&mut out_s[..]).try_into().unwrap(),
                input,
                1.0,
                fake_imdct_float,
            );
            synth_filter_float(
                (&mut buf_d[..]).try_into().unwrap(),
                &mut off_d,
                (&mut b2_d[..]).try_into().unwrap(),
                win_s[..].try_into().unwrap(),
                (&mut out_d[..]).try_into().unwrap(),
                input,
                1.0,
                fake_imdct_float,
            );
            let ctx = format!("forced {name} step={step}");
            assert_eq!(off_s, off_d, "{ctx}: offset");
            assert_vec_f32_bits_eq(&buf_s, &buf_d, &format!("{ctx}: buf"));
            assert_vec_f32_bits_eq(&b2_s, &b2_d, &format!("{ctx}: b2"));
            assert_vec_f32_bits_eq(&out_s, &out_d, &format!("{ctx}: out"));
        }
    }
    drop(guard);
}

// ---------------------------------------------------------------------------
// offset state machines for the other three variants
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_offset_updates() {
    // float_64: (off - 64) & 1023 ; fixed: (off - 32) & 511 ; fixed_64:
    // (off - 64) & 1023. Walk 40 steps from 0 and check the sequence.
    let mut buf = [0.0f32; SYNTH_BUF64_SIZE];
    let mut b2 = [0.0f32; SYNTH_BANDS64];
    let win = [0.0f32; SYNTH_BUF64_SIZE];
    let mut out = [0.0f32; SYNTH_BANDS64];
    let input = [0.0f32; SYNTH_BANDS64];
    let mut off = 0i32;
    for step in 0..40u32 {
        synth_filter_float_64_scalar(
            &mut buf,
            &mut off,
            &mut b2,
            &win,
            &mut out,
            &input,
            1.0,
            fake_imdct_float_64,
        );
        assert_eq!(
            off,
            (0i32 - 64 * (step as i32 + 1)) & 1023,
            "f64 step={step}"
        );
    }

    let mut fbuf = [0i32; SYNTH_BUF_SIZE];
    let mut fb2 = [0i32; SYNTH_BANDS];
    let fwin = [0i32; SYNTH_BUF_SIZE];
    let mut fout = [0i32; SYNTH_BANDS];
    let finput = [0i32; SYNTH_BANDS];
    let mut foff = 0i32;
    for step in 0..40u32 {
        synth_filter_fixed_scalar(
            fake_imdct_fixed,
            &mut fbuf,
            &mut foff,
            &mut fb2,
            &fwin,
            &mut fout,
            &finput,
        );
        assert_eq!(
            foff,
            (0i32 - 32 * (step as i32 + 1)) & 511,
            "fixed step={step}"
        );
    }

    let mut f64buf = [0i32; SYNTH_BUF64_SIZE];
    let mut f64b2 = [0i32; SYNTH_BANDS64];
    let f64win = [0i32; SYNTH_BUF64_SIZE];
    let mut f64out = [0i32; SYNTH_BANDS64];
    let f64input = [0i32; SYNTH_BANDS64];
    let mut f64off = 0i32;
    for step in 0..40u32 {
        synth_filter_fixed_64_scalar(
            fake_imdct_fixed_64,
            &mut f64buf,
            &mut f64off,
            &mut f64b2,
            &f64win,
            &mut f64out,
            &f64input,
        );
        assert_eq!(
            f64off,
            (0i32 - 64 * (step as i32 + 1)) & 1023,
            "fixed64 step={step}"
        );
    }
}

// ---------------------------------------------------------------------------
// dispatch sanity: which kernels are reachable on this machine
// ---------------------------------------------------------------------------

#[test]
fn oracle_synth_filter_dispatch_detection() {
    // SSE2 is guaranteed on x86_64; the SIMD kernels must at least match
    // the scalar oracle whenever their feature is detected.
    #[cfg(target_arch = "x86_64")]
    {
        // is_x86_feature_detected! is immune to the av_force_cpu_flags /
        // mask globals that oracle_synth_filter_forced_flags mutates
        // concurrently (every dispatch level is bit-exact regardless).
        let sse2 = std::is_x86_feature_detected!("sse2");
        let avx = std::is_x86_feature_detected!("avx");
        let avx2 = std::is_x86_feature_detected!("avx2");
        assert!(sse2, "sse2 must be detected on x86_64");
        // Smoke: a couple of cases through the dispatcher (the exhaustive
        // sweeps above already cover whichever path is chosen).
        let mut state = 0x00D1_5EA7u32;
        inner_case(&mut state, 0, 0, 1.0, fill_audio_f32);
        inner_case(&mut state, 1, 96, -0.5, fill_bits_f32);
        let _ = (avx, avx2);
    }
}
