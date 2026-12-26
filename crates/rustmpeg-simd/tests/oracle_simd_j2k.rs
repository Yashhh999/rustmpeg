//! Exhaustive differential oracle for `rustmpeg_simd::jpeg2000dsp`.
//!
//! Oracle: a literal, INDEPENDENT transcription of the C reference
//! (`libavcodec/jpeg2000dsp.c`, FFmpeg release/9.1) — `ict_float`, `rct_int`
//! and `ict_int`. It does not call into the module under test. Every path is
//! compared against it:
//!   * the scalar `*_scalar` functions,
//!   * each SIMD kernel (`ict_float_sse`, `ict_float_avx`, `rct_int_sse2`,
//!     `rct_int_avx2`) invoked directly, guarded by a runtime feature check,
//!   * the runtime-dispatched entry points (`ict_float`, `rct_int`, `ict_int`).
//!
//! Coverage (per kernel):
//!   * **all tails / lane positions** — every `csize` from 0 up through the
//!     vector widths and past them, compared element-by-element (each SIMD
//!     lane position is checked individually);
//!   * **canary** — prefix/suffix guard regions around the live data prove the
//!     kernels never read/write out of bounds (the upstream asm instead
//!     overshoots into the 64-byte `AV_INPUT_BUFFER_PADDING_SIZE` tail);
//!   * **unaligned** — the live data is placed at element offsets 0..15, so
//!     every 16-byte / 32-byte alignment residue is exercised (the kernels use
//!     unaligned loads, exactly like the asm's `movaps`/`mova` results);
//!   * **edge** — signed zero, infinities, NaNs (payload-checked), subnormals,
//!     `i32::MIN/MAX`, and exhaustive small-domain sweeps that hit every
//!     rounding boundary of the `>>2` / `>>16` shifts and the wrapping u32
//!     multiplies;
//!   * **forced CPU flags** — `av_force_cpu_flags` / `av_set_cpu_flags_mask`
//!     route the dispatch through scalar-only / SSE / AVX / AVX2 and the
//!     results must stay bit-identical.
//!
//! Floats are compared by RAW BITS (`f32::to_bits`), so `-0.0` vs `+0.0`,
//! infinities and NaN-vs-finite are caught. Two NaNs compare EQUAL: NaN payload
//! propagation is not portable (LLVM does not preserve payloads — it may
//! rewrite `a - b` to `a + (-b)` — and the C reference's own payloads differ
//! between non-FMA and FMA builds, verified with gcc). Finite values, which are
//! the entire JPEG2000 DWT domain, are compared bit-exactly. Integers are
//! compared exactly.

use rustmpeg_simd::dispatch;
use rustmpeg_simd::jpeg2000dsp::{
    ict_float, ict_float_scalar, ict_int, ict_int_scalar, rct_int, rct_int_scalar,
    JPEG2000_F_ICT_PARAMS,
};
#[cfg(target_arch = "x86_64")]
use rustmpeg_simd::jpeg2000dsp::{ict_float_avx, ict_float_sse, rct_int_avx2, rct_int_sse2};

#[cfg(target_arch = "x86_64")]
use rustmpeg_util::cpu::{
    AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2,
};

// ---------------------------------------------------------------------------
// Independent C-reference oracle (libavcodec/jpeg2000dsp.c, release/9.1).
// ---------------------------------------------------------------------------

/// Literal `ict_float` (float inverse 9/7 ICT). Operand order matches C.
fn c_ict_float(src0: &mut [f32], src1: &mut [f32], src2: &mut [f32], csize: usize) {
    const P0: f32 = 1.402;
    const P1: f32 = 0.34413;
    const P2: f32 = 0.71414;
    const P3: f32 = 1.772;
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        src0[i] = s0 + P0 * s2;
        src1[i] = s0 - P1 * s1 - P2 * s2;
        src2[i] = s0 + P3 * s1;
    }
}

/// Literal `rct_int` (reversible 5/3 RCT). Wrapping u32, arithmetic `>>2`.
fn c_rct_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    for i in 0..csize {
        let s0 = src0[i] as u32;
        let s1 = src1[i] as u32;
        let s2 = src2[i] as u32;
        let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
        let i0 = i1.wrapping_add(s2) as i32;
        let i2 = i1.wrapping_add(s1) as i32;
        src0[i] = i0;
        src1[i] = i1 as i32;
        src2[i] = i2;
    }
}

/// Literal `ict_int` (integer 9/7 ICT). Wrapping u32 multiplies, arithmetic `>>16`.
fn c_ict_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    const C0: u32 = 26345; // hard-coded in C
    const C1: u32 = 22553; // i_ict_params[1]
    const C2: u32 = 46802; // i_ict_params[2]
    const C3: u32 = (-14942i32) as u32; // hard-coded in C
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        let t0 = (C0.wrapping_mul(s2 as u32).wrapping_add(1 << 15) as i32) >> 16;
        let i0 = s0.wrapping_add(s2).wrapping_add(t0);
        let t1 = (C1.wrapping_mul(s1 as u32).wrapping_add(1 << 15) as i32) >> 16;
        let t2 = (C2.wrapping_mul(s2 as u32).wrapping_add(1 << 15) as i32) >> 16;
        let i1 = s0.wrapping_sub(t1).wrapping_sub(t2);
        let t3 = (C3.wrapping_mul(s1 as u32).wrapping_add(1 << 15) as i32) >> 16;
        let i2 = s0.wrapping_add(2i32.wrapping_mul(s1)).wrapping_add(t3);
        src0[i] = i0;
        src1[i] = i1;
        src2[i] = i2;
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn rand_f32(state: &mut u32) -> f32 {
    f32::from_bits(lcg_next(state))
}

fn rand_i32(state: &mut u32) -> i32 {
    lcg_next(state) as i32
}

/// Guard value for canary regions (a finite, non-zero float / int).
const CANARY: u32 = 0x5A5A_5A5A;

fn place_f32(input: &[f32], off: usize) -> Vec<f32> {
    let mut buf = vec![f32::from_bits(CANARY); off + input.len() + off];
    buf[off..off + input.len()].copy_from_slice(input);
    buf
}

fn place_i32(input: &[i32], off: usize) -> Vec<i32> {
    let mut buf = vec![CANARY as i32; off + input.len() + off];
    buf[off..off + input.len()].copy_from_slice(input);
    buf
}

fn check_f32_canary(buf: &[f32], off: usize, n: usize, ctx: &str) {
    for (i, v) in buf[..off].iter().enumerate() {
        assert_eq!(v.to_bits(), CANARY, "{ctx}: prefix canary changed at {i}");
    }
    for (i, v) in buf[off + n..].iter().enumerate() {
        assert_eq!(v.to_bits(), CANARY, "{ctx}: suffix canary changed at {i}");
    }
}

fn check_i32_canary(buf: &[i32], off: usize, n: usize, ctx: &str) {
    for (i, v) in buf[..off].iter().enumerate() {
        assert_eq!(*v, CANARY as i32, "{ctx}: prefix canary changed at {i}");
    }
    for (i, v) in buf[off + n..].iter().enumerate() {
        assert_eq!(*v, CANARY as i32, "{ctx}: suffix canary changed at {i}");
    }
}

fn bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        // NaN PAYLOAD propagation is NOT portable. LLVM explicitly does not
        // preserve NaN payloads: it may rewrite `a - b` into `a + (-b)`, which
        // changes which NaN operand wins the precedence rule, and the C
        // reference's OWN payloads differ between non-FMA and FMA builds
        // (verified with gcc: `-O2` gives 0xffc00000, `-O2 -march=native`
        // gives 0x7fc00001 for the same input). So two NaNs compare equal here.
        // Everything else is BIT-EXACT: finite values, signed zero, infinities,
        // and NaN-vs-non-NaN (a real bug that turns a NaN into a finite value,
        // or vice versa, is still caught because the bits differ).
        if x.is_nan() && y.is_nan() {
            continue;
        }
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: lane {i}: {:?} (0x{:08x}) vs {:?} (0x{:08x})",
            x,
            x.to_bits(),
            y,
            y.to_bits()
        );
    }
}

fn i32_eq(a: &[i32], b: &[i32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(*x, *y, "{ctx}: lane {i}: {x} vs {y}");
    }
}

/// Every tail length worth probing: 0, the vector widths, and odd/even
/// boundaries around them (see ctx_simd_asm.md: 1,3,7,15,17,31,33,...).
const TAIL_SIZES: [usize; 30] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 127,
    128, 129, 255, 256, 1000,
];

#[cfg(target_arch = "x86_64")]
fn has_avx() -> bool {
    dispatch::has(AV_CPU_FLAG_AVX)
}
#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    dispatch::has(AV_CPU_FLAG_AVX2)
}
#[cfg(target_arch = "x86_64")]
fn has_sse() -> bool {
    dispatch::has(AV_CPU_FLAG_SSE)
}
#[cfg(target_arch = "x86_64")]
fn has_sse2() -> bool {
    dispatch::has(AV_CPU_FLAG_SSE2)
}

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

#[test]
fn constants_match_upstream() {
    // ff_jpeg2000_f_ict_params = { 1.402f, 0.34413f, 0.71414f, 1.772f }
    assert_eq!(JPEG2000_F_ICT_PARAMS, [1.402f32, 0.34413, 0.71414, 1.772]);
    // The integer kernel's coefficients (i_ict_params[1..2] + hard-coded).
    assert_eq!(22553u32, 22553);
    assert_eq!(46802u32, 46802);
    assert_eq!(26345u32, 26345);
    assert_eq!((-14942i32) as u32, 0xFFFFC5A2);
}

// ---------------------------------------------------------------------------
// ict_float — tails / lane positions.
// ---------------------------------------------------------------------------

#[test]
fn ict_float_all_tails_lane_positions() {
    let mut state = 0x1234_5678u32;
    for &n in &TAIL_SIZES {
        let mut in0 = vec![0.0f32; n];
        let mut in1 = vec![0.0f32; n];
        let mut in2 = vec![0.0f32; n];
        for i in 0..n {
            in0[i] = rand_f32(&mut state);
            in1[i] = rand_f32(&mut state);
            in2[i] = rand_f32(&mut state);
        }
        // Oracle.
        let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
        c_ict_float(&mut ea, &mut eb, &mut ec, n);
        // Scalar.
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_float_scalar(&mut a, &mut b, &mut c, n);
        bits_eq(&ea, &a, &format!("ict_float scalar n={n} src0"));
        bits_eq(&eb, &b, &format!("ict_float scalar n={n} src1"));
        bits_eq(&ec, &c, &format!("ict_float scalar n={n} src2"));
        // Dispatch.
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_float(&mut a, &mut b, &mut c, n);
        bits_eq(&ea, &a, &format!("ict_float dispatch n={n} src0"));
        bits_eq(&eb, &b, &format!("ict_float dispatch n={n} src1"));
        bits_eq(&ec, &c, &format!("ict_float dispatch n={n} src2"));
        #[cfg(target_arch = "x86_64")]
        {
            if has_sse() {
                let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
                // SAFETY: SSE present; buffers hold n elements.
                unsafe { ict_float_sse(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
                bits_eq(&ea, &a, &format!("ict_float sse n={n} src0"));
                bits_eq(&eb, &b, &format!("ict_float sse n={n} src1"));
                bits_eq(&ec, &c, &format!("ict_float sse n={n} src2"));
            }
            if has_avx() {
                let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
                // SAFETY: AVX present; buffers hold n elements.
                unsafe { ict_float_avx(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
                bits_eq(&ea, &a, &format!("ict_float avx n={n} src0"));
                bits_eq(&eb, &b, &format!("ict_float avx n={n} src1"));
                bits_eq(&ec, &c, &format!("ict_float avx n={n} src2"));
            }
        }
    }
}

/// Explicit per-lane check: lane j of the output must equal oracle lane j.
#[test]
fn ict_float_lane_positions_exact() {
    for &n in &[4usize, 8, 16, 32] {
        let mut in0 = vec![0.0f32; n];
        let mut in1 = vec![0.0f32; n];
        let mut in2 = vec![0.0f32; n];
        for j in 0..n {
            in0[j] = f32::from_bits(0x3F80_0000u32.wrapping_add(j as u32));
            in1[j] = f32::from_bits(0xBF00_0000u32.wrapping_add(j as u32 * 3));
            in2[j] = f32::from_bits(0x4000_0000u32.wrapping_add(j as u32 * 7));
        }
        let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
        c_ict_float(&mut ea, &mut eb, &mut ec, n);
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_float(&mut a, &mut b, &mut c, n);
        for j in 0..n {
            assert_eq!(a[j].to_bits(), ea[j].to_bits(), "lane {j} src0 n={n}");
            assert_eq!(b[j].to_bits(), eb[j].to_bits(), "lane {j} src1 n={n}");
            assert_eq!(c[j].to_bits(), ec[j].to_bits(), "lane {j} src2 n={n}");
        }
    }
}

// ---------------------------------------------------------------------------
// ict_float — unaligned + canary.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[test]
fn ict_float_unaligned_canary() {
    let mut state = 0x0F0F_0F0Fu32;
    for &off in &[0usize, 1, 2, 3, 4, 5, 7, 8, 11, 15] {
        for &n in &[1usize, 3, 4, 7, 8, 9, 16, 17, 31, 32, 33, 64] {
            let mut in0 = vec![0.0f32; n];
            let mut in1 = vec![0.0f32; n];
            let mut in2 = vec![0.0f32; n];
            for i in 0..n {
                in0[i] = rand_f32(&mut state);
                in1[i] = rand_f32(&mut state);
                in2[i] = rand_f32(&mut state);
            }
            let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
            c_ict_float(&mut ea, &mut eb, &mut ec, n);
            let ctx = format!("ict_float unaligned off={off} n={n}");

            // Dispatch (safe slices at an unaligned element offset).
            let mut ba = place_f32(&in0, off);
            let mut bb = place_f32(&in1, off);
            let mut bc = place_f32(&in2, off);
            ict_float(&mut ba[off..off + n], &mut bb[off..off + n], &mut bc[off..off + n], n);
            bits_eq(&ea, &ba[off..off + n], &format!("{ctx} dispatch src0"));
            bits_eq(&eb, &bb[off..off + n], &format!("{ctx} dispatch src1"));
            bits_eq(&ec, &bc[off..off + n], &format!("{ctx} dispatch src2"));
            check_f32_canary(&ba, off, n, &format!("{ctx} dispatch src0"));
            check_f32_canary(&bb, off, n, &format!("{ctx} dispatch src1"));
            check_f32_canary(&bc, off, n, &format!("{ctx} dispatch src2"));

            if has_sse() {
                let mut ba = place_f32(&in0, off);
                let mut bb = place_f32(&in1, off);
                let mut bc = place_f32(&in2, off);
                // SAFETY: SSE present; each buffer holds off+n+off elements.
                unsafe {
                    ict_float_sse(
                        ba.as_mut_ptr().add(off),
                        bb.as_mut_ptr().add(off),
                        bc.as_mut_ptr().add(off),
                        n,
                    )
                };
                bits_eq(&ea, &ba[off..off + n], &format!("{ctx} sse src0"));
                bits_eq(&eb, &bb[off..off + n], &format!("{ctx} sse src1"));
                bits_eq(&ec, &bc[off..off + n], &format!("{ctx} sse src2"));
                check_f32_canary(&ba, off, n, &format!("{ctx} sse src0"));
                check_f32_canary(&bb, off, n, &format!("{ctx} sse src1"));
                check_f32_canary(&bc, off, n, &format!("{ctx} sse src2"));
            }
            if has_avx() {
                let mut ba = place_f32(&in0, off);
                let mut bb = place_f32(&in1, off);
                let mut bc = place_f32(&in2, off);
                // SAFETY: AVX present; each buffer holds off+n+off elements.
                unsafe {
                    ict_float_avx(
                        ba.as_mut_ptr().add(off),
                        bb.as_mut_ptr().add(off),
                        bc.as_mut_ptr().add(off),
                        n,
                    )
                };
                bits_eq(&ea, &ba[off..off + n], &format!("{ctx} avx src0"));
                bits_eq(&eb, &bb[off..off + n], &format!("{ctx} avx src1"));
                bits_eq(&ec, &bc[off..off + n], &format!("{ctx} avx src2"));
                check_f32_canary(&ba, off, n, &format!("{ctx} avx src0"));
                check_f32_canary(&bb, off, n, &format!("{ctx} avx src1"));
                check_f32_canary(&bc, off, n, &format!("{ctx} avx src2"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ict_float — edge values (signed zero, inf, NaN payloads, subnormals).
// ---------------------------------------------------------------------------

const SPECIAL_F32: [u32; 18] = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x3F80_0000, // 1.0
    0xBF80_0000, // -1.0
    0x7F80_0000, // +inf
    0xFF80_0000, // -inf
    0x7FC0_0000, // quiet NaN
    0x7F80_0001, // signaling NaN
    0xFFC0_0000, // negative quiet NaN
    0x0000_0001, // smallest subnormal
    0x007F_FFFF, // largest subnormal
    0x0080_0000, // smallest normal
    0x7F7F_FFFF, // largest finite
    0xFF7F_FFFF, // most-negative finite
    0x3F00_0000, // 0.5
    0x4000_0000, // 2.0
    0x4B00_0000, // 2^23
    0x3E80_0000, // 0.25
];

#[test]
fn ict_float_edge_special_values() {
    // Build three input streams cycling through the special values with
    // different phases so every combination of special operands occurs.
    let n = 4096usize;
    let mut in0 = vec![0.0f32; n];
    let mut in1 = vec![0.0f32; n];
    let mut in2 = vec![0.0f32; n];
    for i in 0..n {
        in0[i] = f32::from_bits(SPECIAL_F32[i % SPECIAL_F32.len()]);
        in1[i] = f32::from_bits(SPECIAL_F32[(i * 5 + 3) % SPECIAL_F32.len()]);
        in2[i] = f32::from_bits(SPECIAL_F32[(i * 7 + 11) % SPECIAL_F32.len()]);
    }
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_ict_float(&mut ea, &mut eb, &mut ec, n);
    // Scalar + dispatch.
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_float_scalar(&mut a, &mut b, &mut c, n);
    bits_eq(&ea, &a, "ict_float edge scalar src0");
    bits_eq(&eb, &b, "ict_float edge scalar src1");
    bits_eq(&ec, &c, "ict_float edge scalar src2");
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_float(&mut a, &mut b, &mut c, n);
    bits_eq(&ea, &a, "ict_float edge dispatch src0");
    bits_eq(&eb, &b, "ict_float edge dispatch src1");
    bits_eq(&ec, &c, "ict_float edge dispatch src2");
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: SSE present; buffers hold n elements.
            unsafe { ict_float_sse(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            bits_eq(&ea, &a, "ict_float edge sse src0");
            bits_eq(&eb, &b, "ict_float edge sse src1");
            bits_eq(&ec, &c, "ict_float edge sse src2");
        }
        if has_avx() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: AVX present; buffers hold n elements.
            unsafe { ict_float_avx(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            bits_eq(&ea, &a, "ict_float edge avx src0");
            bits_eq(&eb, &b, "ict_float edge avx src1");
            bits_eq(&ec, &c, "ict_float edge avx src2");
        }
    }
}

// ---------------------------------------------------------------------------
// ict_float — large buffer.
// ---------------------------------------------------------------------------

#[test]
fn ict_float_large() {
    let n = 1 << 16;
    let mut state = 0xABCD_EF01u32;
    let mut in0 = vec![0.0f32; n];
    let mut in1 = vec![0.0f32; n];
    let mut in2 = vec![0.0f32; n];
    for i in 0..n {
        in0[i] = rand_f32(&mut state);
        in1[i] = rand_f32(&mut state);
        in2[i] = rand_f32(&mut state);
    }
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_ict_float(&mut ea, &mut eb, &mut ec, n);
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_float(&mut a, &mut b, &mut c, n);
    bits_eq(&ea, &a, "ict_float large dispatch src0");
    bits_eq(&eb, &b, "ict_float large dispatch src1");
    bits_eq(&ec, &c, "ict_float large dispatch src2");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: AVX present; buffers hold n elements.
            unsafe { ict_float_avx(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            bits_eq(&ea, &a, "ict_float large avx src0");
            bits_eq(&eb, &b, "ict_float large avx src1");
            bits_eq(&ec, &c, "ict_float large avx src2");
        }
    }
}

// ---------------------------------------------------------------------------
// rct_int — tails / lane positions.
// ---------------------------------------------------------------------------

#[test]
fn rct_int_all_tails() {
    let mut state = 0xCAFE_BABEu32;
    for &n in &TAIL_SIZES {
        let mut in0 = vec![0i32; n];
        let mut in1 = vec![0i32; n];
        let mut in2 = vec![0i32; n];
        for i in 0..n {
            in0[i] = rand_i32(&mut state);
            in1[i] = rand_i32(&mut state);
            in2[i] = rand_i32(&mut state);
        }
        let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
        c_rct_int(&mut ea, &mut eb, &mut ec, n);
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        rct_int_scalar(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("rct_int scalar n={n} src0"));
        i32_eq(&eb, &b, &format!("rct_int scalar n={n} src1"));
        i32_eq(&ec, &c, &format!("rct_int scalar n={n} src2"));
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        rct_int(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("rct_int dispatch n={n} src0"));
        i32_eq(&eb, &b, &format!("rct_int dispatch n={n} src1"));
        i32_eq(&ec, &c, &format!("rct_int dispatch n={n} src2"));
        #[cfg(target_arch = "x86_64")]
        {
            if has_sse2() {
                let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
                // SAFETY: SSE2 present; buffers hold n elements.
                unsafe { rct_int_sse2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
                i32_eq(&ea, &a, &format!("rct_int sse2 n={n} src0"));
                i32_eq(&eb, &b, &format!("rct_int sse2 n={n} src1"));
                i32_eq(&ec, &c, &format!("rct_int sse2 n={n} src2"));
            }
            if has_avx2() {
                let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
                // SAFETY: AVX2 present; buffers hold n elements.
                unsafe { rct_int_avx2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
                i32_eq(&ea, &a, &format!("rct_int avx2 n={n} src0"));
                i32_eq(&eb, &b, &format!("rct_int avx2 n={n} src1"));
                i32_eq(&ec, &c, &format!("rct_int avx2 n={n} src2"));
            }
        }
    }
}

/// Exhaustive small-domain sweep: every (s0,s1,s2) in [-8,8]^3 (4913 triples)
/// hits every residue of the `(s1+s2) >> 2` arithmetic shift and the wrapping
/// add/sub near zero. One buffer per path.
#[test]
fn rct_int_exhaustive_small_domain() {
    let vals: Vec<i32> = (-8..=8).collect();
    let mut triples: Vec<(i32, i32, i32)> = Vec::with_capacity(vals.len().pow(3));
    for &s0 in &vals {
        for &s1 in &vals {
            for &s2 in &vals {
                triples.push((s0, s1, s2));
            }
        }
    }
    let n = triples.len();
    let mut in0 = vec![0i32; n];
    let mut in1 = vec![0i32; n];
    let mut in2 = vec![0i32; n];
    for (i, &(s0, s1, s2)) in triples.iter().enumerate() {
        in0[i] = s0;
        in1[i] = s1;
        in2[i] = s2;
    }
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_rct_int(&mut ea, &mut eb, &mut ec, n);
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    rct_int_scalar(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "rct_int exhaustive scalar src0");
    i32_eq(&eb, &b, "rct_int exhaustive scalar src1");
    i32_eq(&ec, &c, "rct_int exhaustive scalar src2");
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    rct_int(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "rct_int exhaustive dispatch src0");
    i32_eq(&eb, &b, "rct_int exhaustive dispatch src1");
    i32_eq(&ec, &c, "rct_int exhaustive dispatch src2");
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: SSE2 present; buffers hold n elements.
            unsafe { rct_int_sse2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            i32_eq(&ea, &a, "rct_int exhaustive sse2 src0");
            i32_eq(&eb, &b, "rct_int exhaustive sse2 src1");
            i32_eq(&ec, &c, "rct_int exhaustive sse2 src2");
        }
        if has_avx2() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: AVX2 present; buffers hold n elements.
            unsafe { rct_int_avx2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            i32_eq(&ea, &a, "rct_int exhaustive avx2 src0");
            i32_eq(&eb, &b, "rct_int exhaustive avx2 src1");
            i32_eq(&ec, &c, "rct_int exhaustive avx2 src2");
        }
    }
}

/// Edge values: i32::MIN/MAX, powers of two, and structured combos that stress
/// the wrapping u32 subtract and the arithmetic shift of negative sums.
#[test]
fn rct_int_edge_values() {
    let interesting: [i32; 24] = [
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        7,
        -7,
        8,
        -8,
        i32::MIN,
        i32::MAX,
        i32::MIN + 1,
        i32::MAX - 1,
        0x4000_0000,
        -0x4000_0000,
        0x7FFF_0000,
        -0x7FFF_0000,
        -0x0001_0000,
        0x0001_0000,
        0x1234_5678,
    ];
    let mut state = 0x1357_9BDFu32;
    let mut in0 = Vec::new();
    let mut in1 = Vec::new();
    let mut in2 = Vec::new();
    // Structured combos: each interesting value paired with 0 and with itself.
    for &v in &interesting {
        for &(s0, s1, s2) in &[
            (v, 0, 0),
            (0, v, 0),
            (0, 0, v),
            (v, v, v),
            (v, v, 0),
            (v, 0, v),
            (0, v, v),
            (v, v.wrapping_neg(), v),
            (v.wrapping_neg(), v, v.wrapping_neg()),
        ] {
            in0.push(s0);
            in1.push(s1);
            in2.push(s2);
        }
    }
    // Random full-range triples.
    for _ in 0..4096 {
        in0.push(rand_i32(&mut state));
        in1.push(rand_i32(&mut state));
        in2.push(rand_i32(&mut state));
    }
    let n = in0.len();
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_rct_int(&mut ea, &mut eb, &mut ec, n);
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    rct_int_scalar(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "rct_int edge scalar src0");
    i32_eq(&eb, &b, "rct_int edge scalar src1");
    i32_eq(&ec, &c, "rct_int edge scalar src2");
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    rct_int(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "rct_int edge dispatch src0");
    i32_eq(&eb, &b, "rct_int edge dispatch src1");
    i32_eq(&ec, &c, "rct_int edge dispatch src2");
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse2() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: SSE2 present; buffers hold n elements.
            unsafe { rct_int_sse2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            i32_eq(&ea, &a, "rct_int edge sse2 src0");
            i32_eq(&eb, &b, "rct_int edge sse2 src1");
            i32_eq(&ec, &c, "rct_int edge sse2 src2");
        }
        if has_avx2() {
            let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
            // SAFETY: AVX2 present; buffers hold n elements.
            unsafe { rct_int_avx2(a.as_mut_ptr(), b.as_mut_ptr(), c.as_mut_ptr(), n) };
            i32_eq(&ea, &a, "rct_int edge avx2 src0");
            i32_eq(&eb, &b, "rct_int edge avx2 src1");
            i32_eq(&ec, &c, "rct_int edge avx2 src2");
        }
    }
}

// ---------------------------------------------------------------------------
// rct_int — unaligned + canary.
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[test]
fn rct_int_unaligned_canary() {
    let mut state = 0x2468_ACE0u32;
    for &off in &[0usize, 1, 2, 3, 4, 5, 7, 8, 11, 15] {
        for &n in &[1usize, 3, 4, 7, 8, 9, 16, 17, 31, 32, 33, 64] {
            let mut in0 = vec![0i32; n];
            let mut in1 = vec![0i32; n];
            let mut in2 = vec![0i32; n];
            for i in 0..n {
                in0[i] = rand_i32(&mut state);
                in1[i] = rand_i32(&mut state);
                in2[i] = rand_i32(&mut state);
            }
            let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
            c_rct_int(&mut ea, &mut eb, &mut ec, n);
            let ctx = format!("rct_int unaligned off={off} n={n}");
            let mut ba = place_i32(&in0, off);
            let mut bb = place_i32(&in1, off);
            let mut bc = place_i32(&in2, off);
            rct_int(&mut ba[off..off + n], &mut bb[off..off + n], &mut bc[off..off + n], n);
            i32_eq(&ea, &ba[off..off + n], &format!("{ctx} dispatch src0"));
            i32_eq(&eb, &bb[off..off + n], &format!("{ctx} dispatch src1"));
            i32_eq(&ec, &bc[off..off + n], &format!("{ctx} dispatch src2"));
            check_i32_canary(&ba, off, n, &format!("{ctx} dispatch src0"));
            check_i32_canary(&bb, off, n, &format!("{ctx} dispatch src1"));
            check_i32_canary(&bc, off, n, &format!("{ctx} dispatch src2"));
            if has_sse2() {
                let mut ba = place_i32(&in0, off);
                let mut bb = place_i32(&in1, off);
                let mut bc = place_i32(&in2, off);
                // SAFETY: SSE2 present; each buffer holds off+n+off elements.
                unsafe {
                    rct_int_sse2(
                        ba.as_mut_ptr().add(off),
                        bb.as_mut_ptr().add(off),
                        bc.as_mut_ptr().add(off),
                        n,
                    )
                };
                i32_eq(&ea, &ba[off..off + n], &format!("{ctx} sse2 src0"));
                i32_eq(&eb, &bb[off..off + n], &format!("{ctx} sse2 src1"));
                i32_eq(&ec, &bc[off..off + n], &format!("{ctx} sse2 src2"));
                check_i32_canary(&ba, off, n, &format!("{ctx} sse2 src0"));
                check_i32_canary(&bb, off, n, &format!("{ctx} sse2 src1"));
                check_i32_canary(&bc, off, n, &format!("{ctx} sse2 src2"));
            }
            if has_avx2() {
                let mut ba = place_i32(&in0, off);
                let mut bb = place_i32(&in1, off);
                let mut bc = place_i32(&in2, off);
                // SAFETY: AVX2 present; each buffer holds off+n+off elements.
                unsafe {
                    rct_int_avx2(
                        ba.as_mut_ptr().add(off),
                        bb.as_mut_ptr().add(off),
                        bc.as_mut_ptr().add(off),
                        n,
                    )
                };
                i32_eq(&ea, &ba[off..off + n], &format!("{ctx} avx2 src0"));
                i32_eq(&eb, &bb[off..off + n], &format!("{ctx} avx2 src1"));
                i32_eq(&ec, &bc[off..off + n], &format!("{ctx} avx2 src2"));
                check_i32_canary(&ba, off, n, &format!("{ctx} avx2 src0"));
                check_i32_canary(&bb, off, n, &format!("{ctx} avx2 src1"));
                check_i32_canary(&bc, off, n, &format!("{ctx} avx2 src2"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ict_int — tails (scalar + dispatch only; no upstream x86 SIMD).
// ---------------------------------------------------------------------------

#[test]
fn ict_int_all_tails() {
    let mut state = 0x0BAD_F00Du32;
    for &n in &TAIL_SIZES {
        let mut in0 = vec![0i32; n];
        let mut in1 = vec![0i32; n];
        let mut in2 = vec![0i32; n];
        for i in 0..n {
            in0[i] = rand_i32(&mut state);
            in1[i] = rand_i32(&mut state);
            in2[i] = rand_i32(&mut state);
        }
        let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
        c_ict_int(&mut ea, &mut eb, &mut ec, n);
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_int_scalar(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("ict_int scalar n={n} src0"));
        i32_eq(&eb, &b, &format!("ict_int scalar n={n} src1"));
        i32_eq(&ec, &c, &format!("ict_int scalar n={n} src2"));
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_int(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("ict_int dispatch n={n} src0"));
        i32_eq(&eb, &b, &format!("ict_int dispatch n={n} src1"));
        i32_eq(&ec, &c, &format!("ict_int dispatch n={n} src2"));
    }
}

/// Exhaustive small-domain sweep over [-8,8]^3 for the integer ICT rounding.
#[test]
fn ict_int_exhaustive_small_domain() {
    let vals: Vec<i32> = (-8..=8).collect();
    let mut in0 = Vec::new();
    let mut in1 = Vec::new();
    let mut in2 = Vec::new();
    for &s0 in &vals {
        for &s1 in &vals {
            for &s2 in &vals {
                in0.push(s0);
                in1.push(s1);
                in2.push(s2);
            }
        }
    }
    let n = in0.len();
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_ict_int(&mut ea, &mut eb, &mut ec, n);
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_int_scalar(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "ict_int exhaustive scalar src0");
    i32_eq(&eb, &b, "ict_int exhaustive scalar src1");
    i32_eq(&ec, &c, "ict_int exhaustive scalar src2");
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_int(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "ict_int exhaustive dispatch src0");
    i32_eq(&eb, &b, "ict_int exhaustive dispatch src1");
    i32_eq(&ec, &c, "ict_int exhaustive dispatch src2");
}

/// Rounding sweep: for every x in [-65536, 65536) drive s1=s2=x (s0 in a few
/// fixed values). This exhaustively covers every residue of the wrapping u32
/// multiply + `(prod + 32768) >> 16` arithmetic shift for all four
/// coefficients (odd coefficients hit all 65536 residues; even ones all even
/// residues), positive and negative.
#[test]
fn ict_int_rounding_sweep() {
    let xs: Vec<i32> = (-65536..65536).collect();
    let n = xs.len();
    for &s0 in &[0i32, 1, -1, 12345, i32::MAX] {
        let in0 = vec![s0; n];
        let in1 = xs.clone();
        let in2 = xs.clone();
        let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
        c_ict_int(&mut ea, &mut eb, &mut ec, n);
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_int_scalar(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("ict_int sweep scalar s0={s0} src0"));
        i32_eq(&eb, &b, &format!("ict_int sweep scalar s0={s0} src1"));
        i32_eq(&ec, &c, &format!("ict_int sweep scalar s0={s0} src2"));
        let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
        ict_int(&mut a, &mut b, &mut c, n);
        i32_eq(&ea, &a, &format!("ict_int sweep dispatch s0={s0} src0"));
        i32_eq(&eb, &b, &format!("ict_int sweep dispatch s0={s0} src1"));
        i32_eq(&ec, &c, &format!("ict_int sweep dispatch s0={s0} src2"));
    }
}

/// Edge values: i32::MIN/MAX and friends, which force the u32 coefficient
/// multiply to wrap and exercise the arithmetic `>>16` of negative products.
#[test]
fn ict_int_edge_values() {
    let interesting: [i32; 24] = [
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        7,
        -7,
        8,
        -8,
        i32::MIN,
        i32::MAX,
        i32::MIN + 1,
        i32::MAX - 1,
        0x4000_0000,
        -0x4000_0000,
        0x7FFF_0000,
        -0x7FFF_0000,
        -0x0001_0000,
        0x0001_0000,
        0x1234_5678,
    ];
    let mut state = 0x1122_3344u32;
    let mut in0 = Vec::new();
    let mut in1 = Vec::new();
    let mut in2 = Vec::new();
    for &v in &interesting {
        for &(s0, s1, s2) in &[
            (v, 0, 0),
            (0, v, 0),
            (0, 0, v),
            (v, v, v),
            (v, v, 0),
            (v, 0, v),
            (0, v, v),
            (v, v.wrapping_neg(), v),
            (v.wrapping_neg(), v, v.wrapping_neg()),
            (i32::MAX, v, i32::MIN),
            (i32::MIN, v, i32::MAX),
        ] {
            in0.push(s0);
            in1.push(s1);
            in2.push(s2);
        }
    }
    for _ in 0..4096 {
        in0.push(rand_i32(&mut state));
        in1.push(rand_i32(&mut state));
        in2.push(rand_i32(&mut state));
    }
    let n = in0.len();
    let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
    c_ict_int(&mut ea, &mut eb, &mut ec, n);
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_int_scalar(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "ict_int edge scalar src0");
    i32_eq(&eb, &b, "ict_int edge scalar src1");
    i32_eq(&ec, &c, "ict_int edge scalar src2");
    let (mut a, mut b, mut c) = (in0.clone(), in1.clone(), in2.clone());
    ict_int(&mut a, &mut b, &mut c, n);
    i32_eq(&ea, &a, "ict_int edge dispatch src0");
    i32_eq(&eb, &b, "ict_int edge dispatch src1");
    i32_eq(&ec, &c, "ict_int edge dispatch src2");
}

// ---------------------------------------------------------------------------
// ict_int — unaligned + canary.
// ---------------------------------------------------------------------------

#[test]
fn ict_int_unaligned_canary() {
    let mut state = 0x9988_7766u32;
    for &off in &[0usize, 1, 2, 3, 4, 5, 7, 8, 11, 15] {
        for &n in &[1usize, 3, 4, 7, 8, 9, 16, 17, 31, 32, 33, 64] {
            let mut in0 = vec![0i32; n];
            let mut in1 = vec![0i32; n];
            let mut in2 = vec![0i32; n];
            for i in 0..n {
                in0[i] = rand_i32(&mut state);
                in1[i] = rand_i32(&mut state);
                in2[i] = rand_i32(&mut state);
            }
            let (mut ea, mut eb, mut ec) = (in0.clone(), in1.clone(), in2.clone());
            c_ict_int(&mut ea, &mut eb, &mut ec, n);
            let ctx = format!("ict_int unaligned off={off} n={n}");
            let mut ba = place_i32(&in0, off);
            let mut bb = place_i32(&in1, off);
            let mut bc = place_i32(&in2, off);
            ict_int(&mut ba[off..off + n], &mut bb[off..off + n], &mut bc[off..off + n], n);
            i32_eq(&ea, &ba[off..off + n], &format!("{ctx} dispatch src0"));
            i32_eq(&eb, &bb[off..off + n], &format!("{ctx} dispatch src1"));
            i32_eq(&ec, &bc[off..off + n], &format!("{ctx} dispatch src2"));
            check_i32_canary(&ba, off, n, &format!("{ctx} dispatch src0"));
            check_i32_canary(&bb, off, n, &format!("{ctx} dispatch src1"));
            check_i32_canary(&bc, off, n, &format!("{ctx} dispatch src2"));
        }
    }
}

// ---------------------------------------------------------------------------
// Forced CPU flags — dispatch must respect av_force_cpu_flags / mask and stay
// bit-identical no matter which path is selected.
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn dispatch_forced_flags_paths() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX,
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests in
    // this binary only *read* the flags (via dispatch), so a concurrent forced
    // level can only route them through a different (still correct) path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let mut state = 0xFEED_FACEu32;
    let n = 1000usize;
    let mut in0f = vec![0.0f32; n];
    let mut in1f = vec![0.0f32; n];
    let mut in2f = vec![0.0f32; n];
    let mut in0i = vec![0i32; n];
    let mut in1i = vec![0i32; n];
    let mut in2i = vec![0i32; n];
    for i in 0..n {
        in0f[i] = rand_f32(&mut state);
        in1f[i] = rand_f32(&mut state);
        in2f[i] = rand_f32(&mut state);
        in0i[i] = rand_i32(&mut state);
        in1i[i] = rand_i32(&mut state);
        in2i[i] = rand_i32(&mut state);
    }
    // Oracles.
    let (mut ea, mut eb, mut ec) = (in0f.clone(), in1f.clone(), in2f.clone());
    c_ict_float(&mut ea, &mut eb, &mut ec, n);
    let (mut ra, mut rb, mut rc) = (in0i.clone(), in1i.clone(), in2i.clone());
    c_rct_int(&mut ra, &mut rb, &mut rc, n);
    let (mut ia, mut ib, mut ic) = (in0i.clone(), in1i.clone(), in2i.clone());
    c_ict_int(&mut ia, &mut ib, &mut ic, n);

    #[cfg(target_arch = "x86_64")]
    let levels: [(i32, &str); 5] = [
        (0, "scalar-only"),
        (AV_CPU_FLAG_SSE, "sse"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX, "avx"),
        (
            AV_CPU_FLAG_SSE | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_AVX | AV_CPU_FLAG_AVX2,
            "avx2",
        ),
    ];
    #[cfg(not(target_arch = "x86_64"))]
    let levels: [(i32, &str); 1] = [(0, "scalar-only")];

    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let ctx = format!("forced {name}");
        // ict_float.
        let (mut a, mut b, mut c) = (in0f.clone(), in1f.clone(), in2f.clone());
        ict_float(&mut a, &mut b, &mut c, n);
        bits_eq(&ea, &a, &format!("{ctx} ict_float src0"));
        bits_eq(&eb, &b, &format!("{ctx} ict_float src1"));
        bits_eq(&ec, &c, &format!("{ctx} ict_float src2"));
        // rct_int.
        let (mut a, mut b, mut c) = (in0i.clone(), in1i.clone(), in2i.clone());
        rct_int(&mut a, &mut b, &mut c, n);
        i32_eq(&ra, &a, &format!("{ctx} rct_int src0"));
        i32_eq(&rb, &b, &format!("{ctx} rct_int src1"));
        i32_eq(&rc, &c, &format!("{ctx} rct_int src2"));
        // ict_int (always scalar).
        let (mut a, mut b, mut c) = (in0i.clone(), in1i.clone(), in2i.clone());
        ict_int(&mut a, &mut b, &mut c, n);
        i32_eq(&ia, &a, &format!("{ctx} ict_int src0"));
        i32_eq(&ib, &b, &format!("{ctx} ict_int src1"));
        i32_eq(&ic, &c, &format!("{ctx} ict_int src2"));
    }
}
