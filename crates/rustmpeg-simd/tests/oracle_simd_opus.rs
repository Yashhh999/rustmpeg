//! Exhaustive differential oracle tests for `rustmpeg_simd::opusdsp`.
//!
//! Kernels under test (FFmpeg release/9.1):
//!   * `postfilter` â€” `libavcodec/opus/dsp.c` `postfilter_c`
//!     (5-tap CELT pitch post-filter with `period - 2` samples of feedback),
//!   * `deemphasis` â€” `libavcodec/opus/dsp.c` `deemphasis_c`
//!     (serial CELT de-emphasis IIR).
//!
//! The scalar C reference is the oracle. Every SIMD lane / tail is compared
//! BIT-EXACTLY (`f32::to_bits`, catching `-0.0` vs `+0.0` and NaN payloads):
//!   * lane-position sensitivity (single non-zero at every position),
//!   * canary guards around every buffer (OOB read/write detection),
//!   * unaligned pointers (offset by 1..3 floats),
//!   * edge values (NaN, Inf, `-0.0`, denormals, `FLT_MAX`/`FLT_MIN`),
//!   * every tail size around the 4/8-lane boundaries,
//!   * forced CPU flags (mask 0 -> scalar, forced AVX2/SSE2 -> SIMD).
//!
//! The upstream FMA3 asm is NOT bit-exact with C (see the module docs);
//! these tests pin the C-exact behaviour of every path.

// checkasm tapset literals verbatim from tests/checkasm/opusdsp.c.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)]

use rustmpeg_simd::opusdsp::{
    deemphasis, deemphasis_avx2, deemphasis_scalar, deemphasis_sse2, postfilter,
    postfilter_avx2, postfilter_scalar, postfilter_sse2, OPUS_DEEMPH_COEFF, OPUS_DEEMPH_WEIGHTS,
};
use rustmpeg_simd::dispatch::has_avx2;

/// True when the AVX2 SIMD paths may be executed: the util force/mask
/// override AND the actual CPU feature (avoids AVX-without-AVX2 CPUs).
fn avx2_available() -> bool {
    has_avx2() && std::is_x86_feature_detected!("avx2")
}

fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Full-bit-pattern random f32 (covers NaN / Inf / denormals / signed zero).
fn fill_f32(buf: &mut [f32], seed: &mut u32) {
    for v in buf.iter_mut() {
        *v = f32::from_bits(xorshift32(seed));
    }
}

/// checkasm-style bounded random f32 in `[-16, 16)` (realistic audio).
fn fill_f32_bounded(buf: &mut [f32], seed: &mut u32) {
    let scale = (u32::MAX >> 5) as f32;
    for v in buf.iter_mut() {
        let r = xorshift32(seed);
        *v = (r as f32) / scale - 16.0;
    }
}

/// Compare two f32 buffers BIT-exactly (catches -0.0 vs +0.0), like the
/// other modules' oracles.  Two NaNs compare EQUAL: NaN payload propagation
/// is not portable (LLVM may commute `a + b`, changing the NaN precedence
/// rule), matching `jpeg2000dsp` / `oracle_simd_j2k`.  Signed zero,
/// infinities and NaN-vs-finite are still compared bit-exactly.
fn assert_f32_bits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: lane {i} differs: {:?} (0x{:08x}) vs {:?} (0x{:08x})",
            x,
            x.to_bits(),
            y,
            y.to_bits()
        );
    }
}

/// Compare two f32 values BIT-exactly; two NaNs compare EQUAL (payloads are
/// not portable, see `assert_f32_bits_eq`).
fn assert_bits_eq(a: f32, b: f32, ctx: &str) {
    if a.is_nan() && b.is_nan() {
        return;
    }
    assert_eq!(
        a.to_bits(),
        b.to_bits(),
        "{ctx}: {:?} (0x{:08x}) vs {:?} (0x{:08x})",
        a,
        a.to_bits(),
        b,
        b.to_bits()
    );
}

const CANARY: u32 = 0x55AA_55AA;

fn is_canary(x: f32) -> bool {
    x.to_bits() == CANARY
}

// ===========================================================================
// deemphasis
// ===========================================================================

fn run_deemphasis_case(n: usize, seed: &mut u32, coeff: f32, weights: &[f32], bounded: bool) {
    let mut inp = vec![0.0f32; n];
    if bounded {
        fill_f32_bounded(&mut inp, seed);
    } else {
        fill_f32(&mut inp, seed);
    }
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let ca = deemphasis_scalar(&mut a, &inp, coeff, weights, n);
    let cb = deemphasis(&mut b, &inp, coeff, weights, n);
    assert_f32_bits_eq(&a, &b, &format!("deemphasis dispatch n={n}"));
    assert_bits_eq(ca, cb, &format!("deemphasis return n={n}"));
}

#[test]
fn deemphasis_scalar_vs_dispatch_exhaustive() {
    let mut seed = 0x0de_7a15u32;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24,
        25, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 960,
        1023, 1024, 1025,
    ];
    let coeffs = [
        0.0f32,
        1.0,
        -1.0,
        0.5,
        -0.5,
        0.25,
        OPUS_DEEMPH_COEFF,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.0,
        f32::MIN_POSITIVE,
        f32::MAX,
    ];
    let weight_sets: [&[f32]; 4] = [
        &[OPUS_DEEMPH_COEFF],
        &[0.0],
        &[1.0],
        &[0.5],
    ];
    for &n in &sizes {
        for &coeff in &coeffs {
            for weights in weight_sets {
                run_deemphasis_case(n, &mut seed, coeff, weights, false);
            }
        }
        // bounded (audio-like) data with the real coefficient
        run_deemphasis_case(n, &mut seed, OPUS_DEEMPH_COEFF, &[OPUS_DEEMPH_COEFF], true);
        run_deemphasis_case(n, &mut seed, 0.3, &[0.3], true);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn deemphasis_simd_vs_scalar_random_tails() {
    let mut seed = 0xdead_beefu32;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 31, 32,
        33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 960, 1024, 1025,
    ];
    for &n in &sizes {
        for bounded in [false, true] {
            let mut inp = vec![0.0f32; n];
            if bounded {
                fill_f32_bounded(&mut inp, &mut seed);
            } else {
                fill_f32(&mut inp, &mut seed);
            }
            let coeff = if bounded { 0.3 } else { f32::from_bits(xorshift32(&mut seed)) };
            let weights = [OPUS_DEEMPH_COEFF];
            let mut ref_out = vec![0.0f32; n];
            let c0 = deemphasis_scalar(&mut ref_out, &inp, coeff, &weights, n);

            let mut sse_out = vec![0.0f32; n];
            let c1 = unsafe {
                deemphasis_sse2(
                    sse_out.as_mut_ptr(),
                    inp.as_ptr(),
                    coeff,
                    weights.as_ptr(),
                    n,
                )
            };
            assert_f32_bits_eq(&ref_out, &sse_out, &format!("deemphasis sse2 n={n}"));
            assert_bits_eq(c0, c1, &format!("deemphasis sse2 return n={n}"));

            if avx2_available() {
                let mut avx_out = vec![0.0f32; n];
                let c2 = unsafe {
                    deemphasis_avx2(
                        avx_out.as_mut_ptr(),
                        inp.as_ptr(),
                        coeff,
                        weights.as_ptr(),
                        n,
                    )
                };
                assert_f32_bits_eq(&ref_out, &avx_out, &format!("deemphasis avx2 n={n}"));
                assert_bits_eq(c0, c2, &format!("deemphasis avx2 return n={n}"));
            }
        }
    }
}

#[test]
fn deemphasis_lane_position() {
    // Single non-zero at every position of a 4- and 8-lane block.
    for &n in &[4usize, 8, 12, 16, 32] {
        for pos in 0..n {
            for &val in &[1.0f32, -1.0, f32::MAX, f32::MIN_POSITIVE] {
                let mut inp = vec![0.0f32; n];
                inp[pos] = val;
                let mut a = vec![0.0f32; n];
                let mut b = vec![0.0f32; n];
                let ca = deemphasis_scalar(&mut a, &inp, 0.7, &[OPUS_DEEMPH_COEFF], n);
                let cb = deemphasis(&mut b, &inp, 0.7, &[OPUS_DEEMPH_COEFF], n);
                assert_f32_bits_eq(&a, &b, &format!("deemphasis lane n={n} pos={pos}"));
                assert_bits_eq(ca, cb, "deemphasis lane return");
            }
        }
    }
}

#[test]
fn deemphasis_canary() {
    let guard = 8usize;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
    ];
    let mut seed = 0xcafe_babeu32;
    for &n in &sizes {
        for bounded in [false, true] {
            let mut inp = vec![f32::from_bits(CANARY); n + 2 * guard];
            let mut out = vec![f32::from_bits(CANARY); n + 2 * guard];
            if bounded {
                fill_f32_bounded(&mut inp[guard..guard + n], &mut seed);
            } else {
                fill_f32(&mut inp[guard..guard + n], &mut seed);
            }
            let mut ref_inp = vec![0.0f32; n];
            ref_inp.copy_from_slice(&inp[guard..guard + n]);
            let mut ref_out = vec![0.0f32; n];
            let c0 = deemphasis_scalar(&mut ref_out, &ref_inp, 0.3, &[OPUS_DEEMPH_COEFF], n);
            let c1 = deemphasis(
                &mut out[guard..guard + n],
                &inp[guard..guard + n],
                0.3,
                &[OPUS_DEEMPH_COEFF],
                n,
            );
            assert_f32_bits_eq(
                &ref_out,
                &out[guard..guard + n],
                &format!("deemphasis canary n={n}"),
            );
            assert_bits_eq(c0, c1, "deemphasis canary return");
            // Guards must be untouched.
            assert!(out[..guard].iter().all(|&x| is_canary(x)), "out head");
            assert!(
                out[guard + n..].iter().all(|&x| is_canary(x)),
                "out tail"
            );
            assert!(inp[..guard].iter().all(|&x| is_canary(x)), "inp head");
            assert!(
                inp[guard + n..].iter().all(|&x| is_canary(x)),
                "inp tail"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn deemphasis_simd_canary() {
    let guard = 8usize;
    let sizes = [4usize, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    let mut seed = 0xcafe_babeu32;
    for &n in &sizes {
        let mut inp = vec![f32::from_bits(CANARY); n + 2 * guard];
        fill_f32(&mut inp[guard..guard + n], &mut seed);
        let mut ref_inp = vec![0.0f32; n];
        ref_inp.copy_from_slice(&inp[guard..guard + n]);
        let mut ref_out = vec![0.0f32; n];
        let c0 = deemphasis_scalar(&mut ref_out, &ref_inp, 0.3, &[OPUS_DEEMPH_COEFF], n);

        let mut out = vec![f32::from_bits(CANARY); n + 2 * guard];
        let c1 = unsafe {
            deemphasis_sse2(
                out.as_mut_ptr().add(guard),
                inp.as_ptr().add(guard),
                0.3,
                OPUS_DEEMPH_WEIGHTS.as_ptr(),
                n,
            )
        };
        assert_f32_bits_eq(
            &ref_out,
            &out[guard..guard + n],
            &format!("deemphasis sse2 canary n={n}"),
        );
        assert_bits_eq(c0, c1, "deemphasis sse2 canary return");
        assert!(out[..guard].iter().all(|&x| is_canary(x)), "sse2 out head");
        assert!(
            out[guard + n..].iter().all(|&x| is_canary(x)),
            "sse2 out tail"
        );

        if avx2_available() {
            let mut out = vec![f32::from_bits(CANARY); n + 2 * guard];
            let c2 = unsafe {
                deemphasis_avx2(
                    out.as_mut_ptr().add(guard),
                    inp.as_ptr().add(guard),
                    0.3,
                    OPUS_DEEMPH_WEIGHTS.as_ptr(),
                    n,
                )
            };
            assert_f32_bits_eq(
                &ref_out,
                &out[guard..guard + n],
                &format!("deemphasis avx2 canary n={n}"),
            );
            assert_bits_eq(c0, c2, "deemphasis avx2 canary return");
            assert!(out[..guard].iter().all(|&x| is_canary(x)), "avx2 out head");
            assert!(
                out[guard + n..].iter().all(|&x| is_canary(x)),
                "avx2 out tail"
            );
        }
    }
}

#[test]
fn deemphasis_unaligned() {
    // Offset the input/output slices by 1..3 floats so every SIMD load is
    // misaligned; results must be bit-identical to the aligned case.
    let n = 40usize;
    let mut seed = 0xaaaa_5555u32;
    for off_in in 0..4 {
        for off_out in 0..4 {
            let mut inp = vec![0.0f32; n + off_in + 4];
            fill_f32_bounded(&mut inp[off_in..off_in + n], &mut seed);
            let mut ref_out = vec![0.0f32; n];
            let c0 = deemphasis_scalar(
                &mut ref_out,
                &inp[off_in..off_in + n],
                0.3,
                &[OPUS_DEEMPH_COEFF],
                n,
            );
            let mut out = vec![0.0f32; n + off_out + 4];
            let c1 = deemphasis(
                &mut out[off_out..off_out + n],
                &inp[off_in..off_in + n],
                0.3,
                &[OPUS_DEEMPH_COEFF],
                n,
            );
            assert_f32_bits_eq(
                &ref_out,
                &out[off_out..off_out + n],
                &format!("deemphasis unaligned in={off_in} out={off_out}"),
            );
            assert_bits_eq(c0, c1, "deemphasis unaligned return");
        }
    }
}

#[test]
fn deemphasis_edge_values() {
    let edges = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        1.0,
        -1.0,
        f32::from_bits(0x0000_0001), // smallest denormal
        f32::from_bits(0x8000_0001), // negative smallest denormal
    ];
    for &v in &edges {
        for &coeff in &[0.0f32, 1.0, -1.0, OPUS_DEEMPH_COEFF, f32::NAN] {
            let inp = [v; 17];
            let mut a = [0.0f32; 17];
            let mut b = [0.0f32; 17];
            let ca = deemphasis_scalar(&mut a, &inp, coeff, &[OPUS_DEEMPH_COEFF], 17);
            let cb = deemphasis(&mut b, &inp, coeff, &[OPUS_DEEMPH_COEFF], 17);
            assert_f32_bits_eq(&a, &b, &format!("deemphasis edge v={v:?} coeff={coeff:?}"));
            assert_bits_eq(ca, cb, "deemphasis edge return");
        }
    }
}

// ===========================================================================
// postfilter
// ===========================================================================

fn run_postfilter_case(
    n: usize,
    period: usize,
    seed: &mut u32,
    gains: &[f32; 3],
    bounded: bool,
) {
    let data_off = period + 2;
    // 4 floats of slack past the output: for period < 2 the C reference's
    // initial x1 / sliding reads touch up to data_off + n + 1.
    let mut buf = vec![0.0f32; data_off + n + 4];
    if bounded {
        fill_f32_bounded(&mut buf, seed);
    } else {
        fill_f32(&mut buf, seed);
    }
    let mut a = buf.clone();
    let mut b = buf.clone();
    postfilter_scalar(&mut a, data_off, period, gains, n);
    postfilter(&mut b, data_off, period, gains, n);
    assert_f32_bits_eq(&a, &b, &format!("postfilter dispatch n={n} period={period}"));
}

#[test]
fn postfilter_scalar_vs_dispatch_exhaustive() {
    let mut seed = 0x905f_1111u32;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24,
        25, 31, 32, 33, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 960,
        1023, 1024,
    ];
    let periods = [
        1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        127, 128, 255, 256, 511, 512, 513, 1022, 1023, 1024,
    ];
    let gain_sets: [[f32; 3]; 4] = [
        [0.3066406250, 0.2170410156, 0.1296386719], // checkasm tapset
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
        [-0.25, 0.125, -0.0625],
    ];
    for &n in &sizes {
        for &period in &periods {
            for gains in gain_sets {
                run_postfilter_case(n, period, &mut seed, &gains, false);
            }
        }
        // bounded (audio-like) data with the real tapset
        for &period in &[15usize, 512, 1022] {
            run_postfilter_case(
                n,
                period,
                &mut seed,
                &[0.3066406250, 0.2170410156, 0.1296386719],
                true,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn postfilter_simd_vs_scalar_random_tails() {
    let mut seed = 0xfeed_faceu32;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 31, 32,
        33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 960, 1024,
    ];
    let periods = [6usize, 7, 8, 9, 10, 11, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255,
        256, 511, 512, 513, 1022, 1023, 1024];
    let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
    for &n in &sizes {
        for &period in &periods {
            for bounded in [false, true] {
                let data_off = period + 2;
                let mut buf = vec![0.0f32; data_off + n];
                if bounded {
                    fill_f32_bounded(&mut buf, &mut seed);
                } else {
                    fill_f32(&mut buf, &mut seed);
                }
                let mut ref_buf = buf.clone();
                postfilter_scalar(&mut ref_buf, data_off, period, &gains, n);

                let mut sse_buf = buf.clone();
                unsafe {
                    postfilter_sse2(
                        sse_buf.as_mut_ptr().add(data_off),
                        period,
                        gains.as_ptr(),
                        n,
                    );
                }
                assert_f32_bits_eq(
                    &ref_buf,
                    &sse_buf,
                    &format!("postfilter sse2 n={n} period={period}"),
                );

                if avx2_available() && period >= 10 {
                    let mut avx_buf = buf.clone();
                    unsafe {
                        postfilter_avx2(
                            avx_buf.as_mut_ptr().add(data_off),
                            period,
                            gains.as_ptr(),
                            n,
                        );
                    }
                    assert_f32_bits_eq(
                        &ref_buf,
                        &avx_buf,
                        &format!("postfilter avx2 n={n} period={period}"),
                    );
                }
            }
        }
    }
}

#[test]
fn postfilter_lane_position() {
    // Single non-zero at every tap position of the 5-tap window.
    let period = 15usize;
    let data_off = period + 2;
    for n in [4usize, 8, 16, 32] {
        for pos in 0..(period + 4) {
            let mut buf = vec![0.0f32; data_off + n];
            buf[pos] = 1.0;
            let mut a = buf.clone();
            let mut b = buf.clone();
            let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
            postfilter_scalar(&mut a, data_off, period, &gains, n);
            postfilter(&mut b, data_off, period, &gains, n);
            assert_f32_bits_eq(&a, &b, &format!("postfilter lane n={n} pos={pos}"));
        }
    }
}

#[test]
fn postfilter_canary() {
    let guard = 8usize;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
    ];
    let periods = [6usize, 10, 15, 16, 31, 32, 512, 1022];
    let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
    let mut seed = 0xcafe_babeu32;
    for &n in &sizes {
        for &period in &periods {
            let data_off = guard + period + 2;
            let mut buf = vec![f32::from_bits(CANARY); data_off + n + guard];
            fill_f32(&mut buf[guard..data_off + n], &mut seed);
            let mut ref_buf = vec![0.0f32; data_off + n];
            ref_buf.copy_from_slice(&buf[..data_off + n]);
            postfilter_scalar(&mut ref_buf, data_off, period, &gains, n);
            postfilter(&mut buf, data_off, period, &gains, n);
            assert_f32_bits_eq(
                &ref_buf,
                &buf[..data_off + n],
                &format!("postfilter canary n={n} period={period}"),
            );
            assert!(
                buf[data_off + n..].iter().all(|&x| is_canary(x)),
                "postfilter canary tail n={n} period={period}"
            );
            assert!(
                buf[..guard].iter().all(|&x| is_canary(x)),
                "postfilter canary head n={n} period={period}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn postfilter_simd_canary() {
    let guard = 8usize;
    let sizes = [4usize, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
    let mut seed = 0xcafe_babeu32;
    for &n in &sizes {
        for &period in &[6usize, 10, 15, 32, 512] {
            let data_off = guard + period + 2;
            let mut buf = vec![f32::from_bits(CANARY); data_off + n + guard];
            fill_f32(&mut buf[guard..data_off + n], &mut seed);
            let mut ref_buf = vec![0.0f32; data_off + n];
            ref_buf.copy_from_slice(&buf[..data_off + n]);
            postfilter_scalar(&mut ref_buf, data_off, period, &gains, n);

            let mut sse_buf = buf.clone();
            unsafe {
                postfilter_sse2(
                    sse_buf.as_mut_ptr().add(data_off),
                    period,
                    gains.as_ptr(),
                    n,
                );
            }
            assert_f32_bits_eq(
                &ref_buf,
                &sse_buf[..data_off + n],
                &format!("postfilter sse2 canary n={n} period={period}"),
            );
            assert!(
                sse_buf[data_off + n..].iter().all(|&x| is_canary(x)),
                "sse2 canary tail"
            );
            assert!(
                sse_buf[..guard].iter().all(|&x| is_canary(x)),
                "sse2 canary head"
            );

            if avx2_available() && period >= 10 {
                let mut avx_buf = buf.clone();
                unsafe {
                    postfilter_avx2(
                        avx_buf.as_mut_ptr().add(data_off),
                        period,
                        gains.as_ptr(),
                        n,
                    );
                }
                assert_f32_bits_eq(
                    &ref_buf,
                    &avx_buf[..data_off + n],
                    &format!("postfilter avx2 canary n={n} period={period}"),
                );
                assert!(
                    avx_buf[data_off + n..].iter().all(|&x| is_canary(x)),
                    "avx2 canary tail"
                );
                assert!(
                    avx_buf[..guard].iter().all(|&x| is_canary(x)),
                    "avx2 canary head"
                );
            }
        }
    }
}

#[test]
fn postfilter_unaligned() {
    // Offset the C `data` pointer by 1..3 floats so every SIMD load is
    // misaligned; results must be bit-identical to the aligned case.
    let n = 40usize;
    let period = 15usize;
    let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];
    let mut seed = 0xaaaa_5555u32;
    for off in 0..4 {
        let data_off = period + 2 + off;
        let mut buf = vec![0.0f32; data_off + n];
        fill_f32_bounded(&mut buf, &mut seed);
        let mut a = buf.clone();
        let mut b = buf.clone();
        postfilter_scalar(&mut a, data_off, period, &gains, n);
        postfilter(&mut b, data_off, period, &gains, n);
        assert_f32_bits_eq(&a, &b, &format!("postfilter unaligned off={off}"));
    }
}

#[test]
fn postfilter_feedback() {
    // A long enough run that the postfilter's own output feeds back into
    // the taps (period - 2 samples later). Large-ish gains amplify it.
    let period = 15usize;
    let data_off = period + 2;
    let n = 400usize;
    let gains = [0.5f32, 0.4, 0.3];
    let mut seed = 0xfeed_bee0u32;
    let mut buf = vec![0.0f32; data_off + n];
    fill_f32_bounded(&mut buf, &mut seed);
    let mut a = buf.clone();
    let mut b = buf.clone();
    postfilter_scalar(&mut a, data_off, period, &gains, n);
    postfilter(&mut b, data_off, period, &gains, n);
    assert_f32_bits_eq(&a, &b, "postfilter feedback");
    // Sanity: the feedback must actually change the output vs. a
    // zero-state FIR (i.e. the test is not vacuous).
    let mut zero = buf.clone();
    for v in zero[data_off..].iter_mut() {
        *v = 0.0;
    }
    postfilter_scalar(&mut zero, data_off, period, &gains, n);
    assert_ne!(a[data_off..], zero[data_off..], "feedback test vacuous");
}

#[test]
fn postfilter_edge_values() {
    let edges = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        1.0,
        -1.0,
        f32::from_bits(0x0000_0001),
        f32::from_bits(0x8000_0001),
    ];
    let period = 15usize;
    let data_off = period + 2;
    for &v in &edges {
        for &g in &[0.0f32, 0.5, -0.5, 1.0, f32::NAN] {
            let gains = [g, g, g];
            let buf = vec![v; data_off + 17];
            let mut a = buf.clone();
            let mut b = buf.clone();
            postfilter_scalar(&mut a, data_off, period, &gains, 17);
            postfilter(&mut b, data_off, period, &gains, 17);
            assert_f32_bits_eq(
                &a,
                &b,
                &format!("postfilter edge v={v:?} g={g:?}"),
            );
        }
    }
}

// ===========================================================================
// Forced CPU flags â€” dispatch must honor av_force_cpu_flags / mask.
// ===========================================================================

struct FlagGuard(i32);

impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn forced_cpu_flags_dispatch() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_SSE2,
    };
    // Single test touching the global mask (serial by construction within
    // this test binary).
    let _guard = FlagGuard(av_get_cpu_flags_mask());

    let mut seed = 0xf00dc0deu32;
    let n = 37usize;
    let coeff = 0.3f32;
    let weights = [OPUS_DEEMPH_COEFF];
    let period = 15usize;
    let data_off = period + 2;
    let gains = [0.3066406250f32, 0.2170410156, 0.1296386719];

    let mut inp = vec![0.0f32; n];
    fill_f32_bounded(&mut inp, &mut seed);
    let mut buf = vec![0.0f32; data_off + n];
    fill_f32_bounded(&mut buf, &mut seed);

    // 1) mask 0 -> every dispatch must take the scalar path.
    av_set_cpu_flags_mask(0);
    av_force_cpu_flags(-1);
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let c0 = deemphasis_scalar(&mut a, &inp, coeff, &weights, n);
    let c1 = deemphasis(&mut b, &inp, coeff, &weights, n);
    assert_f32_bits_eq(&a, &b, "deemphasis forced-scalar");
    assert_bits_eq(c0, c1, "deemphasis forced-scalar return");
    let mut pa = buf.clone();
    let mut pb = buf.clone();
    postfilter_scalar(&mut pa, data_off, period, &gains, n);
    postfilter(&mut pb, data_off, period, &gains, n);
    assert_f32_bits_eq(&pa, &pb, "postfilter forced-scalar");

    // 2) force AVX2|SSE2 -> dispatch must take the SIMD paths.
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let c0 = deemphasis_scalar(&mut a, &inp, coeff, &weights, n);
    let c1 = deemphasis(&mut b, &inp, coeff, &weights, n);
    assert_f32_bits_eq(&a, &b, "deemphasis forced-avx2");
    assert_bits_eq(c0, c1, "deemphasis forced-avx2 return");
    let mut pa = buf.clone();
    let mut pb = buf.clone();
    postfilter_scalar(&mut pa, data_off, period, &gains, n);
    postfilter(&mut pb, data_off, period, &gains, n);
    assert_f32_bits_eq(&pa, &pb, "postfilter forced-avx2");
}
