//! Exhaustive differential oracle tests for `rustmpeg_simd::vorbisdsp`.
//!
//! Kernel under test (`FFmpeg` release/9.1):
//!   * `vorbis_inverse_coupling` — `libavcodec/vorbisdsp.c`
//!     `vorbis_inverse_coupling_c` (Vorbis square-polar inverse coupling),
//!     ported from `libavcodec/x86/vorbisdsp.asm` (SSE, Loren Merritt).
//!
//! The scalar C reference is the oracle. Every SIMD lane / tail is compared
//! BIT-EXACTLY (`f32::to_bits`, catching `-0.0` vs `+0.0` and NaN payloads):
//!   * lane-position sensitivity (single non-zero at every position),
//!   * canary guards around every buffer (OOB read/write detection),
//!   * unaligned pointers (offset by 1..3 floats),
//!   * edge values (NaN, Inf, `-0.0`, denormals, `FLT_MAX`/`FLT_MIN`),
//!   * every tail size around the 4/8-lane boundaries,
//!   * realistic Vorbis block sizes (vlen = blocksize/2, 32..=4096),
//!   * forced CPU flags (mask 0 -> scalar, forced AVX2/SSE2 -> SIMD).
//!
//! `mag == ang` (aliasing) is out of contract and untested: the upstream
//! asm stores both arrays unconditionally (checkasm declares `restrict`),
//! and the aliased answer is unspecified even for this port because the
//! scalar tail keeps the C reference's aliasing-safe semantics while the
//! vector paths do not.  See the module docs.
//!
//! # The signed-zero trap (pinned by these tests)
//!
//! The upstream SSE asm is NOT bit-exact with the C reference: in the two
//! `angi <= 0` branches the C reference copies `ang[i] = magi` while the
//! asm computes `ang = m + 0`.  They differ exactly when `magi` is `-0.0`
//! (asm gives `+0.0`).  The port follows the C reference bit-exactly; the
//! `minus_zero_trap` and `asm_formulation_divergence` tests pin both sides
//! of that statement.  checkasm's `float_near_abs_eps` cannot see it
//! (`-0.0 == +0.0`).
//!
//! NaN payload propagation is not portable (LLVM may commute `a + b`), so
//! two NaNs compare EQUAL; signed zero, infinities and NaN-vs-finite are
//! still compared bit-exactly.  Matches `opusdsp` / `oracle_simd_j2k`.

// checkasm-style seeds / float literals keep their upstream spelling.
#![allow(clippy::unreadable_literal, clippy::excessive_precision)]
#![allow(clippy::cast_precision_loss)] // u32 -> f32 random generators (opusdsp oracle)
#![allow(clippy::needless_range_loop)] // lane-index assertions are the point
#![allow(clippy::verbose_bit_mask)] // `x & 3 == 0` reads clearer than trailing_zeros
#![allow(clippy::neg_cmp_op_on_partial_ord)] // `!(a > 0.0)` is the C else-branch (NaN-inclusive)

use rustmpeg_simd::dispatch::has_avx2;
use rustmpeg_simd::vorbisdsp::{
    vorbis_inverse_coupling, vorbis_inverse_coupling_avx2, vorbis_inverse_coupling_scalar,
    vorbis_inverse_coupling_sse,
};

/// True when the AVX2 SIMD path may be executed: the util force/mask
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

/// Realistic square-polar coupling data: magnitudes in `[0, 16)` and
/// angles in `[-pi/2, pi/2)` (Vorbis magnitudes are non-negative).
fn fill_coupling(mag: &mut [f32], ang: &mut [f32], seed: &mut u32) {
    let scale = (u32::MAX >> 5) as f32;
    for (m, a) in mag.iter_mut().zip(ang.iter_mut()) {
        *m = (xorshift32(seed) as f32) / scale * 16.0;
        *a = ((xorshift32(seed) as f32) / scale - 0.5) * std::f32::consts::PI;
    }
}

/// Compare two f32 buffers BIT-exactly (catches -0.0 vs +0.0); two
/// NaNs compare EQUAL (NaN payloads are not portable, see the module
/// docs).  Signed zero, infinities and NaN-vs-finite are still compared
/// bit-exactly.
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

const CANARY: u32 = 0x55AA_55AA;

fn is_canary(x: f32) -> bool {
    x.to_bits() == CANARY
}

// Sizes probed: every tail around the 4/8-lane boundaries, powers of two
// (Vorbis vlen), and a few odd/realistic sizes.
const SIZES: [usize; 55] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 31, 32,
    33, 47, 48, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 511, 512, 513, 960, 1000, 1023,
    1024, 1025, 2048, 4095, 4096, 4097, 8192, 8191, 8193, 10000,
];

/// Realistic Vorbis vlen values: blocksize/2 for blocksize in
/// {64, 128, 256, 512, 1024, 2048, 4096, 8192} (always a multiple of 4).
const VORBIS_VLEN: [usize; 8] = [32, 64, 128, 256, 512, 1024, 2048, 4096];

fn run_case(n: usize, seed: &mut u32, mode: u8) {
    // mode: 0 = full bit patterns, 1 = bounded audio, 2 = realistic coupling
    let mut m1 = vec![0.0f32; n];
    let mut a1 = vec![0.0f32; n];
    match mode {
        0 => {
            fill_f32(&mut m1, seed);
            fill_f32(&mut a1, seed);
        }
        1 => {
            fill_f32_bounded(&mut m1, seed);
            fill_f32_bounded(&mut a1, seed);
        }
        _ => fill_coupling(&mut m1, &mut a1, seed),
    }
    let mut m2 = m1.clone();
    let mut a2 = a1.clone();
    vorbis_inverse_coupling_scalar(&mut m1, &mut a1, n);
    vorbis_inverse_coupling(&mut m2, &mut a2, n);
    assert_f32_bits_eq(
        &m1,
        &m2,
        &format!("dispatch mag n={n} mode={mode}"),
    );
    assert_f32_bits_eq(
        &a1,
        &a2,
        &format!("dispatch ang n={n} mode={mode}"),
    );
}

#[test]
fn scalar_vs_dispatch_exhaustive() {
    let mut seed = 0x0b15_c0deu32;
    for &n in &SIZES {
        for mode in 0..3u8 {
            run_case(n, &mut seed, mode);
        }
    }
    // A second seed over the same matrix (different NaN/sign-zero draws).
    let mut seed = 0xdead_beefu32;
    for &n in &SIZES {
        for mode in 0..3u8 {
            run_case(n, &mut seed, mode);
        }
    }
}

#[test]
fn vorbis_block_sizes() {
    // The real caller (libavcodec/vorbisdec.c apply_coupling) passes
    // vlen = blocksize/2 with blocksize a power of two in 64..=8192, so
    // vlen is a multiple of 4 and the buffers are 16-byte aligned.
    let mut seed = 0xf00d_b10cu32;
    for &vlen in &VORBIS_VLEN {
        for _ in 0..4 {
            let mut m1 = vec![0.0f32; vlen];
            let mut a1 = vec![0.0f32; vlen];
            fill_coupling(&mut m1, &mut a1, &mut seed);
            let mut m2 = m1.clone();
            let mut a2 = a1.clone();
            vorbis_inverse_coupling_scalar(&mut m1, &mut a1, vlen);
            vorbis_inverse_coupling(&mut m2, &mut a2, vlen);
            assert_f32_bits_eq(&m1, &m2, &format!("vorbis vlen={vlen} mag"));
            assert_f32_bits_eq(&a1, &a2, &format!("vorbis vlen={vlen} ang"));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn simd_vs_scalar_random_tails() {
    let mut seed = 0xfeed_faceu32;
    for &n in &SIZES {
        for mode in 0..3u8 {
            let mut m0 = vec![0.0f32; n];
            let mut a0 = vec![0.0f32; n];
            match mode {
                0 => {
                    fill_f32(&mut m0, &mut seed);
                    fill_f32(&mut a0, &mut seed);
                }
                1 => {
                    fill_f32_bounded(&mut m0, &mut seed);
                    fill_f32_bounded(&mut a0, &mut seed);
                }
                _ => fill_coupling(&mut m0, &mut a0, &mut seed),
            }
            let mut rm = m0.clone();
            let mut ra = a0.clone();
            vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);

            let mut sm = m0.clone();
            let mut sa = a0.clone();
            // SAFETY: SSE2 is architectural on x86_64; buffers hold n
            // elements; unaligned loads/stores only.
            unsafe {
                vorbis_inverse_coupling_sse(sm.as_mut_ptr(), sa.as_mut_ptr(), n);
            }
            assert_f32_bits_eq(&rm, &sm, &format!("sse mag n={n} mode={mode}"));
            assert_f32_bits_eq(&ra, &sa, &format!("sse ang n={n} mode={mode}"));

            if avx2_available() {
                let mut am = m0.clone();
                let mut aa = a0.clone();
                // SAFETY: AVX2 verified by avx2_available(); same buffer
                // contract as the SSE call.
                unsafe {
                    vorbis_inverse_coupling_avx2(am.as_mut_ptr(), aa.as_mut_ptr(), n);
                }
                assert_f32_bits_eq(&rm, &am, &format!("avx2 mag n={n} mode={mode}"));
                assert_f32_bits_eq(&ra, &aa, &format!("avx2 ang n={n} mode={mode}"));
            }
        }
    }
}

#[test]
fn lane_position() {
    // Single non-zero at every position of 4/8/16/32-lane blocks.
    for &n in &[4usize, 8, 12, 16, 32] {
        for pos in 0..n {
            for &val in &[1.0f32, -1.0, f32::MAX, f32::MIN_POSITIVE, -0.0, f32::NAN] {
                let mut m1 = vec![0.0f32; n];
                let mut a1 = vec![0.0f32; n];
                m1[pos] = val;
                a1[pos] = val;
                let mut m2 = m1.clone();
                let mut a2 = a1.clone();
                vorbis_inverse_coupling_scalar(&mut m1, &mut a1, n);
                vorbis_inverse_coupling(&mut m2, &mut a2, n);
                assert_f32_bits_eq(
                    &m1,
                    &m2,
                    &format!("lane mag n={n} pos={pos} val={val:?}"),
                );
                assert_f32_bits_eq(
                    &a1,
                    &a2,
                    &format!("lane ang n={n} pos={pos} val={val:?}"),
                );
            }
        }
    }
}

#[test]
fn canary() {
    let guard = 8usize;
    let mut seed = 0xcafe_babeu32;
    for &n in &SIZES {
        for mode in 0..3u8 {
            let mut mag = vec![f32::from_bits(CANARY); n + 2 * guard];
            let mut ang = vec![f32::from_bits(CANARY); n + 2 * guard];
            match mode {
                0 => {
                    fill_f32(&mut mag[guard..guard + n], &mut seed);
                    fill_f32(&mut ang[guard..guard + n], &mut seed);
                }
                1 => {
                    fill_f32_bounded(&mut mag[guard..guard + n], &mut seed);
                    fill_f32_bounded(&mut ang[guard..guard + n], &mut seed);
                }
                _ => fill_coupling(
                    &mut mag[guard..guard + n],
                    &mut ang[guard..guard + n],
                    &mut seed,
                ),
            }
            let mut rm = vec![0.0f32; n];
            let mut ra = vec![0.0f32; n];
            rm.copy_from_slice(&mag[guard..guard + n]);
            ra.copy_from_slice(&ang[guard..guard + n]);
            vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
            vorbis_inverse_coupling(
                &mut mag[guard..guard + n],
                &mut ang[guard..guard + n],
                n,
            );
            assert_f32_bits_eq(
                &rm,
                &mag[guard..guard + n],
                &format!("canary mag n={n} mode={mode}"),
            );
            assert_f32_bits_eq(
                &ra,
                &ang[guard..guard + n],
                &format!("canary ang n={n} mode={mode}"),
            );
            assert!(
                mag[..guard].iter().all(|&x| is_canary(x)),
                "canary mag head n={n} mode={mode}"
            );
            assert!(
                mag[guard + n..].iter().all(|&x| is_canary(x)),
                "canary mag tail n={n} mode={mode}"
            );
            assert!(
                ang[..guard].iter().all(|&x| is_canary(x)),
                "canary ang head n={n} mode={mode}"
            );
            assert!(
                ang[guard + n..].iter().all(|&x| is_canary(x)),
                "canary ang tail n={n} mode={mode}"
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn simd_canary() {
    let guard = 8usize;
    let sizes = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255,
        256, 257, 511, 512, 513,
    ];
    let mut seed = 0xcafe_babeu32;
    for &n in &sizes {
        for mode in 0..2u8 {
            let mut mag = vec![f32::from_bits(CANARY); n + 2 * guard];
            let mut ang = vec![f32::from_bits(CANARY); n + 2 * guard];
            if mode == 0 {
                fill_f32(&mut mag[guard..guard + n], &mut seed);
                fill_f32(&mut ang[guard..guard + n], &mut seed);
            } else {
                fill_coupling(
                    &mut mag[guard..guard + n],
                    &mut ang[guard..guard + n],
                    &mut seed,
                );
            }
            let mut rm = vec![0.0f32; n];
            let mut ra = vec![0.0f32; n];
            rm.copy_from_slice(&mag[guard..guard + n]);
            ra.copy_from_slice(&ang[guard..guard + n]);
            vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);

            let mut sm = mag.clone();
            let mut sa = ang.clone();
            // SAFETY: SSE2 architectural; buffers hold n + 2*guard
            // elements; the kernel touches only [guard, guard+n).
            unsafe {
                vorbis_inverse_coupling_sse(
                    sm.as_mut_ptr().add(guard),
                    sa.as_mut_ptr().add(guard),
                    n,
                );
            }
            assert_f32_bits_eq(
                &rm,
                &sm[guard..guard + n],
                &format!("sse canary mag n={n} mode={mode}"),
            );
            assert_f32_bits_eq(
                &ra,
                &sa[guard..guard + n],
                &format!("sse canary ang n={n} mode={mode}"),
            );
            assert!(sm[..guard].iter().all(|&x| is_canary(x)), "sse mag head");
            assert!(
                sm[guard + n..].iter().all(|&x| is_canary(x)),
                "sse mag tail"
            );
            assert!(sa[..guard].iter().all(|&x| is_canary(x)), "sse ang head");
            assert!(
                sa[guard + n..].iter().all(|&x| is_canary(x)),
                "sse ang tail"
            );

            if avx2_available() {
                let mut am = mag.clone();
                let mut aa = ang.clone();
                // SAFETY: AVX2 verified by avx2_available(); same contract.
                unsafe {
                    vorbis_inverse_coupling_avx2(
                        am.as_mut_ptr().add(guard),
                        aa.as_mut_ptr().add(guard),
                        n,
                    );
                }
                assert_f32_bits_eq(
                    &rm,
                    &am[guard..guard + n],
                    &format!("avx2 canary mag n={n} mode={mode}"),
                );
                assert_f32_bits_eq(
                    &ra,
                    &aa[guard..guard + n],
                    &format!("avx2 canary ang n={n} mode={mode}"),
                );
                assert!(am[..guard].iter().all(|&x| is_canary(x)), "avx2 mag head");
                assert!(
                    am[guard + n..].iter().all(|&x| is_canary(x)),
                    "avx2 mag tail"
                );
                assert!(aa[..guard].iter().all(|&x| is_canary(x)), "avx2 ang head");
                assert!(
                    aa[guard + n..].iter().all(|&x| is_canary(x)),
                    "avx2 ang tail"
                );
            }
        }
    }
}

#[test]
fn unaligned() {
    // Offset mag/ang by 0..3 floats so every SIMD load is misaligned;
    // results must be bit-identical to the aligned case.
    let n = 40usize;
    let mut seed = 0xaaaa_5555u32;
    for off_m in 0..4 {
        for off_a in 0..4 {
            let mut mag = vec![0.0f32; n + off_m + 4];
            let mut ang = vec![0.0f32; n + off_a + 4];
            fill_coupling(&mut mag[off_m..off_m + n], &mut ang[off_a..off_a + n], &mut seed);
            let mut rm = vec![0.0f32; n];
            let mut ra = vec![0.0f32; n];
            rm.copy_from_slice(&mag[off_m..off_m + n]);
            ra.copy_from_slice(&ang[off_a..off_a + n]);
            vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
            vorbis_inverse_coupling(
                &mut mag[off_m..off_m + n],
                &mut ang[off_a..off_a + n],
                n,
            );
            assert_f32_bits_eq(
                &rm,
                &mag[off_m..off_m + n],
                &format!("unaligned mag in={off_m} out={off_a}"),
            );
            assert_f32_bits_eq(
                &ra,
                &ang[off_a..off_a + n],
                &format!("unaligned ang in={off_m} out={off_a}"),
            );
        }
    }
}

#[test]
fn edge_values() {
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
        f32::from_bits(0x7f80_0001), // signaling NaN
        f32::from_bits(0xff80_0001), // negative signaling NaN
    ];
    for &v in &edges {
        for &w in &edges {
            // Uniform buffers (mag = v, ang = w) exercise every sign
            // combination of the two comparisons at once.
            let n = 17usize;
            let m1 = vec![v; n];
            let a1 = vec![w; n];
            let mut m2 = m1.clone();
            let mut a2 = a1.clone();
            let mut rm = m1.clone();
            let mut ra = a1.clone();
            vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
            vorbis_inverse_coupling(&mut m2, &mut a2, n);
            assert_f32_bits_eq(
                &rm,
                &m2,
                &format!("edge mag v={v:?} w={w:?}"),
            );
            assert_f32_bits_eq(
                &ra,
                &a2,
                &format!("edge ang v={v:?} w={w:?}"),
            );
        }
    }
}

#[test]
fn minus_zero_trap() {
    // The C reference copies ang = mag = -0.0 in the ang <= 0 branches.
    // Every path (scalar, dispatch, SSE, AVX2) must preserve the -0.0 bit
    // pattern; the upstream asm would produce +0.0 here.
    // Non-positive angles only (a positive angle takes the ang = mag+ang
    // branch, see the positive case below).
    let angs = [
        0.0f32,
        -0.0,
        -1.0,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::MIN_POSITIVE,
    ];
    for &a in &angs {
        let n = 17usize;
        let m1 = vec![-0.0f32; n];
        let a1 = vec![a; n];
        let mut m2 = m1.clone();
        let mut a2 = a1.clone();
        let mut rm = m1.clone();
        let mut ra = a1.clone();
        vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
        vorbis_inverse_coupling(&mut m2, &mut a2, n);
        assert_f32_bits_eq(&rm, &m2, &format!("minus_zero mag a={a:?}"));
        assert_f32_bits_eq(&ra, &a2, &format!("minus_zero ang a={a:?}"));
        // The copy must be the -0.0 bit pattern, not +0.0.
        for i in 0..n {
            assert_eq!(
                a2[i].to_bits(),
                (-0.0f32).to_bits(),
                "dispatch ang lane {i} must stay -0.0 (a = {a:?})"
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            let mut sm = m1.clone();
            let mut sa = a1.clone();
            // SAFETY: SSE2 architectural; buffers hold n elements.
            unsafe {
                vorbis_inverse_coupling_sse(sm.as_mut_ptr(), sa.as_mut_ptr(), n);
            }
            assert_f32_bits_eq(&rm, &sm, &format!("sse minus_zero mag a={a:?}"));
            assert_f32_bits_eq(&ra, &sa, &format!("sse minus_zero ang a={a:?}"));
            for i in 0..n {
                assert_eq!(
                    sa[i].to_bits(),
                    (-0.0f32).to_bits(),
                    "sse ang lane {i} must stay -0.0 (a = {a:?})"
                );
            }
            if avx2_available() {
                let mut am = m1.clone();
                let mut aa = a1.clone();
                // SAFETY: AVX2 verified by avx2_available().
                unsafe {
                    vorbis_inverse_coupling_avx2(am.as_mut_ptr(), aa.as_mut_ptr(), n);
                }
                assert_f32_bits_eq(&rm, &am, &format!("avx2 minus_zero mag a={a:?}"));
                assert_f32_bits_eq(&ra, &aa, &format!("avx2 minus_zero ang a={a:?}"));
                for i in 0..n {
                    assert_eq!(
                        aa[i].to_bits(),
                        (-0.0f32).to_bits(),
                        "avx2 ang lane {i} must stay -0.0 (a = {a:?})"
                    );
                }
            }
        }
    }
    // Positive angle: the C reference takes the ang = mag + ang branch
    // (-0.0 + 1.0 = 1.0) and does NOT write mag (it stays -0.0).
    {
        let n = 17usize;
        let m1 = vec![-0.0f32; n];
        let a1 = vec![1.0f32; n];
        let mut m2 = m1.clone();
        let mut a2 = a1.clone();
        let mut rm = m1.clone();
        let mut ra = a1.clone();
        vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
        vorbis_inverse_coupling(&mut m2, &mut a2, n);
        assert_f32_bits_eq(&rm, &m2, "minus_zero positive mag");
        assert_f32_bits_eq(&ra, &a2, "minus_zero positive ang");
        for i in 0..n {
            assert_eq!(a2[i].to_bits(), 1.0f32.to_bits());
            assert_eq!(m2[i].to_bits(), (-0.0f32).to_bits());
        }
    }
}

#[test]
fn asm_formulation_divergence() {
    // Documents the upstream asm's divergence from C (see the module
    // docs): a scalar transcription of the asm's andps/andnps/xorps/
    // addps/subps sequence matches the C reference EXCEPT when the
    // original mag lane is -0.0 and the original ang lane is not > 0.
    // The ported SIMD kernels never diverge (pinned by minus_zero_trap).
    fn asm_formulation(mag: &mut [f32], ang: &mut [f32], blocksize: usize) {
        for i in 0..blocksize {
            let m = mag[i];
            let a = ang[i];
            let sign = if m > 0.0 {
                f32::from_bits(0x8000_0000)
            } else {
                0.0
            };
            let t = f32::from_bits(a.to_bits() ^ sign.to_bits());
            let agt0 = a > 0.0;
            ang[i] = m + if agt0 { t } else { 0.0 };
            mag[i] = m - if agt0 { 0.0 } else { t };
        }
    }
    let mut seed = 0x1234_abcd_u32;
    let mut divergences = 0usize;
    for _ in 0..256 {
        let n = 1 + (xorshift32(&mut seed) as usize % 65);
        let mut m0 = vec![0.0f32; n];
        let mut a0 = vec![0.0f32; n];
        fill_f32(&mut m0, &mut seed);
        fill_f32(&mut a0, &mut seed);
        for i in 0..n {
            if xorshift32(&mut seed) & 1 == 0 {
                m0[i] = -0.0;
            }
            if xorshift32(&mut seed) & 3 == 0 {
                a0[i] = [0.0, -0.0, -1.0, f32::NAN][(xorshift32(&mut seed) & 3) as usize];
            }
        }
        let mut m1 = m0.clone();
        let mut a1 = a0.clone();
        let mut m2 = m0.clone();
        let mut a2 = a0.clone();
        vorbis_inverse_coupling_scalar(&mut m1, &mut a1, n);
        asm_formulation(&mut m2, &mut a2, n);
        for i in 0..n {
            let mag_eq = (m1[i].is_nan() && m2[i].is_nan())
                || m1[i].to_bits() == m2[i].to_bits();
            let ang_eq = (a1[i].is_nan() && a2[i].is_nan())
                || a1[i].to_bits() == a2[i].to_bits();
            let diverges = !mag_eq || !ang_eq;
            let expected = m0[i].to_bits() == 0x8000_0000 && !(a0[i] > 0.0);
            assert_eq!(
                diverges, expected,
                "n={n} i={i} m={:?} a={:?}: c=({:?},{:?}) asm=({:?},{:?})",
                m0[i], a0[i], m1[i], a1[i], m2[i], a2[i]
            );
            if diverges {
                divergences += 1;
                assert!(mag_eq, "only ang may diverge");
            }
        }
    }
    assert!(
        divergences > 0,
        "the signed-zero divergence must actually be exercised"
    );
}

// `mag == ang` (aliasing) is deliberately NOT tested: it is out of
// contract (the upstream asm stores both arrays unconditionally and
// checkasm declares `restrict`), and the aliased answer is unspecified
// even for this port because the scalar tail keeps the C reference's
// aliasing-safe semantics while the vector paths do not.  See the
// module docs.  Distinct buffers — the only supported use — are
// exhaustively covered above.

#[test]
fn known_answer() {
    // Hand-computed, independent transcription of the C loop.
    let orig_mag = [1.0f32, -2.0, 3.0, -4.0, 0.0, -0.0, 5.0, -6.0, 0.25, -0.25];
    let orig_ang = [0.5f32, 0.25, -0.25, -0.5, 1.0, 1.0, -1.0, -1.0, -0.5, 0.5];
    let n = orig_mag.len();
    let mut rm = orig_mag;
    let mut ra = orig_ang;
    vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
    let mut exp_mag = orig_mag;
    let mut exp_ang = orig_ang;
    for i in 0..n {
        // The C reference reads BOTH lanes into locals before writing
        // either (`float angi = ang[i], magi = mag[i];`).
        let magi = exp_mag[i];
        let angi = exp_ang[i];
        let (m, a) = if magi > 0.0 {
            if angi > 0.0 {
                (magi, magi - angi)
            } else {
                (magi + angi, magi)
            }
        } else if angi > 0.0 {
            (magi, magi + angi)
        } else {
            (magi - angi, magi)
        };
        exp_mag[i] = m;
        exp_ang[i] = a;
    }
    assert_f32_bits_eq(&rm, &exp_mag, "known answer mag");
    assert_f32_bits_eq(&ra, &exp_ang, "known answer ang");
    let mut dm = orig_mag;
    let mut da = orig_ang;
    vorbis_inverse_coupling(&mut dm, &mut da, n);
    assert_f32_bits_eq(&exp_mag, &dm, "known answer dispatch mag");
    assert_f32_bits_eq(&exp_ang, &da, "known answer dispatch ang");
}

#[test]
fn zero_len() {
    let mut mag = [1.0f32; 8];
    let mut ang = [2.0f32; 8];
    let (m0, a0) = (mag, ang);
    vorbis_inverse_coupling_scalar(&mut mag, &mut ang, 0);
    assert_eq!(mag, m0);
    assert_eq!(ang, a0);
    let mut mag = [1.0f32; 8];
    let mut ang = [2.0f32; 8];
    vorbis_inverse_coupling(&mut mag, &mut ang, 0);
    assert_eq!(mag, m0);
    assert_eq!(ang, a0);
}

// ===========================================================================
// Forced CPU flags — dispatch must honor av_force_cpu_flags / mask.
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
    // Single test touching the global mask (this file is a separate test
    // binary, so it cannot race the lib tests — see the dnxhdenc note).
    let _guard = FlagGuard(av_get_cpu_flags_mask());

    let mut seed = 0xf00dc0deu32;
    let n = 37usize;
    let mut mag = vec![0.0f32; n];
    let mut ang = vec![0.0f32; n];
    fill_f32(&mut mag, &mut seed);
    fill_f32(&mut ang, &mut seed);

    // 1) mask 0 -> every dispatch must take the scalar path.
    av_set_cpu_flags_mask(0);
    av_force_cpu_flags(-1);
    let mut rm = mag.clone();
    let mut ra = ang.clone();
    let mut dm = mag.clone();
    let mut da = ang.clone();
    vorbis_inverse_coupling_scalar(&mut rm, &mut ra, n);
    vorbis_inverse_coupling(&mut dm, &mut da, n);
    assert_f32_bits_eq(&rm, &dm, "forced-scalar mag");
    assert_f32_bits_eq(&ra, &da, "forced-scalar ang");

    // 2) force AVX2|SSE2 -> dispatch must take a SIMD path (AVX2 when the
    // CPU really has it, SSE2 otherwise; both are bit-exact with C).
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
    let mut dm = mag.clone();
    let mut da = ang.clone();
    vorbis_inverse_coupling(&mut dm, &mut da, n);
    assert_f32_bits_eq(&rm, &dm, "forced-simd mag");
    assert_f32_bits_eq(&ra, &da, "forced-simd ang");

    // 3) force SSE2 only -> the SSE path (AVX2 gated off by the flags).
    av_set_cpu_flags_mask(i32::MAX);
    av_force_cpu_flags(AV_CPU_FLAG_SSE2);
    let mut dm = mag.clone();
    let mut da = ang.clone();
    vorbis_inverse_coupling(&mut dm, &mut da, n);
    assert_f32_bits_eq(&rm, &dm, "forced-sse2 mag");
    assert_f32_bits_eq(&ra, &da, "forced-sse2 ang");
}
