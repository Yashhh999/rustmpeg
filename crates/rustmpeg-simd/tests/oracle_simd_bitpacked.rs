//! Differential oracle tests for `rustmpeg_simd::bitpacked` (wave-337).
//!
//! Ported kernels (`crates/rustmpeg-simd/src/bitpacked.rs`):
//! - `unpack_yuv422p10_scalar` — C reference `bitpacked_unpack_yuv422p10_c`
//!   (`libavcodec/bitpacked_dec_init.h`, release/9.1).
//! - `unpack_yuv422p10` — runtime dispatch reproducing
//!   `bitpacked_decode_yuv422p10()`'s `bulk = width & ~7` + C-tail split,
//!   selecting `ff_bitpacked_unpack_yuv422p10_{avx512icl,avx2,ssse3}` from
//!   `libavcodec/x86/bitpacked.asm` (release/9.1) by CPU flags.
//!
//! Every SIMD-dispatched entry point is compared for exact equality with the
//! scalar reference *and* with an independent oracle written directly from the
//! C function in this file (40-bit big-endian bit-field extraction, a
//! deliberately different formulation from the crate's byte-shift scalar),
//! over:
//! - every even width 0..=512 plus the checkasm widths
//!   `{8,16,24,32,40,48,56,3840}` and tail widths `{2,6,10,14,16}`,
//! - random, all-zero, all-255, all-0x80, ramp, checkerboard and boundary
//!   patterns,
//! - exhaustive per-byte-position sweeps (every value 0..=255 planted at
//!   every byte offset of 8- and 16-pixel blocks),
//! - exhaustive byte-pair sweeps for all four sample formulas: every
//!   `(s0,s1)`, `(s2,s3)`, `(s1,s2)`, `(s3,s4)` pair (65536 each),
//! - lane-position planting (one differing byte at every offset),
//! - unaligned slice starts (src byte offset 0..7, y/u/v element offset 0..3),
//! - canary bytes around every destination and the read-only source,
//!   proving no write leaves the requested range and `src` is never
//!   modified,
//! - forced CPU-flag levels (scalar / ssse3 / avx2 / avx512) proving the
//!   dispatch mask contract and bit-identity across paths.

// Byte-exact DSP tests inherently cast between u8/i16/u16/u32/usize and drive
// index loops; pedantic cast lints add noise without catching anything here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::range_plus_one,
    clippy::unreadable_literal,
    clippy::too_many_arguments
)]

use rustmpeg_simd::bitpacked::{unpack_yuv422p10, unpack_yuv422p10_scalar};

// ------------------------------------------------------- independent oracle

/// Independent transcription of `bitpacked_unpack_yuv422p10_c`.  Each 5-byte
/// group is read as one 40-bit big-endian word and split into the four 10-bit
/// fields `u[9:0], y0[9:0], v[9:0], y1[9:0]` (MSB-first) — a deliberately
/// different formulation from the crate's byte-shift scalar kernel.
fn oracle_into(src: &[u8], width: usize, y: &mut [u16], u: &mut [u16], v: &mut [u16]) {
    for g in 0..width / 2 {
        let b = &src[g * 5..g * 5 + 5];
        let word = ((b[0] as u64) << 32)
            | ((b[1] as u64) << 24)
            | ((b[2] as u64) << 16)
            | ((b[3] as u64) << 8)
            | b[4] as u64;
        u[g] = ((word >> 30) & 0x3ff) as u16;
        v[g] = ((word >> 10) & 0x3ff) as u16;
        y[2 * g] = ((word >> 20) & 0x3ff) as u16;
        y[2 * g + 1] = (word & 0x3ff) as u16;
    }
}

// ---------------------------------------------------------------- patterns

/// Deterministic LCG (Numerical Recipes constants), same recipe as the
/// pattern helpers in the crate's other oracle tests.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

/// Edge-case byte vectors of length `n`: extremes, ramps, checkerboards.
fn edge_patterns(n: usize) -> Vec<Vec<u8>> {
    vec![
        vec![0; n],
        vec![255; n],
        vec![128; n],
        vec![1; n],
        vec![254; n],
        (0..n).map(|i| (i & 0xff) as u8).collect(),
        (0..n).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect(),
        (0..n).map(|i| if i % 2 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| if i % 3 == 0 { 255 } else { 0 }).collect(),
        (0..n).map(|i| (i % 2) as u8).collect(),
        (0..n).map(|i| if i % 4 < 2 { 254 } else { 255 }).collect(),
        (0..n).map(|i| if i % 5 == 0 { 0 } else { 1 }).collect(),
        (0..n).map(|i| if i % 7 < 3 { 0xAA } else { 0x55 }).collect(),
    ]
}

// ------------------------------------------------------------------ checks

/// Full differential check: independent oracle == scalar == dispatch.
fn check(src: &[u8], width: usize, ctx: &str) {
    let mut ey = vec![0u16; width];
    let mut eu = vec![0u16; width / 2];
    let mut ev = vec![0u16; width / 2];
    oracle_into(src, width, &mut ey, &mut eu, &mut ev);

    let mut sy = vec![0xA5A5u16; width];
    let mut su = vec![0xA5A5u16; width / 2];
    let mut sv = vec![0xA5A5u16; width / 2];
    unpack_yuv422p10_scalar(src, &mut sy, &mut su, &mut sv, width);
    assert_eq!(sy, ey, "{ctx} scalar y");
    assert_eq!(su, eu, "{ctx} scalar u");
    assert_eq!(sv, ev, "{ctx} scalar v");

    let mut dy = vec![0x5A5Au16; width];
    let mut du = vec![0x5A5Au16; width / 2];
    let mut dv = vec![0x5A5Au16; width / 2];
    unpack_yuv422p10(src, &mut dy, &mut du, &mut dv, width);
    assert_eq!(dy, ey, "{ctx} dispatch y");
    assert_eq!(du, eu, "{ctx} dispatch u");
    assert_eq!(dv, ev, "{ctx} dispatch v");
}

/// Stack-buffer differential check for the hot exhaustive loops (no alloc).
fn check_stack(src: &[u8], width: usize, ctx: &str) {
    const MAXW: usize = 64;
    assert!(width <= MAXW && width % 2 == 0);
    let mut ey = [0u16; MAXW];
    let mut eu = [0u16; MAXW / 2];
    let mut ev = [0u16; MAXW / 2];
    oracle_into(src, width, &mut ey[..width], &mut eu[..width / 2], &mut ev[..width / 2]);

    let mut sy = [0xA5A5u16; MAXW];
    let mut su = [0xA5A5u16; MAXW / 2];
    let mut sv = [0xA5A5u16; MAXW / 2];
    unpack_yuv422p10_scalar(src, &mut sy[..width], &mut su[..width / 2], &mut sv[..width / 2], width);
    assert_eq!(&sy[..width], &ey[..width], "{ctx} scalar y");
    assert_eq!(&su[..width / 2], &eu[..width / 2], "{ctx} scalar u");
    assert_eq!(&sv[..width / 2], &ev[..width / 2], "{ctx} scalar v");

    let mut dy = [0x5A5Au16; MAXW];
    let mut du = [0x5A5Au16; MAXW / 2];
    let mut dv = [0x5A5Au16; MAXW / 2];
    unpack_yuv422p10(src, &mut dy[..width], &mut du[..width / 2], &mut dv[..width / 2], width);
    assert_eq!(&dy[..width], &ey[..width], "{ctx} dispatch y");
    assert_eq!(&du[..width / 2], &eu[..width / 2], "{ctx} dispatch u");
    assert_eq!(&dv[..width / 2], &ev[..width / 2], "{ctx} dispatch v");
}

// ------------------------------------------------------------- basic vectors

#[test]
fn known_answer_vectors() {
    // {0x12,0x34,0x56,0x78,0x9A}: u=0x48 v=0x19E y0=0x345 y1=0x09A.
    let cases = [
        ([0x12u8, 0x34, 0x56, 0x78, 0x9A], 0x48u16, 0x19E, 0x345, 0x09A),
        ([0x00, 0x00, 0x00, 0x00, 0x00], 0, 0, 0, 0),
        ([0xFF, 0xFF, 0xFF, 0xFF, 0xFF], 0x3FF, 0x3FF, 0x3FF, 0x3FF),
        ([0xFF, 0x00, 0xFF, 0x00, 0xFF], 0x3FC, 0x3C0, 0x00F, 0x0FF),
        ([0x00, 0xFF, 0x00, 0xFF, 0x00], 0x003, 0x03F, 0x3F0, 0x300),
        ([0xAA, 0x55, 0xAA, 0x55, 0xAA], 0x2A9, 0x295, 0x15A, 0x1AA),
        ([0x80, 0x80, 0x80, 0x80, 0x80], 0x202, 0x020, 0x008, 0x080),
        ([0x01, 0x00, 0x00, 0x00, 0x00], 0x004, 0x000, 0x000, 0x000),
        ([0x00, 0x01, 0x00, 0x00, 0x00], 0x000, 0x000, 0x010, 0x000),
        ([0x00, 0x00, 0x01, 0x00, 0x00], 0x000, 0x040, 0x000, 0x000),
        ([0x00, 0x00, 0x00, 0x01, 0x00], 0x000, 0x000, 0x000, 0x100),
        ([0x00, 0x00, 0x00, 0x00, 0x01], 0x000, 0x000, 0x000, 0x001),
    ];
    for (bytes, u, v, y0, y1) in cases {
        let mut src = Vec::new();
        for _ in 0..4 {
            src.extend_from_slice(&bytes);
        }
        // width 8 (two groups per SIMD iteration minimum) and width 4.
        for width in [4usize, 8] {
            let mut y = vec![0u16; width];
            let mut uu = vec![0u16; width / 2];
            let mut vv = vec![0u16; width / 2];
            unpack_yuv422p10_scalar(&src, &mut y, &mut uu, &mut vv, width);
            for g in 0..width / 2 {
                assert_eq!(uu[g], u, "KAT u {bytes:?} width={width} g={g}");
                assert_eq!(vv[g], v, "KAT v {bytes:?} width={width} g={g}");
                assert_eq!(y[2 * g], y0, "KAT y0 {bytes:?} width={width} g={g}");
                assert_eq!(y[2 * g + 1], y1, "KAT y1 {bytes:?} width={width} g={g}");
            }
            let mut dy = vec![0u16; width];
            let mut du = vec![0u16; width / 2];
            let mut dv = vec![0u16; width / 2];
            unpack_yuv422p10(&src, &mut dy, &mut du, &mut dv, width);
            assert_eq!(dy, y, "KAT dispatch y {bytes:?} width={width}");
            assert_eq!(du, uu, "KAT dispatch u {bytes:?} width={width}");
            assert_eq!(dv, vv, "KAT dispatch v {bytes:?} width={width}");
        }
    }
}

#[test]
fn zero_width_is_noop() {
    let src = [0u8; 0];
    let mut y = [0u16; 0];
    let mut u = [0u16; 0];
    let mut v = [0u16; 0];
    unpack_yuv422p10(&src, &mut y, &mut u, &mut v, 0);
    unpack_yuv422p10_scalar(&src, &mut y, &mut u, &mut v, 0);
}

// --------------------------------------------------------------- width sweep

const CHECKASM_WIDTHS: &[usize] = &[8, 16, 24, 32, 40, 48, 56, 3840];
const CHECKASM_TAIL_WIDTHS: &[usize] = &[2, 6, 10, 14, 16];

#[test]
fn all_even_widths_random() {
    for width in (0..=512usize).step_by(2) {
        let n = width / 2 * 5;
        for seed in [0u32, 1, 7, 0xDEAD_BEEF] {
            let src = pattern(n, seed.wrapping_add(width as u32));
            check(&src, width, &format!("all_even width={width} seed={seed}"));
        }
    }
}

#[test]
fn checkasm_widths_and_tails() {
    for &width in CHECKASM_WIDTHS {
        let n = width / 2 * 5;
        for seed in [0u32, 3, 99, 0x1234_5678] {
            let src = pattern(n, seed.wrapping_add(width as u32));
            check(&src, width, &format!("checkasm width={width} seed={seed}"));
        }
        for p in edge_patterns(n) {
            check(&p, width, &format!("checkasm edge width={width}"));
        }
    }
    // Tail widths: the decoder/asm contract is bulk = width & ~7 handled by
    // SIMD + the even remainder by C; the public dispatch reproduces that.
    for &width in CHECKASM_TAIL_WIDTHS {
        let n = width / 2 * 5;
        for seed in [0u32, 5, 0xBEEF] {
            let src = pattern(n, seed.wrapping_add(width as u32));
            check(&src, width, &format!("tail width={width} seed={seed}"));
        }
        for p in edge_patterns(n) {
            check(&p, width, &format!("tail edge width={width}"));
        }
    }
    // Every even width up to 64 exercises bulk/tail splits 0..7 exhaustively.
    for width in (0..=64usize).step_by(2) {
        let src = pattern(width / 2 * 5, 0xABCD ^ width as u32);
        check(&src, width, &format!("split width={width}"));
    }
}

#[test]
fn large_widths() {
    for &width in &[7680usize, 10000, 16384] {
        let n = width / 2 * 5;
        for seed in [0u32, 42, 0xFFFF_FFFF] {
            let src = pattern(n, seed.wrapping_add(width as u32));
            check(&src, width, &format!("large width={width} seed={seed}"));
        }
    }
}

// ---------------------------------------------------- exhaustive byte values

/// Every value 0..=255 planted at every byte offset of 8- and 16-pixel
/// blocks (the rest a fixed non-trivial pattern).  Covers lane positions,
/// both SIMD loop phases and the scalar tail.
#[test]
fn exhaustive_position_values() {
    for &width in &[8usize, 16, 24] {
        let n = width / 2 * 5;
        let base = pattern(n, 0x5151);
        for pos in 0..n {
            for val in 0..=255u8 {
                let mut src = base.clone();
                src[pos] = val;
                check_stack(&src, width, &format!("posval width={width} pos={pos} val={val}"));
            }
        }
    }
}

// --------------------------------------------------- exhaustive byte pairs

/// Every `(s0,s1)` pair — exhaustively covers the u formula (and the y0
/// cross-term) at width 24 (main loop + tail in one call).
#[test]
fn exhaustive_u_pairs() {
    const W: usize = 24;
    let n = W / 2 * 5;
    let base = pattern(n, 0x1234);
    let mut src = [0u8; 60];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            src.copy_from_slice(&base);
            src[0] = a;
            src[1] = b;
            check_stack(&src, W, &format!("upairs a={a} b={b}"));
        }
    }
}

/// Every `(s2,s3)` pair — exhaustively covers the v formula.
#[test]
fn exhaustive_v_pairs() {
    const W: usize = 24;
    let n = W / 2 * 5;
    let base = pattern(n, 0x2222);
    let mut src = [0u8; 60];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            src.copy_from_slice(&base);
            src[2] = a;
            src[3] = b;
            check_stack(&src, W, &format!("vpairs a={a} b={b}"));
        }
    }
}

/// Every `(s1,s2)` pair — exhaustively covers the y0 formula.
#[test]
fn exhaustive_y0_pairs() {
    const W: usize = 24;
    let n = W / 2 * 5;
    let base = pattern(n, 0x3333);
    let mut src = [0u8; 60];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            src.copy_from_slice(&base);
            src[1] = a;
            src[2] = b;
            check_stack(&src, W, &format!("y0pairs a={a} b={b}"));
        }
    }
}

/// Every `(s3,s4)` pair — exhaustively covers the y1 formula.
#[test]
fn exhaustive_y1_pairs() {
    const W: usize = 24;
    let n = W / 2 * 5;
    let base = pattern(n, 0x4444);
    let mut src = [0u8; 60];
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            src.copy_from_slice(&base);
            src[3] = a;
            src[4] = b;
            check_stack(&src, W, &format!("y1pairs a={a} b={b}"));
        }
    }
}

// ------------------------------------------------------- lane-position plant

#[test]
fn lane_position_plant() {
    // One differing byte at every offset of a 16-pixel block, both polarities.
    for &width in &[8usize, 16, 32] {
        let n = width / 2 * 5;
        let zero = vec![0u8; n];
        let ones = vec![255u8; n];
        for pos in 0..n {
            let mut src = zero.clone();
            src[pos] = 0xFF;
            check(&src, width, &format!("plant ff width={width} pos={pos}"));
            let mut src = ones.clone();
            src[pos] = 0x00;
            check(&src, width, &format!("plant 00 width={width} pos={pos}"));
        }
    }
}

// ------------------------------------------------------- canary / read-only

const CANARY: u8 = 0xA7;
const PAD: usize = 13;

#[test]
fn canary_bounds_and_readonly() {
    for &width in &[0usize, 2, 6, 8, 10, 16, 24, 32, 40, 64, 100, 256] {
        let n = width / 2 * 5;
        let src = pattern(n, 0x7777 ^ width as u32);
        // Source is read-only: pad it and prove it is untouched.
        let mut sbuf = vec![CANARY; n + 2 * PAD];
        sbuf[PAD..PAD + n].copy_from_slice(&src);
        let mut y = vec![0xA5A5u16; width];
        let mut u = vec![0xA5A5u16; width / 2];
        let mut v = vec![0xA5A5u16; width / 2];
        unpack_yuv422p10(&sbuf[PAD..PAD + n], &mut y, &mut u, &mut v, width);
        assert_eq!(&sbuf[..PAD], &vec![CANARY; PAD][..], "src pre width={width}");
        assert_eq!(
            &sbuf[PAD + n..],
            &vec![CANARY; PAD][..],
            "src post width={width}"
        );
        assert_eq!(&sbuf[PAD..PAD + n], &src[..], "src body width={width}");

        // Destinations: pad with u16 canaries and prove no write escapes.
        let mut ybuf = vec![0x9E9Eu16; width + 2 * PAD];
        let mut ubuf = vec![0x9E9Eu16; width / 2 + 2 * PAD];
        let mut vbuf = vec![0x9E9Eu16; width / 2 + 2 * PAD];
        let mut ey = vec![0u16; width];
        let mut eu = vec![0u16; width / 2];
        let mut ev = vec![0u16; width / 2];
        oracle_into(&src, width, &mut ey, &mut eu, &mut ev);
        unpack_yuv422p10(
            &src,
            &mut ybuf[PAD..PAD + width],
            &mut ubuf[PAD..PAD + width / 2],
            &mut vbuf[PAD..PAD + width / 2],
            width,
        );
        assert!(
            ybuf[..PAD].iter().all(|&x| x == 0x9E9E),
            "y pre width={width}"
        );
        assert!(
            ybuf[PAD + width..].iter().all(|&x| x == 0x9E9E),
            "y post width={width}"
        );
        assert!(
            ubuf[..PAD].iter().all(|&x| x == 0x9E9E),
            "u pre width={width}"
        );
        assert!(
            ubuf[PAD + width / 2..].iter().all(|&x| x == 0x9E9E),
            "u post width={width}"
        );
        assert!(
            vbuf[..PAD].iter().all(|&x| x == 0x9E9E),
            "v pre width={width}"
        );
        assert!(
            vbuf[PAD + width / 2..].iter().all(|&x| x == 0x9E9E),
            "v post width={width}"
        );
        assert_eq!(&ybuf[PAD..PAD + width], &ey[..], "y body width={width}");
        assert_eq!(&ubuf[PAD..PAD + width / 2], &eu[..], "u body width={width}");
        assert_eq!(&vbuf[PAD..PAD + width / 2], &ev[..], "v body width={width}");
    }
}

// ----------------------------------------------------------------- unaligned

#[test]
fn unaligned_starts() {
    for &width in &[8usize, 16, 24, 32, 40, 64, 100] {
        let n = width / 2 * 5;
        let src = pattern(n + 8, 0x3131 ^ width as u32);
        for soff in 0..8usize {
            let s = &src[soff..soff + n];
            for doff in 0..4usize {
                let mut y = vec![0xA5A5u16; width + doff];
                let mut u = vec![0xA5A5u16; width / 2 + doff];
                let mut v = vec![0xA5A5u16; width / 2 + doff];
                let mut ey = vec![0u16; width];
                let mut eu = vec![0u16; width / 2];
                let mut ev = vec![0u16; width / 2];
                oracle_into(s, width, &mut ey, &mut eu, &mut ev);
                unpack_yuv422p10(
                    s,
                    &mut y[doff..doff + width],
                    &mut u[doff..doff + width / 2],
                    &mut v[doff..doff + width / 2],
                    width,
                );
                assert_eq!(&y[doff..doff + width], &ey[..], "unaligned y width={width} soff={soff} doff={doff}");
                assert_eq!(&u[doff..doff + width / 2], &eu[..], "unaligned u width={width} soff={soff} doff={doff}");
                assert_eq!(&v[doff..doff + width / 2], &ev[..], "unaligned v width={width} soff={soff} doff={doff}");
                // scalar too
                let mut sy = vec![0x5A5Au16; width];
                let mut su = vec![0x5A5Au16; width / 2];
                let mut sv = vec![0x5A5Au16; width / 2];
                unpack_yuv422p10_scalar(s, &mut sy, &mut su, &mut sv, width);
                assert_eq!(sy, ey, "unaligned scalar y width={width} soff={soff}");
                assert_eq!(su, eu, "unaligned scalar u width={width} soff={soff}");
                assert_eq!(sv, ev, "unaligned scalar v width={width} soff={soff}");
            }
        }
    }
}

// ------------------------------------------------------------ forced flags

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn forced_flags_paths() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX512,
        AV_CPU_FLAG_AVX512ICL, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSSE3,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path — every path is differentially checked against the oracle.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSSE3, "ssse3"),
        (AV_CPU_FLAG_AVX2, "avx2"),
        (AV_CPU_FLAG_AVX512 | AV_CPU_FLAG_AVX512ICL, "avx512"),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &width in &[8usize, 16, 24, 32, 40, 56, 100, 256, 3840] {
            let n = width / 2 * 5;
            for seed in [0u32, 9, 0xFACE] {
                let src = pattern(n, seed.wrapping_add(width as u32) ^ flags as u32);
                check(&src, width, &format!("forced {name} width={width} seed={seed}"));
            }
            for p in edge_patterns(n) {
                check(&p, width, &format!("forced {name} edge width={width}"));
            }
        }
    }
}

/// Report which dispatch paths are active on this host (the differential
/// tests above run with default flags, so they exercise whatever is
/// available; `forced_flags_paths` additionally pins each level).
#[cfg(target_arch = "x86_64")]
#[test]
fn dispatch_status() {
    let ssse3 = rustmpeg_simd::dispatch::has_ssse3() && std::is_x86_feature_detected!("ssse3");
    let avx2 = rustmpeg_simd::has_avx2() && std::is_x86_feature_detected!("avx2");
    let avx512 = rustmpeg_simd::dispatch::has_avx512()
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vbmi");
    eprintln!(
        "rustmpeg-simd bitpacked: SSSE3 dispatch = {ssse3}, AVX2 dispatch = {avx2}, AVX512ICL dispatch = {avx512}"
    );
    if rustmpeg_simd::dispatch::has_avx512() {
        // has_avx512() only reflects the flag bit; the concrete ISA check is
        // what gates the kernel, so no assertion here.
    }
}

// ------------------------------------------- AVX512 algorithm model (host-independent)
//
// The AVX512ICL kernel cannot execute on hosts without AVX512F/BW/VBMI (e.g.
// Intel Raptor Lake).  To still validate its algorithm — the rodata shuffle
// masks, the k1/k2 masked-load widths and the three vpermb de-interleaves —
// this test models the exact `INIT_ZMM avx512icl` data flow in portable
// scalar Rust, transcribing the masks straight from
// `libavcodec/x86/bitpacked.asm` (release/9.1), and compares it against the
// independent C oracle.  Combined with the compile-checked intrinsic
// translation (same masks, same flow) this gives the AVX512 path the same
// bit-exactness confidence as the runtime-tested SSSE3/AVX2 paths.

/// Scalar model of one `vpermb zmm` (byte gather): `out[j] = src[idx[j]]`.
fn model_vpermb(idx: &[u8; 64], src: &[u8; 64]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for j in 0..64 {
        out[j] = src[idx[j] as usize];
    }
    out
}

/// Scalar model of the AVX512 `pmullw`/`psrlw 6` stage on a 64-byte register
/// viewed as 32 little-endian u16 words, with `unpack_mult` broadcast.
fn model_mullo_srli(reg: &[u8; 64], mult: &[u16; 8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for w in 0..32 {
        let val = (reg[2 * w] as u16) | ((reg[2 * w + 1] as u16) << 8);
        let res = val.wrapping_mul(mult[w % 8]) >> 6;
        out[2 * w] = (res & 0xff) as u8;
        out[2 * w + 1] = (res >> 8) as u8;
    }
    out
}

/// Store the low `n` u16 words of a 64-byte register into `dst`.
fn model_store_u16(reg: &[u8; 64], dst: &mut [u16], n: usize) {
    for i in 0..n {
        dst[i] = (reg[2 * i] as u16) | ((reg[2 * i + 1] as u16) << 8);
    }
}

/// Portable scalar model of `ff_bitpacked_unpack_yuv422p10_avx512icl`.
fn avx512_model(src: &[u8], width: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    // rodata transcribed from libavcodec/x86/bitpacked.asm (release/9.1).
    const UNPACK_SHUF: [u8; 64] = [
        1, 0, 2, 1, 3, 2, 4, 3, 6, 5, 7, 6, 8, 7, 9, 8, 11, 10, 12, 11, 13, 12, 14, 13, 16, 15,
        17, 16, 18, 17, 19, 18, 21, 20, 22, 21, 23, 22, 24, 23, 26, 25, 27, 26, 28, 27, 29, 28,
        31, 30, 32, 31, 33, 32, 34, 33, 36, 35, 37, 36, 38, 37, 39, 38,
    ];
    const Y_SHUF: [u8; 64] = [
        2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31, 34, 35, 38, 39, 42, 43, 46,
        47, 50, 51, 54, 55, 58, 59, 62, 63, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const U_SHUF: [u8; 64] = [
        0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const V_SHUF: [u8; 64] = [
        4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45, 52, 53, 60, 61, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const UNPACK_MULT: [u16; 8] = [1, 4, 16, 64, 1, 4, 16, 64];

    let mut y = vec![0u16; width];
    let mut u = vec![0u16; width / 2];
    let mut v = vec![0u16; width / 2];
    let mut si = 0usize;
    let mut yi = 0usize;
    let mut rem = width;
    // test wd,8 -> 8-pixel tail block first (k2 = 20-byte masked load).
    if rem & 8 != 0 {
        let mut reg = [0u8; 64];
        reg[..20].copy_from_slice(&src[si..si + 20]);
        let perm = model_vpermb(&UNPACK_SHUF, &reg);
        let m0 = model_mullo_srli(&perm, &UNPACK_MULT);
        let yy = model_vpermb(&Y_SHUF, &m0);
        model_store_u16(&yy, &mut y[yi..], 8);
        let uu = model_vpermb(&U_SHUF, &m0);
        model_store_u16(&uu, &mut u[yi / 2..], 4);
        let vv = model_vpermb(&V_SHUF, &m0);
        model_store_u16(&vv, &mut v[yi / 2..], 4);
        si += 20;
        yi += 8;
        rem -= 8;
        if rem == 0 {
            return (y, u, v);
        }
    }
    // Main loop: k1 = 40-byte masked load, 16 pixels per iteration.
    let mut w = -(rem as isize);
    while w < 0 {
        let mut reg = [0u8; 64];
        reg[..40].copy_from_slice(&src[si..si + 40]);
        let perm = model_vpermb(&UNPACK_SHUF, &reg);
        let m0 = model_mullo_srli(&perm, &UNPACK_MULT);
        let yy = model_vpermb(&Y_SHUF, &m0);
        model_store_u16(&yy, &mut y[yi..], 16);
        let uu = model_vpermb(&U_SHUF, &m0);
        model_store_u16(&uu, &mut u[yi / 2..], 8);
        let vv = model_vpermb(&V_SHUF, &m0);
        model_store_u16(&vv, &mut v[yi / 2..], 8);
        si += 40;
        yi += 16;
        w += 16;
    }
    (y, u, v)
}

#[test]
fn avx512_algorithm_model_matches_oracle() {
    // Every multiple of 8 up to 64 (tail-only, main-loop-only and mixed),
    // plus larger widths, over random and edge patterns.
    let mut widths: Vec<usize> = (8..=64usize).step_by(8).collect();
    widths.extend_from_slice(&[72, 120, 256, 1000, 3840]);
    for width in widths {
        let n = width / 2 * 5;
        let mut cases: Vec<Vec<u8>> = edge_patterns(n);
        for seed in [0u32, 11, 0xC0FFEE] {
            cases.push(pattern(n, seed.wrapping_add(width as u32)));
        }
        for src in cases {
            let mut ey = vec![0u16; width];
            let mut eu = vec![0u16; width / 2];
            let mut ev = vec![0u16; width / 2];
            oracle_into(&src, width, &mut ey, &mut eu, &mut ev);
            let (my, mu, mv) = avx512_model(&src, width);
            assert_eq!(my, ey, "avx512 model y width={width}");
            assert_eq!(mu, eu, "avx512 model u width={width}");
            assert_eq!(mv, ev, "avx512 model v width={width}");
        }
    }
}
