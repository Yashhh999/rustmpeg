//! Oracle batch 15 for `libavutil/pca.c`, `pixelutils.c`, `random_seed.c` and
//! `raw_color_params.c` (release/9.1).
//!
//! Oracle sources: the upstream unit tests where they exist, replayed
//! against the real release/9.1 libavutil (a fresh default build in scratch
//! with MSYS2 ucrt64 gcc, asm disabled):
//! * `pca`: `libavutil/tests/pca.c` verbatim (9,000,000 LFG observations,
//!   `%f`/`%9.6f`/`%9.1f` dump captured from the C binary);
//! * `pixelutils`: the SAD half of `libavutil/tests/pixelutils.c` - the
//!   same `RANDOM_INIT` buffers, strides, alignment shifts and exact-size
//!   blocks; the printed `[OK] [UU] SAD [...] NxN=out ref=ref` lines are
//!   compared byte for byte. (The test's `check_pixfmt_descriptors()` half
//!   writes to stderr and belongs to pixdesc, covered by
//!   `oracle_pixfmt.rs`.)
//! * `random_seed`: no deterministic upstream test exists (the C one only
//!   checks 256 distinct seeds). The generic-seed algorithm is pinned by
//!   compiling the unmodified `random_seed.c` with `TEST 1` and a scripted
//!   `clock()` (LCG `% 1000`) and comparing the four resulting seeds.
//! * `raw_color_params`: no upstream test; a C harness linked against
//!   release/9.1 libavutil dumps `sizeof`/`offsetof`, the enum values and the
//!   alloc/create-side-data behavior.
//!
//! No ffmpeg CLI option routes these helpers through the command line, so
//! the compiled upstream code is the oracle.

use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, AVLFG};
use rustmpeg_util::pca::{ff_pca, ff_pca_add, ff_pca_init};
use rustmpeg_util::pixelutils::{av_pixelutils_get_sad_fn, AvPixelutilsSadFn, SAD_C};
use rustmpeg_util::random_seed::get_generic_seed_replay;
use rustmpeg_util::raw_color_params::{
    raw_color_params_type, AVRawColorParams, AVProResRawColorParams, AVRW2RawColorParams,
};
use rustmpeg_util::frame::{av_frame_alloc, frame_side_data};
use rustmpeg_util::rational::AVRational;

// =========================================================================
// libavutil/pca.c
// =========================================================================

/// Exact stdout of `libavutil/tests/pca.c` built from release/9.1.
const PCA_EXPECTED: &str = "\
849.650515 743.274745 636.920659 530.755343 424.755389 318.590474 212.484686 106.252862
849.764697 743.410613 637.245303 531.245347 425.080428 318.974636 212.742812
849.689859 743.524537 637.524585 531.359673 425.253890 319.022065
849.776432 743.776498 637.611630 531.505899 425.274066
849.990362 743.825483 637.719738 531.487907
850.117802 744.012025 637.780199
850.269319 744.037498
850.276172
0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000
 0.290322  0.341674  0.377201  0.395414  0.395503  0.377394  0.341970  0.290771      4624.3 1.000000
-0.490640 -0.415874 -0.277812 -0.097594  0.097294  0.277591  0.415558  0.490312      1395.2 0.301722
 0.474460  0.255049 -0.138721 -0.437194 -0.436778 -0.137807  0.255211  0.473875       310.8 0.067205
 0.415804 -0.098502 -0.490554 -0.276775  0.278062  0.490292  0.097473 -0.415874       172.1 0.037219
 0.383198 -0.322121 -0.362784  0.343676  0.342516 -0.364096 -0.320857  0.383196       103.2 0.022308
 0.277695 -0.491474  0.100186  0.414296 -0.416058 -0.097018  0.490004 -0.277560        76.8 0.016617
-0.209100  0.462903 -0.455335  0.189296  0.184546 -0.453372  0.463830 -0.209984        61.9 0.013391
 0.096450 -0.275620  0.414337 -0.490706  0.491466 -0.416671  0.278467 -0.097806        55.2 0.011938
";

/// C prints a trailing space after every `%f`; strip line-end blanks before
/// comparing (the six-decimal values themselves are compared exactly).
fn normalize(s: &str) -> String {
    s.lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
}

/// 1:1 replay of `libavutil/tests/pca.c`.
fn pca_upstream_output() -> String {
    const LEN: usize = 8;
    let mut prng = AVLFG::default();
    av_lfg_init(&mut prng, 1);

    let mut pca = ff_pca_init(LEN as i32).expect("pca");

    for _ in 0..9_000_000 {
        let pos = (av_lfg_get(&mut prng) as usize) % LEN;
        let v2 = (av_lfg_get(&mut prng) % 101) as i32 - 50;
        let v0 = (av_lfg_get(&mut prng) % 101) as i32 - 50;
        let mut v = [0.0f64; 2 * LEN + 100];
        v[0] = f64::from(v0);
        for j in 1..8 {
            v[j] = if j <= pos { v[0] } else { f64::from(v2) };
        }
        ff_pca_add(&mut pca, &v);
    }

    let mut eigenvector = [0.0f64; LEN * LEN];
    let mut eigenvalue = [0.0f64; LEN];
    ff_pca(&mut pca, &mut eigenvector, &mut eigenvalue);

    let mut out = String::new();
    for i in 0..LEN {
        pca.count = 1;
        pca.mean[i] = 0.0;
        for j in i..LEN {
            out.push_str(&format!("{:.6} ", pca.covariance[i + j * LEN]));
        }
        out.push('\n');
    }

    for i in 0..LEN {
        let mut v = [0.0f64; LEN];
        let mut error = 0.0;
        for j in 0..LEN {
            for k in 0..LEN {
                v[j] += pca.covariance[k.min(j) + k.max(j) * LEN] * eigenvector[i + k * LEN];
            }
            v[j] /= eigenvalue[i];
            error += (v[j] - eigenvector[i + j * LEN]).abs();
        }
        out.push_str(&format!("{:.6} ", error));
    }
    out.push('\n');

    for i in 0..LEN {
        for j in 0..LEN {
            out.push_str(&format!("{:9.6} ", eigenvector[i + j * LEN]));
        }
        out.push_str(&format!(
            "  {:9.1} {:.6}\n",
            eigenvalue[i],
            eigenvalue[i] / eigenvalue[0]
        ));
    }
    out
}

#[test]
fn pca_upstream_test_exact() {
    assert_eq!(normalize(&pca_upstream_output()), normalize(PCA_EXPECTED));
}

// =========================================================================
// libavutil/pixelutils.c
// =========================================================================

/// The 60 SAD lines of `libavutil/tests/pixelutils.c` (stdout only; the
/// pixdesc "Checking:" lines go to stderr).
const PIXELUTILS_EXPECTED: &str = "\
[OK] [UU] SAD [random] 2x2=409 ref=409
[OK] [UU] SAD [random] 4x4=1370 ref=1370
[OK] [UU] SAD [random] 8x8=5178 ref=5178
[OK] [UU] SAD [random] 16x16=20946 ref=20946
[OK] [UU] SAD [random] 32x32=83150 ref=83150
[OK] [AU] SAD [random] 2x2=320 ref=320
[OK] [AU] SAD [random] 4x4=1522 ref=1522
[OK] [AU] SAD [random] 8x8=5821 ref=5821
[OK] [AU] SAD [random] 16x16=21951 ref=21951
[OK] [AU] SAD [random] 32x32=86983 ref=86983
[OK] [AA] SAD [random] 2x2=276 ref=276
[OK] [AA] SAD [random] 4x4=1521 ref=1521
[OK] [AA] SAD [random] 8x8=5130 ref=5130
[OK] [AA] SAD [random] 16x16=20775 ref=20775
[OK] [AA] SAD [random] 32x32=83402 ref=83402
[OK] [UU] SAD [max] 2x2=1020 ref=1020
[OK] [UU] SAD [max] 4x4=4080 ref=4080
[OK] [UU] SAD [max] 8x8=16320 ref=16320
[OK] [UU] SAD [max] 16x16=65280 ref=65280
[OK] [UU] SAD [max] 32x32=261120 ref=261120
[OK] [AU] SAD [max] 2x2=1020 ref=1020
[OK] [AU] SAD [max] 4x4=4080 ref=4080
[OK] [AU] SAD [max] 8x8=16320 ref=16320
[OK] [AU] SAD [max] 16x16=65280 ref=65280
[OK] [AU] SAD [max] 32x32=261120 ref=261120
[OK] [AA] SAD [max] 2x2=1020 ref=1020
[OK] [AA] SAD [max] 4x4=4080 ref=4080
[OK] [AA] SAD [max] 8x8=16320 ref=16320
[OK] [AA] SAD [max] 16x16=65280 ref=65280
[OK] [AA] SAD [max] 32x32=261120 ref=261120
[OK] [UU] SAD [min] 2x2=0 ref=0
[OK] [UU] SAD [min] 4x4=0 ref=0
[OK] [UU] SAD [min] 8x8=0 ref=0
[OK] [UU] SAD [min] 16x16=0 ref=0
[OK] [UU] SAD [min] 32x32=0 ref=0
[OK] [AU] SAD [min] 2x2=0 ref=0
[OK] [AU] SAD [min] 4x4=0 ref=0
[OK] [AU] SAD [min] 8x8=0 ref=0
[OK] [AU] SAD [min] 16x16=0 ref=0
[OK] [AU] SAD [min] 32x32=0 ref=0
[OK] [AA] SAD [min] 2x2=0 ref=0
[OK] [AA] SAD [min] 4x4=0 ref=0
[OK] [AA] SAD [min] 8x8=0 ref=0
[OK] [AA] SAD [min] 16x16=0 ref=0
[OK] [AA] SAD [min] 32x32=0 ref=0
[OK] [UU] SAD [small] 2x2=400 ref=400
[OK] [AU] SAD [small] 2x2=384 ref=384
[OK] [AA] SAD [small] 2x2=409 ref=409
[OK] [UU] SAD [small] 4x4=1144 ref=1144
[OK] [AU] SAD [small] 4x4=1156 ref=1156
[OK] [AA] SAD [small] 4x4=1086 ref=1086
[OK] [UU] SAD [small] 8x8=6510 ref=6510
[OK] [AU] SAD [small] 8x8=5755 ref=5755
[OK] [AA] SAD [small] 8x8=6156 ref=6156
[OK] [UU] SAD [small] 16x16=19490 ref=19490
[OK] [AU] SAD [small] 16x16=21037 ref=21037
[OK] [AA] SAD [small] 16x16=22986 ref=22986
[OK] [UU] SAD [small] 32x32=86550 ref=86550
[OK] [AU] SAD [small] 32x32=83656 ref=83656
[OK] [AA] SAD [small] 32x32=85164 ref=85164
";

const W1: usize = 320;
const H1: usize = 240;
const W2: usize = 640;
const H2: usize = 480;

#[allow(clippy::too_many_arguments)] // 1:1 with the C helper's parameters
fn run_single(
    out: &mut String,
    test: &str,
    block1: &[u8],
    stride1: usize,
    block2: &[u8],
    stride2: usize,
    align: i32,
    n: i32,
) -> bool {
    let f_ref: AvPixelutilsSadFn = SAD_C[(n - 1) as usize];
    let f_out = av_pixelutils_get_sad_fn(n, n, align).expect("sad fn");

    let (b1, b2) = match align {
        0 => (&block1[1..], &block2[1..]),
        1 => (block1, &block2[1..]),
        _ => (block1, block2),
    };
    let got = f_out(b1, stride1, b2, stride2);
    let reference = f_ref(b1, stride1, b2, stride2);
    out.push_str(&format!(
        "[{}] [{}{}] SAD [{}] {}x{}={} ref={}\n",
        if got == reference { "OK" } else { "FAIL" },
        if align != 0 { 'A' } else { 'U' },
        if align == 2 { 'A' } else { 'U' },
        test,
        1 << n,
        1 << n,
        got,
        reference
    ));
    got != reference
}

fn run_test(out: &mut String, test: &str, b1: &[u8], b2: &[u8]) -> bool {
    let mut ret = false;
    for a in 0..3 {
        for i in 1..=5 {
            ret |= run_single(out, test, b1, W1, b2, W2, a, i);
        }
    }
    ret
}

#[test]
fn pixelutils_upstream_test_exact() {
    let mut out = String::new();
    let mut state: u32 = 0;
    macro_rules! random_init {
        ($buf:expr) => {
            for b in $buf.iter_mut() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (state >> 24) as u8;
            }
        };
    }

    let mut buf1 = vec![0u8; W1 * H1];
    let mut buf2 = vec![0u8; W2 * H2];

    // Normal test with different strides.
    random_init!(buf1);
    random_init!(buf2);
    assert!(!run_test(&mut out, "random", &buf1, &buf2));

    // Check for maximum SAD.
    buf1.fill(0xff);
    buf2.fill(0x00);
    assert!(!run_test(&mut out, "max", &buf1, &buf2));

    // Check for minimum SAD.
    buf1.fill(0x90);
    buf2.fill(0x90);
    assert!(!run_test(&mut out, "min", &buf1, &buf2));

    // Exact buffer sizes, to check for overreads.
    for i in 1..=5i32 {
        for align in 0..3 {
            let mut size1 = 1usize << (i << 1);
            let mut size2 = size1;
            match align {
                0 => {
                    size1 += 1;
                    size2 += 1;
                }
                1 => size2 += 1,
                _ => {}
            }
            let mut b1 = vec![0u8; size1];
            let mut b2 = vec![0u8; size2];
            random_init!(b1);
            random_init!(b2);
            assert!(!run_single(
                &mut out,
                "small",
                &b1,
                1 << i,
                &b2,
                1 << i,
                align,
                i
            ));
        }
    }

    assert_eq!(out, PIXELUTILS_EXPECTED);
}

// =========================================================================
// libavutil/random_seed.c
// =========================================================================

/// `get_generic_seed()` output of the `TEST 1` build with a scripted
/// `clock()` (LCG state reset to 12345+k before each call, tick = state%1000).
const RANDOM_SEED_SCRIPTED: [&str; 4] = ["27e91500", "2cd1b822", "dc6e41ec", "1f693144"];

#[test]
fn random_seed_generic_seed_scripted_clock() {
    for (k, expected) in RANDOM_SEED_SCRIPTED.iter().enumerate() {
        let mut s: u32 = 12345 + k as u32;
        let mut clock = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s % 1000) as i32
        };
        let seed = get_generic_seed_replay(&mut clock);
        assert_eq!(format!("{seed:08x}"), *expected, "call {k}");
    }
}

// =========================================================================
// libavutil/raw_color_params.c
// =========================================================================

#[test]
fn raw_color_params_c_oracle() {
    // Captured from the release/9.1 C harness.
    assert_eq!(AVRawColorParams::SIZE, 120);
    assert_eq!(core::mem::size_of::<AVProResRawColorParams>(), 96);
    assert_eq!(core::mem::size_of::<AVRW2RawColorParams>(), 16);
    assert_eq!(core::mem::offset_of!(AVRawColorParams, type_), 0);
    assert_eq!(core::mem::offset_of!(AVRawColorParams, black_level), 4);
    assert_eq!(core::mem::offset_of!(AVRawColorParams, white_level), 12);
    assert_eq!(core::mem::offset_of!(AVRawColorParams, wb_cct), 20);
    assert_eq!(core::mem::offset_of!(AVRawColorParams, codec), 24);
    assert_eq!(
        (
            raw_color_params_type::NONE,
            raw_color_params_type::PRORES_RAW,
            raw_color_params_type::RW2
        ),
        (0, 1, 2)
    );

    let mut size = 0usize;
    let mut p = rustmpeg_util::raw_color_params::av_raw_color_params_alloc(Some(&mut size))
        .expect("alloc");
    assert_eq!(size, 120);
    assert_eq!(p, AVRawColorParams::default());

    // All-zero payload, and the union prefix is shared like the C union.
    p.type_ = raw_color_params_type::PRORES_RAW;
    p.black_level = AVRational::new(64, 1);
    p.wb_cct = 5500;
    p.codec.prores_raw.wb_red = AVRational::new(2, 1);
    p.codec.prores_raw.gain = AVRational::new(3, 2);
    assert_eq!(p.codec.rw2().wb_red, AVRational::new(2, 1));

    let mut frame = av_frame_alloc();
    let sd = rustmpeg_util::raw_color_params::av_raw_color_params_create_side_data(&mut frame)
        .expect("side data");
    assert_eq!(sd.type_, frame_side_data::RAW_COLOR_PARAMS);
    assert_eq!(sd.size(), 120);
    assert!(sd.data().iter().all(|&b| b == 0));
}
