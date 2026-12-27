//! Oracle tests for `rustmpeg-codecs-video::float_scalarproduct` - literal
//! port of `libavcodec/float_scalarproduct.c` (FFmpeg release/9.1), which
//! `#include`s `libavutil/float_scalarproduct.c` and defines exactly one
//! kernel: `ff_scalarproduct_float_c()`.
//!
//! # Oracles
//!
//! ## 1. gcc-compiled C harness (primary, bit-exact)
//!
//! `harness.c` (scratch, not shipped) `#include`s the **verbatim**
//! release/9.1 `libavutil/float_scalarproduct.c` + `float_dsp.h` from the
//! upstream n9.1 source tarball. `float_dsp.h` only needs `<stddef.h>`, so
//! no FFmpeg build system is required. Built with MSYS2 UCRT64 gcc 15.2.0:
//!
//! ```text
//! gcc -O2 -ffp-contract=off -I FFmpeg-n9.1 -o harness harness.c
//! ./harness kat > kat.txt
//! ./harness raw > raw.txt
//! ```
//!
//! Two transcripts are embedded below:
//!
//! * `KAT_CASES` - 301 cases, one line per case:
//!   `case <class> <len> <seed> <result-hex> <result-hexfloat>`.
//!   240 LCG-battery cases (10 value classes x 24 lengths 0..=4096) plus
//!   60 fixed-class cases (ones/zeros/negzeros/inf/neginf/infmix x 10
//!   lengths) plus the fixed 16-element special pattern.
//! * `RAW_FIXTURES` - 17 small cases with the full `v1`/`v2` input vectors
//!   as hex, compared bit for bit (independent of the LCG mirror).
//!
//! The Rust side mirrors the harness's LCG and value classes 1:1 (same
//! draws, same order); [`raw_fixtures_match_c_harness`] cross-checks the
//! mirror against the embedded input bytes before the KAT battery uses it.
//!
//! Traps: the harness must NOT be built with `-O3 -march=native` (GCC
//! contracts `a[i]*b[i]+p` into FMA only at -O3 with FMA enabled; that
//! changes 16 of the 301 KAT lines). `-O0`/`-O2`/`-O3` with
//! `-ffp-contract=off` are byte-identical. NaN sign/payload propagation is
//! compiler-dependent, so the battery covers finite inputs only (the `inf`
//! classes multiply by 1.0 and never mix +inf with -inf).
//!
//! ## 2. Real ffmpeg / ffprobe 9.1 (consumer smoke)
//!
//! `ff_scalarproduct_float_c` is an internal DSP kernel with no direct CLI
//! surface, but it is reachable through CLI consumers:
//!
//! * the `anlms` / `aap` audio filters call
//!   `fdsp->scalarproduct_float(delay, tmp, kernel_size)` on every block
//!   (`libavfilter/anlms_template.c`, `aap_template.c`; both obtain their
//!   `AVFloatDSPContext` from `avpriv_float_dsp_alloc(0)`);
//! * the native AAC encoder's PNS path calls
//!   `fdsp->scalarproduct_float(PNS, PNS, swb_sizes[g])`
//!   (`libavcodec/aaccoder.c`; `-aac_pns` defaults to true, and the
//!   encoded bytes provably change with `-aac_pns 0`).
//!
//! [`real_ffmpeg_91_consumers`] walks `PATH` for `ffmpeg`/`ffprobe`
//! (skipping any binary whose `-version` mentions `rustmpeg`), checks the
//! version is 9.1, and runs those consumers with `-cpuflags 0` (which
//! forces the C `ff_scalarproduct_float_c` path) and with the default CPU
//! flags. Note the x86 SIMD overrides of `scalarproduct_float` are *not*
//! bit-exact with the C kernel (they reassociate into lanes / use FMA):
//! the `anlms` output measurably differs between `-cpuflags 0` and the
//! default, so only success (not output equality) is asserted across CPU
//! flag settings.
//!
//! # Regenerating
//!
//! ```text
//! # from the FFmpeg-n9.1 source root (gcc 15.2.0 MSYS2 UCRT64):
//! gcc -O2 -ffp-contract=off -I. -o harness harness.c
//! ./harness kat > kat.txt
//! ./harness raw > raw.txt
//! ```
//! then paste the two files into the constants below.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_raw_string_hashes,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::float_scalarproduct::ff_scalarproduct_float_c;

// ---------------------------------------------------------------------------
// Embedded C-harness transcripts (gcc 15.2.0, -O2 -ffp-contract=off).
// ---------------------------------------------------------------------------

/// `./harness kat` stdout: one `case <class> <len> <seed> <hex> <hexfloat>`
/// line per case (301 lines).
const KAT_CASES: &str = r#"case lcg 0 12345678 00000000 0x0.0000000000000p+0
case lcg 1 12345679 be4a61c1 -0x1.94c3820000000p-3
case lcg 2 1234567a bf3e1f20 -0x1.7c3e400000000p-1
case lcg 3 1234567b 3e5c6645 0x1.b8cc8a0000000p-3
case lcg 4 1234567c 3f11d50a 0x1.23aa140000000p-1
case lcg 5 1234567d bed64528 -0x1.ac8a500000000p-2
case lcg 7 1234567f 3f80f533 0x1.01ea660000000p+0
case lcg 8 12345680 3c13d1a0 0x1.27a3400000000p-7
case lcg 15 12345687 bf28772e -0x1.50ee5c0000000p-1
case lcg 16 12345688 bf1cd5ea -0x1.39abd40000000p-1
case lcg 17 12345689 bee9a937 -0x1.d3526e0000000p-2
case lcg 31 12345697 4066a81d 0x1.cd503a0000000p+1
case lcg 32 12345698 bf622c06 -0x1.c4580c0000000p-1
case lcg 33 12345699 3d244a00 0x1.4894000000000p-5
case lcg 63 123456b7 c02b8c19 -0x1.5718320000000p+1
case lcg 64 123456b8 bd3d1cce -0x1.7a399c0000000p-5
case lcg 65 123456b9 bec1a07d -0x1.8340fa0000000p-2
case lcg 127 123456f7 3fedd043 0x1.dba0860000000p+0
case lcg 128 123456f8 3fed699b 0x1.dad3360000000p+0
case lcg 255 12345777 c0a15d4b -0x1.42ba960000000p+2
case lcg 256 12345778 405ad0ac 0x1.b5a1580000000p+1
case lcg 257 12345779 3e9c707f 0x1.38e0fe0000000p-2
case lcg 1000 12345a60 c0aebf95 -0x1.5d7f2a0000000p+2
case lcg 4096 12346678 42082344 0x1.1046880000000p+5
case lcg_same 0 9abcdef0 00000000 0x0.0000000000000p+0
case lcg_same 1 9abcdef1 3d66db0f 0x1.cdb61e0000000p-5
case lcg_same 2 9abcdef2 3e43d363 0x1.87a6c60000000p-3
case lcg_same 3 9abcdef3 3dd14cf4 0x1.a299e80000000p-4
case lcg_same 4 9abcdef4 3f76aca8 0x1.ed59500000000p-1
case lcg_same 5 9abcdef5 3fa7c492 0x1.4f89240000000p+0
case lcg_same 7 9abcdef7 402aed9e 0x1.55db3c0000000p+1
case lcg_same 8 9abcdef8 403ddac0 0x1.7bb5800000000p+1
case lcg_same 15 9abcdeff 4053c774 0x1.a78ee80000000p+1
case lcg_same 16 9abcdf00 409e7798 0x1.3cef300000000p+2
case lcg_same 17 9abcdf01 408ed802 0x1.1db0040000000p+2
case lcg_same 31 9abcdf0f 413d6260 0x1.7ac4c00000000p+3
case lcg_same 32 9abcdf10 41448d5f 0x1.891abe0000000p+3
case lcg_same 33 9abcdf11 410b21f4 0x1.1643e80000000p+3
case lcg_same 63 9abcdf2f 41a46b07 0x1.48d60e0000000p+4
case lcg_same 64 9abcdf30 41bf0ce9 0x1.7e19d20000000p+4
case lcg_same 65 9abcdf31 419d185f 0x1.3a30be0000000p+4
case lcg_same 127 9abcdf6f 4215f8bd 0x1.2bf17a0000000p+5
case lcg_same 128 9abcdf70 4232ad84 0x1.655b080000000p+5
case lcg_same 255 9abcdfef 42b25f8c 0x1.64bf180000000p+6
case lcg_same 256 9abcdff0 42acfe36 0x1.59fc6c0000000p+6
case lcg_same 257 9abcdff1 42a7ad71 0x1.4f5ae20000000p+6
case lcg_same 1000 9abce2d8 43a793a2 0x1.4f27440000000p+8
case lcg_same 4096 9abceef0 44aec972 0x1.5d92e40000000p+10
case small 0 0badf00d 00000000 0x0.0000000000000p+0
case small 1 0badf00e 41000000 0x1.0000000000000p+3
case small 2 0badf00f 41000000 0x1.0000000000000p+3
case small 3 0badf010 40e00000 0x1.c000000000000p+2
case small 4 0badf011 c1500000 -0x1.a000000000000p+3
case small 5 0badf012 c0c00000 -0x1.8000000000000p+2
case small 7 0badf014 41700000 0x1.e000000000000p+3
case small 8 0badf015 c1200000 -0x1.4000000000000p+3
case small 15 0badf01c 40800000 0x1.0000000000000p+2
case small 16 0badf01d 41300000 0x1.6000000000000p+3
case small 17 0badf01e c1880000 -0x1.1000000000000p+4
case small 31 0badf02c c1900000 -0x1.2000000000000p+4
case small 32 0badf02d c1400000 -0x1.8000000000000p+3
case small 33 0badf02e 3f800000 0x1.0000000000000p+0
case small 63 0badf04c 41d00000 0x1.a000000000000p+4
case small 64 0badf04d c28a0000 -0x1.1400000000000p+6
case small 65 0badf04e 42b60000 0x1.6c00000000000p+6
case small 127 0badf08c 41e80000 0x1.d000000000000p+4
case small 128 0badf08d c22c0000 -0x1.5800000000000p+5
case small 255 0badf10c c28a0000 -0x1.1400000000000p+6
case small 256 0badf10d c2c60000 -0x1.8c00000000000p+6
case small 257 0badf10e 436e0000 0x1.dc00000000000p+7
case small 1000 0badf3f5 43b80000 0x1.7000000000000p+8
case small 4096 0bae000d 43e60000 0x1.cc00000000000p+8
case randbits 0 deadbeef 00000000 0x0.0000000000000p+0
case randbits 1 deadbef0 1fb6994d 0x1.6d329a0000000p-64
case randbits 2 deadbef1 00000000 0x0.0000000000000p+0
case randbits 3 deadbef2 a980a4e5 -0x1.0149ca0000000p-44
case randbits 4 deadbef3 98faebd8 -0x1.f5d7b00000000p-78
case randbits 5 deadbef4 b3cd877b -0x1.9b0ef60000000p-24
case randbits 7 deadbef6 2dbc68d3 0x1.78d1a60000000p-36
case randbits 8 deadbef7 23a7ea43 0x1.4fd4860000000p-56
case randbits 15 deadbefe 9c2f980d -0x1.5f301a0000000p-71
case randbits 16 deadbeff b9bca9c0 -0x1.7953800000000p-12
case randbits 17 deadbf00 a6d186fa -0x1.a30df40000000p-50
case randbits 31 deadbf0e 2dac8691 0x1.590d220000000p-36
case randbits 32 deadbf0f c0ebd383 -0x1.d7a7060000000p+2
case randbits 33 deadbf10 ab447bc9 -0x1.88f7920000000p-41
case randbits 63 deadbf2e 3548549e 0x1.90a93c0000000p-21
case randbits 64 deadbf2f b91f6e46 -0x1.3edc8c0000000p-13
case randbits 65 deadbf30 b7495655 -0x1.92acaa0000000p-17
case randbits 127 deadbf6e 3fe09f3d 0x1.c13e7a0000000p+0
case randbits 128 deadbf6f 3ac8eb3d 0x1.91d67a0000000p-10
case randbits 255 deadbfee c216af75 -0x1.2d5eea0000000p+5
case randbits 256 deadbfef bc61bc4e -0x1.c3789c0000000p-7
case randbits 257 deadbff0 c0cb8192 -0x1.9703240000000p+2
case randbits 1000 deadc2d7 c16d66bc -0x1.dacd780000000p+3
case randbits 4096 deadceef c1236983 -0x1.46d3060000000p+3
case denorm 0 feedface 00000000 0x0.0000000000000p+0
case denorm 1 feedfacf 002a29e2 0x1.514f100000000p-128
case denorm 2 feedfad0 0036136d 0x1.b09b680000000p-128
case denorm 3 feedfad1 801dffbd -0x1.dffbd00000000p-129
case denorm 4 feedfad2 80dfe314 -0x1.bfc6280000000p-126
case denorm 5 feedfad3 003ab344 0x1.d59a200000000p-128
case denorm 7 feedfad5 80388ce3 -0x1.c467180000000p-128
case denorm 8 feedfad6 00b6a930 0x1.6d52600000000p-126
case denorm 15 feedfadd 8040de07 -0x1.03781c0000000p-127
case denorm 16 feedfade 81d23112 -0x1.a462240000000p-124
case denorm 17 feedfadf 010fc192 0x1.1f83240000000p-125
case denorm 31 feedfaed 8051b023 -0x1.46c08c0000000p-127
case denorm 32 feedfaee 818a2cc8 -0x1.1459900000000p-124
case denorm 33 feedfaef 810dd156 -0x1.1ba2ac0000000p-125
case denorm 63 feedfb0d 01b3f7f4 0x1.67efe80000000p-124
case denorm 64 feedfb0e 807e3f5f -0x1.f8fd7c0000000p-127
case denorm 65 feedfb0f 01cba072 0x1.9740e40000000p-124
case denorm 127 feedfb4d 01e13d82 0x1.c27b040000000p-124
case denorm 128 feedfb4e 015b83d3 0x1.b707a60000000p-125
case denorm 255 feedfbcd 822b6c0b -0x1.56d8160000000p-123
case denorm 256 feedfbce 00cf2ac2 0x1.9e55840000000p-126
case denorm 257 feedfbcf 012c90b8 0x1.5921700000000p-125
case denorm 1000 feedfeb6 8294fc9b -0x1.29f9360000000p-122
case denorm 4096 feee0ace 82cdf67d -0x1.9becfa0000000p-122
case tiny 0 cafebabe 00000000 0x0.0000000000000p+0
case tiny 1 cafebabf 00000000 0x0.0000000000000p+0
case tiny 2 cafebac0 00000000 0x0.0000000000000p+0
case tiny 3 cafebac1 00000000 0x0.0000000000000p+0
case tiny 4 cafebac2 80000025 -0x1.2800000000000p-144
case tiny 5 cafebac3 00000000 0x0.0000000000000p+0
case tiny 7 cafebac5 80000afe -0x1.5fc0000000000p-138
case tiny 8 cafebac6 00000000 0x0.0000000000000p+0
case tiny 15 cafebacd 00000000 0x0.0000000000000p+0
case tiny 16 cafebace 8000001b -0x1.b000000000000p-145
case tiny 17 cafebacf 00000000 0x0.0000000000000p+0
case tiny 31 cafebadd 0000005b 0x1.6c00000000000p-143
case tiny 32 cafebade 0000027a 0x1.3d00000000000p-140
case tiny 33 cafebadf 00000001 0x1.0000000000000p-149
case tiny 63 cafebafd 80000002 -0x1.0000000000000p-148
case tiny 64 cafebafe 8000038c -0x1.c600000000000p-140
case tiny 65 cafebaff 00000088 0x1.1000000000000p-142
case tiny 127 cafebb3d 000006e8 0x1.ba00000000000p-139
case tiny 128 cafebb3e 00007179 0x1.c5e4000000000p-135
case tiny 255 cafebbbd 00001991 0x1.9910000000000p-137
case tiny 256 cafebbbe 8000104c -0x1.04c0000000000p-137
case tiny 257 cafebbbf 000107af 0x1.07af000000000p-133
case tiny 1000 cafebea6 00004635 0x1.18d4000000000p-135
case tiny 4096 cafecabe 000171ee 0x1.71ee000000000p-133
case huge 0 13572468 00000000 0x0.0000000000000p+0
case huge 1 13572469 598c348d 0x1.18691a0000000p+52
case huge 2 1357246a 5dbcf73c 0x1.79ee780000000p+60
case huge 3 1357246b 5d31d6d5 0x1.63adaa0000000p+59
case huge 4 1357246c 6e238f3b 0x1.471e760000000p+93
case huge 5 1357246d 690a9a65 0x1.1534ca0000000p+83
case huge 7 1357246f 64cdb8cd 0x1.9b719a0000000p+74
case huge 8 13572470 76876e20 0x1.0edc400000000p+110
case huge 15 13572477 731fe1f2 0x1.3fc3e40000000p+103
case huge 16 13572478 6d223198 0x1.4463300000000p+91
case huge 17 13572479 7a00aa5f 0x1.0154be0000000p+117
case huge 31 13572487 7e701708 0x1.e02e100000000p+125
case huge 32 13572488 7f800000 inf
case huge 33 13572489 7be5878a 0x1.cb0f140000000p+120
case huge 63 135724a7 7f800000 inf
case huge 64 135724a8 7f800000 inf
case huge 65 135724a9 7f800000 inf
case huge 127 135724e7 7f800000 inf
case huge 128 135724e8 7f800000 inf
case huge 255 13572567 7f800000 inf
case huge 256 13572568 7f800000 inf
case huge 257 13572569 7f800000 inf
case huge 1000 13572850 7f800000 inf
case huge 4096 13573468 7f800000 inf
case mixed 0 24681357 00000000 0x0.0000000000000p+0
case mixed 1 24681358 60c0e80d 0x1.81d01a0000000p+66
case mixed 2 24681359 7f800000 inf
case mixed 3 2468135a 7cc533ba 0x1.8a67740000000p+122
case mixed 4 2468135b 6c7328f1 0x1.e651e20000000p+89
case mixed 5 2468135c 78a2f553 0x1.45eaa60000000p+114
case mixed 7 2468135e 72cfa87c 0x1.9f50f80000000p+102
case mixed 8 2468135f 7db1a1a6 0x1.63434c0000000p+124
case mixed 15 24681366 6cc4c666 0x1.898ccc0000000p+90
case mixed 16 24681367 79d5515e 0x1.aaa2bc0000000p+116
case mixed 17 24681368 78f86264 0x1.f0c4c80000000p+114
case mixed 31 24681376 7f800000 inf
case mixed 32 24681377 7a12b13e 0x1.25627c0000000p+117
case mixed 33 24681378 7a53adb8 0x1.a75b700000000p+117
case mixed 63 24681396 7f800000 inf
case mixed 64 24681397 781c1ac9 0x1.3835920000000p+113
case mixed 65 24681398 7f800000 inf
case mixed 127 246813d6 7f800000 inf
case mixed 128 246813d7 7f800000 inf
case mixed 255 24681456 7f800000 inf
case mixed 256 24681457 7f800000 inf
case mixed 257 24681458 7f800000 inf
case mixed 1000 2468173f 7f800000 inf
case mixed 4096 24682357 7f800000 inf
case cancel 0 87654321 00000000 0x0.0000000000000p+0
case cancel 1 87654322 3f800000 0x1.0000000000000p+0
case cancel 2 87654323 00000000 0x0.0000000000000p+0
case cancel 3 87654324 3f800000 0x1.0000000000000p+0
case cancel 4 87654325 00000000 0x0.0000000000000p+0
case cancel 5 87654326 3f800000 0x1.0000000000000p+0
case cancel 7 87654328 3f800000 0x1.0000000000000p+0
case cancel 8 87654329 00000000 0x0.0000000000000p+0
case cancel 15 87654330 3f800000 0x1.0000000000000p+0
case cancel 16 87654331 00000000 0x0.0000000000000p+0
case cancel 17 87654332 3f800000 0x1.0000000000000p+0
case cancel 31 87654340 3f800000 0x1.0000000000000p+0
case cancel 32 87654341 00000000 0x0.0000000000000p+0
case cancel 33 87654342 3f800000 0x1.0000000000000p+0
case cancel 63 87654360 3f800000 0x1.0000000000000p+0
case cancel 64 87654361 00000000 0x0.0000000000000p+0
case cancel 65 87654362 3f800000 0x1.0000000000000p+0
case cancel 127 876543a0 3f800000 0x1.0000000000000p+0
case cancel 128 876543a1 00000000 0x0.0000000000000p+0
case cancel 255 87654420 3f800000 0x1.0000000000000p+0
case cancel 256 87654421 00000000 0x0.0000000000000p+0
case cancel 257 87654422 3f800000 0x1.0000000000000p+0
case cancel 1000 87654709 00000000 0x0.0000000000000p+0
case cancel 4096 87655321 00000000 0x0.0000000000000p+0
case f01 0 11111111 00000000 0x0.0000000000000p+0
case f01 1 11111112 3dcccccd 0x1.99999a0000000p-4
case f01 2 11111113 3e4ccccd 0x1.99999a0000000p-3
case f01 3 11111114 3e99999a 0x1.3333340000000p-2
case f01 4 11111115 3ecccccd 0x1.99999a0000000p-2
case f01 5 11111116 3f000000 0x1.0000000000000p-1
case f01 7 11111118 3f333334 0x1.6666680000000p-1
case f01 8 11111119 3f4cccce 0x1.99999c0000000p-1
case f01 15 11111120 3fc00002 0x1.8000040000000p+0
case f01 16 11111121 3fcccccf 0x1.99999e0000000p+0
case f01 17 11111122 3fd9999c 0x1.b333380000000p+0
case f01 31 11111130 40466663 0x1.8cccc60000000p+1
case f01 32 11111131 404cccc9 0x1.9999920000000p+1
case f01 33 11111132 4053332f 0x1.a6665e0000000p+1
case f01 63 11111150 40c99992 0x1.9333240000000p+2
case f01 64 11111151 40ccccc5 0x1.99998a0000000p+2
case f01 65 11111152 40cffff8 0x1.9ffff00000000p+2
case f01 127 11111190 414b3340 0x1.9666800000000p+3
case f01 128 11111191 414cccda 0x1.9999b40000000p+3
case f01 255 11111210 41cc0020 0x1.9800400000000p+4
case f01 256 11111211 41cccced 0x1.9999da0000000p+4
case f01 257 11111212 41cd99ba 0x1.9b33740000000p+4
case f01 1000 111114f9 42c7ff83 0x1.8fff060000000p+6
case f01 4096 11112111 43ccced2 0x1.999da40000000p+8
case ones 0 5a5a5a64 00000000 0x0.0000000000000p+0
case ones 1 5a5a5a65 3f800000 0x1.0000000000000p+0
case ones 2 5a5a5a66 40000000 0x1.0000000000000p+1
case ones 3 5a5a5a67 40400000 0x1.8000000000000p+1
case ones 4 5a5a5a68 40800000 0x1.0000000000000p+2
case ones 5 5a5a5a69 40a00000 0x1.4000000000000p+2
case ones 16 5a5a5a74 41800000 0x1.0000000000000p+4
case ones 17 5a5a5a75 41880000 0x1.1000000000000p+4
case ones 33 5a5a5a85 42040000 0x1.0800000000000p+5
case ones 256 5a5a5b64 43800000 0x1.0000000000000p+8
case zeros 0 5a5a5a65 00000000 0x0.0000000000000p+0
case zeros 1 5a5a5a66 00000000 0x0.0000000000000p+0
case zeros 2 5a5a5a67 00000000 0x0.0000000000000p+0
case zeros 3 5a5a5a68 00000000 0x0.0000000000000p+0
case zeros 4 5a5a5a69 00000000 0x0.0000000000000p+0
case zeros 5 5a5a5a6a 00000000 0x0.0000000000000p+0
case zeros 16 5a5a5a75 00000000 0x0.0000000000000p+0
case zeros 17 5a5a5a76 00000000 0x0.0000000000000p+0
case zeros 33 5a5a5a86 00000000 0x0.0000000000000p+0
case zeros 256 5a5a5b65 00000000 0x0.0000000000000p+0
case negzeros 0 5a5a5a66 00000000 0x0.0000000000000p+0
case negzeros 1 5a5a5a67 00000000 0x0.0000000000000p+0
case negzeros 2 5a5a5a68 00000000 0x0.0000000000000p+0
case negzeros 3 5a5a5a69 00000000 0x0.0000000000000p+0
case negzeros 4 5a5a5a6a 00000000 0x0.0000000000000p+0
case negzeros 5 5a5a5a6b 00000000 0x0.0000000000000p+0
case negzeros 16 5a5a5a76 00000000 0x0.0000000000000p+0
case negzeros 17 5a5a5a77 00000000 0x0.0000000000000p+0
case negzeros 33 5a5a5a87 00000000 0x0.0000000000000p+0
case negzeros 256 5a5a5b66 00000000 0x0.0000000000000p+0
case inf 0 5a5a5a67 00000000 0x0.0000000000000p+0
case inf 1 5a5a5a68 7f800000 inf
case inf 2 5a5a5a69 7f800000 inf
case inf 3 5a5a5a6a 7f800000 inf
case inf 4 5a5a5a6b 7f800000 inf
case inf 5 5a5a5a6c 7f800000 inf
case inf 16 5a5a5a77 7f800000 inf
case inf 17 5a5a5a78 7f800000 inf
case inf 33 5a5a5a88 7f800000 inf
case inf 256 5a5a5b67 7f800000 inf
case neginf 0 5a5a5a68 00000000 0x0.0000000000000p+0
case neginf 1 5a5a5a69 ff800000 -inf
case neginf 2 5a5a5a6a ff800000 -inf
case neginf 3 5a5a5a6b ff800000 -inf
case neginf 4 5a5a5a6c ff800000 -inf
case neginf 5 5a5a5a6d ff800000 -inf
case neginf 16 5a5a5a78 ff800000 -inf
case neginf 17 5a5a5a79 ff800000 -inf
case neginf 33 5a5a5a89 ff800000 -inf
case neginf 256 5a5a5b68 ff800000 -inf
case infmix 0 5a5a5a69 00000000 0x0.0000000000000p+0
case infmix 1 5a5a5a6a 7f800000 inf
case infmix 2 5a5a5a6b 7f800000 inf
case infmix 3 5a5a5a6c 7f800000 inf
case infmix 4 5a5a5a6d 7f800000 inf
case infmix 5 5a5a5a6e 7f800000 inf
case infmix 16 5a5a5a79 7f800000 inf
case infmix 17 5a5a5a7a 7f800000 inf
case infmix 33 5a5a5a8a 7f800000 inf
case infmix 256 5a5a5b69 7f800000 inf
case special 16 5a5a5a7a 40000000 0x1.0000000000000p+1
"#;

/// `./harness raw` stdout: one
/// `raw <class> <len> <seed> <v1-hex> <v2-hex> <hex> <hexfloat>` line per
/// case (17 lines), with the full input vectors as hex.
const RAW_FIXTURES: &str = r#"raw lcg 7 1234567f 3f6be9e4bdf24bb33ebcb325be0c2b263ed73a2f3f1b227e3e4faa6c 3f5f75cebf649c2c3e7482723f391f0cbe39eec13eca0e39be895e22 3f80f533 0x1.01ea660000000p+0
raw lcg_same 8 9abcdef8 3e78a8b03f38c0f63f3e50dbbe9e8a693f3af74a3f3e442fbd7a447fbf4e2bc5 3e78a8b03f38c0f63f3e50dbbe9e8a693f3af74a3f3e442fbd7a447fbf4e2bc5 403ddac0 0x1.7bb5800000000p+1
raw small 5 0badf012 3f8000004000000040800000c0000000c0400000 c0800000c0400000408000000000000040800000 c0c00000 -0x1.8000000000000p+2
raw randbits 9 deadbef8 0ae45aea27f6fda0977a4f269df314fc35b308a2a4f037980169635eaaef61743c6b7b5a 8c7d051ba496d5090a6a8407037605951b09513384a142619e53789f2483376d0857464b 1120d29f 0x1.41a53e0000000p-93
raw denorm 8 feedfad6 005bf43d005fa878002251778041806a0046b4c18064072c002ad89b000cb53e 3f8000003f8000003f8000003f8000003f8000003f8000003f8000003f800000 00b6a930 0x1.6d52600000000p-126
raw tiny 4 cafebac2 18072b44050172aa9c6ea76085797ae6 828dcd7d819957db1a9e21c98de47ac7 80000025 -0x1.2800000000000p-144
raw huge 4 1357246c 4eead4db4190803f5951cfe358b0e7c7 55bd61c55a1376c94aaffa0d54ecaf91 6e238f3b 0x1.471e760000000p+93
raw mixed 9 24681360 40502f3f19cceee35ce676c711bf2aeb4e0daf4f05c0e7f34363f8d71dc245fb624b735f 6401fdc9431b710d43ac169152d7f25550a1485941ac9c9d61c4b3213e9e8fe54a5d76e9 6d3002e2 0x1.6005c40000000p+91
raw cancel 6 87654327 3f8000003f8000003f8000003f8000003f8000003f800000 3f800000bf8000003f800000bf8000003f800000bf800000 00000000 0x0.0000000000000p+0
raw f01 6 11111117 3f8000003f8000003f8000003f8000003f8000003f800000 3dcccccd3dcccccd3dcccccd3dcccccd3dcccccd3dcccccd 3f19999a 0x1.3333340000000p-1
raw ones 16 5a5a5a74 3f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f800000 3f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f800000 41800000 0x1.0000000000000p+4
raw zeros 3 5a5a5a68 000000000000000000000000 000000000000000000000000 00000000 0x0.0000000000000p+0
raw negzeros 3 5a5a5a69 800000008000000080000000 800000008000000080000000 00000000 0x0.0000000000000p+0
raw inf 4 5a5a5a6b 7f8000007f8000007f8000007f800000 3f8000003f8000003f8000003f800000 7f800000 inf
raw neginf 4 5a5a5a6c ff800000ff800000ff800000ff800000 3f8000003f8000003f8000003f800000 ff800000 -inf
raw infmix 5 5a5a5a6e 7f8000003f8000007f8000003f8000007f800000 3f8000003f8000003f8000003f8000003f800000 7f800000 inf
raw special 16 5a5a5a7a 3f800000bf8000003f000000bf0000003dcccccdbdcccccd0da242608da242607f7fffffff7fffff008000008080000000000000800000003eaaaaab40400000 3f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f8000003f800000404000003eaaaaab 40000000 0x1.0000000000000p+1
"#;

// ---------------------------------------------------------------------------
// Mirror of the C harness (same LCG, same value classes, same draw order).
// ---------------------------------------------------------------------------

/// The harness LCG: `s = s * 1664525 + 1013904223` (Numerical Recipes).
fn lcg_next(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *s
}

/// `rand_small()`: `(float)(int32_t)rng() / 2^31`, i.e. `[-1, 1)`.
fn rand_small(s: &mut u32) -> f32 {
    (lcg_next(s) as i32) as f32 / 2_147_483_648.0
}

/// `rand_bits()`: random sign/mantissa, exponent field 0..=130 (finite).
fn rand_bits(s: &mut u32) -> f32 {
    let sign = lcg_next(s) & 0x8000_0000;
    let mant = lcg_next(s) & 0x007F_FFFF;
    let exp = lcg_next(s) % 131;
    f32::from_bits(sign | (exp << 23) | mant)
}

/// `rand_denorm()`: random denormal / +-0 (exponent field 0).
fn rand_denorm(s: &mut u32) -> f32 {
    f32::from_bits(lcg_next(s) & 0x807F_FFFF)
}

/// `rand_exp_signed(lo, hi)`: random sign/mantissa, exponent field in
/// `[lo, hi]`.
fn rand_exp_signed(s: &mut u32, lo: u32, hi: u32) -> f32 {
    let sign = lcg_next(s) & 0x8000_0000;
    let mant = lcg_next(s) & 0x007F_FFFF;
    let exp = lo + lcg_next(s) % (hi - lo + 1);
    f32::from_bits(sign | (exp << 23) | mant)
}

/// `rand_exp_pos(lo, hi)`: positive, exponent field in `[lo, hi]`.
fn rand_exp_pos(s: &mut u32, lo: u32, hi: u32) -> f32 {
    let mant = lcg_next(s) & 0x007F_FFFF;
    let exp = lo + lcg_next(s) % (hi - lo + 1);
    f32::from_bits((exp << 23) | mant)
}

/// Value classes of the C harness `fill()` switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Lcg,
    LcgSame,
    Small,
    RandBits,
    Denorm,
    Tiny,
    Huge,
    Mixed,
    Cancel,
    F01,
    Ones,
    Zeros,
    NegZeros,
    Inf,
    NegInf,
    InfMix,
    Special,
}

impl Class {
    fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "lcg" => Self::Lcg,
            "lcg_same" => Self::LcgSame,
            "small" => Self::Small,
            "randbits" => Self::RandBits,
            "denorm" => Self::Denorm,
            "tiny" => Self::Tiny,
            "huge" => Self::Huge,
            "mixed" => Self::Mixed,
            "cancel" => Self::Cancel,
            "f01" => Self::F01,
            "ones" => Self::Ones,
            "zeros" => Self::Zeros,
            "negzeros" => Self::NegZeros,
            "inf" => Self::Inf,
            "neginf" => Self::NegInf,
            "infmix" => Self::InfMix,
            "special" => Self::Special,
            _ => return None,
        })
    }
}

/// `special_v1[16]` from the C harness (fixed hand-written pattern).
///
/// NB: C `FLT_MIN` is the smallest *positive normal*; the Rust equivalent
/// is [`f32::MIN_POSITIVE`], NOT [`f32::MIN`] (which is `-f32::MAX`).
const SPECIAL_V1: [f32; 16] = [
    1.0, -1.0, 0.5, -0.5, 0.1, -0.1, 1e-30, -1e-30,
    f32::MAX, -f32::MAX, f32::MIN_POSITIVE, -f32::MIN_POSITIVE,
    0.0, -0.0, 1.0 / 3.0, 3.0,
];

/// `special_v2[16]` from the C harness.
const SPECIAL_V2: [f32; 16] = [
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0 / 3.0,
];

/// Mirror of the C harness `fill()`: generates `v1`/`v2` for `len`
/// elements, drawing from `state` in exactly the C order.
fn fill(cls: Class, len: usize, state: &mut u32) -> (Vec<f32>, Vec<f32>) {
    let mut v1 = Vec::with_capacity(len);
    let mut v2 = Vec::with_capacity(len);
    for i in 0..len {
        let (a, b) = match cls {
            Class::Lcg => (rand_small(state), rand_small(state)),
            Class::LcgSame => {
                let x = rand_small(state);
                (x, x)
            }
            Class::Small => (
                ((lcg_next(state) % 9) as i32 - 4) as f32,
                ((lcg_next(state) % 9) as i32 - 4) as f32,
            ),
            Class::RandBits => (rand_bits(state), rand_bits(state)),
            Class::Denorm => (rand_denorm(state), 1.0),
            Class::Tiny => (
                rand_exp_signed(state, 1, 60),
                rand_exp_signed(state, 1, 60),
            ),
            Class::Huge => (
                rand_exp_pos(state, 120, 200),
                rand_exp_pos(state, 120, 200),
            ),
            Class::Mixed => {
                let a = if i & 1 == 1 {
                    rand_exp_pos(state, 1, 60)
                } else {
                    rand_exp_pos(state, 120, 200)
                };
                let b = rand_exp_pos(state, 120, 200);
                (a, b)
            }
            Class::Cancel => (1.0, if i & 1 == 1 { -1.0 } else { 1.0 }),
            Class::F01 => (1.0, 0.1),
            Class::Ones => (1.0, 1.0),
            Class::Zeros => (0.0, 0.0),
            Class::NegZeros => (-0.0, -0.0),
            Class::Inf => (f32::INFINITY, 1.0),
            Class::NegInf => (f32::NEG_INFINITY, 1.0),
            Class::InfMix => (if i & 1 == 1 { 1.0 } else { f32::INFINITY }, 1.0),
            Class::Special => (SPECIAL_V1[i], SPECIAL_V2[i]),
        };
        v1.push(a);
        v2.push(b);
    }
    (v1, v2)
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Decode a hex string of 8-digit f32 bit patterns (the C harness prints
/// each `float` as its `%08x` u32 bit pattern, most-significant digit
/// first).
fn f32_vec_from_hex(s: &str) -> Vec<f32> {
    assert_eq!(s.len() % 8, 0, "hex length not a multiple of 8: {s}");
    (0..s.len() / 8)
        .map(|i| {
            f32::from_bits(u32::from_str_radix(&s[i * 8..i * 8 + 8], 16).unwrap())
        })
        .collect()
}

/// Walk PATH for a real ffmpeg/ffprobe, skipping the workspace's own Rust
/// build (whose `-version` output mentions "rustmpeg").
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for cand in [dir.join(format!("{name}.exe")), dir.join(name)] {
            if !cand.is_file() {
                continue;
            }
            let out = Command::new(&cand).arg("-version").output();
            if let Ok(out) = out {
                let s = String::from_utf8_lossy(&out.stdout).to_string()
                    + &String::from_utf8_lossy(&out.stderr);
                if s.to_lowercase().contains("rustmpeg") {
                    continue;
                }
            }
            return Some(cand);
        }
    }
    None
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_float_scalarproduct_{tag}_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ---------------------------------------------------------------------------
// C-harness KATs
// ---------------------------------------------------------------------------

/// The 17 raw fixtures: the mirror must reproduce the embedded input
/// bytes exactly, and the port must reproduce the C result bit for bit.
#[test]
fn raw_fixtures_match_c_harness() {
    let mut checked = 0usize;
    for line in RAW_FIXTURES.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        assert_eq!(it.next().unwrap(), "raw", "bad RAW line: {line}");
        let cls = Class::from_name(it.next().unwrap()).unwrap_or_else(|| panic!("bad class: {line}"));
        let len: usize = it.next().unwrap().parse().unwrap();
        let seed = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let v1_hex = it.next().unwrap();
        let v2_hex = it.next().unwrap();
        let want = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let _hexfloat = it.next().unwrap();
        assert!(it.next().is_none(), "trailing fields: {line}");

        // (a) the mirror must reproduce the embedded input bytes exactly
        let mut state = seed;
        let (mv1, mv2) = fill(cls, len, &mut state);
        let want_v1 = f32_vec_from_hex(v1_hex);
        let want_v2 = f32_vec_from_hex(v2_hex);
        assert_eq!(mv1.len(), len, "mirror v1 length: {line}");
        assert_eq!(mv2.len(), len, "mirror v2 length: {line}");
        for i in 0..len {
            assert_eq!(
                mv1[i].to_bits(),
                want_v1[i].to_bits(),
                "mirror v1[{i}] class={cls:?} len={len} seed={seed:08x}"
            );
            assert_eq!(
                mv2[i].to_bits(),
                want_v2[i].to_bits(),
                "mirror v2[{i}] class={cls:?} len={len} seed={seed:08x}"
            );
        }

        // (b) the port must reproduce the C result bit for bit
        let got = ff_scalarproduct_float_c(&want_v1, &want_v2, len).to_bits();
        assert_eq!(
            got, want,
            "RAW mismatch class={cls:?} len={len} seed={seed:08x}"
        );
        checked += 1;
    }
    assert_eq!(checked, 17, "RAW fixture count");
}

/// The 301-case KAT battery: mirror the LCG/value classes, call the port,
/// compare the exact f32 bit pattern.
#[test]
fn kat_cases_match_c_harness() {
    let mut checked = 0usize;
    for line in KAT_CASES.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        assert_eq!(it.next().unwrap(), "case", "bad KAT line: {line}");
        let cls = Class::from_name(it.next().unwrap()).unwrap_or_else(|| panic!("bad class: {line}"));
        let len: usize = it.next().unwrap().parse().unwrap();
        let seed = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let want = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let _hexfloat = it.next().unwrap();
        assert!(it.next().is_none(), "trailing fields: {line}");

        let mut state = seed;
        let (v1, v2) = fill(cls, len, &mut state);
        let got = ff_scalarproduct_float_c(&v1, &v2, len).to_bits();
        assert_eq!(
            got, want,
            "KAT mismatch class={cls:?} len={len} seed={seed:08x}"
        );
        checked += 1;
    }
    assert_eq!(checked, 301, "KAT case count");
}

/// The fixed special pattern sums to exactly 2.0 (`0x40000000`).
#[test]
fn special_pattern_is_exactly_two() {
    let mut state = 0x5A5A_5A7A;
    let (v1, v2) = fill(Class::Special, 16, &mut state);
    let got = ff_scalarproduct_float_c(&v1, &v2, 16);
    assert_eq!(got.to_bits(), 0x4000_0000);
    assert_eq!(got, 2.0);
}

// ---------------------------------------------------------------------------
// edge cases (Rust-side)
// ---------------------------------------------------------------------------

#[test]
fn edge_cases() {
    // len 0 -> +0.0
    assert_eq!(ff_scalarproduct_float_c(&[1.0], &[1.0], 0).to_bits(), 0);
    // empty slices
    assert_eq!(ff_scalarproduct_float_c(&[], &[], 0).to_bits(), 0);
    // self dot (aliasing v1 == v2)
    let a = [1.5f32, -2.25, 0.125];
    let self_dot = ff_scalarproduct_float_c(&a, &a, 3);
    assert_eq!(self_dot.to_bits(), (1.5f32 * 1.5 + 2.25 * 2.25 + 0.125 * 0.125).to_bits());
    // commutativity
    let b = [0.5f32, 4.0, -8.0];
    assert_eq!(
        ff_scalarproduct_float_c(&a, &b, 3).to_bits(),
        ff_scalarproduct_float_c(&b, &a, 3).to_bits()
    );
    // all -0.0 -> +0.0
    let z = [-0.0f32; 4];
    assert_eq!(ff_scalarproduct_float_c(&z, &z, 4).to_bits(), 0);
    // NaN input -> NaN result (bit-exactness not asserted, see module docs)
    let n = [f32::NAN, 1.0];
    assert!(ff_scalarproduct_float_c(&n, &[1.0, 1.0], 2).is_nan());
    // inf * 1.0 = inf
    let inf = [f32::INFINITY, 1.0];
    assert_eq!(
        ff_scalarproduct_float_c(&inf, &[1.0, 1.0], 2).to_bits(),
        0x7f80_0000
    );
    // -inf * 1.0 = -inf
    let ninf = [f32::NEG_INFINITY, 1.0];
    assert_eq!(
        ff_scalarproduct_float_c(&ninf, &[1.0, 1.0], 2).to_bits(),
        0xff80_0000
    );
    // denormal accumulation (exact, in denormal ulps)
    let d = [f32::from_bits(1), f32::from_bits(2), f32::from_bits(3)];
    assert_eq!(
        ff_scalarproduct_float_c(&d, &[1.0f32; 3], 3).to_bits(),
        6
    );
    // FLT_MAX * FLT_MAX overflows to +inf
    let h = [f32::from_bits(0x7f7f_ffff), f32::from_bits(0x7f7f_ffff)];
    assert_eq!(
        ff_scalarproduct_float_c(&h, &h, 2).to_bits(),
        0x7f80_0000
    );
}

/// C does not bounds-check; Rust panics where C would read out of bounds.
#[test]
#[should_panic(expected = "index out of bounds")]
fn short_v1_panics() {
    let _ = ff_scalarproduct_float_c(&[1.0f32], &[1.0f32], 2);
}

/// C does not bounds-check; Rust panics where C would read out of bounds.
#[test]
#[should_panic(expected = "index out of bounds")]
fn short_v2_panics() {
    let _ = ff_scalarproduct_float_c(&[1.0f32; 2], &[1.0f32], 2);
}

// ---------------------------------------------------------------------------
// real ffmpeg / ffprobe 9.1 consumers
// ---------------------------------------------------------------------------

/// `ff_scalarproduct_float_c` has no direct CLI surface; exercise the
/// consumers that reach it through `fdsp->scalarproduct_float` (anlms,
/// aap, AAC-encoder PNS) with the real 9.1 build.
#[test]
fn real_ffmpeg_91_consumers() {
    let Some(ffmpeg) = find_tool("ffmpeg") else {
        eprintln!("SKIP: ffmpeg not found on PATH");
        return;
    };
    let Some(ffprobe) = find_tool("ffprobe") else {
        eprintln!("SKIP: ffprobe not found on PATH");
        return;
    };

    // 1. the oracle build is ffmpeg 9.1
    let ver = Command::new(&ffmpeg)
        .arg("-version")
        .output()
        .expect("ffmpeg -version");
    let ver = String::from_utf8_lossy(&ver.stdout).to_string();
    let first = ver.lines().next().unwrap_or_default();
    assert!(
        first.contains("9.1"),
        "unexpected ffmpeg version: {first}"
    );

    let tmp = temp_dir("consumers");

    // 2. anlms / aap: fdsp->scalarproduct_float consumers. -cpuflags 0
    //    forces the C ff_scalarproduct_float_c path; the default run uses
    //    the x86 SIMD override (NOT bit-exact with C, so the two outputs
    //    may differ - only success is asserted).
    let run_filter = |filter: &str, cpuflags: Option<&str>| -> bool {
        let mut cmd = Command::new(&ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        if let Some(f) = cpuflags {
            cmd.args(["-cpuflags", f]);
        }
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1:sample_rate=48000",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=0.1:sample_rate=48000",
            "-filter_complex",
            &format!("[0:a][1:a]{filter}=order=16:mu=0.5[out]"),
            "-map",
            "[out]",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-",
        ]);
        let out = cmd.output().expect("filter run");
        out.status.success() && !out.stdout.is_empty()
    };
    for filter in ["anlms", "aap"] {
        assert!(
            run_filter(filter, Some("0")),
            "{filter} -cpuflags 0 failed"
        );
        assert!(
            run_filter(filter, None),
            "{filter} default cpuflags failed"
        );
    }

    // 3. native AAC encoder PNS path (aaccoder.c:
    //    fdsp->scalarproduct_float(PNS, PNS, swb_sizes[g]); -aac_pns
    //    defaults to true). PNS is provably exercised: -aac_pns 0 changes
    //    the encoded bytes.
    let encode = |pns: bool, path: &std::path::Path| {
        let mut cmd = Command::new(&ffmpeg);
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cpuflags",
            "0",
            "-f",
            "lavfi",
            "-i",
            "anoisesrc=color=pink:duration=0.2:sample_rate=48000:amplitude=0.5",
            "-c:a",
            "aac",
            "-b:a",
            "24k",
        ]);
        if !pns {
            cmd.args(["-aac_pns", "0"]);
        }
        cmd.arg("-y").arg(path);
        let out = cmd.output().expect("aac encode");
        assert!(
            out.status.success(),
            "aac encode pns={pns}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    let pns_on = tmp.join("pns_on.aac");
    let pns_off = tmp.join("pns_off.aac");
    encode(true, &pns_on);
    encode(false, &pns_off);
    let on = std::fs::read(&pns_on).unwrap();
    let off = std::fs::read(&pns_off).unwrap();
    assert!(!on.is_empty(), "empty AAC output");
    assert_ne!(
        on, off,
        "PNS path not exercised (-aac_pns 0 changed nothing)"
    );

    // 4. ffprobe reads the ADTS stream back.
    let probe = Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "default=nw=1",
        ])
        .arg(&pns_on)
        .output()
        .expect("ffprobe");
    assert!(
        probe.status.success(),
        "ffprobe: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let text = String::from_utf8_lossy(&probe.stdout);
    assert!(text.contains("codec_name=aac"), "ffprobe: {text}");
    assert!(text.contains("sample_rate=48000"), "ffprobe: {text}");
    assert!(text.contains("channels=1"), "ffprobe: {text}");

    let _ = std::fs::remove_dir_all(&tmp);
}
