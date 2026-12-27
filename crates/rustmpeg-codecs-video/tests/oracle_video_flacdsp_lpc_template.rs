//! Oracle tests for `libavcodec/flacdsp_lpc_template.c` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! The LPC-encode kernels are internal DSP building blocks: the
//! `ffmpeg` / `ffprobe` CLI exposes no surface that calls them directly
//! (they are the FLAC *encoder*'s residual computation, reachable only
//! through a full encode).  The primary differential oracle is therefore
//! a gcc-compiled C harness that `#include`s the **verbatim** release/9.1
//! `libavcodec/flacdsp_lpc_template.c` with only `libavutil/common.h` and
//! `libavcodec/mathops.h` stubbed (bodies copied verbatim; `CONFIG_SMALL =
//! 0`; `SAMPLE_SIZE` 16/32 instantiated exactly like `flacencdsp.c`),
//! built with `gcc -O2 -fwrapv`.
//!
//! * `ORACLE_TRANSCRIPT` - 788 digest lines covering both `SAMPLE_SIZE`
//!   instantiations, the dispatch entry points (`flac_lpc_encode_c_16/32`)
//!   and the raw unrolled kernels (`lpc_encode_unrolled_16/32`) with
//!   explicit `big` flags (including the switch combinations the
//!   dispatcher never selects: `big = true` with order < 9, `big = false`
//!   with order > 8, order 0 and order 33), orders 0..=33, lengths 0..=80
//!   (even and odd `len - order` tails), shifts 0..=63 (the well-defined
//!   range per sample size), full-range and FLAC-realistic coefficients
//!   and samples.  Each line is
//!   `<params> ifnv=<FNV-1a 64 of the input buffers> fnv=<FNV-1a 64 of the whole dst buffer, sentinel tail included> b0=<first 8 bytes> last=<last 8 bytes>`.
//!   The Rust test regenerates every case's inputs from the per-case LCG
//!   seed (the parameters are printed, so regeneration is self-checking)
//!   and compares all digests.
//! * `RAW_FIXTURES` - 28 full byte-exact cases (16 regenerated sweep
//!   cases + 12 hand-picked edge cases: `INT32_MIN`/`INT32_MAX` coefs and
//!   samples, 32-bit saturation to `INT32_MIN`/`INT32_MAX`, 16-bit
//!   wrapping, order 0/33 no-case copies, fixed predictors, odd tails).
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_ffmpeg_91_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`,
//! skips any binary whose `-version` mentions `rustmpeg` (the workspace's
//! own CLI can shadow the system one), and uses the real 9.1 build for
//! everything the CLI *can* check:
//!
//! * version + `flac` encoder/decoder presence;
//! * a lossless round trip (deterministic PCM -> WAV -> FLAC -> raw PCM);
//! * a **bit-exact differential against the real encoder**: the test
//!   parses the FLAC frames produced by the oracle binary (frame header,
//!   LPC subframes, partitioned Rice residuals - a minimal standalone
//!   port of `flacdec.c`'s `decode_subframe_lpc` / `decode_residuals` /
//!   `get_sr_golomb_flac`), reconstructs the encoder's input samples, and
//!   requires `flac_lpc_encode_c_16` / `flac_lpc_encode_c_32` to
//!   reproduce the bitstream residuals exactly, for two encodes
//!   (`-lpc_coeff_precision 8` selects the 16-bit path for every order;
//!   the default precision 15 selects the 32-bit path for order >= 4).
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -I. -o harness harness.c   # harness.c #includes the
//!                                             # verbatim FFmpeg sources
//! ./harness          > transcript.txt         # 788 digest lines
//! ./harness raw      > raw.txt                # 28 raw hex lines
//! ```
//! then paste the two files into the constants below.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::uninlined_format_args
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Sentinel tail past the exact C access pattern (matches `PAD`).
const PAD: usize = 8;
/// Coefficient buffer size (matches `MAXORD`).
const MAXORD: usize = 40;

/// FNV-1a 64, as in the C harness.
fn fnv1a(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(1_099_511_628_211);
    }
}

/// FNV-1a 64 over two i32 buffers (little-endian bytes), as in the C
/// harness's `fnv1a2`.
fn fnv1a2_i32(a: &[i32], b: &[i32]) -> u64 {
    let mut h = 1_469_598_103_934_665_603u64;
    for &x in a {
        fnv1a(&mut h, &x.to_le_bytes());
    }
    for &x in b {
        fnv1a(&mut h, &x.to_le_bytes());
    }
    h
}

/// 32-bit LCG, as in the C harness's `lcg`.
fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// Per-case seed, as in the C harness's `emit`.
fn case_seed(case_no: u32) -> u32 {
    0x1234_5678u32.wrapping_add(case_no.wrapping_mul(0x9E37_79B9))
}

/// Mirror of the C harness's `fill_case`: mode 0 fills full-range LCG
/// samples/coefs, mode 1 fills FLAC-realistic values (16-bit samples,
/// 15-bit coefs).  `smp` must hold `need_len(len, order) + PAD` elements,
/// `coefs` must hold `MAXORD`.
fn fill_case(len: usize, order: usize, seed: u32, mode: u32, smp: &mut [i32], coefs: &mut [i32]) {
    let need = rustmpeg_codecs_video::flacdsp_lpc_template::need_len(len, order);
    let mut st = seed;
    for x in &mut smp[..need + PAD] {
        let v = lcg(&mut st);
        *x = if mode != 0 { (v >> 16) as i32 } else { v as i32 };
    }
    for x in &mut coefs[..MAXORD] {
        let v = lcg(&mut st);
        *x = if mode != 0 {
            ((v % 32768) as i32) - 16384
        } else {
            v as i32
        };
    }
}

/// Run the Rust kernel for one transcript case.  `unrolled == 0` calls the
/// dispatch entry point, `unrolled == 1` the raw unrolled kernel with the
/// explicit `big` flag.
fn run_kernel(
    ss: u32,
    big: u32,
    unrolled: u32,
    res: &mut [i32],
    smp: &[i32],
    len: usize,
    order: usize,
    coefs: &[i32],
    shift: u32,
) {
    if unrolled == 0 {
        if ss == 16 {
            rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_16(
                res, smp, len, order, coefs, shift,
            );
        } else {
            rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_32(
                res, smp, len, order, coefs, shift,
            );
        }
    } else if ss == 16 {
        rustmpeg_codecs_video::flacdsp_lpc_template::lpc_encode_unrolled_16(
            res,
            smp,
            len,
            order,
            coefs,
            shift,
            big != 0,
        );
    } else {
        rustmpeg_codecs_video::flacdsp_lpc_template::lpc_encode_unrolled_32(
            res,
            smp,
            len,
            order,
            coefs,
            shift,
            big != 0,
        );
    }
}

/// Parse one `<key>=<value>` transcript/raw line into a map.
fn parse_params(line: &str) -> std::collections::HashMap<String, String> {
    let mut map = std::collections::HashMap::new();
    for tok in line.split(' ') {
        if let Some((k, v)) = tok.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn param<'a>(map: &'a std::collections::HashMap<String, String>, key: &str) -> &'a str {
    map.get(key).unwrap_or_else(|| panic!("missing parameter {key} in {map:?}"))
}

fn param_u32(map: &std::collections::HashMap<String, String>, key: &str) -> u32 {
    param(map, key).parse().unwrap_or_else(|_| panic!("bad {key}"))
}

fn param_usize(map: &std::collections::HashMap<String, String>, key: &str) -> usize {
    param_u32(map, key) as usize
}

/// Parse a run of 8-hex-digit little-endian i32 values (the C harness
/// prints each i32 as `%08x` of its `uint32_t` bit pattern).
fn unhex_i32(hex: &str) -> Vec<i32> {
    assert_eq!(hex.len() % 8, 0, "i32 hex run length");
    (0..hex.len() / 8)
        .map(|i| u32::from_str_radix(&hex[i * 8..i * 8 + 8], 16).unwrap() as i32)
        .collect()
}

/// The 788-case digest transcript produced by the C harness.
const ORACLE_TRANSCRIPT: &str = r"ss=16 c=0 o=0 l=0 sh=0 b=0 m=0 u=0 ifnv=71b77635553e3d55 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=1 o=0 l=0 sh=15 b=0 m=0 u=0 ifnv=81f4ad5a73b5623e fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=2 o=0 l=1 sh=0 b=0 m=0 u=0 ifnv=2630df5103f2faed fnv=160793cd7b541ba6 b0=41f00682ac0cdc10 last=a5a5a5a5a5a5a5a5
ss=16 c=3 o=0 l=1 sh=15 b=0 m=0 u=0 ifnv=cff8c331b13285d8 fnv=98435f6ecd00ab42 b0=a6d46888cde3b1b2 last=a5a5a5a5a5a5a5a5
ss=16 c=4 o=0 l=2 sh=0 b=0 m=0 u=0 ifnv=c434b1e84da77b2e fnv=df8c40b6963e8150 b0=0bb9ca8eeeba8754 last=a5a5a5a5a5a5a5a5
ss=16 c=5 o=0 l=2 sh=15 b=0 m=0 u=0 ifnv=2c3a4ed795cfbc78 fnv=2294e63155d85815 b0=709d2c950f925df6 last=a5a5a5a5a5a5a5a5
ss=16 c=6 o=0 l=64 sh=0 b=0 m=0 u=0 ifnv=f1ec5f7aa380e11b fnv=cc70a7eb90ae0623 b0=d5818e9b30693398 last=a5a5a5a5a5a5a5a5
ss=16 c=7 o=0 l=64 sh=15 b=0 m=0 u=0 ifnv=fcccf803af10cc36 fnv=bf06e1997b8d8ba2 b0=3a66f0a15140093a last=a5a5a5a5a5a5a5a5
ss=16 c=8 o=1 l=1 sh=0 b=0 m=0 u=0 ifnv=b4d8e7d4c131b3f7 fnv=fb6d3a581b4f9090 b0=9f4a52a8a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=9 o=1 l=1 sh=15 b=0 m=0 u=0 ifnv=3d3843d6e26bd6ab fnv=bc2dbe24b23f5e50 b0=042fb4aea5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=10 o=1 l=2 sh=0 b=0 m=0 u=0 ifnv=64c199d437ae711c fnv=2e5a7c4b31065a5f b0=691316b596494de3 last=a5a5a5a5a5a5a5a5
ss=16 c=11 o=1 l=2 sh=15 b=0 m=0 u=0 ifnv=bc33f7f1d78bea2a fnv=e77031c2cab191c9 b0=cef777bb2d7f61c1 last=a5a5a5a5a5a5a5a5
ss=16 c=12 o=1 l=3 sh=0 b=0 m=0 u=0 ifnv=fa096da2a73658a5 fnv=2f2d45250b827506 b0=33dcd9c13644d795 last=a5a5a5a5a5a5a5a5
ss=16 c=13 o=1 l=3 sh=15 b=0 m=0 u=0 ifnv=efc34b72b517fe66 fnv=5283f1bf76a7a24b b0=98c03bc85b5b0c05 last=a5a5a5a5a5a5a5a5
ss=16 c=14 o=1 l=64 sh=0 b=0 m=0 u=0 ifnv=3ef8ca41b76d10a8 fnv=9610deb1e133960f b0=fda49dce98d80991 last=a5a5a5a5a5a5a5a5
ss=16 c=15 o=1 l=64 sh=15 b=0 m=0 u=0 ifnv=d4b8c004694ed151 fnv=2ab28dae8a8bf0cd b0=6289ffd4bdbab748 last=a5a5a5a5a5a5a5a5
ss=16 c=16 o=2 l=2 sh=0 b=0 m=0 u=0 ifnv=ba7024583e561beb fnv=698820a1c17a2676 b0=c76d61db7ad08dea last=a5a5a5a5a5a5a5a5
ss=16 c=17 o=2 l=2 sh=15 b=0 m=0 u=0 ifnv=20218a869e5adbe5 fnv=bd4b5291297228bc b0=2c52c3e19ba7638c last=a5a5a5a5a5a5a5a5
ss=16 c=18 o=2 l=3 sh=0 b=0 m=0 u=0 ifnv=0d1960cf68663582 fnv=b46249c68e35dcd0 b0=913625e8bc7e392e last=a5a5a5a5a5a5a5a5
ss=16 c=19 o=2 l=3 sh=15 b=0 m=0 u=0 ifnv=ea9cf668089762f7 fnv=e20b994bff1b5218 b0=f61a87eedd550fd0 last=a5a5a5a5a5a5a5a5
ss=16 c=20 o=2 l=4 sh=0 b=0 m=0 u=0 ifnv=8115152c6c2a894a fnv=23d83064653dfb7f b0=5bffe8f4fe2ce571 last=a5a5a5a5a5a5a5a5
ss=16 c=21 o=2 l=4 sh=15 b=0 m=0 u=0 ifnv=136e23e97941a47b fnv=32ccb59af8aeeaba b0=c0e34afb1f04bb13 last=a5a5a5a5a5a5a5a5
ss=16 c=22 o=2 l=64 sh=0 b=0 m=0 u=0 ifnv=a6bbe45a84cb77d0 fnv=a32fcd995dd1292e b0=25c8ac0140db90b5 last=a5a5a5a5a5a5a5a5
ss=16 c=23 o=2 l=64 sh=15 b=0 m=0 u=0 ifnv=e4bb5cc925d5ea29 fnv=388cfa903e082cc3 b0=8aac0e0861b26657 last=a5a5a5a5a5a5a5a5
ss=16 c=24 o=3 l=3 sh=0 b=0 m=0 u=0 ifnv=f090666bd45cd367 fnv=6ee59a37f4a64546 b0=ef90700e82893cf9 last=a5a5a5a5a5a5a5a5
ss=16 c=25 o=3 l=3 sh=15 b=0 m=0 u=0 ifnv=f252f369c70c4c98 fnv=d38ff745f06b70f0 b0=5475d214a360129b last=a5a5a5a5a5a5a5a5
ss=16 c=26 o=3 l=4 sh=0 b=0 m=0 u=0 ifnv=e15f378793dbea0e fnv=4e5fce28ddc5d028 b0=b959341bc437e83c last=a5a5a5a5a5a5a5a5
ss=16 c=27 o=3 l=4 sh=15 b=0 m=0 u=0 ifnv=075fb3f77999dca5 fnv=aeeb595baf2ead47 b0=1e3e9621e50ebede last=a5a5a5a5a5a5a5a5
ss=16 c=28 o=3 l=5 sh=0 b=0 m=0 u=0 ifnv=32d1088fcec0445e fnv=1df7a496f26c5074 b0=8322f82706e69380 last=a5a5a5a5a5a5a5a5
ss=16 c=29 o=3 l=5 sh=15 b=0 m=0 u=0 ifnv=745f8e5c8d7e4e39 fnv=74ac9d6024d05091 b0=e8065a2e27bd6922 last=a5a5a5a5a5a5a5a5
ss=16 c=30 o=3 l=64 sh=0 b=0 m=0 u=0 ifnv=6d1e69066cb26c96 fnv=3bddf35ba0162b70 b0=4debbb3448943fc4 last=a5a5a5a5a5a5a5a5
ss=16 c=31 o=3 l=64 sh=15 b=0 m=0 u=0 ifnv=9ee8c7a15117dcd1 fnv=b5fc9425d037c277 b0=b2cf1d3b696b1566 last=a5a5a5a5a5a5a5a5
ss=16 c=32 o=4 l=4 sh=0 b=0 m=0 u=0 ifnv=d9c8ac55595b141a fnv=44f37f7e34f1d309 b0=17b47f418a42eb07 last=a5a5a5a5a5a5a5a5
ss=16 c=33 o=4 l=4 sh=15 b=0 m=0 u=0 ifnv=ca8fbfed8a46f1e9 fnv=e2bab319752e0db5 b0=7c98e147ab19c1a9 last=a5a5a5a5a5a5a5a5
ss=16 c=34 o=4 l=5 sh=0 b=0 m=0 u=0 ifnv=e02a2557617a5429 fnv=7248aff9db887667 b0=e17c434eccf0964b last=a5a5a5a5a5a5a5a5
ss=16 c=35 o=4 l=5 sh=15 b=0 m=0 u=0 ifnv=430d9c7a00a04875 fnv=ab157878fddee332 b0=4661a554edc76ced last=a5a5a5a5a5a5a5a5
ss=16 c=36 o=4 l=6 sh=0 b=0 m=0 u=0 ifnv=e614841bbe7a57fe fnv=48a9b6b893d7a5aa b0=ab45075b0e9f428f last=a5a5a5a5a5a5a5a5
ss=16 c=37 o=4 l=6 sh=15 b=0 m=0 u=0 ifnv=6da805669ea3d40d fnv=bc86bf98834e276d b0=102a69612f761831 last=a5a5a5a5a5a5a5a5
ss=16 c=38 o=4 l=64 sh=0 b=0 m=0 u=0 ifnv=e398c2523c424451 fnv=2d6d4f4506ca5606 b0=750ecb67504deed2 last=a5a5a5a5a5a5a5a5
ss=16 c=39 o=4 l=64 sh=15 b=0 m=0 u=0 ifnv=69eb019c71326df8 fnv=8e54f9a53a9258bc b0=daf22c6e7124c474 last=a5a5a5a5a5a5a5a5
ss=16 c=40 o=5 l=5 sh=0 b=0 m=0 u=0 ifnv=9536dc117d695beb fnv=703502404484f300 b0=3fd78e7492fb9916 last=a5a5a5a5a5a5a5a5
ss=16 c=41 o=5 l=5 sh=15 b=0 m=0 u=0 ifnv=e9ac8f1b6faa1781 fnv=3acc5574cdb36e24 b0=a4bbf07ab3d26fb8 last=a5a5a5a5a5a5a5a5
ss=16 c=42 o=5 l=6 sh=0 b=0 m=0 u=0 ifnv=5854a79d316cb1e6 fnv=33c4848f378c967b b0=09a05281d4a9455a last=a5a5a5a5a5a5a5a5
ss=16 c=43 o=5 l=6 sh=15 b=0 m=0 u=0 ifnv=5af00317ccebed6f fnv=44c0e6514df85b97 b0=6e84b487f5801bfc last=a5a5a5a5a5a5a5a5
ss=16 c=44 o=5 l=7 sh=0 b=0 m=0 u=0 ifnv=eb2eaed9dd761088 fnv=ff82a0380357d0ce b0=d368168e1658f19d last=a5a5a5a5a5a5a5a5
ss=16 c=45 o=5 l=7 sh=15 b=0 m=0 u=0 ifnv=756307316c38ff49 fnv=7a73f68e02b4f0f4 b0=384d7894372fc73f last=a5a5a5a5a5a5a5a5
ss=16 c=46 o=5 l=64 sh=0 b=0 m=0 u=0 ifnv=2cfbfc002c934382 fnv=7b8623f727964c22 b0=9d31da9a58069de1 last=a5a5a5a5a5a5a5a5
ss=16 c=47 o=5 l=64 sh=15 b=0 m=0 u=0 ifnv=94cd17af6fff1632 fnv=db114adb3dd47354 b0=02163ca179dd7283 last=a5a5a5a5a5a5a5a5
ss=16 c=48 o=6 l=6 sh=0 b=0 m=0 u=0 ifnv=3fe665a30d2bcd8a fnv=971137dba3021027 b0=67fa9da79ab44825 last=a5a5a5a5a5a5a5a5
ss=16 c=49 o=6 l=6 sh=15 b=0 m=0 u=0 ifnv=902985b7b2d1cf14 fnv=89d0586d5e4c16a1 b0=ccdeffadbb8b1ec7 last=a5a5a5a5a5a5a5a5
ss=16 c=50 o=6 l=7 sh=0 b=0 m=0 u=0 ifnv=1e68e74b38dc93b1 fnv=8b8835fe872ff31e b0=31c361b4dc62f468 last=a5a5a5a5a5a5a5a5
ss=16 c=51 o=6 l=7 sh=15 b=0 m=0 u=0 ifnv=176a2f12edd393ed fnv=8b05b662b97cd10e b0=96a7c3bafd39ca0a last=a5a5a5a5a5a5a5a5
ss=16 c=52 o=6 l=8 sh=0 b=0 m=0 u=0 ifnv=42557c2a943055c4 fnv=197dff6bccc771ea b0=fb8b25c11e11a0ac last=a5a5a5a5a5a5a5a5
ss=16 c=53 o=6 l=8 sh=15 b=0 m=0 u=0 ifnv=f5c5db0f9a3a5ac5 fnv=8885958101040b45 b0=607087c73fe8754e last=a5a5a5a5a5a5a5a5
ss=16 c=54 o=6 l=64 sh=0 b=0 m=0 u=0 ifnv=818b59918ce45a42 fnv=1d487fba0a02b0cd b0=c554e9cd60bf4bf0 last=a5a5a5a5a5a5a5a5
ss=16 c=55 o=6 l=64 sh=15 b=0 m=0 u=0 ifnv=e9b87fbc50700c4f fnv=f95064169e7e7b96 b0=2a394bd481962192 last=a5a5a5a5a5a5a5a5
ss=16 c=56 o=7 l=7 sh=0 b=0 m=0 u=0 ifnv=e771983dd98725fd fnv=57341bb3e0464e8f b0=8f1daddaa26df733 last=a5a5a5a5a5a5a5a5
ss=16 c=57 o=7 l=7 sh=15 b=0 m=0 u=0 ifnv=35ce711a609c7566 fnv=4fe24674b01fb662 b0=f4010fe1c344cdd5 last=a5a5a5a5a5a5a5a5
ss=16 c=58 o=7 l=8 sh=0 b=0 m=0 u=0 ifnv=18d557e84a6c753c fnv=83ebb2bae0420caf b0=59e670e7e41ba377 last=a5a5a5a5a5a5a5a5
ss=16 c=59 o=7 l=8 sh=15 b=0 m=0 u=0 ifnv=bef231397d5616bb fnv=bcd4c87cc4f88c09 b0=becad2ed05f37819 last=a5a5a5a5a5a5a5a5
ss=16 c=60 o=7 l=9 sh=0 b=0 m=0 u=0 ifnv=3ea93916e7936f8f fnv=de4b0919acbbd69f b0=23af34f426ca4ebb last=a5a5a5a5a5a5a5a5
ss=16 c=61 o=7 l=9 sh=15 b=0 m=0 u=0 ifnv=c9ea352a3373e6d0 fnv=2bc4fc664c67c6d6 b0=889396fa47a1245d last=a5a5a5a5a5a5a5a5
ss=16 c=62 o=7 l=64 sh=0 b=0 m=0 u=0 ifnv=4d1b0d409c9712c0 fnv=89479e35b4449742 b0=ed77f8006878fafe last=a5a5a5a5a5a5a5a5
ss=16 c=63 o=7 l=64 sh=15 b=0 m=0 u=0 ifnv=5c712b7bf4c48dbc fnv=2ba0c1503fc92e77 b0=525c5a07894fd0a0 last=a5a5a5a5a5a5a5a5
ss=16 c=64 o=8 l=8 sh=0 b=0 m=0 u=0 ifnv=35943e6624c4e891 fnv=5194fa9b61fc0acc b0=b740bc0daa26a642 last=a5a5a5a5a5a5a5a5
ss=16 c=65 o=8 l=8 sh=15 b=0 m=0 u=0 ifnv=cab82eaba843a849 fnv=1afeb5b998e8474c b0=1c251e14cbfd7be4 last=a5a5a5a5a5a5a5a5
ss=16 c=66 o=8 l=9 sh=0 b=0 m=0 u=0 ifnv=f0ba677be2e6cd05 fnv=55aa61e78fbfc9bb b0=8109801aecd45186 last=a5a5a5a5a5a5a5a5
ss=16 c=67 o=8 l=9 sh=15 b=0 m=0 u=0 ifnv=598006473b632c76 fnv=f56257289ecc1c5c b0=e6ede1200dac2728 last=a5a5a5a5a5a5a5a5
ss=16 c=68 o=8 l=10 sh=0 b=0 m=0 u=0 ifnv=9e9a7fd94db49c0b fnv=e572c6750839720a b0=4bd243272e83fdc9 last=a5a5a5a5a5a5a5a5
ss=16 c=69 o=8 l=10 sh=15 b=0 m=0 u=0 ifnv=22554a377b3c7b69 fnv=798809220cb84aa4 b0=b0b6a52d4f5ad36b last=a5a5a5a5a5a5a5a5
ss=16 c=70 o=8 l=64 sh=0 b=0 m=0 u=0 ifnv=58b599f39d8c62ff fnv=ea2f64085bef08b8 b0=159b07347031a90d last=a5a5a5a5a5a5a5a5
ss=16 c=71 o=8 l=64 sh=15 b=0 m=0 u=0 ifnv=fb1e465398ddbd32 fnv=c5e8171d0f635385 b0=7a7f693a91087faf last=a5a5a5a5a5a5a5a5
ss=16 c=72 o=9 l=9 sh=0 b=0 m=0 u=0 ifnv=10b1318e9a217066 fnv=451a9ac2bbf84851 b0=df63cb40b2df5451 last=a5a5a5a5a5a5a5a5
ss=16 c=73 o=9 l=9 sh=15 b=0 m=0 u=0 ifnv=386e17f7827f6764 fnv=708697f6c0277a96 b0=44482d47d3b62af3 last=a5a5a5a5a5a5a5a5
ss=16 c=74 o=9 l=10 sh=0 b=0 m=0 u=0 ifnv=22c9e71600c26cef fnv=ff755ab76ac18d76 b0=a92c8f4df48d0095 last=a5a5a5a5a5a5a5a5
ss=16 c=75 o=9 l=10 sh=15 b=0 m=0 u=0 ifnv=3c7e8cd0d7d1ecec fnv=2ee6cdffb51082bd b0=0e11f1531565d636 last=a5a5a5a5a5a5a5a5
ss=16 c=76 o=9 l=11 sh=0 b=0 m=0 u=0 ifnv=38df2f24cd642ffe fnv=7b2a664cc6055942 b0=73f5525a363cacd8 last=a5a5a5a5a5a5a5a5
ss=16 c=77 o=9 l=11 sh=15 b=0 m=0 u=0 ifnv=e902625618ce75b8 fnv=c3550b230a8e38fb b0=d8d9b4605713827a last=a5a5a5a5a5a5a5a5
ss=16 c=78 o=9 l=64 sh=0 b=0 m=0 u=0 ifnv=f31980831264a06d fnv=18a9a898632c4718 b0=3dbe166778ea571c last=a5a5a5a5a5a5a5a5
ss=16 c=79 o=9 l=64 sh=15 b=0 m=0 u=0 ifnv=caa7c660cc9cd5d2 fnv=6974c7b97dcc88db b0=a2a2786d99c12dbe last=a5a5a5a5a5a5a5a5
ss=16 c=80 o=10 l=10 sh=0 b=0 m=0 u=0 ifnv=6f48ceb90e22237e fnv=53fd89113a052f7c b0=0787da73ba980360 last=a5a5a5a5a5a5a5a5
ss=16 c=81 o=10 l=10 sh=15 b=0 m=0 u=0 ifnv=3dfa3a8439e208dd fnv=b223deddaf790547 b0=6c6b3c7adb6fd901 last=a5a5a5a5a5a5a5a5
ss=16 c=82 o=10 l=11 sh=0 b=0 m=0 u=0 ifnv=3f93cdc57e6fc629 fnv=f6c9357534be350b b0=d14f9e80fc46afa3 last=a5a5a5a5a5a5a5a5
ss=16 c=83 o=10 l=11 sh=15 b=0 m=0 u=0 ifnv=01f074baa0b89ce7 fnv=ceb1c828b2d6947c b0=363400871d1e8545 last=a5a5a5a5a5a5a5a5
ss=16 c=84 o=10 l=12 sh=0 b=0 m=0 u=0 ifnv=befd0e4693b63914 fnv=19c73bef33410b10 b0=9b18628d3ef55ae7 last=a5a5a5a5a5a5a5a5
ss=16 c=85 o=10 l=12 sh=15 b=0 m=0 u=0 ifnv=0f067ddcbc31abe4 fnv=0ebf9aae9f897f1d b0=00fdc3935fcc3089 last=a5a5a5a5a5a5a5a5
ss=16 c=86 o=10 l=64 sh=0 b=0 m=0 u=0 ifnv=170711cd47e7b218 fnv=971e77391742d48f b0=65e1259a80a3062b last=a5a5a5a5a5a5a5a5
ss=16 c=87 o=10 l=64 sh=15 b=0 m=0 u=0 ifnv=b7270877b6eb65fb fnv=04dfa1684d829682 b0=cac587a0a17adccc last=a5a5a5a5a5a5a5a5
ss=16 c=88 o=11 l=11 sh=0 b=0 m=0 u=0 ifnv=e1dfec49ff307b75 fnv=4b81deb33ce4d71f b0=2faae9a6c251b26e last=a5a5a5a5a5a5a5a5
ss=16 c=89 o=11 l=11 sh=15 b=0 m=0 u=0 ifnv=1976c462d24823e9 fnv=3d0e9e6d8d4febd9 b0=948e4bade3288810 last=a5a5a5a5a5a5a5a5
ss=16 c=90 o=11 l=12 sh=0 b=0 m=0 u=0 ifnv=fc5a0c79d44282c5 fnv=e0fe2553c792005f b0=f972adb304005eb2 last=a5a5a5a5a5a5a5a5
ss=16 c=91 o=11 l=12 sh=15 b=0 m=0 u=0 ifnv=b5b091df82a32051 fnv=e7f63cf7aa1583a7 b0=5e570fba25d73354 last=a5a5a5a5a5a5a5a5
ss=16 c=92 o=11 l=13 sh=0 b=0 m=0 u=0 ifnv=048b0961810dd1a1 fnv=0f066de68a8f0fb5 b0=c33b71c046ae09f6 last=a5a5a5a5a5a5a5a5
ss=16 c=93 o=11 l=13 sh=15 b=0 m=0 u=0 ifnv=d09ee7acdefa7ee1 fnv=9af407c79eec3c3b b0=2820d3c66785df97 last=a5a5a5a5a5a5a5a5
ss=16 c=94 o=11 l=64 sh=0 b=0 m=0 u=0 ifnv=692070f106b4994f fnv=0dfd8d7eec586515 b0=8d0435cd885cb539 last=a5a5a5a5a5a5a5a5
ss=16 c=95 o=11 l=64 sh=15 b=0 m=0 u=0 ifnv=838be8204110c2a5 fnv=b90852f6976343e3 b0=f2e896d3a9338bdb last=a5a5a5a5a5a5a5a5
ss=16 c=96 o=12 l=12 sh=0 b=0 m=0 u=0 ifnv=0bed0a5de665d874 fnv=cf7edf9b4ce75067 b0=57cdf8d9ca0a617d last=a5a5a5a5a5a5a5a5
ss=16 c=97 o=12 l=12 sh=15 b=0 m=0 u=0 ifnv=7fcf20f19cf79173 fnv=95065211897b90ac b0=bcb15ae0ebe1361f last=a5a5a5a5a5a5a5a5
ss=16 c=98 o=12 l=13 sh=0 b=0 m=0 u=0 ifnv=9343651d22cd15db fnv=9e37abcd5bc7b080 b0=2196bce60cb90cc1 last=a5a5a5a5a5a5a5a5
ss=16 c=99 o=12 l=13 sh=15 b=0 m=0 u=0 ifnv=b91fa96a812c7a0f fnv=cfa9c7717f085342 b0=867a1eed2d90e262 last=a5a5a5a5a5a5a5a5
ss=16 c=100 o=12 l=14 sh=0 b=0 m=0 u=0 ifnv=5d8fef3b8be36651 fnv=7bec4a54764ccf78 b0=eb5e80f34e67b804 last=a5a5a5a5a5a5a5a5
ss=16 c=101 o=12 l=14 sh=15 b=0 m=0 u=0 ifnv=d2abe219ec1ac398 fnv=7af03d664a175bf1 b0=5043e2f96f3e8ea6 last=a5a5a5a5a5a5a5a5
ss=16 c=102 o=12 l=64 sh=0 b=0 m=0 u=0 ifnv=8861f350381cd87c fnv=cee9ca419a8c9daa b0=b527440090156448 last=a5a5a5a5a5a5a5a5
ss=16 c=103 o=12 l=64 sh=15 b=0 m=0 u=0 ifnv=988efd2341a6d253 fnv=9387189e2261bbcf b0=1a0ca606b1ec39ea last=a5a5a5a5a5a5a5a5
ss=16 c=104 o=16 l=16 sh=0 b=0 m=0 u=0 ifnv=f09fa91df9f2bb2b fnv=14a5979c6cc22f76 b0=7ff0070dd2c30f8c last=a5a5a5a5a5a5a5a5
ss=16 c=105 o=16 l=16 sh=15 b=0 m=0 u=0 ifnv=26f94f0ceb1e268d fnv=6f5b8109d1cdfc09 b0=e4d46913f39ae52d last=a5a5a5a5a5a5a5a5
ss=16 c=106 o=16 l=17 sh=0 b=0 m=0 u=0 ifnv=65d11a7abd79c9e6 fnv=86d9f93d6c0519d3 b0=49b9cb191472bbcf last=a5a5a5a5a5a5a5a5
ss=16 c=107 o=16 l=17 sh=15 b=0 m=0 u=0 ifnv=3c98dca96dbaa227 fnv=6b93176562f76a38 b0=ae9d2d2035499171 last=a5a5a5a5a5a5a5a5
ss=16 c=108 o=16 l=18 sh=0 b=0 m=0 u=0 ifnv=f98966c55507c68d fnv=7e107c72d1896c3b b0=13828f2656206713 last=a5a5a5a5a5a5a5a5
ss=16 c=109 o=16 l=18 sh=15 b=0 m=0 u=0 ifnv=fe25972bae7fd4a0 fnv=8192f7715de7a9f1 b0=7866f12c77f73cb5 last=a5a5a5a5a5a5a5a5
ss=16 c=110 o=16 l=64 sh=0 b=0 m=0 u=0 ifnv=2f38b33c73c9ccba fnv=48bdba876a9b9b81 b0=dd4a533398ce1257 last=a5a5a5a5a5a5a5a5
ss=16 c=111 o=16 l=64 sh=15 b=0 m=0 u=0 ifnv=a53ca3a5de93abd4 fnv=a81cdde406406639 b0=422fb539b9a5e8f8 last=a5a5a5a5a5a5a5a5
ss=16 c=112 o=17 l=17 sh=0 b=0 m=0 u=0 ifnv=0c775c93d1ae3a9e fnv=2ab177f1cffd39e6 b0=a7131740da7cbe9a last=a5a5a5a5a5a5a5a5
ss=16 c=113 o=17 l=17 sh=15 b=0 m=0 u=0 ifnv=68287a4c86f9d0e9 fnv=06c8b358db528289 b0=0cf87846fb53943c last=a5a5a5a5a5a5a5a5
ss=16 c=114 o=17 l=18 sh=0 b=0 m=0 u=0 ifnv=d24e51957ca715a0 fnv=f01c811910570863 b0=71dcda4c1c2b6ade last=a5a5a5a5a5a5a5a5
ss=16 c=115 o=17 l=18 sh=15 b=0 m=0 u=0 ifnv=b27b2c0c26040f62 fnv=ccb678dc7397d149 b0=d6c03c533d024080 last=a5a5a5a5a5a5a5a5
ss=16 c=116 o=17 l=19 sh=0 b=0 m=0 u=0 ifnv=08295bac690574c2 fnv=22799851ee41a1c4 b0=3ba59e595ed91522 last=a5a5a5a5a5a5a5a5
ss=16 c=117 o=17 l=19 sh=15 b=0 m=0 u=0 ifnv=e8a6be4ad4105b5c fnv=b0a62e7b4f2270d7 b0=a08900607fb0ebc3 last=a5a5a5a5a5a5a5a5
ss=16 c=118 o=17 l=64 sh=0 b=0 m=0 u=0 ifnv=f1d183f82695e327 fnv=3065e699641372b8 b0=056e6266a087c165 last=a5a5a5a5a5a5a5a5
ss=16 c=119 o=17 l=64 sh=15 b=0 m=0 u=0 ifnv=c71753f816f58405 fnv=05ccc52328467f0f b0=6a52c46cc15e9707 last=a5a5a5a5a5a5a5a5
ss=16 c=120 o=23 l=23 sh=0 b=0 m=0 u=0 ifnv=d59ce0822764579c fnv=97bdc42fef733c5a b0=cf362673e2356da9 last=a5a5a5a5a5a5a5a5
ss=16 c=121 o=23 l=23 sh=15 b=0 m=0 u=0 ifnv=7131ef85ed826164 fnv=995181c9bf98a496 b0=341b8879030d434b last=a5a5a5a5a5a5a5a5
ss=16 c=122 o=23 l=24 sh=0 b=0 m=0 u=0 ifnv=8dace0ccfd99892e fnv=19cefebeefd97276 b0=99ffe97f24e418ed last=a5a5a5a5a5a5a5a5
ss=16 c=123 o=23 l=24 sh=15 b=0 m=0 u=0 ifnv=32e03a6836ea254c fnv=549c028259bcaeaf b0=fee34b8645bbee8e last=a5a5a5a5a5a5a5a5
ss=16 c=124 o=23 l=25 sh=0 b=0 m=0 u=0 ifnv=f6d00bbfb8bc32c8 fnv=feab3ddb0b37638e b0=63c8ad8c6692c430 last=a5a5a5a5a5a5a5a5
ss=16 c=125 o=23 l=25 sh=15 b=0 m=0 u=0 ifnv=6ec1a1af4fcaca6e fnv=e13ebe1549810e58 b0=c8ac0f9387699ad2 last=a5a5a5a5a5a5a5a5
ss=16 c=126 o=23 l=64 sh=0 b=0 m=0 u=0 ifnv=138a2e0e1884dbf2 fnv=8e0a1c76cd354843 b0=2d917199a8407074 last=a5a5a5a5a5a5a5a5
ss=16 c=127 o=23 l=64 sh=15 b=0 m=0 u=0 ifnv=f7d4dbb7facc459e fnv=61807f321d040bbf b0=9275d39fc9174616 last=a5a5a5a5a5a5a5a5
ss=16 c=128 o=24 l=24 sh=0 b=0 m=0 u=0 ifnv=97241d41553b229c fnv=8e5cefd3d74c2668 b0=f75935a6eaee1bb8 last=a5a5a5a5a5a5a5a5
ss=16 c=129 o=24 l=24 sh=15 b=0 m=0 u=0 ifnv=1881b8c782c3659e fnv=9347da285a65900c b0=5c3e97ac0bc6f159 last=a5a5a5a5a5a5a5a5
ss=16 c=130 o=24 l=25 sh=0 b=0 m=0 u=0 ifnv=3ff121dfe7a7b355 fnv=8d1384d8099868c3 b0=c122f9b22c9dc7fb last=a5a5a5a5a5a5a5a5
ss=16 c=131 o=24 l=25 sh=15 b=0 m=0 u=0 ifnv=9a9ee5be2e59ad4a fnv=1cb975a97e030ca9 b0=26075bb94d749d9d last=a5a5a5a5a5a5a5a5
ss=16 c=132 o=24 l=26 sh=0 b=0 m=0 u=0 ifnv=617dbefb81f708e3 fnv=b6c5c2534f783d1f b0=8bebbcbf6e4b733f last=a5a5a5a5a5a5a5a5
ss=16 c=133 o=24 l=26 sh=15 b=0 m=0 u=0 ifnv=a446f354d98df83f fnv=5541ccd7891a50ec b0=f0cf1ec68f2249e1 last=a5a5a5a5a5a5a5a5
ss=16 c=134 o=24 l=64 sh=0 b=0 m=0 u=0 ifnv=220a819b23e26e72 fnv=72f0ae76c0ca94f3 b0=55b480ccb0f91e83 last=a5a5a5a5a5a5a5a5
ss=16 c=135 o=24 l=64 sh=15 b=0 m=0 u=0 ifnv=f61f65aee0e06d79 fnv=f27d85020faf586b b0=ba98e2d2d1d0f424 last=a5a5a5a5a5a5a5a5
ss=16 c=136 o=31 l=31 sh=0 b=0 m=0 u=0 ifnv=5c186e81a4d2aaa1 fnv=a8a298e4b69e255c b0=1f7d44d9f2a7cac6 last=a5a5a5a5a5a5a5a5
ss=16 c=137 o=31 l=31 sh=15 b=0 m=0 u=0 ifnv=a93be0bda4d2392b fnv=198008b8ce20e60b b0=8461a6df137fa068 last=a5a5a5a5a5a5a5a5
ss=16 c=138 o=31 l=32 sh=0 b=0 m=0 u=0 ifnv=4ad65a8e1c7ddd65 fnv=83e7f95a6d9c02d3 b0=e94508e63456760a last=a5a5a5a5a5a5a5a5
ss=16 c=139 o=31 l=32 sh=15 b=0 m=0 u=0 ifnv=0273a4c900ac2292 fnv=00bd36a7c59263dd b0=4e2a6aec552d4cac last=a5a5a5a5a5a5a5a5
ss=16 c=140 o=31 l=33 sh=0 b=0 m=0 u=0 ifnv=a9404ccdf141100d fnv=7a7b37413fa92e4e b0=b30eccf27604224e last=a5a5a5a5a5a5a5a5
ss=16 c=141 o=31 l=33 sh=15 b=0 m=0 u=0 ifnv=4c21580d83b8d45d fnv=a5f18ab675786ef3 b0=18f32df997dbf7ef last=a5a5a5a5a5a5a5a5
ss=16 c=142 o=31 l=64 sh=0 b=0 m=0 u=0 ifnv=b7d44a07c1b58a53 fnv=bc530610beba817e b0=7dd78fffb8b2cd91 last=a5a5a5a5a5a5a5a5
ss=16 c=143 o=31 l=64 sh=15 b=0 m=0 u=0 ifnv=86881a1f17f70a47 fnv=686890ed00459490 b0=e2bbf105d989a333 last=a5a5a5a5a5a5a5a5
ss=16 c=144 o=32 l=32 sh=0 b=0 m=0 u=0 ifnv=a1b22185a3b71927 fnv=9ab7cf664e9a6243 b0=47a0530cfa6079d5 last=a5a5a5a5a5a5a5a5
ss=16 c=145 o=32 l=32 sh=15 b=0 m=0 u=0 ifnv=639ddd66718d4d70 fnv=b45b6fcb073baacd b0=ac84b5121b384f77 last=a5a5a5a5a5a5a5a5
ss=16 c=146 o=32 l=33 sh=0 b=0 m=0 u=0 ifnv=a84ca16796ae6c12 fnv=5a0469e816d9d55a b0=116917193c0f2519 last=a5a5a5a5a5a5a5a5
ss=16 c=147 o=32 l=33 sh=15 b=0 m=0 u=0 ifnv=c3d8afeebbe036f3 fnv=6773d1d8979278af b0=764d791f5de6faba last=a5a5a5a5a5a5a5a5
ss=16 c=148 o=32 l=34 sh=0 b=0 m=0 u=0 ifnv=e883d60d6bcd37da fnv=21bbac4f4c938cb4 b0=db31db257ebdd05c last=a5a5a5a5a5a5a5a5
ss=16 c=149 o=32 l=34 sh=15 b=0 m=0 u=0 ifnv=0daf87df75d609af fnv=7149e6b3105c24f3 b0=40163d2c9f94a6fe last=a5a5a5a5a5a5a5a5
ss=16 c=150 o=32 l=64 sh=0 b=0 m=0 u=0 ifnv=0d541731282d300b fnv=3be99af03d3971c2 b0=a5fa9e32c06b7ca0 last=a5a5a5a5a5a5a5a5
ss=16 c=151 o=32 l=64 sh=15 b=0 m=0 u=0 ifnv=e453447f65740e78 fnv=83424eb3e9b221f7 b0=0adf0039e1425242 last=a5a5a5a5a5a5a5a5
ss=16 c=152 o=33 l=33 sh=0 b=0 m=0 u=0 ifnv=4e6bb32125fc2261 fnv=480adc5cb0b13075 b0=6fc3623f021a28e4 last=a5a5a5a5a5a5a5a5
ss=16 c=153 o=33 l=33 sh=15 b=0 m=0 u=0 ifnv=e89a3429f37a2719 fnv=ee1c037e12970a4f b0=d4a7c44523f1fd85 last=a5a5a5a5a5a5a5a5
ss=16 c=154 o=33 l=34 sh=0 b=0 m=0 u=0 ifnv=5c232628f6e9e9df fnv=4b9f7f6e4f8e5a8a b0=398c264c44c8d327 last=a5a5a5a5a5a5a5a5
ss=16 c=155 o=33 l=34 sh=15 b=0 m=0 u=0 ifnv=31c3ea310814db75 fnv=2fb6645ed5b3f707 b0=9e708852659fa9c9 last=a5a5a5a5a5a5a5a5
ss=16 c=156 o=33 l=35 sh=0 b=0 m=0 u=0 ifnv=c6b1e79a25b6588a fnv=f0231e1b51c558f2 b0=0355ea5886767f6b last=a5a5a5a5a5a5a5a5
ss=16 c=157 o=33 l=35 sh=15 b=0 m=0 u=0 ifnv=2d4f95a6cf61abdd fnv=b835945ebaa4d417 b0=68394c5fa74d550d last=a5a5a5a5a5a5a5a5
ss=16 c=158 o=33 l=64 sh=0 b=0 m=0 u=0 ifnv=74f273d7c3f36b18 fnv=825c84662f9d545e b0=cd1dae65c8242baf last=a5a5a5a5a5a5a5a5
ss=16 c=159 o=33 l=64 sh=15 b=0 m=0 u=0 ifnv=c5490428376f9030 fnv=2db5fde2c5ac4d53 b0=3202106ce9fb0051 last=a5a5a5a5a5a5a5a5
ss=32 c=160 o=0 l=0 sh=0 b=0 m=0 u=0 ifnv=72db43434bcc88bb fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=161 o=0 l=0 sh=15 b=0 m=0 u=0 ifnv=d03f18427b3ca423 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=162 o=0 l=1 sh=0 b=0 m=0 u=0 ifnv=324be1ebd06a35b4 fnv=9c74b61ffbf3e448 b0=61af357f4c818236 last=a5a5a5a5a5a5a5a5
ss=32 c=163 o=0 l=1 sh=15 b=0 m=0 u=0 ifnv=b6a0f342973e9d13 fnv=1a95c1aa625a78a1 b0=c69397856d5858d8 last=a5a5a5a5a5a5a5a5
ss=32 c=164 o=0 l=2 sh=0 b=0 m=0 u=0 ifnv=7bc47505e4399a5a fnv=c7b13a878d565d0b b0=2b78f98b8e2f2e7a last=a5a5a5a5a5a5a5a5
ss=32 c=165 o=0 l=2 sh=15 b=0 m=0 u=0 ifnv=a8b8900862d97c03 fnv=092aff9fb6b12f03 b0=905c5b92af06041c last=a5a5a5a5a5a5a5a5
ss=32 c=166 o=0 l=64 sh=0 b=0 m=0 u=0 ifnv=d9f59832335edafc fnv=824fcc6bb6834c05 b0=f540bd98d0ddd9bd last=a5a5a5a5a5a5a5a5
ss=32 c=167 o=0 l=64 sh=15 b=0 m=0 u=0 ifnv=ab9f1b6bf8c16918 fnv=074196b177014c89 b0=5a251f9ff1b4af5f last=a5a5a5a5a5a5a5a5
ss=32 c=168 o=1 l=1 sh=0 b=0 m=0 u=0 ifnv=c872502b172d1448 fnv=7894cecfabefeb95 b0=bf0981a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=169 o=1 l=1 sh=15 b=0 m=0 u=0 ifnv=a94817d51a1ea00c fnv=89b29302899b8d86 b0=24eee2aba5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=170 o=1 l=2 sh=0 b=0 m=0 u=0 ifnv=41e47f1f3f056ad4 fnv=05cc90d6ca820cce b0=89d244b2553a31c5 last=a5a5a5a5a5a5a5a5
ss=32 c=171 o=1 l=2 sh=15 b=0 m=0 u=0 ifnv=d821dadaed4fe80a fnv=204e936b04d54ea2 b0=eeb6a6b875110767 last=a5a5a5a5a5a5a5a5
ss=32 c=172 o=1 l=3 sh=0 b=0 m=0 u=0 ifnv=7f3c7057a6f08a66 fnv=b32c0f1bb0130065 b0=539b08bf97e8dc08 last=a5a5a5a5a5a5a5a5
ss=32 c=173 o=1 l=3 sh=15 b=0 m=0 u=0 ifnv=3f607bdf57cf2930 fnv=607782753915f325 b0=b87f6ac5b7bfb2aa last=a5a5a5a5a5a5a5a5
ss=32 c=174 o=1 l=64 sh=0 b=0 m=0 u=0 ifnv=431e979e38d3650c fnv=6bfaadaebfc52941 b0=1d64cccbd896884c last=a5a5a5a5a5a5a5a5
ss=32 c=175 o=1 l=64 sh=15 b=0 m=0 u=0 ifnv=1fc67f026dd65c00 fnv=ef322906bdfa8de7 b0=82482ed2f96d5eee last=a5a5a5a5a5a5a5a5
ss=32 c=176 o=2 l=2 sh=0 b=0 m=0 u=0 ifnv=831cccb450611ef7 fnv=afa79edbbdeff025 b0=e72c90d81a453410 last=a5a5a5a5a5a5a5a5
ss=32 c=177 o=2 l=2 sh=15 b=0 m=0 u=0 ifnv=27ade00e80d1a85d fnv=84df071f7273338b b0=4c11f2de3b1c0ab2 last=a5a5a5a5a5a5a5a5
ss=32 c=178 o=2 l=3 sh=0 b=0 m=0 u=0 ifnv=6c60f7eb7c73d7bd fnv=9f215f6d3aefa781 b0=b1f553e55cf3df53 last=a5a5a5a5a5a5a5a5
ss=32 c=179 o=2 l=3 sh=15 b=0 m=0 u=0 ifnv=f3a56f5beda46d8d fnv=9b67639e3ad5f2fe b0=16dab5eb7dcab5f5 last=a5a5a5a5a5a5a5a5
ss=32 c=180 o=2 l=4 sh=0 b=0 m=0 u=0 ifnv=03fc11e14f1a13bd fnv=e4a9b37e4b04a9a5 b0=7bbe17f29ea18b97 last=a5a5a5a5a5a5a5a5
ss=32 c=181 o=2 l=4 sh=15 b=0 m=0 u=0 ifnv=71efcefe6df62497 fnv=ce95672e93dfc3e0 b0=e0a279f8bf786139 last=a5a5a5a5a5a5a5a5
ss=32 c=182 o=2 l=64 sh=0 b=0 m=0 u=0 ifnv=c78e0f829e713070 fnv=5be07f64f03af37d b0=4587dbfee04f37db last=a5a5a5a5a5a5a5a5
ss=32 c=183 o=2 l=64 sh=15 b=0 m=0 u=0 ifnv=1661e621976d469a fnv=6b726e00fc5fe230 b0=aa6b3d0501270d7d last=a5a5a5a5a5a5a5a5
ss=32 c=184 o=3 l=3 sh=0 b=0 m=0 u=0 ifnv=3e5c552e5064934e fnv=87dd76b39c0c412f b0=0f509f0b22fee21e last=a5a5a5a5a5a5a5a5
ss=32 c=185 o=3 l=3 sh=15 b=0 m=0 u=0 ifnv=d0a417376e5d3c76 fnv=9058e9f971045bd6 b0=7434011243d5b8c0 last=a5a5a5a5a5a5a5a5
ss=32 c=186 o=3 l=4 sh=0 b=0 m=0 u=0 ifnv=6a3018508d95a90e fnv=4f09102bc16fa223 b0=d918631864ac8e62 last=a5a5a5a5a5a5a5a5
ss=32 c=187 o=3 l=4 sh=15 b=0 m=0 u=0 ifnv=603835f3f5864adc fnv=cf0145bc6fb7449c b0=3efdc41e85836404 last=a5a5a5a5a5a5a5a5
ss=32 c=188 o=3 l=5 sh=0 b=0 m=0 u=0 ifnv=5449cd64c08d347e fnv=935e16b2d518b199 b0=a3e12625a65a3aa6 last=a5a5a5a5a5a5a5a5
ss=32 c=189 o=3 l=5 sh=15 b=0 m=0 u=0 ifnv=84160cee1fd69aab fnv=c2dcad1a0cc0a9ea b0=08c6882bc7311048 last=a5a5a5a5a5a5a5a5
ss=32 c=190 o=3 l=64 sh=0 b=0 m=0 u=0 ifnv=daf51deed4010627 fnv=2615e38995633417 b0=6daaea31e808e6e9 last=a5a5a5a5a5a5a5a5
ss=32 c=191 o=3 l=64 sh=15 b=0 m=0 u=0 ifnv=bd73bedf41571648 fnv=af5e9aab4240e824 b0=d28e4c3809e0bb8b last=a5a5a5a5a5a5a5a5
ss=32 c=192 o=4 l=4 sh=0 b=0 m=0 u=0 ifnv=7341d09a1645b9fc fnv=07c6142f1cf1bddd b0=3773ae3e2ab7912d last=a5a5a5a5a5a5a5a5
ss=32 c=193 o=4 l=4 sh=15 b=0 m=0 u=0 ifnv=2ff5bf2a4f10a950 fnv=032769038b6d2c9b b0=9c5710454b8e67cf last=a5a5a5a5a5a5a5a5
ss=32 c=194 o=4 l=5 sh=0 b=0 m=0 u=0 ifnv=5dbd7baced69c02e fnv=d30b44352c25e7e9 b0=013c724b6c653d71 last=a5a5a5a5a5a5a5a5
ss=32 c=195 o=4 l=5 sh=15 b=0 m=0 u=0 ifnv=a2211f008c96c786 fnv=96b7467b7ef76238 b0=6620d4518d3c1313 last=a5a5a5a5a5a5a5a5
ss=32 c=196 o=4 l=6 sh=0 b=0 m=0 u=0 ifnv=05d5bdc52f08cc1b fnv=5dcddafde4011fe4 b0=cb043658ae13e9b4 last=a5a5a5a5a5a5a5a5
ss=32 c=197 o=4 l=6 sh=15 b=0 m=0 u=0 ifnv=ef416c174ceaac7d fnv=3a025bc56e3cedab b0=30e9975ecfeabe56 last=a5a5a5a5a5a5a5a5
ss=32 c=198 o=4 l=64 sh=0 b=0 m=0 u=0 ifnv=7e5aa11286ff6cb1 fnv=375b57d66fe6e1a6 b0=95cdf964f0c194f8 last=a5a5a5a5a5a5a5a5
ss=32 c=199 o=4 l=64 sh=15 b=0 m=0 u=0 ifnv=abf113dac24c3743 fnv=3e4981869b51dbf7 b0=fab15b6b11996a9a last=a5a5a5a5a5a5a5a5
ss=32 c=200 o=5 l=5 sh=0 b=0 m=0 u=0 ifnv=2488b1f35ba361c4 fnv=9dcc03c4e2919fea b0=5f96bd713270403c last=a5a5a5a5a5a5a5a5
ss=32 c=201 o=5 l=5 sh=15 b=0 m=0 u=0 ifnv=1e661777430eae00 fnv=516cd14d836d7550 b0=c47a1f78534716de last=a5a5a5a5a5a5a5a5
ss=32 c=202 o=5 l=6 sh=0 b=0 m=0 u=0 ifnv=4c36397d903154e1 fnv=47d336ac2c083b83 b0=295f817e741eec7f last=a5a5a5a5a5a5a5a5
ss=32 c=203 o=5 l=6 sh=15 b=0 m=0 u=0 ifnv=d77aa321c5981d41 fnv=4bde4198e70fe5ab b0=8e43e38495f5c121 last=a5a5a5a5a5a5a5a5
ss=32 c=204 o=5 l=7 sh=0 b=0 m=0 u=0 ifnv=893b0df8a147e99d fnv=15c213b2d5b86171 b0=f327458bb6cc97c3 last=a5a5a5a5a5a5a5a5
ss=32 c=205 o=5 l=7 sh=15 b=0 m=0 u=0 ifnv=103a209aee3bf3a4 fnv=f8d6be36ed51a809 b0=580ca791d7a36d65 last=a5a5a5a5a5a5a5a5
ss=32 c=206 o=5 l=64 sh=0 b=0 m=0 u=0 ifnv=f4b263e15e6827d9 fnv=0bb2a444d81d4c62 b0=bdf00898f87a4307 last=a5a5a5a5a5a5a5a5
ss=32 c=207 o=5 l=64 sh=15 b=0 m=0 u=0 ifnv=5a5d7e0c88f6bb6e fnv=4a00e874b666502c b0=22d56a9e195219a9 last=a5a5a5a5a5a5a5a5
ss=32 c=208 o=6 l=6 sh=0 b=0 m=0 u=0 ifnv=5e06211453c376f2 fnv=b2023bdbf20cc4ff b0=87b9cca43a29ef4a last=a5a5a5a5a5a5a5a5
ss=32 c=209 o=6 l=6 sh=15 b=0 m=0 u=0 ifnv=6f58e649fb389c94 fnv=6aca472acd628942 b0=ec9d2eab5b00c5ec last=a5a5a5a5a5a5a5a5
ss=32 c=210 o=6 l=7 sh=0 b=0 m=0 u=0 ifnv=1216a47764c4c5be fnv=895a43409033624f b0=518290b17cd79a8e last=a5a5a5a5a5a5a5a5
ss=32 c=211 o=6 l=7 sh=15 b=0 m=0 u=0 ifnv=31050ced677c4388 fnv=f2baf01e79ee7845 b0=b666f2b79dae7030 last=a5a5a5a5a5a5a5a5
ss=32 c=212 o=6 l=8 sh=0 b=0 m=0 u=0 ifnv=843904c533eadb60 fnv=c44dac49f4efad48 b0=1b4b54bebe8546d2 last=a5a5a5a5a5a5a5a5
ss=32 c=213 o=6 l=8 sh=15 b=0 m=0 u=0 ifnv=c3fea89147bf5b60 fnv=405d8b2847b089aa b0=802fb6c4df5c1c74 last=a5a5a5a5a5a5a5a5
ss=32 c=214 o=6 l=64 sh=0 b=0 m=0 u=0 ifnv=4df76e4b27ff653b fnv=c25eb18653f01a8c b0=e51318cb0034f215 last=a5a5a5a5a5a5a5a5
ss=32 c=215 o=6 l=64 sh=15 b=0 m=0 u=0 ifnv=fb3ba0b3b984f7d4 fnv=f32a3520a22b5e56 b0=4af879d1210bc8b7 last=a5a5a5a5a5a5a5a5
ss=32 c=216 o=7 l=7 sh=0 b=0 m=0 u=0 ifnv=4da3b8f330cfc256 fnv=3ce9c3e5cfa6604a b0=afdcdbd742e29d59 last=a5a5a5a5a5a5a5a5
ss=32 c=217 o=7 l=7 sh=15 b=0 m=0 u=0 ifnv=95b416224236249c fnv=f8b27ea2875ee1cc b0=14c13dde63b973fb last=a5a5a5a5a5a5a5a5
ss=32 c=218 o=7 l=8 sh=0 b=0 m=0 u=0 ifnv=ed75aa95c19f8401 fnv=4c8c3f2287243215 b0=79a59fe48490499d last=a5a5a5a5a5a5a5a5
ss=32 c=219 o=7 l=8 sh=15 b=0 m=0 u=0 ifnv=148577c65b441e9d fnv=2148176ffca3071c b0=de8901eba5671f3f last=a5a5a5a5a5a5a5a5
ss=32 c=220 o=7 l=9 sh=0 b=0 m=0 u=0 ifnv=b1c0967c90c0b3d7 fnv=95a4af8c1e9886c4 b0=436e63f1c63ef5e0 last=a5a5a5a5a5a5a5a5
ss=32 c=221 o=7 l=9 sh=15 b=0 m=0 u=0 ifnv=e518b56f3dfc81f3 fnv=ae80ba79840f8759 b0=a852c5f7e715cb82 last=a5a5a5a5a5a5a5a5
ss=32 c=222 o=7 l=64 sh=0 b=0 m=0 u=0 ifnv=b944815c9ed0a40a fnv=987cd438a7b6605f b0=0d3727fe08eda024 last=a5a5a5a5a5a5a5a5
ss=32 c=223 o=7 l=64 sh=15 b=0 m=0 u=0 ifnv=bc1ace1cf61e7b85 fnv=dad795be49081580 b0=721b890429c476c6 last=a5a5a5a5a5a5a5a5
ss=32 c=224 o=8 l=8 sh=0 b=0 m=0 u=0 ifnv=b71d8d3e85960442 fnv=9859424738f119b5 b0=d7ffea0a4a9b4c68 last=a5a5a5a5a5a5a5a5
ss=32 c=225 o=8 l=8 sh=15 b=0 m=0 u=0 ifnv=5ad0ec99ea8ecdd5 fnv=c91d8b287de17117 b0=3ce44c116b72220a last=a5a5a5a5a5a5a5a5
ss=32 c=226 o=8 l=9 sh=0 b=0 m=0 u=0 ifnv=8b3bae747a60d88c fnv=8677b7c9c9163970 b0=a1c8ae178c49f8ab last=a5a5a5a5a5a5a5a5
ss=32 c=227 o=8 l=9 sh=15 b=0 m=0 u=0 ifnv=f685ec41afa78e87 fnv=32c4b5cd39c53423 b0=06ad101ead20ce4d last=a5a5a5a5a5a5a5a5
ss=32 c=228 o=8 l=10 sh=0 b=0 m=0 u=0 ifnv=7487fd5f6ee75132 fnv=3962292b0c1f4f87 b0=6b917224cef7a3ef last=a5a5a5a5a5a5a5a5
ss=32 c=229 o=8 l=10 sh=15 b=0 m=0 u=0 ifnv=f03fbcde56949810 fnv=8b4aad0b12a4ea93 b0=d075d42aefce7991 last=a5a5a5a5a5a5a5a5
ss=32 c=230 o=8 l=64 sh=0 b=0 m=0 u=0 ifnv=e4ce2912ab95323b fnv=9a58622bb943472f b0=355a363110a64f33 last=a5a5a5a5a5a5a5a5
ss=32 c=231 o=8 l=64 sh=15 b=0 m=0 u=0 ifnv=f8d1774b2defee86 fnv=e625dcac837f73fe b0=9a3e9837317d25d5 last=a5a5a5a5a5a5a5a5
ss=32 c=232 o=9 l=9 sh=0 b=0 m=0 u=0 ifnv=7b174639ca174073 fnv=cec4f0711a54a119 b0=ff22fa3d5254fb76 last=a5a5a5a5a5a5a5a5
ss=32 c=233 o=9 l=9 sh=15 b=0 m=0 u=0 ifnv=f93724544f2f4a57 fnv=1b72db40fa10d934 b0=64075c44732bd118 last=a5a5a5a5a5a5a5a5
ss=32 c=234 o=9 l=10 sh=0 b=0 m=0 u=0 ifnv=329362492d377d39 fnv=4b4ebb3af91d8d93 b0=c9ebbd4a9402a7ba last=a5a5a5a5a5a5a5a5
ss=32 c=235 o=9 l=10 sh=15 b=0 m=0 u=0 ifnv=0b585082c312a4d8 fnv=d7958b2308a8fb0a b0=2ed01f51b5d97c5c last=a5a5a5a5a5a5a5a5
ss=32 c=236 o=9 l=11 sh=0 b=0 m=0 u=0 ifnv=63961e4dfea56e3f fnv=82748c53bd29fe33 b0=93b48157d6b052fe last=a5a5a5a5a5a5a5a5
ss=32 c=237 o=9 l=11 sh=15 b=0 m=0 u=0 ifnv=c247b1e56cd6ac92 fnv=f5213891eaa67239 b0=f898e35df78728a0 last=a5a5a5a5a5a5a5a5
ss=32 c=238 o=9 l=64 sh=0 b=0 m=0 u=0 ifnv=835aba58ba00eca8 fnv=b2ccfced11934517 b0=5d7d4564185ffe41 last=a5a5a5a5a5a5a5a5
ss=32 c=239 o=9 l=64 sh=15 b=0 m=0 u=0 ifnv=cbdddd3d4322a070 fnv=f5d21eeeffee8c6a b0=c261a76a3936d4e3 last=a5a5a5a5a5a5a5a5
ss=32 c=240 o=10 l=10 sh=0 b=0 m=0 u=0 ifnv=28e54a239930888d fnv=1202b834371fbfbb b0=274609715a0daa85 last=a5a5a5a5a5a5a5a5
ss=32 c=241 o=10 l=10 sh=15 b=0 m=0 u=0 ifnv=3cb6f585fe48b9db fnv=07941ff81ebd5c73 b0=8c2a6b777be47f27 last=a5a5a5a5a5a5a5a5
ss=32 c=242 o=10 l=11 sh=0 b=0 m=0 u=0 ifnv=0c98decb4802aabb fnv=b3618310c5dcc980 b0=f10ecd7d9cbb55c9 last=a5a5a5a5a5a5a5a5
ss=32 c=243 o=10 l=11 sh=15 b=0 m=0 u=0 ifnv=7d7f9a93eea819e4 fnv=92d9e0a403b05bd0 b0=56f32e84bd922b6b last=a5a5a5a5a5a5a5a5
ss=32 c=244 o=10 l=12 sh=0 b=0 m=0 u=0 ifnv=311b3a84bfa78f6e fnv=f238e21073b7340e b0=bbd7908ade69010d last=a5a5a5a5a5a5a5a5
ss=32 c=245 o=10 l=12 sh=15 b=0 m=0 u=0 ifnv=6557d951de653934 fnv=ca4a9b22a3f1085f b0=20bcf290ff40d7ae last=a5a5a5a5a5a5a5a5
ss=32 c=246 o=10 l=64 sh=0 b=0 m=0 u=0 ifnv=a3af5b21b4225b77 fnv=0bf402ae5e2d647b b0=85a054972018ad50 last=a5a5a5a5a5a5a5a5
ss=32 c=247 o=10 l=64 sh=15 b=0 m=0 u=0 ifnv=5ff750d5113ceb7c fnv=61351fc765ed8fbf b0=ea84b69d41ef82f2 last=a5a5a5a5a5a5a5a5
ss=32 c=248 o=11 l=11 sh=0 b=0 m=0 u=0 ifnv=47b78cdef8389f3e fnv=52b537f734d7b14b b0=4f6918a462c65894 last=a5a5a5a5a5a5a5a5
ss=32 c=249 o=11 l=11 sh=15 b=0 m=0 u=0 ifnv=da579dadd12999e1 fnv=76edc59d8c3e329b b0=b44d7aaa839d2e36 last=a5a5a5a5a5a5a5a5
ss=32 c=250 o=11 l=12 sh=0 b=0 m=0 u=0 ifnv=f7bd096edc6efaf3 fnv=d3c510e28fcdc717 b0=1932dcb0a47404d8 last=a5a5a5a5a5a5a5a5
ss=32 c=251 o=11 l=12 sh=15 b=0 m=0 u=0 ifnv=567b09851556ae6e fnv=fe37deee072c7d23 b0=7e163eb7c54bda79 last=a5a5a5a5a5a5a5a5
ss=32 c=252 o=11 l=13 sh=0 b=0 m=0 u=0 ifnv=01dfbfd401069fec fnv=30e7445de525ea30 b0=e3fa9fbde622b01b last=a5a5a5a5a5a5a5a5
ss=32 c=253 o=11 l=13 sh=15 b=0 m=0 u=0 ifnv=7a4bd93a47aea910 fnv=124f6d5816549a4d b0=48df01c407fa85bd last=a5a5a5a5a5a5a5a5
ss=32 c=254 o=11 l=64 sh=0 b=0 m=0 u=0 ifnv=edb5820ed4fd44b4 fnv=22d910c3b834248a b0=adc363ca28d15b5f last=a5a5a5a5a5a5a5a5
ss=32 c=255 o=11 l=64 sh=15 b=0 m=0 u=0 ifnv=e4517233eab436ad fnv=ba5fef7c2f7fdb8e b0=12a8c5d049a83101 last=a5a5a5a5a5a5a5a5
ss=32 c=256 o=12 l=12 sh=0 b=0 m=0 u=0 ifnv=41499e900c1493a5 fnv=8256943526e6dcb9 b0=778c27d76a7f07a3 last=a5a5a5a5a5a5a5a5
ss=32 c=257 o=12 l=12 sh=15 b=0 m=0 u=0 ifnv=03b9097bace5d13b fnv=85f1f4e1541d08f9 b0=dc7089dd8b56dd44 last=a5a5a5a5a5a5a5a5
ss=32 c=258 o=12 l=13 sh=0 b=0 m=0 u=0 ifnv=7b46c839a2a47e6c fnv=4a3cdff5104316bf b0=4155ebe3ac2db3e6 last=a5a5a5a5a5a5a5a5
ss=32 c=259 o=12 l=13 sh=15 b=0 m=0 u=0 ifnv=a2842f38f09b2d50 fnv=9866086f8889d059 b0=a6394deacd048988 last=a5a5a5a5a5a5a5a5
ss=32 c=260 o=12 l=14 sh=0 b=0 m=0 u=0 ifnv=5d9678b3c8920d08 fnv=38580b6c538aaeb2 b0=0b1eaff0eedb5e2a last=a5a5a5a5a5a5a5a5
ss=32 c=261 o=12 l=14 sh=15 b=0 m=0 u=0 ifnv=4ee72ff350ae50d0 fnv=0c3bdc423ae7f134 b0=700211f70fb334cc last=a5a5a5a5a5a5a5a5
ss=32 c=262 o=12 l=64 sh=0 b=0 m=0 u=0 ifnv=2ac1276283f62a06 fnv=af55011d02fabc2b b0=d5e672fd308a0a6e last=a5a5a5a5a5a5a5a5
ss=32 c=263 o=12 l=64 sh=15 b=0 m=0 u=0 ifnv=81d7f74846333583 fnv=e8200a7223035991 b0=3acbd4035161e00f last=a5a5a5a5a5a5a5a5
ss=32 c=264 o=16 l=16 sh=0 b=0 m=0 u=0 ifnv=549a86523a405d5f fnv=dfcd476d92c3e179 b0=9faf360a7238b6b1 last=a5a5a5a5a5a5a5a5
ss=32 c=265 o=16 l=16 sh=15 b=0 m=0 u=0 ifnv=21f51038ec7526bc fnv=a08d05774c785177 b0=04949810930f8c53 last=a5a5a5a5a5a5a5a5
ss=32 c=266 o=16 l=17 sh=0 b=0 m=0 u=0 ifnv=3f2f9002b0e5c46c fnv=1c08e50a3674f4a8 b0=6978fa16b4e661f5 last=a5a5a5a5a5a5a5a5
ss=32 c=267 o=16 l=17 sh=15 b=0 m=0 u=0 ifnv=0c791f0d37a3e839 fnv=140fdebbeaf9ce0b b0=ce5c5c1dd5bd3797 last=a5a5a5a5a5a5a5a5
ss=32 c=268 o=16 l=18 sh=0 b=0 m=0 u=0 ifnv=cce769e8c87d9211 fnv=5602b2d697359300 b0=3341be23f6940d39 last=a5a5a5a5a5a5a5a5
ss=32 c=269 o=16 l=18 sh=15 b=0 m=0 u=0 ifnv=57069b26101cb1f8 fnv=8a88e56e5fed5701 b0=9825202a176ce3da last=a5a5a5a5a5a5a5a5
ss=32 c=270 o=16 l=64 sh=0 b=0 m=0 u=0 ifnv=62378227486a05ce fnv=31330a54decc4d50 b0=fd0982303843b97c last=a5a5a5a5a5a5a5a5
ss=32 c=271 o=16 l=64 sh=15 b=0 m=0 u=0 ifnv=dd675fba7c13c145 fnv=faae443d248e5eff b0=62eee336591a8f1e last=a5a5a5a5a5a5a5a5
ss=32 c=272 o=17 l=17 sh=0 b=0 m=0 u=0 ifnv=1040065335ff02b1 fnv=cdfbba79a56eb0fa b0=c7d2453d7af164c0 last=a5a5a5a5a5a5a5a5
ss=32 c=273 o=17 l=17 sh=15 b=0 m=0 u=0 ifnv=ad3268b51433c952 fnv=ec313624c9767bb2 b0=2cb7a7439bc83a62 last=a5a5a5a5a5a5a5a5
ss=32 c=274 o=17 l=18 sh=0 b=0 m=0 u=0 ifnv=c44ef00d86e02f96 fnv=ebac766d0de3a70c b0=919b094abc9f1004 last=a5a5a5a5a5a5a5a5
ss=32 c=275 o=17 l=18 sh=15 b=0 m=0 u=0 ifnv=5d290dd310818de8 fnv=260982353867eb42 b0=f67f6b50dd76e6a5 last=a5a5a5a5a5a5a5a5
ss=32 c=276 o=17 l=19 sh=0 b=0 m=0 u=0 ifnv=b20499d6888433c2 fnv=3700cbf6dcb13344 b0=5b64cd56fe4dbc47 last=a5a5a5a5a5a5a5a5
ss=32 c=277 o=17 l=19 sh=15 b=0 m=0 u=0 ifnv=16f3b7fd6716fcc2 fnv=94708616c9aa9fcd b0=c0482f5d1f2592e9 last=a5a5a5a5a5a5a5a5
ss=32 c=278 o=17 l=64 sh=0 b=0 m=0 u=0 ifnv=65da121469a77f60 fnv=8f569df7107c8887 b0=252d916340fc678b last=a5a5a5a5a5a5a5a5
ss=32 c=279 o=17 l=64 sh=15 b=0 m=0 u=0 ifnv=43156b5b64ad2c54 fnv=69084bae40865f8b b0=8a11f36961d33d2d last=a5a5a5a5a5a5a5a5
ss=32 c=280 o=23 l=23 sh=0 b=0 m=0 u=0 ifnv=e83ecb32aabbbefb fnv=478a032c7bbbc27e b0=eff5547082aa13cf last=a5a5a5a5a5a5a5a5
ss=32 c=281 o=23 l=23 sh=15 b=0 m=0 u=0 ifnv=d2c76ec0f827d937 fnv=18697515762c3f53 b0=54dab676a381e970 last=a5a5a5a5a5a5a5a5
ss=32 c=282 o=23 l=24 sh=0 b=0 m=0 u=0 ifnv=2ae4ed8f639ace93 fnv=230f20865bcaafe2 b0=b9be187dc458bf12 last=a5a5a5a5a5a5a5a5
ss=32 c=283 o=23 l=24 sh=15 b=0 m=0 u=0 ifnv=69ef8e8b6fe25a2f fnv=aa76dd2f6952f14a b0=1ea37a83e52f95b4 last=a5a5a5a5a5a5a5a5
ss=32 c=284 o=23 l=25 sh=0 b=0 m=0 u=0 ifnv=15e64c224a5d8308 fnv=55fa8abfc1a6ff25 b0=8387dc8906076b56 last=a5a5a5a5a5a5a5a5
ss=32 c=285 o=23 l=25 sh=15 b=0 m=0 u=0 ifnv=69268a250fb62287 fnv=86f5ae766e5e09ce b0=e86b3e9027de40f8 last=a5a5a5a5a5a5a5a5
ss=32 c=286 o=23 l=64 sh=0 b=0 m=0 u=0 ifnv=bb1b5c88e7ff038b fnv=42ff8d68397ed76f b0=4d50a09648b5169a last=a5a5a5a5a5a5a5a5
ss=32 c=287 o=23 l=64 sh=15 b=0 m=0 u=0 ifnv=a0d77208249dd428 fnv=3d1ae347cce6a50b b0=b234029d698cec3b last=a5a5a5a5a5a5a5a5
ss=32 c=288 o=24 l=24 sh=0 b=0 m=0 u=0 ifnv=69db7c781a6cdc2c fnv=6c5979c7ef7660b0 b0=171964a38a63c2dd last=a5a5a5a5a5a5a5a5
ss=32 c=289 o=24 l=24 sh=15 b=0 m=0 u=0 ifnv=6d1398390e3b8d97 fnv=acb8a9211a42787c b0=7cfdc5a9ab3a987f last=a5a5a5a5a5a5a5a5
ss=32 c=290 o=24 l=25 sh=0 b=0 m=0 u=0 ifnv=e46129d559344a06 fnv=e95f7ee9c7343a32 b0=e1e127b0cc116e21 last=a5a5a5a5a5a5a5a5
ss=32 c=291 o=24 l=25 sh=15 b=0 m=0 u=0 ifnv=f60ca5d80cbe2e35 fnv=7e7298621c6ecc04 b0=46c689b6ede843c3 last=a5a5a5a5a5a5a5a5
ss=32 c=292 o=24 l=26 sh=0 b=0 m=0 u=0 ifnv=5d305837fdc0124d fnv=758dbf8a0176f773 b0=abaaebbc0ec01965 last=a5a5a5a5a5a5a5a5
ss=32 c=293 o=24 l=26 sh=15 b=0 m=0 u=0 ifnv=5f6bc4b38ee14d81 fnv=f91cb82e34be9df4 b0=108f4dc32f97ef06 last=a5a5a5a5a5a5a5a5
ss=32 c=294 o=24 l=64 sh=0 b=0 m=0 u=0 ifnv=8f8d6ffcf44f240d fnv=35441d73af189f6d b0=7573afc9506ec5a8 last=a5a5a5a5a5a5a5a5
ss=32 c=295 o=24 l=64 sh=15 b=0 m=0 u=0 ifnv=779d58ac236780bc fnv=03e83567ccf61598 b0=da5711d071459b4a last=a5a5a5a5a5a5a5a5
ss=32 c=296 o=31 l=31 sh=0 b=0 m=0 u=0 ifnv=acd51b722fa13263 fnv=669cc1ac6f8473c9 b0=3f3c73d6921c71ec last=a5a5a5a5a5a5a5a5
ss=32 c=297 o=31 l=31 sh=15 b=0 m=0 u=0 ifnv=2798d0bdd6176a7a fnv=8f0b0876922985a0 b0=a420d5dcb3f3468e last=a5a5a5a5a5a5a5a5
ss=32 c=298 o=31 l=32 sh=0 b=0 m=0 u=0 ifnv=630c6e815ff8600e fnv=1e2fa04c281dc2c9 b0=090537e3d4ca1c30 last=a5a5a5a5a5a5a5a5
ss=32 c=299 o=31 l=32 sh=15 b=0 m=0 u=0 ifnv=5f96fdb9ab5e1525 fnv=09ec2782115de618 b0=6ee998e9f5a1f2d1 last=a5a5a5a5a5a5a5a5
ss=32 c=300 o=31 l=33 sh=0 b=0 m=0 u=0 ifnv=582ea4670fee8335 fnv=8b8903e50f6af11e b0=d3cdfaef1679c873 last=a5a5a5a5a5a5a5a5
ss=32 c=301 o=31 l=33 sh=15 b=0 m=0 u=0 ifnv=c402aa40f4955951 fnv=c56e9233aa29a77b b0=38b25cf637509e15 last=a5a5a5a5a5a5a5a5
ss=32 c=302 o=31 l=64 sh=0 b=0 m=0 u=0 ifnv=390f3a4e4da5ffaf fnv=b3bdafb874398f37 b0=9d96befc582774b7 last=a5a5a5a5a5a5a5a5
ss=32 c=303 o=31 l=64 sh=15 b=0 m=0 u=0 ifnv=a06b4b6604c78abf fnv=ccbd51c72f9f4321 b0=027b200379fe4959 last=a5a5a5a5a5a5a5a5
ss=32 c=304 o=32 l=32 sh=0 b=0 m=0 u=0 ifnv=90188a1646eb6fe4 fnv=8c1417403c5d8471 b0=675f82099ad51ffb last=a5a5a5a5a5a5a5a5
ss=32 c=305 o=32 l=32 sh=15 b=0 m=0 u=0 ifnv=1aed369579f84ceb fnv=74ba39258ee82719 b0=cc43e40fbbacf59c last=a5a5a5a5a5a5a5a5
ss=32 c=306 o=32 l=33 sh=0 b=0 m=0 u=0 ifnv=123c568e797ba506 fnv=6d22005daec42493 b0=31284616dc83cb3e last=a5a5a5a5a5a5a5a5
ss=32 c=307 o=32 l=33 sh=15 b=0 m=0 u=0 ifnv=e8b1462543dc468f fnv=09f6a92cf7d63a73 b0=960ca81cfd5aa1e0 last=a5a5a5a5a5a5a5a5
ss=32 c=308 o=32 l=34 sh=0 b=0 m=0 u=0 ifnv=574966beacbf7f6f fnv=adbad1a9d95b8a03 b0=fbf009231e327782 last=a5a5a5a5a5a5a5a5
ss=32 c=309 o=32 l=34 sh=15 b=0 m=0 u=0 ifnv=29d6223a2fd65f62 fnv=2b14602897cb01b0 b0=60d56b293f094d24 last=a5a5a5a5a5a5a5a5
ss=32 c=310 o=32 l=64 sh=0 b=0 m=0 u=0 ifnv=683f6d1783e36b76 fnv=2ef6f554afbc26ba b0=c5b9cd2f60e022c6 last=a5a5a5a5a5a5a5a5
ss=32 c=311 o=32 l=64 sh=15 b=0 m=0 u=0 ifnv=b29bb7ea5714227d fnv=9dd0dffb7486ff41 b0=2a9e2f3681b7f867 last=a5a5a5a5a5a5a5a5
ss=32 c=312 o=33 l=33 sh=0 b=0 m=0 u=0 ifnv=e749dd6e822d755b fnv=87f7e51a0e48a83d b0=8f82913ca28ece09 last=a5a5a5a5a5a5a5a5
ss=32 c=313 o=33 l=33 sh=15 b=0 m=0 u=0 ifnv=1ba51576912f163a fnv=622bc0e67bf15490 b0=f466f342c365a4ab last=a5a5a5a5a5a5a5a5
ss=32 c=314 o=33 l=34 sh=0 b=0 m=0 u=0 ifnv=e0396331859e242f fnv=d0d517875eec3ae8 b0=594b5549e43c7a4d last=a5a5a5a5a5a5a5a5
ss=32 c=315 o=33 l=34 sh=15 b=0 m=0 u=0 ifnv=953fdcf7c29d3e0d fnv=e0ca68fb0608c536 b0=be2fb74f051450ef last=a5a5a5a5a5a5a5a5
ss=32 c=316 o=33 l=35 sh=0 b=0 m=0 u=0 ifnv=03d9acaeb91b5722 fnv=776ecd8bc06cdea5 b0=2314195626eb2591 last=a5a5a5a5a5a5a5a5
ss=32 c=317 o=33 l=35 sh=15 b=0 m=0 u=0 ifnv=84974d1224d8d64c fnv=985747b844e10cb1 b0=88f87a5c47c2fb32 last=a5a5a5a5a5a5a5a5
ss=32 c=318 o=33 l=64 sh=0 b=0 m=0 u=0 ifnv=6ce8bc874cfd465b fnv=9500ea99262bb8cb b0=eddcdc626899d1d4 last=a5a5a5a5a5a5a5a5
ss=32 c=319 o=33 l=64 sh=15 b=0 m=0 u=0 ifnv=5d2937005573451c fnv=720bea62f296e56b b0=52c13e698970a776 last=a5a5a5a5a5a5a5a5
ss=16 c=320 o=16 l=27 sh=29 b=0 m=0 u=0 ifnv=0c1ff2ddb5a88156 fnv=74a73d06fecec7bb b0=b7a5a06faa477d18 last=a5a5a5a5a5a5a5a5
ss=16 c=321 o=28 l=33 sh=6 b=0 m=0 u=0 ifnv=3c474e73483ec25a fnv=38499b8aa4fce7b3 b0=1c8a0276cb1e53ba last=a5a5a5a5a5a5a5a5
ss=16 c=322 o=31 l=45 sh=27 b=0 m=0 u=0 ifnv=2a9ecfc45828e6ad fnv=44baf1c2ec973929 b0=816e647cecf5285c last=a5a5a5a5a5a5a5a5
ss=16 c=323 o=3 l=56 sh=7 b=0 m=0 u=0 ifnv=f649f5b0ad0e88de fnv=d5c4487b1fec48cc b0=e652c6820dcdfefd last=a5a5a5a5a5a5a5a5
ss=16 c=324 o=15 l=36 sh=17 b=0 m=0 u=0 ifnv=9c0292193d09a69e fnv=1aaae65d4539fb88 b0=4b3728892ea4d49f last=a5a5a5a5a5a5a5a5
ss=16 c=325 o=22 l=69 sh=3 b=0 m=0 u=0 ifnv=4e4ca25761465ba0 fnv=369fab868c265ef9 b0=b01b8a8f4f7baa41 last=a5a5a5a5a5a5a5a5
ss=16 c=326 o=29 l=39 sh=10 b=0 m=0 u=0 ifnv=4ff930d98d403db8 fnv=317bd8b4c9580adb b0=1500ec95705280e3 last=a5a5a5a5a5a5a5a5
ss=16 c=327 o=31 l=76 sh=21 b=0 m=0 u=0 ifnv=31c33e869cc3c2de fnv=505eab4d8f4d6f3a b0=7ae44d9c91295685 last=a5a5a5a5a5a5a5a5
ss=16 c=328 o=11 l=78 sh=6 b=0 m=0 u=0 ifnv=8061556bfdba228c fnv=370ab3569c9f5318 b0=dfc8afa2b2002c27 last=a5a5a5a5a5a5a5a5
ss=16 c=329 o=21 l=26 sh=13 b=0 m=0 u=0 ifnv=c6323e4572ef532f fnv=c7cc29595f7f2574 b0=44ad11a9d3d701c9 last=a5a5a5a5a5a5a5a5
ss=16 c=330 o=12 l=64 sh=8 b=0 m=0 u=0 ifnv=f80641b3940bd0aa fnv=59687b9f8e37fe72 b0=a99173aff4aed76a last=a5a5a5a5a5a5a5a5
ss=16 c=331 o=33 l=13 sh=29 b=0 m=0 u=0 ifnv=3b2b02092088e69e fnv=76e49e4a78e72277 b0=0e76d5b51586ad0c last=a5a5a5a5a5a5a5a5
ss=16 c=332 o=15 l=36 sh=6 b=0 m=0 u=0 ifnv=25177db4af1ad824 fnv=70ce09a450bb2d1b b0=735a37bc365d83ae last=a5a5a5a5a5a5a5a5
ss=16 c=333 o=28 l=77 sh=2 b=0 m=0 u=0 ifnv=c49e7d90cc535670 fnv=cdf60cfd7d2caf67 b0=d83e99c257345950 last=a5a5a5a5a5a5a5a5
ss=16 c=334 o=1 l=56 sh=21 b=0 m=0 u=0 ifnv=97b2b41c5643d778 fnv=5ef65786e68a1d3a b0=3d23fbc888092ff2 last=a5a5a5a5a5a5a5a5
ss=16 c=335 o=22 l=76 sh=30 b=0 m=0 u=0 ifnv=3ad6123048d80fb8 fnv=60a5e81624924250 b0=a2075dcf99e20494 last=a5a5a5a5a5a5a5a5
ss=16 c=336 o=5 l=64 sh=20 b=0 m=0 u=0 ifnv=4782191cb45cc450 fnv=d96742b3174c7cbc b0=07ecbed5bab9da35 last=a5a5a5a5a5a5a5a5
ss=16 c=337 o=22 l=28 sh=15 b=0 m=0 u=0 ifnv=87395e9d5711dc53 fnv=4eded582b8ce87aa b0=6cd020dcdb90b0d7 last=a5a5a5a5a5a5a5a5
ss=16 c=338 o=13 l=24 sh=13 b=0 m=0 u=0 ifnv=42d7c4c05c224e7e fnv=26ed6eda6610cd0a b0=d1b482e2fc678679 last=a5a5a5a5a5a5a5a5
ss=16 c=339 o=23 l=58 sh=8 b=0 m=0 u=0 ifnv=511a6f36ffe1ce70 fnv=e9d746bdadf1ebc1 b0=3699e4e81d3f5c1b last=a5a5a5a5a5a5a5a5
ss=16 c=340 o=17 l=75 sh=1 b=0 m=0 u=0 ifnv=f03cc89a11613f8f fnv=d133e0fe31251ac0 b0=9b7d46ef3e1632bd last=a5a5a5a5a5a5a5a5
ss=16 c=341 o=7 l=57 sh=8 b=0 m=0 u=0 ifnv=982f2393563e57e4 fnv=187eb6da8309e8a2 b0=0062a8f55fed075f last=a5a5a5a5a5a5a5a5
ss=16 c=342 o=33 l=18 sh=25 b=0 m=0 u=0 ifnv=ebe333b6a9b164a1 fnv=8abfc9cc29e301b1 b0=65460afc80c4dd00 last=a5a5a5a5a5a5a5a5
ss=16 c=343 o=21 l=18 sh=6 b=0 m=0 u=0 ifnv=54dbb0156d860944 fnv=eb3e8ba091a1a5f8 b0=ca2a6c02a19bb3a2 last=a5a5a5a5a5a5a5a5
ss=16 c=344 o=5 l=49 sh=21 b=0 m=0 u=0 ifnv=b445f19cf1195987 fnv=dd0098c837c9ea28 b0=2f0fce08c2728944 last=a5a5a5a5a5a5a5a5
ss=16 c=345 o=8 l=18 sh=27 b=0 m=0 u=0 ifnv=9b8e3f88c6d39c29 fnv=bef1c3187ff0abae b0=94f32f0fe3495fe6 last=a5a5a5a5a5a5a5a5
ss=16 c=346 o=23 l=44 sh=31 b=0 m=0 u=0 ifnv=64755e49716723ba fnv=6073630ac50cd876 b0=f9d7911504213588 last=a5a5a5a5a5a5a5a5
ss=16 c=347 o=14 l=47 sh=28 b=0 m=0 u=0 ifnv=8791eb6e48c035fa fnv=27fe279b6d2b63e8 b0=5ebcf31b25f80a2a last=a5a5a5a5a5a5a5a5
ss=16 c=348 o=30 l=40 sh=31 b=0 m=0 u=0 ifnv=5ecffece8b1e8ba2 fnv=52e8ad36342bae25 b0=c3a0552246cfe0cb last=a5a5a5a5a5a5a5a5
ss=16 c=349 o=3 l=4 sh=4 b=0 m=0 u=0 ifnv=826d20b4d3c8ec55 fnv=b2b64cbf142a18e5 b0=2885b72867a6b66d last=a5a5a5a5a5a5a5a5
ss=16 c=350 o=17 l=46 sh=24 b=0 m=0 u=0 ifnv=0859eb2bfb6abe65 fnv=7adbeec549fc79c0 b0=8d69192f887d8c0f last=a5a5a5a5a5a5a5a5
ss=16 c=351 o=10 l=65 sh=31 b=0 m=0 u=0 ifnv=b713ab4d7024de7f fnv=b827caf268b802e8 b0=f24d7b35a95462b1 last=a5a5a5a5a5a5a5a5
ss=16 c=352 o=24 l=18 sh=22 b=0 m=0 u=0 ifnv=dd79dafdaa13917d fnv=3035b23bbf5626ae b0=5732dd3bca2b3853 last=a5a5a5a5a5a5a5a5
ss=16 c=353 o=28 l=5 sh=21 b=0 m=0 u=0 ifnv=89ddd3b6e04c79de fnv=31199bc61fcc74b8 b0=bc163f42eb020ef5 last=a5a5a5a5a5a5a5a5
ss=16 c=354 o=5 l=58 sh=22 b=0 m=0 u=0 ifnv=446964006657e427 fnv=312b342c20409a53 b0=21fba0480cdae396 last=a5a5a5a5a5a5a5a5
ss=16 c=355 o=7 l=28 sh=15 b=0 m=0 u=0 ifnv=dfe81615493e5dd2 fnv=27a55698d8f82cb9 b0=86df024f2db1b938 last=a5a5a5a5a5a5a5a5
ss=16 c=356 o=13 l=65 sh=3 b=0 m=0 u=0 ifnv=ae97096651011240 fnv=74c8287214c9e4c4 b0=ebc364554e888fda last=a5a5a5a5a5a5a5a5
ss=16 c=357 o=20 l=43 sh=6 b=0 m=0 u=0 ifnv=9377d9c5e9c86e70 fnv=6f8a4ad9bc44bbb2 b0=50a8c65b6f5f657c last=a5a5a5a5a5a5a5a5
ss=16 c=358 o=26 l=37 sh=11 b=0 m=0 u=0 ifnv=b4f9c6dce9e29c19 fnv=2de19698c8379633 b0=b58c286290363b1e last=a5a5a5a5a5a5a5a5
ss=16 c=359 o=0 l=70 sh=5 b=0 m=0 u=0 ifnv=5002efdc9f405154 fnv=43b9f7a011e6edc5 b0=1a718a68b10d11c0 last=a5a5a5a5a5a5a5a5
ss=16 c=360 o=32 l=11 sh=15 b=0 m=0 u=0 ifnv=c6b43b9a292ff9ce fnv=db9fd65caf529ef9 b0=7f55ec6ed2e4e661 last=a5a5a5a5a5a5a5a5
ss=16 c=361 o=31 l=72 sh=28 b=0 m=0 u=0 ifnv=5fd80315649b6b54 fnv=977a5f28c487f358 b0=e4394e75f3bbbc03 last=a5a5a5a5a5a5a5a5
ss=16 c=362 o=23 l=39 sh=11 b=0 m=0 u=0 ifnv=ace80466ebc4b0fa fnv=9cbd5ea7892e18a8 b0=491eb07b149392a5 last=a5a5a5a5a5a5a5a5
ss=16 c=363 o=9 l=6 sh=31 b=0 m=0 u=0 ifnv=f0ff44a05daed120 fnv=700cd27b9f8b0cd5 b0=ae021282356a6847 last=a5a5a5a5a5a5a5a5
ss=16 c=364 o=28 l=62 sh=24 b=0 m=0 u=0 ifnv=2b090763e835ddc8 fnv=2e9ffbcff5a9f2ea b0=13e7738856413ee9 last=a5a5a5a5a5a5a5a5
ss=16 c=365 o=23 l=34 sh=11 b=0 m=0 u=0 ifnv=b3a957b7c71d48f3 fnv=07324a86e876b1f7 b0=78cbd58e7718148b last=a5a5a5a5a5a5a5a5
ss=16 c=366 o=5 l=76 sh=15 b=0 m=0 u=0 ifnv=544103c6c1e40045 fnv=56eac16064258140 b0=ddaf379598efe92c last=a5a5a5a5a5a5a5a5
ss=16 c=367 o=13 l=50 sh=12 b=0 m=0 u=0 ifnv=dd40c13358d70061 fnv=1044c009d84bd7a4 b0=4294999bb9c6bfce last=a5a5a5a5a5a5a5a5
ss=16 c=368 o=30 l=66 sh=6 b=0 m=0 u=0 ifnv=487c4860151d0cf0 fnv=0f19810d7359e0b0 b0=a778fba1da9d9570 last=a5a5a5a5a5a5a5a5
ss=16 c=369 o=26 l=74 sh=24 b=0 m=0 u=0 ifnv=ee6cbccf993523f9 fnv=4c6728e4fc207afc b0=0c5d5da8fb746b12 last=a5a5a5a5a5a5a5a5
ss=16 c=370 o=14 l=75 sh=30 b=0 m=0 u=0 ifnv=728aa6e3b2d47473 fnv=eac69fe0eef4f689 b0=7141bfae1c4c41b4 last=a5a5a5a5a5a5a5a5
ss=16 c=371 o=26 l=76 sh=7 b=0 m=0 u=0 ifnv=bce9eaad517f7964 fnv=e38b6dea5b12054a b0=d62521b53d231756 last=a5a5a5a5a5a5a5a5
ss=16 c=372 o=31 l=63 sh=18 b=0 m=0 u=0 ifnv=87d7c4922cc51e0f fnv=dc35d31ee05a0fde b0=3b0a83bb5efaecf7 last=a5a5a5a5a5a5a5a5
ss=16 c=373 o=2 l=6 sh=5 b=0 m=0 u=0 ifnv=9a841148d96f8406 fnv=0811952a0cdfad9d b0=a0eee4c17fd1c299 last=a5a5a5a5a5a5a5a5
ss=16 c=374 o=4 l=26 sh=14 b=0 m=0 u=0 ifnv=24bd10c2202e7971 fnv=2e755a4afe5d8751 b0=05d346c8a0a8983b last=a5a5a5a5a5a5a5a5
ss=16 c=375 o=24 l=56 sh=27 b=0 m=0 u=0 ifnv=668142c65ea3573a fnv=f40e41ce701493f6 b0=6ab7a8cec17f6edd last=a5a5a5a5a5a5a5a5
ss=16 c=376 o=30 l=8 sh=17 b=0 m=0 u=0 ifnv=0da35d249cd14c6d fnv=d1ab937a46e5df2c b0=cf9b0ad5e256447f last=a5a5a5a5a5a5a5a5
ss=16 c=377 o=31 l=53 sh=0 b=0 m=0 u=0 ifnv=ce5d63625ac297de fnv=2456c1b8cd3acd4b b0=34806cdb032e1a21 last=a5a5a5a5a5a5a5a5
ss=16 c=378 o=14 l=54 sh=7 b=0 m=0 u=0 ifnv=f4f53e0a7016744e fnv=1506d7b7cec2b99b b0=9964cee12405f0c2 last=a5a5a5a5a5a5a5a5
ss=16 c=379 o=28 l=42 sh=25 b=0 m=0 u=0 ifnv=c469b0840130dcf2 fnv=0708cf910872bd69 b0=fe4830e845dcc564 last=a5a5a5a5a5a5a5a5
ss=32 c=380 o=16 l=27 sh=29 b=0 m=0 u=0 ifnv=ec6621bb5367abe2 fnv=9aa3c90bd02eef43 b0=632d92ee66b39b06 last=a5a5a5a5a5a5a5a5
ss=32 c=381 o=28 l=33 sh=38 b=0 m=0 u=0 ifnv=b2f873782c890d69 fnv=d5bdb1f97ed59ba0 b0=c811f4f4878a71a8 last=a5a5a5a5a5a5a5a5
ss=32 c=382 o=31 l=45 sh=59 b=0 m=0 u=0 ifnv=888a513041da8209 fnv=995fac53e15d0a77 b0=2df655fba861474a last=a5a5a5a5a5a5a5a5
ss=32 c=383 o=3 l=56 sh=7 b=0 m=0 u=0 ifnv=2c90f81f3be648e4 fnv=1c944d69c54ded8e b0=92dab701c9381dec last=a5a5a5a5a5a5a5a5
ss=32 c=384 o=15 l=36 sh=17 b=0 m=0 u=0 ifnv=6785fb3e71540800 fnv=5bd8b91228dc6217 b0=f7be1908ea0ff38d last=a5a5a5a5a5a5a5a5
ss=32 c=385 o=22 l=69 sh=3 b=0 m=0 u=0 ifnv=6e467a4e34461c78 fnv=1778f302170cf8a7 b0=5ca37b0e0be7c82f last=a5a5a5a5a5a5a5a5
ss=32 c=386 o=29 l=39 sh=10 b=0 m=0 u=0 ifnv=209e157abe7ae33d fnv=8f53d503f455a4bf b0=c187dd142cbe9ed1 last=a5a5a5a5a5a5a5a5
ss=32 c=387 o=31 l=76 sh=53 b=0 m=0 u=0 ifnv=b11bac154502c1ef fnv=5c4229f6521b191e b0=266c3f1b4d957473 last=a5a5a5a5a5a5a5a5
ss=32 c=388 o=11 l=78 sh=38 b=0 m=0 u=0 ifnv=bd3ff33f8e2897e4 fnv=badfb6d4ee278d27 b0=8b50a1216e6c4a15 last=a5a5a5a5a5a5a5a5
ss=32 c=389 o=21 l=26 sh=13 b=0 m=0 u=0 ifnv=e65c00c8fc45684a fnv=1d099fc3d01ef676 b0=f03403288f4320b7 last=a5a5a5a5a5a5a5a5
ss=32 c=390 o=12 l=64 sh=40 b=0 m=0 u=0 ifnv=0d5faf6d349b16f5 fnv=3e6cfc30d593b1d5 b0=5519652eb01af658 last=a5a5a5a5a5a5a5a5
ss=32 c=391 o=33 l=13 sh=29 b=0 m=0 u=0 ifnv=b0a308d62ddaca57 fnv=ce8e450380931096 b0=bafdc634d1f1cbfa last=a5a5a5a5a5a5a5a5
ss=32 c=392 o=15 l=36 sh=6 b=0 m=0 u=0 ifnv=82f2392f3f67c96a fnv=4df2051a519de4b2 b0=1fe2283bf2c8a19c last=a5a5a5a5a5a5a5a5
ss=32 c=393 o=28 l=77 sh=2 b=0 m=0 u=0 ifnv=2b2fc67fef812e3c fnv=1d5bfaab2e4c01f0 b0=84c68a4113a0773e last=a5a5a5a5a5a5a5a5
ss=32 c=394 o=1 l=56 sh=21 b=0 m=0 u=0 ifnv=f35761d54b63951c fnv=6166370470af0382 b0=e9aaec4734774d60 last=a5a5a5a5a5a5a5a5
ss=32 c=395 o=22 l=76 sh=30 b=0 m=0 u=0 ifnv=841e74945a050a2c fnv=de44aa8536105744 b0=4e8f4e4e554e2382 last=a5a5a5a5a5a5a5a5
ss=32 c=396 o=5 l=64 sh=20 b=0 m=0 u=0 ifnv=7dac95e4cd4d7d7a fnv=f7c68f9b6cf96083 b0=b373b0547625f923 last=a5a5a5a5a5a5a5a5
ss=32 c=397 o=22 l=28 sh=47 b=0 m=0 u=0 ifnv=53f1a79cb3314129 fnv=7273146dbd309a86 b0=1858125b97fccec5 last=a5a5a5a5a5a5a5a5
ss=32 c=398 o=13 l=24 sh=45 b=0 m=0 u=0 ifnv=193dd8df7f7e2fa3 fnv=ec74ddda57a52228 b0=7d3c7461b8d3a467 last=a5a5a5a5a5a5a5a5
ss=32 c=399 o=23 l=58 sh=40 b=0 m=0 u=0 ifnv=59261df8c35d07d7 fnv=f02815648ed1c527 b0=e220d667d9aa7a09 last=a5a5a5a5a5a5a5a5
ss=32 c=400 o=17 l=75 sh=1 b=0 m=0 u=0 ifnv=fa54dd1b7293f4b7 fnv=7b85b539efcbca25 b0=4705386efa8150ab last=a5a5a5a5a5a5a5a5
ss=32 c=401 o=7 l=57 sh=8 b=0 m=0 u=0 ifnv=b4e176ee3d19b2ea fnv=24e5101f9f1a099c b0=ace999741b59264d last=a5a5a5a5a5a5a5a5
ss=32 c=402 o=33 l=18 sh=25 b=0 m=0 u=0 ifnv=dce78cf953fdc76c fnv=419b24c4802d0b9d b0=11cefb7a3c30fcee last=a5a5a5a5a5a5a5a5
ss=32 c=403 o=21 l=18 sh=38 b=0 m=0 u=0 ifnv=4615bee3299d41ff fnv=f5412ab59c4b1222 b0=76b25d815d07d290 last=a5a5a5a5a5a5a5a5
ss=32 c=404 o=5 l=49 sh=21 b=0 m=0 u=0 ifnv=aad8bae3d63a7533 fnv=5d291a581469b075 b0=db96bf877edea732 last=a5a5a5a5a5a5a5a5
ss=32 c=405 o=8 l=18 sh=27 b=0 m=0 u=0 ifnv=8a61cce8288fd8d1 fnv=cdee0d0a555d52dc b0=407b218e9fb57dd4 last=a5a5a5a5a5a5a5a5
ss=32 c=406 o=23 l=44 sh=31 b=0 m=0 u=0 ifnv=974fe680f3ab620d fnv=32461fc634d22d9d b0=a55f8394c08c5376 last=a5a5a5a5a5a5a5a5
ss=32 c=407 o=14 l=47 sh=60 b=0 m=0 u=0 ifnv=4718dab0f16866f1 fnv=9f2ebbba80437fb4 b0=0a44e59ae1632918 last=a5a5a5a5a5a5a5a5
ss=32 c=408 o=30 l=40 sh=63 b=0 m=0 u=0 ifnv=5b9cf898cfeed3a0 fnv=57a739cbe04c1fc7 b0=6f2847a1023bffb9 last=a5a5a5a5a5a5a5a5
ss=32 c=409 o=3 l=4 sh=4 b=0 m=0 u=0 ifnv=326193a660bc3ae9 fnv=bc69fbbd5b7458cf b0=d40ca9a72312d55b last=a5a5a5a5a5a5a5a5
ss=32 c=410 o=17 l=46 sh=56 b=0 m=0 u=0 ifnv=6aee117530793aa2 fnv=53523a695ded6fb3 b0=39f10aae44e9aafd last=a5a5a5a5a5a5a5a5
ss=32 c=411 o=10 l=65 sh=31 b=0 m=0 u=0 ifnv=374e03220ecf600e fnv=65c7e130bfdfd1f9 b0=9ed56cb465c0809f last=a5a5a5a5a5a5a5a5
ss=32 c=412 o=24 l=18 sh=22 b=0 m=0 u=0 ifnv=145254fed0a76f32 fnv=d6890dc295d4b921 b0=03baceba86975641 last=a5a5a5a5a5a5a5a5
ss=32 c=413 o=28 l=5 sh=21 b=0 m=0 u=0 ifnv=87c25bc38a272515 fnv=4fcb308525738087 b0=689e30c1a76e2ce3 last=a5a5a5a5a5a5a5a5
ss=32 c=414 o=5 l=58 sh=54 b=0 m=0 u=0 ifnv=bd58c745a14ff25b fnv=189912f33ad79818 b0=cd8292c7c8450285 last=a5a5a5a5a5a5a5a5
ss=32 c=415 o=7 l=28 sh=15 b=0 m=0 u=0 ifnv=a603f9f334700f33 fnv=2d0ce52b288187b6 b0=3267f4cde91cd826 last=a5a5a5a5a5a5a5a5
ss=32 c=416 o=13 l=65 sh=35 b=0 m=0 u=0 ifnv=f01ff3b8419104fb fnv=5f6229374a552662 b0=974b56d40af4adc8 last=a5a5a5a5a5a5a5a5
ss=32 c=417 o=20 l=43 sh=6 b=0 m=0 u=0 ifnv=ced0b47bc3b60546 fnv=516d7d961a65a946 b0=fc2fb8da2bcb836a last=a5a5a5a5a5a5a5a5
ss=32 c=418 o=26 l=37 sh=43 b=0 m=0 u=0 ifnv=ff49d9220f3fc81b fnv=46832c326abffe8a b0=61141ae14ca2590c last=a5a5a5a5a5a5a5a5
ss=32 c=419 o=0 l=70 sh=5 b=0 m=0 u=0 ifnv=0816aa31d17d0d6c fnv=6cfa4698796b4ed9 b0=c6f87be76d792fae last=a5a5a5a5a5a5a5a5
ss=32 c=420 o=32 l=11 sh=47 b=0 m=0 u=0 ifnv=bf85a42172a8ce8b fnv=5040ca9038f07c65 b0=2bdddded8e500550 last=a5a5a5a5a5a5a5a5
ss=32 c=421 o=31 l=72 sh=28 b=0 m=0 u=0 ifnv=28df2d86b1667744 fnv=5fcca1af10fdd02f b0=90c13ff4af27dbf1 last=a5a5a5a5a5a5a5a5
ss=32 c=422 o=23 l=39 sh=43 b=0 m=0 u=0 ifnv=87ed0989833972d3 fnv=330d3a355a8a7fc6 b0=f5a5a1fad0feb093 last=a5a5a5a5a5a5a5a5
ss=32 c=423 o=9 l=6 sh=63 b=0 m=0 u=0 ifnv=c02246746f2c0cd1 fnv=715a95c0b457d5a2 b0=5a8a0301f1d58635 last=a5a5a5a5a5a5a5a5
ss=32 c=424 o=28 l=62 sh=56 b=0 m=0 u=0 ifnv=31c62221d8d2a44a fnv=a15e8fa55807c629 b0=bf6e650712ad5cd7 last=a5a5a5a5a5a5a5a5
ss=32 c=425 o=23 l=34 sh=11 b=0 m=0 u=0 ifnv=26ff774836c4c1ec fnv=a09801cf29583dda b0=2453c70d33843279 last=a5a5a5a5a5a5a5a5
ss=32 c=426 o=5 l=76 sh=47 b=0 m=0 u=0 ifnv=9ac4e4e8992b9806 fnv=52169853e3f09b03 b0=89372914545b081b last=a5a5a5a5a5a5a5a5
ss=32 c=427 o=13 l=50 sh=12 b=0 m=0 u=0 ifnv=69289815d0717e0e fnv=3508d61180885d3a b0=ee1b8b1a7532debc last=a5a5a5a5a5a5a5a5
ss=32 c=428 o=30 l=66 sh=6 b=0 m=0 u=0 ifnv=b8616676d4ed507e fnv=256d92d3cf896f01 b0=5300ed209609b45e last=a5a5a5a5a5a5a5a5
ss=32 c=429 o=26 l=74 sh=24 b=0 m=0 u=0 ifnv=297b4bc034b8f31e fnv=4d3b9523a0646c4c b0=b8e44e27b7e08900 last=a5a5a5a5a5a5a5a5
ss=32 c=430 o=14 l=75 sh=62 b=0 m=0 u=0 ifnv=e91673398d60d2e8 fnv=1c37db1411990410 b0=1dc9b02dd8b75fa2 last=a5a5a5a5a5a5a5a5
ss=32 c=431 o=26 l=76 sh=39 b=0 m=0 u=0 ifnv=f72a1a3220efa837 fnv=0d586364f8d21e2d b0=82ad1234f98e3544 last=a5a5a5a5a5a5a5a5
ss=32 c=432 o=31 l=63 sh=18 b=0 m=0 u=0 ifnv=2ac84341b117b260 fnv=a4c8735d152474e1 b0=e791743a1a660be6 last=a5a5a5a5a5a5a5a5
ss=32 c=433 o=2 l=6 sh=37 b=0 m=0 u=0 ifnv=6c54b0872b880196 fnv=b15ee6021197a5e1 b0=4c76d6403b3de187 last=a5a5a5a5a5a5a5a5
ss=32 c=434 o=4 l=26 sh=14 b=0 m=0 u=0 ifnv=3502bfeb88ebbe59 fnv=4179ab119881fcac b0=b15a38475c14b729 last=a5a5a5a5a5a5a5a5
ss=32 c=435 o=24 l=56 sh=27 b=0 m=0 u=0 ifnv=9bb8d50360c1b2bd fnv=3bdceffd8474d520 b0=163f9a4d7deb8ccb last=a5a5a5a5a5a5a5a5
ss=32 c=436 o=30 l=8 sh=49 b=0 m=0 u=0 ifnv=974d2a6d0d033f93 fnv=077399a094139505 b0=7b23fc539ec2626d last=a5a5a5a5a5a5a5a5
ss=32 c=437 o=31 l=53 sh=0 b=0 m=0 u=0 ifnv=08a426608c64cb1a fnv=92642dc946ced48b b0=e0075e5abf99380f last=a5a5a5a5a5a5a5a5
ss=32 c=438 o=14 l=54 sh=39 b=0 m=0 u=0 ifnv=db2d01f78c62ac2a fnv=543b3bdcfb5e5179 b0=45ecbf60e0700eb1 last=a5a5a5a5a5a5a5a5
ss=32 c=439 o=28 l=42 sh=25 b=0 m=0 u=0 ifnv=11c05c255c14e861 fnv=820c208c342fd62f b0=aad021670148e452 last=a5a5a5a5a5a5a5a5
ss=16 c=440 o=1 l=2 sh=0 b=0 m=1 u=0 ifnv=a66d7d29db28dab2 fnv=2616cd7005d4a69e b0=836d0000560a7f0c last=a5a5a5a5a5a5a5a5
ss=16 c=441 o=1 l=2 sh=10 b=0 m=1 u=0 ifnv=b80a928ede0670e8 fnv=64c6eb64e9cd81a4 b0=e573000020950400 last=a5a5a5a5a5a5a5a5
ss=16 c=442 o=1 l=2 sh=15 b=0 m=1 u=0 ifnv=16360bcb5d97a7b7 fnv=8be82daa774bc74b b0=477a0000ee5f0000 last=a5a5a5a5a5a5a5a5
ss=16 c=443 o=1 l=64 sh=0 b=0 m=1 u=0 ifnv=2f20803cc9edb4fb fnv=d38e639015a0c5fb b0=a9800000a67e68f2 last=a5a5a5a5a5a5a5a5
ss=16 c=444 o=1 l=64 sh=10 b=0 m=1 u=0 ifnv=5e2765417514051c fnv=d23698395dfedb48 b0=0b8700007585ffff last=a5a5a5a5a5a5a5a5
ss=16 c=445 o=1 l=64 sh=15 b=0 m=1 u=0 ifnv=c286a1541148dc6c fnv=a951fe36f7e75be1 b0=6d8d0000a72b0000 last=a5a5a5a5a5a5a5a5
ss=16 c=446 o=4 l=5 sh=0 b=0 m=1 u=0 ifnv=36c8cef7dfc529ea fnv=fead361d0f92d025 b0=cf930000bdbf0000 last=a5a5a5a5a5a5a5a5
ss=16 c=447 o=4 l=5 sh=10 b=0 m=1 u=0 ifnv=79fb9faaf1218172 fnv=edc407d988576a42 b0=309a000093610000 last=a5a5a5a5a5a5a5a5
ss=16 c=448 o=4 l=5 sh=15 b=0 m=1 u=0 ifnv=ae1c726e75c513b3 fnv=a5c214b8dff1a8e8 b0=92a0000068030000 last=a5a5a5a5a5a5a5a5
ss=16 c=449 o=4 l=64 sh=0 b=0 m=1 u=0 ifnv=a1a74172965c3aa9 fnv=fa497762a0d7caf2 b0=f4a600003ea50000 last=a5a5a5a5a5a5a5a5
ss=16 c=450 o=4 l=64 sh=10 b=0 m=1 u=0 ifnv=3e3b3bd4caa3a860 fnv=6379168742e932e9 b0=56ad000014470000 last=a5a5a5a5a5a5a5a5
ss=16 c=451 o=4 l=64 sh=15 b=0 m=1 u=0 ifnv=44b95e8d88754c78 fnv=1e34e08b2260a154 b0=b8b30000eae80000 last=a5a5a5a5a5a5a5a5
ss=16 c=452 o=8 l=9 sh=0 b=0 m=1 u=0 ifnv=505eb7299f72e085 fnv=a3804afab762af57 b0=1aba0000c08a0000 last=a5a5a5a5a5a5a5a5
ss=16 c=453 o=8 l=9 sh=10 b=0 m=1 u=0 ifnv=9b81ea03f43118d8 fnv=97b9d6cc9472bf20 b0=7cc00000962c0000 last=a5a5a5a5a5a5a5a5
ss=16 c=454 o=8 l=9 sh=15 b=0 m=1 u=0 ifnv=044ad5ced050e649 fnv=75901441e4a8bedd b0=dec600006bce0000 last=a5a5a5a5a5a5a5a5
ss=16 c=455 o=8 l=64 sh=0 b=0 m=1 u=0 ifnv=f4279ba7662383ff fnv=50a72161edf1237b b0=40cd000041700000 last=a5a5a5a5a5a5a5a5
ss=16 c=456 o=8 l=64 sh=10 b=0 m=1 u=0 ifnv=60b24ad89a4e9f73 fnv=09d09bfe91a2ce43 b0=a1d3000017120000 last=a5a5a5a5a5a5a5a5
ss=16 c=457 o=8 l=64 sh=15 b=0 m=1 u=0 ifnv=a961b301b834507c fnv=ae8702538922dade b0=03da0000edb30000 last=a5a5a5a5a5a5a5a5
ss=16 c=458 o=16 l=17 sh=0 b=0 m=1 u=0 ifnv=5f2f8241ffd6dad1 fnv=386765762897b60b b0=65e00000c3550000 last=a5a5a5a5a5a5a5a5
ss=16 c=459 o=16 l=17 sh=10 b=0 m=1 u=0 ifnv=118c53f19a5908c8 fnv=2a7c1a4a7ffa3656 b0=c7e6000099f70000 last=a5a5a5a5a5a5a5a5
ss=16 c=460 o=16 l=17 sh=15 b=0 m=1 u=0 ifnv=1a3ac730e22af5cb fnv=068dae398b493c5b b0=29ed00006e990000 last=a5a5a5a5a5a5a5a5
ss=16 c=461 o=16 l=64 sh=0 b=0 m=1 u=0 ifnv=2822999f83f21ebb fnv=15db314b0db3eddc b0=8bf30000443b0000 last=a5a5a5a5a5a5a5a5
ss=16 c=462 o=16 l=64 sh=10 b=0 m=1 u=0 ifnv=ff2efaf7874bb057 fnv=06cc03ed112e49d5 b0=edf900001add0000 last=a5a5a5a5a5a5a5a5
ss=16 c=463 o=16 l=64 sh=15 b=0 m=1 u=0 ifnv=02d84b0068496b25 fnv=d7957f2cd1703165 b0=4f000000f07e0000 last=a5a5a5a5a5a5a5a5
ss=16 c=464 o=32 l=33 sh=0 b=0 m=1 u=0 ifnv=291522bfc9f37727 fnv=878bc2f49ec90392 b0=b1060000c6200000 last=a5a5a5a5a5a5a5a5
ss=16 c=465 o=32 l=33 sh=10 b=0 m=1 u=0 ifnv=f09f8154439801b9 fnv=d2c4e8b20ab2c0ff b0=130d00009cc20000 last=a5a5a5a5a5a5a5a5
ss=16 c=466 o=32 l=33 sh=15 b=0 m=1 u=0 ifnv=d075fec40b37c410 fnv=43da9465bfc0fc2d b0=7413000071640000 last=a5a5a5a5a5a5a5a5
ss=16 c=467 o=32 l=64 sh=0 b=0 m=1 u=0 ifnv=5d1f046470e7acc7 fnv=ecffe8cfd7ddefd2 b0=d619000047060000 last=a5a5a5a5a5a5a5a5
ss=16 c=468 o=32 l=64 sh=10 b=0 m=1 u=0 ifnv=5edffbec79fc9c72 fnv=26717f1f59e3b912 b0=382000001da80000 last=a5a5a5a5a5a5a5a5
ss=16 c=469 o=32 l=64 sh=15 b=0 m=1 u=0 ifnv=b5982cbfe7c1330d fnv=42f80a2465a46a57 b0=9a260000f3490000 last=a5a5a5a5a5a5a5a5
ss=32 c=470 o=1 l=2 sh=0 b=0 m=1 u=0 ifnv=9119aef09a86bed9 fnv=c2dbd63f745f42ee b0=fc2c0000310a41f8 last=a5a5a5a5a5a5a5a5
ss=32 c=471 o=1 l=2 sh=10 b=0 m=1 u=0 ifnv=b68e435174563832 fnv=d6d32e7b792e6bb7 b0=5e3300007ca5feff last=a5a5a5a5a5a5a5a5
ss=32 c=472 o=1 l=2 sh=15 b=0 m=1 u=0 ifnv=c735dd77cbe64031 fnv=20bf91448f2baf4f b0=c03900000f210000 last=a5a5a5a5a5a5a5a5
ss=32 c=473 o=1 l=64 sh=0 b=0 m=1 u=0 ifnv=b1c113f98733e434 fnv=f91993c12ca94b96 b0=2240000094265d0d last=a5a5a5a5a5a5a5a5
ss=32 c=474 o=1 l=64 sh=10 b=0 m=1 u=0 ifnv=6c4b769328d7098b fnv=c4e353eb87f289f5 b0=84460000eaaafcff last=a5a5a5a5a5a5a5a5
ss=32 c=475 o=1 l=64 sh=15 b=0 m=1 u=0 ifnv=32138c2751077be0 fnv=faeb776444e2b9d3 b0=e54c0000d5ffffff last=a5a5a5a5a5a5a5a5
ss=32 c=476 o=4 l=5 sh=0 b=0 m=1 u=0 ifnv=b94a0eb564131362 fnv=c0417704fc5c2279 b0=47530000ccb60000 last=a5a5a5a5a5a5a5a5
ss=32 c=477 o=4 l=5 sh=10 b=0 m=1 u=0 ifnv=28c00afd97ca2592 fnv=4abfaba5107f8dd2 b0=a9590000a2580000 last=a5a5a5a5a5a5a5a5
ss=32 c=478 o=4 l=5 sh=15 b=0 m=1 u=0 ifnv=b8a8daa594ba8767 fnv=e6631da25f9e42f6 b0=0b60000078fa0000 last=a5a5a5a5a5a5a5a5
ss=32 c=479 o=4 l=64 sh=0 b=0 m=1 u=0 ifnv=c41ffeae13c184fc fnv=22fd94986caa7af1 b0=6d6600004d9c0000 last=a5a5a5a5a5a5a5a5
ss=32 c=480 o=4 l=64 sh=10 b=0 m=1 u=0 ifnv=4f9298036287af5e fnv=f4cb54cc32501370 b0=cf6c0000233e0000 last=a5a5a5a5a5a5a5a5
ss=32 c=481 o=4 l=64 sh=15 b=0 m=1 u=0 ifnv=a24fcfa13997eb0c fnv=a1888f48874405a1 b0=31730000f9df0000 last=a5a5a5a5a5a5a5a5
ss=32 c=482 o=8 l=9 sh=0 b=0 m=1 u=0 ifnv=f18428e7c28a2c8b fnv=e09908954f7de14a b0=93790000cf810000 last=a5a5a5a5a5a5a5a5
ss=32 c=483 o=8 l=9 sh=10 b=0 m=1 u=0 ifnv=cd1d661a84d535fa fnv=bf8eb562daebaf21 b0=f57f0000a5230000 last=a5a5a5a5a5a5a5a5
ss=32 c=484 o=8 l=9 sh=15 b=0 m=1 u=0 ifnv=87bcd3bb24ddffa5 fnv=37f6444538485fee b0=568600007bc50000 last=a5a5a5a5a5a5a5a5
ss=32 c=485 o=8 l=64 sh=0 b=0 m=1 u=0 ifnv=1710d5deb224e924 fnv=04d4ce44dc6db500 b0=b88c000050670000 last=a5a5a5a5a5a5a5a5
ss=32 c=486 o=8 l=64 sh=10 b=0 m=1 u=0 ifnv=f58c3e060c2503e4 fnv=0b7d6b9c0c2cd0fa b0=1a93000026090000 last=a5a5a5a5a5a5a5a5
ss=32 c=487 o=8 l=64 sh=15 b=0 m=1 u=0 ifnv=283caa61990afada fnv=015f4e5899930aea b0=7c990000fcaa0000 last=a5a5a5a5a5a5a5a5
ss=32 c=488 o=16 l=17 sh=0 b=0 m=1 u=0 ifnv=5b8a0eb3c5f24c93 fnv=a9aeb277ef576a5d b0=de9f0000d24c0000 last=a5a5a5a5a5a5a5a5
ss=32 c=489 o=16 l=17 sh=10 b=0 m=1 u=0 ifnv=7620b7634654bec2 fnv=0d45c602020533f4 b0=40a60000a8ee0000 last=a5a5a5a5a5a5a5a5
ss=32 c=490 o=16 l=17 sh=15 b=0 m=1 u=0 ifnv=2a50943577cd4866 fnv=34ff73fe4de14909 b0=a2ac00007e900000 last=a5a5a5a5a5a5a5a5
ss=32 c=491 o=16 l=64 sh=0 b=0 m=1 u=0 ifnv=0d10e3f7689e211c fnv=300cf5ca4a68f6d9 b0=04b3000053320000 last=a5a5a5a5a5a5a5a5
ss=32 c=492 o=16 l=64 sh=10 b=0 m=1 u=0 ifnv=d153c89baef31a30 fnv=11c16adb09b79123 b0=66b9000029d40000 last=a5a5a5a5a5a5a5a5
ss=32 c=493 o=16 l=64 sh=15 b=0 m=1 u=0 ifnv=bde5414eb9c7e911 fnv=7ba1d7f97639523a b0=c7bf0000ff750000 last=a5a5a5a5a5a5a5a5
ss=32 c=494 o=32 l=33 sh=0 b=0 m=1 u=0 ifnv=cbd7228e5f15ae19 fnv=a5d10ec463dd2e4b b0=29c60000d5170000 last=a5a5a5a5a5a5a5a5
ss=32 c=495 o=32 l=33 sh=10 b=0 m=1 u=0 ifnv=049397197e63dd54 fnv=b0c75a86315b0914 b0=8bcc0000abb90000 last=a5a5a5a5a5a5a5a5
ss=32 c=496 o=32 l=33 sh=15 b=0 m=1 u=0 ifnv=126cc1a4827a605f fnv=87bd56b6224ab6af b0=edd20000815b0000 last=a5a5a5a5a5a5a5a5
ss=32 c=497 o=32 l=64 sh=0 b=0 m=1 u=0 ifnv=d513d04a083985f5 fnv=71e9539fad983b3c b0=4fd9000057fd0000 last=a5a5a5a5a5a5a5a5
ss=32 c=498 o=32 l=64 sh=10 b=0 m=1 u=0 ifnv=2200be100e7f17f4 fnv=763af0e980536f50 b0=b1df00002c9f0000 last=a5a5a5a5a5a5a5a5
ss=32 c=499 o=32 l=64 sh=15 b=0 m=1 u=0 ifnv=527f7539940e8da5 fnv=cd1f53843ccb22fd b0=13e6000002410000 last=a5a5a5a5a5a5a5a5
ss=16 c=500 o=0 l=0 sh=0 b=0 m=0 u=1 ifnv=c1470a01adf17951 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=501 o=0 l=0 sh=7 b=0 m=0 u=1 ifnv=47d54b01aeedc3e1 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=502 o=0 l=1 sh=0 b=0 m=0 u=1 ifnv=bdd0d3d99ce153e7 fnv=d3fe05e3db523fa2 b0=850539f920398426 last=a5a5a5a5a5a5a5a5
ss=16 c=503 o=0 l=1 sh=7 b=0 m=0 u=1 ifnv=b505c2966e5f782c fnv=15234d7b814920f2 b0=eae99aff41105ac8 last=a5a5a5a5a5a5a5a5
ss=16 c=504 o=0 l=40 sh=0 b=0 m=0 u=1 ifnv=e63df2ae95555067 fnv=52c3667995ca1db5 b0=4fcefc0562e72f6a last=a5a5a5a5a5a5a5a5
ss=16 c=505 o=0 l=40 sh=7 b=0 m=0 u=1 ifnv=b16a5097a7d3adda fnv=bf4fefe95c4ea883 b0=b4b25e0c83be050c last=a5a5a5a5a5a5a5a5
ss=16 c=506 o=1 l=1 sh=0 b=0 m=0 u=1 ifnv=d0b95f0e55c931c4 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=507 o=1 l=1 sh=7 b=0 m=0 u=1 ifnv=a42b9a4e67b211f9 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=508 o=1 l=2 sh=0 b=0 m=0 u=1 ifnv=1c3d48968820d6bb fnv=2967a92feb1748e7 b0=a5a5a5a5d64bbc7b last=a5a5a5a5a5a5a5a5
ss=16 c=509 o=1 l=2 sh=7 b=0 m=0 u=1 ifnv=3da20329369b730f fnv=3c7ffff0eac32949 b0=a5a5a5a58926ca93 last=a5a5a5a5a5a5a5a5
ss=16 c=510 o=1 l=40 sh=0 b=0 m=0 u=1 ifnv=f9c403c918f99bc2 fnv=6112309d050611e1 b0=a5a5a5a5f00c1b43 last=a5a5a5a5a5a5a5a5
ss=16 c=511 o=1 l=40 sh=7 b=0 m=0 u=1 ifnv=68a3e008c41c2dbb fnv=fae38e5ada12f72b b0=a5a5a5a58cd1c3d7 last=a5a5a5a5a5a5a5a5
ss=16 c=512 o=2 l=2 sh=0 b=0 m=0 u=1 ifnv=72e04cc56e58227b fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=513 o=2 l=2 sh=7 b=0 m=0 u=1 ifnv=66c1b360bf176ec1 fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=514 o=2 l=3 sh=0 b=0 m=0 u=1 ifnv=3aac9f9ac5223df5 fnv=5527a1523baea762 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=515 o=2 l=3 sh=7 b=0 m=0 u=1 ifnv=09052548e3efa347 fnv=cc5772dcc4b95b70 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=516 o=2 l=40 sh=0 b=0 m=0 u=1 ifnv=9b6a3c4177314e8a fnv=dab37c78dff55af5 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=517 o=2 l=40 sh=7 b=0 m=0 u=1 ifnv=28bbd8a76877061e fnv=f9525a10acc7c96b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=518 o=7 l=7 sh=0 b=0 m=0 u=1 ifnv=c010a315ba6eaeb1 fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=519 o=7 l=7 sh=7 b=0 m=0 u=1 ifnv=f3203d947efb090d fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=520 o=7 l=8 sh=0 b=0 m=0 u=1 ifnv=1a1cc2cf3e122f23 fnv=3f2a9b42b3880098 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=521 o=7 l=8 sh=7 b=0 m=0 u=1 ifnv=a8a24c94eb68241d fnv=9de12a64f45625ec b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=522 o=7 l=40 sh=0 b=0 m=0 u=1 ifnv=01227b0d4dce991a fnv=52eb36ce7c493651 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=523 o=7 l=40 sh=7 b=0 m=0 u=1 ifnv=7e28c34006e50391 fnv=459ffd2a55e2db3c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=524 o=8 l=8 sh=0 b=0 m=0 u=1 ifnv=9fa7a43188379b00 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=525 o=8 l=8 sh=7 b=0 m=0 u=1 ifnv=c144576da7cfe5f1 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=526 o=8 l=9 sh=0 b=0 m=0 u=1 ifnv=299414f9c0c437ad fnv=48ad6ae74b0d59cd b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=527 o=8 l=9 sh=7 b=0 m=0 u=1 ifnv=f1a558d8c1afa85f fnv=393e1cbe8f7ee418 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=528 o=8 l=40 sh=0 b=0 m=0 u=1 ifnv=41c7009e9ce65048 fnv=1a0fa347da15798a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=529 o=8 l=40 sh=7 b=0 m=0 u=1 ifnv=bf86d3444881f1ac fnv=67a4a4c71d3bbdcc b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=530 o=9 l=9 sh=0 b=0 m=0 u=1 ifnv=fd91c2dfcfbb94bd fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=531 o=9 l=9 sh=7 b=0 m=0 u=1 ifnv=e498890788825cd4 fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=532 o=9 l=10 sh=0 b=0 m=0 u=1 ifnv=7c95a93f6c8d016a fnv=5cd16773ddcc0046 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=533 o=9 l=10 sh=7 b=0 m=0 u=1 ifnv=82a49c027ec26603 fnv=a176579b3df8b657 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=534 o=9 l=40 sh=0 b=0 m=0 u=1 ifnv=adbd1a3249b6610a fnv=7dd9060602a3dd47 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=535 o=9 l=40 sh=7 b=0 m=0 u=1 ifnv=6b47270b8aac5ce6 fnv=515840a5b9fafd2a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=536 o=10 l=10 sh=0 b=0 m=0 u=1 ifnv=344eefc6153866c4 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=537 o=10 l=10 sh=7 b=0 m=0 u=1 ifnv=d534a9c8e2541b3a fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=538 o=10 l=11 sh=0 b=0 m=0 u=1 ifnv=9bc19e842ffa0566 fnv=fd5f07fa8adbf103 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=539 o=10 l=11 sh=7 b=0 m=0 u=1 ifnv=2a6dd5a00f5b76fb fnv=0a41c72b6c10b379 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=540 o=10 l=40 sh=0 b=0 m=0 u=1 ifnv=6213adee6635fe8f fnv=fd796da0f4e43fb0 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=541 o=10 l=40 sh=7 b=0 m=0 u=1 ifnv=e27777f97f0612c9 fnv=3b441cfe78494629 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=542 o=16 l=16 sh=0 b=0 m=0 u=1 ifnv=93fc573b50a7b98d fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=543 o=16 l=16 sh=7 b=0 m=0 u=1 ifnv=6cb5aacbd0f443ea fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=544 o=16 l=17 sh=0 b=0 m=0 u=1 ifnv=5cb05cc2502a3850 fnv=8afa4aac3a491544 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=545 o=16 l=17 sh=7 b=0 m=0 u=1 ifnv=a17c42de8cbd0d9c fnv=60f9249f94875086 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=546 o=16 l=40 sh=0 b=0 m=0 u=1 ifnv=1e7abe951fb5ca4c fnv=9223dfab60da7868 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=547 o=16 l=40 sh=7 b=0 m=0 u=1 ifnv=cf42d2747401dd34 fnv=e0654ff5dcb7d7c2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=548 o=17 l=17 sh=0 b=0 m=0 u=1 ifnv=4378c6f2351cff9f fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=549 o=17 l=17 sh=7 b=0 m=0 u=1 ifnv=01097fdf9ab47b6f fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=550 o=17 l=18 sh=0 b=0 m=0 u=1 ifnv=8a7e6626519326d6 fnv=0226a94ecf4185d9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=551 o=17 l=18 sh=7 b=0 m=0 u=1 ifnv=955afd0ff1681cd7 fnv=1eca6af5058926cb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=552 o=17 l=40 sh=0 b=0 m=0 u=1 ifnv=26287da907026a74 fnv=fa8f111082fd0454 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=553 o=17 l=40 sh=7 b=0 m=0 u=1 ifnv=6bba62918e00e822 fnv=02f187f252c05f7a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=554 o=31 l=31 sh=0 b=0 m=0 u=1 ifnv=288bf7e7d5614089 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=555 o=31 l=31 sh=7 b=0 m=0 u=1 ifnv=66fff35103e54770 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=556 o=31 l=32 sh=0 b=0 m=0 u=1 ifnv=8f4afeeee1c5f3da fnv=4077f7de80c5fc25 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=557 o=31 l=32 sh=7 b=0 m=0 u=1 ifnv=d2aac5368843702d fnv=3c8a28a39dc61ab2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=558 o=31 l=40 sh=0 b=0 m=0 u=1 ifnv=75c066f4d97581c9 fnv=398d721d6f71979c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=559 o=31 l=40 sh=7 b=0 m=0 u=1 ifnv=da3314f06b7f61ad fnv=4cae30bb286f8776 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=560 o=32 l=32 sh=0 b=0 m=0 u=1 ifnv=67e7c6d4990b6ba3 fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=561 o=32 l=32 sh=7 b=0 m=0 u=1 ifnv=a2772bd84164da52 fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=562 o=32 l=33 sh=0 b=0 m=0 u=1 ifnv=6df6f0b2c8bf0c29 fnv=75193cef07c9918e b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=563 o=32 l=33 sh=7 b=0 m=0 u=1 ifnv=d3bff0a3496ebb6f fnv=1b75be385b8556ef b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=564 o=32 l=40 sh=0 b=0 m=0 u=1 ifnv=d2f04a07ef18e69a fnv=c2e32a5f9bdebf83 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=565 o=32 l=40 sh=7 b=0 m=0 u=1 ifnv=357bfd5e9f66c5e4 fnv=dc22c80c458b2ba1 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=566 o=33 l=33 sh=0 b=0 m=0 u=1 ifnv=9838add1d37afa8f fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=567 o=33 l=33 sh=7 b=0 m=0 u=1 ifnv=9a0e80142b83bdd5 fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=568 o=33 l=34 sh=0 b=0 m=0 u=1 ifnv=8baed89a61a63aca fnv=a1581daa0ab9365d b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=569 o=33 l=34 sh=7 b=0 m=0 u=1 ifnv=8467b02e54cfc706 fnv=9c3682ae08d7eed5 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=570 o=33 l=40 sh=0 b=0 m=0 u=1 ifnv=c054201e312c21c4 fnv=7148d904e9457959 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=571 o=33 l=40 sh=7 b=0 m=0 u=1 ifnv=54a4a2fe8e2650e6 fnv=1c0d82a45f46000e b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=572 o=0 l=0 sh=0 b=1 m=0 u=1 ifnv=7816dfa865cae7a7 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=573 o=0 l=0 sh=7 b=1 m=0 u=1 ifnv=51e1cf57a085469e fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=574 o=0 l=1 sh=0 b=1 m=0 u=1 ifnv=1ecdf1b9c8ef1c12 fnv=fc83bb1736cc36cc b0=ed41c1c468baa8aa last=a5a5a5a5a5a5a5a5
ss=16 c=575 o=0 l=1 sh=7 b=1 m=0 u=1 ifnv=2ab3eac770f77493 fnv=d53935a579f33495 b0=522623cb89917e4c last=a5a5a5a5a5a5a5a5
ss=16 c=576 o=0 l=40 sh=0 b=1 m=0 u=1 ifnv=95eeba436dcd6fcd fnv=f88b3e4fabfbdecb b0=b70a85d1aa6854ee last=a5a5a5a5a5a5a5a5
ss=16 c=577 o=0 l=40 sh=7 b=1 m=0 u=1 ifnv=261bf1e4992fc92c fnv=0d2814035ada5cfb b0=1cefe6d7cb3f2a90 last=a5a5a5a5a5a5a5a5
ss=16 c=578 o=1 l=1 sh=0 b=1 m=0 u=1 ifnv=7150d581533e9c81 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=579 o=1 l=1 sh=7 b=1 m=0 u=1 ifnv=d63d786bdfc831c4 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=580 o=1 l=2 sh=0 b=1 m=0 u=1 ifnv=4175017172cdb139 fnv=3e41f6807b73a563 b0=a5a5a5a52ec5ab75 last=a5a5a5a5a5a5a5a5
ss=16 c=581 o=1 l=2 sh=7 b=1 m=0 u=1 ifnv=9d1514e27d0fbcf7 fnv=621603126e1a4e55 b0=a5a5a5a54f9c8117 last=a5a5a5a5a5a5a5a5
ss=16 c=582 o=1 l=40 sh=0 b=1 m=0 u=1 ifnv=1c26fe778427aaa0 fnv=d6a4036bbac41a9d b0=a5a5a5a5707357b9 last=a5a5a5a5a5a5a5a5
ss=16 c=583 o=1 l=40 sh=7 b=1 m=0 u=1 ifnv=00c2cad00f2c3cdc fnv=1ecdea7d0b2037fb b0=a5a5a5a5914a2d5b last=a5a5a5a5a5a5a5a5
ss=16 c=584 o=2 l=2 sh=0 b=1 m=0 u=1 ifnv=302d978d5bc57423 fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=585 o=2 l=2 sh=7 b=1 m=0 u=1 ifnv=c1029ad274adac6b fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=586 o=2 l=3 sh=0 b=1 m=0 u=1 ifnv=e9b572232f4f84e2 fnv=3d958dad37e83892 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=587 o=2 l=3 sh=7 b=1 m=0 u=1 ifnv=dc3597d55f80295a fnv=9b7a55f847684d61 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=588 o=2 l=40 sh=0 b=1 m=0 u=1 ifnv=aec1afa83b2253ce fnv=bcb3ba747660cdfa b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=589 o=2 l=40 sh=7 b=1 m=0 u=1 ifnv=5c602fa744a47bf6 fnv=465a517ae7af1bf9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=590 o=7 l=7 sh=0 b=1 m=0 u=1 ifnv=b751a04cd21492ba fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=591 o=7 l=7 sh=7 b=1 m=0 u=1 ifnv=3f41770d7b46fee2 fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=592 o=7 l=8 sh=0 b=1 m=0 u=1 ifnv=9582146ca56f1a14 fnv=cbab1a3d5b36c4c9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=593 o=7 l=8 sh=7 b=1 m=0 u=1 ifnv=4db9e4a5ccfb1a96 fnv=75399dff9a0805a5 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=594 o=7 l=40 sh=0 b=1 m=0 u=1 ifnv=ac7942fe8447c371 fnv=ce7cf0ce78564c46 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=595 o=7 l=40 sh=7 b=1 m=0 u=1 ifnv=f29a351ed3ee0c2b fnv=cbf24e86b414c873 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=596 o=8 l=8 sh=0 b=1 m=0 u=1 ifnv=6414579a9f1a1770 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=597 o=8 l=8 sh=7 b=1 m=0 u=1 ifnv=8a0a9eb147802911 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=598 o=8 l=9 sh=0 b=1 m=0 u=1 ifnv=492ec9963742cf04 fnv=ea41dad8fcc9a93c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=599 o=8 l=9 sh=7 b=1 m=0 u=1 ifnv=bf516da293a954e0 fnv=e49706155ea9dbed b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=600 o=8 l=40 sh=0 b=1 m=0 u=1 ifnv=560096c26c2a6e3f fnv=0ad024d8a1a793ec b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=601 o=8 l=40 sh=7 b=1 m=0 u=1 ifnv=8b7c91d599fb421d fnv=409046cc84943838 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=602 o=9 l=9 sh=0 b=1 m=0 u=1 ifnv=33d5ca05d1935d6d fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=603 o=9 l=9 sh=7 b=1 m=0 u=1 ifnv=7d2400574ed119b2 fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=604 o=9 l=10 sh=0 b=1 m=0 u=1 ifnv=ab92b407e262b0d1 fnv=69d41616af83149f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=605 o=9 l=10 sh=7 b=1 m=0 u=1 ifnv=f577bc29c767c7de fnv=7036ef5c8755d1e7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=606 o=9 l=40 sh=0 b=1 m=0 u=1 ifnv=baa389b8e6a6ac4d fnv=e8f19883050dd84c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=607 o=9 l=40 sh=7 b=1 m=0 u=1 ifnv=69f3ac3dde056bc0 fnv=183295c96e9b525f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=608 o=10 l=10 sh=0 b=1 m=0 u=1 ifnv=9033983b6aa362f4 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=609 o=10 l=10 sh=7 b=1 m=0 u=1 ifnv=e1a85c29b04b61c9 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=610 o=10 l=11 sh=0 b=1 m=0 u=1 ifnv=49eda5e4e3bcf6c9 fnv=ed96f68ec9994708 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=611 o=10 l=11 sh=7 b=1 m=0 u=1 ifnv=d8709f0763d207bd fnv=58715526d9f08e30 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=612 o=10 l=40 sh=0 b=1 m=0 u=1 ifnv=2e96412bd58f954f fnv=3f2bb6245c9cc2e1 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=613 o=10 l=40 sh=7 b=1 m=0 u=1 ifnv=7392a89994145c3c fnv=a75335ca9f5d9525 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=614 o=16 l=16 sh=0 b=1 m=0 u=1 ifnv=6996a5dd6eb3dfb8 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=615 o=16 l=16 sh=7 b=1 m=0 u=1 ifnv=ef1e8d835ec501d9 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=616 o=16 l=17 sh=0 b=1 m=0 u=1 ifnv=acc04eb6ba48b373 fnv=1073168d89dcbe8a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=617 o=16 l=17 sh=7 b=1 m=0 u=1 ifnv=c280e547885e75af fnv=10df2d0ae1be7703 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=618 o=16 l=40 sh=0 b=1 m=0 u=1 ifnv=74dfb96c4e7bd0bd fnv=3a5fb49ed509dc28 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=619 o=16 l=40 sh=7 b=1 m=0 u=1 ifnv=7f48bfe53c454646 fnv=3ceb84074a8fd00a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=620 o=17 l=17 sh=0 b=1 m=0 u=1 ifnv=da65a4866ea70a80 fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=621 o=17 l=17 sh=7 b=1 m=0 u=1 ifnv=acef72fefba2bbf3 fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=622 o=17 l=18 sh=0 b=1 m=0 u=1 ifnv=b84b1a7bf90c2bdf fnv=6236562904c5b743 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=623 o=17 l=18 sh=7 b=1 m=0 u=1 ifnv=6e8279f7fe79d895 fnv=c94b997a7772e8ab b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=624 o=17 l=40 sh=0 b=1 m=0 u=1 ifnv=1b16ca5071127eec fnv=2804c288ccbcb039 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=625 o=17 l=40 sh=7 b=1 m=0 u=1 ifnv=fedc44469c74f380 fnv=f3fa41c61c9fddd3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=626 o=31 l=31 sh=0 b=1 m=0 u=1 ifnv=b832c1c95b667fe5 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=627 o=31 l=31 sh=7 b=1 m=0 u=1 ifnv=64a21b560c34711d fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=628 o=31 l=32 sh=0 b=1 m=0 u=1 ifnv=ae107efce342b795 fnv=ee2396bcff1625f2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=629 o=31 l=32 sh=7 b=1 m=0 u=1 ifnv=f236dc60288fdab8 fnv=0e776ecdbac195fc b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=630 o=31 l=40 sh=0 b=1 m=0 u=1 ifnv=bbeb54dc484aed01 fnv=bfd5a5cbedc864a0 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=631 o=31 l=40 sh=7 b=1 m=0 u=1 ifnv=e1eb13ea296d2c11 fnv=dab6110f18242198 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=632 o=32 l=32 sh=0 b=1 m=0 u=1 ifnv=f6a6e63d35559632 fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=633 o=32 l=32 sh=7 b=1 m=0 u=1 ifnv=97eb2d4d4a299523 fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=634 o=32 l=33 sh=0 b=1 m=0 u=1 ifnv=838dfc27ea02d1a6 fnv=4e4dab269967a9e9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=635 o=32 l=33 sh=7 b=1 m=0 u=1 ifnv=b37c73b43781417c fnv=621dd245fbe3737d b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=636 o=32 l=40 sh=0 b=1 m=0 u=1 ifnv=29702281abbab557 fnv=2b976dfe937bea6e b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=637 o=32 l=40 sh=7 b=1 m=0 u=1 ifnv=171986b8dd78865e fnv=1f2ee681a76248dc b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=638 o=33 l=33 sh=0 b=1 m=0 u=1 ifnv=1231fbf58707042f fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=639 o=33 l=33 sh=7 b=1 m=0 u=1 ifnv=0f18bd9b05d9288d fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=640 o=33 l=34 sh=0 b=1 m=0 u=1 ifnv=673f109e1667a17c fnv=7b25778bcac62359 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=641 o=33 l=34 sh=7 b=1 m=0 u=1 ifnv=5b466615d3bf6c18 fnv=8a7d828c6f8b8a79 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=642 o=33 l=40 sh=0 b=1 m=0 u=1 ifnv=a43d8f4b5ea589ec fnv=05dc9b441b3d15ff b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=16 c=643 o=33 l=40 sh=7 b=1 m=0 u=1 ifnv=f5bb6952b4f38e7b fnv=e7d5d58134129a9a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=644 o=0 l=0 sh=0 b=0 m=0 u=1 ifnv=22015f16e80f6e3e fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=645 o=0 l=0 sh=7 b=0 m=0 u=1 ifnv=f70fbd7eba884947 fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=646 o=0 l=1 sh=0 b=0 m=0 u=1 ifnv=3a3ee318e5583657 fnv=a57b55844562b4c7 b0=557e4990b03bcd2e last=a5a5a5a5a5a5a5a5
ss=32 c=647 o=0 l=1 sh=7 b=0 m=0 u=1 ifnv=8b634de4c88d56cb fnv=316052e56b1fc532 b0=ba62ab96d112a3d0 last=a5a5a5a5a5a5a5a5
ss=32 c=648 o=0 l=40 sh=0 b=0 m=0 u=1 ifnv=d03de5f6a77fc707 fnv=de6c01489c8d9ba0 b0=1f470d9df2e97872 last=a5a5a5a5a5a5a5a5
ss=32 c=649 o=0 l=40 sh=7 b=0 m=0 u=1 ifnv=16c2a636e45f55b3 fnv=51dd4334d7c51154 b0=842b6fa313c14e14 last=a5a5a5a5a5a5a5a5
ss=32 c=650 o=1 l=1 sh=0 b=0 m=0 u=1 ifnv=7001fd5e4d3e0104 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=651 o=1 l=1 sh=7 b=0 m=0 u=1 ifnv=842dc39273412fc3 fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=652 o=1 l=2 sh=0 b=0 m=0 u=1 ifnv=988991ace1336c3a fnv=8e3db4fc8f991b32 b0=a5a5a5a57746d079 last=a5a5a5a5a5a5a5a5
ss=32 c=653 o=1 l=2 sh=7 b=0 m=0 u=1 ifnv=d38ec43e4fc4c1eb fnv=c75334cdfcdd4886 b0=a5a5a5a5971da61b last=a5a5a5a5a5a5a5a5
ss=32 c=654 o=1 l=40 sh=0 b=0 m=0 u=1 ifnv=d605899553caf82f fnv=cbdca4deace0bcc0 b0=a5a5a5a5b8f47bbd last=a5a5a5a5a5a5a5a5
ss=32 c=655 o=1 l=40 sh=7 b=0 m=0 u=1 ifnv=2f35972933ccfc33 fnv=3cd662aa4b281641 b0=a5a5a5a5d9cb515f last=a5a5a5a5a5a5a5a5
ss=32 c=656 o=2 l=2 sh=0 b=0 m=0 u=1 ifnv=96078eb6b1dc095f fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=657 o=2 l=2 sh=7 b=0 m=0 u=1 ifnv=a57d7f3aaac23ab3 fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=658 o=2 l=3 sh=0 b=0 m=0 u=1 ifnv=b2387377d3825c1b fnv=a12d16b8ff724a6d b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=659 o=2 l=3 sh=7 b=0 m=0 u=1 ifnv=e98ff1b781a11c64 fnv=495faa831288332a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=660 o=2 l=40 sh=0 b=0 m=0 u=1 ifnv=091881950d1ee645 fnv=88ac235ec6ff7f74 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=661 o=2 l=40 sh=7 b=0 m=0 u=1 ifnv=ed3792207072cb09 fnv=aef781f17c6f41fc b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=662 o=7 l=7 sh=0 b=0 m=0 u=1 ifnv=0b819927e8856c44 fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=663 o=7 l=7 sh=7 b=0 m=0 u=1 ifnv=1e42756c2d7a9ccb fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=664 o=7 l=8 sh=0 b=0 m=0 u=1 ifnv=1ecd68a667a39a96 fnv=bc38e29d66c6f9d1 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=665 o=7 l=8 sh=7 b=0 m=0 u=1 ifnv=6e6e93b7129f55cc fnv=31cf718c4e064b5f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=666 o=7 l=40 sh=0 b=0 m=0 u=1 ifnv=ea453af6d13bc627 fnv=ae7bfb43ece73f64 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=667 o=7 l=40 sh=7 b=0 m=0 u=1 ifnv=3644d251edae56e6 fnv=825054657d20c173 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=668 o=8 l=8 sh=0 b=0 m=0 u=1 ifnv=c49af41c8e380472 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=669 o=8 l=8 sh=7 b=0 m=0 u=1 ifnv=6220dcf4c4c2276e fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=670 o=8 l=9 sh=0 b=0 m=0 u=1 ifnv=6f2c56d6b9540cc1 fnv=363e2e4b49eaacee b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=671 o=8 l=9 sh=7 b=0 m=0 u=1 ifnv=7ef1a4bc6b51d5c6 fnv=84f186ef1b2bc6a7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=672 o=8 l=40 sh=0 b=0 m=0 u=1 ifnv=a6e359ac664142c8 fnv=59d3803daf0b3369 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=673 o=8 l=40 sh=7 b=0 m=0 u=1 ifnv=e5306e3963b99aa8 fnv=6c4892de0b7b0d2b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=674 o=9 l=9 sh=0 b=0 m=0 u=1 ifnv=733ca4cfa8aa4543 fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=675 o=9 l=9 sh=7 b=0 m=0 u=1 ifnv=37ad0d37c1f989b7 fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=676 o=9 l=10 sh=0 b=0 m=0 u=1 ifnv=01cb97faba9cdd15 fnv=5d6f9b10fc4a1e88 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=677 o=9 l=10 sh=7 b=0 m=0 u=1 ifnv=e84bdcec498eae07 fnv=e47208f559066da6 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=678 o=9 l=40 sh=0 b=0 m=0 u=1 ifnv=5b88f991c8d7a3f7 fnv=89eb2fdedf37f82c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=679 o=9 l=40 sh=7 b=0 m=0 u=1 ifnv=f18804e554d1c376 fnv=e44ad166469355a9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=680 o=10 l=10 sh=0 b=0 m=0 u=1 ifnv=62068a3fd503cfb0 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=681 o=10 l=10 sh=7 b=0 m=0 u=1 ifnv=ef67910ebd1a5a80 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=682 o=10 l=11 sh=0 b=0 m=0 u=1 ifnv=52cf01c225c20879 fnv=a3ac2520451bddbc b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=683 o=10 l=11 sh=7 b=0 m=0 u=1 ifnv=dc71e58f533434bc fnv=7199da2e75d2a924 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=684 o=10 l=40 sh=0 b=0 m=0 u=1 ifnv=1d1e4e217a56780e fnv=3980fb0075fc2860 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=685 o=10 l=40 sh=7 b=0 m=0 u=1 ifnv=290498a95558a462 fnv=e83d9f1a84abff5d b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=686 o=16 l=16 sh=0 b=0 m=0 u=1 ifnv=c2ce7faa9117c910 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=687 o=16 l=16 sh=7 b=0 m=0 u=1 ifnv=7a879a87ac58d467 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=688 o=16 l=17 sh=0 b=0 m=0 u=1 ifnv=5c6126a2e41d22ca fnv=aa30cb7815ee1074 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=689 o=16 l=17 sh=7 b=0 m=0 u=1 ifnv=732d917b94fb3cf9 fnv=ec347e89c748e337 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=690 o=16 l=40 sh=0 b=0 m=0 u=1 ifnv=cabe71398c106eca fnv=b1256ff565d76c33 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=691 o=16 l=40 sh=7 b=0 m=0 u=1 ifnv=1eebbba44c3905b7 fnv=f2de76856f4bf6a7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=692 o=17 l=17 sh=0 b=0 m=0 u=1 ifnv=ebe69cfc0f23120e fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=693 o=17 l=17 sh=7 b=0 m=0 u=1 ifnv=297fe14f7f9e9c96 fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=694 o=17 l=18 sh=0 b=0 m=0 u=1 ifnv=19238c301ba2537c fnv=974370ad067ad575 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=695 o=17 l=18 sh=7 b=0 m=0 u=1 ifnv=58044a46d1cce2d3 fnv=31a33f75a0884404 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=696 o=17 l=40 sh=0 b=0 m=0 u=1 ifnv=b87341b3398cea66 fnv=8875883bf12711ea b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=697 o=17 l=40 sh=7 b=0 m=0 u=1 ifnv=404f7cdf0ec88ce9 fnv=9a5af0af3bbac89c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=698 o=31 l=31 sh=0 b=0 m=0 u=1 ifnv=3494cc79e5356c8e fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=699 o=31 l=31 sh=7 b=0 m=0 u=1 ifnv=092153fedb6db015 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=700 o=31 l=32 sh=0 b=0 m=0 u=1 ifnv=23b6d27ac95bff06 fnv=5f6e0580655c57f4 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=701 o=31 l=32 sh=7 b=0 m=0 u=1 ifnv=52c19530635f7d3d fnv=6890528594947324 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=702 o=31 l=40 sh=0 b=0 m=0 u=1 ifnv=362e2dd3fbacd657 fnv=4002eedbc155090a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=703 o=31 l=40 sh=7 b=0 m=0 u=1 ifnv=96403c6bbfacb9b3 fnv=5549ac1d0ea298cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=704 o=32 l=32 sh=0 b=0 m=0 u=1 ifnv=679e340ce0b63f7a fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=705 o=32 l=32 sh=7 b=0 m=0 u=1 ifnv=a632d31704f20cbe fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=706 o=32 l=33 sh=0 b=0 m=0 u=1 ifnv=b61612a298c1ee29 fnv=ff1977bb7ed22cc7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=707 o=32 l=33 sh=7 b=0 m=0 u=1 ifnv=2a2bd155466c9ae2 fnv=76cc1b377eb79c53 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=708 o=32 l=40 sh=0 b=0 m=0 u=1 ifnv=be8daf8bc156e6b7 fnv=e95ec228d4c13f25 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=709 o=32 l=40 sh=7 b=0 m=0 u=1 ifnv=ecf457e61f9c0849 fnv=56e9b18c908d870a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=710 o=33 l=33 sh=0 b=0 m=0 u=1 ifnv=26797bc7cbf3d435 fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=711 o=33 l=33 sh=7 b=0 m=0 u=1 ifnv=66f28c132ea067ad fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=712 o=33 l=34 sh=0 b=0 m=0 u=1 ifnv=d3e5e8eada6111e7 fnv=ac26a625f39e04e7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=713 o=33 l=34 sh=7 b=0 m=0 u=1 ifnv=04f63568efb8acf2 fnv=2e22f8e0c8f92b53 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=714 o=33 l=40 sh=0 b=0 m=0 u=1 ifnv=ac4e82385e319873 fnv=db844e20002285a5 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=715 o=33 l=40 sh=7 b=0 m=0 u=1 ifnv=01e1126ecb574aac fnv=623f36e521411262 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=716 o=0 l=0 sh=0 b=1 m=0 u=1 ifnv=8a870a31edc8fbbc fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=717 o=0 l=0 sh=7 b=1 m=0 u=1 ifnv=c3d799c4727b735a fnv=a55368782c03f863 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=718 o=0 l=1 sh=0 b=1 m=0 u=1 ifnv=32933076293006f0 fnv=331d5043537829c7 b0=bdbad15bf8bcf1b2 last=a5a5a5a5a5a5a5a5
ss=32 c=719 o=0 l=1 sh=7 b=1 m=0 u=1 ifnv=f4158940c868b4ff fnv=edf20250934b05b3 b0=229f33621994c754 last=a5a5a5a5a5a5a5a5
ss=32 c=720 o=0 l=40 sh=0 b=1 m=0 u=1 ifnv=5d742cab13d86d0c fnv=f7bd3618d952f968 b0=878395683a6b9df6 last=a5a5a5a5a5a5a5a5
ss=32 c=721 o=0 l=40 sh=7 b=1 m=0 u=1 ifnv=5fceb739dea1fada fnv=f34cf1200143b5fc b0=ec67f76e5b427398 last=a5a5a5a5a5a5a5a5
ss=32 c=722 o=1 l=1 sh=0 b=1 m=0 u=1 ifnv=a8e0ffb79664a51d fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=723 o=1 l=1 sh=7 b=1 m=0 u=1 ifnv=ac81d69efff7cb0e fnv=482d9afacf35b8cf b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=724 o=1 l=2 sh=0 b=1 m=0 u=1 ifnv=be4bcfa18150a623 fnv=454f8c40d308b60b b0=a5a5a5a5bec7f47d last=a5a5a5a5a5a5a5a5
ss=32 c=725 o=1 l=2 sh=7 b=1 m=0 u=1 ifnv=dc0aec258ec52f58 fnv=62447b69dae73105 b0=a5a5a5a5df9eca1f last=a5a5a5a5a5a5a5a5
ss=32 c=726 o=1 l=40 sh=0 b=1 m=0 u=1 ifnv=b2340a1eca9c57c3 fnv=6206a281970cd6eb b0=a5a5a5a50076a0c1 last=a5a5a5a5a5a5a5a5
ss=32 c=727 o=1 l=40 sh=7 b=1 m=0 u=1 ifnv=1a003b941ce6c67b fnv=9a164b572c352df9 b0=a5a5a5a5214d7663 last=a5a5a5a5a5a5a5a5
ss=32 c=728 o=2 l=2 sh=0 b=1 m=0 u=1 ifnv=875e1192e63c0bb2 fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=729 o=2 l=2 sh=7 b=1 m=0 u=1 ifnv=bc801d0618067cdf fnv=84faa3a09c06e00b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=730 o=2 l=3 sh=0 b=1 m=0 u=1 ifnv=96e3db99f6f43048 fnv=5bd266776a5588ea b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=731 o=2 l=3 sh=7 b=1 m=0 u=1 ifnv=0f20c24d8136b238 fnv=318853775656aa7c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=732 o=2 l=40 sh=0 b=1 m=0 u=1 ifnv=730b8a37e8cc67f7 fnv=a9779349019a1e6b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=733 o=2 l=40 sh=7 b=1 m=0 u=1 ifnv=934034c648feb4b5 fnv=618df478c950fd12 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=734 o=7 l=7 sh=0 b=1 m=0 u=1 ifnv=df99c83d4f59278b fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=735 o=7 l=7 sh=7 b=1 m=0 u=1 ifnv=8beb07638ff8aef2 fnv=18641523cd34b187 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=736 o=7 l=8 sh=0 b=1 m=0 u=1 ifnv=cc1157bae6ac5d3f fnv=d0e2ff286cf2d6fb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=737 o=7 l=8 sh=7 b=1 m=0 u=1 ifnv=fcfc1e667dc4f2cc fnv=403cdf119198e0b9 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=738 o=7 l=40 sh=0 b=1 m=0 u=1 ifnv=a73d4568fdd36158 fnv=5a277271546e0e97 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=739 o=7 l=40 sh=7 b=1 m=0 u=1 ifnv=47ab582b69f66537 fnv=c0a534b6a5a29e3b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=740 o=8 l=8 sh=0 b=1 m=0 u=1 ifnv=5b3af53ff1f94370 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=741 o=8 l=8 sh=7 b=1 m=0 u=1 ifnv=534be63e00edee82 fnv=49325272205eb3c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=742 o=8 l=9 sh=0 b=1 m=0 u=1 ifnv=90996aa0c7f7d2f8 fnv=0ceebc9cd72aa339 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=743 o=8 l=9 sh=7 b=1 m=0 u=1 ifnv=5fefc17e89a5116a fnv=f221dc33586011a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=744 o=8 l=40 sh=0 b=1 m=0 u=1 ifnv=506b0a5c0178f22c fnv=9154e61caa91aa9f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=745 o=8 l=40 sh=7 b=1 m=0 u=1 ifnv=cbf8b1eddd2f04a5 fnv=5925d4c7e6e332b2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=746 o=9 l=9 sh=0 b=1 m=0 u=1 ifnv=72a197f7d7d28fab fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=747 o=9 l=9 sh=7 b=1 m=0 u=1 ifnv=6c421330f67ef18f fnv=94b3177c712beb2f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=748 o=9 l=10 sh=0 b=1 m=0 u=1 ifnv=38d75c6a691129ff fnv=5a76e291bd011199 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=749 o=9 l=10 sh=7 b=1 m=0 u=1 ifnv=def042267ff941bb fnv=550614ed6c932f26 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=750 o=9 l=40 sh=0 b=1 m=0 u=1 ifnv=a9b6132b87e59313 fnv=22c0c629352d3435 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=751 o=9 l=40 sh=7 b=1 m=0 u=1 ifnv=912f02423be712fe fnv=70d8ef59f5b6f8a2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=752 o=10 l=10 sh=0 b=1 m=0 u=1 ifnv=d8d1cd4fb1541a79 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=753 o=10 l=10 sh=7 b=1 m=0 u=1 ifnv=bfb2b820f9233512 fnv=56beb22243d228eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=754 o=10 l=11 sh=0 b=1 m=0 u=1 ifnv=6cb1e014b459c940 fnv=d222cf21399e0de5 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=755 o=10 l=11 sh=7 b=1 m=0 u=1 ifnv=995fd3701236d18a fnv=b9f8b1a20651d4b0 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=756 o=10 l=40 sh=0 b=1 m=0 u=1 ifnv=6e949c7b01bd3e3f fnv=e523f6f93bbb4c58 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=757 o=10 l=40 sh=7 b=1 m=0 u=1 ifnv=6271ff3c743e643a fnv=45890850d1f4add3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=758 o=16 l=16 sh=0 b=1 m=0 u=1 ifnv=faa9cf2d5ce6b9b4 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=759 o=16 l=16 sh=7 b=1 m=0 u=1 ifnv=374f0f2330c31668 fnv=7d1a5374db3a11a3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=760 o=16 l=17 sh=0 b=1 m=0 u=1 ifnv=f2250026f20b2311 fnv=c354953fda9325c3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=761 o=16 l=17 sh=7 b=1 m=0 u=1 ifnv=bee60b9d869b12be fnv=db8935e04681b068 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=762 o=16 l=40 sh=0 b=1 m=0 u=1 ifnv=df95a4e8bc5404e5 fnv=1134303ccd01c651 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=763 o=16 l=40 sh=7 b=1 m=0 u=1 ifnv=ea8de6227dbb7ff7 fnv=13babb730aeddb4a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=764 o=17 l=17 sh=0 b=1 m=0 u=1 ifnv=eb0fe213cb8c50c9 fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=765 o=17 l=17 sh=7 b=1 m=0 u=1 ifnv=909f19045bb19e24 fnv=5aac791e49054c0f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=766 o=17 l=18 sh=0 b=1 m=0 u=1 ifnv=30142b09909aebf7 fnv=f399a24d9a7fc03c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=767 o=17 l=18 sh=7 b=1 m=0 u=1 ifnv=a5575a03de0975d6 fnv=af1a74529bec5ff7 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=768 o=17 l=40 sh=0 b=1 m=0 u=1 ifnv=56fcd5e978c3a577 fnv=3e3d880885cf4c2c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=769 o=17 l=40 sh=7 b=1 m=0 u=1 ifnv=29966c938fe6b954 fnv=952ed093ae96b8eb b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=770 o=31 l=31 sh=0 b=1 m=0 u=1 ifnv=552167bc0b7248a9 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=771 o=31 l=31 sh=7 b=1 m=0 u=1 ifnv=e62cfe7bef1bf328 fnv=32b223fc0dd1cc27 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=772 o=31 l=32 sh=0 b=1 m=0 u=1 ifnv=cd0ea51e7652a01b fnv=0eacf240571ba9d2 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=773 o=31 l=32 sh=7 b=1 m=0 u=1 ifnv=04e3530e1cfce876 fnv=315151e4d1cfec7c b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=774 o=31 l=40 sh=0 b=1 m=0 u=1 ifnv=6f9f78de61ca2ee6 fnv=da6aedda55f9108d b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=775 o=31 l=40 sh=7 b=1 m=0 u=1 ifnv=d1c6908aea829182 fnv=fe4785cd3cedfc03 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=776 o=32 l=32 sh=0 b=1 m=0 u=1 ifnv=858d7fe41d3f27b5 fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=777 o=32 l=32 sh=7 b=1 m=0 u=1 ifnv=d563ba09c5d2cf2b fnv=fcea8d19c8298be3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=778 o=32 l=33 sh=0 b=1 m=0 u=1 ifnv=3c833d409122f414 fnv=4979b0a9ed1a9952 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=779 o=32 l=33 sh=7 b=1 m=0 u=1 ifnv=761eaaa7612ec4ed fnv=0f8bc682c0e74650 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=780 o=32 l=40 sh=0 b=1 m=0 u=1 ifnv=8dfb42a0a42ccc88 fnv=8a8d0ed639f49e65 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=781 o=32 l=40 sh=7 b=1 m=0 u=1 ifnv=13f6cab8c186e615 fnv=f89c407eca75e641 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=782 o=33 l=33 sh=0 b=1 m=0 u=1 ifnv=99df441e5cbf436e fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=783 o=33 l=33 sh=7 b=1 m=0 u=1 ifnv=e53e61de380e26c8 fnv=c754902941b3924f b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=784 o=33 l=34 sh=0 b=1 m=0 u=1 ifnv=110d00a72d067d13 fnv=fdbb9ed0c97b1ef3 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=785 o=33 l=34 sh=7 b=1 m=0 u=1 ifnv=a8e7475341253186 fnv=13a637fb4235b0c4 b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=786 o=33 l=40 sh=0 b=1 m=0 u=1 ifnv=65b36ebf028f2a18 fnv=ade163e506c9464a b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5
ss=32 c=787 o=33 l=40 sh=7 b=1 m=0 u=1 ifnv=a7bb2fee3db505f9 fnv=a249bb82d7b77a5b b0=a5a5a5a5a5a5a5a5 last=a5a5a5a5a5a5a5a5";

/// The 28 raw byte fixtures produced by the C harness (`harness raw`).
const RAW_FIXTURES: &str = r"raw ss=16 o=0 l=0 sh=0 b=0 u=0 smp= coefs=a63075ff81cf8b52207db28967549a54436c41a334003aa6b20611cd6eda88c84b8f9587e27c553a995e635154b5447c7308d5ab76b6ef0e7f56ab15f10d0170cc9aa60f75ea5c22995d2d198d9333a41e7feab3abec3076ce426d5ddb768f1897cfc7973941400a653d2fe16e9707ccca21a0bb98719edec32e78a571f9d1c00b711a1f6e9ca0f2fa258ba9897d60f4a44217c33b4cda462f23eced14cd6968 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=0 sh=15 b=0 u=0 smp= coefs=04dbe704a909469368611ad6d8f4943d2ddfc8784e63f1779e56a06a751954c18d56272c90b6789b10e3d53eb2057b8585ea3720bd6a7fffc9be0d5281664c890a806c548451eba39b65dca642bb4bcda72a7ac8a40adf87ba3b173a815a3d51bf5b567ccaa3bfab7cd0d10e30b32515b55b3370ce7f300f17815e222ad44719eefb85a4a37814b367425276f52e275deb8b0118b04591971fb8820a0f9789e1 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=1 sh=0 b=0 u=0 smp=8206f04110dc0cac coefs=b04483234a948e2618534f4d68c7a8488aa72f077b5820bacf1cb8d13ef09bfc8869472b0f55b28e98cb9895041e10f014256f8f11bf97a24866329992b97b249d6e8c33f7e363f62fd50add9c298e98a633c117273deb8ae6e6e5615c063f4c9464723bf2cf425ea094c625048cc1406bd4439fe3aebc72d285f129d8538874d45f194360deedc632d3ea6d253e48e8104d17270a61aa5a500e75f194b1f69c res=8206f04110dc0caca5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=1 sh=15 b=0 u=0 smp=8868d4a6b2b1e3cd coefs=f827eb70bc34880f02c6d622832b5f1976f7bda48196ecb310e34a76ed2abf5dffeeb9186ca5e997abacfa0a4ad1a1e15e8cd1cca218e2bb864bf8dea1210aa59f773bc0ad0b7c1fb87f9af294483da9922c6af4cd2199c30e727446ed68beedabf81368b4eb5fa78bce58da3a9a5271c027291c9c8931cbb6105cae0d2efc35417be010cc8fb42f7a1cd3c29a37003900e1ac44052bcad3c1135216c144e27d res=8868d4a6b2b1e3cda5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=2 sh=0 b=0 u=0 smp=8ecab90b5487baee coefs=400b53bd2dd481f8ed3a5cf79d8f15ea63484c4187d5b8ac52a9dc1b9b64e2be77742b05c9f620a0be8e5b7f918532d2a8f4340932722dd4c431bf23af889a26a17feb4d62339448412a2b078c66ecba7e2514d1730547fc35fe032b7ecb3e8ec38bb49577077cf07707eb8f70a7e3a2147a0e995563a724999ac833420a6ff6ae98a6dd38407a98c165bd170f2fb78af1764161fff5eb4c32182e3bedd7ce5e res=8ecab90b5487baeea5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=2 sh=15 b=0 u=0 smp=952c9d70f65d920f coefs=87eebc0a9f747be1d7ade3ccb7f2ccbb4f98dade8e1484a594706dc0499f061feef99cf2274657a9d16fbcf4d838c3c3f35b9646c2cb78ed02178568bdf029a7a3889ada175bac71c9d4bb1c84859bcb6a1dbeae18e8f6355d899210102dbe2fdb1f55c239239a3962417e44a6b574d368ccf4160e3e1c7d7d2533b876e5e3b71bb56daaa3f1410108aea66c84286edbe20ad67efac00bc5a31d0a601a6aba3f res=952c9d70f65d920fa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=64 sh=0 b=0 u=0 smp=9b8e81d598336930b8a46acf8d8dd9e238850fd9abb237645f519b73c5beaa36de351c1d6d29eed8cfd22457111475cac2216aa1d256838c3be9697b9453509ed636ff65f7d92980667f0edf84968eb2e4511e691eec54b43dc2f8835324c4063ffd4badcc57b928a5914a67cc83c49a527f4b317ca44adc5616688bbecca46e851520f5a1903dd0f2b2f6effb3fb7824d7b10f9dcc30604bd1fd993c71891d660af9f3dabc1577888d234770fa2076a4ff78fc1f921262cd29f6b9bf58a2c3e1421e68546fda62020a122ff837654524b0be78966ab4b540e593ea3a3d713a62b6516cdf1abc9c8a915e287a9fc3e3a72b33851f7e2157c009572ab0268e80e coefs=b576b25d299c10181a1d5497825f690a211b44e1823c18cc37497dbb9a85d7de7deb5da58dcf72c04c70471fcc7fe9f26ec640a92ac491f4fb6594c300e83346ce7d71edd4572a68e3e98aa766d887daffd8b5714ac4301ce64c8ccb2e3dfbaedbda0f35c4bdd710de533f2fdd6ce2c20241c3399e1f93443a5a85d355f4d1169052557db7e218b812bb84b7dcb49aaa81d48a01fd4f5b6ca56f9fdbb92e537e res=9b8e81d598336930b8a46acf8d8dd9e238850fd9abb237645f519b73c5beaa36de351c1d6d29eed8cfd22457111475cac2216aa1d256838c3be9697b9453509ed636ff65f7d92980667f0edf84968eb2e4511e691eec54b43dc2f8835324c4063ffd4badcc57b928a5914a67cc83c49a527f4b317ca44adc5616688bbecca46e851520f5a1903dd0f2b2f6effb3fb7824d7b10f9dcc30604bd1fd993c71891d660af9f3dabc1577888d234770fa2076a4ff78fc1f921262cd29f6b9bf58a2c3e1421e68546fda62020a122ff837654524b0be78966ab4b540e593ea3a3d713a62b6516cdf1abc9c8a915e287a9fc3e3a72b33851f7e2157c009572ab0268e80ea5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=64 sh=15 b=0 u=0 smp=a1f0663a3a09405126707d7c4340baababcb900e2288d8159d874a7068e65b0f3ce08d229463aa1917b58ca482b46fb3ac94f176ecba3a5d2839f8189a921c9717fd910aa6134ce1de0480cce1e6c5bbf7327fde659fe5a5882a5ac0e37e0f1f7de311f2dabf48a9a799f9f481abdcc3db29db4674c2f9ed420f126864b052a7aca0afda32f2bd710a46981cbd5bd4cb38b4a3ae12d097351172bf107ff3072f443a0ac2e09ccb39f5eefb447b52cdd3974079166e19dd7dc33400b8f0544cb78526c2aa73909201f70bc36c8d70e7db0beefb7e9f13ecc560057760f2a6433f5ed27792960531c9c9299094219a42e3f015cae6ecd7e50da6edc3087dff0ac7 coefs=0bd9586211417c5958feb9e466b33bf3b826d0b66f56109dcdc1595872718cd70b4fc44ac2eb6721ffb3560c13ff19fb6e40471e63f683e569dde400498b875fc8bbad321edaaae99e6377348d0eb90355308a866e2d602d4d73c3a866acd2e7e7ccb31a0eba67b1617fbd5c935a390b3cd13aee71c7c575e4ad9850e3bf8f6f22267602d199bd79a38cc884375dba13902ff856ec36d3bdc10a01f837f1dcf7 res=a1f0663a3a09405126707d7c4340baababcb900e2288d8159d874a7068e65b0f3ce08d229463aa1917b58ca482b46fb3ac94f176ecba3a5d2839f8189a921c9717fd910aa6134ce1de0480cce1e6c5bbf7327fde659fe5a5882a5ac0e37e0f1f7de311f2dabf48a9a799f9f481abdcc3db29db4674c2f9ed420f126864b052a7aca0afda32f2bd710a46981cbd5bd4cb38b4a3ae12d097351172bf107ff3072f443a0ac2e09ccb39f5eefb447b52cdd3974079166e19dd7dc33400b8f0544cb78526c2aa73909201f70bc36c8d70e7db0beefb7e9f13ecc560057760f2a6433f5ed27792960531c9c9299094219a42e3f015cae6ecd7e50da6edc3087dff0ac7a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=1 sh=0 b=0 u=0 smp=a8524a9f coefs=bb9d655a5f98f4f1f454699c9708784b071df12e148a86b5a0d0e89059c422af544d70425589f2b93f36fcc40a13e153ac537696d291bcfd73d75a38bbc8d837e926d82aa9a2a98136d3f4ec63d46b5b6ce1a8fe2e07bc450a9400e0d42c3ebfc4553d1221da39497f77f21423ee366348de286665c5a48d38cd7c8827c4764715783efa630bc211e703943cde89626be31294ceb3c895d5eb1e6d30f62b9ecf res=a8524a9fa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=1 sh=15 b=0 u=0 smp=aeb42f04 coefs=e2d7209ba77c5d3e65f46385817bff202181a7ff00db1552a70fb4899b8ab454028793a3cd0f64a69c8733cd1cf542c8f30707871cf91f3a0430a551f9ae9e7cf78e67ababab590eebfc0d15ec7efb706500580f1a006622b077af19fbb7cda455b7bcb3396dda7641940f5d0f27c9187eebb997ba188a0af1a7f1e10b4ee1cc4a53b2bbd02888de52b45aa525d24bc0580b4c1fa45d2af2e5e88da967307af4 res=aeb42f04a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=2 sh=0 b=0 u=0 smp=b51613691f8ac5b46fd4b583 coefs=d7945d6e6bef85f53be55ed0ed2ba3efad4e8082dd5145f9b0c1b7044494d693f9d76ad62fd6a43d39ba9878676081779489f06a379464c105f5f72cadb4089ba124253e75298b855d1f072005f90fff565b5d5223435c89e71a3c5451017ba303b02ca6fa615bcdb4f94ac80e6b6f87aa82673aeed94d517f2f267c3d454fabbe65210e6d1b3515cd04037094f1c00fe0b2ae22d8355719f94955a47a4ba4b3 res=b5161369e34d499600515e2ba5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=2 sh=15 b=0 u=0 smp=bb77f7cec1609cd5dda0c830 coefs=4934575756630cca564915a1d97c328cb38d4c7b1f17d79e5efbda65bc1a48805727a1df42b805b2806e2969b1c7e3b424e33b83757a2b06145d86adafbcb828564c3d67fdd41b9a553db631f1f1b9dcfc3f0b8b4aceeb6e787cbbf568951cd0c5cc49efe59aee82eb06dbf962be5504635cdc93d263b8d6b40a9a3daa6216782a15e777b4641e6a41fcbac18586552cdb7cce9b493a333e25dc418550b64520 res=bb77f7cec1617f2ddda07d65a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=3 sh=0 b=0 u=0 smp=c1d9dc33633673f64b6cdadd coefs=bad4514040d6939f70accc72c5ccc129b9cc187460de69430d35fdc6339fba6db477d8e855996727c721ba5afc2f45f1b53c869cb35ff14b22c5162eb1c567b50b745590867eabaf4d5c6542ddea63b9a222b9c4725a7a5309df3b968028bdfd87e86738d0d4813721146d2ab7113a811c3751ecb5ee245be8e60dfe177edd4595c6ade0fbad07bfb6f57212761aea49d646ef14ba3f0f63526f2d662720e58d res=c1d9dc3395d744367f67075da5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=3 sh=15 b=0 u=0 smp=c83bc098050c4b17b938ed8a coefs=2c744b292b4a1a748b108343b21d4fc6c00ae46da2a4fae8bb702127ab252c5a11c80ff1687ac89c0dd54b4b4696a82e4595d1b5f145b790312ca5afb3ce1742c09c6db90f293bc4457b1453c9e30d96480667fd99e609389b41bb3797bc5f2a4a048481bc0e13ec5721fe5b0b641ffed511c74599788fe01dc181bf849ba4120177744942f5f1142bee296366af7f66d1110f8d2b43eb887f021947fd8b85fa res=c83bc098050c5b5bb93826c3a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=64 sh=0 b=0 u=0 smp=ce9da4fda6e22238270500373b24e02ad2b9118162673cec50ff135bdefc30fed390a445a6f7c8e00eed66bf9e14451215bda149a5743a149e6dde63c649b066e46b8c8d69aa448822aa9e476f1846fa7b5c2a115488dc3c90fe0a6bd5ef1cce2f2b7dd53f943530b5d6c6cf75c485e297d3cbd93d99c364b5dbb773edea1636c171981d2ca43ad8af5000570c20a1caa747a6a18d2f8f8c5fb7057b8dec3c9e7d02fb65529cf580f1b86adf6d283ab28a3eda69a0e6e0b457441483cbdb30069c48c7adab950528d3f62667d34af09a5224873129f056dc9bbb048b1a50906ec6d01cf5147709d0a9b352ef66ec63825dc7ccf99f9092043357f593df19fdd6b5ca1b3d coefs=66c7722011287effa4fe0052d977a389eb0bd754eb085aa359e37fa6e90e92cd36af15c8e688be8708796a3a6a967451f454217c6f280eab4602d40ea06f4c1528732e70b7b8ef0f988a1122aa975e19660db0a41f8643b3f1b4b5763b6f2e5d14a25c18f7b730978cd7950ad6bd80e13b6124cc8cf319bbc44ac3de1ef359a5859f3ec09945a31fb1fd95f2f4affca9748b1df48242b0c3af4a9f466c84eded res=ce9da4fd9109d898adfbc9370bab5b4a05a45841a0329acca7825ddbdabe3f9e5cc768859c19864072608abf102d5f326f74fb09062e8ef4107db3e3ba90ce06875e13cd8806e8e8a5257d47cc17e01a0061f6d16511081cf32bcaebda5d296e7e5228154d88a0904b50c0cf117a7e023cf66b9906aaa644cee4c2f3ee5cf1d6fe50c55d9c294d382aac75579458d8ea5b2179610ee0096c2e04bbfbd1fdc73e79ab0ba5b4c78ee0e246badf292a90d26eb64029be29d194066bd6036e6149a6ccd61aed9416058812f1b167d35b45ba25ebdff104149ebc29fe310b70dd190e82eb13356d1b513097c378efa3ca97a215dd78b961c110e4c723ed13d17ad576aa27147da5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=64 sh=15 b=0 u=0 smp=d4ff896248b7f95994d112e4f0d7c0f345ff91b6d93ddd9d8f34c2588223e1d7323c154ace31842156d0cf0c0fb43efb0031281ebfd7f0e58abe6d00cc887c5f26321e3217e467e99a301034cc687e038e3d8b869b3c6d2ddb656ca8664867e76d11441a4dfbc4b1b7df765c2aec9e0b207e5bee35b87275a1d4615093cdc46fe8fd2702be06ba79c6e3a184ce3cbf1392813956c33d20bdb409eaf846c6b1f7608d66ea877869415ed531acd8d9011bd187c3be15df980547d8a9a0c6a5507f0d4da3d2d827f109aa60c6d4dd45842313079b266258f84ded673d48691fc007fa3d7dbab8d071d1c9c700fcde8a682bdb2a5f8e94866195d9b045f05ab0208f325094a2 coefs=4e6cde615009e44c8951d33b70832f5ed825cf258180364031cf349f7672f9726bcb0a2999cbcd744ff89a436a107ac62d86136ddda05de88ea628279aad875a72f6aef17232db9cbec0424bffef332e8976e0b586ad7a902a238caf4761d2425e9eecb97ae3aec442c4eb53114cf8960f0956fd37462c3852158237b0c77a2a9f56e3812a16e6ec0ca6b55b030b6afe637296459ddd12e02e0e28bf320a1f12 res=d4ff896248b7babd94d043ebf0d77d6045fffa89d93db7a98f342ca28224408c323ba900ce322f3d56d114850fb44b8600308c83bfd868c18abdb857cc891b05263192e717e497609a30284ecc68ed9d8e3d43429b3c837ddb65718c66482ed86d11be1f4dfbdd8fb7dfe3162aebc7cc207d653c35b81273a1d3e64f93cded37e8fce2bbbe06f94ac6e2e2e9ce3c83129280c7e1c33d32cfb409266646c7adad608c7b478778922c5ed54708d8d8a846d187ae9915e0675647d8fa4fc6a4791d0d4d13c7d82702e3aa60d6ecdd459b15130889c462594b64ed67fa3f691f34c2fa3e78b7b8d0bc3ac9c60948de89f508db2995b99485a5efd9af85245ab02d2e324fc60aa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=1 l=2 sh=0 b=0 u=0 smp=7fffffff800000007fffffff coefs=7fffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=7fffffff7fffffffffffffffa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=1 l=2 sh=0 b=0 u=0 smp=7fffffff7fffffff7fffffff coefs=7fffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=7fffffff0000000000000000a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=1 l=2 sh=0 b=0 u=0 smp=7fffffff7fffffff7fffffff coefs=80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=7fffffffffffffffffffffffa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=32 l=33 sh=15 b=1 u=1 smp=7fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff80000000 coefs=00004000ffffc00000004000ffffc000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a57ffffffe80000001a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=32 l=33 sh=15 b=1 u=1 smp=7fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff80000000 coefs=00004000ffffc00000004000ffffc000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5ffffffff00000001a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=8 l=9 sh=0 b=0 u=0 smp=00000064ffffff9c000000c8ffffff380000012cfffffed400000190fffffe70000001f4fffffe0c coefs=00000004fffffffa00000004ffffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=00000064ffffff9c000000c8ffffff380000012cfffffed400000190fffffe7000001770ffffe570a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=0 l=5 sh=0 b=0 u=0 smp=000000000000000100000002000000030000000400000005 coefs=00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=000000000000000100000002000000030000000400000005a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=33 l=34 sh=0 b=1 u=1 smp=000000000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a0000001b0000001c0000001d0000001e0000001f000000200000002100000022 coefs=00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a50000002100000022a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=9 l=10 sh=0 b=1 u=1 smp=00000064ffffff9c000000c8ffffff380000012cfffffed400000190fffffe70000001f4fffffe0c00000258 coefs=00000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5fffffc180000044ca5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=1 l=1 sh=0 b=0 u=0 smp=7fffffff coefs=00000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=7fffffffa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=16 o=4 l=40 sh=0 b=0 u=0 smp=000000000000000100000002000000030000000400000005000000060000000700000008000000090000000a0000000b0000000c0000000d0000000e0000000f000000100000001100000012000000130000001400000015000000160000001700000018000000190000001a0000001b0000001c0000001d0000001e0000001f0000002000000021000000220000002300000024000000250000002600000027 coefs=00000004fffffffa00000004ffffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=00000000000000010000000200000003000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw ss=32 o=16 l=17 sh=15 b=1 u=1 smp=7fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff800000007fffffff80000000 coefs=00004000ffffc00000004000ffffc000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 res=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5ffffffff00000001a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5";

/// The 788-case digest transcript must match the C harness byte for byte.
#[test]
fn flacdsp_lpc_template_matches_c_oracle() {
    let mut checked = 0usize;
    let mut per_ss = [0usize; 2];
    let mut per_unrolled = [0usize; 2];
    for line in ORACLE_TRANSCRIPT.lines().filter(|l| !l.trim().is_empty()) {
        let p = parse_params(line);
        let ss = param_u32(&p, "ss");
        let c = param_u32(&p, "c");
        let order = param_usize(&p, "o");
        let len = param_usize(&p, "l");
        let shift = param_u32(&p, "sh");
        let big = param_u32(&p, "b");
        let mode = param_u32(&p, "m");
        let unrolled = param_u32(&p, "u");
        assert_eq!(c as usize, checked, "case numbering");
        let need = rustmpeg_codecs_video::flacdsp_lpc_template::need_len(len, order);
        let mut smp = vec![0i32; need + PAD];
        let mut coefs = vec![0i32; MAXORD];
        fill_case(len, order, case_seed(c), mode, &mut smp, &mut coefs);
        let ifnv = fnv1a2_i32(&smp[..need + PAD], &coefs);
        assert_eq!(
            ifnv,
            u64::from_str_radix(param(&p, "ifnv"), 16).unwrap(),
            "input digest mismatch, case {c} (ss={ss} o={order} l={len} sh={shift} m={mode})"
        );
        let mut res = vec![0xA5A5_A5A5u32 as i32; need + PAD];
        run_kernel(
            ss, big, unrolled, &mut res, &smp, len, order, &coefs, shift,
        );
        let ofnv = fnv1a2_i32(&res, &[]);
        assert_eq!(
            ofnv,
            u64::from_str_radix(param(&p, "fnv"), 16).unwrap(),
            "output digest mismatch, case {c} (ss={ss} o={order} l={len} sh={shift} b={big} u={unrolled})"
        );
        let mut b0 = [0u8; 8];
        for (i, x) in res[..2].iter().enumerate() {
            b0[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        assert_eq!(
            hex(&b0),
            param(&p, "b0"),
            "b0 mismatch, case {c}"
        );
        let nbytes = (need + PAD) * 4;
        let mut last = [0u8; 8];
        for i in 0..8 {
            last[i] = (res[(nbytes - 8 + i) / 4] >> (8 * ((nbytes - 8 + i) % 4))) as u8;
        }
        assert_eq!(
            hex(&last),
            param(&p, "last"),
            "last mismatch, case {c}"
        );
        per_ss[usize::from(ss != 16)] += 1;
        per_unrolled[usize::from(unrolled != 0)] += 1;
        checked += 1;
    }
    assert_eq!(checked, 788, "transcript case count");
    assert_eq!(per_ss, [394, 394], "per-SAMPLE_SIZE case count");
    assert_eq!(per_unrolled, [500, 288], "per-unrolled case count");
}

/// The 28 raw fixtures must match byte for byte.
#[test]
fn flacdsp_lpc_template_raw_fixtures() {
    let mut checked = 0usize;
    for line in RAW_FIXTURES.lines().filter(|l| !l.trim().is_empty()) {
        let p = parse_params(line);
        let ss = param_u32(&p, "ss");
        let order = param_usize(&p, "o");
        let len = param_usize(&p, "l");
        let shift = param_u32(&p, "sh");
        let big = param_u32(&p, "b");
        let unrolled = param_u32(&p, "u");
        let need = rustmpeg_codecs_video::flacdsp_lpc_template::need_len(len, order);
        let smp = unhex_i32(param(&p, "smp"));
        let coefs = unhex_i32(param(&p, "coefs"));
        let want = unhex_i32(param(&p, "res"));
        assert_eq!(smp.len(), need, "smp size, case {checked}");
        assert_eq!(coefs.len(), MAXORD, "coefs size, case {checked}");
        assert_eq!(want.len(), need + PAD, "res size, case {checked}");
        let mut got = vec![0xA5A5_A5A5u32 as i32; need + PAD];
        run_kernel(
            ss, big, unrolled, &mut got, &smp, len, order, &coefs, shift,
        );
        assert_eq!(got, want, "raw fixture mismatch, case {checked}");
        checked += 1;
    }
    assert_eq!(checked, 28, "expected 28 raw fixtures");
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

/// Short buffers must panic (C would be undefined behaviour).
#[test]
fn flacdsp_lpc_template_bounds_panic() {
    let smp = [1i32, 2, 3, 4];
    let coefs = [1i32, -1];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut res = [0i32; 2];
        rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_16(
            &mut res, &smp, 3, 2, &coefs, 0,
        );
    }));
    assert!(r.is_err(), "short res must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut res = [0i32; 4];
        rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_32(
            &mut res, &smp[..2], 3, 2, &coefs, 0,
        );
    }));
    assert!(r.is_err(), "short smp must panic");
}

// ---------------------------------------------------------------------
// Minimal FLAC bitstream parser (port of flacdec.c's frame header +
// decode_subframe_lpc / decode_residuals / get_sr_golomb_flac, plus
// flac.c's ff_flac_decode_frame_header).  Only what the differential
// oracle needs: mono/stereo independent channels, 8..=32 bps, no 33bps.
// ---------------------------------------------------------------------

/// MSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.bit)
    }

    fn peek_bits(&self, n: u32) -> Option<u32> {
        if n > 32 || self.bits_left() < n as usize {
            return None;
        }
        let mut v = 0u64;
        for i in 0..n as usize {
            let b = (self.data[(self.bit + i) >> 3] >> (7 - ((self.bit + i) & 7))) & 1;
            v = (v << 1) | u64::from(b);
        }
        Some(v as u32)
    }

    fn get_bits(&mut self, n: u32) -> Result<u32, String> {
        if n > 32 {
            return Err(format!("get_bits({n}) > 32"));
        }
        if self.bits_left() < n as usize {
            return Err("unexpected end of bitstream".into());
        }
        let mut v = 0u64;
        for _ in 0..n {
            let b = (self.data[self.bit >> 3] >> (7 - (self.bit & 7))) & 1;
            v = (v << 1) | u64::from(b);
            self.bit += 1;
        }
        Ok(v as u32)
    }

    fn get_sbits(&mut self, n: u32) -> Result<i32, String> {
        let v = self.get_bits(n)?;
        if n == 0 {
            return Ok(0);
        }
        let shift = 32 - n;
        Ok(((v << shift) as i32) >> shift)
    }

    fn align(&mut self) {
        self.bit = (self.bit + 7) & !7;
    }
}

/// `get_utf8` (libavutil/common.h) as used by ff_flac_decode_frame_header.
fn read_utf8_number(br: &mut BitReader) -> Result<i64, String> {
    let mut val = br.get_bits(8)?;
    let mut top = (val & 128) >> 1;
    if (val & 0xC0) == 0x80 || val >= 0xFE {
        return Err("invalid utf8 frame number".into());
    }
    while val & top != 0 {
        let tmp = br.get_bits(8)?.wrapping_sub(128);
        if tmp >> 6 != 0 {
            return Err("invalid utf8 frame number".into());
        }
        val = (val << 6).wrapping_add(tmp);
        top <<= 5;
    }
    Ok(i64::from(val & ((top << 1).wrapping_sub(1))))
}

/// `get_sr_golomb_flac` (golomb.h): zigzag(get_ur_golomb_jpegls(...,
/// esc_len = 1)).
fn get_golomb_flac(br: &mut BitReader, k: u32, limit: i32) -> Result<i32, String> {
    let mut i: i32 = 0;
    while i < limit && br.get_bits(1)? == 0 && br.bits_left() > 0 {
        i += 1;
    }
    let v: u32 = match i.cmp(&(limit - 1)) {
        std::cmp::Ordering::Less => {
            let r = if k > 0 { br.get_bits(k)? } else { 0 };
            r.wrapping_add((i as u32) << k)
        }
        std::cmp::Ordering::Equal => br.get_bits(1)? + 1,
        std::cmp::Ordering::Greater => return Err("invalid residual".into()),
    };
    Ok(((v >> 1) as i32) ^ (-((v & 1) as i32)))
}

/// `decode_residuals` (flacdec.c): partitioned Rice residuals written at
/// absolute indices [pred_order, samples), [samples, 2*samples), ...
fn parse_residuals(
    br: &mut BitReader,
    decoded: &mut [i32],
    pred_order: usize,
    blocksize: usize,
) -> Result<(), String> {
    let method = br.get_bits(2)?;
    let rice_order = br.get_bits(4)? as usize;
    if method > 1 {
        return Err("illegal residual coding method".into());
    }
    let samples = blocksize >> rice_order;
    if (samples << rice_order) != blocksize {
        return Err("invalid rice order".into());
    }
    if pred_order > samples {
        return Err("invalid predictor order".into());
    }
    let rice_bits = 4 + method;
    let esc = (1u32 << rice_bits) - 1;
    let mut idx = pred_order;
    for part in 0..(1usize << rice_order) {
        let tmp = br.get_bits(rice_bits)?;
        let end = if part == 0 { samples } else { idx + samples };
        if tmp == esc {
            let bits = br.get_bits(5)?;
            while idx < end {
                decoded[idx] = br.get_sbits(bits)?;
                idx += 1;
            }
        } else {
            let limit = if tmp > 1 {
                (i32::MAX >> (tmp - 1)) + 2
            } else {
                i32::MAX
            };
            while idx < end {
                decoded[idx] = get_golomb_flac(br, tmp, limit)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubframeKind {
    Constant,
    Verbatim,
    Fixed,
    Lpc,
}

struct SubframeInfo {
    kind: SubframeKind,
    wasted: u32,
    bps: u32,
    order: usize,
    coeff_prec: u32,
    shift: i32,
    coefs: Vec<i32>,
    /// warm-up samples in [0, order), residuals in [order, blocksize).
    decoded: Vec<i32>,
}

struct FrameInfo {
    blocksize: usize,
    channels: usize,
    subframes: Vec<SubframeInfo>,
}

/// `ff_flac_decode_frame_header` (flac.c) + `decode_subframe`
/// (flacdec.c).  Returns the frame and leaves the reader at the start of
/// the next frame (past the CRC-16).
fn parse_frame(br: &mut BitReader, stream_bps: u32) -> Result<FrameInfo, String> {
    let sync = br.get_bits(14)?;
    if sync != 0x3FFE {
        return Err(format!("invalid sync code {sync:#x}"));
    }
    let _reserved = br.get_bits(1)?;
    let _blocking_strategy = br.get_bits(1)?;
    let bs_code = br.get_bits(4)?;
    let sr_code = br.get_bits(4)?;
    let ch_assign = br.get_bits(4)?;
    let bps_code = br.get_bits(3)?;
    let _reserved2 = br.get_bits(1)?;
    if bps_code == 3 {
        return Err("invalid sample size code".into());
    }
    let _frame_num = read_utf8_number(br)?;
    let blocksize = match bs_code {
        0 => return Err("reserved blocksize code 0".into()),
        1 => 192,
        2 => 576,
        3 => 1152,
        4 => 2304,
        5 => 4608,
        6 => br.get_bits(8)? as usize + 1,
        7 => br.get_bits(16)? as usize + 1,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        12 => 4096,
        13 => 8192,
        14 => 16384,
        15 => 32768,
        _ => return Err("invalid blocksize code".into()),
    };
    // sample rate: consume the extra bits (value not needed).
    match sr_code {
        0..=11 => {}
        12 => {
            br.get_bits(8)?;
        }
        13 | 14 => {
            br.get_bits(16)?;
        }
        _ => return Err("invalid sample rate code".into()),
    }
    let (channels, ch_mode) = if ch_assign < 8 {
        (ch_assign as usize + 1, 0)
    } else if ch_assign < 11 {
        (2, ch_assign - 7)
    } else {
        return Err("invalid channel mode".into());
    };
    let bps = match bps_code {
        0 => stream_bps,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => return Err("invalid sample size code".into()),
    };
    let _crc8 = br.get_bits(8)?;
    let mut subframes = Vec::with_capacity(channels);
    for ch in 0..channels {
        let mut ch_bps = bps;
        if ch == 0 && ch_mode == 2 {
            ch_bps += 1;
        }
        if ch == 1 && (ch_mode == 1 || ch_mode == 3) {
            ch_bps += 1;
        }
        subframes.push(parse_subframe(br, blocksize, ch_bps)?);
    }
    br.align();
    let _crc16 = br.get_bits(16)?;
    Ok(FrameInfo {
        blocksize,
        channels,
        subframes,
    })
}

fn parse_subframe(br: &mut BitReader, blocksize: usize, mut bps: u32) -> Result<SubframeInfo, String> {
    if br.get_bits(1)? != 0 {
        return Err("invalid subframe zero bit".into());
    }
    let typ = br.get_bits(6)?;
    let mut wasted = 0u32;
    if br.get_bits(1)? != 0 {
        let mut cnt = 0u32;
        while br.bits_left() > 0 && br.get_bits(1)? != 1 {
            cnt += 1;
            if cnt > 32 {
                return Err("invalid wasted bits".into());
            }
        }
        wasted = cnt + 1;
        bps = bps.checked_sub(wasted).ok_or("wasted bits > bps")?;
    }
    let mut info = SubframeInfo {
        kind: SubframeKind::Constant,
        wasted,
        bps,
        order: 0,
        coeff_prec: 0,
        shift: 0,
        coefs: Vec::new(),
        decoded: Vec::new(),
    };
    if typ == 0 {
        let _v = br.get_sbits(bps)?;
        info.kind = SubframeKind::Constant;
    } else if typ == 1 {
        for _ in 0..blocksize {
            let _ = br.get_sbits(bps)?;
        }
        info.kind = SubframeKind::Verbatim;
    } else if (8..=12).contains(&typ) {
        let order = (typ & !0x8) as usize;
        let mut decoded = vec![0i32; blocksize];
        for x in &mut decoded[..order] {
            *x = br.get_sbits(bps)?;
        }
        parse_residuals(br, &mut decoded, order, blocksize)?;
        info.kind = SubframeKind::Fixed;
        info.order = order;
        info.decoded = decoded;
    } else if typ >= 32 {
        let order = ((typ & !0x20) + 1) as usize;
        let mut decoded = vec![0i32; blocksize];
        for x in &mut decoded[..order] {
            *x = br.get_sbits(bps)?;
        }
        let coeff_prec = br.get_bits(4)? + 1;
        if coeff_prec == 16 {
            return Err("invalid coeff precision".into());
        }
        let qlevel = br.get_sbits(5)?;
        if qlevel < 0 {
            return Err("negative qlevel".into());
        }
        let mut coefs = vec![0i32; order];
        // The bitstream stores the coefficients in *encoder* order
        // (flacenc.c: `put_sbits(..., sub->coefs[i])` for i in 0..order).
        // flacdec.c reads them into a reversed array because its
        // reconstruction uses the opposite convention; the encoder kernel
        // and the reconstruction below both use encoder order directly.
        for c in &mut coefs {
            *c = br.get_sbits(coeff_prec)?;
        }
        parse_residuals(br, &mut decoded, order, blocksize)?;
        info.kind = SubframeKind::Lpc;
        info.order = order;
        info.coeff_prec = coeff_prec;
        info.shift = qlevel;
        info.coefs = coefs;
        info.decoded = decoded;
    } else {
        return Err(format!("invalid subframe type {typ}"));
    }
    Ok(info)
}

/// Walk all frames of a complete FLAC file (`fLaC` + metadata + frames).
fn walk_flac(data: &[u8]) -> Result<(u32, Vec<FrameInfo>), String> {
    if data.len() < 4 || &data[..4] != b"fLaC" {
        return Err("missing fLaC marker".into());
    }
    let mut br = BitReader::new(data);
    br.bit = 32;
    let mut stream_bps = 16u32;
    loop {
        let head = br.get_bits(8)?;
        let last = head & 0x80 != 0;
        let typ = head & 0x7f;
        let len = br.get_bits(24)? as usize;
        let start = br.bit >> 3;
        if start + len > data.len() {
            return Err("metadata block out of range".into());
        }
        if typ == 0 && len >= 34 {
            let si = &data[start..start + 34];
            // bytes 10..18 hold sample_rate(20) | channels-1(3) | bps-1(5)
            // | total_samples(36), big-endian.
            let mut v = 0u64;
            for b in &si[10..18] {
                v = (v << 8) | u64::from(*b);
            }
            // total_samples / channels / sample_rate are not needed.
            let _ = v & ((1u64 << 36) - 1);
            let bps = ((v >> 36) & 0x1f) + 1;
            let _ = (v >> 41) & 0x7;
            let _ = (v >> 44) & 0xfffff;
            stream_bps = bps as u32;
        }
        br.bit = (start + len) * 8;
        if last {
            break;
        }
    }
    let mut frames = Vec::new();
    while br.bits_left() >= 32 {
        // Stop on trailing padding (not a frame sync).
        if br.peek_bits(14) != Some(0x3FFE) {
            break;
        }
        let frame = parse_frame(&mut br, stream_bps)?;
        frames.push(frame);
    }
    Ok((stream_bps, frames))
}

/// Deterministic 16-bit mono PCM: noise + ramps + triangle + full-scale
/// spikes (exercises the LPC search and the residual range guards), plus
/// a smooth triangle-wave segment that favours low prediction orders.
fn gen_pcm(n: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(n);
    let mut st = 0x2468_ACE0u32;
    for i in 0..n {
        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = i32::from((st >> 16) as i16);
        let s = match i % 4 {
            0 => noise,
            1 => (i % 200) as i32 - 100,
            2 => (((i / 7) % 200) as i32 - 100) * 200,
            _ => ((i % 128) as i32 - 64) * 400,
        };
        v.push(s.clamp(-32768, 32767));
    }
    // Smooth triangle-wave segment (low orders win the search here).
    let smooth_start = n / 3;
    let smooth_len = n / 6;
    for i in 0..smooth_len {
        let idx = smooth_start + i;
        if idx < n {
            let t = (i % 400) as i32;
            v[idx] = if t < 200 { t * 100 - 10000 } else { 30000 - t * 100 };
        }
    }
    for k in 0..(n / 4096).max(1) {
        let idx = (k * 4096 + 17).min(n - 1);
        v[idx] = if k % 2 == 0 { 32767 } else { -32768 };
    }
    v
}

fn write_wav(path: &Path, pcm: &[i32], sample_rate: u32) {
    let data_len = (pcm.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for &s in pcm {
        wav.extend_from_slice(&(s as i16).to_le_bytes());
    }
    std::fs::write(path, wav).unwrap();
}

/// Differential check of one FLAC frame against the Rust kernels.
/// `pcm` is the original (pre-encode) sample array, `frame_start` the
/// frame's first sample index.  `precision` is the encoder's
/// `-lpc_coeff_precision` option (8 or 15), used only for diagnostics.
fn check_frame(
    frame: &FrameInfo,
    pcm: &[i32],
    frame_start: usize,
    precision: u32,
    stats: &mut DiffStats,
) {
    assert_eq!(frame.channels, 1, "differential oracle uses mono");
    let blocksize = frame.blocksize;
    for sf in &frame.subframes {
        if sf.kind != SubframeKind::Lpc {
            continue;
        }
        stats.lpc_subframes += 1;
        stats.orders.push(sf.order);
        // The encoder's input samples: original PCM >> wasted (arithmetic).
        let mut smp: Vec<i32> = (0..blocksize)
            .map(|i| pcm[frame_start + i] >> sf.wasted)
            .collect();
        // Cross-check: warm-up + LPC reconstruction from the bitstream must
        // reproduce the same samples (validates the parser + losslessness).
        let mut recon = vec![0i32; blocksize];
        recon[..sf.order].copy_from_slice(&sf.decoded[..sf.order]);
        for i in sf.order..blocksize {
            let mut p: i64 = 0;
            for j in 0..sf.order {
                p += i64::from(sf.coefs[j]) * i64::from(recon[i - 1 - j]);
            }
            recon[i] = sf.decoded[i].wrapping_add((p >> sf.shift) as i32);
        }
        let mut first_bad = None;
        for i in 0..blocksize {
            if recon[i] != smp[i] {
                first_bad = Some(i);
                break;
            }
        }
        if let Some(i) = first_bad {
            panic!(
                "LPC reconstruction mismatch at {i}/{blocksize}: recon[{i}]={} smp[{i}]={} recon_head={:?} smp_head={:?} decoded_head={:?}",
                recon[i], smp[i], &recon[..blocksize.min(24)], &smp[..blocksize.min(24)],
                &sf.decoded[..blocksize.min(24)]
            );
        }
        // The kernel reads smp[len] on an odd tail; pad like the C caller.
        let need = rustmpeg_codecs_video::flacdsp_lpc_template::need_len(blocksize, sf.order);
        smp.resize(need, 0);
        let mut res16 = vec![0i32; need];
        let mut res32 = vec![0i32; need];
        rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_16(
            &mut res16, &smp, blocksize, sf.order, &sf.coefs, sf.shift as u32,
        );
        rustmpeg_codecs_video::flacdsp_lpc_template::flac_lpc_encode_c_32(
            &mut res32, &smp, blocksize, sf.order, &sf.coefs, sf.shift as u32,
        );
        assert_eq!(&res16[..sf.order], &sf.decoded[..sf.order], "warmup 16");
        assert_eq!(&res32[..sf.order], &sf.decoded[..sf.order], "warmup 32");
        assert_eq!(
            &res16[sf.order..blocksize],
            &sf.decoded[sf.order..blocksize],
            "lpc16 vs bitstream (order={} prec={} shift={} precision={})",
            sf.order, sf.coeff_prec, sf.shift, precision
        );
        assert_eq!(
            &res32[sf.order..blocksize],
            &sf.decoded[sf.order..blocksize],
            "lpc32 vs bitstream (order={} prec={} shift={} precision={})",
            sf.order, sf.coeff_prec, sf.shift, precision
        );
        // The 16-bit path may legitimately differ from the 32-bit one when
        // the i32 accumulator wraps; the encoder only selects it when it
        // cannot (bps + precision + log2(order) <= 32).  Verify that the
        // wrap cases are exactly the ones the guard excludes.
        if res16[sf.order..blocksize] != res32[sf.order..blocksize] {
            let log2_order = 31 - sf.order.leading_zeros();
            let guard = sf.bps + precision + log2_order <= 32;
            assert!(
                !guard,
                "lpc16 wrapped but the encoder guard selects it (order={}, bps={}, precision={})",
                sf.order, sf.bps, precision
            );
            stats.wrapped16 += 1;
        }
    }
}

#[derive(Default)]
struct DiffStats {
    lpc_subframes: usize,
    wrapped16: usize,
    orders: Vec<usize>,
}

/// Run one ffmpeg encode and check every LPC subframe against the kernels.
fn differential_encode(
    ffmpeg: &Path,
    dir: &Path,
    pcm: &[i32],
    tag: &str,
    extra_args: &[&str],
    precision: u32,
) -> DiffStats {
    let wav = dir.join(format!("in_{tag}.wav"));
    let flac = dir.join(format!("out_{tag}.flac"));
    write_wav(&wav, pcm, 44100);
    let mut args = vec![
        "-y".to_string(),
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-i".to_string(),
        wav.to_string_lossy().into_owned(),
        "-c:a".to_string(),
        "flac".to_string(),
    ];
    args.extend(extra_args.iter().map(std::string::ToString::to_string));
    args.push(flac.to_string_lossy().into_owned());
    let enc = Command::new(ffmpeg).args(&args).output().expect("ffmpeg encode");
    assert!(
        enc.status.success(),
        "ffmpeg encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let data = std::fs::read(&flac).unwrap();
    let (stream_bps, frames) = walk_flac(&data).unwrap_or_else(|e| {
        panic!("FLAC parse failed for {tag}: {e} ({} bytes)", data.len())
    });
    assert_eq!(stream_bps, 16, "stream bps");
    let mut stats = DiffStats::default();
    let mut frame_start = 0usize;
    for frame in &frames {
        check_frame(frame, pcm, frame_start, precision, &mut stats);
        frame_start += frame.blocksize;
    }
    assert_eq!(frame_start, pcm.len(), "frame sample count");
    eprintln!(
        "differential {tag}: {} frames, {} LPC subframes, orders {:?}, lpc16 wraps {}",
        frames.len(),
        stats.lpc_subframes,
        stats.orders,
        stats.wrapped16
    );
    stats
}

/// Walk `PATH` for `name` (e.g. `ffmpeg`), skipping `target/` directories
/// and any binary whose `-version` mentions `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let cand = dir.join(exe.as_str());
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            continue;
        }
        let out = Command::new(&cand)
            .arg("-version")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        if let Some(v) = out {
            if !v.to_ascii_lowercase().contains("rustmpeg") {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Real-FFmpeg oracle validation (see module docs).
#[test]
fn system_ffmpeg_91_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    assert!(
        version.contains("9.1"),
        "expected FFmpeg 9.1, got: {version}"
    );

    let encoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .expect("ffmpeg -encoders");
    let encoders = String::from_utf8_lossy(&encoders.stdout);
    assert!(
        encoders
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some("flac")),
        "flac encoder missing from oracle ffmpeg:\n{encoders}"
    );
    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        assert!(
            pv.contains("9.1"),
            "expected FFmpeg 9.1 ffprobe, got: {pv}"
        );
    }

    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_flacdsp_lpc_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let pcm = gen_pcm(32768);

    // Lossless round trip through the oracle binary.
    let wav = dir.join("roundtrip.wav");
    let flac = dir.join("roundtrip.flac");
    let raw = dir.join("roundtrip.raw");
    write_wav(&wav, &pcm, 44100);
    let enc = Command::new(&ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(&wav)
        .args(["-c:a", "flac", "-compression_level", "8"])
        .arg(&flac)
        .output()
        .expect("ffmpeg roundtrip encode");
    assert!(
        enc.status.success(),
        "roundtrip encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let dec = Command::new(&ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&flac)
        .args(["-f", "s16le", "-acodec", "pcm_s16le"])
        .arg(&raw)
        .output()
        .expect("ffmpeg roundtrip decode");
    assert!(
        dec.status.success(),
        "roundtrip decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let decoded = std::fs::read(&raw).unwrap();
    let mut want = Vec::with_capacity(pcm.len() * 2);
    for &s in &pcm {
        want.extend_from_slice(&(s as i16).to_le_bytes());
    }
    assert_eq!(decoded, want, "FLAC round trip is not lossless");

    // Differential: precision 8 selects the 16-bit path for every order.
    let a = differential_encode(
        &ffmpeg,
        &dir,
        &pcm,
        "p8",
        &["-lpc_type", "levinson", "-lpc_coeff_precision", "8", "-compression_level", "12"],
        8,
    );
    assert!(a.lpc_subframes > 0, "no LPC subframes in precision-8 encode");
    // Differential: default precision 15 selects the 32-bit path for
    // order >= 4 (orders 1..=3 still take the 16-bit path).
    let b = differential_encode(
        &ffmpeg,
        &dir,
        &pcm,
        "p15",
        &["-lpc_type", "levinson", "-compression_level", "12"],
        15,
    );
    assert!(b.lpc_subframes > 0, "no LPC subframes in precision-15 encode");
    assert!(
        a.orders.iter().any(|&o| o >= 9),
        "precision-8 encode never exercised the big (order >= 9) switch"
    );
    assert!(
        b.orders.iter().any(|&o| o >= 4),
        "precision-15 encode never exercised the 32-bit path"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
