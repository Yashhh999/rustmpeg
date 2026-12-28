//! Oracle tests for `rustmpeg_codecs_video::rv60dsp` — literal port of
//! `libavcodec/rv60dsp.c` + `libavcodec/rv60dsp.h` (FFmpeg release/9.1).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures were produced by
//!    compiling the *verbatim* release/9.1 `libavcodec/rv60dsp.c` (git
//!    blob `a891c0d09281cb4ccf848c6e4346b6750bfb3a95`) and
//!    `libavcodec/rv60dsp.h` (blob
//!    `99448517b6630208611b1a91af4f0a8479919c12`) with only
//!    `libavutil/common.h` stubbed (`av_clip_uint8_c` /
//!    `av_clip_intp2_c` verbatim bodies) into a standalone C harness with
//!    `gcc -O2 -fwrapv`. The harness, the stub and the verbatim sources
//!    are committed under `tests/rv60dsp_harness/` so the transcript is
//!    reproducible from this repo alone.
//!
//!    The harness runs 2217 deterministic cases (per transform: the natural
//!    stride x every block pattern x 5 pixel fills; every stride x 12
//!    representative patterns; the wide stride x 5 fills; and a DC sweep).
//!    Block patterns cover all-zero / all-`i16::MIN` / all-`i16::MAX` /
//!    a single `i16::MAX` at *every* coefficient position / checkerboard /
//!    ramp / two LCG fills / DC extremes / alternating +-1. Strides cover
//!    1, 2, 3, n-1, n, n+1, 2n, 2n+1, 64, 65 (including the overlapping
//!    rows of stride < n, where the sequential read-modify-write order is
//!    observable). Each line is
//!    `<kind> <seq> s=<stride> bp=<pattern> pf=<fill> blk=<FNV-1a 64 of the
//!    input block> din=<FNV-1a 64 of the input dst> fnv=<FNV-1a 64 of the
//!    whole 1024-byte dst>`; hashing the whole destination buffer
//!    (sentinel fill included) catches stray writes, and because the
//!    *input* hashes are part of every line the Rust mirror of the
//!    LCG / pattern / fill / case-order generator is verified on every
//!    single case, not only on the raw fixtures.
//!
//!    `RAW_FIXTURES` carries 9 small cases with the full `block`,
//!    `dst_in` and `dst_out` buffers as hex, compared byte for byte (and
//!    the inputs cross-checked against the Rust mirror of the LCG).
//!
//! 2. **Live FFmpeg 9.1 oracle (runs when a system `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping binaries whose `-version` mentions
//!    `rustmpeg` (the workspace's own CLI can shadow the system one).
//!    These kernels are internal DSP building blocks: the `ffmpeg` /
//!    `ffprobe` CLI exposes no surface that calls them directly (RV60 is
//!    decode-only, FFmpeg ships no RV60 encoder), so a differential CLI
//!    comparison is impossible. The live oracle therefore validates the
//!    oracle build itself: version 9.1, presence of the `rv60` decoder
//!    (the only consumer of these kernels) and the `-cpuflags 0`
//!    C-path flag.
//!
//! # Regenerating
//!
//! ```text
//! cd crates/rustmpeg-codecs-video/tests/rv60dsp_harness
//! gcc -O2 -fwrapv -I stub -I src -o harness harness.c
//! ./harness        > transcript.txt   # 2217 digest lines
//! ./harness raw    > raw.txt          # 9 raw hex lines
//! ./harness kat    > kat.txt          # in-crate known-answer lines
//! ```
//! then paste the two files into the constants below (the `kat` output
//! is embedded in the `rv60dsp` module's own unit tests).

// The case battery below is a literal mirror of the C harness (same LCG,
// same hash, same argument order), so the cast lints are inherent here.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::manual_is_multiple_of,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codecs_video::rv60dsp::{
    ff_rv60_idct4x4_add, ff_rv60_idct8x8_add, ff_rv60_idct16x16_add,
};

/// Destination buffer size of the digest oracle (matches `DST_SIZE` in
/// the C harness).
const DST_SIZE: usize = 1024;
/// Largest block (16x16 coefficients).
const MAX_COEF: usize = 256;

/// The three transforms, in the C harness's `KINDS` order.
const KINDS: [(usize, &str); 3] = [(4, "idct4x4"), (8, "idct8x8"), (16, "idct16x16")];

/// The 2217-case digest transcript (see module docs).
const TRANSCRIPT: &str = r#"idct4x4 0 s=4 bp=0 pf=0 blk=171bb79dc8e18503 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct4x4 1 s=4 bp=0 pf=1 blk=171bb79dc8e18503 din=1d9e140efde29783 fnv=1d9e140efde29783
idct4x4 2 s=4 bp=0 pf=2 blk=171bb79dc8e18503 din=2515bc54e6347783 fnv=2515bc54e6347783
idct4x4 3 s=4 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 4 s=4 bp=0 pf=4 blk=171bb79dc8e18503 din=55fa8741bf9e0383 fnv=55fa8741bf9e0383
idct4x4 5 s=4 bp=1 pf=0 blk=46839a40a6fa4403 din=c8a6259ce7a13383 fnv=7c994436c20eab73
idct4x4 6 s=4 bp=1 pf=1 blk=46839a40a6fa4403 din=1d9e140efde29783 fnv=e0b76d45d97aac2a
idct4x4 7 s=4 bp=1 pf=2 blk=46839a40a6fa4403 din=2515bc54e6347783 fnv=a50daa9e9808f3fc
idct4x4 8 s=4 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=70af8e19d42a15c2
idct4x4 9 s=4 bp=1 pf=4 blk=46839a40a6fa4403 din=55fa8741bf9e0383 fnv=f9dc73a21f6a3523
idct4x4 10 s=4 bp=2 pf=0 blk=27aae7a4573e01e3 din=c8a6259ce7a13383 fnv=e219102c407fd83a
idct4x4 11 s=4 bp=2 pf=1 blk=27aae7a4573e01e3 din=1d9e140efde29783 fnv=2e71b2583aebaa63
idct4x4 12 s=4 bp=2 pf=2 blk=27aae7a4573e01e3 din=2515bc54e6347783 fnv=80d29da199f64d43
idct4x4 13 s=4 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=9b77d50c2f195290
idct4x4 14 s=4 bp=2 pf=4 blk=27aae7a4573e01e3 din=55fa8741bf9e0383 fnv=4c355e443977d538
idct4x4 15 s=4 bp=3 pf=0 blk=224c1c978d057609 din=c8a6259ce7a13383 fnv=b35e969890595f73
idct4x4 16 s=4 bp=3 pf=1 blk=224c1c978d057609 din=1d9e140efde29783 fnv=1d9e140efde29783
idct4x4 17 s=4 bp=3 pf=2 blk=224c1c978d057609 din=2515bc54e6347783 fnv=2132096664896d63
idct4x4 18 s=4 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=d5b0f6a36f15e7f0
idct4x4 19 s=4 bp=3 pf=4 blk=224c1c978d057609 din=55fa8741bf9e0383 fnv=30a1c603edb4e923
idct4x4 20 s=4 bp=4 pf=0 blk=a50838b28cbebc99 din=c8a6259ce7a13383 fnv=67e794549781455b
idct4x4 21 s=4 bp=4 pf=1 blk=a50838b28cbebc99 din=1d9e140efde29783 fnv=3bc584760844736b
idct4x4 22 s=4 bp=4 pf=2 blk=a50838b28cbebc99 din=2515bc54e6347783 fnv=60026f2abca68acb
idct4x4 23 s=4 bp=4 pf=3 blk=a50838b28cbebc99 din=c4f144992445f1d8 fnv=32eeff2d13146d28
idct4x4 24 s=4 bp=4 pf=4 blk=a50838b28cbebc99 din=55fa8741bf9e0383 fnv=1418fb0e2ff09a4b
idct4x4 25 s=4 bp=5 pf=0 blk=2a58928ab40bb0a9 din=c8a6259ce7a13383 fnv=d91372347582a23b
idct4x4 26 s=4 bp=5 pf=1 blk=2a58928ab40bb0a9 din=1d9e140efde29783 fnv=87288378001b6e4b
idct4x4 27 s=4 bp=5 pf=2 blk=2a58928ab40bb0a9 din=2515bc54e6347783 fnv=2985fae8d4738fab
idct4x4 28 s=4 bp=5 pf=3 blk=2a58928ab40bb0a9 din=c4f144992445f1d8 fnv=a5ee26d65bc3d0c8
idct4x4 29 s=4 bp=5 pf=4 blk=2a58928ab40bb0a9 din=55fa8741bf9e0383 fnv=32992d19171e31ab
idct4x4 30 s=4 bp=6 pf=0 blk=7d65e1a9ff7b1f39 din=c8a6259ce7a13383 fnv=ec4099d900ed3e23
idct4x4 31 s=4 bp=6 pf=1 blk=7d65e1a9ff7b1f39 din=1d9e140efde29783 fnv=db86d8c5543ae633
idct4x4 32 s=4 bp=6 pf=2 blk=7d65e1a9ff7b1f39 din=2515bc54e6347783 fnv=6b68ebf1265694d3
idct4x4 33 s=4 bp=6 pf=3 blk=7d65e1a9ff7b1f39 din=c4f144992445f1d8 fnv=ed78b29018082a80
idct4x4 34 s=4 bp=6 pf=4 blk=7d65e1a9ff7b1f39 din=55fa8741bf9e0383 fnv=1e7af5d154f27233
idct4x4 35 s=4 bp=7 pf=0 blk=2b4b936cb16e4f49 din=c8a6259ce7a13383 fnv=3c1789d20df7a6fb
idct4x4 36 s=4 bp=7 pf=1 blk=2b4b936cb16e4f49 din=1d9e140efde29783 fnv=d871f6088372bf0b
idct4x4 37 s=4 bp=7 pf=2 blk=2b4b936cb16e4f49 din=2515bc54e6347783 fnv=8bd0d70ef5e3b46b
idct4x4 38 s=4 bp=7 pf=3 blk=2b4b936cb16e4f49 din=c4f144992445f1d8 fnv=56b004f7c88c2308
idct4x4 39 s=4 bp=7 pf=4 blk=2b4b936cb16e4f49 din=55fa8741bf9e0383 fnv=360df8a76e388c6b
idct4x4 40 s=4 bp=8 pf=0 blk=f1a046eabe3925d9 din=c8a6259ce7a13383 fnv=d60dd0557a163f7b
idct4x4 41 s=4 bp=8 pf=1 blk=f1a046eabe3925d9 din=1d9e140efde29783 fnv=75d7a0b6cd37338b
idct4x4 42 s=4 bp=8 pf=2 blk=f1a046eabe3925d9 din=2515bc54e6347783 fnv=a24b86c35c2860eb
idct4x4 43 s=4 bp=8 pf=3 blk=f1a046eabe3925d9 din=c4f144992445f1d8 fnv=c38274e36d3a6188
idct4x4 44 s=4 bp=8 pf=4 blk=f1a046eabe3925d9 din=55fa8741bf9e0383 fnv=89a89e5fbf0ab8eb
idct4x4 45 s=4 bp=9 pf=0 blk=972508095d8295e9 din=c8a6259ce7a13383 fnv=2ffb991fa9f6f9c3
idct4x4 46 s=4 bp=9 pf=1 blk=972508095d8295e9 din=1d9e140efde29783 fnv=f83f38edc13903d3
idct4x4 47 s=4 bp=9 pf=2 blk=972508095d8295e9 din=2515bc54e6347783 fnv=5491636b203c90f3
idct4x4 48 s=4 bp=9 pf=3 blk=972508095d8295e9 din=c4f144992445f1d8 fnv=5f6514173418a4e0
idct4x4 49 s=4 bp=9 pf=4 blk=972508095d8295e9 din=55fa8741bf9e0383 fnv=5de2b784e97b6b53
idct4x4 50 s=4 bp=10 pf=0 blk=44e7d08e1ad0a279 din=c8a6259ce7a13383 fnv=37a0f46b1fcc4e43
idct4x4 51 s=4 bp=10 pf=1 blk=44e7d08e1ad0a279 din=1d9e140efde29783 fnv=1a6f3f1d80722c53
idct4x4 52 s=4 bp=10 pf=2 blk=44e7d08e1ad0a279 din=2515bc54e6347783 fnv=757e99ea562df173
idct4x4 53 s=4 bp=10 pf=3 blk=44e7d08e1ad0a279 din=c4f144992445f1d8 fnv=8134bc2a43564d60
idct4x4 54 s=4 bp=10 pf=4 blk=44e7d08e1ad0a279 din=55fa8741bf9e0383 fnv=ef927b0e0e7bafd3
idct4x4 55 s=4 bp=11 pf=0 blk=862f26a63c010789 din=c8a6259ce7a13383 fnv=565ca7e4e8bc6b7b
idct4x4 56 s=4 bp=11 pf=1 blk=862f26a63c010789 din=1d9e140efde29783 fnv=f62678463bdd5f8b
idct4x4 57 s=4 bp=11 pf=2 blk=862f26a63c010789 din=2515bc54e6347783 fnv=229a5e52cace8ceb
idct4x4 58 s=4 bp=11 pf=3 blk=862f26a63c010789 din=c4f144992445f1d8 fnv=43d14c72dbe08d88
idct4x4 59 s=4 bp=11 pf=4 blk=862f26a63c010789 din=55fa8741bf9e0383 fnv=09f775ef2db0e4eb
idct4x4 60 s=4 bp=12 pf=0 blk=55743e34cec43519 din=c8a6259ce7a13383 fnv=aed8ef5a080dd97b
idct4x4 61 s=4 bp=12 pf=1 blk=55743e34cec43519 din=1d9e140efde29783 fnv=4ea2bfbb5b2ecd8b
idct4x4 62 s=4 bp=12 pf=2 blk=55743e34cec43519 din=2515bc54e6347783 fnv=7b16a5c7ea1ffaeb
idct4x4 63 s=4 bp=12 pf=3 blk=55743e34cec43519 din=c4f144992445f1d8 fnv=9c4d93e7fb31fb88
idct4x4 64 s=4 bp=12 pf=4 blk=55743e34cec43519 din=55fa8741bf9e0383 fnv=6273bd644d0252eb
idct4x4 65 s=4 bp=13 pf=0 blk=e253022a63bf8829 din=c8a6259ce7a13383 fnv=31904c2d010a7c43
idct4x4 66 s=4 bp=13 pf=1 blk=e253022a63bf8829 din=1d9e140efde29783 fnv=145e96df61b05a53
idct4x4 67 s=4 bp=13 pf=2 blk=e253022a63bf8829 din=2515bc54e6347783 fnv=6f6df1ac376c1f73
idct4x4 68 s=4 bp=13 pf=3 blk=e253022a63bf8829 din=c4f144992445f1d8 fnv=7b2413ec24947b60
idct4x4 69 s=4 bp=13 pf=4 blk=e253022a63bf8829 din=55fa8741bf9e0383 fnv=e981d2cfefb9ddd3
idct4x4 70 s=4 bp=14 pf=0 blk=b72aa46f43566ab9 din=c8a6259ce7a13383 fnv=2826264ab8f0b043
idct4x4 71 s=4 bp=14 pf=1 blk=b72aa46f43566ab9 din=1d9e140efde29783 fnv=0af470fd19968e53
idct4x4 72 s=4 bp=14 pf=2 blk=b72aa46f43566ab9 din=2515bc54e6347783 fnv=6603cbc9ef525373
idct4x4 73 s=4 bp=14 pf=3 blk=b72aa46f43566ab9 din=c4f144992445f1d8 fnv=71b9ee09dc7aaf60
idct4x4 74 s=4 bp=14 pf=4 blk=b72aa46f43566ab9 din=55fa8741bf9e0383 fnv=e017aceda7a011d3
idct4x4 75 s=4 bp=15 pf=0 blk=e558baf4a59730c9 din=c8a6259ce7a13383 fnv=639d2c0be072f53b
idct4x4 76 s=4 bp=15 pf=1 blk=e558baf4a59730c9 din=1d9e140efde29783 fnv=11b23d4f6b0bc14b
idct4x4 77 s=4 bp=15 pf=2 blk=e558baf4a59730c9 din=2515bc54e6347783 fnv=b40fb4c03f63e2ab
idct4x4 78 s=4 bp=15 pf=3 blk=e558baf4a59730c9 din=c4f144992445f1d8 fnv=3077e0adc6b423c8
idct4x4 79 s=4 bp=15 pf=4 blk=e558baf4a59730c9 din=55fa8741bf9e0383 fnv=bd22e6f0820e84ab
idct4x4 80 s=4 bp=16 pf=0 blk=e06369d50b1a2b59 din=c8a6259ce7a13383 fnv=5120a02bb6de1c7b
idct4x4 81 s=4 bp=16 pf=1 blk=e06369d50b1a2b59 din=1d9e140efde29783 fnv=f0ea708d09ff108b
idct4x4 82 s=4 bp=16 pf=2 blk=e06369d50b1a2b59 din=2515bc54e6347783 fnv=1d5e569998f03deb
idct4x4 83 s=4 bp=16 pf=3 blk=e06369d50b1a2b59 din=c4f144992445f1d8 fnv=3e9544b9aa023e88
idct4x4 84 s=4 bp=16 pf=4 blk=e06369d50b1a2b59 din=55fa8741bf9e0383 fnv=04bb6e35fbd295eb
idct4x4 85 s=4 bp=17 pf=0 blk=674c338395681f69 din=c8a6259ce7a13383 fnv=a01de85ea83dd203
idct4x4 86 s=4 bp=17 pf=1 blk=674c338395681f69 din=1d9e140efde29783 fnv=5767d71014ae3e13
idct4x4 87 s=4 bp=17 pf=2 blk=674c338395681f69 din=2515bc54e6347783 fnv=cbf52cf8bb6afe33
idct4x4 88 s=4 bp=17 pf=3 blk=674c338395681f69 din=c4f144992445f1d8 fnv=27c2c21e2771bca0
idct4x4 89 s=4 bp=17 pf=4 blk=674c338395681f69 din=55fa8741bf9e0383 fnv=dd0ddd0996e34993
idct4x4 90 s=4 bp=18 pf=0 blk=1880549dca104ff9 din=c8a6259ce7a13383 fnv=c33a588092974943
idct4x4 91 s=4 bp=18 pf=1 blk=1880549dca104ff9 din=1d9e140efde29783 fnv=a608a332f33d2753
idct4x4 92 s=4 bp=18 pf=2 blk=1880549dca104ff9 din=2515bc54e6347783 fnv=0117fdffc8f8ec73
idct4x4 93 s=4 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=0cce203fb6214860
idct4x4 94 s=4 bp=18 pf=4 blk=1880549dca104ff9 din=55fa8741bf9e0383 fnv=7b2bdf238146aad3
idct4x4 95 s=4 bp=19 pf=0 blk=e066ec266c1d31b3 din=c8a6259ce7a13383 fnv=06f16b78d730170c
idct4x4 96 s=4 bp=19 pf=1 blk=e066ec266c1d31b3 din=1d9e140efde29783 fnv=e37e692d5c26aa23
idct4x4 97 s=4 bp=19 pf=2 blk=e066ec266c1d31b3 din=2515bc54e6347783 fnv=9729e7ae80e75003
idct4x4 98 s=4 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=6d93b4429e3790d0
idct4x4 99 s=4 bp=19 pf=4 blk=e066ec266c1d31b3 din=55fa8741bf9e0383 fnv=62e09bfbb0c1f643
idct4x4 100 s=4 bp=20 pf=0 blk=3fb21289dcf781a3 din=c8a6259ce7a13383 fnv=062f1a4c4075aa52
idct4x4 101 s=4 bp=20 pf=1 blk=3fb21289dcf781a3 din=1d9e140efde29783 fnv=ed6b61d226211415
idct4x4 102 s=4 bp=20 pf=2 blk=3fb21289dcf781a3 din=2515bc54e6347783 fnv=f9312b53d70def2a
idct4x4 103 s=4 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=f1daef22c137f806
idct4x4 104 s=4 bp=20 pf=4 blk=3fb21289dcf781a3 din=55fa8741bf9e0383 fnv=ed75b2fa6420047f
idct4x4 105 s=4 bp=21 pf=0 blk=2769d9106b6f4976 din=c8a6259ce7a13383 fnv=37c9db29e318fe49
idct4x4 106 s=4 bp=21 pf=1 blk=2769d9106b6f4976 din=1d9e140efde29783 fnv=96c1bec7eb3b8712
idct4x4 107 s=4 bp=21 pf=2 blk=2769d9106b6f4976 din=2515bc54e6347783 fnv=4d905630e5217c14
idct4x4 108 s=4 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=9b544fd3c5fedbc4
idct4x4 109 s=4 bp=21 pf=4 blk=2769d9106b6f4976 din=55fa8741bf9e0383 fnv=82b63056a91a73e9
idct4x4 110 s=4 bp=22 pf=0 blk=224c1c978d057609 din=c8a6259ce7a13383 fnv=b35e969890595f73
idct4x4 111 s=4 bp=22 pf=1 blk=224c1c978d057609 din=1d9e140efde29783 fnv=1d9e140efde29783
idct4x4 112 s=4 bp=22 pf=2 blk=224c1c978d057609 din=2515bc54e6347783 fnv=2132096664896d63
idct4x4 113 s=4 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=d5b0f6a36f15e7f0
idct4x4 114 s=4 bp=22 pf=4 blk=224c1c978d057609 din=55fa8741bf9e0383 fnv=30a1c603edb4e923
idct4x4 115 s=4 bp=23 pf=0 blk=fd6d9a385fd80783 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct4x4 116 s=4 bp=23 pf=1 blk=fd6d9a385fd80783 din=1d9e140efde29783 fnv=660caade79e92793
idct4x4 117 s=4 bp=23 pf=2 blk=fd6d9a385fd80783 din=2515bc54e6347783 fnv=ff4250cd811b41b3
idct4x4 118 s=4 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=1a20d4d521cb1220
idct4x4 119 s=4 bp=23 pf=4 blk=fd6d9a385fd80783 din=55fa8741bf9e0383 fnv=6c223b55cfd01513
idct4x4 120 s=4 bp=24 pf=0 blk=e5cf424fb6bca8f3 din=c8a6259ce7a13383 fnv=d7de80f24c63a211
idct4x4 121 s=4 bp=24 pf=1 blk=e5cf424fb6bca8f3 din=1d9e140efde29783 fnv=d304e2792f3d246a
idct4x4 122 s=4 bp=24 pf=2 blk=e5cf424fb6bca8f3 din=2515bc54e6347783 fnv=2701d0d99517f864
idct4x4 123 s=4 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 124 s=4 bp=24 pf=4 blk=e5cf424fb6bca8f3 din=55fa8741bf9e0383 fnv=a2c708b83291a258
idct4x4 125 s=4 bp=25 pf=0 blk=9605901d66a911f5 din=c8a6259ce7a13383 fnv=cd04993852a25103
idct4x4 126 s=4 bp=25 pf=1 blk=9605901d66a911f5 din=1d9e140efde29783 fnv=844e87e9bf12bd13
idct4x4 127 s=4 bp=25 pf=2 blk=9605901d66a911f5 din=2515bc54e6347783 fnv=f8dbddd265cf7d33
idct4x4 128 s=4 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=54a972f7d1d63ba0
idct4x4 129 s=4 bp=25 pf=4 blk=9605901d66a911f5 din=55fa8741bf9e0383 fnv=09f48de34147c893
idct4x4 130 s=1 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 131 s=1 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=ac9a1d59b07499ef
idct4x4 132 s=1 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=74053c8b0e2d4503
idct4x4 133 s=1 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=31297341e74fb849
idct4x4 134 s=1 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=c7cbed86ab83b0d4
idct4x4 135 s=1 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=c2d580c29fc81811
idct4x4 136 s=1 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=d3359c7ab292699c
idct4x4 137 s=1 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=17d9af2f7a788af8
idct4x4 138 s=1 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=31297341e74fb849
idct4x4 139 s=1 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=6b6b7ceddfbc8244
idct4x4 140 s=1 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 141 s=1 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=4bf73a29456b2faf
idct4x4 142 s=2 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 143 s=2 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=3bffceb04d3ce91c
idct4x4 144 s=2 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=a4d63f015a6b4d31
idct4x4 145 s=2 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=c501a39e9286c87f
idct4x4 146 s=2 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=fa7dff699a11aad8
idct4x4 147 s=2 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=7ec6510d61870279
idct4x4 148 s=2 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=016ff6b4224acbc4
idct4x4 149 s=2 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=7138aedc117d262f
idct4x4 150 s=2 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=c501a39e9286c87f
idct4x4 151 s=2 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=3dc6cbcdd41dfc5d
idct4x4 152 s=2 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 153 s=2 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=1b7c53386fe2b469
idct4x4 154 s=3 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 155 s=3 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=792a57c671a18160
idct4x4 156 s=3 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=e5de1d5f13b5523e
idct4x4 157 s=3 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=050809314fcbbc29
idct4x4 158 s=3 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=b20f65d0c432ba05
idct4x4 159 s=3 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=f749221dcb6e12fe
idct4x4 160 s=3 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=298b9d44d7f6a219
idct4x4 161 s=3 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=f0a9fedbed2fe696
idct4x4 162 s=3 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=050809314fcbbc29
idct4x4 163 s=3 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=fc6b68ac6d009716
idct4x4 164 s=3 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 165 s=3 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=8f47e00cb1112ea8
idct4x4 166 s=4 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 167 s=4 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=70af8e19d42a15c2
idct4x4 168 s=4 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=9b77d50c2f195290
idct4x4 169 s=4 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=d5b0f6a36f15e7f0
idct4x4 170 s=4 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=0cce203fb6214860
idct4x4 171 s=4 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=6d93b4429e3790d0
idct4x4 172 s=4 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=f1daef22c137f806
idct4x4 173 s=4 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=9b544fd3c5fedbc4
idct4x4 174 s=4 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=d5b0f6a36f15e7f0
idct4x4 175 s=4 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=1a20d4d521cb1220
idct4x4 176 s=4 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 177 s=4 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=54a972f7d1d63ba0
idct4x4 178 s=5 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 179 s=5 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=dc53a00887f6ce04
idct4x4 180 s=5 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=ad7d86a69e1ed612
idct4x4 181 s=5 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=bd8d789ed5cd7230
idct4x4 182 s=5 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=a3c990add63623f8
idct4x4 183 s=5 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=d0ec5d28f3233b58
idct4x4 184 s=5 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=e21b9dc39946fca8
idct4x4 185 s=5 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=b7f383675bd70472
idct4x4 186 s=5 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=bd8d789ed5cd7230
idct4x4 187 s=5 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=0b8b4e71a80d01f8
idct4x4 188 s=5 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 189 s=5 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=0e441d0394a9e7f4
idct4x4 190 s=8 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 191 s=8 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=90061845bdaf4cec
idct4x4 192 s=8 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=134f0e6fbade8874
idct4x4 193 s=8 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=080e09ef7601ac94
idct4x4 194 s=8 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=e35033f288b403dc
idct4x4 195 s=8 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=e15b6bd4bb2eb5c8
idct4x4 196 s=8 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=a4eae30b7539374c
idct4x4 197 s=8 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=fcd53da981c0cba4
idct4x4 198 s=8 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=080e09ef7601ac94
idct4x4 199 s=8 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=8c24bb4dc283679c
idct4x4 200 s=8 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 201 s=8 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=bd78e6ada9768524
idct4x4 202 s=9 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 203 s=9 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=2fc248ed3a77fc74
idct4x4 204 s=9 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=c558821d47882dc6
idct4x4 205 s=9 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=843adaea6ed9e268
idct4x4 206 s=9 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=765f9935ec3f5b20
idct4x4 207 s=9 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=ce3c2863c3f8fa58
idct4x4 208 s=9 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=4fc237f01cb45c5d
idct4x4 209 s=9 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=5dadf39f92cede46
idct4x4 210 s=9 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=843adaea6ed9e268
idct4x4 211 s=9 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=6534a25789bc5ea0
idct4x4 212 s=9 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 213 s=9 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=60eda080e13e6654
idct4x4 214 s=64 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 215 s=64 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=1d8675f6b5958c04
idct4x4 216 s=64 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=65fc905e6e842d3e
idct4x4 217 s=64 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=5a85d3c5691fed2e
idct4x4 218 s=64 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=68adc6fa3076d2f6
idct4x4 219 s=64 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=81ff7a9cf3a7d8da
idct4x4 220 s=64 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=a559ff3f2080b49d
idct4x4 221 s=64 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=220bcde24d3cb81e
idct4x4 222 s=64 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=5a85d3c5691fed2e
idct4x4 223 s=64 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=b91ab4ab1e19d366
idct4x4 224 s=64 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 225 s=64 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=7fb1d9386d3bef42
idct4x4 226 s=65 bp=0 pf=3 blk=171bb79dc8e18503 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct4x4 227 s=65 bp=1 pf=3 blk=46839a40a6fa4403 din=c4f144992445f1d8 fnv=c7af7057c6ed3c7a
idct4x4 228 s=65 bp=2 pf=3 blk=27aae7a4573e01e3 din=c4f144992445f1d8 fnv=d98959de41452e3f
idct4x4 229 s=65 bp=3 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=9d43bd8e5bf9a3fa
idct4x4 230 s=65 bp=18 pf=3 blk=1880549dca104ff9 din=c4f144992445f1d8 fnv=5b85352723cef0ea
idct4x4 231 s=65 bp=19 pf=3 blk=e066ec266c1d31b3 din=c4f144992445f1d8 fnv=32247413872ffaee
idct4x4 232 s=65 bp=20 pf=3 blk=3fb21289dcf781a3 din=c4f144992445f1d8 fnv=37c9feb9d031797a
idct4x4 233 s=65 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=a5a78f1020efd4b8
idct4x4 234 s=65 bp=22 pf=3 blk=224c1c978d057609 din=c4f144992445f1d8 fnv=9d43bd8e5bf9a3fa
idct4x4 235 s=65 bp=23 pf=3 blk=fd6d9a385fd80783 din=c4f144992445f1d8 fnv=bd736483aa606f3a
idct4x4 236 s=65 bp=24 pf=3 blk=e5cf424fb6bca8f3 din=c4f144992445f1d8 fnv=18d0446422d09125
idct4x4 237 s=65 bp=25 pf=3 blk=9605901d66a911f5 din=c4f144992445f1d8 fnv=aed0dc93158053be
idct4x4 238 s=9 bp=21 pf=0 blk=2769d9106b6f4976 din=c8a6259ce7a13383 fnv=4b81e7bd908758fb
idct4x4 239 s=9 bp=21 pf=1 blk=2769d9106b6f4976 din=1d9e140efde29783 fnv=9ebceaab9630355c
idct4x4 240 s=9 bp=21 pf=2 blk=2769d9106b6f4976 din=2515bc54e6347783 fnv=c8c82a43ddbeee0e
idct4x4 241 s=9 bp=21 pf=3 blk=2769d9106b6f4976 din=c4f144992445f1d8 fnv=5dadf39f92cede46
idct4x4 242 s=9 bp=21 pf=4 blk=2769d9106b6f4976 din=55fa8741bf9e0383 fnv=7688abc4815cbbc3
idct4x4 243 s=5 dc=0 pf=2 blk=171bb79dc8e18503 din=2515bc54e6347783 fnv=2515bc54e6347783
idct4x4 244 s=5 dc=1 pf=2 blk=11c304b725eb4482 din=2515bc54e6347783 fnv=2515bc54e6347783
idct4x4 245 s=5 dc=-1 pf=2 blk=089dff3223fbf889 din=2515bc54e6347783 fnv=2515bc54e6347783
idct4x4 246 s=5 dc=32767 pf=2 blk=224c1c978d057609 din=2515bc54e6347783 fnv=67ea202833b50733
idct4x4 247 s=5 dc=-32768 pf=2 blk=fd6d9a385fd80783 din=2515bc54e6347783 fnv=6831af2fbfcc4e93
idct4x4 248 s=5 dc=1000 pf=2 blk=4afe4e394c9d8be6 din=2515bc54e6347783 fnv=67ea202833b50733
idct4x4 249 s=5 dc=-1000 pf=2 blk=d3761b04993403ef din=2515bc54e6347783 fnv=6831af2fbfcc4e93
idct4x4 250 s=5 dc=16384 pf=2 blk=23f2c6507d6643c3 din=2515bc54e6347783 fnv=67ea202833b50733
idct8x8 251 s=8 bp=0 pf=0 blk=306c537b2ff38983 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct8x8 252 s=8 bp=0 pf=1 blk=306c537b2ff38983 din=1d9e140efde29783 fnv=1d9e140efde29783
idct8x8 253 s=8 bp=0 pf=2 blk=306c537b2ff38983 din=2515bc54e6347783 fnv=2515bc54e6347783
idct8x8 254 s=8 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 255 s=8 bp=0 pf=4 blk=306c537b2ff38983 din=55fa8741bf9e0383 fnv=55fa8741bf9e0383
idct8x8 256 s=8 bp=1 pf=0 blk=385d59787bb28983 din=c8a6259ce7a13383 fnv=1d1b07a65e28cc9b
idct8x8 257 s=8 bp=1 pf=1 blk=385d59787bb28983 din=1d9e140efde29783 fnv=3d1c5fc06709fc3b
idct8x8 258 s=8 bp=1 pf=2 blk=385d59787bb28983 din=2515bc54e6347783 fnv=07754075214b7d9b
idct8x8 259 s=8 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=e437766d20530e7a
idct8x8 260 s=8 bp=1 pf=4 blk=385d59787bb28983 din=55fa8741bf9e0383 fnv=d0d51915a2920335
idct8x8 261 s=8 bp=2 pf=0 blk=60c2df9e83c17c03 din=c8a6259ce7a13383 fnv=0be6f54461bfaa73
idct8x8 262 s=8 bp=2 pf=1 blk=60c2df9e83c17c03 din=1d9e140efde29783 fnv=3d8cc6467a241ebb
idct8x8 263 s=8 bp=2 pf=2 blk=60c2df9e83c17c03 din=2515bc54e6347783 fnv=5ffcf25bc2fd3ef9
idct8x8 264 s=8 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=0beba909433ae515
idct8x8 265 s=8 bp=2 pf=4 blk=60c2df9e83c17c03 din=55fa8741bf9e0383 fnv=58fb937690030950
idct8x8 266 s=8 bp=3 pf=0 blk=18dac6c8bc160389 din=c8a6259ce7a13383 fnv=c3d517deb939db43
idct8x8 267 s=8 bp=3 pf=1 blk=18dac6c8bc160389 din=1d9e140efde29783 fnv=1d9e140efde29783
idct8x8 268 s=8 bp=3 pf=2 blk=18dac6c8bc160389 din=2515bc54e6347783 fnv=34f5b5caae78a403
idct8x8 269 s=8 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=553cd667bc662115
idct8x8 270 s=8 bp=3 pf=4 blk=18dac6c8bc160389 din=55fa8741bf9e0383 fnv=adefcecebab60b03
idct8x8 271 s=8 bp=4 pf=0 blk=ffd40922e4b12219 din=c8a6259ce7a13383 fnv=cb2a29f8b8bafa63
idct8x8 272 s=8 bp=4 pf=1 blk=ffd40922e4b12219 din=1d9e140efde29783 fnv=e03c888824c69ea3
idct8x8 273 s=8 bp=4 pf=2 blk=ffd40922e4b12219 din=2515bc54e6347783 fnv=7295890e1a6bed23
idct8x8 274 s=8 bp=4 pf=3 blk=ffd40922e4b12219 din=c4f144992445f1d8 fnv=52d2fb28dd4ae475
idct8x8 275 s=8 bp=4 pf=4 blk=ffd40922e4b12219 din=55fa8741bf9e0383 fnv=6f4087c78b3ced23
idct8x8 276 s=8 bp=5 pf=0 blk=1342ca2111a42e29 din=c8a6259ce7a13383 fnv=eb88f6c651372763
idct8x8 277 s=8 bp=5 pf=1 blk=1342ca2111a42e29 din=1d9e140efde29783 fnv=009b5555bd42cba3
idct8x8 278 s=8 bp=5 pf=2 blk=1342ca2111a42e29 din=2515bc54e6347783 fnv=92f455dbb2e81a23
idct8x8 279 s=8 bp=5 pf=3 blk=1342ca2111a42e29 din=c4f144992445f1d8 fnv=7331c7f675c71175
idct8x8 280 s=8 bp=5 pf=4 blk=1342ca2111a42e29 din=55fa8741bf9e0383 fnv=8f9f549523b91a23
idct8x8 281 s=8 bp=6 pf=0 blk=5309d444a33174b9 din=c8a6259ce7a13383 fnv=2b72c4063f5c5713
idct8x8 282 s=8 bp=6 pf=1 blk=5309d444a33174b9 din=1d9e140efde29783 fnv=8ab657a63c244553
idct8x8 283 s=8 bp=6 pf=2 blk=5309d444a33174b9 din=2515bc54e6347783 fnv=9adf4277e8c4f6d3
idct8x8 284 s=8 bp=6 pf=3 blk=5309d444a33174b9 din=c4f144992445f1d8 fnv=7de26304da6939a5
idct8x8 285 s=8 bp=6 pf=4 blk=5309d444a33174b9 din=55fa8741bf9e0383 fnv=43e3aba452e32353
idct8x8 286 s=8 bp=7 pf=0 blk=e69e11042624bcc9 din=c8a6259ce7a13383 fnv=6ff5b34c2c37cc63
idct8x8 287 s=8 bp=7 pf=1 blk=e69e11042624bcc9 din=1d9e140efde29783 fnv=850811db984370a3
idct8x8 288 s=8 bp=7 pf=2 blk=e69e11042624bcc9 din=2515bc54e6347783 fnv=176112618de8bf23
idct8x8 289 s=8 bp=7 pf=3 blk=e69e11042624bcc9 din=c4f144992445f1d8 fnv=f79e847c50c7b675
idct8x8 290 s=8 bp=7 pf=4 blk=e69e11042624bcc9 din=55fa8741bf9e0383 fnv=140c111afeb9bf23
idct8x8 291 s=8 bp=8 pf=0 blk=aed1d56e6e296b59 din=c8a6259ce7a13383 fnv=b1381cf9149da593
idct8x8 292 s=8 bp=8 pf=1 blk=aed1d56e6e296b59 din=1d9e140efde29783 fnv=ce3bb81d5de277d3
idct8x8 293 s=8 bp=8 pf=2 blk=aed1d56e6e296b59 din=2515bc54e6347783 fnv=5e9e3272fd586553
idct8x8 294 s=8 bp=8 pf=3 blk=aed1d56e6e296b59 din=c4f144992445f1d8 fnv=1e754aa50651e725
idct8x8 295 s=8 bp=8 pf=4 blk=aed1d56e6e296b59 din=55fa8741bf9e0383 fnv=eec7483e7ac9bad3
idct8x8 296 s=8 bp=9 pf=0 blk=00f7078bbfd2f369 din=c8a6259ce7a13383 fnv=51d14e7f151da683
idct8x8 297 s=8 bp=9 pf=1 blk=00f7078bbfd2f369 din=1d9e140efde29783 fnv=6c1bcda8829ffcc3
idct8x8 298 s=8 bp=9 pf=2 blk=00f7078bbfd2f369 din=2515bc54e6347783 fnv=b4a257af8ace5c43
idct8x8 299 s=8 bp=9 pf=3 blk=00f7078bbfd2f369 din=c4f144992445f1d8 fnv=151481b267008355
idct8x8 300 s=8 bp=9 pf=4 blk=00f7078bbfd2f369 din=55fa8741bf9e0383 fnv=d114b0d9b3194fc3
idct8x8 301 s=8 bp=10 pf=0 blk=7c4df84b3a2bd7f9 din=c8a6259ce7a13383 fnv=56853d0df3a23c03
idct8x8 302 s=8 bp=10 pf=1 blk=7c4df84b3a2bd7f9 din=1d9e140efde29783 fnv=564b5c0497496443
idct8x8 303 s=8 bp=10 pf=2 blk=7c4df84b3a2bd7f9 din=2515bc54e6347783 fnv=1f291feef6f4e5c3
idct8x8 304 s=8 bp=10 pf=3 blk=7c4df84b3a2bd7f9 din=c4f144992445f1d8 fnv=1effccbb539897d5
idct8x8 305 s=8 bp=10 pf=4 blk=7c4df84b3a2bd7f9 din=55fa8741bf9e0383 fnv=d4ba97cbac7eb643
idct8x8 306 s=8 bp=11 pf=0 blk=6f21c12c01abd509 din=c8a6259ce7a13383 fnv=186ac0a3ea489f63
idct8x8 307 s=8 bp=11 pf=1 blk=6f21c12c01abd509 din=1d9e140efde29783 fnv=2d7d1f33565443a3
idct8x8 308 s=8 bp=11 pf=2 blk=6f21c12c01abd509 din=2515bc54e6347783 fnv=bfd61fb94bf99223
idct8x8 309 s=8 bp=11 pf=3 blk=6f21c12c01abd509 din=c4f144992445f1d8 fnv=a01391d40ed88975
idct8x8 310 s=8 bp=11 pf=4 blk=6f21c12c01abd509 din=55fa8741bf9e0383 fnv=bc811e72bcca9223
idct8x8 311 s=8 bp=12 pf=0 blk=227799b334ab5a99 din=c8a6259ce7a13383 fnv=cf383e27524b17e5
idct8x8 312 s=8 bp=12 pf=1 blk=227799b334ab5a99 din=1d9e140efde29783 fnv=45e29fcd532e7dd1
idct8x8 313 s=8 bp=12 pf=2 blk=227799b334ab5a99 din=2515bc54e6347783 fnv=4f9877f6b5d1d423
idct8x8 314 s=8 bp=12 pf=3 blk=227799b334ab5a99 din=c4f144992445f1d8 fnv=c26c45dcf0323c95
idct8x8 315 s=8 bp=12 pf=4 blk=227799b334ab5a99 din=55fa8741bf9e0383 fnv=4c4376b026a2d423
idct8x8 316 s=8 bp=13 pf=0 blk=0d456311e15b45a9 din=c8a6259ce7a13383 fnv=46dba58c5b82d163
idct8x8 317 s=8 bp=13 pf=1 blk=0d456311e15b45a9 din=1d9e140efde29783 fnv=5bee041bc78e75a3
idct8x8 318 s=8 bp=13 pf=2 blk=0d456311e15b45a9 din=2515bc54e6347783 fnv=ee4704a1bd33c423
idct8x8 319 s=8 bp=13 pf=3 blk=0d456311e15b45a9 din=c4f144992445f1d8 fnv=ce8476bc8012bb75
idct8x8 320 s=8 bp=13 pf=4 blk=0d456311e15b45a9 din=55fa8741bf9e0383 fnv=eaf2035b2e04c423
idct8x8 321 s=8 bp=14 pf=0 blk=75c2ff56583e0039 din=c8a6259ce7a13383 fnv=39dab1752a7e9861
idct8x8 322 s=8 bp=14 pf=1 blk=75c2ff56583e0039 din=1d9e140efde29783 fnv=d8b4567be89d8735
idct8x8 323 s=8 bp=14 pf=2 blk=75c2ff56583e0039 din=2515bc54e6347783 fnv=0a7f1cd08b7471d3
idct8x8 324 s=8 bp=14 pf=3 blk=75c2ff56583e0039 din=c4f144992445f1d8 fnv=ed823d5d7d18b4a5
idct8x8 325 s=8 bp=14 pf=4 blk=75c2ff56583e0039 din=55fa8741bf9e0383 fnv=b38385fcf5929e53
idct8x8 326 s=8 bp=15 pf=0 blk=4ec217530cdfde49 din=c8a6259ce7a13383 fnv=fa0e95a0ad380083
idct8x8 327 s=8 bp=15 pf=1 blk=4ec217530cdfde49 din=1d9e140efde29783 fnv=145914ca1aba56c3
idct8x8 328 s=8 bp=15 pf=2 blk=4ec217530cdfde49 din=2515bc54e6347783 fnv=5cdf9ed122e8b643
idct8x8 329 s=8 bp=15 pf=3 blk=4ec217530cdfde49 din=c4f144992445f1d8 fnv=bd51c8d3ff1add55
idct8x8 330 s=8 bp=15 pf=4 blk=4ec217530cdfde49 din=55fa8741bf9e0383 fnv=7951f7fb4b33a9c3
idct8x8 331 s=8 bp=16 pf=0 blk=980013503fd2b0d9 din=c8a6259ce7a13383 fnv=2582dd0f35aa5959
idct8x8 332 s=8 bp=16 pf=1 blk=980013503fd2b0d9 din=1d9e140efde29783 fnv=ed20e90142c5e50d
idct8x8 333 s=8 bp=16 pf=2 blk=980013503fd2b0d9 din=2515bc54e6347783 fnv=f8446faa43b407d3
idct8x8 334 s=8 bp=16 pf=3 blk=980013503fd2b0d9 din=c4f144992445f1d8 fnv=be520c4504e2d354
idct8x8 335 s=8 bp=16 pf=4 blk=980013503fd2b0d9 din=55fa8741bf9e0383 fnv=f01771057bf1d77e
idct8x8 336 s=8 bp=17 pf=0 blk=07134bfcd146bce9 din=c8a6259ce7a13383 fnv=3f17d426fc2bd483
idct8x8 337 s=8 bp=17 pf=1 blk=07134bfcd146bce9 din=1d9e140efde29783 fnv=5962535069ae2ac3
idct8x8 338 s=8 bp=17 pf=2 blk=07134bfcd146bce9 din=2515bc54e6347783 fnv=a1e8dd5771dc8a43
idct8x8 339 s=8 bp=17 pf=3 blk=07134bfcd146bce9 din=c4f144992445f1d8 fnv=025b075a4e0eb155
idct8x8 340 s=8 bp=17 pf=4 blk=07134bfcd146bce9 din=55fa8741bf9e0383 fnv=be5b36819a277dc3
idct8x8 341 s=8 bp=18 pf=0 blk=c58fb8e7482fc579 din=c8a6259ce7a13383 fnv=851b63c36c0ee1f1
idct8x8 342 s=8 bp=18 pf=1 blk=c58fb8e7482fc579 din=1d9e140efde29783 fnv=913e6f8e143a7e85
idct8x8 343 s=8 bp=18 pf=2 blk=c58fb8e7482fc579 din=2515bc54e6347783 fnv=dcccaa3d53a44843
idct8x8 344 s=8 bp=18 pf=3 blk=c58fb8e7482fc579 din=c4f144992445f1d8 fnv=3d3ed4402fd66f55
idct8x8 345 s=8 bp=18 pf=4 blk=c58fb8e7482fc579 din=55fa8741bf9e0383 fnv=f93f03677bef3bc3
idct8x8 346 s=8 bp=19 pf=0 blk=05e11e9505568189 din=c8a6259ce7a13383 fnv=91be3af394329363
idct8x8 347 s=8 bp=19 pf=1 blk=05e11e9505568189 din=1d9e140efde29783 fnv=a6d09983003e37a3
idct8x8 348 s=8 bp=19 pf=2 blk=05e11e9505568189 din=2515bc54e6347783 fnv=39299a08f5e38623
idct8x8 349 s=8 bp=19 pf=3 blk=05e11e9505568189 din=c4f144992445f1d8 fnv=19670c23b8c27d75
idct8x8 350 s=8 bp=19 pf=4 blk=05e11e9505568189 din=55fa8741bf9e0383 fnv=35d498c266b48623
idct8x8 351 s=8 bp=20 pf=0 blk=6815e84bb20f7019 din=c8a6259ce7a13383 fnv=f2cf7c6a4352db63
idct8x8 352 s=8 bp=20 pf=1 blk=6815e84bb20f7019 din=1d9e140efde29783 fnv=07e1daf9af5e7fa3
idct8x8 353 s=8 bp=20 pf=2 blk=6815e84bb20f7019 din=2515bc54e6347783 fnv=9a3adb7fa503ce23
idct8x8 354 s=8 bp=20 pf=3 blk=6815e84bb20f7019 din=c4f144992445f1d8 fnv=7a784d9a67e2c575
idct8x8 355 s=8 bp=20 pf=4 blk=6815e84bb20f7019 din=55fa8741bf9e0383 fnv=96e5da3915d4ce23
idct8x8 356 s=8 bp=21 pf=0 blk=3a97fd3f5edfea29 din=c8a6259ce7a13383 fnv=ba55fb841bf6e763
idct8x8 357 s=8 bp=21 pf=1 blk=3a97fd3f5edfea29 din=1d9e140efde29783 fnv=cf685a1388028ba3
idct8x8 358 s=8 bp=21 pf=2 blk=3a97fd3f5edfea29 din=2515bc54e6347783 fnv=61c15a997da7da23
idct8x8 359 s=8 bp=21 pf=3 blk=3a97fd3f5edfea29 din=c4f144992445f1d8 fnv=41feccb44086d175
idct8x8 360 s=8 bp=21 pf=4 blk=3a97fd3f5edfea29 din=55fa8741bf9e0383 fnv=5e6c5952ee78da23
idct8x8 361 s=8 bp=22 pf=0 blk=7d1830aab14250b9 din=c8a6259ce7a13383 fnv=ed739d96ff9cf813
idct8x8 362 s=8 bp=22 pf=1 blk=7d1830aab14250b9 din=1d9e140efde29783 fnv=4cb73136fc64e653
idct8x8 363 s=8 bp=22 pf=2 blk=7d1830aab14250b9 din=2515bc54e6347783 fnv=5ce01c08a90597d3
idct8x8 364 s=8 bp=22 pf=3 blk=7d1830aab14250b9 din=c4f144992445f1d8 fnv=3fe33c959aa9daa5
idct8x8 365 s=8 bp=22 pf=4 blk=7d1830aab14250b9 din=55fa8741bf9e0383 fnv=05e485351323c453
idct8x8 366 s=8 bp=23 pf=0 blk=f9fbe92192127ac9 din=c8a6259ce7a13383 fnv=225b172084779083
idct8x8 367 s=8 bp=23 pf=1 blk=f9fbe92192127ac9 din=1d9e140efde29783 fnv=3ca59649f1f9e6c3
idct8x8 368 s=8 bp=23 pf=2 blk=f9fbe92192127ac9 din=2515bc54e6347783 fnv=852c2050fa284643
idct8x8 369 s=8 bp=23 pf=3 blk=f9fbe92192127ac9 din=c4f144992445f1d8 fnv=e59e4a53d65a6d55
idct8x8 370 s=8 bp=23 pf=4 blk=f9fbe92192127ac9 din=55fa8741bf9e0383 fnv=a19e797b227339c3
idct8x8 371 s=8 bp=24 pf=0 blk=c23ec08de96f0759 din=c8a6259ce7a13383 fnv=45a8418729476e13
idct8x8 372 s=8 bp=24 pf=1 blk=c23ec08de96f0759 din=1d9e140efde29783 fnv=a4ebd527260f5c53
idct8x8 373 s=8 bp=24 pf=2 blk=c23ec08de96f0759 din=2515bc54e6347783 fnv=b514bff8d2b00dd3
idct8x8 374 s=8 bp=24 pf=3 blk=c23ec08de96f0759 din=c4f144992445f1d8 fnv=9817e085c45450a5
idct8x8 375 s=8 bp=24 pf=4 blk=c23ec08de96f0759 din=55fa8741bf9e0383 fnv=5e1929253cce3a53
idct8x8 376 s=8 bp=25 pf=0 blk=49fd786b9ae3d169 din=c8a6259ce7a13383 fnv=f4e01b70916bd483
idct8x8 377 s=8 bp=25 pf=1 blk=49fd786b9ae3d169 din=1d9e140efde29783 fnv=0f2a9a99feee2ac3
idct8x8 378 s=8 bp=25 pf=2 blk=49fd786b9ae3d169 din=2515bc54e6347783 fnv=57b124a1071c8a43
idct8x8 379 s=8 bp=25 pf=3 blk=49fd786b9ae3d169 din=c4f144992445f1d8 fnv=b8234ea3e34eb155
idct8x8 380 s=8 bp=25 pf=4 blk=49fd786b9ae3d169 din=55fa8741bf9e0383 fnv=74237dcb2f677dc3
idct8x8 381 s=8 bp=26 pf=0 blk=5e38d848e40f05f9 din=c8a6259ce7a13383 fnv=da1f844d33824283
idct8x8 382 s=8 bp=26 pf=1 blk=5e38d848e40f05f9 din=1d9e140efde29783 fnv=f46a0376a10498c3
idct8x8 383 s=8 bp=26 pf=2 blk=5e38d848e40f05f9 din=2515bc54e6347783 fnv=3cf08d7da932f843
idct8x8 384 s=8 bp=26 pf=3 blk=5e38d848e40f05f9 din=c4f144992445f1d8 fnv=9d62b78085651f55
idct8x8 385 s=8 bp=26 pf=4 blk=5e38d848e40f05f9 din=55fa8741bf9e0383 fnv=5962e6a7d17debc3
idct8x8 386 s=8 bp=27 pf=0 blk=d296cb611168d109 din=c8a6259ce7a13383 fnv=c3b971db30839e63
idct8x8 387 s=8 bp=27 pf=1 blk=d296cb611168d109 din=1d9e140efde29783 fnv=d8cbd06a9c8f42a3
idct8x8 388 s=8 bp=27 pf=2 blk=d296cb611168d109 din=2515bc54e6347783 fnv=6b24d0f092349123
idct8x8 389 s=8 bp=27 pf=3 blk=d296cb611168d109 din=c4f144992445f1d8 fnv=4b62430b55138875
idct8x8 390 s=8 bp=27 pf=4 blk=d296cb611168d109 din=55fa8741bf9e0383 fnv=67cfcfaa03059123
idct8x8 391 s=8 bp=28 pf=0 blk=949c81446c7f2899 din=c8a6259ce7a13383 fnv=827f0117fc2a6101
idct8x8 392 s=8 bp=28 pf=1 blk=949c81446c7f2899 din=1d9e140efde29783 fnv=f3e4b8d94f996d65
idct8x8 393 s=8 bp=28 pf=2 blk=949c81446c7f2899 din=2515bc54e6347783 fnv=becceacf36a92a23
idct8x8 394 s=8 bp=28 pf=3 blk=949c81446c7f2899 din=c4f144992445f1d8 fnv=9f0a5ce9f9882175
idct8x8 395 s=8 bp=28 pf=4 blk=949c81446c7f2899 din=55fa8741bf9e0383 fnv=bb77e988a77a2a23
idct8x8 396 s=8 bp=29 pf=0 blk=dd45a5b8f562e3a9 din=c8a6259ce7a13383 fnv=64a7ad4ff1fb4763
idct8x8 397 s=8 bp=29 pf=1 blk=dd45a5b8f562e3a9 din=1d9e140efde29783 fnv=79ba0bdf5e06eba3
idct8x8 398 s=8 bp=29 pf=2 blk=dd45a5b8f562e3a9 din=2515bc54e6347783 fnv=0c130c6553ac3a23
idct8x8 399 s=8 bp=29 pf=3 blk=dd45a5b8f562e3a9 din=c4f144992445f1d8 fnv=ec507e80168b3175
idct8x8 400 s=8 bp=29 pf=4 blk=dd45a5b8f562e3a9 din=55fa8741bf9e0383 fnv=08be0b1ec47d3a23
idct8x8 401 s=8 bp=30 pf=0 blk=4c99fa900409ee39 din=c8a6259ce7a13383 fnv=4f5647729301a36d
idct8x8 402 s=8 bp=30 pf=1 blk=4c99fa900409ee39 din=1d9e140efde29783 fnv=8da0ebb587cd4959
idct8x8 403 s=8 bp=30 pf=2 blk=4c99fa900409ee39 din=2515bc54e6347783 fnv=e9a859f2556627d3
idct8x8 404 s=8 bp=30 pf=3 blk=4c99fa900409ee39 din=c4f144992445f1d8 fnv=2a8dd55087d37c95
idct8x8 405 s=8 bp=30 pf=4 blk=4c99fa900409ee39 din=55fa8741bf9e0383 fnv=92acc31ebf845453
idct8x8 406 s=8 bp=31 pf=0 blk=c6be1884cf5c9c49 din=c8a6259ce7a13383 fnv=8621704e82a21783
idct8x8 407 s=8 bp=31 pf=1 blk=c6be1884cf5c9c49 din=1d9e140efde29783 fnv=a06bef77f0246dc3
idct8x8 408 s=8 bp=31 pf=2 blk=c6be1884cf5c9c49 din=2515bc54e6347783 fnv=e8f2797ef852cd43
idct8x8 409 s=8 bp=31 pf=3 blk=c6be1884cf5c9c49 din=c4f144992445f1d8 fnv=4964a381d484f455
idct8x8 410 s=8 bp=31 pf=4 blk=c6be1884cf5c9c49 din=55fa8741bf9e0383 fnv=0564d2a9209dc0c3
idct8x8 411 s=8 bp=32 pf=0 blk=49a98e15179bccd9 din=c8a6259ce7a13383 fnv=c1558b21383f8235
idct8x8 412 s=8 bp=32 pf=1 blk=49a98e15179bccd9 din=1d9e140efde29783 fnv=25ef2557578e0f11
idct8x8 413 s=8 bp=32 pf=2 blk=49a98e15179bccd9 din=2515bc54e6347783 fnv=7303154afdcf47d3
idct8x8 414 s=8 bp=32 pf=3 blk=49a98e15179bccd9 din=c4f144992445f1d8 fnv=560635d7ef738aa5
idct8x8 415 s=8 bp=32 pf=4 blk=49a98e15179bccd9 din=55fa8741bf9e0383 fnv=1c077e7767ed7453
idct8x8 416 s=8 bp=33 pf=0 blk=07e8dfb6fd5b78e9 din=c8a6259ce7a13383 fnv=84219fc77ce27283
idct8x8 417 s=8 bp=33 pf=1 blk=07e8dfb6fd5b78e9 din=1d9e140efde29783 fnv=9e6c1ef0ea64c8c3
idct8x8 418 s=8 bp=33 pf=2 blk=07e8dfb6fd5b78e9 din=2515bc54e6347783 fnv=e6f2a8f7f2932843
idct8x8 419 s=8 bp=33 pf=3 blk=07e8dfb6fd5b78e9 din=c4f144992445f1d8 fnv=4764d2facec54f55
idct8x8 420 s=8 bp=33 pf=4 blk=07e8dfb6fd5b78e9 din=55fa8741bf9e0383 fnv=036502221ade1bc3
idct8x8 421 s=8 bp=34 pf=0 blk=e08a3f3111a1a179 din=c8a6259ce7a13383 fnv=902528301f711545
idct8x8 422 s=8 bp=34 pf=1 blk=e08a3f3111a1a179 din=1d9e140efde29783 fnv=e79df84833c9ac31
idct8x8 423 s=8 bp=34 pf=2 blk=e08a3f3111a1a179 din=2515bc54e6347783 fnv=d9a8208c9b752a43
idct8x8 424 s=8 bp=34 pf=3 blk=e08a3f3111a1a179 din=c4f144992445f1d8 fnv=3a1a4a8f77a75155
idct8x8 425 s=8 bp=34 pf=4 blk=e08a3f3111a1a179 din=55fa8741bf9e0383 fnv=e3b2a232741bb412
idct8x8 426 s=8 bp=35 pf=0 blk=311f96d36a157d89 din=c8a6259ce7a13383 fnv=62d907080c033163
idct8x8 427 s=8 bp=35 pf=1 blk=311f96d36a157d89 din=1d9e140efde29783 fnv=77eb6597780ed5a3
idct8x8 428 s=8 bp=35 pf=2 blk=311f96d36a157d89 din=2515bc54e6347783 fnv=0a44661d6db42423
idct8x8 429 s=8 bp=35 pf=3 blk=311f96d36a157d89 din=c4f144992445f1d8 fnv=ea81d83830931b75
idct8x8 430 s=8 bp=35 pf=4 blk=311f96d36a157d89 din=55fa8741bf9e0383 fnv=06ef64d6de852423
idct8x8 431 s=8 bp=36 pf=0 blk=d5bb006d86760c19 din=c8a6259ce7a13383 fnv=14e07fd6bacd5363
idct8x8 432 s=8 bp=36 pf=1 blk=d5bb006d86760c19 din=1d9e140efde29783 fnv=29f2de6626d8f7a3
idct8x8 433 s=8 bp=36 pf=2 blk=d5bb006d86760c19 din=2515bc54e6347783 fnv=bc4bdeec1c7e4623
idct8x8 434 s=8 bp=36 pf=3 blk=d5bb006d86760c19 din=c4f144992445f1d8 fnv=9c895106df5d3d75
idct8x8 435 s=8 bp=36 pf=4 blk=d5bb006d86760c19 din=55fa8741bf9e0383 fnv=b8f6dda58d4f4623
idct8x8 436 s=8 bp=37 pf=0 blk=3e992cf138a10829 din=c8a6259ce7a13383 fnv=294632f4b040df63
idct8x8 437 s=8 bp=37 pf=1 blk=3e992cf138a10829 din=1d9e140efde29783 fnv=3e5891841c4c83a3
idct8x8 438 s=8 bp=37 pf=2 blk=3e992cf138a10829 din=2515bc54e6347783 fnv=d0b1920a11f1d223
idct8x8 439 s=8 bp=37 pf=3 blk=3e992cf138a10829 din=c4f144992445f1d8 fnv=b0ef0424d4d0c975
idct8x8 440 s=8 bp=37 pf=4 blk=3e992cf138a10829 din=55fa8741bf9e0383 fnv=cd5c90c382c2d223
idct8x8 441 s=8 bp=38 pf=0 blk=546254fd75cbbeb9 din=c8a6259ce7a13383 fnv=2bc94f39b49b5c13
idct8x8 442 s=8 bp=38 pf=1 blk=546254fd75cbbeb9 din=1d9e140efde29783 fnv=8b0ce2d9b1634a53
idct8x8 443 s=8 bp=38 pf=2 blk=546254fd75cbbeb9 din=2515bc54e6347783 fnv=9b35cdab5e03fbd3
idct8x8 444 s=8 bp=38 pf=3 blk=546254fd75cbbeb9 din=c4f144992445f1d8 fnv=7e38ee384fa83ea5
idct8x8 445 s=8 bp=38 pf=4 blk=546254fd75cbbeb9 din=55fa8741bf9e0383 fnv=443a36d7c8222853
idct8x8 446 s=8 bp=39 pf=0 blk=34acc7103cbaf6c9 din=c8a6259ce7a13383 fnv=f6bed9fa497f4683
idct8x8 447 s=8 bp=39 pf=1 blk=34acc7103cbaf6c9 din=1d9e140efde29783 fnv=11095923b7019cc3
idct8x8 448 s=8 bp=39 pf=2 blk=34acc7103cbaf6c9 din=2515bc54e6347783 fnv=598fe32abf2ffc43
idct8x8 449 s=8 bp=39 pf=3 blk=34acc7103cbaf6c9 din=c4f144992445f1d8 fnv=ba020d2d9b622355
idct8x8 450 s=8 bp=39 pf=4 blk=34acc7103cbaf6c9 din=55fa8741bf9e0383 fnv=76023c54e77aefc3
idct8x8 451 s=8 bp=40 pf=0 blk=aa6048d8b2f51559 din=c8a6259ce7a13383 fnv=ad6f3171ba990413
idct8x8 452 s=8 bp=40 pf=1 blk=aa6048d8b2f51559 din=1d9e140efde29783 fnv=0cb2c511b760f253
idct8x8 453 s=8 bp=40 pf=2 blk=aa6048d8b2f51559 din=2515bc54e6347783 fnv=1cdbafe36401a3d3
idct8x8 454 s=8 bp=40 pf=3 blk=aa6048d8b2f51559 din=c4f144992445f1d8 fnv=ffded07055a5e6a5
idct8x8 455 s=8 bp=40 pf=4 blk=aa6048d8b2f51559 din=55fa8741bf9e0383 fnv=c5e0190fce1fd053
idct8x8 456 s=8 bp=41 pf=0 blk=382c98f5225a8d69 din=c8a6259ce7a13383 fnv=4725a923affdaa83
idct8x8 457 s=8 bp=41 pf=1 blk=382c98f5225a8d69 din=1d9e140efde29783 fnv=6170284d1d8000c3
idct8x8 458 s=8 bp=41 pf=2 blk=382c98f5225a8d69 din=2515bc54e6347783 fnv=a9f6b25425ae6043
idct8x8 459 s=8 bp=41 pf=3 blk=382c98f5225a8d69 din=c4f144992445f1d8 fnv=0a68dc5701e08755
idct8x8 460 s=8 bp=41 pf=4 blk=382c98f5225a8d69 din=55fa8741bf9e0383 fnv=c6690b7e4df953c3
idct8x8 461 s=8 bp=42 pf=0 blk=a329897f3c32e1f9 din=c8a6259ce7a13383 fnv=c2174270ce5d3e83
idct8x8 462 s=8 bp=42 pf=1 blk=a329897f3c32e1f9 din=1d9e140efde29783 fnv=dc61c19a3bdf94c3
idct8x8 463 s=8 bp=42 pf=2 blk=a329897f3c32e1f9 din=2515bc54e6347783 fnv=24e84ba1440df443
idct8x8 464 s=8 bp=42 pf=3 blk=a329897f3c32e1f9 din=c4f144992445f1d8 fnv=855a75a420401b55
idct8x8 465 s=8 bp=42 pf=4 blk=a329897f3c32e1f9 din=55fa8741bf9e0383 fnv=415aa4cb6c58e7c3
idct8x8 466 s=8 bp=43 pf=0 blk=e31264c94c39cf09 din=c8a6259ce7a13383 fnv=20f9ec4147ffb263
idct8x8 467 s=8 bp=43 pf=1 blk=e31264c94c39cf09 din=1d9e140efde29783 fnv=360c4ad0b40b56a3
idct8x8 468 s=8 bp=43 pf=2 blk=e31264c94c39cf09 din=2515bc54e6347783 fnv=c8654b56a9b0a523
idct8x8 469 s=8 bp=43 pf=3 blk=e31264c94c39cf09 din=c4f144992445f1d8 fnv=a8a2bd716c8f9c75
idct8x8 470 s=8 bp=43 pf=4 blk=e31264c94c39cf09 din=55fa8741bf9e0383 fnv=c5104a101a81a523
idct8x8 471 s=8 bp=44 pf=0 blk=81308214f457c499 din=c8a6259ce7a13383 fnv=7d71d6e872dacbc5
idct8x8 472 s=8 bp=44 pf=1 blk=81308214f457c499 din=1d9e140efde29783 fnv=4e3164b0486bebe1
idct8x8 473 s=8 bp=44 pf=2 blk=81308214f457c499 din=2515bc54e6347783 fnv=4ba03b65400e3623
idct8x8 474 s=8 bp=44 pf=3 blk=81308214f457c499 din=c4f144992445f1d8 fnv=2bddad8002ed2d75
idct8x8 475 s=8 bp=44 pf=4 blk=81308214f457c499 din=55fa8741bf9e0383 fnv=109f94fa35b62a2c
idct8x8 476 s=8 bp=45 pf=0 blk=5bc09a85cd209fa9 din=c8a6259ce7a13383 fnv=47e8e9002b508f63
idct8x8 477 s=8 bp=45 pf=1 blk=5bc09a85cd209fa9 din=1d9e140efde29783 fnv=5cfb478f975c33a3
idct8x8 478 s=8 bp=45 pf=2 blk=5bc09a85cd209fa9 din=2515bc54e6347783 fnv=ef5448158d018223
idct8x8 479 s=8 bp=45 pf=3 blk=5bc09a85cd209fa9 din=c4f144992445f1d8 fnv=cf91ba304fe07975
idct8x8 480 s=8 bp=45 pf=4 blk=5bc09a85cd209fa9 din=55fa8741bf9e0383 fnv=ebff46cefdd28223
idct8x8 481 s=8 bp=46 pf=0 blk=853e9add072cca39 din=c8a6259ce7a13383 fnv=f95e2f7416f9b499
idct8x8 482 s=8 bp=46 pf=1 blk=853e9add072cca39 din=1d9e140efde29783 fnv=a1d0dd7b547e8f2d
idct8x8 483 s=8 bp=46 pf=2 blk=853e9add072cca39 din=2515bc54e6347783 fnv=f9942e560e1f85d3
idct8x8 484 s=8 bp=46 pf=3 blk=853e9add072cca39 din=c4f144992445f1d8 fnv=dc974ee2ffc3c8a5
idct8x8 485 s=8 bp=46 pf=4 blk=853e9add072cca39 din=55fa8741bf9e0383 fnv=a2989782783db253
idct8x8 486 s=8 bp=47 pf=0 blk=11dbc6982eb49849 din=c8a6259ce7a13383 fnv=925d40d91154e583
idct8x8 487 s=8 bp=47 pf=1 blk=11dbc6982eb49849 din=1d9e140efde29783 fnv=aca7c0027ed73bc3
idct8x8 488 s=8 bp=47 pf=2 blk=11dbc6982eb49849 din=2515bc54e6347783 fnv=f52e4a0987059b43
idct8x8 489 s=8 bp=47 pf=3 blk=11dbc6982eb49849 din=c4f144992445f1d8 fnv=55a0740c6337c255
idct8x8 490 s=8 bp=47 pf=4 blk=11dbc6982eb49849 din=55fa8741bf9e0383 fnv=11a0a333af508ec3
idct8x8 491 s=8 bp=48 pf=0 blk=8139aad7fab8dad9 din=c8a6259ce7a13383 fnv=328ca77b9c00f6d1
idct8x8 492 s=8 bp=48 pf=1 blk=8139aad7fab8dad9 din=1d9e140efde29783 fnv=e2dcb682be0c25f5
idct8x8 493 s=8 bp=48 pf=2 blk=8139aad7fab8dad9 din=2515bc54e6347783 fnv=af46646007663fd3
idct8x8 494 s=8 bp=48 pf=3 blk=8139aad7fab8dad9 din=c4f144992445f1d8 fnv=54230822bbf5042f
idct8x8 495 s=8 bp=48 pf=4 blk=8139aad7fab8dad9 din=55fa8741bf9e0383 fnv=584acd8c71846c53
idct8x8 496 s=8 bp=49 pf=0 blk=9b6d9019d064d6e9 din=c8a6259ce7a13383 fnv=b713cab9eedba083
idct8x8 497 s=8 bp=49 pf=1 blk=9b6d9019d064d6e9 din=1d9e140efde29783 fnv=d15e49e35c5df6c3
idct8x8 498 s=8 bp=49 pf=2 blk=9b6d9019d064d6e9 din=2515bc54e6347783 fnv=19e4d3ea648c5643
idct8x8 499 s=8 bp=49 pf=3 blk=9b6d9019d064d6e9 din=c4f144992445f1d8 fnv=7a56fded40be7d55
idct8x8 500 s=8 bp=49 pf=4 blk=9b6d9019d064d6e9 din=55fa8741bf9e0383 fnv=36572d148cd749c3
idct8x8 501 s=8 bp=50 pf=0 blk=15d995322fa94f79 din=c8a6259ce7a13383 fnv=b4f0e7c0f824e571
idct8x8 502 s=8 bp=50 pf=1 blk=15d995322fa94f79 din=1d9e140efde29783 fnv=e2b68e13636d0f85
idct8x8 503 s=8 bp=50 pf=2 blk=15d995322fa94f79 din=2515bc54e6347783 fnv=c992f8b732b4ce43
idct8x8 504 s=8 bp=50 pf=3 blk=15d995322fa94f79 din=c4f144992445f1d8 fnv=2a0522ba0ee6f555
idct8x8 505 s=8 bp=50 pf=4 blk=15d995322fa94f79 din=55fa8741bf9e0383 fnv=525bd8d55a3d2568
idct8x8 506 s=8 bp=51 pf=0 blk=944f9f17ea57fb89 din=c8a6259ce7a13383 fnv=fb1291e546116b63
idct8x8 507 s=8 bp=51 pf=1 blk=944f9f17ea57fb89 din=1d9e140efde29783 fnv=1024f074b21d0fa3
idct8x8 508 s=8 bp=51 pf=2 blk=944f9f17ea57fb89 din=2515bc54e6347783 fnv=a27df0faa7c25e23
idct8x8 509 s=8 bp=51 pf=3 blk=944f9f17ea57fb89 din=c4f144992445f1d8 fnv=82bb63156aa15575
idct8x8 510 s=8 bp=51 pf=4 blk=944f9f17ea57fb89 din=55fa8741bf9e0383 fnv=9f28efb418935e23
idct8x8 511 s=8 bp=52 pf=0 blk=a345451a21065a19 din=c8a6259ce7a13383 fnv=56311b0709f4a363
idct8x8 512 s=8 bp=52 pf=1 blk=a345451a21065a19 din=1d9e140efde29783 fnv=6b437996760047a3
idct8x8 513 s=8 bp=52 pf=2 blk=a345451a21065a19 din=2515bc54e6347783 fnv=fd9c7a1c6ba59623
idct8x8 514 s=8 bp=52 pf=3 blk=a345451a21065a19 din=c4f144992445f1d8 fnv=ddd9ec372e848d75
idct8x8 515 s=8 bp=52 pf=4 blk=a345451a21065a19 din=55fa8741bf9e0383 fnv=fa4778d5dc769623
idct8x8 516 s=8 bp=53 pf=0 blk=82a48c3ae920c429 din=c8a6259ce7a13383 fnv=f15f75276210a763
idct8x8 517 s=8 bp=53 pf=1 blk=82a48c3ae920c429 din=1d9e140efde29783 fnv=0671d3b6ce1c4ba3
idct8x8 518 s=8 bp=53 pf=2 blk=82a48c3ae920c429 din=2515bc54e6347783 fnv=98cad43cc3c19a23
idct8x8 519 s=8 bp=53 pf=3 blk=82a48c3ae920c429 din=c4f144992445f1d8 fnv=7908465786a09175
idct8x8 520 s=8 bp=53 pf=4 blk=82a48c3ae920c429 din=55fa8741bf9e0383 fnv=9575d2f634929a23
idct8x8 521 s=8 bp=54 pf=0 blk=af822371da009ab9 din=c8a6259ce7a13383 fnv=b1fbbe9968238e13
idct8x8 522 s=8 bp=54 pf=1 blk=af822371da009ab9 din=1d9e140efde29783 fnv=113f523964eb7c53
idct8x8 523 s=8 bp=54 pf=2 blk=af822371da009ab9 din=2515bc54e6347783 fnv=21683d0b118c2dd3
idct8x8 524 s=8 bp=54 pf=3 blk=af822371da009ab9 din=c4f144992445f1d8 fnv=046b5d98033070a5
idct8x8 525 s=8 bp=54 pf=4 blk=af822371da009ab9 din=55fa8741bf9e0383 fnv=ca6ca6377baa5a53
idct8x8 526 s=8 bp=55 pf=0 blk=ec456b07826ab4c9 din=c8a6259ce7a13383 fnv=982b1011f4bc0683
idct8x8 527 s=8 bp=55 pf=1 blk=ec456b07826ab4c9 din=1d9e140efde29783 fnv=b2758f3b623e5cc3
idct8x8 528 s=8 bp=55 pf=2 blk=ec456b07826ab4c9 din=2515bc54e6347783 fnv=fafc19426a6cbc43
idct8x8 529 s=8 bp=55 pf=3 blk=ec456b07826ab4c9 din=c4f144992445f1d8 fnv=5b6e4345469ee355
idct8x8 530 s=8 bp=55 pf=4 blk=ec456b07826ab4c9 din=55fa8741bf9e0383 fnv=176e726c92b7afc3
idct8x8 531 s=8 bp=56 pf=0 blk=ecb992357f9eb159 din=c8a6259ce7a13383 fnv=e20e93837491fa13
idct8x8 532 s=8 bp=56 pf=1 blk=ecb992357f9eb159 din=1d9e140efde29783 fnv=415227237159e853
idct8x8 533 s=8 bp=56 pf=2 blk=ecb992357f9eb159 din=2515bc54e6347783 fnv=517b11f51dfa99d3
idct8x8 534 s=8 bp=56 pf=3 blk=ecb992357f9eb159 din=c4f144992445f1d8 fnv=347e32820f9edca5
idct8x8 535 s=8 bp=56 pf=4 blk=ecb992357f9eb159 din=55fa8741bf9e0383 fnv=fa7f7b218818c653
idct8x8 536 s=8 bp=57 pf=0 blk=dd31860efc0d6b69 din=c8a6259ce7a13383 fnv=a3430aceaa91d483
idct8x8 537 s=8 bp=57 pf=1 blk=dd31860efc0d6b69 din=1d9e140efde29783 fnv=bd8d89f818142ac3
idct8x8 538 s=8 bp=57 pf=2 blk=dd31860efc0d6b69 din=2515bc54e6347783 fnv=061413ff20428a43
idct8x8 539 s=8 bp=57 pf=3 blk=dd31860efc0d6b69 din=c4f144992445f1d8 fnv=66863e01fc74b155
idct8x8 540 s=8 bp=57 pf=4 blk=dd31860efc0d6b69 din=55fa8741bf9e0383 fnv=22866d29488d7dc3
idct8x8 541 s=8 bp=58 pf=0 blk=5d2a8d5ee6680ff9 din=c8a6259ce7a13383 fnv=84930b09711cfc83
idct8x8 542 s=8 bp=58 pf=1 blk=5d2a8d5ee6680ff9 din=1d9e140efde29783 fnv=9edd8a32de9f52c3
idct8x8 543 s=8 bp=58 pf=2 blk=5d2a8d5ee6680ff9 din=2515bc54e6347783 fnv=e7641439e6cdb243
idct8x8 544 s=8 bp=58 pf=3 blk=5d2a8d5ee6680ff9 din=c4f144992445f1d8 fnv=47d63e3cc2ffd955
idct8x8 545 s=8 bp=58 pf=4 blk=5d2a8d5ee6680ff9 din=55fa8741bf9e0383 fnv=03d66d640f18a5c3
idct8x8 546 s=8 bp=59 pf=0 blk=a169fa708dfacb09 din=c8a6259ce7a13383 fnv=acacd6a4a4953d63
idct8x8 547 s=8 bp=59 pf=1 blk=a169fa708dfacb09 din=1d9e140efde29783 fnv=c1bf353410a0e1a3
idct8x8 548 s=8 bp=59 pf=2 blk=a169fa708dfacb09 din=2515bc54e6347783 fnv=541835ba06463023
idct8x8 549 s=8 bp=59 pf=3 blk=a169fa708dfacb09 din=c4f144992445f1d8 fnv=3455a7d4c9252775
idct8x8 550 s=8 bp=59 pf=4 blk=a169fa708dfacb09 din=55fa8741bf9e0383 fnv=50c3347377173023
idct8x8 551 s=8 bp=60 pf=0 blk=e045a9eae3dd9299 din=c8a6259ce7a13383 fnv=e5a81bc0ed564a25
idct8x8 552 s=8 bp=60 pf=1 blk=e045a9eae3dd9299 din=1d9e140efde29783 fnv=d4164809771d6b41
idct8x8 553 s=8 bp=60 pf=2 blk=e045a9eae3dd9299 din=2515bc54e6347783 fnv=7607f0f741445e23
idct8x8 554 s=8 bp=60 pf=3 blk=e045a9eae3dd9299 din=c4f144992445f1d8 fnv=6e207701e0e4b7fa
idct8x8 555 s=8 bp=60 pf=4 blk=e045a9eae3dd9299 din=55fa8741bf9e0383 fnv=72b2efb0b2155e23
idct8x8 556 s=8 bp=61 pf=0 blk=3f273e62990a3da9 din=c8a6259ce7a13383 fnv=a8d5c6b9ff09c163
idct8x8 557 s=8 bp=61 pf=1 blk=3f273e62990a3da9 din=1d9e140efde29783 fnv=bde825496b1565a3
idct8x8 558 s=8 bp=61 pf=2 blk=3f273e62990a3da9 din=2515bc54e6347783 fnv=504125cf60bab423
idct8x8 559 s=8 bp=61 pf=3 blk=3f273e62990a3da9 din=c4f144992445f1d8 fnv=307e97ea2399ab75
idct8x8 560 s=8 bp=61 pf=4 blk=3f273e62990a3da9 din=55fa8741bf9e0383 fnv=4cec2488d18bb423
idct8x8 561 s=8 bp=62 pf=0 blk=759c43cffa8ab839 din=c8a6259ce7a13383 fnv=80769ea49aab3349
idct8x8 562 s=8 bp=62 pf=1 blk=759c43cffa8ab839 din=1d9e140efde29783 fnv=c19a182551d50f6d
idct8x8 563 s=8 bp=62 pf=2 blk=759c43cffa8ab839 din=2515bc54e6347783 fnv=8598f9b60b7177d3
idct8x8 564 s=8 bp=62 pf=3 blk=759c43cffa8ab839 din=c4f144992445f1d8 fnv=689c1a42fd15baa5
idct8x8 565 s=8 bp=62 pf=4 blk=759c43cffa8ab839 din=55fa8741bf9e0383 fnv=2e9d62e2758fa453
idct8x8 566 s=8 bp=63 pf=0 blk=f9705fdcfbf35649 din=c8a6259ce7a13383 fnv=990ff79e7032ec83
idct8x8 567 s=8 bp=63 pf=1 blk=f9705fdcfbf35649 din=1d9e140efde29783 fnv=b35a76c7ddb542c3
idct8x8 568 s=8 bp=63 pf=2 blk=f9705fdcfbf35649 din=2515bc54e6347783 fnv=fbe100cee5e3a243
idct8x8 569 s=8 bp=63 pf=3 blk=f9705fdcfbf35649 din=c4f144992445f1d8 fnv=5c532ad1c215c955
idct8x8 570 s=8 bp=63 pf=4 blk=f9705fdcfbf35649 din=55fa8741bf9e0383 fnv=185359f90e2e95c3
idct8x8 571 s=8 bp=64 pf=0 blk=634fd2c48065f6d9 din=c8a6259ce7a13383 fnv=7478b8e9ecad6741
idct8x8 572 s=8 bp=64 pf=1 blk=634fd2c48065f6d9 din=1d9e140efde29783 fnv=0d56470a40940135
idct8x8 573 s=8 bp=64 pf=2 blk=634fd2c48065f6d9 din=2515bc54e6347783 fnv=1bb6a75718a023d3
idct8x8 574 s=8 bp=64 pf=3 blk=634fd2c48065f6d9 din=c4f144992445f1d8 fnv=feb9c7e40a4466a5
idct8x8 575 s=8 bp=64 pf=4 blk=634fd2c48065f6d9 din=55fa8741bf9e0383 fnv=c4bb108382be5053
idct8x8 576 s=8 bp=65 pf=0 blk=85f0c70ac6bd92e9 din=c8a6259ce7a13383 fnv=b67f5fd1fb513e83
idct8x8 577 s=8 bp=65 pf=1 blk=85f0c70ac6bd92e9 din=1d9e140efde29783 fnv=d0c9defb68d394c3
idct8x8 578 s=8 bp=65 pf=2 blk=85f0c70ac6bd92e9 din=2515bc54e6347783 fnv=195069027101f443
idct8x8 579 s=8 bp=65 pf=3 blk=85f0c70ac6bd92e9 din=c4f144992445f1d8 fnv=79c293054d341b55
idct8x8 580 s=8 bp=65 pf=4 blk=85f0c70ac6bd92e9 din=55fa8741bf9e0383 fnv=35c2c22c994ce7c3
idct8x8 581 s=8 bp=66 pf=0 blk=2e6af07b2e3f2b79 din=c8a6259ce7a13383 fnv=88c5102629ab0a71
idct8x8 582 s=8 bp=66 pf=1 blk=2e6af07b2e3f2b79 din=1d9e140efde29783 fnv=efb4e69fa7a7bc85
idct8x8 583 s=8 bp=66 pf=2 blk=2e6af07b2e3f2b79 din=2515bc54e6347783 fnv=5abec0209c02c443
idct8x8 584 s=8 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=099448edb4206330
idct8x8 585 s=8 bp=66 pf=4 blk=2e6af07b2e3f2b79 din=55fa8741bf9e0383 fnv=11de7f8f0d7d43cc
idct8x8 586 s=8 bp=67 pf=0 blk=d253bcbd69b24e43 din=c8a6259ce7a13383 fnv=ab1431083c81fb43
idct8x8 587 s=8 bp=67 pf=1 blk=d253bcbd69b24e43 din=1d9e140efde29783 fnv=e05f6a32b179706b
idct8x8 588 s=8 bp=67 pf=2 blk=d253bcbd69b24e43 din=2515bc54e6347783 fnv=c14f8ef483e25b85
idct8x8 589 s=8 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=6e03e00081f05bfc
idct8x8 590 s=8 bp=67 pf=4 blk=d253bcbd69b24e43 din=55fa8741bf9e0383 fnv=7d6955c71d94ae24
idct8x8 591 s=8 bp=68 pf=0 blk=2dd256a2754ab103 din=c8a6259ce7a13383 fnv=c956305252ccbced
idct8x8 592 s=8 bp=68 pf=1 blk=2dd256a2754ab103 din=1d9e140efde29783 fnv=6c78437b0812fdc1
idct8x8 593 s=8 bp=68 pf=2 blk=2dd256a2754ab103 din=2515bc54e6347783 fnv=733eeb6204850129
idct8x8 594 s=8 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=8292e69eeabf9fb4
idct8x8 595 s=8 bp=68 pf=4 blk=2dd256a2754ab103 din=55fa8741bf9e0383 fnv=3feebe77e0e6398f
idct8x8 596 s=8 bp=69 pf=0 blk=bf192ffc473659f3 din=c8a6259ce7a13383 fnv=67d675d80fabdfec
idct8x8 597 s=8 bp=69 pf=1 blk=bf192ffc473659f3 din=1d9e140efde29783 fnv=529cbd1fba36682c
idct8x8 598 s=8 bp=69 pf=2 blk=bf192ffc473659f3 din=2515bc54e6347783 fnv=f2a3f6168b332d2c
idct8x8 599 s=8 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=b39908b10cc762a2
idct8x8 600 s=8 bp=69 pf=4 blk=bf192ffc473659f3 din=55fa8741bf9e0383 fnv=587b56d0b4bb596c
idct8x8 601 s=8 bp=70 pf=0 blk=18dac6c8bc160389 din=c8a6259ce7a13383 fnv=c3d517deb939db43
idct8x8 602 s=8 bp=70 pf=1 blk=18dac6c8bc160389 din=1d9e140efde29783 fnv=1d9e140efde29783
idct8x8 603 s=8 bp=70 pf=2 blk=18dac6c8bc160389 din=2515bc54e6347783 fnv=34f5b5caae78a403
idct8x8 604 s=8 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=553cd667bc662115
idct8x8 605 s=8 bp=70 pf=4 blk=18dac6c8bc160389 din=55fa8741bf9e0383 fnv=adefcecebab60b03
idct8x8 606 s=8 bp=71 pf=0 blk=ebcba964616dcc03 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct8x8 607 s=8 bp=71 pf=1 blk=ebcba964616dcc03 din=1d9e140efde29783 fnv=e2f0a4c6552389c3
idct8x8 608 s=8 bp=71 pf=2 blk=ebcba964616dcc03 din=2515bc54e6347783 fnv=2b772ecd5d51e943
idct8x8 609 s=8 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=8be958d039841055
idct8x8 610 s=8 bp=71 pf=4 blk=ebcba964616dcc03 din=55fa8741bf9e0383 fnv=47e987f7859cdcc3
idct8x8 611 s=8 bp=72 pf=0 blk=fc7ff9f051dcef43 din=c8a6259ce7a13383 fnv=ec4dd439f035d32e
idct8x8 612 s=8 bp=72 pf=1 blk=fc7ff9f051dcef43 din=1d9e140efde29783 fnv=1cd48d234799b594
idct8x8 613 s=8 bp=72 pf=2 blk=fc7ff9f051dcef43 din=2515bc54e6347783 fnv=b121271ce22ae70f
idct8x8 614 s=8 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=85ed15aa2b0f1254
idct8x8 615 s=8 bp=72 pf=4 blk=fc7ff9f051dcef43 din=55fa8741bf9e0383 fnv=b786a3f7acb14b87
idct8x8 616 s=8 bp=73 pf=0 blk=0c353349954f6741 din=c8a6259ce7a13383 fnv=6046952a1f6d0041
idct8x8 617 s=8 bp=73 pf=1 blk=0c353349954f6741 din=1d9e140efde29783 fnv=e50c7eb94fd2a281
idct8x8 618 s=8 bp=73 pf=2 blk=0c353349954f6741 din=2515bc54e6347783 fnv=ee9aa9fe6218c501
idct8x8 619 s=8 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=f4fe7d52333a12ab
idct8x8 620 s=8 bp=73 pf=4 blk=0c353349954f6741 din=55fa8741bf9e0383 fnv=58eba6f9452c8e01
idct8x8 621 s=1 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 622 s=1 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=03af0e3d18c824dd
idct8x8 623 s=1 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=cd6bbe8bafa28ac3
idct8x8 624 s=1 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=925eecf2daab0ff3
idct8x8 625 s=1 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=7b260e36ed79c49a
idct8x8 626 s=1 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=cb5d595fa479ed83
idct8x8 627 s=1 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=52b5e424422f879a
idct8x8 628 s=1 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=3267ef9618b92f5e
idct8x8 629 s=1 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=925eecf2daab0ff3
idct8x8 630 s=1 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=1d97daae6d164892
idct8x8 631 s=1 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=04b6f2ae12a23ef2
idct8x8 632 s=1 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=2574151656d042f3
idct8x8 633 s=2 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 634 s=2 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=5ff18cdfe01c35cc
idct8x8 635 s=2 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=69fa14bc4559c116
idct8x8 636 s=2 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=b25ef4fc3cb8b29b
idct8x8 637 s=2 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=8bb785aece2ae72a
idct8x8 638 s=2 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=2d50b434e75b82bb
idct8x8 639 s=2 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=926c6f3630ba5b8e
idct8x8 640 s=2 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=d4d3e9f8fdc09406
idct8x8 641 s=2 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=b25ef4fc3cb8b29b
idct8x8 642 s=2 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=ec069325430fae39
idct8x8 643 s=2 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=e0d86f72614401d0
idct8x8 644 s=2 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=455123c1b2d81b46
idct8x8 645 s=3 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 646 s=3 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=0db07d888de6b770
idct8x8 647 s=3 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=f4b2b3c7dfb3476c
idct8x8 648 s=3 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=3687c78305db959f
idct8x8 649 s=3 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=b279784881f2247e
idct8x8 650 s=3 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=862d758148352a9c
idct8x8 651 s=3 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=f60db181ecc0be7f
idct8x8 652 s=3 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=359a26906cdb87d6
idct8x8 653 s=3 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=3687c78305db959f
idct8x8 654 s=3 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=dbfc30bfb7afa364
idct8x8 655 s=3 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=e44a9972bcef1ec0
idct8x8 656 s=3 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=4b5df0252e6a443c
idct8x8 657 s=7 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 658 s=7 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=a80b6dea0623d602
idct8x8 659 s=7 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=fbb8e89c23cf12c3
idct8x8 660 s=7 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=cc035f306615f749
idct8x8 661 s=7 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=1bda65ca12e41ed4
idct8x8 662 s=7 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=5743053cc3bd99ff
idct8x8 663 s=7 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=a94b13d79db5db85
idct8x8 664 s=7 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=e086609c40425c55
idct8x8 665 s=7 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=cc035f306615f749
idct8x8 666 s=7 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=0d9e8f6672eeb72a
idct8x8 667 s=7 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=b827704d4e6adf6e
idct8x8 668 s=7 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=eb531008b0e1c719
idct8x8 669 s=8 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 670 s=8 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=e437766d20530e7a
idct8x8 671 s=8 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=0beba909433ae515
idct8x8 672 s=8 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=553cd667bc662115
idct8x8 673 s=8 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=099448edb4206330
idct8x8 674 s=8 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=6e03e00081f05bfc
idct8x8 675 s=8 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=8292e69eeabf9fb4
idct8x8 676 s=8 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=b39908b10cc762a2
idct8x8 677 s=8 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=553cd667bc662115
idct8x8 678 s=8 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=8be958d039841055
idct8x8 679 s=8 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=85ed15aa2b0f1254
idct8x8 680 s=8 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=f4fe7d52333a12ab
idct8x8 681 s=9 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 682 s=9 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=f413bb072b9c4c0d
idct8x8 683 s=9 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=1e7bb8dc82451c25
idct8x8 684 s=9 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=79a4f506a5d13385
idct8x8 685 s=9 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=9e344a823f7c36b4
idct8x8 686 s=9 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=7b33feabb6a1eeac
idct8x8 687 s=9 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=8aa5453df8fdc32a
idct8x8 688 s=9 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=f8d7e1021848f180
idct8x8 689 s=9 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=79a4f506a5d13385
idct8x8 690 s=9 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=d2012dd0d30f36f5
idct8x8 691 s=9 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=d894fcfab525eb3e
idct8x8 692 s=9 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=ee678172846059bf
idct8x8 693 s=16 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 694 s=16 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=de5ed8e22aa5b1dd
idct8x8 695 s=16 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=28b1914e7ef03005
idct8x8 696 s=16 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=34294073569851eb
idct8x8 697 s=16 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=0ff9d6a13a3042b2
idct8x8 698 s=16 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=6adcd8fbc132cdca
idct8x8 699 s=16 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=936e309053b8050c
idct8x8 700 s=16 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=0b5f2af14e26045c
idct8x8 701 s=16 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=34294073569851eb
idct8x8 702 s=16 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=1a3638b0135dc3db
idct8x8 703 s=16 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=4aa36adacd26188c
idct8x8 704 s=16 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=f97cecabdc2f263d
idct8x8 705 s=17 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 706 s=17 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=b67ac44be57a866f
idct8x8 707 s=17 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=f6de8ea65a42312b
idct8x8 708 s=17 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=cf58ad407b4364fb
idct8x8 709 s=17 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=c028de46fc8cd211
idct8x8 710 s=17 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=37784b7d9f27bfcd
idct8x8 711 s=17 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=cc936094263840ff
idct8x8 712 s=17 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=a386b7d4eab31a2a
idct8x8 713 s=17 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=cf58ad407b4364fb
idct8x8 714 s=17 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=eba864120431afdb
idct8x8 715 s=17 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=e05f409c18914d46
idct8x8 716 s=17 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=fe05126872ed2f0d
idct8x8 717 s=64 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 718 s=64 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=fab31a4201758f5e
idct8x8 719 s=64 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=e6282f0b4d4fc313
idct8x8 720 s=64 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=2cb0a0a4cdd111f7
idct8x8 721 s=64 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=3d3de88ddf698a2d
idct8x8 722 s=64 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=bf87246c10b0f4be
idct8x8 723 s=64 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=939a9651122d243d
idct8x8 724 s=64 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=c0e29d10d8ce5244
idct8x8 725 s=64 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=2cb0a0a4cdd111f7
idct8x8 726 s=64 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=fa6910b527007497
idct8x8 727 s=64 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=db53bcac09974792
idct8x8 728 s=64 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=5c2ef0f98dc9b359
idct8x8 729 s=65 bp=0 pf=3 blk=306c537b2ff38983 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct8x8 730 s=65 bp=1 pf=3 blk=385d59787bb28983 din=c4f144992445f1d8 fnv=45beb5b671a15f7c
idct8x8 731 s=65 bp=2 pf=3 blk=60c2df9e83c17c03 din=c4f144992445f1d8 fnv=512cbd12f67c3cdd
idct8x8 732 s=65 bp=3 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=70f79c652a61cd9d
idct8x8 733 s=65 bp=66 pf=3 blk=2e6af07b2e3f2b79 din=c4f144992445f1d8 fnv=dc8d4cc3ff921037
idct8x8 734 s=65 bp=67 pf=3 blk=d253bcbd69b24e43 din=c4f144992445f1d8 fnv=0316e0eae7cee931
idct8x8 735 s=65 bp=68 pf=3 blk=2dd256a2754ab103 din=c4f144992445f1d8 fnv=7f6163cc08dc949b
idct8x8 736 s=65 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=6c337781ac708274
idct8x8 737 s=65 bp=70 pf=3 blk=18dac6c8bc160389 din=c4f144992445f1d8 fnv=70f79c652a61cd9d
idct8x8 738 s=65 bp=71 pf=3 blk=ebcba964616dcc03 din=c4f144992445f1d8 fnv=b9c43af5edae64dd
idct8x8 739 s=65 bp=72 pf=3 blk=fc7ff9f051dcef43 din=c4f144992445f1d8 fnv=380ded1c12c72f5e
idct8x8 740 s=65 bp=73 pf=3 blk=0c353349954f6741 din=c4f144992445f1d8 fnv=d8dd390ea715ecc7
idct8x8 741 s=17 bp=69 pf=0 blk=bf192ffc473659f3 din=c8a6259ce7a13383 fnv=2b3856fed692f272
idct8x8 742 s=17 bp=69 pf=1 blk=bf192ffc473659f3 din=1d9e140efde29783 fnv=6361388c7631be42
idct8x8 743 s=17 bp=69 pf=2 blk=bf192ffc473659f3 din=2515bc54e6347783 fnv=14c5818836f1c172
idct8x8 744 s=17 bp=69 pf=3 blk=bf192ffc473659f3 din=c4f144992445f1d8 fnv=a386b7d4eab31a2a
idct8x8 745 s=17 bp=69 pf=4 blk=bf192ffc473659f3 din=55fa8741bf9e0383 fnv=7aa0a26a53b93722
idct8x8 746 s=9 dc=0 pf=2 blk=306c537b2ff38983 din=2515bc54e6347783 fnv=2515bc54e6347783
idct8x8 747 s=9 dc=1 pf=2 blk=3e26d671ae190782 din=2515bc54e6347783 fnv=2515bc54e6347783
idct8x8 748 s=9 dc=-1 pf=2 blk=d43a1cb1ed904609 din=2515bc54e6347783 fnv=2515bc54e6347783
idct8x8 749 s=9 dc=32767 pf=2 blk=18dac6c8bc160389 din=2515bc54e6347783 fnv=36ae2c5fc92759c3
idct8x8 750 s=9 dc=-32768 pf=2 blk=ebcba964616dcc03 din=2515bc54e6347783 fnv=513f1aefde9dabc3
idct8x8 751 s=9 dc=1000 pf=2 blk=5e71dbeb311464e6 din=2515bc54e6347783 fnv=3069fe07f5a856c3
idct8x8 752 s=9 dc=-1000 pf=2 blk=771b5c1a0d3e6a6f din=2515bc54e6347783 fnv=637fa8ddb565ae63
idct8x8 753 s=9 dc=16384 pf=2 blk=52bca88697366843 din=2515bc54e6347783 fnv=36ae2c5fc92759c3
idct16x16 754 s=16 bp=0 pf=0 blk=218035740d3f1b83 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct16x16 755 s=16 bp=0 pf=1 blk=218035740d3f1b83 din=1d9e140efde29783 fnv=1d9e140efde29783
idct16x16 756 s=16 bp=0 pf=2 blk=218035740d3f1b83 din=2515bc54e6347783 fnv=2515bc54e6347783
idct16x16 757 s=16 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 758 s=16 bp=0 pf=4 blk=218035740d3f1b83 din=55fa8741bf9e0383 fnv=55fa8741bf9e0383
idct16x16 759 s=16 bp=1 pf=0 blk=96149a07303b1b83 din=c8a6259ce7a13383 fnv=2c29090bb1185189
idct16x16 760 s=16 bp=1 pf=1 blk=96149a07303b1b83 din=1d9e140efde29783 fnv=6d603d9b06f8fcf0
idct16x16 761 s=16 bp=1 pf=2 blk=96149a07303b1b83 din=2515bc54e6347783 fnv=b35576e400101625
idct16x16 762 s=16 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=bed01f4279796189
idct16x16 763 s=16 bp=1 pf=4 blk=96149a07303b1b83 din=55fa8741bf9e0383 fnv=1ef2b4b54cdfdf8b
idct16x16 764 s=16 bp=2 pf=0 blk=0c89b4d915d3cd83 din=c8a6259ce7a13383 fnv=0c424cb427343fb0
idct16x16 765 s=16 bp=2 pf=1 blk=0c89b4d915d3cd83 din=1d9e140efde29783 fnv=4af790f85866b3f9
idct16x16 766 s=16 bp=2 pf=2 blk=0c89b4d915d3cd83 din=2515bc54e6347783 fnv=7ad5dd5860f04f61
idct16x16 767 s=16 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=9245ef322c43efe8
idct16x16 768 s=16 bp=2 pf=4 blk=0c89b4d915d3cd83 din=55fa8741bf9e0383 fnv=d5fe3160b77cbe88
idct16x16 769 s=16 bp=3 pf=0 blk=9a8123bec8e2b989 din=c8a6259ce7a13383 fnv=3e3d3d0f64c78c83
idct16x16 770 s=16 bp=3 pf=1 blk=9a8123bec8e2b989 din=1d9e140efde29783 fnv=1d9e140efde29783
idct16x16 771 s=16 bp=3 pf=2 blk=9a8123bec8e2b989 din=2515bc54e6347783 fnv=adbabb94bd4fff83
idct16x16 772 s=16 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d18e2e2fcab44245
idct16x16 773 s=16 bp=3 pf=4 blk=9a8123bec8e2b989 din=55fa8741bf9e0383 fnv=cb5ed0b2fd8d2883
idct16x16 774 s=16 bp=4 pf=0 blk=1a5fdd0dd4ad3819 din=c8a6259ce7a13383 fnv=3336aba6b60b7583
idct16x16 775 s=16 bp=4 pf=1 blk=1a5fdd0dd4ad3819 din=1d9e140efde29783 fnv=baa1792ee37adb83
idct16x16 776 s=16 bp=4 pf=2 blk=1a5fdd0dd4ad3819 din=2515bc54e6347783 fnv=68d989266ec81803
idct16x16 777 s=16 bp=4 pf=3 blk=1a5fdd0dd4ad3819 din=c4f144992445f1d8 fnv=643652253f9bee65
idct16x16 778 s=16 bp=4 pf=4 blk=1a5fdd0dd4ad3819 din=55fa8741bf9e0383 fnv=a3be6702c7ad0433
idct16x16 779 s=16 bp=5 pf=0 blk=a14112f837a0a429 din=c8a6259ce7a13383 fnv=c9f01ac16683f503
idct16x16 780 s=16 bp=5 pf=1 blk=a14112f837a0a429 din=1d9e140efde29783 fnv=4d2b4065910b0003
idct16x16 781 s=16 bp=5 pf=2 blk=a14112f837a0a429 din=2515bc54e6347783 fnv=1c447f7d3c986803
idct16x16 782 s=16 bp=5 pf=3 blk=a14112f837a0a429 din=c4f144992445f1d8 fnv=42f395c6d18d84c5
idct16x16 783 s=16 bp=5 pf=4 blk=a14112f837a0a429 din=55fa8741bf9e0383 fnv=6a29072a4b001903
idct16x16 784 s=16 bp=6 pf=0 blk=361dbf55a54d4ab9 din=c8a6259ce7a13383 fnv=097b637884407a83
idct16x16 785 s=16 bp=6 pf=1 blk=361dbf55a54d4ab9 din=1d9e140efde29783 fnv=eba510a28498d583
idct16x16 786 s=16 bp=6 pf=2 blk=361dbf55a54d4ab9 din=2515bc54e6347783 fnv=17fee59575fdcda3
idct16x16 787 s=16 bp=6 pf=3 blk=361dbf55a54d4ab9 din=c4f144992445f1d8 fnv=dcbfe96454b50b07
idct16x16 788 s=16 bp=6 pf=4 blk=361dbf55a54d4ab9 din=55fa8741bf9e0383 fnv=4ff5b8e3f052e411
idct16x16 789 s=16 bp=7 pf=0 blk=94f9eabdd1a8f2c9 din=c8a6259ce7a13383 fnv=04f76e97320bd703
idct16x16 790 s=16 bp=7 pf=1 blk=94f9eabdd1a8f2c9 din=1d9e140efde29783 fnv=8832943b5c92e203
idct16x16 791 s=16 bp=7 pf=2 blk=94f9eabdd1a8f2c9 din=2515bc54e6347783 fnv=574bd35308204a03
idct16x16 792 s=16 bp=7 pf=3 blk=94f9eabdd1a8f2c9 din=c4f144992445f1d8 fnv=7dfae99c9d1566c5
idct16x16 793 s=16 bp=7 pf=4 blk=94f9eabdd1a8f2c9 din=55fa8741bf9e0383 fnv=a5305b001687fb03
idct16x16 794 s=16 bp=8 pf=0 blk=eac81ca86e3d0159 din=c8a6259ce7a13383 fnv=f17381806f820283
idct16x16 795 s=16 bp=8 pf=1 blk=eac81ca86e3d0159 din=1d9e140efde29783 fnv=cbede16cecbbc583
idct16x16 796 s=16 bp=8 pf=2 blk=eac81ca86e3d0159 din=2515bc54e6347783 fnv=79ffd33efe7ea263
idct16x16 797 s=16 bp=8 pf=3 blk=eac81ca86e3d0159 din=c4f144992445f1d8 fnv=4756f6c1f90d32f8
idct16x16 798 s=16 bp=8 pf=4 blk=eac81ca86e3d0159 din=55fa8741bf9e0383 fnv=63b8ba29fa439da7
idct16x16 799 s=16 bp=9 pf=0 blk=c89a34ba8ecee969 din=c8a6259ce7a13383 fnv=2d505da995c20fc3
idct16x16 800 s=16 bp=9 pf=1 blk=c89a34ba8ecee969 din=1d9e140efde29783 fnv=0f5cdf725a771ac3
idct16x16 801 s=16 bp=9 pf=2 blk=c89a34ba8ecee969 din=2515bc54e6347783 fnv=0ccc9d1fdc1e82c3
idct16x16 802 s=16 bp=9 pf=3 blk=c89a34ba8ecee969 din=c4f144992445f1d8 fnv=c5a2b5c0925ce585
idct16x16 803 s=16 bp=9 pf=4 blk=c89a34ba8ecee969 din=55fa8741bf9e0383 fnv=89746843647bedc3
idct16x16 804 s=16 bp=10 pf=0 blk=22bdefa123fb2df9 din=c8a6259ce7a13383 fnv=c4de894417c2f983
idct16x16 805 s=16 bp=10 pf=1 blk=22bdefa123fb2df9 din=1d9e140efde29783 fnv=97c82fe710cee083
idct16x16 806 s=16 bp=10 pf=2 blk=22bdefa123fb2df9 din=2515bc54e6347783 fnv=0f777cbf3ccba343
idct16x16 807 s=16 bp=10 pf=3 blk=22bdefa123fb2df9 din=c4f144992445f1d8 fnv=29d4db99631955e5
idct16x16 808 s=16 bp=10 pf=4 blk=22bdefa123fb2df9 din=55fa8741bf9e0383 fnv=53035799f3f66dcf
idct16x16 809 s=16 bp=11 pf=0 blk=635e9f84d2a18b09 din=c8a6259ce7a13383 fnv=50d82caccc7eb103
idct16x16 810 s=16 bp=11 pf=1 blk=635e9f84d2a18b09 din=1d9e140efde29783 fnv=d4135250f705bc03
idct16x16 811 s=16 bp=11 pf=2 blk=635e9f84d2a18b09 din=2515bc54e6347783 fnv=a32c9168a2932403
idct16x16 812 s=16 bp=11 pf=3 blk=635e9f84d2a18b09 din=c4f144992445f1d8 fnv=c9dba7b2378840c5
idct16x16 813 s=16 bp=11 pf=4 blk=635e9f84d2a18b09 din=55fa8741bf9e0383 fnv=f1111915b0fad503
idct16x16 814 s=16 bp=12 pf=0 blk=75eb5e28d3ba7099 din=c8a6259ce7a13383 fnv=943f19d907e9c583
idct16x16 815 s=16 bp=12 pf=1 blk=75eb5e28d3ba7099 din=1d9e140efde29783 fnv=a423abd09db71b83
idct16x16 816 s=16 bp=12 pf=2 blk=75eb5e28d3ba7099 din=2515bc54e6347783 fnv=3b0589b3c3968543
idct16x16 817 s=16 bp=12 pf=3 blk=75eb5e28d3ba7099 din=c4f144992445f1d8 fnv=94fadd7f349f0719
idct16x16 818 s=16 bp=12 pf=4 blk=75eb5e28d3ba7099 din=55fa8741bf9e0383 fnv=38edf64ba215ea6f
idct16x16 819 s=16 bp=13 pf=0 blk=ca8538c09824bba9 din=c8a6259ce7a13383 fnv=74ea2fe94a54afc3
idct16x16 820 s=16 bp=13 pf=1 blk=ca8538c09824bba9 din=1d9e140efde29783 fnv=56f6b1b20f09bac3
idct16x16 821 s=16 bp=13 pf=2 blk=ca8538c09824bba9 din=2515bc54e6347783 fnv=54666f5f90b122c3
idct16x16 822 s=16 bp=13 pf=3 blk=ca8538c09824bba9 din=c4f144992445f1d8 fnv=0d3c880046ef8585
idct16x16 823 s=16 bp=13 pf=4 blk=ca8538c09824bba9 din=55fa8741bf9e0383 fnv=d10e3a83190e8dc3
idct16x16 824 s=16 bp=14 pf=0 blk=2d996c02e1ded639 din=c8a6259ce7a13383 fnv=9a6b8183ca78ac83
idct16x16 825 s=16 bp=14 pf=1 blk=2d996c02e1ded639 din=1d9e140efde29783 fnv=9f93ad4f6076c983
idct16x16 826 s=16 bp=14 pf=2 blk=2d996c02e1ded639 din=2515bc54e6347783 fnv=ab2c1a04f8eacca3
idct16x16 827 s=16 bp=14 pf=3 blk=2d996c02e1ded639 din=c4f144992445f1d8 fnv=2dd28d8ffb1b6f16
idct16x16 828 s=16 bp=14 pf=4 blk=2d996c02e1ded639 din=55fa8741bf9e0383 fnv=9cc88937c434e1f1
idct16x16 829 s=16 bp=15 pf=0 blk=74a40cd0746d1449 din=c8a6259ce7a13383 fnv=4e17d3029360ff83
idct16x16 830 s=16 bp=15 pf=1 blk=74a40cd0746d1449 din=1d9e140efde29783 fnv=2d78aa022c7c0a83
idct16x16 831 s=16 bp=15 pf=2 blk=74a40cd0746d1449 din=2515bc54e6347783 fnv=bd955187ebe97283
idct16x16 832 s=16 bp=15 pf=3 blk=74a40cd0746d1449 din=c4f144992445f1d8 fnv=e168c422f94db545
idct16x16 833 s=16 bp=15 pf=4 blk=74a40cd0746d1449 din=55fa8741bf9e0383 fnv=db3966a62c269b83
idct16x16 834 s=16 bp=16 pf=0 blk=d18bf5026ec746d9 din=c8a6259ce7a13383 fnv=ebb22c5bda4b4083
idct16x16 835 s=16 bp=16 pf=1 blk=d18bf5026ec746d9 din=1d9e140efde29783 fnv=cedf02540e7b5083
idct16x16 836 s=16 bp=16 pf=2 blk=d18bf5026ec746d9 din=2515bc54e6347783 fnv=478840949013bd63
idct16x16 837 s=16 bp=16 pf=3 blk=d18bf5026ec746d9 din=c4f144992445f1d8 fnv=8e6e8b7d1ca7a675
idct16x16 838 s=16 bp=16 pf=4 blk=d18bf5026ec746d9 din=55fa8741bf9e0383 fnv=944a66e3789930fb
idct16x16 839 s=16 bp=17 pf=0 blk=d6cad051bc3bb2e9 din=c8a6259ce7a13383 fnv=e4b5863499c29f83
idct16x16 840 s=16 bp=17 pf=1 blk=d6cad051bc3bb2e9 din=1d9e140efde29783 fnv=c4165d3432ddaa83
idct16x16 841 s=16 bp=17 pf=2 blk=d6cad051bc3bb2e9 din=2515bc54e6347783 fnv=543304b9f24b1283
idct16x16 842 s=16 bp=17 pf=3 blk=d6cad051bc3bb2e9 din=c4f144992445f1d8 fnv=78067754ffaf5545
idct16x16 843 s=16 bp=17 pf=4 blk=d6cad051bc3bb2e9 din=55fa8741bf9e0383 fnv=71d719d832883b83
idct16x16 844 s=16 bp=18 pf=0 blk=5e66c2688cd01b79 din=c8a6259ce7a13383 fnv=8ef81ecc21bce183
idct16x16 845 s=16 bp=18 pf=1 blk=5e66c2688cd01b79 din=1d9e140efde29783 fnv=a6229dbeaa4cc883
idct16x16 846 s=16 bp=18 pf=2 blk=5e66c2688cd01b79 din=2515bc54e6347783 fnv=e7c179f671d03083
idct16x16 847 s=16 bp=18 pf=3 blk=5e66c2688cd01b79 din=c4f144992445f1d8 fnv=de77ed527e80dc9f
idct16x16 848 s=16 bp=18 pf=4 blk=5e66c2688cd01b79 din=55fa8741bf9e0383 fnv=35ed5a4dd4aa8fd1
idct16x16 849 s=16 bp=19 pf=0 blk=a0a172591e173789 din=c8a6259ce7a13383 fnv=07eaa83c9f210e13
idct16x16 850 s=16 bp=19 pf=1 blk=a0a172591e173789 din=1d9e140efde29783 fnv=822aa12ab274a6d3
idct16x16 851 s=16 bp=19 pf=2 blk=a0a172591e173789 din=2515bc54e6347783 fnv=411dff631084ca03
idct16x16 852 s=16 bp=19 pf=3 blk=a0a172591e173789 din=c4f144992445f1d8 fnv=dcc51648e776dd6c
idct16x16 853 s=16 bp=19 pf=4 blk=a0a172591e173789 din=55fa8741bf9e0383 fnv=5d4f1a24fccfb74e
idct16x16 854 s=16 bp=20 pf=0 blk=153c3e2938df8619 din=c8a6259ce7a13383 fnv=febc8c381258894f
idct16x16 855 s=16 bp=20 pf=1 blk=153c3e2938df8619 din=1d9e140efde29783 fnv=7a5822fa27eac7a7
idct16x16 856 s=16 bp=20 pf=2 blk=153c3e2938df8619 din=2515bc54e6347783 fnv=1a7175e1ef637e5d
idct16x16 857 s=16 bp=20 pf=3 blk=153c3e2938df8619 din=c4f144992445f1d8 fnv=af0fb6620b7f1beb
idct16x16 858 s=16 bp=20 pf=4 blk=153c3e2938df8619 din=55fa8741bf9e0383 fnv=119e2c63555e8be6
idct16x16 859 s=16 bp=21 pf=0 blk=f24be8c29d446029 din=c8a6259ce7a13383 fnv=1ed974ef7ccedf33
idct16x16 860 s=16 bp=21 pf=1 blk=f24be8c29d446029 din=1d9e140efde29783 fnv=19b567d77aad0fc3
idct16x16 861 s=16 bp=21 pf=2 blk=f24be8c29d446029 din=2515bc54e6347783 fnv=99ae0e2d129ca82b
idct16x16 862 s=16 bp=21 pf=3 blk=f24be8c29d446029 din=c4f144992445f1d8 fnv=01ab22ffa6f7f157
idct16x16 863 s=16 bp=21 pf=4 blk=f24be8c29d446029 din=55fa8741bf9e0383 fnv=7734cb8a34bb8157
idct16x16 864 s=16 bp=22 pf=0 blk=2e1726c1ba8626b9 din=c8a6259ce7a13383 fnv=a3e3b888630681a3
idct16x16 865 s=16 bp=22 pf=1 blk=2e1726c1ba8626b9 din=1d9e140efde29783 fnv=2f397c826353c3cb
idct16x16 866 s=16 bp=22 pf=2 blk=2e1726c1ba8626b9 din=2515bc54e6347783 fnv=c69e8851e56f5835
idct16x16 867 s=16 bp=22 pf=3 blk=2e1726c1ba8626b9 din=c4f144992445f1d8 fnv=7ababb2a02be5e02
idct16x16 868 s=16 bp=22 pf=4 blk=2e1726c1ba8626b9 din=55fa8741bf9e0383 fnv=b159e48687aaaa2d
idct16x16 869 s=16 bp=23 pf=0 blk=4bba0275b90ab0c9 din=c8a6259ce7a13383 fnv=35a37458dfe82273
idct16x16 870 s=16 bp=23 pf=1 blk=4bba0275b90ab0c9 din=1d9e140efde29783 fnv=a751db404e08de73
idct16x16 871 s=16 bp=23 pf=2 blk=4bba0275b90ab0c9 din=2515bc54e6347783 fnv=d279fef08060f6c3
idct16x16 872 s=16 bp=23 pf=3 blk=4bba0275b90ab0c9 din=c4f144992445f1d8 fnv=c73e12e413d33855
idct16x16 873 s=16 bp=23 pf=4 blk=4bba0275b90ab0c9 din=55fa8741bf9e0383 fnv=2fae77df905ac462
idct16x16 874 s=16 bp=24 pf=0 blk=eeb22527cd2a9d59 din=c8a6259ce7a13383 fnv=2b5f8a8a9856c5eb
idct16x16 875 s=16 bp=24 pf=1 blk=eeb22527cd2a9d59 din=1d9e140efde29783 fnv=ae03d4d5cabcdc13
idct16x16 876 s=16 bp=24 pf=2 blk=eeb22527cd2a9d59 din=2515bc54e6347783 fnv=d6c15c72c9b76d49
idct16x16 877 s=16 bp=24 pf=3 blk=eeb22527cd2a9d59 din=c4f144992445f1d8 fnv=b207eac9118da86a
idct16x16 878 s=16 bp=24 pf=4 blk=eeb22527cd2a9d59 din=55fa8741bf9e0383 fnv=479c44b776a526d1
idct16x16 879 s=16 bp=25 pf=0 blk=ce186805a813c769 din=c8a6259ce7a13383 fnv=f343a93540e6a8fb
idct16x16 880 s=16 bp=25 pf=1 blk=ce186805a813c769 din=1d9e140efde29783 fnv=adc4b208a111f25b
idct16x16 881 s=16 bp=25 pf=2 blk=ce186805a813c769 din=2515bc54e6347783 fnv=8b4feb008aa94b6b
idct16x16 882 s=16 bp=25 pf=3 blk=ce186805a813c769 din=c4f144992445f1d8 fnv=e4491dac8687daa3
idct16x16 883 s=16 bp=25 pf=4 blk=ce186805a813c769 din=55fa8741bf9e0383 fnv=f8a2a66351d3b682
idct16x16 884 s=16 bp=26 pf=0 blk=f07a071291f25bf9 din=c8a6259ce7a13383 fnv=adef2096c8db7fc7
idct16x16 885 s=16 bp=26 pf=1 blk=f07a071291f25bf9 din=1d9e140efde29783 fnv=8c36b1e4b707bda7
idct16x16 886 s=16 bp=26 pf=2 blk=f07a071291f25bf9 din=2515bc54e6347783 fnv=cca0d170cfeb1dad
idct16x16 887 s=16 bp=26 pf=3 blk=f07a071291f25bf9 din=c4f144992445f1d8 fnv=3dee3302c8c96ddb
idct16x16 888 s=16 bp=26 pf=4 blk=f07a071291f25bf9 din=55fa8741bf9e0383 fnv=7964f3bf797dd1e0
idct16x16 889 s=16 bp=27 pf=0 blk=f948e83762468709 din=c8a6259ce7a13383 fnv=43627e8658de9b03
idct16x16 890 s=16 bp=27 pf=1 blk=f948e83762468709 din=1d9e140efde29783 fnv=f672c0d2a87139c3
idct16x16 891 s=16 bp=27 pf=2 blk=f948e83762468709 din=2515bc54e6347783 fnv=290625cad7e2ac83
idct16x16 892 s=16 bp=27 pf=3 blk=f948e83762468709 din=c4f144992445f1d8 fnv=6ebc2638cfe9262a
idct16x16 893 s=16 bp=27 pf=4 blk=f948e83762468709 din=55fa8741bf9e0383 fnv=6e2f65f3310991a9
idct16x16 894 s=16 bp=28 pf=0 blk=09b4310aa3623e99 din=c8a6259ce7a13383 fnv=2b3a49cdf6eb709b
idct16x16 895 s=16 bp=28 pf=1 blk=09b4310aa3623e99 din=1d9e140efde29783 fnv=2be5577850f5cf83
idct16x16 896 s=16 bp=28 pf=2 blk=09b4310aa3623e99 din=2515bc54e6347783 fnv=5396844b2acc4b0d
idct16x16 897 s=16 bp=28 pf=3 blk=09b4310aa3623e99 din=c4f144992445f1d8 fnv=0db1a85041440b15
idct16x16 898 s=16 bp=28 pf=4 blk=09b4310aa3623e99 din=55fa8741bf9e0383 fnv=4053cfc8d3087b8b
idct16x16 899 s=16 bp=29 pf=0 blk=05bb3d4a52e059a9 din=c8a6259ce7a13383 fnv=117cc93b354fa90b
idct16x16 900 s=16 bp=29 pf=1 blk=05bb3d4a52e059a9 din=1d9e140efde29783 fnv=23da3dc8983e7a7b
idct16x16 901 s=16 bp=29 pf=2 blk=05bb3d4a52e059a9 din=2515bc54e6347783 fnv=bc8138eaafde14fb
idct16x16 902 s=16 bp=29 pf=3 blk=05bb3d4a52e059a9 din=c4f144992445f1d8 fnv=42df129865d36281
idct16x16 903 s=16 bp=29 pf=4 blk=05bb3d4a52e059a9 din=55fa8741bf9e0383 fnv=f21f434bb6802949
idct16x16 904 s=16 bp=30 pf=0 blk=e769cfdc663ec439 din=c8a6259ce7a13383 fnv=12cf50e07786c7ff
idct16x16 905 s=16 bp=30 pf=1 blk=e769cfdc663ec439 din=1d9e140efde29783 fnv=467ebc985543fc67
idct16x16 906 s=16 bp=30 pf=2 blk=e769cfdc663ec439 din=2515bc54e6347783 fnv=4782ddbab8f730a1
idct16x16 907 s=16 bp=30 pf=3 blk=e769cfdc663ec439 din=c4f144992445f1d8 fnv=b1627a92d53ba8a7
idct16x16 908 s=16 bp=30 pf=4 blk=e769cfdc663ec439 din=55fa8741bf9e0383 fnv=af6dc24023547849
idct16x16 909 s=16 bp=31 pf=0 blk=be9800808c5dd249 din=c8a6259ce7a13383 fnv=a24bfc6e872538a3
idct16x16 910 s=16 bp=31 pf=1 blk=be9800808c5dd249 din=1d9e140efde29783 fnv=86ab498a2d8e9c43
idct16x16 911 s=16 bp=31 pf=2 blk=be9800808c5dd249 din=2515bc54e6347783 fnv=3ac7018c4840ba23
idct16x16 912 s=16 bp=31 pf=3 blk=be9800808c5dd249 din=c4f144992445f1d8 fnv=2a66280f04faabc5
idct16x16 913 s=16 bp=31 pf=4 blk=be9800808c5dd249 din=55fa8741bf9e0383 fnv=3ce61e3c6d06f914
idct16x16 914 s=16 bp=32 pf=0 blk=6eb405b27f3862d9 din=c8a6259ce7a13383 fnv=30165060d7b8f033
idct16x16 915 s=16 bp=32 pf=1 blk=6eb405b27f3862d9 din=1d9e140efde29783 fnv=f4c2d8528a2936a3
idct16x16 916 s=16 bp=32 pf=2 blk=6eb405b27f3862d9 din=2515bc54e6347783 fnv=94e35d0562a43029
idct16x16 917 s=16 bp=32 pf=3 blk=6eb405b27f3862d9 din=c4f144992445f1d8 fnv=3efaafa4873325e8
idct16x16 918 s=16 bp=32 pf=4 blk=6eb405b27f3862d9 din=55fa8741bf9e0383 fnv=83540089f606d790
idct16x16 919 s=16 bp=33 pf=0 blk=63fa5dc096b86ee9 din=c8a6259ce7a13383 fnv=b9d2d42f2068c083
idct16x16 920 s=16 bp=33 pf=1 blk=63fa5dc096b86ee9 din=1d9e140efde29783 fnv=b08ce572c42d71d3
idct16x16 921 s=16 bp=33 pf=2 blk=63fa5dc096b86ee9 din=2515bc54e6347783 fnv=5acd98d7dd780763
idct16x16 922 s=16 bp=33 pf=3 blk=63fa5dc096b86ee9 din=c4f144992445f1d8 fnv=6ec1beabb2b2bdcd
idct16x16 923 s=16 bp=33 pf=4 blk=63fa5dc096b86ee9 din=55fa8741bf9e0383 fnv=2eb7c93d034a6b63
idct16x16 924 s=16 bp=34 pf=0 blk=bd64a6882369f779 din=c8a6259ce7a13383 fnv=bc8f01832062bf5b
idct16x16 925 s=16 bp=34 pf=1 blk=bd64a6882369f779 din=1d9e140efde29783 fnv=1ddfcd1d42079783
idct16x16 926 s=16 bp=34 pf=2 blk=bd64a6882369f779 din=2515bc54e6347783 fnv=6b8e0cf1552c56bd
idct16x16 927 s=16 bp=34 pf=3 blk=bd64a6882369f779 din=c4f144992445f1d8 fnv=03b3eb2ef7a83aa6
idct16x16 928 s=16 bp=34 pf=4 blk=bd64a6882369f779 din=55fa8741bf9e0383 fnv=83639c4f47f533ec
idct16x16 929 s=16 bp=35 pf=0 blk=6c9299ca0ebe3389 din=c8a6259ce7a13383 fnv=d84c5ff1dd18d703
idct16x16 930 s=16 bp=35 pf=1 blk=6c9299ca0ebe3389 din=1d9e140efde29783 fnv=5b878596079fe203
idct16x16 931 s=16 bp=35 pf=2 blk=6c9299ca0ebe3389 din=2515bc54e6347783 fnv=2aa0c4adb32d4a03
idct16x16 932 s=16 bp=35 pf=3 blk=6c9299ca0ebe3389 din=c4f144992445f1d8 fnv=514fdaf7482266c5
idct16x16 933 s=16 bp=35 pf=4 blk=6c9299ca0ebe3389 din=55fa8741bf9e0383 fnv=78854c5ac194fb03
idct16x16 934 s=16 bp=36 pf=0 blk=6589904d36ee2219 din=c8a6259ce7a13383 fnv=a204831df2b5770b
idct16x16 935 s=16 bp=36 pf=1 blk=6589904d36ee2219 din=1d9e140efde29783 fnv=068690a1ad8074fb
idct16x16 936 s=16 bp=36 pf=2 blk=6589904d36ee2219 din=2515bc54e6347783 fnv=10b8cfcfed341abb
idct16x16 937 s=16 bp=36 pf=3 blk=6589904d36ee2219 din=c4f144992445f1d8 fnv=98943936561fb3b3
idct16x16 938 s=16 bp=36 pf=4 blk=6589904d36ee2219 din=55fa8741bf9e0383 fnv=f6062ed0aac6ddc8
idct16x16 939 s=16 bp=37 pf=0 blk=9d806da6b6b97e29 din=c8a6259ce7a13383 fnv=841e2affeebc3be3
idct16x16 940 s=16 bp=37 pf=1 blk=9d806da6b6b97e29 din=1d9e140efde29783 fnv=93e516e3a3f45da3
idct16x16 941 s=16 bp=37 pf=2 blk=9d806da6b6b97e29 din=2515bc54e6347783 fnv=250cec6103922203
idct16x16 942 s=16 bp=37 pf=3 blk=9d806da6b6b97e29 din=c4f144992445f1d8 fnv=cc4808ae51b85f20
idct16x16 943 s=16 bp=37 pf=4 blk=9d806da6b6b97e29 din=55fa8741bf9e0383 fnv=f502bd5ad192ec2b
idct16x16 944 s=16 bp=38 pf=0 blk=523335e408a394b9 din=c8a6259ce7a13383 fnv=eb49d47189e861fb
idct16x16 945 s=16 bp=38 pf=1 blk=523335e408a394b9 din=1d9e140efde29783 fnv=498b196166e66c2b
idct16x16 946 s=16 bp=38 pf=2 blk=523335e408a394b9 din=2515bc54e6347783 fnv=483ce68619c8ce03
idct16x16 947 s=16 bp=38 pf=3 blk=523335e408a394b9 din=c4f144992445f1d8 fnv=bbebae83667b4965
idct16x16 948 s=16 bp=38 pf=4 blk=523335e408a394b9 din=55fa8741bf9e0383 fnv=ae5806340c543ba5
idct16x16 949 s=16 bp=39 pf=0 blk=d520710fa89b2cc9 din=c8a6259ce7a13383 fnv=91c6540aff47ca23
idct16x16 950 s=16 bp=39 pf=1 blk=d520710fa89b2cc9 din=1d9e140efde29783 fnv=1e81422760e6f123
idct16x16 951 s=16 bp=39 pf=2 blk=d520710fa89b2cc9 din=2515bc54e6347783 fnv=5592115b1ce70e03
idct16x16 952 s=16 bp=39 pf=3 blk=d520710fa89b2cc9 din=c4f144992445f1d8 fnv=7922b84580a647f3
idct16x16 953 s=16 bp=39 pf=4 blk=d520710fa89b2cc9 din=55fa8741bf9e0383 fnv=a15a7053a28f8128
idct16x16 954 s=16 bp=40 pf=0 blk=9b507ab33c04ab59 din=c8a6259ce7a13383 fnv=4148a2716d48503b
idct16x16 955 s=16 bp=40 pf=1 blk=9b507ab33c04ab59 din=1d9e140efde29783 fnv=2dc49fe04fa5387b
idct16x16 956 s=16 bp=40 pf=2 blk=9b507ab33c04ab59 din=2515bc54e6347783 fnv=3b39c52ecba161c3
idct16x16 957 s=16 bp=40 pf=3 blk=9b507ab33c04ab59 din=c4f144992445f1d8 fnv=9a562b74d1be9f56
idct16x16 958 s=16 bp=40 pf=4 blk=9b507ab33c04ab59 din=55fa8741bf9e0383 fnv=b177f53fa416fcf7
idct16x16 959 s=16 bp=41 pf=0 blk=1876966f29f28369 din=c8a6259ce7a13383 fnv=6ff18f5911adbf73
idct16x16 960 s=16 bp=41 pf=1 blk=1876966f29f28369 din=1d9e140efde29783 fnv=33d52aa186bff173
idct16x16 961 s=16 bp=41 pf=2 blk=1876966f29f28369 din=2515bc54e6347783 fnv=d33c8d5b32d4e643
idct16x16 962 s=16 bp=41 pf=3 blk=1876966f29f28369 din=c4f144992445f1d8 fnv=7675d72595ee85f3
idct16x16 963 s=16 bp=41 pf=4 blk=1876966f29f28369 din=55fa8741bf9e0383 fnv=bf675cd2b79c2881
idct16x16 964 s=16 bp=42 pf=0 blk=3d00f495e33e37f9 din=c8a6259ce7a13383 fnv=b802387b2d134e4b
idct16x16 965 s=16 bp=42 pf=1 blk=3d00f495e33e37f9 din=1d9e140efde29783 fnv=750394b416369c2b
idct16x16 966 s=16 bp=42 pf=2 blk=3d00f495e33e37f9 din=2515bc54e6347783 fnv=dcae8729b3e1bd33
idct16x16 967 s=16 bp=42 pf=3 blk=3d00f495e33e37f9 din=c4f144992445f1d8 fnv=9f313648aba0bffc
idct16x16 968 s=16 bp=42 pf=4 blk=3d00f495e33e37f9 din=55fa8741bf9e0383 fnv=b43a7a675c75d029
idct16x16 969 s=16 bp=43 pf=0 blk=c1b050dccc0b8509 din=c8a6259ce7a13383 fnv=10bf59adf43b7983
idct16x16 970 s=16 bp=43 pf=1 blk=c1b050dccc0b8509 din=1d9e140efde29783 fnv=f02030ad8d568483
idct16x16 971 s=16 bp=43 pf=2 blk=c1b050dccc0b8509 din=2515bc54e6347783 fnv=803cd8334cc3ec83
idct16x16 972 s=16 bp=43 pf=3 blk=c1b050dccc0b8509 din=c4f144992445f1d8 fnv=a4104ace5a282f45
idct16x16 973 s=16 bp=43 pf=4 blk=c1b050dccc0b8509 din=55fa8741bf9e0383 fnv=9de0ed518d011583
idct16x16 974 s=16 bp=44 pf=0 blk=ba9769d100e2da99 din=c8a6259ce7a13383 fnv=4ce29d6e7501353b
idct16x16 975 s=16 bp=44 pf=1 blk=ba9769d100e2da99 din=1d9e140efde29783 fnv=ac45fd3b2f82133b
idct16x16 976 s=16 bp=44 pf=2 blk=ba9769d100e2da99 din=2515bc54e6347783 fnv=e5d01c509eefe123
idct16x16 977 s=16 bp=44 pf=3 blk=ba9769d100e2da99 din=c4f144992445f1d8 fnv=999854c70da8ff09
idct16x16 978 s=16 bp=44 pf=4 blk=ba9769d100e2da99 din=55fa8741bf9e0383 fnv=010b565ccc931073
idct16x16 979 s=16 bp=45 pf=0 blk=a585a3f94f0615a9 din=c8a6259ce7a13383 fnv=3bd1d0048ee5df33
idct16x16 980 s=16 bp=45 pf=1 blk=a585a3f94f0615a9 din=1d9e140efde29783 fnv=a2fa369433046573
idct16x16 981 s=16 bp=45 pf=2 blk=a585a3f94f0615a9 din=2515bc54e6347783 fnv=637508d657ba1ec3
idct16x16 982 s=16 bp=45 pf=3 blk=a585a3f94f0615a9 din=c4f144992445f1d8 fnv=9a03a810534761b6
idct16x16 983 s=16 bp=45 pf=4 blk=a585a3f94f0615a9 din=55fa8741bf9e0383 fnv=df2d78432f51d634
idct16x16 984 s=16 bp=46 pf=0 blk=7df1875cdc89a039 din=c8a6259ce7a13383 fnv=a9f3f3d87af3f183
idct16x16 985 s=16 bp=46 pf=1 blk=7df1875cdc89a039 din=1d9e140efde29783 fnv=e3c3d008e2f85a23
idct16x16 986 s=16 bp=46 pf=2 blk=7df1875cdc89a039 din=2515bc54e6347783 fnv=b75705d45210a6eb
idct16x16 987 s=16 bp=46 pf=3 blk=7df1875cdc89a039 din=c4f144992445f1d8 fnv=19a57d4aecc895f3
idct16x16 988 s=16 bp=46 pf=4 blk=7df1875cdc89a039 din=55fa8741bf9e0383 fnv=4f9631e18899d44d
idct16x16 989 s=16 bp=47 pf=0 blk=a58da6958d9dce49 din=c8a6259ce7a13383 fnv=71184a9e75dfbc83
idct16x16 990 s=16 bp=47 pf=1 blk=a58da6958d9dce49 din=1d9e140efde29783 fnv=53d85f1aa9bb4f03
idct16x16 991 s=16 bp=47 pf=2 blk=a58da6958d9dce49 din=2515bc54e6347783 fnv=1e575f7a6c3c2a83
idct16x16 992 s=16 bp=47 pf=3 blk=a58da6958d9dce49 din=c4f144992445f1d8 fnv=cb14faaf59c8cc86
idct16x16 993 s=16 bp=47 pf=4 blk=a58da6958d9dce49 din=55fa8741bf9e0383 fnv=a891a69e26a17e53
idct16x16 994 s=16 bp=48 pf=0 blk=7e31488811a970d9 din=c8a6259ce7a13383 fnv=71547ec59eaf397b
idct16x16 995 s=16 bp=48 pf=1 blk=7e31488811a970d9 din=1d9e140efde29783 fnv=9fba4a49c4433fbb
idct16x16 996 s=16 bp=48 pf=2 blk=7e31488811a970d9 din=2515bc54e6347783 fnv=b21a6ee86330563b
idct16x16 997 s=16 bp=48 pf=3 blk=7e31488811a970d9 din=c4f144992445f1d8 fnv=10071fb3366ac254
idct16x16 998 s=16 bp=48 pf=4 blk=7e31488811a970d9 din=55fa8741bf9e0383 fnv=ea09d2f80639e83b
idct16x16 999 s=16 bp=49 pf=0 blk=1882ef503af5cce9 din=c8a6259ce7a13383 fnv=0d00013699605943
idct16x16 1000 s=16 bp=49 pf=1 blk=1882ef503af5cce9 din=1d9e140efde29783 fnv=ae611ab31314ec43
idct16x16 1001 s=16 bp=49 pf=2 blk=1882ef503af5cce9 din=2515bc54e6347783 fnv=1e872130305f4283
idct16x16 1002 s=16 bp=49 pf=3 blk=1882ef503af5cce9 din=c4f144992445f1d8 fnv=4750e65b456903a9
idct16x16 1003 s=16 bp=49 pf=4 blk=1882ef503af5cce9 din=55fa8741bf9e0383 fnv=000603f70780c454
idct16x16 1004 s=16 bp=50 pf=0 blk=7133a661a085a579 din=c8a6259ce7a13383 fnv=14ea995c8857b0e3
idct16x16 1005 s=16 bp=50 pf=1 blk=7133a661a085a579 din=1d9e140efde29783 fnv=f75a6ca0e4690623
idct16x16 1006 s=16 bp=50 pf=2 blk=7133a661a085a579 din=2515bc54e6347783 fnv=1f395b9e2012d023
idct16x16 1007 s=16 bp=50 pf=3 blk=7133a661a085a579 din=c4f144992445f1d8 fnv=3a9e78d182de85fa
idct16x16 1008 s=16 bp=50 pf=4 blk=7133a661a085a579 din=55fa8741bf9e0383 fnv=38a035a31ad89141
idct16x16 1009 s=16 bp=51 pf=0 blk=9db8e9dda6f4b189 din=c8a6259ce7a13383 fnv=895ef38ccdb9c213
idct16x16 1010 s=16 bp=51 pf=1 blk=9db8e9dda6f4b189 din=1d9e140efde29783 fnv=f72cbd7afc46c8d3
idct16x16 1011 s=16 bp=51 pf=2 blk=9db8e9dda6f4b189 din=2515bc54e6347783 fnv=83da0e1456db7003
idct16x16 1012 s=16 bp=51 pf=3 blk=9db8e9dda6f4b189 din=c4f144992445f1d8 fnv=6304e1080f853e6d
idct16x16 1013 s=16 bp=51 pf=4 blk=9db8e9dda6f4b189 din=55fa8741bf9e0383 fnv=b4b2b999345575b4
idct16x16 1014 s=16 bp=52 pf=0 blk=cbeeb79a94527019 din=c8a6259ce7a13383 fnv=9d67d199d2b200d7
idct16x16 1015 s=16 bp=52 pf=1 blk=cbeeb79a94527019 din=1d9e140efde29783 fnv=436c134ab1e2a98f
idct16x16 1016 s=16 bp=52 pf=2 blk=cbeeb79a94527019 din=2515bc54e6347783 fnv=075d1516d6da1f4d
idct16x16 1017 s=16 bp=52 pf=3 blk=cbeeb79a94527019 din=c4f144992445f1d8 fnv=0730576b3120894b
idct16x16 1018 s=16 bp=52 pf=4 blk=cbeeb79a94527019 din=55fa8741bf9e0383 fnv=ae2b690f52012884
idct16x16 1019 s=16 bp=53 pf=0 blk=7cf72bbe17a13a29 din=c8a6259ce7a13383 fnv=1318d813314da5b3
idct16x16 1020 s=16 bp=53 pf=1 blk=7cf72bbe17a13a29 din=1d9e140efde29783 fnv=0ef267cecde3b6a3
idct16x16 1021 s=16 bp=53 pf=2 blk=7cf72bbe17a13a29 din=2515bc54e6347783 fnv=799b6866063fba4b
idct16x16 1022 s=16 bp=53 pf=3 blk=7cf72bbe17a13a29 din=c4f144992445f1d8 fnv=2526a237e54d2a36
idct16x16 1023 s=16 bp=53 pf=4 blk=7cf72bbe17a13a29 din=55fa8741bf9e0383 fnv=429369e0aba1af48
idct16x16 1024 s=16 bp=54 pf=0 blk=617144414c0070b9 din=c8a6259ce7a13383 fnv=81aaafd23c8bf28b
idct16x16 1025 s=16 bp=54 pf=1 blk=617144414c0070b9 din=1d9e140efde29783 fnv=5f4a658a2bbede63
idct16x16 1026 s=16 bp=54 pf=2 blk=617144414c0070b9 din=2515bc54e6347783 fnv=990a9ca294cf351d
idct16x16 1027 s=16 bp=54 pf=3 blk=617144414c0070b9 din=c4f144992445f1d8 fnv=838129557bff9a3e
idct16x16 1028 s=16 bp=54 pf=4 blk=617144414c0070b9 din=55fa8741bf9e0383 fnv=ad3593378458df60
idct16x16 1029 s=16 bp=55 pf=0 blk=b7088b12f5beeac9 din=c8a6259ce7a13383 fnv=6a2d0ca76bcf2b53
idct16x16 1030 s=16 bp=55 pf=1 blk=b7088b12f5beeac9 din=1d9e140efde29783 fnv=08c8df7e99617273
idct16x16 1031 s=16 bp=55 pf=2 blk=b7088b12f5beeac9 din=2515bc54e6347783 fnv=714625848114d763
idct16x16 1032 s=16 bp=55 pf=3 blk=b7088b12f5beeac9 din=c4f144992445f1d8 fnv=905673d8d2a277fb
idct16x16 1033 s=16 bp=55 pf=4 blk=b7088b12f5beeac9 din=55fa8741bf9e0383 fnv=a9833df736579dd9
idct16x16 1034 s=16 bp=56 pf=0 blk=92988d9644564759 din=c8a6259ce7a13383 fnv=f7fc6c88852d3943
idct16x16 1035 s=16 bp=56 pf=1 blk=92988d9644564759 din=1d9e140efde29783 fnv=88d39ec8ed60f50b
idct16x16 1036 s=16 bp=56 pf=2 blk=92988d9644564759 din=2515bc54e6347783 fnv=c801589135f62dd1
idct16x16 1037 s=16 bp=56 pf=3 blk=92988d9644564759 din=c4f144992445f1d8 fnv=62e4eb34fdbe0566
idct16x16 1038 s=16 bp=56 pf=4 blk=92988d9644564759 din=55fa8741bf9e0383 fnv=2163e2cbeceac48e
idct16x16 1039 s=16 bp=57 pf=0 blk=770ec3530dd96169 din=c8a6259ce7a13383 fnv=67e45505820a7b3b
idct16x16 1040 s=16 bp=57 pf=1 blk=770ec3530dd96169 din=1d9e140efde29783 fnv=df5547f50491351b
idct16x16 1041 s=16 bp=57 pf=2 blk=770ec3530dd96169 din=2515bc54e6347783 fnv=5e80c960d51e7e0b
idct16x16 1042 s=16 bp=57 pf=3 blk=770ec3530dd96169 din=c4f144992445f1d8 fnv=a4de4ec2b33ef6da
idct16x16 1043 s=16 bp=57 pf=4 blk=770ec3530dd96169 din=55fa8741bf9e0383 fnv=56a372b15553e003
idct16x16 1044 s=16 bp=58 pf=0 blk=c1e433ba3d8765f9 din=c8a6259ce7a13383 fnv=078632c66b06e787
idct16x16 1045 s=16 bp=58 pf=1 blk=c1e433ba3d8765f9 din=1d9e140efde29783 fnv=e02e6ac197ad6707
idct16x16 1046 s=16 bp=58 pf=2 blk=c1e433ba3d8765f9 din=2515bc54e6347783 fnv=5c528651236bf8cd
idct16x16 1047 s=16 bp=58 pf=3 blk=c1e433ba3d8765f9 din=c4f144992445f1d8 fnv=375d36eaf5ba58c8
idct16x16 1048 s=16 bp=58 pf=4 blk=c1e433ba3d8765f9 din=55fa8741bf9e0383 fnv=fb194b19c74bca2e
idct16x16 1049 s=16 bp=59 pf=0 blk=2a735f9ba5b48109 din=c8a6259ce7a13383 fnv=41a1d3849aaa9603
idct16x16 1050 s=16 bp=59 pf=1 blk=2a735f9ba5b48109 din=1d9e140efde29783 fnv=771dbcb2521647c3
idct16x16 1051 s=16 bp=59 pf=2 blk=2a735f9ba5b48109 din=2515bc54e6347783 fnv=0fc02dcdac772a83
idct16x16 1052 s=16 bp=59 pf=3 blk=2a735f9ba5b48109 din=c4f144992445f1d8 fnv=e979b5efcbde3601
idct16x16 1053 s=16 bp=59 pf=4 blk=2a735f9ba5b48109 din=55fa8741bf9e0383 fnv=10224eb97512c1c0
idct16x16 1054 s=16 bp=60 pf=0 blk=d3b353e4b43ca899 din=c8a6259ce7a13383 fnv=db9d413c226b880b
idct16x16 1055 s=16 bp=60 pf=1 blk=d3b353e4b43ca899 din=1d9e140efde29783 fnv=ad058d90a9e9c683
idct16x16 1056 s=16 bp=60 pf=2 blk=d3b353e4b43ca899 din=2515bc54e6347783 fnv=4f027001a2337bcd
idct16x16 1057 s=16 bp=60 pf=3 blk=d3b353e4b43ca899 din=c4f144992445f1d8 fnv=1381443df87219a8
idct16x16 1058 s=16 bp=60 pf=4 blk=d3b353e4b43ca899 din=55fa8741bf9e0383 fnv=931e8a066d9fe945
idct16x16 1059 s=16 bp=61 pf=0 blk=d2d833cf0da3b3a9 din=c8a6259ce7a13383 fnv=1cbd26ac3c8b16cb
idct16x16 1060 s=16 bp=61 pf=1 blk=d2d833cf0da3b3a9 din=1d9e140efde29783 fnv=26a9720f6322b61b
idct16x16 1061 s=16 bp=61 pf=2 blk=d2d833cf0da3b3a9 din=2515bc54e6347783 fnv=c8b89fff3858924b
idct16x16 1062 s=16 bp=61 pf=3 blk=d2d833cf0da3b3a9 din=c4f144992445f1d8 fnv=fa66dda1087170bc
idct16x16 1063 s=16 bp=61 pf=4 blk=d2d833cf0da3b3a9 din=55fa8741bf9e0383 fnv=cd4b7906cf424128
idct16x16 1064 s=16 bp=62 pf=0 blk=f9482fcc147b8e39 din=c8a6259ce7a13383 fnv=2348778d02b5937f
idct16x16 1065 s=16 bp=62 pf=1 blk=f9482fcc147b8e39 din=1d9e140efde29783 fnv=ff8d69f25b4b4bd7
idct16x16 1066 s=16 bp=62 pf=2 blk=f9482fcc147b8e39 din=2515bc54e6347783 fnv=897b696d59273b01
idct16x16 1067 s=16 bp=62 pf=3 blk=f9482fcc147b8e39 din=c4f144992445f1d8 fnv=2189a8e46524d30e
idct16x16 1068 s=16 bp=62 pf=4 blk=f9482fcc147b8e39 din=55fa8741bf9e0383 fnv=b859e3681d489c9f
idct16x16 1069 s=16 bp=63 pf=0 blk=2e2903703c508c49 din=c8a6259ce7a13383 fnv=09998391c7cceaa3
idct16x16 1070 s=16 bp=63 pf=1 blk=2e2903703c508c49 din=1d9e140efde29783 fnv=4ddf71e76ad98243
idct16x16 1071 s=16 bp=63 pf=2 blk=2e2903703c508c49 din=2515bc54e6347783 fnv=57db2b7a50490c23
idct16x16 1072 s=16 bp=63 pf=3 blk=2e2903703c508c49 din=c4f144992445f1d8 fnv=08c7f45e89d0aac6
idct16x16 1073 s=16 bp=63 pf=4 blk=2e2903703c508c49 din=55fa8741bf9e0383 fnv=f96bfaa4b766114c
idct16x16 1074 s=16 bp=64 pf=0 blk=6b25e07127fe8cd9 din=c8a6259ce7a13383 fnv=6d2d8fa8ea4ce043
idct16x16 1075 s=16 bp=64 pf=1 blk=6b25e07127fe8cd9 din=1d9e140efde29783 fnv=3f8795f065fa5e03
idct16x16 1076 s=16 bp=64 pf=2 blk=6b25e07127fe8cd9 din=2515bc54e6347783 fnv=6d4192778939d9d1
idct16x16 1077 s=16 bp=64 pf=3 blk=6b25e07127fe8cd9 din=c4f144992445f1d8 fnv=b64d72127f8d2284
idct16x16 1078 s=16 bp=64 pf=4 blk=6b25e07127fe8cd9 din=55fa8741bf9e0383 fnv=e475f76e556f9cdc
idct16x16 1079 s=16 bp=65 pf=0 blk=db3a310177b688e9 din=c8a6259ce7a13383 fnv=6ea40797bb04e183
idct16x16 1080 s=16 bp=65 pf=1 blk=db3a310177b688e9 din=1d9e140efde29783 fnv=262715aab3daeb53
idct16x16 1081 s=16 bp=65 pf=2 blk=db3a310177b688e9 din=2515bc54e6347783 fnv=576adad5614d95c3
idct16x16 1082 s=16 bp=65 pf=3 blk=db3a310177b688e9 din=c4f144992445f1d8 fnv=f8cdf873d485847b
idct16x16 1083 s=16 bp=65 pf=4 blk=db3a310177b688e9 din=55fa8741bf9e0383 fnv=40770a47fce438de
idct16x16 1084 s=16 bp=66 pf=0 blk=6bb1ae1d44438179 din=c8a6259ce7a13383 fnv=9438b147ac24420b
idct16x16 1085 s=16 bp=66 pf=1 blk=6bb1ae1d44438179 din=1d9e140efde29783 fnv=564c81a854f116c3
idct16x16 1086 s=16 bp=66 pf=2 blk=6bb1ae1d44438179 din=2515bc54e6347783 fnv=90d1733529e07ff5
idct16x16 1087 s=16 bp=66 pf=3 blk=6bb1ae1d44438179 din=c4f144992445f1d8 fnv=8c8586973a06a44d
idct16x16 1088 s=16 bp=66 pf=4 blk=6bb1ae1d44438179 din=55fa8741bf9e0383 fnv=6c32b3960c5c7d43
idct16x16 1089 s=16 bp=67 pf=0 blk=d4743de25f9fad89 din=c8a6259ce7a13383 fnv=3b0b02b58f18d703
idct16x16 1090 s=16 bp=67 pf=1 blk=d4743de25f9fad89 din=1d9e140efde29783 fnv=be462859b99fe203
idct16x16 1091 s=16 bp=67 pf=2 blk=d4743de25f9fad89 din=2515bc54e6347783 fnv=8d5f6771652d4a03
idct16x16 1092 s=16 bp=67 pf=3 blk=d4743de25f9fad89 din=c4f144992445f1d8 fnv=b40e7dbafa2266c5
idct16x16 1093 s=16 bp=67 pf=4 blk=d4743de25f9fad89 din=55fa8741bf9e0383 fnv=db43ef1e7394fb03
idct16x16 1094 s=16 bp=68 pf=0 blk=c893aa1f5ac50c19 din=c8a6259ce7a13383 fnv=397633c2f5096d43
idct16x16 1095 s=16 bp=68 pf=1 blk=c893aa1f5ac50c19 din=1d9e140efde29783 fnv=f0c6aeeb29845483
idct16x16 1096 s=16 bp=68 pf=2 blk=c893aa1f5ac50c19 din=2515bc54e6347783 fnv=2c4a788233175103
idct16x16 1097 s=16 bp=68 pf=3 blk=c893aa1f5ac50c19 din=c4f144992445f1d8 fnv=1272559c583e94a9
idct16x16 1098 s=16 bp=68 pf=4 blk=c893aa1f5ac50c19 din=55fa8741bf9e0383 fnv=8ec5e90d631b1ae3
idct16x16 1099 s=16 bp=69 pf=0 blk=64b9381bdb785829 din=c8a6259ce7a13383 fnv=5add71d8d3de82e3
idct16x16 1100 s=16 bp=69 pf=1 blk=64b9381bdb785829 din=1d9e140efde29783 fnv=34102238bad4bd23
idct16x16 1101 s=16 bp=69 pf=2 blk=64b9381bdb785829 din=2515bc54e6347783 fnv=71c6b1474d45a603
idct16x16 1102 s=16 bp=69 pf=3 blk=64b9381bdb785829 din=c4f144992445f1d8 fnv=f3879ac7364677c8
idct16x16 1103 s=16 bp=69 pf=4 blk=64b9381bdb785829 din=55fa8741bf9e0383 fnv=c3983af1447bd4b2
idct16x16 1104 s=16 bp=70 pf=0 blk=f55dcdccf02fdeb9 din=c8a6259ce7a13383 fnv=5ff8efd4ad50d213
idct16x16 1105 s=16 bp=70 pf=1 blk=f55dcdccf02fdeb9 din=1d9e140efde29783 fnv=627d6e712d9c60f3
idct16x16 1106 s=16 bp=70 pf=2 blk=f55dcdccf02fdeb9 din=2515bc54e6347783 fnv=7d3f07966e6a6283
idct16x16 1107 s=16 bp=70 pf=3 blk=f55dcdccf02fdeb9 din=c4f144992445f1d8 fnv=e9bc56ad7e93f6c9
idct16x16 1108 s=16 bp=70 pf=4 blk=f55dcdccf02fdeb9 din=55fa8741bf9e0383 fnv=2cc0f248180c1b7b
idct16x16 1109 s=16 bp=71 pf=0 blk=6914cb9a23d366c9 din=c8a6259ce7a13383 fnv=a86c01d314b6b303
idct16x16 1110 s=16 bp=71 pf=1 blk=6914cb9a23d366c9 din=1d9e140efde29783 fnv=2ba727773f3dbe03
idct16x16 1111 s=16 bp=71 pf=2 blk=6914cb9a23d366c9 din=2515bc54e6347783 fnv=fac0668eeacb2603
idct16x16 1112 s=16 bp=71 pf=3 blk=6914cb9a23d366c9 din=c4f144992445f1d8 fnv=216f7cd87fc042c5
idct16x16 1113 s=16 bp=71 pf=4 blk=6914cb9a23d366c9 din=55fa8741bf9e0383 fnv=48a4ee3bf932d703
idct16x16 1114 s=16 bp=72 pf=0 blk=817583fdf4a25559 din=c8a6259ce7a13383 fnv=00096e652a02ddf3
idct16x16 1115 s=16 bp=72 pf=1 blk=817583fdf4a25559 din=1d9e140efde29783 fnv=ddb3522a900ec3f3
idct16x16 1116 s=16 bp=72 pf=2 blk=817583fdf4a25559 din=2515bc54e6347783 fnv=2604028cc9e14623
idct16x16 1117 s=16 bp=72 pf=3 blk=817583fdf4a25559 din=c4f144992445f1d8 fnv=cf5e4875ffc6c991
idct16x16 1118 s=16 bp=72 pf=4 blk=817583fdf4a25559 din=55fa8741bf9e0383 fnv=4ba2e0413327278b
idct16x16 1119 s=16 bp=73 pf=0 blk=970479580ffc1d69 din=c8a6259ce7a13383 fnv=83e598d5294bade3
idct16x16 1120 s=16 bp=73 pf=1 blk=970479580ffc1d69 din=1d9e140efde29783 fnv=4308c8dba6324083
idct16x16 1121 s=16 bp=73 pf=2 blk=970479580ffc1d69 din=2515bc54e6347783 fnv=d88d7218fc4142c3
idct16x16 1122 s=16 bp=73 pf=3 blk=970479580ffc1d69 din=c4f144992445f1d8 fnv=0eba23f5ea5f2170
idct16x16 1123 s=16 bp=73 pf=4 blk=970479580ffc1d69 din=55fa8741bf9e0383 fnv=948984714356b858
idct16x16 1124 s=16 bp=74 pf=0 blk=98f80a3369f741f9 din=c8a6259ce7a13383 fnv=42a04dc9983dfca3
idct16x16 1125 s=16 bp=74 pf=1 blk=98f80a3369f741f9 din=1d9e140efde29783 fnv=af683e27c335d6a3
idct16x16 1126 s=16 bp=74 pf=2 blk=98f80a3369f741f9 din=2515bc54e6347783 fnv=8d9db1b17d7f7a43
idct16x16 1127 s=16 bp=74 pf=3 blk=98f80a3369f741f9 din=c4f144992445f1d8 fnv=d1497db917dfba3f
idct16x16 1128 s=16 bp=74 pf=4 blk=98f80a3369f741f9 din=55fa8741bf9e0383 fnv=5670b3cd2820656b
idct16x16 1129 s=16 bp=75 pf=0 blk=9da33133e1fb7f09 din=c8a6259ce7a13383 fnv=104c7e0afba77383
idct16x16 1130 s=16 bp=75 pf=1 blk=9da33133e1fb7f09 din=1d9e140efde29783 fnv=efad550a94c27e83
idct16x16 1131 s=16 bp=75 pf=2 blk=9da33133e1fb7f09 din=2515bc54e6347783 fnv=7fc9fc90542fe683
idct16x16 1132 s=16 bp=75 pf=3 blk=9da33133e1fb7f09 din=c4f144992445f1d8 fnv=a39d6f2b61942945
idct16x16 1133 s=16 bp=75 pf=4 blk=9da33133e1fb7f09 din=55fa8741bf9e0383 fnv=9d6e11ae946d0f83
idct16x16 1134 s=16 bp=76 pf=0 blk=aab06bf0e8214499 din=c8a6259ce7a13383 fnv=d7707a3448a95263
idct16x16 1135 s=16 bp=76 pf=1 blk=aab06bf0e8214499 din=1d9e140efde29783 fnv=a1550899bcf57763
idct16x16 1136 s=16 bp=76 pf=2 blk=aab06bf0e8214499 din=2515bc54e6347783 fnv=ed18632006d45bc3
idct16x16 1137 s=16 bp=76 pf=3 blk=aab06bf0e8214499 din=c4f144992445f1d8 fnv=0d75f9c545b6a8f6
idct16x16 1138 s=16 bp=76 pf=4 blk=aab06bf0e8214499 din=55fa8741bf9e0383 fnv=5b8b0f7f107856bf
idct16x16 1139 s=16 bp=77 pf=0 blk=cd9ade7d030d6fa9 din=c8a6259ce7a13383 fnv=26374dda7b539f43
idct16x16 1140 s=16 bp=77 pf=1 blk=cd9ade7d030d6fa9 din=1d9e140efde29783 fnv=0f1b4685932f9963
idct16x16 1141 s=16 bp=77 pf=2 blk=cd9ade7d030d6fa9 din=2515bc54e6347783 fnv=ee0310c88e27b8c3
idct16x16 1142 s=16 bp=77 pf=3 blk=cd9ade7d030d6fa9 din=c4f144992445f1d8 fnv=6616b0bee01190e7
idct16x16 1143 s=16 bp=77 pf=4 blk=cd9ade7d030d6fa9 din=55fa8741bf9e0383 fnv=2e4a644ae2d6999b
idct16x16 1144 s=16 bp=78 pf=0 blk=aa87e40926ea6a39 din=c8a6259ce7a13383 fnv=209cc55daa466513
idct16x16 1145 s=16 bp=78 pf=1 blk=aa87e40926ea6a39 din=1d9e140efde29783 fnv=90788a036e078b13
idct16x16 1146 s=16 bp=78 pf=2 blk=aa87e40926ea6a39 din=2515bc54e6347783 fnv=03e45faa4f8d0fa3
idct16x16 1147 s=16 bp=78 pf=3 blk=aa87e40926ea6a39 din=c4f144992445f1d8 fnv=bea77222dcc7b57f
idct16x16 1148 s=16 bp=78 pf=4 blk=aa87e40926ea6a39 din=55fa8741bf9e0383 fnv=ad9efe02f09aca3a
idct16x16 1149 s=16 bp=79 pf=0 blk=8f55a462ac948849 din=c8a6259ce7a13383 fnv=d23fd9ae98b3b783
idct16x16 1150 s=16 bp=79 pf=1 blk=8f55a462ac948849 din=1d9e140efde29783 fnv=b1a0b0ae31cec283
idct16x16 1151 s=16 bp=79 pf=2 blk=8f55a462ac948849 din=2515bc54e6347783 fnv=41bd5833f13c2a83
idct16x16 1152 s=16 bp=79 pf=3 blk=8f55a462ac948849 din=c4f144992445f1d8 fnv=6590cacefea06d45
idct16x16 1153 s=16 bp=79 pf=4 blk=8f55a462ac948849 din=55fa8741bf9e0383 fnv=5f616d5231795383
idct16x16 1154 s=16 bp=80 pf=0 blk=5d0ef47124e19ad9 din=c8a6259ce7a13383 fnv=a761468a2cdfd6f3
idct16x16 1155 s=16 bp=80 pf=1 blk=5d0ef47124e19ad9 din=1d9e140efde29783 fnv=f5bf6fc2455df2f3
idct16x16 1156 s=16 bp=80 pf=2 blk=5d0ef47124e19ad9 din=2515bc54e6347783 fnv=81534828473f37e3
idct16x16 1157 s=16 bp=80 pf=3 blk=5d0ef47124e19ad9 din=c4f144992445f1d8 fnv=94d0ec2abf1c271c
idct16x16 1158 s=16 bp=80 pf=4 blk=5d0ef47124e19ad9 din=55fa8741bf9e0383 fnv=de20fcbfb03feaf1
idct16x16 1159 s=16 bp=81 pf=0 blk=794181e70e15e6e9 din=c8a6259ce7a13383 fnv=3e71cccbcfe79f83
idct16x16 1160 s=16 bp=81 pf=1 blk=794181e70e15e6e9 din=1d9e140efde29783 fnv=406acda16c886783
idct16x16 1161 s=16 bp=81 pf=2 blk=794181e70e15e6e9 din=2515bc54e6347783 fnv=98f78306d6d0ca83
idct16x16 1162 s=16 bp=81 pf=3 blk=794181e70e15e6e9 din=c4f144992445f1d8 fnv=9f8bac46612a9c69
idct16x16 1163 s=16 bp=81 pf=4 blk=794181e70e15e6e9 din=55fa8741bf9e0383 fnv=1e330347da246ba3
idct16x16 1164 s=16 bp=82 pf=0 blk=abba875da9312f79 din=c8a6259ce7a13383 fnv=0461a09fe5ad9383
idct16x16 1165 s=16 bp=82 pf=1 blk=abba875da9312f79 din=1d9e140efde29783 fnv=94970ed1a2a8e883
idct16x16 1166 s=16 bp=82 pf=2 blk=abba875da9312f79 din=2515bc54e6347783 fnv=cbf6c5967f6f0383
idct16x16 1167 s=16 bp=82 pf=3 blk=abba875da9312f79 din=c4f144992445f1d8 fnv=9767476f727ae558
idct16x16 1168 s=16 bp=82 pf=4 blk=abba875da9312f79 din=55fa8741bf9e0383 fnv=c5c37867307e2bf3
idct16x16 1169 s=16 bp=83 pf=0 blk=2ca81b94b8d82b89 din=c8a6259ce7a13383 fnv=aa17b02393486c13
idct16x16 1170 s=16 bp=83 pf=1 blk=2ca81b94b8d82b89 din=1d9e140efde29783 fnv=b9db00c5717c4cd3
idct16x16 1171 s=16 bp=83 pf=2 blk=2ca81b94b8d82b89 din=2515bc54e6347783 fnv=cdb2356bc2b7a803
idct16x16 1172 s=16 bp=83 pf=3 blk=2ca81b94b8d82b89 din=c4f144992445f1d8 fnv=fb3da95c1b7b4fa5
idct16x16 1173 s=16 bp=83 pf=4 blk=2ca81b94b8d82b89 din=55fa8741bf9e0383 fnv=8989bce5119025be
idct16x16 1174 s=16 bp=84 pf=0 blk=3227a059ff5b5a19 din=c8a6259ce7a13383 fnv=29e751eaa3b814ab
idct16x16 1175 s=16 bp=84 pf=1 blk=3227a059ff5b5a19 din=1d9e140efde29783 fnv=a25aad36ee48da3b
idct16x16 1176 s=16 bp=84 pf=2 blk=3227a059ff5b5a19 din=2515bc54e6347783 fnv=a557bdca34d938f1
idct16x16 1177 s=16 bp=84 pf=3 blk=3227a059ff5b5a19 din=c4f144992445f1d8 fnv=0b7c58dd014ce379
idct16x16 1178 s=16 bp=84 pf=4 blk=3227a059ff5b5a19 din=55fa8741bf9e0383 fnv=f067a6cfc2b90bfc
idct16x16 1179 s=16 bp=85 pf=0 blk=3f6db2a5f3a41429 din=c8a6259ce7a13383 fnv=603aeb605f918643
idct16x16 1180 s=16 bp=85 pf=1 blk=3f6db2a5f3a41429 din=1d9e140efde29783 fnv=1411b18ae114b293
idct16x16 1181 s=16 bp=85 pf=2 blk=3f6db2a5f3a41429 din=2515bc54e6347783 fnv=f57e46becc74b6eb
idct16x16 1182 s=16 bp=85 pf=3 blk=3f6db2a5f3a41429 din=c4f144992445f1d8 fnv=48ebdc9f3a0e8821
idct16x16 1183 s=16 bp=85 pf=4 blk=3f6db2a5f3a41429 din=55fa8741bf9e0383 fnv=e41ba97a6fa70155
idct16x16 1184 s=16 bp=86 pf=0 blk=4505f1463db0bab9 din=c8a6259ce7a13383 fnv=41a4b30b6d4c9917
idct16x16 1185 s=16 bp=86 pf=1 blk=4505f1463db0bab9 din=1d9e140efde29783 fnv=ba0b9b7a79dbe167
idct16x16 1186 s=16 bp=86 pf=2 blk=4505f1463db0bab9 din=2515bc54e6347783 fnv=0716342002392041
idct16x16 1187 s=16 bp=86 pf=3 blk=4505f1463db0bab9 din=c4f144992445f1d8 fnv=153ed1cda044cda7
idct16x16 1188 s=16 bp=86 pf=4 blk=4505f1463db0bab9 din=55fa8741bf9e0383 fnv=356c6847a8f4f971
idct16x16 1189 s=16 bp=87 pf=0 blk=1250919b94b924c9 din=c8a6259ce7a13383 fnv=90c1caf6ba3d2f73
idct16x16 1190 s=16 bp=87 pf=1 blk=1250919b94b924c9 din=1d9e140efde29783 fnv=a421b099f4c32c73
idct16x16 1191 s=16 bp=87 pf=2 blk=1250919b94b924c9 din=2515bc54e6347783 fnv=bb071e17053200c3
idct16x16 1192 s=16 bp=87 pf=3 blk=1250919b94b924c9 din=c4f144992445f1d8 fnv=a65b1e129ca28ca8
idct16x16 1193 s=16 bp=87 pf=4 blk=1250919b94b924c9 din=55fa8741bf9e0383 fnv=b076e0f78cbfea4f
idct16x16 1194 s=16 bp=88 pf=0 blk=1615acc44257f159 din=c8a6259ce7a13383 fnv=6c338504997f35a7
idct16x16 1195 s=16 bp=88 pf=1 blk=1615acc44257f159 din=1d9e140efde29783 fnv=7041a36b48916947
idct16x16 1196 s=16 bp=88 pf=2 blk=1615acc44257f159 din=2515bc54e6347783 fnv=7730b73b5c85ec4d
idct16x16 1197 s=16 bp=88 pf=3 blk=1615acc44257f159 din=c4f144992445f1d8 fnv=5b8d114f0a0732cc
idct16x16 1198 s=16 bp=88 pf=4 blk=1615acc44257f159 din=55fa8741bf9e0383 fnv=1401ca3fb18f6d98
idct16x16 1199 s=16 bp=89 pf=0 blk=2da3eeda9c84fb69 din=c8a6259ce7a13383 fnv=9c8c8c466f173acb
idct16x16 1200 s=16 bp=89 pf=1 blk=2da3eeda9c84fb69 din=1d9e140efde29783 fnv=18d837d1cfece3db
idct16x16 1201 s=16 bp=89 pf=2 blk=2da3eeda9c84fb69 din=2515bc54e6347783 fnv=1a81aacc6e5d24bb
idct16x16 1202 s=16 bp=89 pf=3 blk=2da3eeda9c84fb69 din=c4f144992445f1d8 fnv=4d67c81728713e41
idct16x16 1203 s=16 bp=89 pf=4 blk=2da3eeda9c84fb69 din=55fa8741bf9e0383 fnv=c7f19468abb29b94
idct16x16 1204 s=16 bp=90 pf=0 blk=0b167c1ade926ff9 din=c8a6259ce7a13383 fnv=e77e0f174cd525c3
idct16x16 1205 s=16 bp=90 pf=1 blk=0b167c1ade926ff9 din=1d9e140efde29783 fnv=97f63c587edfaceb
idct16x16 1206 s=16 bp=90 pf=2 blk=0b167c1ade926ff9 din=2515bc54e6347783 fnv=0c333fa4a4b4f2f1
idct16x16 1207 s=16 bp=90 pf=3 blk=0b167c1ade926ff9 din=c4f144992445f1d8 fnv=c81c135460571ed4
idct16x16 1208 s=16 bp=90 pf=4 blk=0b167c1ade926ff9 din=55fa8741bf9e0383 fnv=dc48713094cdf330
idct16x16 1209 s=16 bp=91 pf=0 blk=9435c58601a87b09 din=c8a6259ce7a13383 fnv=fb3a7742f7ca3303
idct16x16 1210 s=16 bp=91 pf=1 blk=9435c58601a87b09 din=1d9e140efde29783 fnv=5cb862ef770afe83
idct16x16 1211 s=16 bp=91 pf=2 blk=9435c58601a87b09 din=2515bc54e6347783 fnv=d9762302efdd1c83
idct16x16 1212 s=16 bp=91 pf=3 blk=9435c58601a87b09 din=c4f144992445f1d8 fnv=40b8e2005dda84c9
idct16x16 1213 s=16 bp=91 pf=4 blk=9435c58601a87b09 din=55fa8741bf9e0383 fnv=381d59a4cfbae877
idct16x16 1214 s=16 bp=92 pf=0 blk=65f362a74d2d1299 din=c8a6259ce7a13383 fnv=266dfca1e811661f
idct16x16 1215 s=16 bp=92 pf=1 blk=65f362a74d2d1299 din=1d9e140efde29783 fnv=762093c062e66cdf
idct16x16 1216 s=16 bp=92 pf=2 blk=65f362a74d2d1299 din=2515bc54e6347783 fnv=87778d555c214f41
idct16x16 1217 s=16 bp=92 pf=3 blk=65f362a74d2d1299 din=c4f144992445f1d8 fnv=e7fe0d449b07bdda
idct16x16 1218 s=16 bp=92 pf=4 blk=65f362a74d2d1299 din=55fa8741bf9e0383 fnv=cdd7bb7845ecf661
idct16x16 1219 s=16 bp=93 pf=0 blk=d4b42cbb638d0da9 din=c8a6259ce7a13383 fnv=fcc4fd5fc87f682b
idct16x16 1220 s=16 bp=93 pf=1 blk=d4b42cbb638d0da9 din=1d9e140efde29783 fnv=97f8df8532fae54b
idct16x16 1221 s=16 bp=93 pf=2 blk=d4b42cbb638d0da9 din=2515bc54e6347783 fnv=b4185a4a23e05a5b
idct16x16 1222 s=16 bp=93 pf=3 blk=d4b42cbb638d0da9 din=c4f144992445f1d8 fnv=c3b4f29211b96092
idct16x16 1223 s=16 bp=93 pf=4 blk=d4b42cbb638d0da9 din=55fa8741bf9e0383 fnv=e77076955a9f305f
idct16x16 1224 s=16 bp=94 pf=0 blk=43190c27006e5839 din=c8a6259ce7a13383 fnv=71cb269616264c3b
idct16x16 1225 s=16 bp=94 pf=1 blk=43190c27006e5839 din=1d9e140efde29783 fnv=b1ec9b93aae20a9b
idct16x16 1226 s=16 bp=94 pf=2 blk=43190c27006e5839 din=2515bc54e6347783 fnv=1e4ef82fc9bb5cd5
idct16x16 1227 s=16 bp=94 pf=3 blk=43190c27006e5839 din=c4f144992445f1d8 fnv=e0a0db07be63ad3b
idct16x16 1228 s=16 bp=94 pf=4 blk=43190c27006e5839 din=55fa8741bf9e0383 fnv=b566ef656177303d
idct16x16 1229 s=16 bp=95 pf=0 blk=49ed1529b0094649 din=c8a6259ce7a13383 fnv=7d80ac470876e2a3
idct16x16 1230 s=16 bp=95 pf=1 blk=49ed1529b0094649 din=1d9e140efde29783 fnv=e66c0f5078d1e243
idct16x16 1231 s=16 bp=95 pf=2 blk=49ed1529b0094649 din=2515bc54e6347783 fnv=b3d7357d30cd5c23
idct16x16 1232 s=16 bp=95 pf=3 blk=49ed1529b0094649 din=c4f144992445f1d8 fnv=8f2c2dc43fde074a
idct16x16 1233 s=16 bp=95 pf=4 blk=49ed1529b0094649 din=55fa8741bf9e0383 fnv=859868f74b3f2d66
idct16x16 1234 s=16 bp=96 pf=0 blk=b2c2fad65d1ab6d9 din=c8a6259ce7a13383 fnv=9e15539e398e631f
idct16x16 1235 s=16 bp=96 pf=1 blk=b2c2fad65d1ab6d9 din=1d9e140efde29783 fnv=f3bfe42149a70577
idct16x16 1236 s=16 bp=96 pf=2 blk=b2c2fad65d1ab6d9 din=2515bc54e6347783 fnv=0ab87e8df85dd27d
idct16x16 1237 s=16 bp=96 pf=3 blk=b2c2fad65d1ab6d9 din=c4f144992445f1d8 fnv=11cb12c27310c3a5
idct16x16 1238 s=16 bp=96 pf=4 blk=b2c2fad65d1ab6d9 din=55fa8741bf9e0383 fnv=ce1b4a49d942be1a
idct16x16 1239 s=16 bp=97 pf=0 blk=5d0d7c59691aa2e9 din=c8a6259ce7a13383 fnv=6baf58d616852683
idct16x16 1240 s=16 bp=97 pf=1 blk=5d0d7c59691aa2e9 din=1d9e140efde29783 fnv=be82516d9bae7893
idct16x16 1241 s=16 bp=97 pf=2 blk=5d0d7c59691aa2e9 din=2515bc54e6347783 fnv=e801e1dc085578c3
idct16x16 1242 s=16 bp=97 pf=3 blk=5d0d7c59691aa2e9 din=c4f144992445f1d8 fnv=54b0bdec3388eb6d
idct16x16 1243 s=16 bp=97 pf=4 blk=5d0d7c59691aa2e9 din=55fa8741bf9e0383 fnv=9c727d47e97316fd
idct16x16 1244 s=16 bp=98 pf=0 blk=b8c159c136130b79 din=c8a6259ce7a13383 fnv=fbb51c5e537d3b07
idct16x16 1245 s=16 bp=98 pf=1 blk=b8c159c136130b79 din=1d9e140efde29783 fnv=dc421fa9cd3adf87
idct16x16 1246 s=16 bp=98 pf=2 blk=b8c159c136130b79 din=2515bc54e6347783 fnv=4a9617220e0a9e31
idct16x16 1247 s=16 bp=98 pf=3 blk=b8c159c136130b79 din=c4f144992445f1d8 fnv=fc9e77a3d7312ad3
idct16x16 1248 s=16 bp=98 pf=4 blk=b8c159c136130b79 din=55fa8741bf9e0383 fnv=1bf17917392a3e8f
idct16x16 1249 s=16 bp=99 pf=0 blk=7b1d0bb635872789 din=c8a6259ce7a13383 fnv=9a8fdc990ae4af03
idct16x16 1250 s=16 bp=99 pf=1 blk=7b1d0bb635872789 din=1d9e140efde29783 fnv=1dcb023d356bba03
idct16x16 1251 s=16 bp=99 pf=2 blk=7b1d0bb635872789 din=2515bc54e6347783 fnv=ece44154e0f92203
idct16x16 1252 s=16 bp=99 pf=3 blk=7b1d0bb635872789 din=c4f144992445f1d8 fnv=1393579e75ee3ec5
idct16x16 1253 s=16 bp=99 pf=4 blk=7b1d0bb635872789 din=55fa8741bf9e0383 fnv=3ac8c901ef60d303
idct16x16 1254 s=16 bp=100 pf=0 blk=f939b5602a31f619 din=c8a6259ce7a13383 fnv=a64f139c4df090db
idct16x16 1255 s=16 bp=100 pf=1 blk=f939b5602a31f619 din=1d9e140efde29783 fnv=596ede6b0f47eb3b
idct16x16 1256 s=16 bp=100 pf=2 blk=f939b5602a31f619 din=2515bc54e6347783 fnv=d45f6dd666bcd1db
idct16x16 1257 s=16 bp=100 pf=3 blk=f939b5602a31f619 din=c4f144992445f1d8 fnv=cdaa11351642caeb
idct16x16 1258 s=16 bp=100 pf=4 blk=f939b5602a31f619 din=55fa8741bf9e0383 fnv=c2298aebb416990f
idct16x16 1259 s=16 bp=101 pf=0 blk=574757937fdd3229 din=c8a6259ce7a13383 fnv=e2b0508fc99afce3
idct16x16 1260 s=16 bp=101 pf=1 blk=574757937fdd3229 din=1d9e140efde29783 fnv=2dc52fc4464c60a3
idct16x16 1261 s=16 bp=101 pf=2 blk=574757937fdd3229 din=2515bc54e6347783 fnv=da19ce5659428b83
idct16x16 1262 s=16 bp=101 pf=3 blk=574757937fdd3229 din=c4f144992445f1d8 fnv=4db6302fc03345f4
idct16x16 1263 s=16 bp=101 pf=4 blk=574757937fdd3229 din=55fa8741bf9e0383 fnv=1e5ba487c810a56c
idct16x16 1264 s=16 bp=102 pf=0 blk=1e8d9751a5f228b9 din=c8a6259ce7a13383 fnv=08beb925c538569b
idct16x16 1265 s=16 bp=102 pf=1 blk=1e8d9751a5f228b9 din=1d9e140efde29783 fnv=45932bfd5e68f6ab
idct16x16 1266 s=16 bp=102 pf=2 blk=1e8d9751a5f228b9 din=2515bc54e6347783 fnv=139ad62caa241793
idct16x16 1267 s=16 bp=102 pf=3 blk=1e8d9751a5f228b9 din=c4f144992445f1d8 fnv=28afcc35fc30c29d
idct16x16 1268 s=16 bp=102 pf=4 blk=1e8d9751a5f228b9 din=55fa8741bf9e0383 fnv=9e7118d014ba2778
idct16x16 1269 s=16 bp=103 pf=0 blk=0693f9c27d51a0c9 din=c8a6259ce7a13383 fnv=181e045e61fbc5a3
idct16x16 1270 s=16 bp=103 pf=1 blk=0693f9c27d51a0c9 din=1d9e140efde29783 fnv=df506d4785cd52a3
idct16x16 1271 s=16 bp=103 pf=2 blk=0693f9c27d51a0c9 din=2515bc54e6347783 fnv=f758cf49f921fe03
idct16x16 1272 s=16 bp=103 pf=3 blk=0693f9c27d51a0c9 din=c4f144992445f1d8 fnv=aab6fcbf3b5a298d
idct16x16 1273 s=16 bp=103 pf=4 blk=0693f9c27d51a0c9 din=55fa8741bf9e0383 fnv=986e51ff58205c2b
idct16x16 1274 s=16 bp=104 pf=0 blk=3afde98b4215ff59 din=c8a6259ce7a13383 fnv=7da05465e003523b
idct16x16 1275 s=16 bp=104 pf=1 blk=3afde98b4215ff59 din=1d9e140efde29783 fnv=346ccff00f064d9b
idct16x16 1276 s=16 bp=104 pf=2 blk=3afde98b4215ff59 din=2515bc54e6347783 fnv=61d2cc54fb717763
idct16x16 1277 s=16 bp=104 pf=3 blk=3afde98b4215ff59 din=c4f144992445f1d8 fnv=c61f04875376705c
idct16x16 1278 s=16 bp=104 pf=4 blk=3afde98b4215ff59 din=55fa8741bf9e0383 fnv=7e16f9027a359029
idct16x16 1279 s=16 bp=105 pf=0 blk=47c6f75bdaebb769 din=c8a6259ce7a13383 fnv=544d11f9ee3804b3
idct16x16 1280 s=16 bp=105 pf=1 blk=47c6f75bdaebb769 din=1d9e140efde29783 fnv=2875ab70d5d048f3
idct16x16 1281 s=16 bp=105 pf=2 blk=47c6f75bdaebb769 din=2515bc54e6347783 fnv=c02a3169a5018543
idct16x16 1282 s=16 bp=105 pf=3 blk=47c6f75bdaebb769 din=c4f144992445f1d8 fnv=6abb2150f3aca249
idct16x16 1283 s=16 bp=105 pf=4 blk=47c6f75bdaebb769 din=55fa8741bf9e0383 fnv=290f6083b7758e43
idct16x16 1284 s=16 bp=106 pf=0 blk=23d09447c2264bf9 din=c8a6259ce7a13383 fnv=a46483b70c1329cb
idct16x16 1285 s=16 bp=106 pf=1 blk=23d09447c2264bf9 din=1d9e140efde29783 fnv=756777e427ad5d6b
idct16x16 1286 s=16 bp=106 pf=2 blk=23d09447c2264bf9 din=2515bc54e6347783 fnv=640a5c9f94ba4ac3
idct16x16 1287 s=16 bp=106 pf=3 blk=23d09447c2264bf9 din=c4f144992445f1d8 fnv=9148bfd9458d9390
idct16x16 1288 s=16 bp=106 pf=4 blk=23d09447c2264bf9 din=55fa8741bf9e0383 fnv=8986331deacc98f1
idct16x16 1289 s=16 bp=107 pf=0 blk=96218c870e717909 din=c8a6259ce7a13383 fnv=4497c05ca2b80d83
idct16x16 1290 s=16 bp=107 pf=1 blk=96218c870e717909 din=1d9e140efde29783 fnv=23f8975c3bd31883
idct16x16 1291 s=16 bp=107 pf=2 blk=96218c870e717909 din=2515bc54e6347783 fnv=b4153ee1fb408083
idct16x16 1292 s=16 bp=107 pf=3 blk=96218c870e717909 din=c4f144992445f1d8 fnv=d7e8b17d08a4c345
idct16x16 1293 s=16 bp=107 pf=4 blk=96218c870e717909 din=55fa8741bf9e0383 fnv=d1b954003b7da983
idct16x16 1294 s=16 bp=108 pf=0 blk=d6cad28bf375ae99 din=c8a6259ce7a13383 fnv=428eaaf15af7dc5b
idct16x16 1295 s=16 bp=108 pf=1 blk=d6cad28bf375ae99 din=1d9e140efde29783 fnv=3c7c91cc87cb74bb
idct16x16 1296 s=16 bp=108 pf=2 blk=d6cad28bf375ae99 din=2515bc54e6347783 fnv=6fc74a413e2af4a3
idct16x16 1297 s=16 bp=108 pf=3 blk=d6cad28bf375ae99 din=c4f144992445f1d8 fnv=cd2f756a5b4a6158
idct16x16 1298 s=16 bp=108 pf=4 blk=d6cad28bf375ae99 din=55fa8741bf9e0383 fnv=e6516eeff7d74a0d
idct16x16 1299 s=16 bp=109 pf=0 blk=638115100e3ac9a9 din=c8a6259ce7a13383 fnv=d608ce3ea83d5773
idct16x16 1300 s=16 bp=109 pf=1 blk=638115100e3ac9a9 din=1d9e140efde29783 fnv=e699b191078c5d73
idct16x16 1301 s=16 bp=109 pf=2 blk=638115100e3ac9a9 din=2515bc54e6347783 fnv=9749e4d19be4bbc3
idct16x16 1302 s=16 bp=109 pf=3 blk=638115100e3ac9a9 din=c4f144992445f1d8 fnv=70c0fbaf6813f458
idct16x16 1303 s=16 bp=109 pf=4 blk=638115100e3ac9a9 din=55fa8741bf9e0383 fnv=674f29646357212b
idct16x16 1304 s=16 bp=110 pf=0 blk=b09b535d8b013439 din=c8a6259ce7a13383 fnv=9bc8f3a16494ae63
idct16x16 1305 s=16 bp=110 pf=1 blk=b09b535d8b013439 din=1d9e140efde29783 fnv=a35a4f74838492e3
idct16x16 1306 s=16 bp=110 pf=2 blk=b09b535d8b013439 din=2515bc54e6347783 fnv=b195014b05728efb
idct16x16 1307 s=16 bp=110 pf=3 blk=b09b535d8b013439 din=c4f144992445f1d8 fnv=ebcdf64a3cdbbea9
idct16x16 1308 s=16 bp=110 pf=4 blk=b09b535d8b013439 din=55fa8741bf9e0383 fnv=2923acd21358a02c
idct16x16 1309 s=16 bp=111 pf=0 blk=cb330c9b8b514249 din=c8a6259ce7a13383 fnv=2ad7dc856e247c83
idct16x16 1310 s=16 bp=111 pf=1 blk=cb330c9b8b514249 din=1d9e140efde29783 fnv=3413edfe2b267303
idct16x16 1311 s=16 bp=111 pf=2 blk=cb330c9b8b514249 din=2515bc54e6347783 fnv=5ab4a0c278e02a83
idct16x16 1312 s=16 bp=111 pf=3 blk=cb330c9b8b514249 din=c4f144992445f1d8 fnv=0cecf0277e1a8137
idct16x16 1313 s=16 bp=111 pf=4 blk=cb330c9b8b514249 din=55fa8741bf9e0383 fnv=1fe546bb15dd7ba8
idct16x16 1314 s=16 bp=112 pf=0 blk=6029359ad26fc4d9 din=c8a6259ce7a13383 fnv=ffa5903019c5555b
idct16x16 1315 s=16 bp=112 pf=1 blk=6029359ad26fc4d9 din=1d9e140efde29783 fnv=48c557a663c8840b
idct16x16 1316 s=16 bp=112 pf=2 blk=6029359ad26fc4d9 din=2515bc54e6347783 fnv=46f964a7dcb0ddbb
idct16x16 1317 s=16 bp=112 pf=3 blk=6029359ad26fc4d9 din=c4f144992445f1d8 fnv=dcfda7eece495e0b
idct16x16 1318 s=16 bp=112 pf=4 blk=6029359ad26fc4d9 din=55fa8741bf9e0383 fnv=f535fa529c455054
idct16x16 1319 s=16 bp=113 pf=0 blk=696d5e534f9c00e9 din=c8a6259ce7a13383 fnv=7e8d0bb387ec9743
idct16x16 1320 s=16 bp=113 pf=1 blk=696d5e534f9c00e9 din=1d9e140efde29783 fnv=dccd52b478c55a43
idct16x16 1321 s=16 bp=113 pf=2 blk=696d5e534f9c00e9 din=2515bc54e6347783 fnv=3e34b24c0226b283
idct16x16 1322 s=16 bp=113 pf=3 blk=696d5e534f9c00e9 din=c4f144992445f1d8 fnv=358b64070920bf5a
idct16x16 1323 s=16 bp=113 pf=4 blk=696d5e534f9c00e9 din=55fa8741bf9e0383 fnv=ba21bafe5315c366
idct16x16 1324 s=16 bp=114 pf=0 blk=c743e85d30d2b979 din=c8a6259ce7a13383 fnv=08260bdfb4923b23
idct16x16 1325 s=16 bp=114 pf=1 blk=c743e85d30d2b979 din=1d9e140efde29783 fnv=c407c00d1ad548c3
idct16x16 1326 s=16 bp=114 pf=2 blk=c743e85d30d2b979 din=2515bc54e6347783 fnv=a69faa1c044a82d3
idct16x16 1327 s=16 bp=114 pf=3 blk=c743e85d30d2b979 din=c4f144992445f1d8 fnv=942f77409d444d24
idct16x16 1328 s=16 bp=114 pf=4 blk=c743e85d30d2b979 din=55fa8741bf9e0383 fnv=16411dcf7c819096
idct16x16 1329 s=16 bp=115 pf=0 blk=7b78952ecdc1a589 din=c8a6259ce7a13383 fnv=82d8214789287213
idct16x16 1330 s=16 bp=115 pf=1 blk=7b78952ecdc1a589 din=1d9e140efde29783 fnv=3630f067c23a3c53
idct16x16 1331 s=16 bp=115 pf=2 blk=7b78952ecdc1a589 din=2515bc54e6347783 fnv=d68022c068864e03
idct16x16 1332 s=16 bp=115 pf=3 blk=7b78952ecdc1a589 din=c4f144992445f1d8 fnv=b48a43e4ab88ecb5
idct16x16 1333 s=16 bp=115 pf=4 blk=7b78952ecdc1a589 din=55fa8741bf9e0383 fnv=45a8c98a4dfdcf47
idct16x16 1334 s=16 bp=116 pf=0 blk=1b46337563fa4419 din=c8a6259ce7a13383 fnv=c885d7b107a81447
idct16x16 1335 s=16 bp=116 pf=1 blk=1b46337563fa4419 din=1d9e140efde29783 fnv=b0eaa837742c49df
idct16x16 1336 s=16 bp=116 pf=2 blk=1b46337563fa4419 din=2515bc54e6347783 fnv=aa73ef9fd0b99a19
idct16x16 1337 s=16 bp=116 pf=3 blk=1b46337563fa4419 din=c4f144992445f1d8 fnv=34d5ffd22d1172d2
idct16x16 1338 s=16 bp=116 pf=4 blk=1b46337563fa4419 din=55fa8741bf9e0383 fnv=33cba48617a3e613
idct16x16 1339 s=16 bp=117 pf=0 blk=51325bfa0b4cee29 din=c8a6259ce7a13383 fnv=e04e098f4699ec43
idct16x16 1340 s=16 bp=117 pf=1 blk=51325bfa0b4cee29 din=1d9e140efde29783 fnv=bde4b55550d59cf3
idct16x16 1341 s=16 bp=117 pf=2 blk=51325bfa0b4cee29 din=2515bc54e6347783 fnv=e8866420dac42ffb
idct16x16 1342 s=16 bp=117 pf=3 blk=51325bfa0b4cee29 din=c4f144992445f1d8 fnv=eed494b5f54555e2
idct16x16 1343 s=16 bp=117 pf=4 blk=51325bfa0b4cee29 din=55fa8741bf9e0383 fnv=443358d554ff6ef6
idct16x16 1344 s=16 bp=118 pf=0 blk=4301fa35d99704b9 din=c8a6259ce7a13383 fnv=39824063cc51ab1b
idct16x16 1345 s=16 bp=118 pf=1 blk=4301fa35d99704b9 din=1d9e140efde29783 fnv=92b75a1b0dad2123
idct16x16 1346 s=16 bp=118 pf=2 blk=4301fa35d99704b9 din=2515bc54e6347783 fnv=d53098a89f4689a9
idct16x16 1347 s=16 bp=118 pf=3 blk=4301fa35d99704b9 din=c4f144992445f1d8 fnv=b2040b009a24eaeb
idct16x16 1348 s=16 bp=118 pf=4 blk=4301fa35d99704b9 din=55fa8741bf9e0383 fnv=99ceb12e569836ee
idct16x16 1349 s=16 bp=119 pf=0 blk=71006a36cff95ec9 din=c8a6259ce7a13383 fnv=ab597520fd5a4273
idct16x16 1350 s=16 bp=119 pf=1 blk=71006a36cff95ec9 din=1d9e140efde29783 fnv=16feec2db8a8cf73
idct16x16 1351 s=16 bp=119 pf=2 blk=71006a36cff95ec9 din=2515bc54e6347783 fnv=274f05f8684f04c3
idct16x16 1352 s=16 bp=119 pf=3 blk=71006a36cff95ec9 din=c4f144992445f1d8 fnv=64e5f4d6c5fb8b47
idct16x16 1353 s=16 bp=119 pf=4 blk=71006a36cff95ec9 din=55fa8741bf9e0383 fnv=039d2d4fb4b92a4c
idct16x16 1354 s=16 bp=120 pf=0 blk=69b3cb18712f9b59 din=c8a6259ce7a13383 fnv=5c9bb45be371e803
idct16x16 1355 s=16 bp=120 pf=1 blk=69b3cb18712f9b59 din=1d9e140efde29783 fnv=35a28d611b06e32b
idct16x16 1356 s=16 bp=120 pf=2 blk=69b3cb18712f9b59 din=2515bc54e6347783 fnv=6b1a39e77c257a25
idct16x16 1357 s=16 bp=120 pf=3 blk=69b3cb18712f9b59 din=c4f144992445f1d8 fnv=40379b9cdd13fac8
idct16x16 1358 s=16 bp=120 pf=4 blk=69b3cb18712f9b59 din=55fa8741bf9e0383 fnv=3ecf103f81849d73
idct16x16 1359 s=16 bp=121 pf=0 blk=d9824e24ee169569 din=c8a6259ce7a13383 fnv=7567b43b3f9a282b
idct16x16 1360 s=16 bp=121 pf=1 blk=d9824e24ee169569 din=1d9e140efde29783 fnv=e223c0978cc6671b
idct16x16 1361 s=16 bp=121 pf=2 blk=d9824e24ee169569 din=2515bc54e6347783 fnv=d951542bdc5d5f2b
idct16x16 1362 s=16 bp=121 pf=3 blk=d9824e24ee169569 din=c4f144992445f1d8 fnv=af07eb16f79d8e41
idct16x16 1363 s=16 bp=121 pf=4 blk=d9824e24ee169569 din=55fa8741bf9e0383 fnv=04552dd73f5408bf
idct16x16 1364 s=16 bp=122 pf=0 blk=6dce57547f1379f9 din=c8a6259ce7a13383 fnv=00b5731cf39e7577
idct16x16 1365 s=16 bp=122 pf=1 blk=6dce57547f1379f9 din=1d9e140efde29783 fnv=58ee07cbfdf13e97
idct16x16 1366 s=16 bp=122 pf=2 blk=6dce57547f1379f9 din=2515bc54e6347783 fnv=95991e444f931b41
idct16x16 1367 s=16 bp=122 pf=3 blk=6dce57547f1379f9 din=c4f144992445f1d8 fnv=6beb51f8bab417a6
idct16x16 1368 s=16 bp=122 pf=4 blk=6dce57547f1379f9 din=55fa8741bf9e0383 fnv=1e10853a407cbf43
idct16x16 1369 s=16 bp=123 pf=0 blk=51774df770227509 din=c8a6259ce7a13383 fnv=b412c1e32987d703
idct16x16 1370 s=16 bp=123 pf=1 blk=51774df770227509 din=1d9e140efde29783 fnv=1fc7787ca6546dc3
idct16x16 1371 s=16 bp=123 pf=2 blk=51774df770227509 din=2515bc54e6347783 fnv=0eb4cd1b7edefa83
idct16x16 1372 s=16 bp=123 pf=3 blk=51774df770227509 din=c4f144992445f1d8 fnv=6a300a65b84e06ab
idct16x16 1373 s=16 bp=123 pf=4 blk=51774df770227509 din=55fa8741bf9e0383 fnv=aab1a06b0e76f7bb
idct16x16 1374 s=16 bp=124 pf=0 blk=a17b2607d8337c99 din=c8a6259ce7a13383 fnv=9f1ad8eeeaee0303
idct16x16 1375 s=16 bp=124 pf=1 blk=a17b2607d8337c99 din=1d9e140efde29783 fnv=7a977f8bf2cf7d2b
idct16x16 1376 s=16 bp=124 pf=2 blk=a17b2607d8337c99 din=2515bc54e6347783 fnv=6fe6e84ec647ffd1
idct16x16 1377 s=16 bp=124 pf=3 blk=a17b2607d8337c99 din=c4f144992445f1d8 fnv=34a799746d13a73d
idct16x16 1378 s=16 bp=124 pf=4 blk=a17b2607d8337c99 din=55fa8741bf9e0383 fnv=1cd7a0196b221c36
idct16x16 1379 s=16 bp=125 pf=0 blk=10cb37b5ae9c67a9 din=c8a6259ce7a13383 fnv=cba7be7e2bb0e15b
idct16x16 1380 s=16 bp=125 pf=1 blk=10cb37b5ae9c67a9 din=1d9e140efde29783 fnv=13f4c39fc31edc6b
idct16x16 1381 s=16 bp=125 pf=2 blk=10cb37b5ae9c67a9 din=2515bc54e6347783 fnv=f35fc56ccbc417db
idct16x16 1382 s=16 bp=125 pf=3 blk=10cb37b5ae9c67a9 din=c4f144992445f1d8 fnv=49bcf63dca7f71cb
idct16x16 1383 s=16 bp=125 pf=4 blk=10cb37b5ae9c67a9 din=55fa8741bf9e0383 fnv=b36152bf6fbef70b
idct16x16 1384 s=16 bp=126 pf=0 blk=4a5c70d4f4172239 din=c8a6259ce7a13383 fnv=b9af266c2e2f49a7
idct16x16 1385 s=16 bp=126 pf=1 blk=4a5c70d4f4172239 din=1d9e140efde29783 fnv=511b7f92b97ff56f
idct16x16 1386 s=16 bp=126 pf=2 blk=4a5c70d4f4172239 din=2515bc54e6347783 fnv=025bab00413a950d
idct16x16 1387 s=16 bp=126 pf=3 blk=4a5c70d4f4172239 din=c4f144992445f1d8 fnv=89331ab7731699ab
idct16x16 1388 s=16 bp=126 pf=4 blk=4a5c70d4f4172239 din=55fa8741bf9e0383 fnv=21c8e2d591164f59
idct16x16 1389 s=16 bp=127 pf=0 blk=dcfb41d2a1880049 din=c8a6259ce7a13383 fnv=5242fa6a156c82a3
idct16x16 1390 s=16 bp=127 pf=1 blk=dcfb41d2a1880049 din=1d9e140efde29783 fnv=2745eb4e978c7043
idct16x16 1391 s=16 bp=127 pf=2 blk=dcfb41d2a1880049 din=2515bc54e6347783 fnv=54f865b51c467823
idct16x16 1392 s=16 bp=127 pf=3 blk=dcfb41d2a1880049 din=c4f144992445f1d8 fnv=e460e3e6b04eeb3f
idct16x16 1393 s=16 bp=127 pf=4 blk=dcfb41d2a1880049 din=55fa8741bf9e0383 fnv=d3d5647186485a32
idct16x16 1394 s=16 bp=128 pf=0 blk=268e45a3488ce0d9 din=c8a6259ce7a13383 fnv=66ed8cb8f5096553
idct16x16 1395 s=16 bp=128 pf=1 blk=268e45a3488ce0d9 din=1d9e140efde29783 fnv=6db0761dc2c3ee73
idct16x16 1396 s=16 bp=128 pf=2 blk=268e45a3488ce0d9 din=2515bc54e6347783 fnv=e7b6f18cb7e1582d
idct16x16 1397 s=16 bp=128 pf=3 blk=268e45a3488ce0d9 din=c4f144992445f1d8 fnv=1bfa0df5808f9049
idct16x16 1398 s=16 bp=128 pf=4 blk=268e45a3488ce0d9 din=55fa8741bf9e0383 fnv=5cd2b22f2514faaf
idct16x16 1399 s=16 bp=129 pf=0 blk=fb1bf64984e4bce9 din=c8a6259ce7a13383 fnv=5fe6e67f6cb26ac3
idct16x16 1400 s=16 bp=129 pf=1 blk=fb1bf64984e4bce9 din=1d9e140efde29783 fnv=d09b5880f3389823
idct16x16 1401 s=16 bp=129 pf=2 blk=fb1bf64984e4bce9 din=2515bc54e6347783 fnv=757e6a8a2e3ffcc3
idct16x16 1402 s=16 bp=129 pf=3 blk=fb1bf64984e4bce9 din=c4f144992445f1d8 fnv=f1fc59a73fb32cd6
idct16x16 1403 s=16 bp=129 pf=4 blk=fb1bf64984e4bce9 din=55fa8741bf9e0383 fnv=edd7706b7c2fb5d9
idct16x16 1404 s=16 bp=130 pf=0 blk=39ec479882d89579 din=c8a6259ce7a13383 fnv=02ea78ec819c4763
idct16x16 1405 s=16 bp=130 pf=1 blk=39ec479882d89579 din=1d9e140efde29783 fnv=15fc817d4d46a78b
idct16x16 1406 s=16 bp=130 pf=2 blk=39ec479882d89579 din=2515bc54e6347783 fnv=bf7e7281be436879
idct16x16 1407 s=16 bp=130 pf=3 blk=39ec479882d89579 din=c4f144992445f1d8 fnv=481f4b608bc552e8
idct16x16 1408 s=16 bp=130 pf=4 blk=39ec479882d89579 din=55fa8741bf9e0383 fnv=f56889fcff6dedcf
idct16x16 1409 s=16 bp=131 pf=0 blk=b68bf6fa0a74a189 din=c8a6259ce7a13383 fnv=e8a6dedd18321503
idct16x16 1410 s=16 bp=131 pf=1 blk=b68bf6fa0a74a189 din=1d9e140efde29783 fnv=6be2048142b92003
idct16x16 1411 s=16 bp=131 pf=2 blk=b68bf6fa0a74a189 din=2515bc54e6347783 fnv=3afb4398ee468803
idct16x16 1412 s=16 bp=131 pf=3 blk=b68bf6fa0a74a189 din=c4f144992445f1d8 fnv=61aa59e2833ba4c5
idct16x16 1413 s=16 bp=131 pf=4 blk=b68bf6fa0a74a189 din=55fa8741bf9e0383 fnv=88dfcb45fcae3903
idct16x16 1414 s=16 bp=132 pf=0 blk=a8a423818f34e019 din=c8a6259ce7a13383 fnv=081d1b24366e1383
idct16x16 1415 s=16 bp=132 pf=1 blk=a8a423818f34e019 din=1d9e140efde29783 fnv=b05a4a0b414aa903
idct16x16 1416 s=16 bp=132 pf=2 blk=a8a423818f34e019 din=2515bc54e6347783 fnv=d132c334f3ff8e03
idct16x16 1417 s=16 bp=132 pf=3 blk=a8a423818f34e019 din=c4f144992445f1d8 fnv=4041fb75ffc0c2ea
idct16x16 1418 s=16 bp=132 pf=4 blk=a8a423818f34e019 din=55fa8741bf9e0383 fnv=41670b2ada284068
idct16x16 1419 s=16 bp=133 pf=0 blk=08ebf3ef7de80c29 din=c8a6259ce7a13383 fnv=37eec0328f8a3b03
idct16x16 1420 s=16 bp=133 pf=1 blk=08ebf3ef7de80c29 din=1d9e140efde29783 fnv=bb29e5d6ba114603
idct16x16 1421 s=16 bp=133 pf=2 blk=08ebf3ef7de80c29 din=2515bc54e6347783 fnv=8a4324ee659eae03
idct16x16 1422 s=16 bp=133 pf=3 blk=08ebf3ef7de80c29 din=c4f144992445f1d8 fnv=b0f23b37fa93cac5
idct16x16 1423 s=16 bp=133 pf=4 blk=08ebf3ef7de80c29 din=55fa8741bf9e0383 fnv=d827ac9b74065f03
idct16x16 1424 s=16 bp=134 pf=0 blk=28b6fbe973ea72b9 din=c8a6259ce7a13383 fnv=0744c5c350477903
idct16x16 1425 s=16 bp=134 pf=1 blk=28b6fbe973ea72b9 din=1d9e140efde29783 fnv=29b3364fe6e7f983
idct16x16 1426 s=16 bp=134 pf=2 blk=28b6fbe973ea72b9 din=2515bc54e6347783 fnv=9f14acc848ea49a3
idct16x16 1427 s=16 bp=134 pf=3 blk=28b6fbe973ea72b9 din=c4f144992445f1d8 fnv=3b26ffdd40597dbe
idct16x16 1428 s=16 bp=134 pf=4 blk=28b6fbe973ea72b9 din=55fa8741bf9e0383 fnv=6ddcfcf58232a8c2
idct16x16 1429 s=16 bp=135 pf=0 blk=3043ec33ef15dac9 din=c8a6259ce7a13383 fnv=5525d6ae2d63af03
idct16x16 1430 s=16 bp=135 pf=1 blk=3043ec33ef15dac9 din=1d9e140efde29783 fnv=d860fc5257eaba03
idct16x16 1431 s=16 bp=135 pf=2 blk=3043ec33ef15dac9 din=2515bc54e6347783 fnv=a77a3b6a03782203
idct16x16 1432 s=16 bp=135 pf=3 blk=3043ec33ef15dac9 din=c4f144992445f1d8 fnv=ce2951b3986d3ec5
idct16x16 1433 s=16 bp=135 pf=4 blk=3043ec33ef15dac9 din=55fa8741bf9e0383 fnv=f55ec31711dfd303
idct16x16 1434 s=16 bp=136 pf=0 blk=1137cc33ce5fa959 din=c8a6259ce7a13383 fnv=d0c341b025f4a283
idct16x16 1435 s=16 bp=136 pf=1 blk=1137cc33ce5fa959 din=1d9e140efde29783 fnv=fcb4c6340c22cf03
idct16x16 1436 s=16 bp=136 pf=2 blk=1137cc33ce5fa959 din=2515bc54e6347783 fnv=1ef5c47f24f9b363
idct16x16 1437 s=16 bp=136 pf=3 blk=1137cc33ce5fa959 din=c4f144992445f1d8 fnv=d15e5915e276ad14
idct16x16 1438 s=16 bp=136 pf=4 blk=1137cc33ce5fa959 din=55fa8741bf9e0383 fnv=07d5a4caf979efd9
idct16x16 1439 s=16 bp=137 pf=0 blk=2ca3724724c15169 din=c8a6259ce7a13383 fnv=3a1e3974982fc7c3
idct16x16 1440 s=16 bp=137 pf=1 blk=2ca3724724c15169 din=1d9e140efde29783 fnv=1c2abb3d5ce4d2c3
idct16x16 1441 s=16 bp=137 pf=2 blk=2ca3724724c15169 din=2515bc54e6347783 fnv=199a78eade8c3ac3
idct16x16 1442 s=16 bp=137 pf=3 blk=2ca3724724c15169 din=c4f144992445f1d8 fnv=d270918b94ca9d85
idct16x16 1443 s=16 bp=137 pf=4 blk=2ca3724724c15169 din=55fa8741bf9e0383 fnv=9642440e66e9a5c3
idct16x16 1444 s=16 bp=138 pf=0 blk=bd7af316f5cb55f9 din=c8a6259ce7a13383 fnv=b37964e1691acd03
idct16x16 1445 s=16 bp=138 pf=1 blk=bd7af316f5cb55f9 din=1d9e140efde29783 fnv=4d934972aea17903
idct16x16 1446 s=16 bp=138 pf=2 blk=bd7af316f5cb55f9 din=2515bc54e6347783 fnv=bfc32f30fa947e43
idct16x16 1447 s=16 bp=138 pf=3 blk=bd7af316f5cb55f9 din=c4f144992445f1d8 fnv=fdd465dbe74d9967
idct16x16 1448 s=16 bp=138 pf=4 blk=bd7af316f5cb55f9 din=55fa8741bf9e0383 fnv=fab646ec91ae52d1
idct16x16 1449 s=16 bp=139 pf=0 blk=67a2f8594b6d7309 din=c8a6259ce7a13383 fnv=bc4730f16c4ca783
idct16x16 1450 s=16 bp=139 pf=1 blk=67a2f8594b6d7309 din=1d9e140efde29783 fnv=9ba807f10567b283
idct16x16 1451 s=16 bp=139 pf=2 blk=67a2f8594b6d7309 din=2515bc54e6347783 fnv=2bc4af76c4d51a83
idct16x16 1452 s=16 bp=139 pf=3 blk=67a2f8594b6d7309 din=c4f144992445f1d8 fnv=4f982211d2395d45
idct16x16 1453 s=16 bp=139 pf=4 blk=67a2f8594b6d7309 din=55fa8741bf9e0383 fnv=4968c49505124383
idct16x16 1454 s=16 bp=140 pf=0 blk=e5c4aabb8ce01899 din=c8a6259ce7a13383 fnv=1f4deb57b33c8d03
idct16x16 1455 s=16 bp=140 pf=1 blk=e5c4aabb8ce01899 din=1d9e140efde29783 fnv=5b47b6d2265e7003
idct16x16 1456 s=16 bp=140 pf=2 blk=e5c4aabb8ce01899 din=2515bc54e6347783 fnv=a049a1dddf4df043
idct16x16 1457 s=16 bp=140 pf=3 blk=e5c4aabb8ce01899 din=c4f144992445f1d8 fnv=f7a3f7e18d1a023a
idct16x16 1458 s=16 bp=140 pf=4 blk=e5c4aabb8ce01899 din=55fa8741bf9e0383 fnv=06c0490944c4658e
idct16x16 1459 s=16 bp=141 pf=0 blk=f3be4e9cca8e23a9 din=c8a6259ce7a13383 fnv=7794121af9875fc3
idct16x16 1460 s=16 bp=141 pf=1 blk=f3be4e9cca8e23a9 din=1d9e140efde29783 fnv=59a093e3be3c6ac3
idct16x16 1461 s=16 bp=141 pf=2 blk=f3be4e9cca8e23a9 din=2515bc54e6347783 fnv=571051913fe3d2c3
idct16x16 1462 s=16 bp=141 pf=3 blk=f3be4e9cca8e23a9 din=c4f144992445f1d8 fnv=0fe66a31f6223585
idct16x16 1463 s=16 bp=141 pf=4 blk=f3be4e9cca8e23a9 din=55fa8741bf9e0383 fnv=d3b81cb4c8413dc3
idct16x16 1464 s=16 bp=142 pf=0 blk=03ad0b65d2cdfe39 din=c8a6259ce7a13383 fnv=d9451f8f58803303
idct16x16 1465 s=16 bp=142 pf=1 blk=03ad0b65d2cdfe39 din=1d9e140efde29783 fnv=0b4db65a90e51f83
idct16x16 1466 s=16 bp=142 pf=2 blk=03ad0b65d2cdfe39 din=2515bc54e6347783 fnv=c454e7885ff9bba3
idct16x16 1467 s=16 bp=142 pf=3 blk=03ad0b65d2cdfe39 din=c4f144992445f1d8 fnv=5c85705ab1dc0c30
idct16x16 1468 s=16 bp=142 pf=4 blk=03ad0b65d2cdfe39 din=55fa8741bf9e0383 fnv=6c8f722ff57a1527
idct16x16 1469 s=16 bp=143 pf=0 blk=88807869e3d3fc49 din=c8a6259ce7a13383 fnv=18b4f15d3c85b783
idct16x16 1470 s=16 bp=143 pf=1 blk=88807869e3d3fc49 din=1d9e140efde29783 fnv=f815c85cd5a0c283
idct16x16 1471 s=16 bp=143 pf=2 blk=88807869e3d3fc49 din=2515bc54e6347783 fnv=88326fe2950e2a83
idct16x16 1472 s=16 bp=143 pf=3 blk=88807869e3d3fc49 din=c4f144992445f1d8 fnv=ac05e27da2726d45
idct16x16 1473 s=16 bp=143 pf=4 blk=88807869e3d3fc49 din=55fa8741bf9e0383 fnv=a5d68500d54b5383
idct16x16 1474 s=16 bp=144 pf=0 blk=b4287e384453eed9 din=c8a6259ce7a13383 fnv=1c4801c0d340ee03
idct16x16 1475 s=16 bp=144 pf=1 blk=b4287e384453eed9 din=1d9e140efde29783 fnv=5205f59139db4c83
idct16x16 1476 s=16 bp=144 pf=2 blk=b4287e384453eed9 din=2515bc54e6347783 fnv=409c2e78cc963163
idct16x16 1477 s=16 bp=144 pf=3 blk=b4287e384453eed9 din=c4f144992445f1d8 fnv=eb9fcc599e2e62df
idct16x16 1478 s=16 bp=144 pf=4 blk=b4287e384453eed9 din=55fa8741bf9e0383 fnv=e7e20e16aa9905ca
idct16x16 1479 s=16 bp=145 pf=0 blk=458aec3819881ae9 din=c8a6259ce7a13383 fnv=eb35f130ff8a5783
idct16x16 1480 s=16 bp=145 pf=1 blk=458aec3819881ae9 din=1d9e140efde29783 fnv=ca96c83098a56283
idct16x16 1481 s=16 bp=145 pf=2 blk=458aec3819881ae9 din=2515bc54e6347783 fnv=5ab36fb65812ca83
idct16x16 1482 s=16 bp=145 pf=3 blk=458aec3819881ae9 din=c4f144992445f1d8 fnv=7e86e25165770d45
idct16x16 1483 s=16 bp=145 pf=4 blk=458aec3819881ae9 din=55fa8741bf9e0383 fnv=785784d4984ff383
idct16x16 1484 s=16 bp=146 pf=0 blk=7f1ab656c16a4379 din=c8a6259ce7a13383 fnv=ca40d9ec04d29183
idct16x16 1485 s=16 bp=146 pf=1 blk=7f1ab656c16a4379 din=1d9e140efde29783 fnv=dd36a2851e731683
idct16x16 1486 s=16 bp=146 pf=2 blk=7f1ab656c16a4379 din=2515bc54e6347783 fnv=5e59365283d3e283
idct16x16 1487 s=16 bp=146 pf=3 blk=7f1ab656c16a4379 din=c4f144992445f1d8 fnv=9e160e7ed595afd0
idct16x16 1488 s=16 bp=146 pf=4 blk=7f1ab656c16a4379 din=55fa8741bf9e0383 fnv=77d9a2f52ececb37
idct16x16 1489 s=16 bp=147 pf=0 blk=97d25a625fb11f89 din=c8a6259ce7a13383 fnv=02d9d0bddc990413
idct16x16 1490 s=16 bp=147 pf=1 blk=97d25a625fb11f89 din=1d9e140efde29783 fnv=54f14fba832f9053
idct16x16 1491 s=16 bp=147 pf=2 blk=97d25a625fb11f89 din=2515bc54e6347783 fnv=bac849c64fc83003
idct16x16 1492 s=16 bp=147 pf=3 blk=97d25a625fb11f89 din=c4f144992445f1d8 fnv=2f1eea59c492c4e4
idct16x16 1493 s=16 bp=147 pf=4 blk=97d25a625fb11f89 din=55fa8741bf9e0383 fnv=907345bf5af122c9
idct16x16 1494 s=16 bp=148 pf=0 blk=66dae090ac2f2e19 din=c8a6259ce7a13383 fnv=05b4fe6c4f9da2c3
idct16x16 1495 s=16 bp=148 pf=1 blk=66dae090ac2f2e19 din=1d9e140efde29783 fnv=fa0b851ae5546de3
idct16x16 1496 s=16 bp=148 pf=2 blk=66dae090ac2f2e19 din=2515bc54e6347783 fnv=037e2e7bd6f47ebd
idct16x16 1497 s=16 bp=148 pf=3 blk=66dae090ac2f2e19 din=c4f144992445f1d8 fnv=400e88a24a4c6975
idct16x16 1498 s=16 bp=148 pf=4 blk=66dae090ac2f2e19 din=55fa8741bf9e0383 fnv=ae310fb086ee65c7
idct16x16 1499 s=16 bp=149 pf=0 blk=ced504e0389bc829 din=c8a6259ce7a13383 fnv=1525d9d74d038833
idct16x16 1500 s=16 bp=149 pf=1 blk=ced504e0389bc829 din=1d9e140efde29783 fnv=9056cde8213a1003
idct16x16 1501 s=16 bp=149 pf=2 blk=ced504e0389bc829 din=2515bc54e6347783 fnv=d87f55972175067b
idct16x16 1502 s=16 bp=149 pf=3 blk=ced504e0389bc829 din=c4f144992445f1d8 fnv=46bab4e97c531aa6
idct16x16 1503 s=16 bp=149 pf=4 blk=ced504e0389bc829 din=55fa8741bf9e0383 fnv=067e9e01bc690c52
idct16x16 1504 s=16 bp=150 pf=0 blk=bfb360ab69b34eb9 din=c8a6259ce7a13383 fnv=c55583988a395dd7
idct16x16 1505 s=16 bp=150 pf=1 blk=bfb360ab69b34eb9 din=1d9e140efde29783 fnv=094ac520d6b0f3b7
idct16x16 1506 s=16 bp=150 pf=2 blk=bfb360ab69b34eb9 din=2515bc54e6347783 fnv=647ba9d7b764fdbd
idct16x16 1507 s=16 bp=150 pf=3 blk=bfb360ab69b34eb9 din=c4f144992445f1d8 fnv=5cafa1501dec601c
idct16x16 1508 s=16 bp=150 pf=4 blk=bfb360ab69b34eb9 din=55fa8741bf9e0383 fnv=d2374efdca006115
idct16x16 1509 s=16 bp=151 pf=0 blk=def31851e17f98c9 din=c8a6259ce7a13383 fnv=127d4695be6734b3
idct16x16 1510 s=16 bp=151 pf=1 blk=def31851e17f98c9 din=1d9e140efde29783 fnv=1c1a2e2955d85353
idct16x16 1511 s=16 bp=151 pf=2 blk=def31851e17f98c9 din=2515bc54e6347783 fnv=3f8acaac9a40dd83
idct16x16 1512 s=16 bp=151 pf=3 blk=def31851e17f98c9 din=c4f144992445f1d8 fnv=38ded93e4ac81327
idct16x16 1513 s=16 bp=151 pf=4 blk=def31851e17f98c9 din=55fa8741bf9e0383 fnv=c1cda2cb8bbfde73
idct16x16 1514 s=16 bp=152 pf=0 blk=e8963ccf7add4559 din=c8a6259ce7a13383 fnv=30f15c0e928b3d37
idct16x16 1515 s=16 bp=152 pf=1 blk=e8963ccf7add4559 din=1d9e140efde29783 fnv=97f86632a6988bb7
idct16x16 1516 s=16 bp=152 pf=2 blk=e8963ccf7add4559 din=2515bc54e6347783 fnv=96ca161d9a9fc8a1
idct16x16 1517 s=16 bp=152 pf=3 blk=e8963ccf7add4559 din=c4f144992445f1d8 fnv=6fb971d28de947d3
idct16x16 1518 s=16 bp=152 pf=4 blk=e8963ccf7add4559 din=55fa8741bf9e0383 fnv=9409b1ecf6ab152b
idct16x16 1519 s=16 bp=153 pf=0 blk=6cfd6aa09c8e2f69 din=c8a6259ce7a13383 fnv=f7ff44e24264b2fb
idct16x16 1520 s=16 bp=153 pf=1 blk=6cfd6aa09c8e2f69 din=1d9e140efde29783 fnv=9ee80f37e3d120fb
idct16x16 1521 s=16 bp=153 pf=2 blk=6cfd6aa09c8e2f69 din=2515bc54e6347783 fnv=136f05cde055bb6b
idct16x16 1522 s=16 bp=153 pf=3 blk=6cfd6aa09c8e2f69 din=c4f144992445f1d8 fnv=0906499e2dfa96f6
idct16x16 1523 s=16 bp=153 pf=4 blk=6cfd6aa09c8e2f69 din=55fa8741bf9e0383 fnv=39abffbcae44ebed
idct16x16 1524 s=16 bp=154 pf=0 blk=c23566fd290a83f9 din=c8a6259ce7a13383 fnv=33a6a9bbf3129d43
idct16x16 1525 s=16 bp=154 pf=1 blk=c23566fd290a83f9 din=1d9e140efde29783 fnv=ff5c67aeb0ee3cbb
idct16x16 1526 s=16 bp=154 pf=2 blk=c23566fd290a83f9 din=2515bc54e6347783 fnv=eedd39d7d8d30cad
idct16x16 1527 s=16 bp=154 pf=3 blk=c23566fd290a83f9 din=c4f144992445f1d8 fnv=28ee6925617231b9
idct16x16 1528 s=16 bp=154 pf=4 blk=c23566fd290a83f9 din=55fa8741bf9e0383 fnv=44adf4217ff83815
idct16x16 1529 s=16 bp=155 pf=0 blk=69157276eb226f09 din=c8a6259ce7a13383 fnv=7f9ca1855f375603
idct16x16 1530 s=16 bp=155 pf=1 blk=69157276eb226f09 din=1d9e140efde29783 fnv=209ae455f15e8bc3
idct16x16 1531 s=16 bp=155 pf=2 blk=69157276eb226f09 din=2515bc54e6347783 fnv=78ef765768de0683
idct16x16 1532 s=16 bp=155 pf=3 blk=69157276eb226f09 din=c4f144992445f1d8 fnv=50125e244db8f6af
idct16x16 1533 s=16 bp=155 pf=4 blk=69157276eb226f09 din=55fa8741bf9e0383 fnv=cb92db39bb461f56
idct16x16 1534 s=16 bp=156 pf=0 blk=5c54d3d1bf4fe699 din=c8a6259ce7a13383 fnv=52baa31f4d52874f
idct16x16 1535 s=16 bp=156 pf=1 blk=5c54d3d1bf4fe699 din=1d9e140efde29783 fnv=1a0783940e88479f
idct16x16 1536 s=16 bp=156 pf=2 blk=5c54d3d1bf4fe699 din=2515bc54e6347783 fnv=0b451458a77db94d
idct16x16 1537 s=16 bp=156 pf=3 blk=5c54d3d1bf4fe699 din=c4f144992445f1d8 fnv=ee7a603f91faef1c
idct16x16 1538 s=16 bp=156 pf=4 blk=5c54d3d1bf4fe699 din=55fa8741bf9e0383 fnv=fbdc4dadf11e6589
idct16x16 1539 s=16 bp=157 pf=0 blk=db60dc8a48d1c1a9 din=c8a6259ce7a13383 fnv=bebc9463b8fcffcb
idct16x16 1540 s=16 bp=157 pf=1 blk=db60dc8a48d1c1a9 din=1d9e140efde29783 fnv=d20fec4befe7557b
idct16x16 1541 s=16 bp=157 pf=2 blk=db60dc8a48d1c1a9 din=2515bc54e6347783 fnv=a35fefae10b7016b
idct16x16 1542 s=16 bp=157 pf=3 blk=db60dc8a48d1c1a9 din=c4f144992445f1d8 fnv=9d104e5475e6820a
idct16x16 1543 s=16 bp=157 pf=4 blk=db60dc8a48d1c1a9 din=55fa8741bf9e0383 fnv=d2b95d81aee78311
idct16x16 1544 s=16 bp=158 pf=0 blk=c826bc73b975ec39 din=c8a6259ce7a13383 fnv=e52c94f6c141b3f3
idct16x16 1545 s=16 bp=158 pf=1 blk=c826bc73b975ec39 din=1d9e140efde29783 fnv=ef14aebecee5a583
idct16x16 1546 s=16 bp=158 pf=2 blk=c826bc73b975ec39 din=2515bc54e6347783 fnv=3ec8e246c59477e9
idct16x16 1547 s=16 bp=158 pf=3 blk=c826bc73b975ec39 din=c4f144992445f1d8 fnv=6ae36b84a39dc238
idct16x16 1548 s=16 bp=158 pf=4 blk=c826bc73b975ec39 din=55fa8741bf9e0383 fnv=6e691a1fa8e139b4
idct16x16 1549 s=16 bp=159 pf=0 blk=05a0e656caccba49 din=c8a6259ce7a13383 fnv=3ba6776d93436c43
idct16x16 1550 s=16 bp=159 pf=1 blk=05a0e656caccba49 din=1d9e140efde29783 fnv=c2cf923b52773ca3
idct16x16 1551 s=16 bp=159 pf=2 blk=05a0e656caccba49 din=2515bc54e6347783 fnv=63b362e34399c8c3
idct16x16 1552 s=16 bp=159 pf=3 blk=05a0e656caccba49 din=c4f144992445f1d8 fnv=4459d07f89fe5a1b
idct16x16 1553 s=16 bp=159 pf=4 blk=05a0e656caccba49 din=55fa8741bf9e0383 fnv=487b94272866fb43
idct16x16 1554 s=16 bp=160 pf=0 blk=874402ef14550ad9 din=c8a6259ce7a13383 fnv=a029835865670c87
idct16x16 1555 s=16 bp=160 pf=1 blk=874402ef14550ad9 din=1d9e140efde29783 fnv=e0c4da213202f2bf
idct16x16 1556 s=16 bp=160 pf=2 blk=874402ef14550ad9 din=2515bc54e6347783 fnv=606efe36c170d9a1
idct16x16 1557 s=16 bp=160 pf=3 blk=874402ef14550ad9 din=c4f144992445f1d8 fnv=429e84fe44fe64f0
idct16x16 1558 s=16 bp=160 pf=4 blk=874402ef14550ad9 din=55fa8741bf9e0383 fnv=21f86c68d1e4c312
idct16x16 1559 s=16 bp=161 pf=0 blk=b0aba2b8e514d6e9 din=c8a6259ce7a13383 fnv=1981f07faddecb83
idct16x16 1560 s=16 bp=161 pf=1 blk=b0aba2b8e514d6e9 din=1d9e140efde29783 fnv=9450e8426402f2d3
idct16x16 1561 s=16 bp=161 pf=2 blk=b0aba2b8e514d6e9 din=2515bc54e6347783 fnv=c625bd1d7d1d8a23
idct16x16 1562 s=16 bp=161 pf=3 blk=b0aba2b8e514d6e9 din=c4f144992445f1d8 fnv=3aa9e51a80cc9d34
idct16x16 1563 s=16 bp=161 pf=4 blk=b0aba2b8e514d6e9 din=55fa8741bf9e0383 fnv=164e7a7246b91b36
idct16x16 1564 s=16 bp=162 pf=0 blk=550b5bbdb4941f79 din=c8a6259ce7a13383 fnv=6e1da27606acc3a7
idct16x16 1565 s=16 bp=162 pf=1 blk=550b5bbdb4941f79 din=1d9e140efde29783 fnv=f871d9fc146fea67
idct16x16 1566 s=16 bp=162 pf=2 blk=550b5bbdb4941f79 din=2515bc54e6347783 fnv=638fada275a5201d
idct16x16 1567 s=16 bp=162 pf=3 blk=550b5bbdb4941f79 din=c4f144992445f1d8 fnv=b3e4df6e69fc385d
idct16x16 1568 s=16 bp=162 pf=4 blk=550b5bbdb4941f79 din=55fa8741bf9e0383 fnv=945a71ff6a0ac604
idct16x16 1569 s=16 bp=163 pf=0 blk=09c9656858681b89 din=c8a6259ce7a13383 fnv=884a5e66235cf103
idct16x16 1570 s=16 bp=163 pf=1 blk=09c9656858681b89 din=1d9e140efde29783 fnv=0b85840a4de3fc03
idct16x16 1571 s=16 bp=163 pf=2 blk=09c9656858681b89 din=2515bc54e6347783 fnv=da9ec321f9716403
idct16x16 1572 s=16 bp=163 pf=3 blk=09c9656858681b89 din=c4f144992445f1d8 fnv=014dd96b8e6680c5
idct16x16 1573 s=16 bp=163 pf=4 blk=09c9656858681b89 din=55fa8741bf9e0383 fnv=28834acf07d91503
idct16x16 1574 s=16 bp=164 pf=0 blk=e15f368b73cdca19 din=c8a6259ce7a13383 fnv=5af2e2caa2035e1b
idct16x16 1575 s=16 bp=164 pf=1 blk=e15f368b73cdca19 din=1d9e140efde29783 fnv=afb06abaec69a78b
idct16x16 1576 s=16 bp=164 pf=2 blk=e15f368b73cdca19 din=2515bc54e6347783 fnv=a64d022c94fb62bb
idct16x16 1577 s=16 bp=164 pf=3 blk=e15f368b73cdca19 din=c4f144992445f1d8 fnv=1f3450950c487114
idct16x16 1578 s=16 bp=164 pf=4 blk=e15f368b73cdca19 din=55fa8741bf9e0383 fnv=ccd4b638d1a5e357
idct16x16 1579 s=16 bp=165 pf=0 blk=b2ac51b7af98e629 din=c8a6259ce7a13383 fnv=637ffc9eb95dc2a3
idct16x16 1580 s=16 bp=165 pf=1 blk=b2ac51b7af98e629 din=1d9e140efde29783 fnv=1f283fba53ecd063
idct16x16 1581 s=16 bp=165 pf=2 blk=b2ac51b7af98e629 din=2515bc54e6347783 fnv=91b66ea247f57103
idct16x16 1582 s=16 bp=165 pf=3 blk=b2ac51b7af98e629 din=c4f144992445f1d8 fnv=3300685bf4358c73
idct16x16 1583 s=16 bp=165 pf=4 blk=b2ac51b7af98e629 din=55fa8741bf9e0383 fnv=517abee3cf28ba16
idct16x16 1584 s=16 bp=166 pf=0 blk=8a7f0841a418bcb9 din=c8a6259ce7a13383 fnv=d99e8d72ea833dab
idct16x16 1585 s=16 bp=166 pf=1 blk=8a7f0841a418bcb9 din=1d9e140efde29783 fnv=b1a11ec0a3c7a29b
idct16x16 1586 s=16 bp=166 pf=2 blk=8a7f0841a418bcb9 din=2515bc54e6347783 fnv=8680cfc48c66df63
idct16x16 1587 s=16 bp=166 pf=3 blk=8a7f0841a418bcb9 din=c4f144992445f1d8 fnv=619f377ba9756fe0
idct16x16 1588 s=16 bp=166 pf=4 blk=8a7f0841a418bcb9 din=55fa8741bf9e0383 fnv=526ba24be2781fae
idct16x16 1589 s=16 bp=167 pf=0 blk=dc0bbedfb32014c9 din=c8a6259ce7a13383 fnv=e47e77e20a336ea3
idct16x16 1590 s=16 bp=167 pf=1 blk=dc0bbedfb32014c9 din=1d9e140efde29783 fnv=a81a25eb55bf2b23
idct16x16 1591 s=16 bp=167 pf=2 blk=dc0bbedfb32014c9 din=2515bc54e6347783 fnv=8d28a272904a5203
idct16x16 1592 s=16 bp=167 pf=3 blk=dc0bbedfb32014c9 din=c4f144992445f1d8 fnv=3e0c6726a7a6c06e
idct16x16 1593 s=16 bp=167 pf=4 blk=dc0bbedfb32014c9 din=55fa8741bf9e0383 fnv=a842cd80a6464603
idct16x16 1594 s=16 bp=168 pf=0 blk=e7b666a6437f5359 din=c8a6259ce7a13383 fnv=b705554f047dc0cb
idct16x16 1595 s=16 bp=168 pf=1 blk=e7b666a6437f5359 din=1d9e140efde29783 fnv=37d4145471d5d94b
idct16x16 1596 s=16 bp=168 pf=2 blk=e7b666a6437f5359 din=2515bc54e6347783 fnv=bb69342838bd46c3
idct16x16 1597 s=16 bp=168 pf=3 blk=e7b666a6437f5359 din=c4f144992445f1d8 fnv=17e631fdd7ebd12a
idct16x16 1598 s=16 bp=168 pf=4 blk=e7b666a6437f5359 din=55fa8741bf9e0383 fnv=bc3e6814c52bb34f
idct16x16 1599 s=16 bp=169 pf=0 blk=b50b2dcc877ceb69 din=c8a6259ce7a13383 fnv=d41dd41be974e673
idct16x16 1600 s=16 bp=169 pf=1 blk=b50b2dcc877ceb69 din=1d9e140efde29783 fnv=97d3f287544972f3
idct16x16 1601 s=16 bp=169 pf=2 blk=b50b2dcc877ceb69 din=2515bc54e6347783 fnv=5e1cdbc4b00ab3c3
idct16x16 1602 s=16 bp=169 pf=3 blk=b50b2dcc877ceb69 din=c4f144992445f1d8 fnv=01bd4b060fbc0bb7
idct16x16 1603 s=16 bp=169 pf=4 blk=b50b2dcc877ceb69 din=55fa8741bf9e0383 fnv=83baaf1bbf16bd0d
idct16x16 1604 s=16 bp=170 pf=0 blk=73838d5b0ee65ff9 din=c8a6259ce7a13383 fnv=a30be81f649ace0b
idct16x16 1605 s=16 bp=170 pf=1 blk=73838d5b0ee65ff9 din=1d9e140efde29783 fnv=0072c22f5c87aefb
idct16x16 1606 s=16 bp=170 pf=2 blk=73838d5b0ee65ff9 din=2515bc54e6347783 fnv=6a5053054b761473
idct16x16 1607 s=16 bp=170 pf=3 blk=73838d5b0ee65ff9 din=c4f144992445f1d8 fnv=a5d4c2cc74c6ba10
idct16x16 1608 s=16 bp=170 pf=4 blk=73838d5b0ee65ff9 din=55fa8741bf9e0383 fnv=435da9d57fae89cc
idct16x16 1609 s=16 bp=171 pf=0 blk=f93c4db392ef6d09 din=c8a6259ce7a13383 fnv=cfaac34150ac0d83
idct16x16 1610 s=16 bp=171 pf=1 blk=f93c4db392ef6d09 din=1d9e140efde29783 fnv=af0b9a40e9c71883
idct16x16 1611 s=16 bp=171 pf=2 blk=f93c4db392ef6d09 din=2515bc54e6347783 fnv=3f2841c6a9348083
idct16x16 1612 s=16 bp=171 pf=3 blk=f93c4db392ef6d09 din=c4f144992445f1d8 fnv=62fbb461b698c345
idct16x16 1613 s=16 bp=171 pf=4 blk=f93c4db392ef6d09 din=55fa8741bf9e0383 fnv=5ccc56e4e971a983
idct16x16 1614 s=16 bp=172 pf=0 blk=ce240aaf1e608299 din=c8a6259ce7a13383 fnv=008a22027a37e29b
idct16x16 1615 s=16 bp=172 pf=1 blk=ce240aaf1e608299 din=1d9e140efde29783 fnv=253962eae4cbc78b
idct16x16 1616 s=16 bp=172 pf=2 blk=ce240aaf1e608299 din=2515bc54e6347783 fnv=f495f2f3c80a0bc3
idct16x16 1617 s=16 bp=172 pf=3 blk=ce240aaf1e608299 din=c4f144992445f1d8 fnv=5fe940db731a4f2f
idct16x16 1618 s=16 bp=172 pf=4 blk=ce240aaf1e608299 din=55fa8741bf9e0383 fnv=6719c88fdf249be1
idct16x16 1619 s=16 bp=173 pf=0 blk=5fc9c63392077da9 din=c8a6259ce7a13383 fnv=6b061572db9dae33
idct16x16 1620 s=16 bp=173 pf=1 blk=5fc9c63392077da9 din=1d9e140efde29783 fnv=b5f28d02408b9c33
idct16x16 1621 s=16 bp=173 pf=2 blk=5fc9c63392077da9 din=2515bc54e6347783 fnv=118ffac68d00b943
idct16x16 1622 s=16 bp=173 pf=3 blk=5fc9c63392077da9 din=c4f144992445f1d8 fnv=dd60c69ec57b58d7
idct16x16 1623 s=16 bp=173 pf=4 blk=5fc9c63392077da9 din=55fa8741bf9e0383 fnv=17ffa03c7c84e05a
idct16x16 1624 s=16 bp=174 pf=0 blk=580170e3c850c839 din=c8a6259ce7a13383 fnv=133c324e09f7a063
idct16x16 1625 s=16 bp=174 pf=1 blk=580170e3c850c839 din=1d9e140efde29783 fnv=131341ee933056f3
idct16x16 1626 s=16 bp=174 pf=2 blk=580170e3c850c839 din=2515bc54e6347783 fnv=f8938069f2ad7f6b
idct16x16 1627 s=16 bp=174 pf=3 blk=580170e3c850c839 din=c4f144992445f1d8 fnv=78469b4b48d61581
idct16x16 1628 s=16 bp=174 pf=4 blk=580170e3c850c839 din=55fa8741bf9e0383 fnv=58dc3cc4303e9a87
idct16x16 1629 s=16 bp=175 pf=0 blk=9ed2cdbd701cb649 din=c8a6259ce7a13383 fnv=60b3a0234cc85a83
idct16x16 1630 s=16 bp=175 pf=1 blk=9ed2cdbd701cb649 din=1d9e140efde29783 fnv=2577e57d95267503
idct16x16 1631 s=16 bp=175 pf=2 blk=9ed2cdbd701cb649 din=2515bc54e6347783 fnv=14e48906cae02a83
idct16x16 1632 s=16 bp=175 pf=3 blk=9ed2cdbd701cb649 din=c4f144992445f1d8 fnv=b9ca1f1a13601336
idct16x16 1633 s=16 bp=175 pf=4 blk=9ed2cdbd701cb649 din=55fa8741bf9e0383 fnv=eea191fe8e5aeff5
idct16x16 1634 s=16 bp=176 pf=0 blk=91b19fd2a48e18d9 din=c8a6259ce7a13383 fnv=b625dcaef5bba18b
idct16x16 1635 s=16 bp=176 pf=1 blk=91b19fd2a48e18d9 din=1d9e140efde29783 fnv=cddad1cdc664d02b
idct16x16 1636 s=16 bp=176 pf=2 blk=91b19fd2a48e18d9 din=2515bc54e6347783 fnv=1e1d08074590e08b
idct16x16 1637 s=16 bp=176 pf=3 blk=91b19fd2a48e18d9 din=c4f144992445f1d8 fnv=b454c08d91351967
idct16x16 1638 s=16 bp=176 pf=4 blk=91b19fd2a48e18d9 din=55fa8741bf9e0383 fnv=d7c7d165d11909b1
idct16x16 1639 s=16 bp=177 pf=0 blk=fa7c3e9e85da34e9 din=c8a6259ce7a13383 fnv=0b8d1de7b9396943
idct16x16 1640 s=16 bp=177 pf=1 blk=fa7c3e9e85da34e9 din=1d9e140efde29783 fnv=d390f91bd38cb843
idct16x16 1641 s=16 bp=177 pf=2 blk=fa7c3e9e85da34e9 din=2515bc54e6347783 fnv=42ed9f52adfd6883
idct16x16 1642 s=16 bp=177 pf=3 blk=fa7c3e9e85da34e9 din=c4f144992445f1d8 fnv=d91b35dcda226653
idct16x16 1643 s=16 bp=177 pf=4 blk=fa7c3e9e85da34e9 din=55fa8741bf9e0383 fnv=e04953bf7776bc43
idct16x16 1644 s=16 bp=178 pf=0 blk=5557d236e4f7cd79 din=c8a6259ce7a13383 fnv=d31ce75d57b860a3
idct16x16 1645 s=16 bp=178 pf=1 blk=5557d236e4f7cd79 din=1d9e140efde29783 fnv=b5020cbbe01bb3e3
idct16x16 1646 s=16 bp=178 pf=2 blk=5557d236e4f7cd79 din=2515bc54e6347783 fnv=0ad212e145ca0ea3
idct16x16 1647 s=16 bp=178 pf=3 blk=5557d236e4f7cd79 din=c4f144992445f1d8 fnv=64a91ef083e0dad7
idct16x16 1648 s=16 bp=178 pf=4 blk=5557d236e4f7cd79 din=55fa8741bf9e0383 fnv=b5d6e2631e90d1ad
idct16x16 1649 s=16 bp=179 pf=0 blk=4fff5eebe8a69989 din=c8a6259ce7a13383 fnv=1cfb705af4207c13
idct16x16 1650 s=16 bp=179 pf=1 blk=4fff5eebe8a69989 din=1d9e140efde29783 fnv=0e60031acd1c7653
idct16x16 1651 s=16 bp=179 pf=2 blk=4fff5eebe8a69989 din=2515bc54e6347783 fnv=3459ddc7c04a0403
idct16x16 1652 s=16 bp=179 pf=3 blk=4fff5eebe8a69989 din=c4f144992445f1d8 fnv=f84861a2bf967806
idct16x16 1653 s=16 bp=179 pf=4 blk=4fff5eebe8a69989 din=55fa8741bf9e0383 fnv=47017c1bffdbf5d5
idct16x16 1654 s=16 bp=180 pf=0 blk=45d035e5c1fa1819 din=c8a6259ce7a13383 fnv=175583f2b5b6c4e7
idct16x16 1655 s=16 bp=180 pf=1 blk=45d035e5c1fa1819 din=1d9e140efde29783 fnv=d82a59522b831fdf
idct16x16 1656 s=16 bp=180 pf=2 blk=45d035e5c1fa1819 din=2515bc54e6347783 fnv=6dba789cc4cb76bd
idct16x16 1657 s=16 bp=180 pf=3 blk=45d035e5c1fa1819 din=c4f144992445f1d8 fnv=1afbcd884dada441
idct16x16 1658 s=16 bp=180 pf=4 blk=45d035e5c1fa1819 din=55fa8741bf9e0383 fnv=bcd4c77f5473baab
idct16x16 1659 s=16 bp=181 pf=0 blk=431563245590a229 din=c8a6259ce7a13383 fnv=44cf0332103b7433
idct16x16 1660 s=16 bp=181 pf=1 blk=431563245590a229 din=1d9e140efde29783 fnv=8d593a02cf0dc2a3
idct16x16 1661 s=16 bp=181 pf=2 blk=431563245590a229 din=2515bc54e6347783 fnv=fc448265a8f3eb0b
idct16x16 1662 s=16 bp=181 pf=3 blk=431563245590a229 din=c4f144992445f1d8 fnv=dfd09d1d0b016ae3
idct16x16 1663 s=16 bp=181 pf=4 blk=431563245590a229 din=55fa8741bf9e0383 fnv=a96d6dffb491f318
idct16x16 1664 s=16 bp=182 pf=0 blk=2359a578380598b9 din=c8a6259ce7a13383 fnv=25564fb95b4e0973
idct16x16 1665 s=16 bp=182 pf=1 blk=2359a578380598b9 din=1d9e140efde29783 fnv=bfe00aeacba9ec8b
idct16x16 1666 s=16 bp=182 pf=2 blk=2359a578380598b9 din=2515bc54e6347783 fnv=7226d1a104a30ced
idct16x16 1667 s=16 bp=182 pf=3 blk=2359a578380598b9 din=c4f144992445f1d8 fnv=ff1650923a4c1a5b
idct16x16 1668 s=16 bp=182 pf=4 blk=2359a578380598b9 din=55fa8741bf9e0383 fnv=1cad5cb650ed390f
idct16x16 1669 s=16 bp=183 pf=0 blk=ca8a88a0034bd2c9 din=c8a6259ce7a13383 fnv=36b9099ff92cc553
idct16x16 1670 s=16 bp=183 pf=1 blk=ca8a88a0034bd2c9 din=1d9e140efde29783 fnv=c3d995ebdeda0273
idct16x16 1671 s=16 bp=183 pf=2 blk=ca8a88a0034bd2c9 din=2515bc54e6347783 fnv=aec40064dc39d9e3
idct16x16 1672 s=16 bp=183 pf=3 blk=ca8a88a0034bd2c9 din=c4f144992445f1d8 fnv=d3adab75299263de
idct16x16 1673 s=16 bp=183 pf=4 blk=ca8a88a0034bd2c9 din=55fa8741bf9e0383 fnv=60ae470a3bce3ec3
idct16x16 1674 s=16 bp=184 pf=0 blk=cc9b0bfc0960ef59 din=c8a6259ce7a13383 fnv=ec8d4fa9ec17155b
idct16x16 1675 s=16 bp=184 pf=1 blk=cc9b0bfc0960ef59 din=1d9e140efde29783 fnv=e2f699ca9efc0bc3
idct16x16 1676 s=16 bp=184 pf=2 blk=cc9b0bfc0960ef59 din=2515bc54e6347783 fnv=9c2bc15660649d21
idct16x16 1677 s=16 bp=184 pf=3 blk=cc9b0bfc0960ef59 din=c4f144992445f1d8 fnv=8e6c197c39b2c9b4
idct16x16 1678 s=16 bp=184 pf=4 blk=cc9b0bfc0960ef59 din=55fa8741bf9e0383 fnv=cf35c4aa31b817c1
idct16x16 1679 s=16 bp=185 pf=0 blk=9cdd8da241ebc969 din=c8a6259ce7a13383 fnv=8dd2739e80b0923b
idct16x16 1680 s=16 bp=185 pf=1 blk=9cdd8da241ebc969 din=1d9e140efde29783 fnv=69687a53e4f69b7b
idct16x16 1681 s=16 bp=185 pf=2 blk=9cdd8da241ebc969 din=2515bc54e6347783 fnv=4995f6b26d83af9b
idct16x16 1682 s=16 bp=185 pf=3 blk=9cdd8da241ebc969 din=c4f144992445f1d8 fnv=b802ec4c2dbb10d3
idct16x16 1683 s=16 bp=185 pf=4 blk=9cdd8da241ebc969 din=55fa8741bf9e0383 fnv=7350c0659931aeff
idct16x16 1684 s=16 bp=186 pf=0 blk=0c0c8120e6778df9 din=c8a6259ce7a13383 fnv=f27dea31f9c38557
idct16x16 1685 s=16 bp=186 pf=1 blk=0c0c8120e6778df9 din=1d9e140efde29783 fnv=36f620f2c02fbfb7
idct16x16 1686 s=16 bp=186 pf=2 blk=0c0c8120e6778df9 din=2515bc54e6347783 fnv=5c38ca3a1050567d
idct16x16 1687 s=16 bp=186 pf=3 blk=0c0c8120e6778df9 din=c4f144992445f1d8 fnv=da95bab0ae6d819a
idct16x16 1688 s=16 bp=186 pf=4 blk=0c0c8120e6778df9 din=55fa8741bf9e0383 fnv=428f2848881078d1
idct16x16 1689 s=16 bp=187 pf=0 blk=60f7ec116ca86909 din=c8a6259ce7a13383 fnv=7b401e3cc6613003
idct16x16 1690 s=16 bp=187 pf=1 blk=60f7ec116ca86909 din=1d9e140efde29783 fnv=56311ae06882e3c3
idct16x16 1691 s=16 bp=187 pf=2 blk=60f7ec116ca86909 din=2515bc54e6347783 fnv=b9670b72c637a483
idct16x16 1692 s=16 bp=187 pf=3 blk=60f7ec116ca86909 din=c4f144992445f1d8 fnv=eec9ad9234a5846c
idct16x16 1693 s=16 bp=187 pf=4 blk=60f7ec116ca86909 din=55fa8741bf9e0383 fnv=7fac118e9bd93dca
idct16x16 1694 s=16 bp=188 pf=0 blk=ec9e78e66c825099 din=c8a6259ce7a13383 fnv=6e90b12a6dd5751b
idct16x16 1695 s=16 bp=188 pf=1 blk=ec9e78e66c825099 din=1d9e140efde29783 fnv=b5384121e86589d3
idct16x16 1696 s=16 bp=188 pf=2 blk=ec9e78e66c825099 din=2515bc54e6347783 fnv=4782d4197e1817dd
idct16x16 1697 s=16 bp=188 pf=3 blk=ec9e78e66c825099 din=c4f144992445f1d8 fnv=433c8f5275951ce1
idct16x16 1698 s=16 bp=188 pf=4 blk=ec9e78e66c825099 din=55fa8741bf9e0383 fnv=781ab752c3234439
idct16x16 1699 s=16 bp=189 pf=0 blk=0289752b8c2d1ba9 din=c8a6259ce7a13383 fnv=d0de1001fd90d62b
idct16x16 1700 s=16 bp=189 pf=1 blk=0289752b8c2d1ba9 din=1d9e140efde29783 fnv=325c948f13f36ffb
idct16x16 1701 s=16 bp=189 pf=2 blk=0289752b8c2d1ba9 din=2515bc54e6347783 fnv=6115f07498578b6b
idct16x16 1702 s=16 bp=189 pf=3 blk=0289752b8c2d1ba9 din=c4f144992445f1d8 fnv=21626784f276570d
idct16x16 1703 s=16 bp=189 pf=4 blk=0289752b8c2d1ba9 din=55fa8741bf9e0383 fnv=4ab19eb1c9fb025d
idct16x16 1704 s=16 bp=190 pf=0 blk=b5336a571a8ab639 din=c8a6259ce7a13383 fnv=1ecff2067d524de7
idct16x16 1705 s=16 bp=190 pf=1 blk=b5336a571a8ab639 din=1d9e140efde29783 fnv=b6df4a7deb99e80f
idct16x16 1706 s=16 bp=190 pf=2 blk=b5336a571a8ab639 din=2515bc54e6347783 fnv=3ea0be3f88b8a399
idct16x16 1707 s=16 bp=190 pf=3 blk=b5336a571a8ab639 din=c4f144992445f1d8 fnv=36930cd15fbac178
idct16x16 1708 s=16 bp=190 pf=4 blk=b5336a571a8ab639 din=55fa8741bf9e0383 fnv=a20dd31d84d1fb56
idct16x16 1709 s=16 bp=191 pf=0 blk=3c3a6a67e5d77449 din=c8a6259ce7a13383 fnv=331c59e7269e64a3
idct16x16 1710 s=16 bp=191 pf=1 blk=3c3a6a67e5d77449 din=1d9e140efde29783 fnv=4c9f32c2fc042e43
idct16x16 1711 s=16 bp=191 pf=2 blk=3c3a6a67e5d77449 din=2515bc54e6347783 fnv=17f870d4f3a11223
idct16x16 1712 s=16 bp=191 pf=3 blk=3c3a6a67e5d77449 din=c4f144992445f1d8 fnv=f5eb75367df76bd0
idct16x16 1713 s=16 bp=191 pf=4 blk=3c3a6a67e5d77449 din=55fa8741bf9e0383 fnv=340766675271f5db
idct16x16 1714 s=16 bp=192 pf=0 blk=a895f026ea7334d9 din=c8a6259ce7a13383 fnv=2db466a3ec400c8b
idct16x16 1715 s=16 bp=192 pf=1 blk=a895f026ea7334d9 din=1d9e140efde29783 fnv=8713cf91f5f64f2b
idct16x16 1716 s=16 bp=192 pf=2 blk=a895f026ea7334d9 din=2515bc54e6347783 fnv=771aaf95b21f6481
idct16x16 1717 s=16 bp=192 pf=3 blk=a895f026ea7334d9 din=c4f144992445f1d8 fnv=ced089acc4f39aa2
idct16x16 1718 s=16 bp=192 pf=4 blk=a895f026ea7334d9 din=55fa8741bf9e0383 fnv=34b5ce14973e1823
idct16x16 1719 s=16 bp=193 pf=0 blk=6524ecf4a3aaf0e9 din=c8a6259ce7a13383 fnv=a049b85cb0d0f383
idct16x16 1720 s=16 bp=193 pf=1 blk=6524ecf4a3aaf0e9 din=1d9e140efde29783 fnv=9ebe0852de5818d3
idct16x16 1721 s=16 bp=193 pf=2 blk=6524ecf4a3aaf0e9 din=2515bc54e6347783 fnv=f4ecfb31050a3663
idct16x16 1722 s=16 bp=193 pf=3 blk=6524ecf4a3aaf0e9 din=c4f144992445f1d8 fnv=7b6b386ebc6aa821
idct16x16 1723 s=16 bp=193 pf=4 blk=6524ecf4a3aaf0e9 din=55fa8741bf9e0383 fnv=043d0b316d2a6a5b
idct16x16 1724 s=16 bp=194 pf=0 blk=2e674a415545a979 din=c8a6259ce7a13383 fnv=f7928250d405c35b
idct16x16 1725 s=16 bp=194 pf=1 blk=2e674a415545a979 din=1d9e140efde29783 fnv=796f6f20dad7c233
idct16x16 1726 s=16 bp=194 pf=2 blk=2e674a415545a979 din=2515bc54e6347783 fnv=925bb3b35768c1bd
idct16x16 1727 s=16 bp=194 pf=3 blk=2e674a415545a979 din=c4f144992445f1d8 fnv=77df126c63cb16c4
idct16x16 1728 s=16 bp=194 pf=4 blk=2e674a415545a979 din=55fa8741bf9e0383 fnv=98474f6e60962b1c
idct16x16 1729 s=16 bp=195 pf=0 blk=09eea8c199619589 din=c8a6259ce7a13383 fnv=099a640be3995303
idct16x16 1730 s=16 bp=195 pf=1 blk=09eea8c199619589 din=1d9e140efde29783 fnv=8cd589b00e205e03
idct16x16 1731 s=16 bp=195 pf=2 blk=09eea8c199619589 din=2515bc54e6347783 fnv=5beec8c7b9adc603
idct16x16 1732 s=16 bp=195 pf=3 blk=09eea8c199619589 din=c4f144992445f1d8 fnv=829ddf114ea2e2c5
idct16x16 1733 s=16 bp=195 pf=4 blk=09eea8c199619589 din=55fa8741bf9e0383 fnv=a9d35074c8157703
idct16x16 1734 s=16 bp=196 pf=0 blk=f0e7eb1bc1fcb419 din=c8a6259ce7a13383 fnv=eb6e2a29e398b5c3
idct16x16 1735 s=16 bp=196 pf=1 blk=f0e7eb1bc1fcb419 din=1d9e140efde29783 fnv=35c3afca0baf2783
idct16x16 1736 s=16 bp=196 pf=2 blk=f0e7eb1bc1fcb419 din=2515bc54e6347783 fnv=e7c29393c7ac8303
idct16x16 1737 s=16 bp=196 pf=3 blk=f0e7eb1bc1fcb419 din=c4f144992445f1d8 fnv=15fd758836827883
idct16x16 1738 s=16 bp=196 pf=4 blk=f0e7eb1bc1fcb419 din=55fa8741bf9e0383 fnv=1a8259617a581dca
idct16x16 1739 s=16 bp=197 pf=0 blk=0456ac19eeefc029 din=c8a6259ce7a13383 fnv=08f872ddd5ef2ee3
idct16x16 1740 s=16 bp=197 pf=1 blk=0456ac19eeefc029 din=1d9e140efde29783 fnv=4500ba0e1e804f23
idct16x16 1741 s=16 bp=197 pf=2 blk=0456ac19eeefc029 din=2515bc54e6347783 fnv=dc6c7fcd36328c03
idct16x16 1742 s=16 bp=197 pf=3 blk=0456ac19eeefc029 din=c4f144992445f1d8 fnv=9d85950d0af24135
idct16x16 1743 s=16 bp=197 pf=4 blk=0456ac19eeefc029 din=55fa8741bf9e0383 fnv=f8130ae51e36a0fc
idct16x16 1744 s=16 bp=198 pf=0 blk=441db63d807d06b9 din=c8a6259ce7a13383 fnv=68549026a5bb62f3
idct16x16 1745 s=16 bp=198 pf=1 blk=441db63d807d06b9 din=1d9e140efde29783 fnv=9592e44b4f2180d3
idct16x16 1746 s=16 bp=198 pf=2 blk=441db63d807d06b9 din=2515bc54e6347783 fnv=c80e68a772000bc3
idct16x16 1747 s=16 bp=198 pf=3 blk=441db63d807d06b9 din=c4f144992445f1d8 fnv=48a67e1030dd8b25
idct16x16 1748 s=16 bp=198 pf=4 blk=441db63d807d06b9 din=55fa8741bf9e0383 fnv=9ae1a8e7ddef461d
idct16x16 1749 s=16 bp=199 pf=0 blk=d7b1f2fd03704ec9 din=c8a6259ce7a13383 fnv=edd4eaaa01ed8b03
idct16x16 1750 s=16 bp=199 pf=1 blk=d7b1f2fd03704ec9 din=1d9e140efde29783 fnv=7110104e2c749603
idct16x16 1751 s=16 bp=199 pf=2 blk=d7b1f2fd03704ec9 din=2515bc54e6347783 fnv=40294f65d801fe03
idct16x16 1752 s=16 bp=199 pf=3 blk=d7b1f2fd03704ec9 din=c4f144992445f1d8 fnv=66d865af6cf71ac5
idct16x16 1753 s=16 bp=199 pf=4 blk=d7b1f2fd03704ec9 din=55fa8741bf9e0383 fnv=8e0dd712e669af03
idct16x16 1754 s=16 bp=200 pf=0 blk=9fe5b7674b74fd59 din=c8a6259ce7a13383 fnv=a030049962318cd3
idct16x16 1755 s=16 bp=200 pf=1 blk=9fe5b7674b74fd59 din=1d9e140efde29783 fnv=1d6db3bf4f6bf4d3
idct16x16 1756 s=16 bp=200 pf=2 blk=9fe5b7674b74fd59 din=2515bc54e6347783 fnv=6b87424f281298e3
idct16x16 1757 s=16 bp=200 pf=3 blk=9fe5b7674b74fd59 din=c4f144992445f1d8 fnv=70a952503ac38d12
idct16x16 1758 s=16 bp=200 pf=4 blk=9fe5b7674b74fd59 din=55fa8741bf9e0383 fnv=ea0755affef70451
idct16x16 1759 s=16 bp=201 pf=0 blk=f20ae9849d1e8569 din=c8a6259ce7a13383 fnv=95eb18b262aa0ee3
idct16x16 1760 s=16 bp=201 pf=1 blk=f20ae9849d1e8569 din=1d9e140efde29783 fnv=b15ad3bcfdd90bc3
idct16x16 1761 s=16 bp=201 pf=2 blk=f20ae9849d1e8569 din=2515bc54e6347783 fnv=13077c0bdb5f76c3
idct16x16 1762 s=16 bp=201 pf=3 blk=f20ae9849d1e8569 din=c4f144992445f1d8 fnv=eee06941e027066f
idct16x16 1763 s=16 bp=201 pf=4 blk=f20ae9849d1e8569 din=55fa8741bf9e0383 fnv=147b4318959e0586
idct16x16 1764 s=16 bp=202 pf=0 blk=6d61da44177769f9 din=c8a6259ce7a13383 fnv=98a9005c9889e923
idct16x16 1765 s=16 bp=202 pf=1 blk=6d61da44177769f9 din=1d9e140efde29783 fnv=a5e2b33ed8d0d7e3
idct16x16 1766 s=16 bp=202 pf=2 blk=6d61da44177769f9 din=2515bc54e6347783 fnv=706add7fcee28b83
idct16x16 1767 s=16 bp=202 pf=3 blk=6d61da44177769f9 din=c4f144992445f1d8 fnv=a1c1d7bcb19cc4ea
idct16x16 1768 s=16 bp=202 pf=4 blk=6d61da44177769f9 din=55fa8741bf9e0383 fnv=8c92146a52f44d8c
idct16x16 1769 s=16 bp=203 pf=0 blk=6035a324def76709 din=c8a6259ce7a13383 fnv=db8ba908959aa783
idct16x16 1770 s=16 bp=203 pf=1 blk=6035a324def76709 din=1d9e140efde29783 fnv=baec80082eb5b283
idct16x16 1771 s=16 bp=203 pf=2 blk=6035a324def76709 din=2515bc54e6347783 fnv=4b09278dee231a83
idct16x16 1772 s=16 bp=203 pf=3 blk=6035a324def76709 din=c4f144992445f1d8 fnv=6edc9a28fb875d45
idct16x16 1773 s=16 bp=203 pf=4 blk=6035a324def76709 din=55fa8741bf9e0383 fnv=68ad3cac2e604383
idct16x16 1774 s=16 bp=204 pf=0 blk=138b7bac11f6ec99 din=c8a6259ce7a13383 fnv=c5e4ca2956d66fe3
idct16x16 1775 s=16 bp=204 pf=1 blk=138b7bac11f6ec99 din=1d9e140efde29783 fnv=03aa9fdfb63b1b23
idct16x16 1776 s=16 bp=204 pf=2 blk=138b7bac11f6ec99 din=2515bc54e6347783 fnv=d1c4ea016fba7003
idct16x16 1777 s=16 bp=204 pf=3 blk=138b7bac11f6ec99 din=c4f144992445f1d8 fnv=a29be7ce5b3d2100
idct16x16 1778 s=16 bp=204 pf=4 blk=138b7bac11f6ec99 din=55fa8741bf9e0383 fnv=e5617ac38d9e0553
idct16x16 1779 s=16 bp=205 pf=0 blk=fe59450abea6d7a9 din=c8a6259ce7a13383 fnv=638c4bc1abd3e483
idct16x16 1780 s=16 bp=205 pf=1 blk=fe59450abea6d7a9 din=1d9e140efde29783 fnv=705bd57fd15a9ae3
idct16x16 1781 s=16 bp=205 pf=2 blk=fe59450abea6d7a9 din=2515bc54e6347783 fnv=f78bc9c2db51f4c3
idct16x16 1782 s=16 bp=205 pf=3 blk=fe59450abea6d7a9 din=c4f144992445f1d8 fnv=ba407d1de66bd91e
idct16x16 1783 s=16 bp=205 pf=4 blk=fe59450abea6d7a9 din=55fa8741bf9e0383 fnv=ba608a053061c22c
idct16x16 1784 s=16 bp=206 pf=0 blk=66d6e14f35899239 din=c8a6259ce7a13383 fnv=494637d6c3a39833
idct16x16 1785 s=16 bp=206 pf=1 blk=66d6e14f35899239 din=1d9e140efde29783 fnv=904cc870bd352a33
idct16x16 1786 s=16 bp=206 pf=2 blk=66d6e14f35899239 din=2515bc54e6347783 fnv=8da76f7486c06d63
idct16x16 1787 s=16 bp=206 pf=3 blk=66d6e14f35899239 din=c4f144992445f1d8 fnv=09a44179f9266fb1
idct16x16 1788 s=16 bp=206 pf=4 blk=66d6e14f35899239 din=55fa8741bf9e0383 fnv=0384f42e5222e8a3
idct16x16 1789 s=16 bp=207 pf=0 blk=3fd5f94bea2b7049 din=c8a6259ce7a13383 fnv=f2dd07d3c957b783
idct16x16 1790 s=16 bp=207 pf=1 blk=3fd5f94bea2b7049 din=1d9e140efde29783 fnv=d23dded36272c283
idct16x16 1791 s=16 bp=207 pf=2 blk=3fd5f94bea2b7049 din=2515bc54e6347783 fnv=625a865921e02a83
idct16x16 1792 s=16 bp=207 pf=3 blk=3fd5f94bea2b7049 din=c4f144992445f1d8 fnv=862df8f42f446d45
idct16x16 1793 s=16 bp=207 pf=4 blk=3fd5f94bea2b7049 din=55fa8741bf9e0383 fnv=7ffe9b77621d5383
idct16x16 1794 s=16 bp=208 pf=0 blk=8913f5491d1e42d9 din=c8a6259ce7a13383 fnv=b17798f17c646ed3
idct16x16 1795 s=16 bp=208 pf=1 blk=8913f5491d1e42d9 din=1d9e140efde29783 fnv=55a3ba41e85a8cd3
idct16x16 1796 s=16 bp=208 pf=2 blk=8913f5491d1e42d9 din=2515bc54e6347783 fnv=690471ce6146af23
idct16x16 1797 s=16 bp=208 pf=3 blk=8913f5491d1e42d9 din=c4f144992445f1d8 fnv=33d5f6a699598915
idct16x16 1798 s=16 bp=208 pf=4 blk=8913f5491d1e42d9 din=55fa8741bf9e0383 fnv=307f480f403abb6a
idct16x16 1799 s=16 bp=209 pf=0 blk=f8272df5ae924ee9 din=c8a6259ce7a13383 fnv=951e60a6a68baf83
idct16x16 1800 s=16 bp=209 pf=1 blk=f8272df5ae924ee9 din=1d9e140efde29783 fnv=c8e7a93c4367ff83
idct16x16 1801 s=16 bp=209 pf=2 blk=f8272df5ae924ee9 din=2515bc54e6347783 fnv=341eec696254ca83
idct16x16 1802 s=16 bp=209 pf=3 blk=f8272df5ae924ee9 din=c4f144992445f1d8 fnv=14c49d1067b0a337
idct16x16 1803 s=16 bp=209 pf=4 blk=f8272df5ae924ee9 din=55fa8741bf9e0383 fnv=95320c89331eb3a5
idct16x16 1804 s=16 bp=210 pf=0 blk=b6a39ae0257b5779 din=c8a6259ce7a13383 fnv=d636a04caa535183
idct16x16 1805 s=16 bp=210 pf=1 blk=b6a39ae0257b5779 din=1d9e140efde29783 fnv=8576802e09cbd483
idct16x16 1806 s=16 bp=210 pf=2 blk=b6a39ae0257b5779 din=2515bc54e6347783 fnv=f78bd2f0d67ded83
idct16x16 1807 s=16 bp=210 pf=3 blk=b6a39ae0257b5779 din=c4f144992445f1d8 fnv=1465e0fc3f5d936b
idct16x16 1808 s=16 bp=210 pf=4 blk=b6a39ae0257b5779 din=55fa8741bf9e0383 fnv=ec09c66aa2df808c
idct16x16 1809 s=16 bp=211 pf=0 blk=f6f5008de2a21389 din=c8a6259ce7a13383 fnv=d0534ca7248ad213
idct16x16 1810 s=16 bp=211 pf=1 blk=f6f5008de2a21389 din=1d9e140efde29783 fnv=ae55856d07fbc253
idct16x16 1811 s=16 bp=211 pf=2 blk=f6f5008de2a21389 din=2515bc54e6347783 fnv=ef6d913c83ebf403
idct16x16 1812 s=16 bp=211 pf=3 blk=f6f5008de2a21389 din=c4f144992445f1d8 fnv=9295885b26319538
idct16x16 1813 s=16 bp=211 pf=4 blk=f6f5008de2a21389 din=55fa8741bf9e0383 fnv=61f831658103ae41
idct16x16 1814 s=16 bp=212 pf=0 blk=5929ca448f5b0219 din=c8a6259ce7a13383 fnv=86695320cbf0cb07
idct16x16 1815 s=16 bp=212 pf=1 blk=5929ca448f5b0219 din=1d9e140efde29783 fnv=a3c5eef8ff8b8b9f
idct16x16 1816 s=16 bp=212 pf=2 blk=5929ca448f5b0219 din=2515bc54e6347783 fnv=593c17557e79d2b5
idct16x16 1817 s=16 bp=212 pf=3 blk=5929ca448f5b0219 din=c4f144992445f1d8 fnv=6a9ee5b65e06d393
idct16x16 1818 s=16 bp=212 pf=4 blk=5929ca448f5b0219 din=55fa8741bf9e0383 fnv=4a49410adcad9214
idct16x16 1819 s=16 bp=213 pf=0 blk=2babdf383c2b7c29 din=c8a6259ce7a13383 fnv=5c6aec39e0174a23
idct16x16 1820 s=16 bp=213 pf=1 blk=2babdf383c2b7c29 din=1d9e140efde29783 fnv=d46a3687bfc944f3
idct16x16 1821 s=16 bp=213 pf=2 blk=2babdf383c2b7c29 din=2515bc54e6347783 fnv=86f8d696c2ab87ab
idct16x16 1822 s=16 bp=213 pf=3 blk=2babdf383c2b7c29 din=c4f144992445f1d8 fnv=82d657049412b21d
idct16x16 1823 s=16 bp=213 pf=4 blk=2babdf383c2b7c29 din=55fa8741bf9e0383 fnv=abda639ce3de53f8
idct16x16 1824 s=16 bp=214 pf=0 blk=6e2c12a38e8de2b9 din=c8a6259ce7a13383 fnv=668e28e4e994e94b
idct16x16 1825 s=16 bp=214 pf=1 blk=6e2c12a38e8de2b9 din=1d9e140efde29783 fnv=07ec3f8f9e5f8433
idct16x16 1826 s=16 bp=214 pf=2 blk=6e2c12a38e8de2b9 din=2515bc54e6347783 fnv=352249bba47cca2d
idct16x16 1827 s=16 bp=214 pf=3 blk=6e2c12a38e8de2b9 din=c4f144992445f1d8 fnv=46e79e532b1df2b7
idct16x16 1828 s=16 bp=214 pf=4 blk=6e2c12a38e8de2b9 din=55fa8741bf9e0383 fnv=1f7de36ec8082640
idct16x16 1829 s=16 bp=215 pf=0 blk=eb0fcb1a6f5e0cc9 din=c8a6259ce7a13383 fnv=ac6768a5a4082073
idct16x16 1830 s=16 bp=215 pf=1 blk=eb0fcb1a6f5e0cc9 din=1d9e140efde29783 fnv=99a80de4ffb7e673
idct16x16 1831 s=16 bp=215 pf=2 blk=eb0fcb1a6f5e0cc9 din=2515bc54e6347783 fnv=e71189d19517cb43
idct16x16 1832 s=16 bp=215 pf=3 blk=eb0fcb1a6f5e0cc9 din=c4f144992445f1d8 fnv=a596b57f719decee
idct16x16 1833 s=16 bp=215 pf=4 blk=eb0fcb1a6f5e0cc9 din=55fa8741bf9e0383 fnv=0e4ecbec91536537
idct16x16 1834 s=16 bp=216 pf=0 blk=b352a286c6ba9959 din=c8a6259ce7a13383 fnv=be419dda6a262643
idct16x16 1835 s=16 bp=216 pf=1 blk=b352a286c6ba9959 din=1d9e140efde29783 fnv=5593daf6dded7beb
idct16x16 1836 s=16 bp=216 pf=2 blk=b352a286c6ba9959 din=2515bc54e6347783 fnv=b47b545ca91a7771
idct16x16 1837 s=16 bp=216 pf=3 blk=b352a286c6ba9959 din=c4f144992445f1d8 fnv=e6dd639802cad830
idct16x16 1838 s=16 bp=216 pf=4 blk=b352a286c6ba9959 din=55fa8741bf9e0383 fnv=b7004f90dec719b2
idct16x16 1839 s=16 bp=217 pf=0 blk=3b115a64782f6369 din=c8a6259ce7a13383 fnv=904cc747a1aeceeb
idct16x16 1840 s=16 bp=217 pf=1 blk=3b115a64782f6369 din=1d9e140efde29783 fnv=9ec8ea1098d3929b
idct16x16 1841 s=16 bp=217 pf=2 blk=3b115a64782f6369 din=2515bc54e6347783 fnv=974fb6003e0f112b
idct16x16 1842 s=16 bp=217 pf=3 blk=3b115a64782f6369 din=c4f144992445f1d8 fnv=535e2275f0e2593c
idct16x16 1843 s=16 bp=217 pf=4 blk=3b115a64782f6369 din=55fa8741bf9e0383 fnv=1e3453098155bd0e
idct16x16 1844 s=16 bp=218 pf=0 blk=4f4cba41c15a97f9 din=c8a6259ce7a13383 fnv=0ca39b3b4aaf044f
idct16x16 1845 s=16 bp=218 pf=1 blk=4f4cba41c15a97f9 din=1d9e140efde29783 fnv=3c0e2113f593761f
idct16x16 1846 s=16 bp=218 pf=2 blk=4f4cba41c15a97f9 din=2515bc54e6347783 fnv=a7a13a258ba7eb25
idct16x16 1847 s=16 bp=218 pf=3 blk=4f4cba41c15a97f9 din=c4f144992445f1d8 fnv=8ce0fa93b8181d95
idct16x16 1848 s=16 bp=218 pf=4 blk=4f4cba41c15a97f9 din=55fa8741bf9e0383 fnv=2acd89810f269076
idct16x16 1849 s=16 bp=219 pf=0 blk=c3aaad59eeb46309 din=c8a6259ce7a13383 fnv=84db38a9f7c2c703
idct16x16 1850 s=16 bp=219 pf=1 blk=c3aaad59eeb46309 din=1d9e140efde29783 fnv=9781f53f82d08683
idct16x16 1851 s=16 bp=219 pf=2 blk=c3aaad59eeb46309 din=2515bc54e6347783 fnv=35924d1f61b8b883
idct16x16 1852 s=16 bp=219 pf=3 blk=c3aaad59eeb46309 din=c4f144992445f1d8 fnv=aa11a6b7d7c3368f
idct16x16 1853 s=16 bp=219 pf=4 blk=c3aaad59eeb46309 din=55fa8741bf9e0383 fnv=0b2976aabff68c7d
idct16x16 1854 s=16 bp=220 pf=0 blk=85b0633d49caba99 din=c8a6259ce7a13383 fnv=c9c5104dcc03d49b
idct16x16 1855 s=16 bp=220 pf=1 blk=85b0633d49caba99 din=1d9e140efde29783 fnv=f2627bb998eee2a3
idct16x16 1856 s=16 bp=220 pf=2 blk=85b0633d49caba99 din=2515bc54e6347783 fnv=050f5f4e30354835
idct16x16 1857 s=16 bp=220 pf=3 blk=85b0633d49caba99 din=c4f144992445f1d8 fnv=6237122f95bc3527
idct16x16 1858 s=16 bp=220 pf=4 blk=85b0633d49caba99 din=55fa8741bf9e0383 fnv=1c5c27e8297edef0
idct16x16 1859 s=16 bp=221 pf=0 blk=ce5987b1d2ae75a9 din=c8a6259ce7a13383 fnv=85d9dd8290026eeb
idct16x16 1860 s=16 bp=221 pf=1 blk=ce5987b1d2ae75a9 din=1d9e140efde29783 fnv=78090a46466655cb
idct16x16 1861 s=16 bp=221 pf=2 blk=ce5987b1d2ae75a9 din=2515bc54e6347783 fnv=896c52fd7e4bc7fb
idct16x16 1862 s=16 bp=221 pf=3 blk=ce5987b1d2ae75a9 din=c4f144992445f1d8 fnv=48cd2e359aef2ecc
idct16x16 1863 s=16 bp=221 pf=4 blk=ce5987b1d2ae75a9 din=55fa8741bf9e0383 fnv=dd001120945e1859
idct16x16 1864 s=16 bp=222 pf=0 blk=3daddc88e1558039 din=c8a6259ce7a13383 fnv=63bfd1d4b06c136f
idct16x16 1865 s=16 bp=222 pf=1 blk=3daddc88e1558039 din=1d9e140efde29783 fnv=9b48779e190f3c67
idct16x16 1866 s=16 bp=222 pf=2 blk=3daddc88e1558039 din=2515bc54e6347783 fnv=e196703bde22ae99
idct16x16 1867 s=16 bp=222 pf=3 blk=3daddc88e1558039 din=c4f144992445f1d8 fnv=9ea851d63768ba72
idct16x16 1868 s=16 bp=222 pf=4 blk=3daddc88e1558039 din=55fa8741bf9e0383 fnv=6192a050bcf2e477
idct16x16 1869 s=16 bp=223 pf=0 blk=b7d1fa7daca82e49 din=c8a6259ce7a13383 fnv=616368022bb9dea3
idct16x16 1870 s=16 bp=223 pf=1 blk=b7d1fa7daca82e49 din=1d9e140efde29783 fnv=3426b09c8d55f643
idct16x16 1871 s=16 bp=223 pf=2 blk=b7d1fa7daca82e49 din=2515bc54e6347783 fnv=b4d8778d59828423
idct16x16 1872 s=16 bp=223 pf=3 blk=b7d1fa7daca82e49 din=c4f144992445f1d8 fnv=74603519af53374f
idct16x16 1873 s=16 bp=223 pf=4 blk=b7d1fa7daca82e49 din=55fa8741bf9e0383 fnv=e2ad7ec196172583
idct16x16 1874 s=16 bp=224 pf=0 blk=3abd700df4e75ed9 din=c8a6259ce7a13383 fnv=a190a738693bd56b
idct16x16 1875 s=16 bp=224 pf=1 blk=3abd700df4e75ed9 din=1d9e140efde29783 fnv=8d7342fd649db28b
idct16x16 1876 s=16 bp=224 pf=2 blk=3abd700df4e75ed9 din=2515bc54e6347783 fnv=7d4ccfdadc1f4cb1
idct16x16 1877 s=16 bp=224 pf=3 blk=3abd700df4e75ed9 din=c4f144992445f1d8 fnv=06bde3e1a098708c
idct16x16 1878 s=16 bp=224 pf=4 blk=3abd700df4e75ed9 din=55fa8741bf9e0383 fnv=bdacb86e292003c9
idct16x16 1879 s=16 bp=225 pf=0 blk=f8fcc1afdaa70ae9 din=c8a6259ce7a13383 fnv=8b03e32629af3c03
idct16x16 1880 s=16 bp=225 pf=1 blk=f8fcc1afdaa70ae9 din=1d9e140efde29783 fnv=c8a8a8dd98d85ad3
idct16x16 1881 s=16 bp=225 pf=2 blk=f8fcc1afdaa70ae9 din=2515bc54e6347783 fnv=4a5c6f8a0a2f4163
idct16x16 1882 s=16 bp=225 pf=3 blk=f8fcc1afdaa70ae9 din=c4f144992445f1d8 fnv=b452ee6cc3fdd3c7
idct16x16 1883 s=16 bp=225 pf=4 blk=f8fcc1afdaa70ae9 din=55fa8741bf9e0383 fnv=7e5f55e5f54879a4
idct16x16 1884 s=16 bp=226 pf=0 blk=d19e2129eeed3379 din=c8a6259ce7a13383 fnv=195ef8994b0ec73b
idct16x16 1885 s=16 bp=226 pf=1 blk=d19e2129eeed3379 din=1d9e140efde29783 fnv=675c19884f2d21e3
idct16x16 1886 s=16 bp=226 pf=2 blk=d19e2129eeed3379 din=2515bc54e6347783 fnv=6ee5a5ee58c19f75
idct16x16 1887 s=16 bp=226 pf=3 blk=d19e2129eeed3379 din=c4f144992445f1d8 fnv=df20c238e3d387ed
idct16x16 1888 s=16 bp=226 pf=4 blk=d19e2129eeed3379 din=55fa8741bf9e0383 fnv=62115da0996fa0db
idct16x16 1889 s=16 bp=227 pf=0 blk=223378cc47610f89 din=c8a6259ce7a13383 fnv=716b680ba67f5d03
idct16x16 1890 s=16 bp=227 pf=1 blk=223378cc47610f89 din=1d9e140efde29783 fnv=f4a68dafd1066803
idct16x16 1891 s=16 bp=227 pf=2 blk=223378cc47610f89 din=2515bc54e6347783 fnv=c3bfccc77c93d003
idct16x16 1892 s=16 bp=227 pf=3 blk=223378cc47610f89 din=c4f144992445f1d8 fnv=ea6ee3111188ecc5
idct16x16 1893 s=16 bp=227 pf=4 blk=223378cc47610f89 din=55fa8741bf9e0383 fnv=11a454748afb8103
idct16x16 1894 s=16 bp=228 pf=0 blk=c6cee26663c19e19 din=c8a6259ce7a13383 fnv=7ec643af3827a01b
idct16x16 1895 s=16 bp=228 pf=1 blk=c6cee26663c19e19 din=1d9e140efde29783 fnv=ce4def22157ee59b
idct16x16 1896 s=16 bp=228 pf=2 blk=c6cee26663c19e19 din=2515bc54e6347783 fnv=77397e7c5790835b
idct16x16 1897 s=16 bp=228 pf=3 blk=c6cee26663c19e19 din=c4f144992445f1d8 fnv=d8d56e565d876caf
idct16x16 1898 s=16 bp=228 pf=4 blk=c6cee26663c19e19 din=55fa8741bf9e0383 fnv=8dab2975af047096
idct16x16 1899 s=16 bp=229 pf=0 blk=2fad0eea15ec9a29 din=c8a6259ce7a13383 fnv=edb7fdf62efedce3
idct16x16 1900 s=16 bp=229 pf=1 blk=2fad0eea15ec9a29 din=1d9e140efde29783 fnv=c411513160af63a3
idct16x16 1901 s=16 bp=229 pf=2 blk=2fad0eea15ec9a29 din=2515bc54e6347783 fnv=b828334469bafb03
idct16x16 1902 s=16 bp=229 pf=3 blk=2fad0eea15ec9a29 din=c4f144992445f1d8 fnv=3f92492de8c6cc6a
idct16x16 1903 s=16 bp=229 pf=4 blk=2fad0eea15ec9a29 din=55fa8741bf9e0383 fnv=a8267810c0d3157e
idct16x16 1904 s=16 bp=230 pf=0 blk=457636f6531750b9 din=c8a6259ce7a13383 fnv=4415b1d44a2a446b
idct16x16 1905 s=16 bp=230 pf=1 blk=457636f6531750b9 din=1d9e140efde29783 fnv=6819c74aa8222f0b
idct16x16 1906 s=16 bp=230 pf=2 blk=457636f6531750b9 din=2515bc54e6347783 fnv=1ba7acd0ca04a6d3
idct16x16 1907 s=16 bp=230 pf=3 blk=457636f6531750b9 din=c4f144992445f1d8 fnv=698bd7c4692df9c6
idct16x16 1908 s=16 bp=230 pf=4 blk=457636f6531750b9 din=55fa8741bf9e0383 fnv=eb461f47956b0b5c
idct16x16 1909 s=16 bp=231 pf=0 blk=25c0a9091a0688c9 din=c8a6259ce7a13383 fnv=0af851af3d055023
idct16x16 1910 s=16 bp=231 pf=1 blk=25c0a9091a0688c9 din=1d9e140efde29783 fnv=14087d73ae913ba3
idct16x16 1911 s=16 bp=231 pf=2 blk=25c0a9091a0688c9 din=2515bc54e6347783 fnv=fe574c91351b9a03
idct16x16 1912 s=16 bp=231 pf=3 blk=25c0a9091a0688c9 din=c4f144992445f1d8 fnv=c96d72aa14cc4e66
idct16x16 1913 s=16 bp=231 pf=4 blk=25c0a9091a0688c9 din=55fa8741bf9e0383 fnv=9922d1c3a4ac45b8
idct16x16 1914 s=16 bp=232 pf=0 blk=9b742ad19040a759 din=c8a6259ce7a13383 fnv=59ca4e4a2043328b
idct16x16 1915 s=16 bp=232 pf=1 blk=9b742ad19040a759 din=1d9e140efde29783 fnv=4653f66f90c2d81b
idct16x16 1916 s=16 bp=232 pf=2 blk=9b742ad19040a759 din=2515bc54e6347783 fnv=edfc9375ea2771b3
idct16x16 1917 s=16 bp=232 pf=3 blk=9b742ad19040a759 din=c4f144992445f1d8 fnv=e9eca6207355ab05
idct16x16 1918 s=16 bp=232 pf=4 blk=9b742ad19040a759 din=55fa8741bf9e0383 fnv=83136480d499b434
idct16x16 1919 s=16 bp=233 pf=0 blk=29407aedffa61f69 din=c8a6259ce7a13383 fnv=31b8a4dc6c7f21b3
idct16x16 1920 s=16 bp=233 pf=1 blk=29407aedffa61f69 din=1d9e140efde29783 fnv=514aef7d8bf5be33
idct16x16 1921 s=16 bp=233 pf=2 blk=29407aedffa61f69 din=2515bc54e6347783 fnv=ef5054f0dde96743
idct16x16 1922 s=16 bp=233 pf=3 blk=29407aedffa61f69 din=c4f144992445f1d8 fnv=24ad570c538b281b
idct16x16 1923 s=16 bp=233 pf=4 blk=29407aedffa61f69 din=55fa8741bf9e0383 fnv=6ff459e89e3f66fa
idct16x16 1924 s=16 bp=234 pf=0 blk=943d6b78197e73f9 din=c8a6259ce7a13383 fnv=2e8aa3593d0ca58b
idct16x16 1925 s=16 bp=234 pf=1 blk=943d6b78197e73f9 din=1d9e140efde29783 fnv=bb5d6409948d4dbb
idct16x16 1926 s=16 bp=234 pf=2 blk=943d6b78197e73f9 din=2515bc54e6347783 fnv=aecb11aab38ff9c3
idct16x16 1927 s=16 bp=234 pf=3 blk=943d6b78197e73f9 din=c4f144992445f1d8 fnv=6625430a03f3b2c9
idct16x16 1928 s=16 bp=234 pf=4 blk=943d6b78197e73f9 din=55fa8741bf9e0383 fnv=5b3c1cbd6d5f03b2
idct16x16 1929 s=16 bp=235 pf=0 blk=d42646c229856109 din=c8a6259ce7a13383 fnv=c128bcf2a836a783
idct16x16 1930 s=16 bp=235 pf=1 blk=d42646c229856109 din=1d9e140efde29783 fnv=a08993f24151b283
idct16x16 1931 s=16 bp=235 pf=2 blk=d42646c229856109 din=2515bc54e6347783 fnv=30a63b7800bf1a83
idct16x16 1932 s=16 bp=235 pf=3 blk=d42646c229856109 din=c4f144992445f1d8 fnv=5479ae130e235d45
idct16x16 1933 s=16 bp=235 pf=4 blk=d42646c229856109 din=55fa8741bf9e0383 fnv=4e4a509640fc4383
idct16x16 1934 s=16 bp=236 pf=0 blk=7244640dd1a35699 din=c8a6259ce7a13383 fnv=3f56dc53379a2ffb
idct16x16 1935 s=16 bp=236 pf=1 blk=7244640dd1a35699 din=1d9e140efde29783 fnv=f0da8f49df9632cb
idct16x16 1936 s=16 bp=236 pf=2 blk=7244640dd1a35699 din=2515bc54e6347783 fnv=ae4edd35d913bee3
idct16x16 1937 s=16 bp=236 pf=3 blk=7244640dd1a35699 din=c4f144992445f1d8 fnv=a31a57710c5326bd
idct16x16 1938 s=16 bp=236 pf=4 blk=7244640dd1a35699 din=55fa8741bf9e0383 fnv=90316594bf25227b
idct16x16 1939 s=16 bp=237 pf=0 blk=4cd47c7eaa6c31a9 din=c8a6259ce7a13383 fnv=a238409fef9f8933
idct16x16 1940 s=16 bp=237 pf=1 blk=4cd47c7eaa6c31a9 din=1d9e140efde29783 fnv=e1f47041769339f3
idct16x16 1941 s=16 bp=237 pf=2 blk=4cd47c7eaa6c31a9 din=2515bc54e6347783 fnv=9d7fa416b0fee2c3
idct16x16 1942 s=16 bp=237 pf=3 blk=4cd47c7eaa6c31a9 din=c4f144992445f1d8 fnv=7d5668bbaba41acf
idct16x16 1943 s=16 bp=237 pf=4 blk=4cd47c7eaa6c31a9 din=55fa8741bf9e0383 fnv=f1f662a4a0160ed6
idct16x16 1944 s=16 bp=238 pf=0 blk=76527cd5e4785c39 din=c8a6259ce7a13383 fnv=eb694899f45db9f3
idct16x16 1945 s=16 bp=238 pf=1 blk=76527cd5e4785c39 din=1d9e140efde29783 fnv=610e25a15a06acd3
idct16x16 1946 s=16 bp=238 pf=2 blk=76527cd5e4785c39 din=2515bc54e6347783 fnv=e0e7ba23d475bd0b
idct16x16 1947 s=16 bp=238 pf=3 blk=76527cd5e4785c39 din=c4f144992445f1d8 fnv=f5eea47e2514ce2e
idct16x16 1948 s=16 bp=238 pf=4 blk=76527cd5e4785c39 din=55fa8741bf9e0383 fnv=5e88dfd2b0076b6d
idct16x16 1949 s=16 bp=239 pf=0 blk=02efa8910c002a49 din=c8a6259ce7a13383 fnv=c4f7346a14572a83
idct16x16 1950 s=16 bp=239 pf=1 blk=02efa8910c002a49 din=1d9e140efde29783 fnv=0b821b85b99f1303
idct16x16 1951 s=16 bp=239 pf=2 blk=02efa8910c002a49 din=2515bc54e6347783 fnv=293c422e7b842a83
idct16x16 1952 s=16 bp=239 pf=3 blk=02efa8910c002a49 din=c4f144992445f1d8 fnv=7053f49dd2c6bb58
idct16x16 1953 s=16 bp=239 pf=4 blk=02efa8910c002a49 din=55fa8741bf9e0383 fnv=31514614d42067c7
idct16x16 1954 s=16 bp=240 pf=0 blk=724d8cd0d8046cd9 din=c8a6259ce7a13383 fnv=13340f06c3d4104b
idct16x16 1955 s=16 bp=240 pf=1 blk=724d8cd0d8046cd9 din=1d9e140efde29783 fnv=eb35a21ed9f2895b
idct16x16 1956 s=16 bp=240 pf=2 blk=724d8cd0d8046cd9 din=2515bc54e6347783 fnv=bde6f6b71869f39b
idct16x16 1957 s=16 bp=240 pf=3 blk=724d8cd0d8046cd9 din=c4f144992445f1d8 fnv=d9afe8ce95dafe7c
idct16x16 1958 s=16 bp=240 pf=4 blk=724d8cd0d8046cd9 din=55fa8741bf9e0383 fnv=dd17236e6b5b7276
idct16x16 1959 s=16 bp=241 pf=0 blk=8c817212adb068e9 din=c8a6259ce7a13383 fnv=fa6a93ea0273cd43
idct16x16 1960 s=16 bp=241 pf=1 blk=8c817212adb068e9 din=1d9e140efde29783 fnv=04dbb7e3f74ae643
idct16x16 1961 s=16 bp=241 pf=2 blk=8c817212adb068e9 din=2515bc54e6347783 fnv=8b0fe748bf637c83
idct16x16 1962 s=16 bp=241 pf=3 blk=8c817212adb068e9 din=c4f144992445f1d8 fnv=9bad86754982220b
idct16x16 1963 s=16 bp=241 pf=4 blk=8c817212adb068e9 din=55fa8741bf9e0383 fnv=88942dcf9b752bee
idct16x16 1964 s=16 bp=242 pf=0 blk=06ed772b0cf4e179 din=c8a6259ce7a13383 fnv=1f7ee38eb27ab183
idct16x16 1965 s=16 bp=242 pf=1 blk=06ed772b0cf4e179 din=1d9e140efde29783 fnv=ebb1a22d29f620f3
idct16x16 1966 s=16 bp=242 pf=2 blk=06ed772b0cf4e179 din=2515bc54e6347783 fnv=05e3c0fc09c72133
idct16x16 1967 s=16 bp=242 pf=3 blk=06ed772b0cf4e179 din=c4f144992445f1d8 fnv=c4d214c2af06a8ca
idct16x16 1968 s=16 bp=242 pf=4 blk=06ed772b0cf4e179 din=55fa8741bf9e0383 fnv=e7b1b354b4b0a820
idct16x16 1969 s=16 bp=243 pf=0 blk=85638110c7a38d89 din=c8a6259ce7a13383 fnv=db2891f84789ca13
idct16x16 1970 s=16 bp=243 pf=1 blk=85638110c7a38d89 din=1d9e140efde29783 fnv=c0ad38e8c93b1ed3
idct16x16 1971 s=16 bp=243 pf=2 blk=85638110c7a38d89 din=2515bc54e6347783 fnv=020132170dd02e03
idct16x16 1972 s=16 bp=243 pf=3 blk=85638110c7a38d89 din=c4f144992445f1d8 fnv=48225e752f93b9c5
idct16x16 1973 s=16 bp=243 pf=4 blk=85638110c7a38d89 din=55fa8741bf9e0383 fnv=f201c635c54fae03
idct16x16 1974 s=16 bp=244 pf=0 blk=94592712fe51ec19 din=c8a6259ce7a13383 fnv=6cda5061dea9373b
idct16x16 1975 s=16 bp=244 pf=1 blk=94592712fe51ec19 din=1d9e140efde29783 fnv=1fc84f338cc3331b
idct16x16 1976 s=16 bp=244 pf=2 blk=94592712fe51ec19 din=2515bc54e6347783 fnv=13d24b39d621c571
idct16x16 1977 s=16 bp=244 pf=3 blk=94592712fe51ec19 din=c4f144992445f1d8 fnv=cbc9bccd4f035418
idct16x16 1978 s=16 bp=244 pf=4 blk=94592712fe51ec19 din=55fa8741bf9e0383 fnv=85ed3fe1d621c16f
idct16x16 1979 s=16 bp=245 pf=0 blk=73b86e33c66c5629 din=c8a6259ce7a13383 fnv=7eeb9f4a36306c03
idct16x16 1980 s=16 bp=245 pf=1 blk=73b86e33c66c5629 din=1d9e140efde29783 fnv=003874585f0a93f3
idct16x16 1981 s=16 bp=245 pf=2 blk=73b86e33c66c5629 din=2515bc54e6347783 fnv=c10c70827dc85c8b
idct16x16 1982 s=16 bp=245 pf=3 blk=73b86e33c66c5629 din=c4f144992445f1d8 fnv=3b29eb098538fecc
idct16x16 1983 s=16 bp=245 pf=4 blk=73b86e33c66c5629 din=55fa8741bf9e0383 fnv=6d49880cde3d14f6
idct16x16 1984 s=16 bp=246 pf=0 blk=a096056ab74c2cb9 din=c8a6259ce7a13383 fnv=dd099aedc420857f
idct16x16 1985 s=16 bp=246 pf=1 blk=a096056ab74c2cb9 din=1d9e140efde29783 fnv=26e3729e30f7664f
idct16x16 1986 s=16 bp=246 pf=2 blk=a096056ab74c2cb9 din=2515bc54e6347783 fnv=717a9613eba5ceb9
idct16x16 1987 s=16 bp=246 pf=3 blk=a096056ab74c2cb9 din=c4f144992445f1d8 fnv=5bcc8ea08546f430
idct16x16 1988 s=16 bp=246 pf=4 blk=a096056ab74c2cb9 din=55fa8741bf9e0383 fnv=e0d15a29d0bbfaa6
idct16x16 1989 s=16 bp=247 pf=0 blk=dd594d005fb646c9 din=c8a6259ce7a13383 fnv=adface2713665153
idct16x16 1990 s=16 bp=247 pf=1 blk=dd594d005fb646c9 din=1d9e140efde29783 fnv=6cfdb43cae3e5973
idct16x16 1991 s=16 bp=247 pf=2 blk=dd594d005fb646c9 din=2515bc54e6347783 fnv=4bfb6ed00d195de3
idct16x16 1992 s=16 bp=247 pf=3 blk=dd594d005fb646c9 din=c4f144992445f1d8 fnv=b2712a04ae0a0f98
idct16x16 1993 s=16 bp=247 pf=4 blk=dd594d005fb646c9 din=55fa8741bf9e0383 fnv=5cc1ccc7f19e7f39
idct16x16 1994 s=16 bp=248 pf=0 blk=ddcd742e5cea4359 din=c8a6259ce7a13383 fnv=2fc3b07a13a1460f
idct16x16 1995 s=16 bp=248 pf=1 blk=ddcd742e5cea4359 din=1d9e140efde29783 fnv=b7f97cdf3c4db51f
idct16x16 1996 s=16 bp=248 pf=2 blk=ddcd742e5cea4359 din=2515bc54e6347783 fnv=511de5c8959b3705
idct16x16 1997 s=16 bp=248 pf=3 blk=ddcd742e5cea4359 din=c4f144992445f1d8 fnv=023b269eddc97313
idct16x16 1998 s=16 bp=248 pf=4 blk=ddcd742e5cea4359 din=55fa8741bf9e0383 fnv=894d4a85262ea78f
idct16x16 1999 s=16 bp=249 pf=0 blk=ce456807d958fd69 din=c8a6259ce7a13383 fnv=6621cca52b1758eb
idct16x16 2000 s=16 bp=249 pf=1 blk=ce456807d958fd69 din=1d9e140efde29783 fnv=0ad05fce59ac995b
idct16x16 2001 s=16 bp=249 pf=2 blk=ce456807d958fd69 din=2515bc54e6347783 fnv=0c77a90c23d036ab
idct16x16 2002 s=16 bp=249 pf=3 blk=ce456807d958fd69 din=c4f144992445f1d8 fnv=6699b5a4a54d9792
idct16x16 2003 s=16 bp=249 pf=4 blk=ce456807d958fd69 din=55fa8741bf9e0383 fnv=23933053bdf30a00
idct16x16 2004 s=16 bp=250 pf=0 blk=4e3e6f57c3b3a1f9 din=c8a6259ce7a13383 fnv=71616347b9cf4ceb
idct16x16 2005 s=16 bp=250 pf=1 blk=4e3e6f57c3b3a1f9 din=1d9e140efde29783 fnv=add591d1b3b44623
idct16x16 2006 s=16 bp=250 pf=2 blk=4e3e6f57c3b3a1f9 din=2515bc54e6347783 fnv=c258df4c308bdb21
idct16x16 2007 s=16 bp=250 pf=3 blk=4e3e6f57c3b3a1f9 din=c4f144992445f1d8 fnv=43a16da2093e3112
idct16x16 2008 s=16 bp=250 pf=4 blk=4e3e6f57c3b3a1f9 din=55fa8741bf9e0383 fnv=26de0ca56592edc8
idct16x16 2009 s=16 bp=251 pf=0 blk=927ddc696b465d09 din=c8a6259ce7a13383 fnv=0fb6e803fcaf2003
idct16x16 2010 s=16 bp=251 pf=1 blk=927ddc696b465d09 din=1d9e140efde29783 fnv=bbd0da81d735da03
idct16x16 2011 s=16 bp=251 pf=2 blk=927ddc696b465d09 din=2515bc54e6347783 fnv=747981427c3e5283
idct16x16 2012 s=16 bp=251 pf=3 blk=927ddc696b465d09 din=c4f144992445f1d8 fnv=f96e9d43cdb4680f
idct16x16 2013 s=16 bp=251 pf=4 blk=927ddc696b465d09 din=55fa8741bf9e0383 fnv=76f416bc97c9a2d5
idct16x16 2014 s=16 bp=252 pf=0 blk=d1598be3c1292499 din=c8a6259ce7a13383 fnv=48651b0ef37d8037
idct16x16 2015 s=16 bp=252 pf=1 blk=d1598be3c1292499 din=1d9e140efde29783 fnv=8b6cf2f59dd77217
idct16x16 2016 s=16 bp=252 pf=2 blk=d1598be3c1292499 din=2515bc54e6347783 fnv=ac6edd2144004671
idct16x16 2017 s=16 bp=252 pf=3 blk=d1598be3c1292499 din=c4f144992445f1d8 fnv=18f5ed207d25e288
idct16x16 2018 s=16 bp=252 pf=4 blk=d1598be3c1292499 din=55fa8741bf9e0383 fnv=9faaa46a5e89fd84
idct16x16 2019 s=16 bp=253 pf=0 blk=303b205b7655cfa9 din=c8a6259ce7a13383 fnv=6ff83d1cc30cdb2b
idct16x16 2020 s=16 bp=253 pf=1 blk=303b205b7655cfa9 din=1d9e140efde29783 fnv=067fb49baf3f5deb
idct16x16 2021 s=16 bp=253 pf=2 blk=303b205b7655cfa9 din=2515bc54e6347783 fnv=85cd22ffae55088b
idct16x16 2022 s=16 bp=253 pf=3 blk=303b205b7655cfa9 din=c4f144992445f1d8 fnv=265db57cf9f321c2
idct16x16 2023 s=16 bp=253 pf=4 blk=303b205b7655cfa9 din=55fa8741bf9e0383 fnv=91b9d0d959a30bfb
idct16x16 2024 s=16 bp=254 pf=0 blk=66b025c8d7d64a39 din=c8a6259ce7a13383 fnv=203e34917e86b35b
idct16x16 2025 s=16 bp=254 pf=1 blk=66b025c8d7d64a39 din=1d9e140efde29783 fnv=d983c228351f43fb
idct16x16 2026 s=16 bp=254 pf=2 blk=66b025c8d7d64a39 din=2515bc54e6347783 fnv=76e39458222d633d
idct16x16 2027 s=16 bp=254 pf=3 blk=66b025c8d7d64a39 din=c4f144992445f1d8 fnv=f57ffad596bfcbdd
idct16x16 2028 s=16 bp=254 pf=4 blk=66b025c8d7d64a39 din=55fa8741bf9e0383 fnv=8017febc2db90cef
idct16x16 2029 s=16 bp=255 pf=0 blk=ea8441d5d93ee849 din=c8a6259ce7a13383 fnv=247a8b4f8dcdf4a3
idct16x16 2030 s=16 bp=255 pf=1 blk=ea8441d5d93ee849 din=1d9e140efde29783 fnv=954fc8b685c59443
idct16x16 2031 s=16 bp=255 pf=2 blk=ea8441d5d93ee849 din=2515bc54e6347783 fnv=b85b20a8fe847223
idct16x16 2032 s=16 bp=255 pf=3 blk=ea8441d5d93ee849 din=c4f144992445f1d8 fnv=eb7e56c29dd9f78e
idct16x16 2033 s=16 bp=255 pf=4 blk=ea8441d5d93ee849 din=55fa8741bf9e0383 fnv=09ef465cdba5907b
idct16x16 2034 s=16 bp=256 pf=0 blk=5463b4bd5db188d9 din=c8a6259ce7a13383 fnv=b40846d5da1ea9bf
idct16x16 2035 s=16 bp=256 pf=1 blk=5463b4bd5db188d9 din=1d9e140efde29783 fnv=c008511a3acd8e77
idct16x16 2036 s=16 bp=256 pf=2 blk=5463b4bd5db188d9 din=2515bc54e6347783 fnv=544600d26550c7d5
idct16x16 2037 s=16 bp=256 pf=3 blk=5463b4bd5db188d9 din=c4f144992445f1d8 fnv=1ac939c55382cfe0
idct16x16 2038 s=16 bp=256 pf=4 blk=5463b4bd5db188d9 din=55fa8741bf9e0383 fnv=4ba3a06fb80a50c8
idct16x16 2039 s=16 bp=257 pf=0 blk=7704a903a40924e9 din=c8a6259ce7a13383 fnv=5feb080d3d25a783
idct16x16 2040 s=16 bp=257 pf=1 blk=7704a903a40924e9 din=1d9e140efde29783 fnv=3140079f2fcbdd93
idct16x16 2041 s=16 bp=257 pf=2 blk=7704a903a40924e9 din=2515bc54e6347783 fnv=fb354562b78bcbc3
idct16x16 2042 s=16 bp=257 pf=3 blk=7704a903a40924e9 din=c4f144992445f1d8 fnv=9be1da1842f79145
idct16x16 2043 s=16 bp=257 pf=4 blk=7704a903a40924e9 din=55fa8741bf9e0383 fnv=3c66febca3767cae
idct16x16 2044 s=16 bp=258 pf=0 blk=1f7ed2740b8abd79 din=c8a6259ce7a13383 fnv=12fcc0f55a2da55f
idct16x16 2045 s=16 bp=258 pf=1 blk=1f7ed2740b8abd79 din=1d9e140efde29783 fnv=c82ddd21fccd6eff
idct16x16 2046 s=16 bp=258 pf=2 blk=1f7ed2740b8abd79 din=2515bc54e6347783 fnv=25be1e7d463cc3b1
idct16x16 2047 s=16 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=42ee42a4e528d319
idct16x16 2048 s=16 bp=258 pf=4 blk=1f7ed2740b8abd79 din=55fa8741bf9e0383 fnv=e31c2c503d38cff1
idct16x16 2049 s=16 bp=259 pf=0 blk=ca64689c33333083 din=c8a6259ce7a13383 fnv=b6e05f3f3f800cea
idct16x16 2050 s=16 bp=259 pf=1 blk=ca64689c33333083 din=1d9e140efde29783 fnv=12063639a7ba1b2d
idct16x16 2051 s=16 bp=259 pf=2 blk=ca64689c33333083 din=2515bc54e6347783 fnv=0f46283992a5db2d
idct16x16 2052 s=16 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=c1be27f05a6a4485
idct16x16 2053 s=16 bp=259 pf=4 blk=ca64689c33333083 din=55fa8741bf9e0383 fnv=ba5edcc6744191f9
idct16x16 2054 s=16 bp=260 pf=0 blk=83c1acc12c5fa783 din=c8a6259ce7a13383 fnv=e09a30266c6f0e08
idct16x16 2055 s=16 bp=260 pf=1 blk=83c1acc12c5fa783 din=1d9e140efde29783 fnv=619aedef05fc46d1
idct16x16 2056 s=16 bp=260 pf=2 blk=83c1acc12c5fa783 din=2515bc54e6347783 fnv=af851b48a4937de3
idct16x16 2057 s=16 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=82c98abc4f271252
idct16x16 2058 s=16 bp=260 pf=4 blk=83c1acc12c5fa783 din=55fa8741bf9e0383 fnv=885e990bfe3d7959
idct16x16 2059 s=16 bp=261 pf=0 blk=351808b86216d871 din=c8a6259ce7a13383 fnv=e5bf568edf6760c4
idct16x16 2060 s=16 bp=261 pf=1 blk=351808b86216d871 din=1d9e140efde29783 fnv=87be6b27f81f8dc8
idct16x16 2061 s=16 bp=261 pf=2 blk=351808b86216d871 din=2515bc54e6347783 fnv=a94506738d342980
idct16x16 2062 s=16 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=f51152b2e1fa8a71
idct16x16 2063 s=16 bp=261 pf=4 blk=351808b86216d871 din=55fa8741bf9e0383 fnv=9bb6e4fbbacc88f7
idct16x16 2064 s=16 bp=262 pf=0 blk=9a8123bec8e2b989 din=c8a6259ce7a13383 fnv=3e3d3d0f64c78c83
idct16x16 2065 s=16 bp=262 pf=1 blk=9a8123bec8e2b989 din=1d9e140efde29783 fnv=1d9e140efde29783
idct16x16 2066 s=16 bp=262 pf=2 blk=9a8123bec8e2b989 din=2515bc54e6347783 fnv=adbabb94bd4fff83
idct16x16 2067 s=16 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d18e2e2fcab44245
idct16x16 2068 s=16 bp=262 pf=4 blk=9a8123bec8e2b989 din=55fa8741bf9e0383 fnv=cb5ed0b2fd8d2883
idct16x16 2069 s=16 bp=263 pf=0 blk=2eb73de501085e03 din=c8a6259ce7a13383 fnv=c8a6259ce7a13383
idct16x16 2070 s=16 bp=263 pf=1 blk=2eb73de501085e03 din=1d9e140efde29783 fnv=a806fc9c80bc3e83
idct16x16 2071 s=16 bp=263 pf=2 blk=2eb73de501085e03 din=2515bc54e6347783 fnv=3823a4224029a683
idct16x16 2072 s=16 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=5bf716bd4d8de945
idct16x16 2073 s=16 bp=263 pf=4 blk=2eb73de501085e03 din=55fa8741bf9e0383 fnv=55c7b9408066cf83
idct16x16 2074 s=16 bp=264 pf=0 blk=3a39d85167590c83 din=c8a6259ce7a13383 fnv=1dc52b33f74cdd0e
idct16x16 2075 s=16 bp=264 pf=1 blk=3a39d85167590c83 din=1d9e140efde29783 fnv=c5deb0ba1d700c8b
idct16x16 2076 s=16 bp=264 pf=2 blk=3a39d85167590c83 din=2515bc54e6347783 fnv=9ebd69d4242c1584
idct16x16 2077 s=16 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=8e54cb27933d17c5
idct16x16 2078 s=16 bp=264 pf=4 blk=3a39d85167590c83 din=55fa8741bf9e0383 fnv=30190b8467758e2c
idct16x16 2079 s=16 bp=265 pf=0 blk=b452df61fea984e4 din=c8a6259ce7a13383 fnv=0c195dd468feb4a9
idct16x16 2080 s=16 bp=265 pf=1 blk=b452df61fea984e4 din=1d9e140efde29783 fnv=34df8dabcacbba18
idct16x16 2081 s=16 bp=265 pf=2 blk=b452df61fea984e4 din=2515bc54e6347783 fnv=65790b384f8fda96
idct16x16 2082 s=16 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=c4bfb4e99b314481
idct16x16 2083 s=16 bp=265 pf=4 blk=b452df61fea984e4 din=55fa8741bf9e0383 fnv=edeec41747f3302c
idct16x16 2084 s=1 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2085 s=1 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=7b9c53400f78c530
idct16x16 2086 s=1 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=0dbacacb8a4cf0d1
idct16x16 2087 s=1 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d7882f5577655960
idct16x16 2088 s=1 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=0bce63fbf8f8e9b6
idct16x16 2089 s=1 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=a2b301231eb5b828
idct16x16 2090 s=1 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=a27a04bbe26eadc3
idct16x16 2091 s=1 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=6090515d89973ffe
idct16x16 2092 s=1 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d7882f5577655960
idct16x16 2093 s=1 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=f3ddb54ecc90f82d
idct16x16 2094 s=1 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=f1615a6d33cb8cdd
idct16x16 2095 s=1 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=2f30903f44d83916
idct16x16 2096 s=2 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2097 s=2 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=363b35dbc7e8a780
idct16x16 2098 s=2 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=6fbfc5ac37533895
idct16x16 2099 s=2 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=08a69a0c94f9d717
idct16x16 2100 s=2 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=c422dc6545ee8b3c
idct16x16 2101 s=2 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=f956411c2e47e61d
idct16x16 2102 s=2 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=e1baa7be7392d5da
idct16x16 2103 s=2 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=01000c2991a81645
idct16x16 2104 s=2 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=08a69a0c94f9d717
idct16x16 2105 s=2 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=3f4f1903f5b87109
idct16x16 2106 s=2 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=bfce77a25ed65707
idct16x16 2107 s=2 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=40a0f0b7e77f6261
idct16x16 2108 s=3 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2109 s=3 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=e72f44e3d3c58468
idct16x16 2110 s=3 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=1ef7c4ff3b8b5744
idct16x16 2111 s=3 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=2dac8dc262c62627
idct16x16 2112 s=3 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=fd4a2a2f4f2c76ca
idct16x16 2113 s=3 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=368dcd5b1ea84299
idct16x16 2114 s=3 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=259aacd7d102099b
idct16x16 2115 s=3 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=f447b4971b4b6949
idct16x16 2116 s=3 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=2dac8dc262c62627
idct16x16 2117 s=3 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=623ef7d534c13e20
idct16x16 2118 s=3 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=53ed71cfe31ca965
idct16x16 2119 s=3 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=f27ff255b6a4911c
idct16x16 2120 s=15 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2121 s=15 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=7a02b2544e9d42f7
idct16x16 2122 s=15 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=cbf4d7d5d7ec686a
idct16x16 2123 s=15 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=940eb65b779cebab
idct16x16 2124 s=15 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=35b458cff7e1780f
idct16x16 2125 s=15 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=341f0a18ad0de73f
idct16x16 2126 s=15 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=052c754ad5cfef86
idct16x16 2127 s=15 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=3c761eb44bceeb50
idct16x16 2128 s=15 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=940eb65b779cebab
idct16x16 2129 s=15 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=f07af2584cbc4330
idct16x16 2130 s=15 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=165d52dc118a560b
idct16x16 2131 s=15 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=a9c257864c30d53d
idct16x16 2132 s=16 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2133 s=16 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=bed01f4279796189
idct16x16 2134 s=16 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=9245ef322c43efe8
idct16x16 2135 s=16 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d18e2e2fcab44245
idct16x16 2136 s=16 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=42ee42a4e528d319
idct16x16 2137 s=16 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=c1be27f05a6a4485
idct16x16 2138 s=16 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=82c98abc4f271252
idct16x16 2139 s=16 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=f51152b2e1fa8a71
idct16x16 2140 s=16 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=d18e2e2fcab44245
idct16x16 2141 s=16 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=5bf716bd4d8de945
idct16x16 2142 s=16 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=8e54cb27933d17c5
idct16x16 2143 s=16 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=c4bfb4e99b314481
idct16x16 2144 s=17 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2145 s=17 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=610786d38fdd0765
idct16x16 2146 s=17 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=3b7ddabb77e39774
idct16x16 2147 s=17 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=1b40569d8b1b4262
idct16x16 2148 s=17 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=adf0825cf345ec61
idct16x16 2149 s=17 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=a41def646e96b60c
idct16x16 2150 s=17 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=de0bc07a27b1ac45
idct16x16 2151 s=17 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=68d6397cbe137125
idct16x16 2152 s=17 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=1b40569d8b1b4262
idct16x16 2153 s=17 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=f0d738b45d7c9062
idct16x16 2154 s=17 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=e43073e09cab398d
idct16x16 2155 s=17 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=ce9b15887ff77202
idct16x16 2156 s=32 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2157 s=32 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=265e908dd4e7b34d
idct16x16 2158 s=32 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=2faadcd3fd9ab5c3
idct16x16 2159 s=32 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=c7dc704529e95e1d
idct16x16 2160 s=32 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=f84455a91ccd70a9
idct16x16 2161 s=32 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=8aed3105d49b5797
idct16x16 2162 s=32 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=195a71c4ef0484fc
idct16x16 2163 s=32 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=46ff910afbd3017f
idct16x16 2164 s=32 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=c7dc704529e95e1d
idct16x16 2165 s=32 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=4eca22b40bbbc47d
idct16x16 2166 s=32 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=14998f5ba358d923
idct16x16 2167 s=32 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=87ced0d5d6f77af5
idct16x16 2168 s=33 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2169 s=33 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=4d8faccbdb9fe408
idct16x16 2170 s=33 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=0836860b882c631d
idct16x16 2171 s=33 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=778c7580dab718a1
idct16x16 2172 s=33 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=12c2c8f575cd34d4
idct16x16 2173 s=33 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=c8e26e6a5ad544b5
idct16x16 2174 s=33 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=486847e9c9e16f50
idct16x16 2175 s=33 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=a76d29c768a99eb3
idct16x16 2176 s=33 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=778c7580dab718a1
idct16x16 2177 s=33 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=141fe5e488cae661
idct16x16 2178 s=33 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=c700ff2cde4f68cf
idct16x16 2179 s=33 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=c57d462fee43c65c
idct16x16 2180 s=64 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2181 s=64 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=67d210c0fa0a87f9
idct16x16 2182 s=64 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=58ad203baa92581d
idct16x16 2183 s=64 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=1b19f546138a6315
idct16x16 2184 s=64 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=881aad38160ec065
idct16x16 2185 s=64 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=87a7f7fa78b6d16a
idct16x16 2186 s=64 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=bd79ce0206acd5d9
idct16x16 2187 s=64 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=4959b007d0f8201c
idct16x16 2188 s=64 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=1b19f546138a6315
idct16x16 2189 s=64 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=f570f91a148c4bb5
idct16x16 2190 s=64 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=374c22d4e7da1a7f
idct16x16 2191 s=64 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=add533e554a774e5
idct16x16 2192 s=65 bp=0 pf=3 blk=218035740d3f1b83 din=c4f144992445f1d8 fnv=c4f144992445f1d8
idct16x16 2193 s=65 bp=1 pf=3 blk=96149a07303b1b83 din=c4f144992445f1d8 fnv=e9238e5cae80364d
idct16x16 2194 s=65 bp=2 pf=3 blk=0c89b4d915d3cd83 din=c4f144992445f1d8 fnv=1dbd2129af4968ad
idct16x16 2195 s=65 bp=3 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=9dba19e5efa9eecc
idct16x16 2196 s=65 bp=258 pf=3 blk=1f7ed2740b8abd79 din=c4f144992445f1d8 fnv=086bfb3f0e2b3c2a
idct16x16 2197 s=65 bp=259 pf=3 blk=ca64689c33333083 din=c4f144992445f1d8 fnv=51a4a13d7bc01d73
idct16x16 2198 s=65 bp=260 pf=3 blk=83c1acc12c5fa783 din=c4f144992445f1d8 fnv=b31e3e76e7bad564
idct16x16 2199 s=65 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=e9195dbba4a77b02
idct16x16 2200 s=65 bp=262 pf=3 blk=9a8123bec8e2b989 din=c4f144992445f1d8 fnv=9dba19e5efa9eecc
idct16x16 2201 s=65 bp=263 pf=3 blk=2eb73de501085e03 din=c4f144992445f1d8 fnv=c8996e444000bb4c
idct16x16 2202 s=65 bp=264 pf=3 blk=3a39d85167590c83 din=c4f144992445f1d8 fnv=f36eb0ec3b43228f
idct16x16 2203 s=65 bp=265 pf=3 blk=b452df61fea984e4 din=c4f144992445f1d8 fnv=5ab4252f4f577348
idct16x16 2204 s=33 bp=261 pf=0 blk=351808b86216d871 din=c8a6259ce7a13383 fnv=313402875f83af34
idct16x16 2205 s=33 bp=261 pf=1 blk=351808b86216d871 din=1d9e140efde29783 fnv=384a6103e68d6cac
idct16x16 2206 s=33 bp=261 pf=2 blk=351808b86216d871 din=2515bc54e6347783 fnv=21a231b3014b3e94
idct16x16 2207 s=33 bp=261 pf=3 blk=351808b86216d871 din=c4f144992445f1d8 fnv=a76d29c768a99eb3
idct16x16 2208 s=33 bp=261 pf=4 blk=351808b86216d871 din=55fa8741bf9e0383 fnv=6a068bc8607bc8f8
idct16x16 2209 s=17 dc=0 pf=2 blk=218035740d3f1b83 din=2515bc54e6347783 fnv=2515bc54e6347783
idct16x16 2210 s=17 dc=1 pf=2 blk=63fbc123e9bd1382 din=2515bc54e6347783 fnv=2515bc54e6347783
idct16x16 2211 s=17 dc=-1 pf=2 blk=a7b82c2fbcabfc09 din=2515bc54e6347783 fnv=2515bc54e6347783
idct16x16 2212 s=17 dc=32767 pf=2 blk=9a8123bec8e2b989 din=2515bc54e6347783 fnv=0b68637b70c8a5c3
idct16x16 2213 s=17 dc=-32768 pf=2 blk=2eb73de501085e03 din=2515bc54e6347783 fnv=845d8f726ebb0b83
idct16x16 2214 s=17 dc=1000 pf=2 blk=42fadfdfd726c8e6 din=2515bc54e6347783 fnv=e6a84fd6f1381603
idct16x16 2215 s=17 dc=-1000 pf=2 blk=c7b951026f29846f din=2515bc54e6347783 fnv=d5577194b22a8f83
idct16x16 2216 s=17 dc=16384 pf=2 blk=9ae4b13b935a7a43 din=2515bc54e6347783 fnv=0b68637b70c8a5c3
"#;

/// The 9 raw byte fixtures (see module docs).
const RAW_FIXTURES: &str = r#"raw idct4x4 s=17 bp=21 pf=3 blk=77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c888 dst_in=1ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd346ce63179e441ed58dbc7adbbe468bcbba17b5431ffa5214c258ec94fef3753de10d1b8711b810bec1c73e05e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844d2dabaa314bef238ccc629f523a11e0b19b11ebc2dbc3a86a45ead108a8515db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbcd940bdde1808024f5a31719eaf11f7f47ef86867947b69f2e827b681ef3f3fc7af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b5a61e4198b5fefec7dfca5428880dc13da38f7696c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ad9f817536bcfb77003f4ee523e26d4864ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9e1066a6b46b70730b6c7cead05073b61217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac4b5c46717a305ee18e0060a780e9a04f19a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c795072c34402c7e5a7b393dac9795f9531e4d9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a1e1400bdd335b46447fbf42d95c59de317710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0250b4ff9dc72aace80be495345d284d25461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b6467affaa47d57f743ec9a3523b76efd6f457cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bcdb078c7d95ad912ace9b8753ddfdf5aceb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e6d004bdc2c12379e7546714663395ea0009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857d3c6283e39d852866d71a6263e1aa85253e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161323fa074ae9c036d7d6a9974f0c774c8a02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f dst_out=00ff0022086385441ac128aee9aa1eba5cff0000009fae4aca9f066765cc39c233ccffff00005f4a66db2044973f168c5fd8850000ffff3179e441ed58dbc7adbbe468bcbba17b5431ffa5214c258ec94fef3753de10d1b8711b810bec1c73e05e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844d2dabaa314bef238ccc629f523a11e0b19b11ebc2dbc3a86a45ead108a8515db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbcd940bdde1808024f5a31719eaf11f7f47ef86867947b69f2e827b681ef3f3fc7af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b5a61e4198b5fefec7dfca5428880dc13da38f7696c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ad9f817536bcfb77003f4ee523e26d4864ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9e1066a6b46b70730b6c7cead05073b61217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac4b5c46717a305ee18e0060a780e9a04f19a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c795072c34402c7e5a7b393dac9795f9531e4d9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a1e1400bdd335b46447fbf42d95c59de317710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0250b4ff9dc72aace80be495345d284d25461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b6467affaa47d57f743ec9a3523b76efd6f457cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bcdb078c7d95ad912ace9b8753ddfdf5aceb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e6d004bdc2c12379e7546714663395ea0009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857d3c6283e39d852866d71a6263e1aa85253e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161323fa074ae9c036d7d6a9974f0c774c8a02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f
raw idct4x4 s=4 bp=2 pf=1 blk=ff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7fff7f dst_in=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff dst_out=ff00ffff00ff0000ff00ffffff00ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
raw idct4x4 s=1 dc=1000 pf=2 blk=e803000000000000000000000000000000000000000000000000000000000000 dst_in=a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5 dst_out=ffffffffffffffa5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5
raw idct8x8 s=33 bp=73 pf=3 blk=82dff918046e9321d6393d27783f77fc6a2fc1972c8e9bb33ed4856e208effea527c89ef54b3a386a6bbcd9ec8b187aa3a6651407c7dabba0e9015d8704a0f5b228d19aaa48cb36f76f15d3a18f8971c0a91e14ccc80bbc5de7fa5e5c05a1f0ff211a948f4f9c3dc46dbedf96812a752daaf71bd1c98cbd4aea3359710bf2f07 dst_in=1ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd346ce63179e441ed58dbc7adbbe468bcbba17b5431ffa5214c258ec94fef3753de10d1b8711b810bec1c73e05e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844d2dabaa314bef238ccc629f523a11e0b19b11ebc2dbc3a86a45ead108a8515db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbcd940bdde1808024f5a31719eaf11f7f47ef86867947b69f2e827b681ef3f3fc7af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b5a61e4198b5fefec7dfca5428880dc13da38f7696c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ad9f817536bcfb77003f4ee523e26d4864ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9e1066a6b46b70730b6c7cead05073b61217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac4b5c46717a305ee18e0060a780e9a04f19a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c795072c34402c7e5a7b393dac9795f9531e4d9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a1e1400bdd335b46447fbf42d95c59de317710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0250b4ff9dc72aace80be495345d284d25461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b6467affaa47d57f743ec9a3523b76efd6f457cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bcdb078c7d95ad912ace9b8753ddfdf5aceb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e6d004bdc2c12379e7546714663395ea0009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857d3c6283e39d852866d71a6263e1aa85253e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161323fa074ae9c036d7d6a9974f0c774c8a02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f dst_out=00ffffffff00ff001ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233ffff00ff00ffffffdb2044973f168c5fd885dd346ce63179e441ed58dbc7adbbe4000000ffff000000a5214c258ec94fef3753de10d1b8711b810bec1c73e05e891fff0000ff000000008d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844d2dabff00000000ffff009f523a11e0b19b11ebc2dbc3a86a45ead108a8515db6d5e7caffffff00000000ff1162f55ce855106541a12945a9a30ad85fcbbcd940bdde1808ffffff00000000fff7f47ef86867947b69f2e827b681ef3f3fc7af58f3d2e6e026ffff0000ffff00008d9f89d3a58eada162ea9b2370bb422c1b5a61e4198b5fefec7dfca5428880dc13da38f7696c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ad9f817536bcfb77003f4ee523e26d4864ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9e1066a6b46b70730b6c7cead05073b61217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac4b5c46717a305ee18e0060a780e9a04f19a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c795072c34402c7e5a7b393dac9795f9531e4d9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a1e1400bdd335b46447fbf42d95c59de317710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0250b4ff9dc72aace80be495345d284d25461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b6467affaa47d57f743ec9a3523b76efd6f457cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bcdb078c7d95ad912ace9b8753ddfdf5aceb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e6d004bdc2c12379e7546714663395ea0009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857d3c6283e39d852866d71a6263e1aa85253e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161323fa074ae9c036d7d6a9974f0c774c8a02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f
raw idct8x8 s=8 bp=67 pf=0 blk=ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080ff7f0080 dst_in=00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 dst_out=ffff00ff00ff00ff0000ff00ff00ff00ffff00ff00ff00ff00007e00ff00ff00ffff00ff00ff00ff000012007e00ff00ffff00ff00ff00ffa2ff00ff00ff00ff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
raw idct8x8 s=2 bp=66 pf=4 blk=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff7f dst_in=0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e6 dst_out=d30000ffff0000ffff0000ffff0037ff00ff00ff00dc395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e60b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41668bb0d5fa1f44698eb3d8fd22476c91b6db00254a6f94b9de03284d7297bce1062b50759abfe4092e53789dc2e70c31567ba0c5ea0f34597ea3c8ed12375c81a6cbf0153a5f84a9cef3183d6287acd1f61b40658aafd4f91e43688db2d7fc21466b90b5daff24496e93b8dd02274c7196bbe0052a4f7499bee3082d52779cc1e6
raw idct16x16 s=65 bp=261 pf=3 blk=77276a5ec1fa2c959b0e3e7385812085ff75528b89b2549aa341a63acd11c88887953a5551637c44abd50eef15ab70010fa6225c192da433b3ea76305d6d188f97c70a40e12fcc07bba0de9ea578c0d11f1af2a0a98bf460c31746daedec6869a7bdda1e71601cdfcb6fae8235ea10f62fd2c25939ce4422d3c816387d90b817b777aaf101f56ccadb427e9ac5ff606e3fce9286c9f49477e3fde6490d58089ac7f57ab891edbcc9eb194ee655b9b03a4f0e622759ffe460f3b6b60f9d4358f0d7374a73214a0cddfbf41e66e516005b5f92323ce9ed34de03f486892d53a81ae73d1a22b10a5c040bd4ee19751850cf6f5a02c579c084ef13b556b7bd86f818f707eac4412fac3f1bb7be0105bea0977f66d2c10977d49423fa26994dde48eb0796ba5bd1b7fc8e2b9e8e1d9507f0b38fb6a232991124ce33c3f62edd59989117e88ae661a44cf23b895e6d25f540249f4a72172990749b4310c6786df9e80b27fe5a65f1f49c694b782ef1b58690e8af224270b9f2c4fc53e19676fdbc385a37d82ad881a9ecf45b6bfea845bce000bf3e123d493914f2633666288da4887c4776fa3e11c23c946b62ce94d595306dcf9ee27dd963647b730f368e1db0d87257d8ca99a13e8c477b5d9eb46513802ddf42b2326972b498836c06a8addf283d67fe9ae8311fdc0e8b5c6e08f534d041ef2a825bf964044a934dd6753d3378db dst_in=1ea2e48c086385441ac128aee9aa1eba5c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd346ce63179e441ed58dbc7adbbe468bcbba17b5431ffa5214c258ec94fef3753de10d1b8711b810bec1c73e05e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844d2dabaa314bef238ccc629f523a11e0b19b11ebc2dbc3a86a45ead108a8515db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbcd940bdde1808024f5a31719eaf11f7f47ef86867947b69f2e827b681ef3f3fc7af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b5a61e4198b5fefec7dfca5428880dc13da38f7696c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ad9f817536bcfb77003f4ee523e26d4864ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9e1066a6b46b70730b6c7cead05073b61217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac4b5c46717a305ee18e0060a780e9a04f19a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c795072c34402c7e5a7b393dac9795f9531e4d9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a1e1400bdd335b46447fbf42d95c59de317710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0250b4ff9dc72aace80be495345d284d25461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b6467affaa47d57f743ec9a3523b76efd6f457cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bcdb078c7d95ad912ace9b8753ddfdf5aceb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e6d004bdc2c12379e7546714663395ea0009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857d3c6283e39d852866d71a6263e1aa85253e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161323fa074ae9c036d7d6a9974f0c774c8a02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f dst_out=00ffffffff0000ff000000000000ff005c802156179fae4aca9f066765cc39c233cc28e85c675f4a66db2044973f168c5fd885dd346ce63179e441ed58dbc7adbb00ffff00efff000000ff00ff0000ffffef3753de10d1b8711b810bec1c73e05e891ffb68a3a56ce19b9b8d9c0bcd9f769ea3f418f84dd1fd2ad993b657d6b3844dff00ffff000000ffff00ff000000ff009b11ebc2dbc3a86a45ead108a8515db6d5e7ca43828ee526e311f01162f55ce855106541a12945a9a30ad85fcbbcd940bd00ff0000ffff00ff000000ffff00000067947b69f2e827b681ef3f3fc7af58f3d2e6e0268af9e9eaa07fd0cc8d9f89d3a58eada162ea9b2370bb422c1b5a61e419ffff00ff0000ff00000000ffffff00ff6c445b10e82e748e64b2dd3316b26420614fff78e58ee145750842aa109499694ae44ce6c37d1923998fc060e793aa63c6ffffffffff00ffffff000000ffffff0064ce25a199630d8c8e68c6914552761ea9bab2b3003b4e3fb838ccc05d60518acedf5eea0989bef1168c5ea0fa5b00cea9ff00ff00ffff00ff00ff00ff00ff0000217a4bc5a53c024408f261d728bb424547d1aa6baa48891f66b5ff7624938591d9b4b63ab5207de6d824e7f78076e74ac40000ffff00ffffffffff000000ff00ff9a5f4b9c98a3822167066a8f1430b9d3ae523a21013fbcc1665cb31ea4ae95f810bf4d1f663a4f29045a30e48a95c79507ffffff00000000ffffff0000ff0000ff9408eadf8c385b17404172e58edecd637318d1858d4e8120a927c838b9813adcdebb89ed65de4690da8691419c99e3b58a00ff00ffffff71ffff00ff00ffffff0017710e18959c330fdffcd340cae34817f12d23e0d61b64f525dd469a3cddc22b40f65379643499891ed2e101757db906b0ff00ff00ffffffff000000000000ff005461e308092db40996c569d403f885efe867e49245f49142580187ed61a9fed9a87334f03a30c45a2fee08546f4b08b646ffff00ff0000ffff0000ff00ffff00ff57cb410ab5afc0eadf6f955c4b457ff31e8401f6d10d4f71e1f2fd82bdf0bf206d90d2dfa62ede752f356c09e5383a88bc000000ffffffffffff0000ffff00ffffeb2e44bdc049e487f5e35b5a204b8156eee2643d3960a49a91114065d86e229dcb97e88ca78dada74c36d94080883e7e2e00000000ffff00ffff00ffffff0000ff009e77e827ac62dfd5af801e3e045c8e3605b725c9aa205811d84bd0a1afa060105cb54d8a219d5267ad56062bfaac857dffffffffffffffffff0000ff0000ff003e52661caf5452c3465487842ebd0f3a9003231c7faa7a25c9582e540a540c4c813083385c968bf7935f34ef8e74ac161300ff0000ffff0000ff00ffffffff00ff02ba2d9485b2444fb1e488f1475f6ffa20c12d5cad6db4d0b78cc2b6d5cb9bde4f
raw idct16x16 s=16 bp=1 pf=1 blk=0080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080008000800080 dst_in=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff dst_out=00ff00ff00ff00ff00ff00ff00000000ff00ff00ff00ff00ff00ff19ffffffff00ff00ff00ff00ff00ff00ff00000000ff00ff00ff00ff00ff00ffadffffffff00ff00ff00ff00ff00ff00ff00000000ff00ff00ff00ff00ff00ffd1ffffffff00ff00ff00ff00ff00ff00ff00390000ff00ff00ff00ff00ff15ffe5ffffffff00ff00ff00ff00ff00ff00ff00690000ff00ff00ff00ff15ff5dffedffffffff00ff00ff00ff00ff00ff00ff008d0000ff19ffadffd1ffe5ffedfffdffffffff00ff00ff00ff00ff00ff00ff00b1004900ff00ff00ff39ff69ff8dffb1edbdd500ff00ff00ff00ff00ff00ff00bd0d6500ff00ff00ff00ff00ff00ff49d5659dffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
raw idct16x16 s=3 bp=258 pf=0 blk=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ff7f dst_in=00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000 dst_out=20008800ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00ff00880020000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#;

/// `lcg_next` from the C harness: 32-bit LCG.
fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// `fill_u8`: high byte per LCG step.
fn fill_u8(p: &mut [u8], seed: u32) {
    let mut s = seed;
    for b in p.iter_mut() {
        s = lcg_next(&mut s);
        *b = (s >> 24) as u8;
    }
}

/// `fill_i16`: low 16 bits per LCG step.
fn fill_i16(p: &mut [i16], seed: u32) {
    let mut s = seed;
    for v in p.iter_mut() {
        s = lcg_next(&mut s);
        *v = (s & 0xFFFF) as u16 as i16;
    }
}

/// FNV-1a 64, as in the C harness.
fn fnv1a(p: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

/// Little-endian byte image of an `int16_t` block (the C harness hashes
/// the raw memory of the array).
fn i16_bytes(blk: &[i16]) -> Vec<u8> {
    let mut v = Vec::with_capacity(blk.len() * 2);
    for &x in blk {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// Lowercase hex, as in the C harness's `hex()`.
fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/* pattern ids: 0 zero, 1 all-MIN, 2 all-MAX, 3..3+ncoef-1 single nonzero
 * (i16::MAX at i), then checkerboard, ramp, lcg1, dc_max, dc_min, alt1,
 * lcg2.  npat = ncoef + 10 (mirrors the C harness's BP_* macros). */
fn bp_checker(nc: usize) -> usize {
    nc + 3
}
fn bp_ramp(nc: usize) -> usize {
    nc + 4
}
fn bp_lcg1(nc: usize) -> usize {
    nc + 5
}
fn bp_dcmax(nc: usize) -> usize {
    nc + 6
}
fn bp_dcmin(nc: usize) -> usize {
    nc + 7
}
fn bp_alt1(nc: usize) -> usize {
    nc + 8
}
fn bp_lcg2(nc: usize) -> usize {
    nc + 9
}

fn make_block(blk: &mut [i16], ncoef: usize, bp: usize) {
    match bp {
        0 => blk.fill(0),
        1 => blk.fill(i16::MIN),
        2 => blk.fill(i16::MAX),
        _ => {
            if bp < 3 + ncoef {
                blk.fill(0);
                blk[bp - 3] = i16::MAX;
            } else if bp == bp_checker(ncoef) {
                for (i, v) in blk.iter_mut().enumerate() {
                    *v = if i & 1 != 0 { i16::MIN } else { i16::MAX };
                }
            } else if bp == bp_ramp(ncoef) {
                for (i, v) in blk.iter_mut().enumerate() {
                    *v = (i as i32 * 257) as i16;
                }
            } else if bp == bp_lcg1(ncoef) {
                fill_i16(blk, 0x1234_5678);
            } else if bp == bp_dcmax(ncoef) {
                blk.fill(0);
                blk[0] = i16::MAX;
            } else if bp == bp_dcmin(ncoef) {
                blk.fill(0);
                blk[0] = i16::MIN;
            } else if bp == bp_alt1(ncoef) {
                for (i, v) in blk.iter_mut().enumerate() {
                    *v = if i & 1 != 0 { -1 } else { 1 };
                }
            } else if bp == bp_lcg2(ncoef) {
                fill_i16(blk, 0xDEAD_BEEF);
            } else {
                panic!("bad bp {bp}");
            }
        }
    }
}

/// Stride candidates {1,2,3,n-1,n,n+1,2n,2n+1,64,65}, dedup, order kept
/// (mirrors the C harness's `make_strides`).
fn make_strides(n: usize) -> Vec<usize> {
    let cand = [1usize, 2, 3, n - 1, n, n + 1, 2 * n, 2 * n + 1, 64, 65];
    let mut out = Vec::new();
    for &c in &cand {
        if c < 1 {
            continue;
        }
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// The 12 representative patterns of phase B (mirrors `bset_of`).
fn bset(ncoef: usize) -> [usize; 12] {
    [
        0,
        1,
        2,
        3,
        3 + ncoef - 1,
        bp_checker(ncoef),
        bp_ramp(ncoef),
        bp_lcg1(ncoef),
        bp_dcmax(ncoef),
        bp_dcmin(ncoef),
        bp_alt1(ncoef),
        bp_lcg2(ncoef),
    ]
}

fn make_dst(dst: &mut [u8], pf: usize) {
    match pf {
        0 => dst.fill(0x00),
        1 => dst.fill(0xFF),
        2 => dst.fill(0xA5),
        3 => fill_u8(dst, 0x9ABC_DEF0),
        4 => {
            for (i, b) in dst.iter_mut().enumerate() {
                *b = (i * 37 + 11) as u8;
            }
        }
        _ => panic!("bad pf {pf}"),
    }
}

/// Mirror of the C harness's `run_one`: build the inputs, call the Rust
/// kernel, print one digest (or raw) line in the C printf format.
#[allow(clippy::too_many_arguments)]
fn run_one(
    out: &mut String,
    seq: &mut usize,
    n: usize,
    name: &str,
    stride: usize,
    bp: usize,
    pf: usize,
    has_dc: bool,
    dc: i32,
    raw: bool,
) {
    let ncoef = n * n;
    let mut block = [0i16; MAX_COEF];
    if has_dc {
        block[..ncoef].fill(0);
        block[0] = dc as i16;
    } else {
        make_block(&mut block[..ncoef], ncoef, bp);
    }
    let block_in = block[..ncoef].to_vec();
    let mut dst = [0u8; DST_SIZE];
    make_dst(&mut dst, pf);
    let dst_in = dst;

    match n {
        4 => ff_rv60_idct4x4_add(&block[..ncoef], &mut dst, stride as isize),
        8 => ff_rv60_idct8x8_add(&block[..ncoef], &mut dst, stride as isize),
        16 => ff_rv60_idct16x16_add(&block[..ncoef], &mut dst, stride as isize),
        _ => unreachable!(),
    }

    if raw {
        let hb = hex(&i16_bytes(&block_in));
        let hd = hex(&dst_in);
        let ho = hex(&dst);
        if has_dc {
            writeln!(
                out,
                "raw {name} s={stride} dc={dc} pf={pf} blk={hb} dst_in={hd} dst_out={ho}"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "raw {name} s={stride} bp={bp} pf={pf} blk={hb} dst_in={hd} dst_out={ho}"
            )
            .unwrap();
        }
    } else {
        let blk = fnv1a(&i16_bytes(&block_in));
        let din = fnv1a(&dst_in);
        let fnv = fnv1a(&dst);
        if has_dc {
            writeln!(
                out,
                "{name} {seq} s={stride} dc={dc} pf={pf} blk={blk:016x} din={din:016x} fnv={fnv:016x}"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "{name} {seq} s={stride} bp={bp} pf={pf} blk={blk:016x} din={din:016x} fnv={fnv:016x}"
            )
            .unwrap();
        }
        *seq += 1;
    }
}

/// Mirror of the C harness's `run_all` (same case order).
fn run_all() -> String {
    let mut out = String::new();
    let mut seq = 0usize;
    for &(n, name) in &KINDS {
        let ncoef = n * n;
        let npat = ncoef + 10;
        let strides = make_strides(n);
        let bs = bset(ncoef);

        // phase A: natural stride, every pattern x every fill
        for bp in 0..npat {
            for pf in 0..5 {
                run_one(&mut out, &mut seq, n, name, n, bp, pf, false, 0, false);
            }
        }
        // phase B: every stride x representative patterns, fill = lcg
        for &s in &strides {
            for &b in &bs {
                run_one(&mut out, &mut seq, n, name, s, b, 3, false, 0, false);
            }
        }
        // phase C: wide stride, lcg block, every fill
        for pf in 0..5 {
            run_one(
                &mut out,
                &mut seq,
                n,
                name,
                2 * n + 1,
                bp_lcg1(ncoef),
                pf,
                false,
                0,
                false,
            );
        }
        // phase D: DC sweep, stride n+1, fill 0xA5
        for &dc in &[0i32, 1, -1, 32767, -32768, 1000, -1000, 16384] {
            run_one(&mut out, &mut seq, n, name, n + 1, 0, 2, true, dc, false);
        }
    }
    out
}

/// The 2217-case digest transcript must match the C harness byte for byte.
#[test]
fn rv60dsp_matches_c_oracle() {
    let got = run_all();
    let want: Vec<&str> = TRANSCRIPT.lines().collect();
    let got_lines: Vec<&str> = got.lines().collect();
    assert_eq!(want.len(), got_lines.len(), "transcript line count");
    for (i, (w, g)) in want.iter().zip(got_lines.iter()).enumerate() {
        assert_eq!(w, g, "transcript mismatch at line {i}");
    }
    assert_eq!(got_lines.len(), 2217, "case count");
    assert_eq!(
        got_lines
            .iter()
            .filter(|l| l.starts_with("idct4x4 "))
            .count(),
        251,
        "idct4x4 case count"
    );
    assert_eq!(
        got_lines
            .iter()
            .filter(|l| l.starts_with("idct8x8 "))
            .count(),
        503,
        "idct8x8 case count"
    );
    assert_eq!(
        got_lines
            .iter()
            .filter(|l| l.starts_with("idct16x16 "))
            .count(),
        1463,
        "idct16x16 case count"
    );
}

/// The 9 raw fixtures must match byte for byte (and the LCG mirror must
/// reproduce the embedded inputs).
#[test]
fn rv60dsp_raw_fixtures() {
    let mut checked = 0;
    for line in RAW_FIXTURES.lines().filter(|l| !l.trim().is_empty()) {
        let mut it = line.split(' ');
        assert_eq!(it.next(), Some("raw"));
        let kind = it.next().expect("raw kind");
        let n = match kind {
            "idct4x4" => 4,
            "idct8x8" => 8,
            "idct16x16" => 16,
            other => panic!("unknown raw kind {other}"),
        };
        let ncoef = n * n;
        let mut m = HashMap::new();
        for tok in it {
            let (k, v) = tok.split_once('=').expect("key=value");
            m.insert(k, v);
        }
        let stride: usize = m["s"].parse().unwrap();
        let pf: usize = m["pf"].parse().unwrap();
        let blk_bytes = unhex(m["blk"]);
        let dst_in = unhex(m["dst_in"]);
        let dst_want = unhex(m["dst_out"]);
        assert_eq!(blk_bytes.len(), ncoef * 2, "blk size");
        assert_eq!(dst_in.len(), DST_SIZE, "dst_in size");
        assert_eq!(dst_want.len(), DST_SIZE, "dst_out size");

        let mut block = [0i16; MAX_COEF];
        for (i, v) in block[..ncoef].iter_mut().enumerate() {
            *v = i16::from_le_bytes([blk_bytes[2 * i], blk_bytes[2 * i + 1]]);
        }
        // Cross-check the mirror against the embedded inputs.
        if let Some(dcs) = m.get("dc") {
            let dc: i32 = dcs.parse().unwrap();
            let mut want_blk = [0i16; MAX_COEF];
            want_blk[0] = dc as i16;
            assert_eq!(
                &block[..ncoef],
                &want_blk[..ncoef],
                "dc block mismatch"
            );
        } else {
            let bp: usize = m["bp"].parse().unwrap();
            let mut want_blk = [0i16; MAX_COEF];
            make_block(&mut want_blk[..ncoef], ncoef, bp);
            assert_eq!(
                &block[..ncoef],
                &want_blk[..ncoef],
                "block pattern/LCG mismatch"
            );
        }
        let mut want_dst = [0u8; DST_SIZE];
        make_dst(&mut want_dst, pf);
        assert_eq!(dst_in.as_slice(), &want_dst[..], "dst LCG mismatch");

        let mut dst: [u8; DST_SIZE] = dst_in.try_into().unwrap();
        let block_slice = &block[..ncoef];
        match n {
            4 => ff_rv60_idct4x4_add(block_slice, &mut dst, stride as isize),
            8 => ff_rv60_idct8x8_add(block_slice, &mut dst, stride as isize),
            16 => ff_rv60_idct16x16_add(block_slice, &mut dst, stride as isize),
            _ => unreachable!(),
        }
        assert_eq!(dst.as_slice(), dst_want.as_slice(), "output mismatch");
        // The block is `const` in C: the kernel must not modify it.
        for (i, v) in block[..ncoef].iter().enumerate() {
            assert_eq!(
                *v,
                i16::from_le_bytes([blk_bytes[2 * i], blk_bytes[2 * i + 1]]),
                "block modified at {i}"
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 9, "expected 9 raw fixtures");
}

/// Edge cases: negative strides / short slices panic (C would be UB),
/// overlapping rows (stride < n) are sequential, block is never modified.
#[test]
fn rv60dsp_edge_cases() {
    // Negative stride must panic.
    for &(n, name) in &KINDS {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = [0u8; DST_SIZE];
            let b = vec![0i16; n * n];
            match n {
                4 => ff_rv60_idct4x4_add(&b, &mut d, -16),
                8 => ff_rv60_idct8x8_add(&b, &mut d, -16),
                _ => ff_rv60_idct16x16_add(&b, &mut d, -16),
            }
        }));
        assert!(r.is_err(), "negative stride must panic for {name}");
    }

    // Short block must panic.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 64];
        let b = [0i16; 15];
        ff_rv60_idct4x4_add(&b, &mut d, 4);
    }));
    assert!(r.is_err(), "short idct4x4 block must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 128];
        let b = [0i16; 63];
        ff_rv60_idct8x8_add(&b, &mut d, 8);
    }));
    assert!(r.is_err(), "short idct8x8 block must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 256];
        let b = [0i16; 255];
        ff_rv60_idct16x16_add(&b, &mut d, 16);
    }));
    assert!(r.is_err(), "short idct16x16 block must panic");

    // Short dst must panic.
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 8];
        let b = [0i16; 16];
        ff_rv60_idct4x4_add(&b, &mut d, 4);
    }));
    assert!(r.is_err(), "short idct4x4 dst must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 16];
        let b = [0i16; 64];
        ff_rv60_idct8x8_add(&b, &mut d, 8);
    }));
    assert!(r.is_err(), "short idct8x8 dst must panic");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut d = [0u8; 32];
        let b = [0i16; 256];
        ff_rv60_idct16x16_add(&b, &mut d, 16);
    }));
    assert!(r.is_err(), "short idct16x16 dst must panic");

    // stride 1: the 4x4 block overlaps into 7 bytes; sequential
    // read-modify-write order matters and canaries stay untouched.
    let mut d = [0xA5u8; 16];
    let mut b = [0i16; 16];
    b[0] = 100;
    ff_rv60_idct4x4_add(&b, &mut d[4..12], 1);
    assert_eq!(&d[..4], &[0xA5u8; 4], "leading canary clobbered");
    assert_eq!(&d[12..], &[0xA5u8; 4], "trailing canary clobbered");
}

/// Run `<bin> -version` and return stdout (empty on failure).
fn version_output(bin: &Path) -> Option<String> {
    Command::new(bin)
        .arg("-version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
}

/// True when a `-version` transcript belongs to the workspace's own CLI
/// rather than a real FFmpeg build.
fn is_rustmpeg(version: &str) -> bool {
    version.to_ascii_lowercase().contains("rustmpeg")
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
        if let Some(v) = version_output(&cand) {
            if !is_rustmpeg(&v) {
                return Some((cand, v));
            }
        }
    }
    None
}

/// Real-FFmpeg oracle validation (see module docs for why a differential
/// comparison of the Rust port against the CLI is not possible here).
#[test]
fn system_ffmpeg_91_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {version}");
    if !version.contains("9.1") {
        eprintln!("oracle ffmpeg is not 9.1; skipping external oracle validation");
        return;
    }

    // The rv60 decoder is the only consumer of these kernels.
    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    assert!(
        decoders
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some("rv60")),
        "rv60 decoder missing from oracle ffmpeg:\n{decoders}"
    );

    // `-cpuflags 0` forces the C paths; the flag must be accepted.
    let c = Command::new(&ffmpeg)
        .args(["-hide_banner", "-cpuflags", "0", "-decoders"])
        .output()
        .expect("ffmpeg -cpuflags 0 -decoders");
    assert!(
        c.status.success(),
        "ffmpeg -cpuflags 0 failed: {}",
        String::from_utf8_lossy(&c.stderr)
    );

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        if !pv.contains("9.1") {
            eprintln!("oracle ffprobe is not 9.1");
        }
    }
}
