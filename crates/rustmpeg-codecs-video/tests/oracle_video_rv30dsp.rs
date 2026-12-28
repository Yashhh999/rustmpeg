//! Oracle tests for `libavcodec/rv30dsp.c` (FFmpeg release/9.1) — the
//! RV30 third-pel motion-compensation DSP (lowpass filters, `mc*` kernels,
//! `ff_rv30dsp_init`), ported to [`rustmpeg_codecs_video::rv30dsp`].
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).** The fixtures were produced by
//!    compiling the *verbatim* release/9.1 `libavcodec/rv30dsp.c` into a
//!    standalone C harness with `gcc -O2 -fwrapv`. Only the surrounding
//!    FFmpeg infrastructure is stubbed: `libavutil/attributes.h`
//!    (`av_cold`/`av_always_inline` empty, `av_assert2` a no-op),
//!    `mathops.h`/`qpeldsp.h`/`h264chroma.h`/`h264qpel.h`/`rv34dsp.h`
//!    (exact upstream typedefs/structs), the real `ff_crop_tab`
//!    (mathtables.c layout, statically initialized), no-op IDCT stubs for
//!    `ff_rv34dsp_init`, and the verbatim `h264chroma_template.c`
//!    (`BIT_DEPTH == 8`) chroma MC + `pel_template.c` `mc00` kernels for
//!    `ff_h264chroma_init`/`ff_h264qpel_init`.
//!
//!    The harness was **cross-validated against the real FFmpeg 9.1
//!    static build** (`/home/vscode/ffmpeg9-inst`, configured
//!    `--disable-asm`, so its C reference paths are exactly these
//!    kernels): a second harness `#include`s the same verbatim
//!    `rv30dsp.c` from the 9.1 source tree and links the real
//!    `libavcodec.a`/`libavutil.a` for `ff_crop_tab`,
//!    `ff_rv34dsp_init`, `ff_h264chroma_init` and `ff_h264qpel_init`.
//!    Both harnesses produce **byte-identical** transcripts (324 digest
//!    lines + 10 raw fixtures), so the embedded fixtures are validated
//!    against the actual 9.1 build, not just the stubbed one.
//!
//!    The harness runs 324 deterministic cases:
//!    * 96 `lp` — the 24 lowpass kernels (put/avg x {8,16} x
//!      {h,v,hv,hhv,hvv,hhvv}) x 2 strides, the 1-D ones with the
//!      coefficient sets (12,6)/(6,12)/(20,20)/(32,32);
//!    * 64 `mc` — the 32 `RV30_MC` kernels (put/avg x {8,16} x 8 modes)
//!      x 2 strides;
//!    * 128 `ch` — the chroma tabs through `ff_rv30dsp_init`
//!      (put/avg x {8,4-wide} x h in {8,16} x 8 (x,y) pairs covering the
//!      `D == 0` 1-D shortcut x 2 strides);
//!    * 36 `ctx` — every pixel-table slot `ff_rv30dsp_init` assigns
//!      (put/avg x {16,8} x modes {0,1,2,4,5,6,8,9,10}).
//!
//!    Each digest line is `<kind> <seq> <params...> fnv=<FNV-1a 64 of the
//!    whole 4096-byte dst>`; hashing the whole destination buffer
//!    (sentinel fill included) catches stray writes. 10 raw fixtures
//!    carry the full 1024-byte `src` and `dst` buffers as hex and are
//!    compared byte for byte (the `src` fill is cross-checked against the
//!    harness's LCG).
//!
//! # Real ffmpeg / ffprobe
//!
//! [`system_ffmpeg_oracle`] walks `PATH` (honouring `ORACLE_FFMPEG` and
//! the known 9.1 static-build location), skips any binary whose
//! `-version` mentions `rustmpeg` (the workspace's own CLI can shadow the
//! system one), and checks that the `rv30` decoder is present — the only
//! consumer of these kernels. A functional RV30 decode is not possible
//! (FFmpeg ships no RV30 encoder and no sample is checked in), and the
//! CLI exposes no surface that calls the DSP kernels directly, so the
//! bit-exactness oracle is the C harness above. Note the 9.1 static
//! build reports a git-hash version string (`ffmpeg version 08fe207`),
//! not `9.1`, so the smoke test does not gate on the version text.
//!
//! # Regenerating
//!
//! ```text
//! gcc -O2 -fwrapv -I stub -o harness harness.c        # stubbed infrastructure
//! gcc -O2 -fwrapv -I <ffmpeg9> -I <ffmpeg9>/libavcodec \
//!     -I <ffmpeg9>/libavutil -o harness_real harness_real.c \
//!     <ffmpeg9-inst>/lib/libavcodec.a <ffmpeg9-inst>/lib/libavutil.a -lm -lpthread
//! ./harness       > transcript.txt    # 324 digest lines
//! ./harness raw   > raw.txt           # 10 raw lines
//! diff transcript.txt <(./harness_real)      # must be byte-identical
//! ```
//! then paste the two files into the constants below.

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
use std::path::{Path, PathBuf};
use std::process::Command;

// The swarm task template names this crate `rustmpeg_rustmpeg_codecs_video`
// (it concatenates a `rustmpeg_` prefix onto the crate name
// `rustmpeg-codecs-video`).  Alias the real package so the FULL paths
// below resolve exactly as the template spells them; the actual package
// is `rustmpeg-codecs-video` (crate `rustmpeg_codecs_video`).
use rustmpeg_codecs_video as rustmpeg_rustmpeg_codecs_video;
use rustmpeg_rustmpeg_codecs_video::rv30dsp::Rv30DspContext;

/// Source buffer size of the digest oracle (matches `SRC_SIZE` in the C
/// harness).
const SRC_SIZE: usize = 4096;
/// Destination buffer size of the digest oracle (matches `DST_SIZE`).
const DST_SIZE: usize = 4096;
/// Small-buffer size of the raw byte fixtures (matches `RAW_SIZE`).
const RAW_SIZE: usize = 1024;

/// The 324-case digest transcript (see module docs).
const TRANSCRIPT: &str = r#"
lp 0 op=0 size=8 dir=0 c1=12 c2=6 stride=8 src_off=18 seed=1000 fnv=d6d05444090508c8
lp 1 op=0 size=8 dir=0 c1=12 c2=6 stride=17 src_off=36 seed=1001 fnv=20b08c21f09d3837
lp 2 op=0 size=8 dir=0 c1=6 c2=12 stride=8 src_off=18 seed=1002 fnv=37b5146b5d5e3b38
lp 3 op=0 size=8 dir=0 c1=6 c2=12 stride=17 src_off=36 seed=1003 fnv=d248b64daf712b6e
lp 4 op=0 size=8 dir=0 c1=20 c2=20 stride=8 src_off=18 seed=1004 fnv=5b59d62290e4c71d
lp 5 op=0 size=8 dir=0 c1=20 c2=20 stride=17 src_off=36 seed=1005 fnv=c7952866a0a7c492
lp 6 op=0 size=8 dir=0 c1=32 c2=32 stride=8 src_off=18 seed=1006 fnv=97933dc4b69e91bd
lp 7 op=0 size=8 dir=0 c1=32 c2=32 stride=17 src_off=36 seed=1007 fnv=7201967d5ac36c12
lp 8 op=0 size=8 dir=1 c1=12 c2=6 stride=8 src_off=18 seed=1008 fnv=d87d805cf1debd9a
lp 9 op=0 size=8 dir=1 c1=12 c2=6 stride=17 src_off=36 seed=1009 fnv=ff7fc08b6353d1fd
lp 10 op=0 size=8 dir=1 c1=6 c2=12 stride=8 src_off=18 seed=1010 fnv=890d689a3ea559a8
lp 11 op=0 size=8 dir=1 c1=6 c2=12 stride=17 src_off=36 seed=1011 fnv=ea27bae05142a74e
lp 12 op=0 size=8 dir=1 c1=20 c2=20 stride=8 src_off=18 seed=1012 fnv=86e19529df5880f9
lp 13 op=0 size=8 dir=1 c1=20 c2=20 stride=17 src_off=36 seed=1013 fnv=3fae3cb865de497d
lp 14 op=0 size=8 dir=1 c1=32 c2=32 stride=8 src_off=18 seed=1014 fnv=0471fba6c8818bf8
lp 15 op=0 size=8 dir=1 c1=32 c2=32 stride=17 src_off=36 seed=1015 fnv=17bfb62344ddf217
lp 16 op=0 size=8 dir=2 c1=12 c2=6 stride=8 src_off=18 seed=1016 fnv=367a6516030f19ee
lp 17 op=0 size=8 dir=2 c1=12 c2=6 stride=17 src_off=36 seed=1017 fnv=63575a9fa1fe4fe6
lp 18 op=0 size=8 dir=3 c1=12 c2=6 stride=8 src_off=18 seed=1018 fnv=58e093ac9cfe89c4
lp 19 op=0 size=8 dir=3 c1=12 c2=6 stride=17 src_off=36 seed=1019 fnv=cb9da2b35c50242a
lp 20 op=0 size=8 dir=4 c1=12 c2=6 stride=8 src_off=18 seed=1020 fnv=efef2966d6721f6b
lp 21 op=0 size=8 dir=4 c1=12 c2=6 stride=17 src_off=36 seed=1021 fnv=3af694e510992dfb
lp 22 op=0 size=8 dir=5 c1=12 c2=6 stride=8 src_off=18 seed=1022 fnv=cc32284d497be4ad
lp 23 op=0 size=8 dir=5 c1=12 c2=6 stride=17 src_off=36 seed=1023 fnv=368825a80328e801
lp 24 op=0 size=16 dir=0 c1=12 c2=6 stride=16 src_off=34 seed=1024 fnv=292d3af71a5c574d
lp 25 op=0 size=16 dir=0 c1=12 c2=6 stride=33 src_off=68 seed=1025 fnv=db053c85ff482547
lp 26 op=0 size=16 dir=0 c1=6 c2=12 stride=16 src_off=34 seed=1026 fnv=6e62bc3129991b6e
lp 27 op=0 size=16 dir=0 c1=6 c2=12 stride=33 src_off=68 seed=1027 fnv=2c5df6e276c0104a
lp 28 op=0 size=16 dir=0 c1=20 c2=20 stride=16 src_off=34 seed=1028 fnv=3d4381e414f95c05
lp 29 op=0 size=16 dir=0 c1=20 c2=20 stride=33 src_off=68 seed=1029 fnv=7d5abc4bbbccd6b4
lp 30 op=0 size=16 dir=0 c1=32 c2=32 stride=16 src_off=34 seed=1030 fnv=6b43e6a976ad57de
lp 31 op=0 size=16 dir=0 c1=32 c2=32 stride=33 src_off=68 seed=1031 fnv=7b3f1aac24a2a40e
lp 32 op=0 size=16 dir=1 c1=12 c2=6 stride=16 src_off=34 seed=1032 fnv=8afc4a18627a539e
lp 33 op=0 size=16 dir=1 c1=12 c2=6 stride=33 src_off=68 seed=1033 fnv=731c0efabe380cbb
lp 34 op=0 size=16 dir=1 c1=6 c2=12 stride=16 src_off=34 seed=1034 fnv=d767c7eb65d8d836
lp 35 op=0 size=16 dir=1 c1=6 c2=12 stride=33 src_off=68 seed=1035 fnv=04545c81806d3cb4
lp 36 op=0 size=16 dir=1 c1=20 c2=20 stride=16 src_off=34 seed=1036 fnv=79a8bc90cf8119db
lp 37 op=0 size=16 dir=1 c1=20 c2=20 stride=33 src_off=68 seed=1037 fnv=50967314edb6ac9f
lp 38 op=0 size=16 dir=1 c1=32 c2=32 stride=16 src_off=34 seed=1038 fnv=f1fabd1a6a798f5c
lp 39 op=0 size=16 dir=1 c1=32 c2=32 stride=33 src_off=68 seed=1039 fnv=13bff035d398498a
lp 40 op=0 size=16 dir=2 c1=12 c2=6 stride=16 src_off=34 seed=1040 fnv=32b8d6238558a5a3
lp 41 op=0 size=16 dir=2 c1=12 c2=6 stride=33 src_off=68 seed=1041 fnv=86b6ad430930d8a5
lp 42 op=0 size=16 dir=3 c1=12 c2=6 stride=16 src_off=34 seed=1042 fnv=2e0d1097d0cea910
lp 43 op=0 size=16 dir=3 c1=12 c2=6 stride=33 src_off=68 seed=1043 fnv=8b7a9f8192554c20
lp 44 op=0 size=16 dir=4 c1=12 c2=6 stride=16 src_off=34 seed=1044 fnv=81dbf86b226602ec
lp 45 op=0 size=16 dir=4 c1=12 c2=6 stride=33 src_off=68 seed=1045 fnv=e005f27b374ea140
lp 46 op=0 size=16 dir=5 c1=12 c2=6 stride=16 src_off=34 seed=1046 fnv=98df31c3db4b0a19
lp 47 op=0 size=16 dir=5 c1=12 c2=6 stride=33 src_off=68 seed=1047 fnv=9fa9ac23acc72f03
lp 48 op=1 size=8 dir=0 c1=12 c2=6 stride=8 src_off=18 seed=1048 fnv=09a584d96e419589
lp 49 op=1 size=8 dir=0 c1=12 c2=6 stride=17 src_off=36 seed=1049 fnv=759c7eb0f2f17c3f
lp 50 op=1 size=8 dir=0 c1=6 c2=12 stride=8 src_off=18 seed=1050 fnv=ea7698ca68c64059
lp 51 op=1 size=8 dir=0 c1=6 c2=12 stride=17 src_off=36 seed=1051 fnv=1e73bd9d060d46cd
lp 52 op=1 size=8 dir=0 c1=20 c2=20 stride=8 src_off=18 seed=1052 fnv=ca8782a2170027f7
lp 53 op=1 size=8 dir=0 c1=20 c2=20 stride=17 src_off=36 seed=1053 fnv=61d3065115258f88
lp 54 op=1 size=8 dir=0 c1=32 c2=32 stride=8 src_off=18 seed=1054 fnv=cba87f95a0bce259
lp 55 op=1 size=8 dir=0 c1=32 c2=32 stride=17 src_off=36 seed=1055 fnv=f249b8e919b1a37b
lp 56 op=1 size=8 dir=1 c1=12 c2=6 stride=8 src_off=18 seed=1056 fnv=81d91259c008a5ba
lp 57 op=1 size=8 dir=1 c1=12 c2=6 stride=17 src_off=36 seed=1057 fnv=b63901d292ff4cf1
lp 58 op=1 size=8 dir=1 c1=6 c2=12 stride=8 src_off=18 seed=1058 fnv=e8a4a4961fbde048
lp 59 op=1 size=8 dir=1 c1=6 c2=12 stride=17 src_off=36 seed=1059 fnv=5c6e5bc0f1be378b
lp 60 op=1 size=8 dir=1 c1=20 c2=20 stride=8 src_off=18 seed=1060 fnv=523e6673ffc3591c
lp 61 op=1 size=8 dir=1 c1=20 c2=20 stride=17 src_off=36 seed=1061 fnv=8f34579a91e9487c
lp 62 op=1 size=8 dir=1 c1=32 c2=32 stride=8 src_off=18 seed=1062 fnv=bc1fc34d32482f29
lp 63 op=1 size=8 dir=1 c1=32 c2=32 stride=17 src_off=36 seed=1063 fnv=e287ee37be3431b2
lp 64 op=1 size=8 dir=2 c1=12 c2=6 stride=8 src_off=18 seed=1064 fnv=51731881e8624bb8
lp 65 op=1 size=8 dir=2 c1=12 c2=6 stride=17 src_off=36 seed=1065 fnv=0a1fbb79fe6b492c
lp 66 op=1 size=8 dir=3 c1=12 c2=6 stride=8 src_off=18 seed=1066 fnv=874be43bdbb41a2b
lp 67 op=1 size=8 dir=3 c1=12 c2=6 stride=17 src_off=36 seed=1067 fnv=dcfe3fe8e655efea
lp 68 op=1 size=8 dir=4 c1=12 c2=6 stride=8 src_off=18 seed=1068 fnv=22a6fd45c32d9e0b
lp 69 op=1 size=8 dir=4 c1=12 c2=6 stride=17 src_off=36 seed=1069 fnv=1126a91525cca93d
lp 70 op=1 size=8 dir=5 c1=12 c2=6 stride=8 src_off=18 seed=1070 fnv=e89b57628992b73a
lp 71 op=1 size=8 dir=5 c1=12 c2=6 stride=17 src_off=36 seed=1071 fnv=73b6d91fcd35d65f
lp 72 op=1 size=16 dir=0 c1=12 c2=6 stride=16 src_off=34 seed=1072 fnv=cdc463573c1eb514
lp 73 op=1 size=16 dir=0 c1=12 c2=6 stride=33 src_off=68 seed=1073 fnv=322285dbb8c16eb7
lp 74 op=1 size=16 dir=0 c1=6 c2=12 stride=16 src_off=34 seed=1074 fnv=5ab78c8fbac5379e
lp 75 op=1 size=16 dir=0 c1=6 c2=12 stride=33 src_off=68 seed=1075 fnv=df079b4fd969524c
lp 76 op=1 size=16 dir=0 c1=20 c2=20 stride=16 src_off=34 seed=1076 fnv=9443a815cb2f95b4
lp 77 op=1 size=16 dir=0 c1=20 c2=20 stride=33 src_off=68 seed=1077 fnv=76f41f870bd50ae3
lp 78 op=1 size=16 dir=0 c1=32 c2=32 stride=16 src_off=34 seed=1078 fnv=654be2e988623c6b
lp 79 op=1 size=16 dir=0 c1=32 c2=32 stride=33 src_off=68 seed=1079 fnv=e97dd6a00e99918f
lp 80 op=1 size=16 dir=1 c1=12 c2=6 stride=16 src_off=34 seed=1080 fnv=685c5ec25358a509
lp 81 op=1 size=16 dir=1 c1=12 c2=6 stride=33 src_off=68 seed=1081 fnv=eba9a54707281df1
lp 82 op=1 size=16 dir=1 c1=6 c2=12 stride=16 src_off=34 seed=1082 fnv=f8aa7d1976e5b0fc
lp 83 op=1 size=16 dir=1 c1=6 c2=12 stride=33 src_off=68 seed=1083 fnv=5fa4c9a213812374
lp 84 op=1 size=16 dir=1 c1=20 c2=20 stride=16 src_off=34 seed=1084 fnv=47e1ad7e31047b24
lp 85 op=1 size=16 dir=1 c1=20 c2=20 stride=33 src_off=68 seed=1085 fnv=7d698a151d1c704d
lp 86 op=1 size=16 dir=1 c1=32 c2=32 stride=16 src_off=34 seed=1086 fnv=fd544e8148e0c5e2
lp 87 op=1 size=16 dir=1 c1=32 c2=32 stride=33 src_off=68 seed=1087 fnv=8aba6389e8d4d77e
lp 88 op=1 size=16 dir=2 c1=12 c2=6 stride=16 src_off=34 seed=1088 fnv=79563bbb65be1a29
lp 89 op=1 size=16 dir=2 c1=12 c2=6 stride=33 src_off=68 seed=1089 fnv=5cf7f54dff5fd55b
lp 90 op=1 size=16 dir=3 c1=12 c2=6 stride=16 src_off=34 seed=1090 fnv=54f048ce3f49d46e
lp 91 op=1 size=16 dir=3 c1=12 c2=6 stride=33 src_off=68 seed=1091 fnv=4f94d0978cebac1c
lp 92 op=1 size=16 dir=4 c1=12 c2=6 stride=16 src_off=34 seed=1092 fnv=97d0be7437db8ca3
lp 93 op=1 size=16 dir=4 c1=12 c2=6 stride=33 src_off=68 seed=1093 fnv=08849c11778215ac
lp 94 op=1 size=16 dir=5 c1=12 c2=6 stride=16 src_off=34 seed=1094 fnv=7c77bd9bb4d05d8a
lp 95 op=1 size=16 dir=5 c1=12 c2=6 stride=33 src_off=68 seed=1095 fnv=c632ec9609c5bb10
mc 0 op=0 size=8 mode=10 stride=8 src_off=18 seed=2000 fnv=5d7f30d3dad85666
mc 1 op=0 size=8 mode=10 stride=17 src_off=36 seed=2001 fnv=6592cdd340b5f82f
mc 2 op=0 size=8 mode=20 stride=8 src_off=18 seed=2002 fnv=2f475271fa163465
mc 3 op=0 size=8 mode=20 stride=17 src_off=36 seed=2003 fnv=8f1716ff132eac53
mc 4 op=0 size=8 mode=1 stride=8 src_off=18 seed=2004 fnv=7483d169f61f4d9a
mc 5 op=0 size=8 mode=1 stride=17 src_off=36 seed=2005 fnv=d9ce0e07c6f6476e
mc 6 op=0 size=8 mode=2 stride=8 src_off=18 seed=2006 fnv=bcba237d59e32922
mc 7 op=0 size=8 mode=2 stride=17 src_off=36 seed=2007 fnv=560fc56575f17899
mc 8 op=0 size=8 mode=11 stride=8 src_off=18 seed=2008 fnv=5ed598bd2f8969be
mc 9 op=0 size=8 mode=11 stride=17 src_off=36 seed=2009 fnv=96a7755e9508d3b5
mc 10 op=0 size=8 mode=12 stride=8 src_off=18 seed=2010 fnv=baf3553a89eb904f
mc 11 op=0 size=8 mode=12 stride=17 src_off=36 seed=2011 fnv=8fd430c1c1c821f2
mc 12 op=0 size=8 mode=21 stride=8 src_off=18 seed=2012 fnv=7513c42b064e4d73
mc 13 op=0 size=8 mode=21 stride=17 src_off=36 seed=2013 fnv=aa4bc1516ac1c15b
mc 14 op=0 size=8 mode=22 stride=8 src_off=18 seed=2014 fnv=626de5a27042d7c8
mc 15 op=0 size=8 mode=22 stride=17 src_off=36 seed=2015 fnv=d6d45f82181da337
mc 16 op=0 size=16 mode=10 stride=16 src_off=34 seed=2016 fnv=d610f8901e993f1e
mc 17 op=0 size=16 mode=10 stride=33 src_off=68 seed=2017 fnv=e33139baeb394a9a
mc 18 op=0 size=16 mode=20 stride=16 src_off=34 seed=2018 fnv=07bb713b81c5452b
mc 19 op=0 size=16 mode=20 stride=33 src_off=68 seed=2019 fnv=83a6df330eeeddfc
mc 20 op=0 size=16 mode=1 stride=16 src_off=34 seed=2020 fnv=4b9d5db95ca14576
mc 21 op=0 size=16 mode=1 stride=33 src_off=68 seed=2021 fnv=7efee5c4e41e1290
mc 22 op=0 size=16 mode=2 stride=16 src_off=34 seed=2022 fnv=f05364cc1095efa3
mc 23 op=0 size=16 mode=2 stride=33 src_off=68 seed=2023 fnv=41f5924c6fe76c68
mc 24 op=0 size=16 mode=11 stride=16 src_off=34 seed=2024 fnv=01661122ce1a825d
mc 25 op=0 size=16 mode=11 stride=33 src_off=68 seed=2025 fnv=56d73d25fb63b546
mc 26 op=0 size=16 mode=12 stride=16 src_off=34 seed=2026 fnv=bba2a5d6011a4440
mc 27 op=0 size=16 mode=12 stride=33 src_off=68 seed=2027 fnv=8565b0b7c6c786be
mc 28 op=0 size=16 mode=21 stride=16 src_off=34 seed=2028 fnv=ec273cb824b9b8d1
mc 29 op=0 size=16 mode=21 stride=33 src_off=68 seed=2029 fnv=41c911293113bad1
mc 30 op=0 size=16 mode=22 stride=16 src_off=34 seed=2030 fnv=4c32989f3ee32594
mc 31 op=0 size=16 mode=22 stride=33 src_off=68 seed=2031 fnv=c5df829379e727cc
mc 32 op=1 size=8 mode=10 stride=8 src_off=18 seed=2032 fnv=4544dbf33ec91ffc
mc 33 op=1 size=8 mode=10 stride=17 src_off=36 seed=2033 fnv=9dfd6199f2564fa9
mc 34 op=1 size=8 mode=20 stride=8 src_off=18 seed=2034 fnv=582fba999f8fef60
mc 35 op=1 size=8 mode=20 stride=17 src_off=36 seed=2035 fnv=003ee447407f360b
mc 36 op=1 size=8 mode=1 stride=8 src_off=18 seed=2036 fnv=6e6b541e1df9328d
mc 37 op=1 size=8 mode=1 stride=17 src_off=36 seed=2037 fnv=2c8bbb55c4960ad4
mc 38 op=1 size=8 mode=2 stride=8 src_off=18 seed=2038 fnv=e32025cec6cf0650
mc 39 op=1 size=8 mode=2 stride=17 src_off=36 seed=2039 fnv=8419b8a4b5bf96fb
mc 40 op=1 size=8 mode=11 stride=8 src_off=18 seed=2040 fnv=af9dc3d8f696ed17
mc 41 op=1 size=8 mode=11 stride=17 src_off=36 seed=2041 fnv=4b6e25057f99ea37
mc 42 op=1 size=8 mode=12 stride=8 src_off=18 seed=2042 fnv=cb0e0f61a03360b1
mc 43 op=1 size=8 mode=12 stride=17 src_off=36 seed=2043 fnv=d2c6e2f128741c1e
mc 44 op=1 size=8 mode=21 stride=8 src_off=18 seed=2044 fnv=716580d77fc8df24
mc 45 op=1 size=8 mode=21 stride=17 src_off=36 seed=2045 fnv=6fc12e602c0e8599
mc 46 op=1 size=8 mode=22 stride=8 src_off=18 seed=2046 fnv=40a1c0cc09c5c84b
mc 47 op=1 size=8 mode=22 stride=17 src_off=36 seed=2047 fnv=232a92552bac4325
mc 48 op=1 size=16 mode=10 stride=16 src_off=34 seed=2048 fnv=c4f4b279e3bae2f7
mc 49 op=1 size=16 mode=10 stride=33 src_off=68 seed=2049 fnv=8fa54db549a72dc4
mc 50 op=1 size=16 mode=20 stride=16 src_off=34 seed=2050 fnv=79fe1ee97e060292
mc 51 op=1 size=16 mode=20 stride=33 src_off=68 seed=2051 fnv=02bb6725405feab6
mc 52 op=1 size=16 mode=1 stride=16 src_off=34 seed=2052 fnv=13fa8d350f9ab62f
mc 53 op=1 size=16 mode=1 stride=33 src_off=68 seed=2053 fnv=38d0dbf958c277f4
mc 54 op=1 size=16 mode=2 stride=16 src_off=34 seed=2054 fnv=c00ebaf25d93c5db
mc 55 op=1 size=16 mode=2 stride=33 src_off=68 seed=2055 fnv=50f6d18bdab1f09f
mc 56 op=1 size=16 mode=11 stride=16 src_off=34 seed=2056 fnv=92bef9c1f7296928
mc 57 op=1 size=16 mode=11 stride=33 src_off=68 seed=2057 fnv=8b69c43c7b22c327
mc 58 op=1 size=16 mode=12 stride=16 src_off=34 seed=2058 fnv=23fb50a43376a635
mc 59 op=1 size=16 mode=12 stride=33 src_off=68 seed=2059 fnv=5e2ae607a842f38b
mc 60 op=1 size=16 mode=21 stride=16 src_off=34 seed=2060 fnv=61dcbbcad0c7bee1
mc 61 op=1 size=16 mode=21 stride=33 src_off=68 seed=2061 fnv=675c65c44c2f3ac1
mc 62 op=1 size=16 mode=22 stride=16 src_off=34 seed=2062 fnv=ad4355c87c24184b
mc 63 op=1 size=16 mode=22 stride=33 src_off=68 seed=2063 fnv=c0110edb270b7c6c
ch 0 op=0 tab=0 h=8 x=0 y=0 stride=16 src_off=18 seed=3000 fnv=74fc309bb2ea2406
ch 1 op=0 tab=0 h=8 x=0 y=0 stride=17 src_off=19 seed=3001 fnv=2d72cd48eaddd846
ch 2 op=0 tab=0 h=8 x=1 y=0 stride=16 src_off=18 seed=3002 fnv=76de9aba3ccc9cc2
ch 3 op=0 tab=0 h=8 x=1 y=0 stride=17 src_off=19 seed=3003 fnv=35a56126b1e7aab5
ch 4 op=0 tab=0 h=8 x=0 y=1 stride=16 src_off=18 seed=3004 fnv=81c238a87ea82d3e
ch 5 op=0 tab=0 h=8 x=0 y=1 stride=17 src_off=19 seed=3005 fnv=f2721758cb189ae8
ch 6 op=0 tab=0 h=8 x=3 y=5 stride=16 src_off=18 seed=3006 fnv=55e7813800aebdcb
ch 7 op=0 tab=0 h=8 x=3 y=5 stride=17 src_off=19 seed=3007 fnv=5a3ce0d882ee2a8a
ch 8 op=0 tab=0 h=8 x=7 y=7 stride=16 src_off=18 seed=3008 fnv=f978b6e275b48e5b
ch 9 op=0 tab=0 h=8 x=7 y=7 stride=17 src_off=19 seed=3009 fnv=99661c06b6a59013
ch 10 op=0 tab=0 h=8 x=2 y=6 stride=16 src_off=18 seed=3010 fnv=a9d90bfd6185c829
ch 11 op=0 tab=0 h=8 x=2 y=6 stride=17 src_off=19 seed=3011 fnv=bbdd28f08ca34382
ch 12 op=0 tab=0 h=8 x=6 y=2 stride=16 src_off=18 seed=3012 fnv=37e102b6446951c3
ch 13 op=0 tab=0 h=8 x=6 y=2 stride=17 src_off=19 seed=3013 fnv=10cae979f7cc66d1
ch 14 op=0 tab=0 h=8 x=4 y=4 stride=16 src_off=18 seed=3014 fnv=f8660dd9602d5c42
ch 15 op=0 tab=0 h=8 x=4 y=4 stride=17 src_off=19 seed=3015 fnv=36c54b2232d414bd
ch 16 op=0 tab=0 h=16 x=0 y=0 stride=16 src_off=18 seed=3016 fnv=066ccdb7e568c2a1
ch 17 op=0 tab=0 h=16 x=0 y=0 stride=17 src_off=19 seed=3017 fnv=28e1665bec887997
ch 18 op=0 tab=0 h=16 x=1 y=0 stride=16 src_off=18 seed=3018 fnv=fe38ecbb0a8e4131
ch 19 op=0 tab=0 h=16 x=1 y=0 stride=17 src_off=19 seed=3019 fnv=c1894e5c7217e309
ch 20 op=0 tab=0 h=16 x=0 y=1 stride=16 src_off=18 seed=3020 fnv=ffe95cbde1e55aee
ch 21 op=0 tab=0 h=16 x=0 y=1 stride=17 src_off=19 seed=3021 fnv=1022455d6edf6fb7
ch 22 op=0 tab=0 h=16 x=3 y=5 stride=16 src_off=18 seed=3022 fnv=d1bfcd119feccb94
ch 23 op=0 tab=0 h=16 x=3 y=5 stride=17 src_off=19 seed=3023 fnv=393dba14ff314f33
ch 24 op=0 tab=0 h=16 x=7 y=7 stride=16 src_off=18 seed=3024 fnv=82e70bef5e785de6
ch 25 op=0 tab=0 h=16 x=7 y=7 stride=17 src_off=19 seed=3025 fnv=907c815ff89e108c
ch 26 op=0 tab=0 h=16 x=2 y=6 stride=16 src_off=18 seed=3026 fnv=0fd89614dd50facb
ch 27 op=0 tab=0 h=16 x=2 y=6 stride=17 src_off=19 seed=3027 fnv=b038557b73ba9a02
ch 28 op=0 tab=0 h=16 x=6 y=2 stride=16 src_off=18 seed=3028 fnv=6211e5d58afbe945
ch 29 op=0 tab=0 h=16 x=6 y=2 stride=17 src_off=19 seed=3029 fnv=1996e41fdd8d0e69
ch 30 op=0 tab=0 h=16 x=4 y=4 stride=16 src_off=18 seed=3030 fnv=afe8d0cabbdef06e
ch 31 op=0 tab=0 h=16 x=4 y=4 stride=17 src_off=19 seed=3031 fnv=14babde791719965
ch 32 op=0 tab=1 h=8 x=0 y=0 stride=8 src_off=10 seed=3032 fnv=c0bc11accd641659
ch 33 op=0 tab=1 h=8 x=0 y=0 stride=9 src_off=11 seed=3033 fnv=9d572d9d1f924560
ch 34 op=0 tab=1 h=8 x=1 y=0 stride=8 src_off=10 seed=3034 fnv=3eb246a9d38a6b62
ch 35 op=0 tab=1 h=8 x=1 y=0 stride=9 src_off=11 seed=3035 fnv=2d8e1016211503a6
ch 36 op=0 tab=1 h=8 x=0 y=1 stride=8 src_off=10 seed=3036 fnv=98599d44efd2788f
ch 37 op=0 tab=1 h=8 x=0 y=1 stride=9 src_off=11 seed=3037 fnv=24430545d1973318
ch 38 op=0 tab=1 h=8 x=3 y=5 stride=8 src_off=10 seed=3038 fnv=dd2c04e6bb8479dd
ch 39 op=0 tab=1 h=8 x=3 y=5 stride=9 src_off=11 seed=3039 fnv=0711b747dc56d6d5
ch 40 op=0 tab=1 h=8 x=7 y=7 stride=8 src_off=10 seed=3040 fnv=6b20958ef585bfbe
ch 41 op=0 tab=1 h=8 x=7 y=7 stride=9 src_off=11 seed=3041 fnv=05de565efd6918d2
ch 42 op=0 tab=1 h=8 x=2 y=6 stride=8 src_off=10 seed=3042 fnv=1d6c1b817f6365ff
ch 43 op=0 tab=1 h=8 x=2 y=6 stride=9 src_off=11 seed=3043 fnv=64f68533377cfc1d
ch 44 op=0 tab=1 h=8 x=6 y=2 stride=8 src_off=10 seed=3044 fnv=7a60db059c311b92
ch 45 op=0 tab=1 h=8 x=6 y=2 stride=9 src_off=11 seed=3045 fnv=77ddbf720cd34d4e
ch 46 op=0 tab=1 h=8 x=4 y=4 stride=8 src_off=10 seed=3046 fnv=cfb805a662330cad
ch 47 op=0 tab=1 h=8 x=4 y=4 stride=9 src_off=11 seed=3047 fnv=a3b65fb3a44d0325
ch 48 op=0 tab=1 h=16 x=0 y=0 stride=8 src_off=10 seed=3048 fnv=648bcf5dab486720
ch 49 op=0 tab=1 h=16 x=0 y=0 stride=9 src_off=11 seed=3049 fnv=ea607be20bc0c42e
ch 50 op=0 tab=1 h=16 x=1 y=0 stride=8 src_off=10 seed=3050 fnv=bb60ba98b2d240e8
ch 51 op=0 tab=1 h=16 x=1 y=0 stride=9 src_off=11 seed=3051 fnv=154aedeac1d71a60
ch 52 op=0 tab=1 h=16 x=0 y=1 stride=8 src_off=10 seed=3052 fnv=7e2868c34c8a3ceb
ch 53 op=0 tab=1 h=16 x=0 y=1 stride=9 src_off=11 seed=3053 fnv=5ab97a3463fd9258
ch 54 op=0 tab=1 h=16 x=3 y=5 stride=8 src_off=10 seed=3054 fnv=86ba5c59eeba6ffc
ch 55 op=0 tab=1 h=16 x=3 y=5 stride=9 src_off=11 seed=3055 fnv=8aeaa9e76de164c9
ch 56 op=0 tab=1 h=16 x=7 y=7 stride=8 src_off=10 seed=3056 fnv=4f40aafc6a1715fd
ch 57 op=0 tab=1 h=16 x=7 y=7 stride=9 src_off=11 seed=3057 fnv=e476e050c50191b5
ch 58 op=0 tab=1 h=16 x=2 y=6 stride=8 src_off=10 seed=3058 fnv=adeaf54d2697646f
ch 59 op=0 tab=1 h=16 x=2 y=6 stride=9 src_off=11 seed=3059 fnv=28b6f83165386100
ch 60 op=0 tab=1 h=16 x=6 y=2 stride=8 src_off=10 seed=3060 fnv=01c01f4904af0d2f
ch 61 op=0 tab=1 h=16 x=6 y=2 stride=9 src_off=11 seed=3061 fnv=9c3780cb1076a5c6
ch 62 op=0 tab=1 h=16 x=4 y=4 stride=8 src_off=10 seed=3062 fnv=3dd5321cbdfd0da6
ch 63 op=0 tab=1 h=16 x=4 y=4 stride=9 src_off=11 seed=3063 fnv=6df6f6ce083ea698
ch 64 op=1 tab=0 h=8 x=0 y=0 stride=16 src_off=18 seed=3064 fnv=ca4f1a21eb0dfd01
ch 65 op=1 tab=0 h=8 x=0 y=0 stride=17 src_off=19 seed=3065 fnv=5cb1a5d7999335f2
ch 66 op=1 tab=0 h=8 x=1 y=0 stride=16 src_off=18 seed=3066 fnv=c26413e7f82630eb
ch 67 op=1 tab=0 h=8 x=1 y=0 stride=17 src_off=19 seed=3067 fnv=f3acbcb96a4665e3
ch 68 op=1 tab=0 h=8 x=0 y=1 stride=16 src_off=18 seed=3068 fnv=58fb2681921b4bb8
ch 69 op=1 tab=0 h=8 x=0 y=1 stride=17 src_off=19 seed=3069 fnv=29db9a3c80ebb248
ch 70 op=1 tab=0 h=8 x=3 y=5 stride=16 src_off=18 seed=3070 fnv=03e086f0255edd56
ch 71 op=1 tab=0 h=8 x=3 y=5 stride=17 src_off=19 seed=3071 fnv=202cd5b41cb90718
ch 72 op=1 tab=0 h=8 x=7 y=7 stride=16 src_off=18 seed=3072 fnv=8b2c420d96c80b6b
ch 73 op=1 tab=0 h=8 x=7 y=7 stride=17 src_off=19 seed=3073 fnv=1f63f4d300e3d254
ch 74 op=1 tab=0 h=8 x=2 y=6 stride=16 src_off=18 seed=3074 fnv=cc3e24b8f18bd0bb
ch 75 op=1 tab=0 h=8 x=2 y=6 stride=17 src_off=19 seed=3075 fnv=5913667e2f5bfb99
ch 76 op=1 tab=0 h=8 x=6 y=2 stride=16 src_off=18 seed=3076 fnv=d2cef0319b2eba37
ch 77 op=1 tab=0 h=8 x=6 y=2 stride=17 src_off=19 seed=3077 fnv=f3238b41e01d4f56
ch 78 op=1 tab=0 h=8 x=4 y=4 stride=16 src_off=18 seed=3078 fnv=ffb35bf22d6ca2f5
ch 79 op=1 tab=0 h=8 x=4 y=4 stride=17 src_off=19 seed=3079 fnv=4e5621d2528badd3
ch 80 op=1 tab=0 h=16 x=0 y=0 stride=16 src_off=18 seed=3080 fnv=d8e6f351259b3c33
ch 81 op=1 tab=0 h=16 x=0 y=0 stride=17 src_off=19 seed=3081 fnv=fb5b8d49475ef82f
ch 82 op=1 tab=0 h=16 x=1 y=0 stride=16 src_off=18 seed=3082 fnv=556d9c39b2c37d41
ch 83 op=1 tab=0 h=16 x=1 y=0 stride=17 src_off=19 seed=3083 fnv=0c67e2e22d5771f8
ch 84 op=1 tab=0 h=16 x=0 y=1 stride=16 src_off=18 seed=3084 fnv=8dbdfc2f792e854b
ch 85 op=1 tab=0 h=16 x=0 y=1 stride=17 src_off=19 seed=3085 fnv=408f83c90a41585e
ch 86 op=1 tab=0 h=16 x=3 y=5 stride=16 src_off=18 seed=3086 fnv=9bf773e65aafd6b3
ch 87 op=1 tab=0 h=16 x=3 y=5 stride=17 src_off=19 seed=3087 fnv=aca637f34c04a8a1
ch 88 op=1 tab=0 h=16 x=7 y=7 stride=16 src_off=18 seed=3088 fnv=30eef41bf9c8691a
ch 89 op=1 tab=0 h=16 x=7 y=7 stride=17 src_off=19 seed=3089 fnv=76197ee2590df355
ch 90 op=1 tab=0 h=16 x=2 y=6 stride=16 src_off=18 seed=3090 fnv=8878c82545939782
ch 91 op=1 tab=0 h=16 x=2 y=6 stride=17 src_off=19 seed=3091 fnv=403007d175a9d458
ch 92 op=1 tab=0 h=16 x=6 y=2 stride=16 src_off=18 seed=3092 fnv=3739ffc1c1a4e2dc
ch 93 op=1 tab=0 h=16 x=6 y=2 stride=17 src_off=19 seed=3093 fnv=aba794559b224838
ch 94 op=1 tab=0 h=16 x=4 y=4 stride=16 src_off=18 seed=3094 fnv=e86010e1a0d57677
ch 95 op=1 tab=0 h=16 x=4 y=4 stride=17 src_off=19 seed=3095 fnv=9888344f9c7b7f15
ch 96 op=1 tab=1 h=8 x=0 y=0 stride=8 src_off=10 seed=3096 fnv=6bfcfd1861a88836
ch 97 op=1 tab=1 h=8 x=0 y=0 stride=9 src_off=11 seed=3097 fnv=200b18429e8c4824
ch 98 op=1 tab=1 h=8 x=1 y=0 stride=8 src_off=10 seed=3098 fnv=be11b8ecf619c55c
ch 99 op=1 tab=1 h=8 x=1 y=0 stride=9 src_off=11 seed=3099 fnv=baed6930250e4e02
ch 100 op=1 tab=1 h=8 x=0 y=1 stride=8 src_off=10 seed=3100 fnv=ee64c935191bf313
ch 101 op=1 tab=1 h=8 x=0 y=1 stride=9 src_off=11 seed=3101 fnv=acfa07332ff7d8c3
ch 102 op=1 tab=1 h=8 x=3 y=5 stride=8 src_off=10 seed=3102 fnv=96b0f12a020b062c
ch 103 op=1 tab=1 h=8 x=3 y=5 stride=9 src_off=11 seed=3103 fnv=3efa9aad496537b4
ch 104 op=1 tab=1 h=8 x=7 y=7 stride=8 src_off=10 seed=3104 fnv=793d00c1299dffb9
ch 105 op=1 tab=1 h=8 x=7 y=7 stride=9 src_off=11 seed=3105 fnv=f7156fac2146b1a9
ch 106 op=1 tab=1 h=8 x=2 y=6 stride=8 src_off=10 seed=3106 fnv=349a5de5bfc01aaa
ch 107 op=1 tab=1 h=8 x=2 y=6 stride=9 src_off=11 seed=3107 fnv=6b58e6abcdb356bd
ch 108 op=1 tab=1 h=8 x=6 y=2 stride=8 src_off=10 seed=3108 fnv=5e46c7461a292652
ch 109 op=1 tab=1 h=8 x=6 y=2 stride=9 src_off=11 seed=3109 fnv=989f563fe69a7ae3
ch 110 op=1 tab=1 h=8 x=4 y=4 stride=8 src_off=10 seed=3110 fnv=9616950f8acf0185
ch 111 op=1 tab=1 h=8 x=4 y=4 stride=9 src_off=11 seed=3111 fnv=2046db50183494d0
ch 112 op=1 tab=1 h=16 x=0 y=0 stride=8 src_off=10 seed=3112 fnv=b8c00ea131ccd104
ch 113 op=1 tab=1 h=16 x=0 y=0 stride=9 src_off=11 seed=3113 fnv=043c98aad2dba9fe
ch 114 op=1 tab=1 h=16 x=1 y=0 stride=8 src_off=10 seed=3114 fnv=546b7cf6e763b4c0
ch 115 op=1 tab=1 h=16 x=1 y=0 stride=9 src_off=11 seed=3115 fnv=3adfbcea64546ee9
ch 116 op=1 tab=1 h=16 x=0 y=1 stride=8 src_off=10 seed=3116 fnv=0cff8f3645fd30ea
ch 117 op=1 tab=1 h=16 x=0 y=1 stride=9 src_off=11 seed=3117 fnv=83e606ffe3871af1
ch 118 op=1 tab=1 h=16 x=3 y=5 stride=8 src_off=10 seed=3118 fnv=d98dce600ad53d74
ch 119 op=1 tab=1 h=16 x=3 y=5 stride=9 src_off=11 seed=3119 fnv=fb0a4c2d8588a1a1
ch 120 op=1 tab=1 h=16 x=7 y=7 stride=8 src_off=10 seed=3120 fnv=05e90843ad6608b7
ch 121 op=1 tab=1 h=16 x=7 y=7 stride=9 src_off=11 seed=3121 fnv=e06e17cf7c469b26
ch 122 op=1 tab=1 h=16 x=2 y=6 stride=8 src_off=10 seed=3122 fnv=86082eb7a9ca2b6e
ch 123 op=1 tab=1 h=16 x=2 y=6 stride=9 src_off=11 seed=3123 fnv=7fdcad4a22c2a47a
ch 124 op=1 tab=1 h=16 x=6 y=2 stride=8 src_off=10 seed=3124 fnv=4d3d2c1c46ff78d0
ch 125 op=1 tab=1 h=16 x=6 y=2 stride=9 src_off=11 seed=3125 fnv=f8efcb97034872b2
ch 126 op=1 tab=1 h=16 x=4 y=4 stride=8 src_off=10 seed=3126 fnv=7327771c817ec448
ch 127 op=1 tab=1 h=16 x=4 y=4 stride=9 src_off=11 seed=3127 fnv=33e41ff5297882b2
ctx 0 op=0 size=0 mode=0 stride=16 src_off=34 seed=4000 fnv=1ac79fed084fff67
ctx 1 op=0 size=0 mode=1 stride=16 src_off=34 seed=4001 fnv=750a80c6b8ced793
ctx 2 op=0 size=0 mode=2 stride=16 src_off=34 seed=4002 fnv=53742d7810b77e56
ctx 3 op=0 size=0 mode=4 stride=16 src_off=34 seed=4003 fnv=d507d177498eb30c
ctx 4 op=0 size=0 mode=5 stride=16 src_off=34 seed=4004 fnv=195e4285a9736923
ctx 5 op=0 size=0 mode=6 stride=16 src_off=34 seed=4005 fnv=e39a47dafa730fb7
ctx 6 op=0 size=0 mode=8 stride=16 src_off=34 seed=4006 fnv=dffe8fc00a036600
ctx 7 op=0 size=0 mode=9 stride=16 src_off=34 seed=4007 fnv=533d9907c9af4f70
ctx 8 op=0 size=0 mode=10 stride=16 src_off=34 seed=4008 fnv=fd2e1d8fdfa81e4e
ctx 9 op=0 size=1 mode=0 stride=8 src_off=18 seed=4009 fnv=185811636a536bac
ctx 10 op=0 size=1 mode=1 stride=8 src_off=18 seed=4010 fnv=6a91f2857319647a
ctx 11 op=0 size=1 mode=2 stride=8 src_off=18 seed=4011 fnv=39987310e151a916
ctx 12 op=0 size=1 mode=4 stride=8 src_off=18 seed=4012 fnv=cf293e613386b7ea
ctx 13 op=0 size=1 mode=5 stride=8 src_off=18 seed=4013 fnv=2a210d00034a7fc6
ctx 14 op=0 size=1 mode=6 stride=8 src_off=18 seed=4014 fnv=f457d4e2c6e5a23e
ctx 15 op=0 size=1 mode=8 stride=8 src_off=18 seed=4015 fnv=260c7156ee67e103
ctx 16 op=0 size=1 mode=9 stride=8 src_off=18 seed=4016 fnv=023f6e8bf6fd968a
ctx 17 op=0 size=1 mode=10 stride=8 src_off=18 seed=4017 fnv=cf0b81d0465b2050
ctx 18 op=1 size=0 mode=0 stride=16 src_off=34 seed=4018 fnv=5899f48a0e7f32b2
ctx 19 op=1 size=0 mode=1 stride=16 src_off=34 seed=4019 fnv=f5100934453a4618
ctx 20 op=1 size=0 mode=2 stride=16 src_off=34 seed=4020 fnv=ec0937a72406960c
ctx 21 op=1 size=0 mode=4 stride=16 src_off=34 seed=4021 fnv=502d0a2147881df1
ctx 22 op=1 size=0 mode=5 stride=16 src_off=34 seed=4022 fnv=cf454ebd33036898
ctx 23 op=1 size=0 mode=6 stride=16 src_off=34 seed=4023 fnv=2fdf71900360cd8f
ctx 24 op=1 size=0 mode=8 stride=16 src_off=34 seed=4024 fnv=7c7006abd02c7233
ctx 25 op=1 size=0 mode=9 stride=16 src_off=34 seed=4025 fnv=188dd55c53d908ab
ctx 26 op=1 size=0 mode=10 stride=16 src_off=34 seed=4026 fnv=78dce74393fef3f4
ctx 27 op=1 size=1 mode=0 stride=8 src_off=18 seed=4027 fnv=53ed2903d7277b47
ctx 28 op=1 size=1 mode=1 stride=8 src_off=18 seed=4028 fnv=9af947be5065392d
ctx 29 op=1 size=1 mode=2 stride=8 src_off=18 seed=4029 fnv=a0b6bc9b2df9b740
ctx 30 op=1 size=1 mode=4 stride=8 src_off=18 seed=4030 fnv=e9b2dbd6cc63154b
ctx 31 op=1 size=1 mode=5 stride=8 src_off=18 seed=4031 fnv=be33270926e734b5
ctx 32 op=1 size=1 mode=6 stride=8 src_off=18 seed=4032 fnv=7cecba970a53f487
ctx 33 op=1 size=1 mode=8 stride=8 src_off=18 seed=4033 fnv=3736cb3593c94b9d
ctx 34 op=1 size=1 mode=9 stride=8 src_off=18 seed=4034 fnv=c8e82955a136e774
ctx 35 op=1 size=1 mode=10 stride=8 src_off=18 seed=4035 fnv=08f33ec2136713a2"#;

/// The 10 raw byte fixtures (full `src` + `dst` hex, see module docs).
const RAW_FIXTURES: &str = r#"
raw 0 lp op=0 size=8 dir=0 c1=12 c2=6 stride=8 src_off=10 seed=5000 src=2ccc5cbfb72d876715d36cccebf9a3fd7a504e8cf5af90cb00529efcb7b15ca2ee56dc5e7a2d3526bb3a84a8beb50a2aa0f4bd4a19a2c0574628923d2b51f5297b84c46a9b235938fceb22592c588dd54e797535d6b29df2a54e021dfeeeff5cde2d90c8b30a2b4986ed0879005bc030f3b2a33c487435f16e03a180bedb20576aa09cf2e0920cd9cb3a5fb6086cdabe42e756e40f32b87fb57b8a60fc9fa388b29e2bf6c21e7f3d01c0b1d3186ab85a33d483444feb7b9a51e039c84bf574b2915d647581c8299c2262eea8056bd931ffa70208ae50f614de4d90db44cb26ed238551a5c45ad5f2ecf7681eaab761c32703906f58c7c893bdd3d4cc8545eea4c934e050ba547311e148d834e6cd18e76d02cd4dfe69af921277afe4adbaa69629fce3d314eb159b471459fd9b5b69c4d82d3c0ad206925ec4302d8060b4ccd72ae211210706f309280d6a9faf4964d9b38447a18c1e781a80ecc11049f282ccfb5f04bd4e4165a853dbed560eadbef68e7b39a267e98fbbb68a3f1912688d320d623ac426eced9759172b70a6d6cd413bf84431234e280d99dfe0336d3c5718134a15e1500c2ccb904fcf4f69448e33d2597a0504edb7ad22b3420c0ec9efe109eedd561257e90b1207e86a4eaca198ad6bd569d118d40d0dc36664ad9e05432997bafa353a0ff4beb4e94c4ff748926b72313fd6d43e73dac0b210077ef04bf602bc3607d5acf735c0a9936b416d97f0264df9e1dbd4facd4deef8de60aa573561d40859fcf456dd8c65f3a4dd9b6f63b1cf9e489b9b90ee034819f46ecf1aee5ad90081363d2be168ba31024e01382eb53ecbe036bdf7086e52831309a39c6e05864659c002612e9bad298e4e7362004307b0078285c5ad0f005c07c10a3848f078923e89e2b9775fa5c956c969b3cde37b0f9a0966642f5bacdca15f8e9c4e1c32321135a0c731e46c136fe10044cc91cd41ff09f212a8b9134fb6de5ecd9c001909381d22f3974a331fedeaf68277bc15311c73e4e2f28656171d6b4b218d837a8a9d4b7379a7aa8c18ec6daf2e8f48505f5cee18baaf13fba7b36bcb43c30580c1ae81c169210d6f3a8b27345e148b5fdeb0d48f5441a3eb895a74f8332255404b5a3161a88e7137daea092f7b505205568b316d3ed2707359f5518e43d5baaf591985c8ed36c9a45f3238f241cddceb04e4c9fcd94da545c86d00f21c47eda7b1e45792c528fcd8418d0d6fc259db9db63811a75e6364759aaeb627b72a1be7ad38387c9036e35b1229153e6308788bcf853401d486bf7ea9a9d8d76573e6113b166b6a82f54d187239109cde314e0a494e0ebd1cf0c13be0530252c75b63abdc05e863a3c0fe5f19f3f4683f6f6c52ae9d32b5e69c65f041a40287d75f1b20a50e5d91cfb5aae2d192e925e7a1567f1ffce6e6b94a9c40e099dc0edd dst=82dbf7d9c2dc65495bb5e89dad8a0869c4edb69268c8bb7ebb64632c285c974793b2c77d024cc5ef992b3fbba24d354d7f302c93ba357f9ea97b752e4674ffa8f0d3207bdfc2249f3802b67852d7c845a0c8dd9aa7a7c41160602a2d66aaff9b96e8f650ffd6a42350cefef01ebb4267a8138a030a6685d6e8562e2316167400c4b3166624c94a6aa572de9a2f89dda3fb8705c2f29d8aaeafdce5ea9576c2c19176424b707d1b4beb5d63bad8a2f451105fc46e03cca8180c9c4c10f705591f56e62020898a3d6b9ef0fca5709b871ea34a1d326524d8661b31c434533249b4ae2e3c9b973efb48fa837bc8513d3a0db16c4ecec48b37bebd2c110cc8a0496a7ce902064a97c232035f1a9fd98454717f5d77974e9b051b96115e607525b27fe32ac63fd149274d7ec471be6ca2c3f493279b73b8a1a74a0e59380c7fcc82884e76beb6e3bde091f5e282cc70fb1494b94ba4df39a1a5ee507090020fd55a6b6ac60372ba0ec8cbb6e2ae834e287da1febb5ee98d4fae7d4db7bb4650b281632788950c120cde99d4ddbeb277f7d4c1b7e07937f2169141b88273f0740be000ba9d55b22d3b437223e2dd3b5b6796ec7b9388fe2d1343580b19d52eafb905259c5b0b26d2d3409c3ff29a1673afe3712426050c8519ddb480b961403acc22098b8b5fbd48c03f348606e84c38377eefd15a4cbfc5ad9c1c1892fe7b51880c37886ae0605fa1ce2a18061efd299bce5de6699d0b3e09e02997c9f54634623e8fd6aa018f67cba142ddd1f85bc8aee10309fc1c78c31b2f4a8475f3202906d5430171185a35468e147f3a96ac9c73657e2634d122aa8531c12da40998775293dad4575f6625cd900d6b087a4c3023aec06ba3aab8d19eb3a4a156ac546c5ade30606af5ee12d1c56dd3f38baa112cb50e4c52757d956ea5ddb380b70b5764bf74fc2bdcc05f757247aeac1647d32f140180bce84bdcb41d2bfd08658b8eece5293f91f93cf191fb85b5d4c8ba0d000c8601cf9b8b0be1531fdacd59b468a0a0260603185931b1ede16702b6ae57a881de0ff0093f101ca420699f977c4363e8977361e6a00e16f6ed06c057e25264fa9f2df694f9593e916890418ae97f4d55faebfaf62ff8b2e80c978c8629a0a5a2b2222d7fe1dad6bf05f66cfd1a80a725231795bfb7e52ebb77e5da8368e7104b53f852f3b20a25f6d907cd233faff13b39e46b9a7e50e5893a7e0ef09bd17e6714ff9bfdbee521239af404919c79de1bb78229c55e34e99235b385d5d10efb0fdacaaf8be6eb7557d3afa6408a4d54f16c67f164c514fb371b9b8c9d2b50c9fdde30a873a31f7dc7e1f23a8d77a16f897b4d587cb4f696ff76106518e14d5d93ae4c176e01094ccbf8393e3ae1ee7e555b2f67f7c062e396a1af47783ec05fd32a7cfe169fb3a8e11cc2226c5faf036bd9
raw 1 lp op=1 size=16 dir=1 c1=6 c2=12 stride=16 src_off=34 seed=5001 src=2ce30bc961ecf55297e1e07be5ecde74a1549a6fa63f3bdd1ec337c1874ff3c9e5f2424b56001b4c761d133758b470e8ec4eee26266a8bc03db9e1e2d0e0f551ce2c7ea561cf05bc569566eaa3338fa9118d95d639a360ae41fb952811ba8d4effc368c1148f9585648a5bb7393e4ae3f28291fadb80963c614c7187665403e0a6ecda2e50b81e6d61c22be6636fa32587a415b358dc7ee068f54818c3eb958703dee31c4d076c1da487c2e03c249162d96d8cc450d7d9f9b8c09f17ee7f71286ad6c662977ebb2515a5c036b67ffef1085c9195bad3e0c543feb0e780d4bd0d4514fa790b61bdf7336e78989467c78f46f3f632de783f6990816a0ae87191e310de2a7fde3a98e90fb9f3df6e86c159dababf4a5ab013efbda16d2b67a4fabb5b7b343797d6e4344fdeec05b149b0d41e3927321eabf241773a1015157cf70acc392b051045aef92dbbd4289ce251e7810198e171dbe13003ac5ebbdbcc7eab1a6857f37adc7a3876b1ce8c444850dc86a4b5f3eaf85e7039d91230782e76d9135c33b056363bd88ca7b29892345064c3b753a777fd569a8429a1ac7dfcbc37976d6c8d7c2e5ca364050dd64025e891e3d679e25a292e2be4892f8f505821c99cf9e78018e5b94888b91df4e05da3dba69f662b27febd81ed6697562d2569fa2860ba22a9c2a4591735d7c7d5e1fd1edcb58aaec7444ee2c5b666a9200b4b965a0730b2016ce34cc06fe443577b6b976dbe893b7906a1752aefde4f0d7676ce6255c71148d1af7bcbde9d8574bb52eb55653e45cc92e948690df534a996883884b834c5f922b526118315cb0af10d21a058b4e5a77dcd4a6890566b7f6017cd1aa05cf7e3d4166dffdc0e78ce34eba5734a2dd6419c6a509e7a5d28ec8babea8f815b772a9f695797f20013495e2c4403f11d78290b4d1216541ec32393c05164d47fb44482b6cf6f4c1846d60d09349b082ecf40297b2c712a5db92ab9c7272f174cc6fcbc7ba3b1f835e0a6a2ab0a9b4d3c82ba9a6c1ee18a95acdbff24f598c8786572d4aa851988ebd4bc4431c3748359dd21430a4d2e88f35fe53030a85b6deef01a92a70cfb128238f1ddadbead71c8d15350b502b5bc5abcc9d53693498ecd69b9024db13a2ff748f11c26bde1e104f07f30406764415fcfdd41786947b868756c77e8d352fcf8633c7196e9bfa1b9732c97f38fbfb64dca4c8529454e7b465ea18539b44f1cea0b2713ebcc0984c735327a896cdf412100147b73a3696c23111b05787bd4b2e4e6d9fc0855966144b6be1632d76e868deb07bf7165ba23eb22f2144c32166ab3c04eeac3d95012791b53e9918dadb4f828cbb034d0763dc4c49213d3c7de71d7885860e70e3776e32ac5b6bd2d6f787a77db73c08ee45b03d3b8a89f0c8b78834f99a232105d6e324f3c84413d1b07e2bd84f00eab dst=8e24308573a7849c5aaca599ab9d9e42c9ae4daa34b23564a28bba33d0ae2382768330c439976ba2b79e81b68271d3cb44c22daa8896907393b32071329dcb61719f9e93ad513e715669546247b4bccc80ab7f5e474642914c813b6380538cb028489bcc2e668bc9756970d3a1aa1fd89b56536f3e7b8f7e766f485669439991d15c524f9a967cbea1ad707c8225aa6fc0508ccaa84c8e92c973cb9aa6a75d48c475a090d7bc8ca3b2949ecbea948a1395473170dbb93abeb97eaa7ca4514280df60593c44c68559622cd57174c01eb696478f7d8a8e5974dc705863948a568f754656c07fa76c93aa4366b6d74eb292a960b5b58144a08ad324525b8b9d6b3cc132d1d26cf8dbe04a640b14752637066f23e42b7603ae6a6512b4b3bf7cc472fa5e6dd41a4641273200e2d75ae8a1d23b0adc4a33d14e2cb10b03b76282b2172d7c94e62ec814ef2b46e4b02e01495e3b4bbb6962752cd3840d7acfa2c3f676935c0c91575455ba8516b66382e75c7773f7a3a41d274495357c558fbe56f94c79d2d103980378f021d6afd7c1d5fe4af725e9bad1620589b14086b0c71717ba3fb7110f483168da7470db1526c9446cf4f0141040e453ac76c3b510a4a5a1465ae72f29128081a78950fa4dc28439d4a776e3ad7eb184df99f639ae0f66dad95244c26cf6d59568fc6a7fd3778dddde64d9453ef41064e5c14b22b09582fbc0c5b096954659ea150031941b002d204791416111608c34672abb325e9ae332ad6316a807ab7838875aa114c2e773e934a8d88e1ad4f3a5f1a3c1dd25543a9db4f0612bc61ee5ae7d64358e868d31132c39cc5af2b359e0f3915d4f96cbfc52504582887ef093ed990bf1464926fd6d1ae64f86d4b81680c2ea126466e060585d4f6e587ac3bc0a61d1593514ba30b84e659906a0efc394963be7b06d4362ad1c0e1c6aaf8edd8e40cc76070f26e9aa7a82e404dab9409f8ba36877a97bc34133988bc2b09db77783a6d71a8b190af0b71b6edca9ccb09aa2d5a5b43ae206f7ac14b997b88f4f375e9b8d84fa1839267f227a1fd9317af0be1a311564a773aaf3c0ac52a556eeb2e67e2d0cf37be0dfb19f4e92db45497fa94d24fb92cb1724daec6d94f83b214216b5d12e306d2da292ab362fc1ba0c9c0dde197c4e24c12695fd072ed7d8b9b5cc39171990f012e9c7767f214493f70d7dd030634b5e0665bf6b8b290d1dcb4cca9720b316d744235d427ccbbf2b7f0f6bbb0c2d5df53d8a55c30fbe064cb0bcb6f29192eacb3fb1c36783c0332f615031cbd50c7c3c832fb8a6a95ed4fc062f1cff9503554740eacb4ef0ca429f9af409bf36e7c65ab8e7acc978a92f1aad426807d805c69d491aae7620e536d26f9316ec60567b477f355cf39a796ee3ca07eee98c4dd0ef207d07717743f86f67375b3704a801d4409255
raw 2 mc op=0 size=8 mode=11 stride=8 src_off=18 seed=5002 src=2cfabad20cab643c19f0552bdfe018ecc857e65257cfe7f03c34d18556ed89f1dc8da73731d201713201a3c5f3b4d6a639a91f023232552a34492f87766ff57821d538df277bb240b040a97b1a0e917dd4a1b6779d94226bdca8273323851b41215a41ba7413fec14228adf67220d597f2527fb86e8bf8865396418e0fcde669e3371969c0dd3000f74bf716bd716c8ccc60d482a08643411c6f06d08b378786541d9c42d8ef5afe464dd3ee61de6a6a8006944452c338571fa1056691096f9e444e294ead344eaf08e792c3679422b211111f22c756ca76a7afd0f2bbdd552c67a3a44c5369a6fc7ae688137e172e5a65e35bf56429b640642fff484a9e3521568874ae0320bcc03e2a0d8af63f6acc4671b247b6f7774b68cc2b72228e4edf8efb859a1ac0b2ce58a8800dc736f8e46346115a6b5052232a44f3abca43233e6d9046e919846ae832683fb1897b3df54e7fea2156984b46876cfa666ea67a893970ab29a5788ec79988afc37be2e2c27dcd31436d082c25bd28e646ddf35f801a562c9d867f8918be373ac07d92d3874b76621dcbac85286f7462268dbd21561b91c439a94f8c7b38bb4b5d170642f0f55479bfaf64a6a8a65e1d1193e753b22f05f2a91f738985fe6c537f710da41f9ed4f7ec7de4a6f5cc09c748adacccb1272aba4a1d493abd6fb7c6415acbb2a94df8e31db9b45f51b0ac1a413a98a6e0be0ba42dfb031aa14c1d1ef344b66997eb57c67d10306ef18691cea53d8c42458f49bb1a37a669a1b931d61843990a674718aded51893600e517a2505fbe41551b168e89710e2c20419e6f6512941a0b13fb2aff6dc3dd9ec9b15a53ebb88cfdc53a32a96de72a78d01e6ec70f1b62e7e55052fd7cb64edc90e5bbf4d1554d9cd6123e5b15b6f0f5b8845c5d3cf3efd638fec0e1b80d35c0fd4e8faaa5c7f2067b8dcc3676cfcdd7adb4c4783d3812246a7e905d814a05453a9aa7249f943081c32d7e83c05cd553caa637a05e5a6193bede63d359c0f45acf8dd3419a94fdc9a30c7640475de1928c674a908b1cb35859bf615ce797fce1adfdeb1716f4940ef3d55b2086a28daed41896365794271d455732c3f5ccdbb028d4c9ef373775f270c75a8718d338bae7edb6b7f82e1c00726f0389732f1391f5114c45c530618fb9b62291be6907b96e2f4c6746a93990b16686e27364ea4431c856cb2b0a616d5409e60a5db3e1a4773bfbd4c01967d5b92df1b42ce36b7a5b1dcd667a41bf8fa8bd5e75fed2736673826dba88e3d147244afd9df8f863da564d9d2d65a60a650161c608cebd2de237874e0e64c4ead470d6e8ec58c464fe6aa6b46f445f16d99018ddac1e3e43eafce44ff6bdcb67de007f74a5ec3ac475418b03ac12e4f9456a9be60061f3ac48614524cea05b3f391986e5807d239dc0eb71839a6f040f79 dst=cf5179e2f0d1597caf4a7bba69cc90749b659ca5536923487f9ead93a860566f11263d56742d425d569f5faacb506b90829218768d76a273b1673c426fa2dca2dabf10d091e60b82496ee387b40aaa55bb110e98f7cc82075100fe9ebfed08aa772cd71d0529c4191d2f66b81d2cff5c8ab31e3a0ce195cfb0222e6d6808c6271fa69ebad123243c7f807eaaf3b389ac9ea92b221bbe1f450ac39b7f5caa79453f5dc17f426bbd6b6485fbf11afadad296ab933ec322d3a2c7d253c41199158b27151ff5c96ae21a2477aa531db0c6cff4073834c6a32614b252685ba5eed0f50c261c59fb5eaab17ea263cb29d8681a1e9f7f5b0ca753c0fa59f199d61626f2067a9f9e8f59f38e9268fc8911c91a9a5ee851c09e6c57ba3313090709d3d6661093146a64435c00e53d52ef492e80afe3ed1c21ad00f60d54bdce624539e2a70b836a1679d4484c61a94794eb077d28be4bd3f38a49b3b7b7aa639c36b19382bdf215b0f49be1aa5449bd43b7a63b4ce733e95eadffdbac1d42eed82bf97235cb1c0dfb1efa13476ecf9ffb0cb427d3376b593eb0ae7ad1a9fe9a701a234f74c4d1cd6c62288c42c5fdd8eff12af2ed6d4da02252b56201e16d95f198923c671874542c532ec2b2d2ae5a85105890382bc6c04f764a2b0ab233111ce30092a91afc261ba4ebeb9d72ce1759b7e23bccf7593fbd23732dae6a0546e5da7bea4903f64bca2e110600e75d0a39d7bf71313c1a2516830f87a5bdae6e75006425cbef814e7fef25d0ccd6702f290638f16647b300bce5cb1b98c20ec82a7e6f6426df513e330783cfe64831855f7defc1da4c63e3c2bc2e8f25f516959420a610c6b6adb095bb584a25abda13461cd62b7460fb62f19f8e4de034cd1c785466d2893d71bb0674a74e55cfbedf7e6333ba8e7ee097c34818824fc24ea9d02f609bc4210df99dbd45aa38ea40f7d878a341f4840c1f6997cc22eb48c889c7699a9d3ef2858c2349dcf38296da6c5d2515d3e8340c1cc78d7fe224d17d0fbf5d6c4e31236f1617ecec80dbcf185146d8cbcb1f3503347453d83b5ccbc4924d0b836b4f0df8bea99fc66edff79bc003a35cc5c310a691bd32546de90a076c3a17e2f3b9ede031c17e909c20d317d5373bb5a272353fdea29a427916c6c6fb82c9dc2707e3799ef7cb44af208d55b0b8fa13883bf4ab4fd61cc825219993a3570d1c9046f3acb89beab10e5ab1327691dd0bdea6865c99c171ddfb3c8314c91d719df8f305f4b8ad6378e738319e4f03888353ab0458f480734c498ee704d96e2bb36e04e56257e4e410281d639e687e3fb7d8b86b3820e120b822328c324015120046de4598d7a93ec4855bff4bf2aaec35a0af9f2a5d6a9b935b359f817115a180165db7cefa1b65b0783b23d121631ee127e367ef70522b258e9aade7e4a2f97eb9d2
raw 3 mc op=1 size=16 mode=22 stride=16 src_off=0 seed=5003 src=2c116adcb66bd2279cffc9dad9d45363f05b3335085f93025aa56a4a258b1f19d2280d230ca5e797eee532548db43b64850451de3ffb20932bda7d2c1bfef5a0747df31aed265fc40beaed0c91e9935197b6d6180185e5287755ba3e3651a93342f01ab3d59767fc20c50035ab025f4af1226d76019759d145e01194b746c9f31f8258a4300342938dd3c346187435f2101c9350e92f09a2d0e9c48853837985a45c546763d847dee914e4fb85984371279f9cc454ae96b687816bb534946c141dc78b3bc3eae138fc2a645118a946731ac6adafd3d9b4270c5ff0fef6e5ed4c89324d209a718e00c15e978d68c7942684d3c1b8ebda2d1637dc9486adcad95f9d31bedd2707e1986c9b28357ff8133fb329a545133ddba812f6e9b9dd79a203c07ad5fd9dab806760721315dd2340f4a953fc82b8f5b206dd4ed6417e0b4e710ee761cd22c226d73616a93a761429021cfc3b613b55b45c0a2b9711008076675878ff5fd013a357bc5e90f9b17d73a975f6ae94f018fbda4077ba5d43b9482720502589b6c8d759f1c8c1e969f056aad23471941f5bb3b55bbe249f9c7d86759fb41be6d671bb540c7188e4eee79c4f06d1789c059f1e2668330a93d676859bc210fcd2260259c2741f880903bea663970988aed2ca8f6aabacf83a2d322f6727f3ba7291d0cf22c839b5bce0b56734bd3c3c8cab246fbf9ba2ceda5324012b221018a9f69951f6d7cb58a330f0689768ef02c0a85b3b6ce333befb6da20ebcbc3cae23267b24c6a7840faa1377c2e439cc1c94d58184b961214f6b14e6fb73b174e94ee8f9a31b70b9ca001b3727f5859ea0193309eef229d25e3b570f012e70d5085bf7fb3e84a060cf175001da2a58577823b6cf3267815018bfb61eee4e1da3204001cc7793d817b7a62e88b2676e0c624a470f1c6ee547019127fb24ba91451ab8a81be3e0eb1c70aaa5641c1439f5f1ebc26a8e5f030bf18e136f99da5644b04083fc2f04e45439601613161be16f8b24f8e67b96bd9112d65828d69dae51741b1ce5199eff46a94c5bf335ed3efa69daacecee742d72e3cf47b9f9738b3dc94ff2b37351ad1ea934be4ba07dde3c9bb69849015d9bec3822a698b35297ffe7a676a424c393ab7525fe41134203fe0223672ee6bb86e238bcad204ab42cb3dcad105b269f89639f6c50e2dd38a42c5451ba32e2f9a3d95ecd0b8f99965a9786b71ae089939e5b0d9d5a1ee3df6ad71b34264c4d88d7fa79cce0060b7ae70e9ad9e29f6f521151f78f38ca9b3ab233b68432db94dc3e15ad70c38da466489ea1eeaa660f9257a4ea5d799e11d0909a57be5c9f376f279970b7bc0df8e2abf3f695aa69b30e1b57c7652137e6adc888042114becbbc149d8de2485632fcefdbc92e0b3fb9853713c44ca7144d61d59e98b1bdc2f944bcdc24765b180f47 dst=87473f9ea6b7778ab46377b9c27d27c9ac66752e8a9e828e61977c4d70a996a837459e7a77a5ab7bd18572728b668a4ea183c162627a543d58719f4865878c6275777aa46982c16866a6716faf9980a076628b48947abf79609b989d9c757998b6579e793f65bc8c8aa27493806cc1ae6e33b0932235906e62545078793ad0944442ad753e7f42ab9b67b0855d5c7558634d956aa0587d6e6ab09f6f5f9a5e75866b468ba3bf99964e8d7b475b4b8a64ab78bf5cafc87b7f9069a63a8aaea27f89a955c69ecd4ea3a4a49b69d6b66f4345ad5aa4ceba8b9d787eb88ec7848180a3594cb06c711c9c68656faea5adba8b6bac6a588b5bae515378a1b28db1779b4ac36d6ab2ba0b3cd96dedfeac6bfd2f4daebe54c6d4010902135f5b532ae85926c8baffad3f76d99979c30837745e8c8ad05df827309deef76e9a0d28ef1337ea8a4046c4df7ca9980ca978a90db1f2414aea7db31e3a9ceb474d69c99f2f8de6891ecf91e26e99237dc523eb651a215b6e2e193dd771c305078821999dea1e1e6749f2a3f2ad9dbbc790205692505d77b0c9c28ffaee19a1bcad306d2f862f4aeb88c87c1fb0ab168bd6c8bc8b9f6de6a92c34658672554d1775d28d7ed888d600783093dc02bd1b0cb9bd5f2de79cae169ef16fe2d235cb70e989b89b4a79e1b58acb510142d1e932afdff6389aba8ad8383c52d7f67814be6a1a1f75d9d2403c00ff16c921eccf898057ae50c21ce7f2e91ca591dbe351a1ab8c67e518ea7bedf4f734d2681252404a9024fef997e78f735ef6a3913fe15ab22fa9a42c98cd4152a0f022f04f2d2c7d396ead70885ffb6c93c5023e5858cedb927450ce3c27d8d9ac861da8b04bc4df4312afe9cfdba63e0d86061aff7d88d48ac86c4cb62c751e9224919249cd2389e80c37bdce972627e5a26d71084ab5a2321b5e896c34fe888cedacc631080ae8a1ca5ed76d86333bf87459a54cee289be55671f8484b7f5597f6026f8186ddbe2e321fb7194dab5de44e4e29a7cd556a44d7d2a5b7312595764a89c95803a31f92995c70c0478d4a0f743687fa7c570f366f932daa5a442aaee89e2ad86f087413cbd9abd581fe8f9f1f5f5b2ac7ebdde263acc198ee52cf8ac2fef629f15c7c3e083da252be488e827979561fae737ab66ef72879c9eb0e18becfa975e19246e0031526b073d77d67a5993dc562f6e263bb31bacc7acd4829b796d1eacb43380de3d29aefc93c67c3b73ae70d4a1c65deeefd669246dab1557b4011ba71aa0c1b45c7f694a02c29ccb63843ec0333a55f1ae2ac4f241a51f4cc1b201dc7a7cea7372ec5a5897f7680a0d5505a592e9965ca49a40fc1b8042462dbc84df7bddf8f3c2127afc933d49e64b6235352a28daffb81f65e7c027cc9e696e9885d15f5f54da2d0c05c679eabe8e4e5d922c920441ebce04e
raw 4 mc op=0 size=16 mode=1 stride=17 src_off=36 seed=5004 src=2c2919e5612a40111e0d3d89d3c78dda175f7f18b9ef3e147816040ef529b641c9c3730fe777cdbca9c9c1e228b4a122d15e82ba4cc3ebfc226acbd2c18df4c8c726ad55b3d20c486594319d08c495255acaf6b96576a8e413024d4a491d37256386f3ac351cd038fd635374e4e4e9fef1f15b3495a3bb1b382ae19b5fbfad7c5cce97e0a0285426245c8f767277fe5955d9531f32d9cf03846382401bd06b85f59b0d8deec035bf8cdaf508aa521b79cd38a543569af414ee62d104d61e698af740ee27d9a074c2ef6c36dfcabd6b33237c3c3ce05d9ed77110100932ee856cacc2f6f3e178760509d5a7085277faf2a3c3277a718ba3ec0a8a29c510f77d9ee4db080c4ced05709a0c42e007b1bcb120e198426f844005bd20a7009763f628f3f9266021964e00683ca61df3108704ef60e6aa059912e99059b9d733d379a5b03e7bb12b01e2c63bc314c363ae1510e9798ca120121d728eeb34bc935a724677815395fcaeb7e6de357130e717058f6c1f2ae47328ca8fc4c68e74a97f31cd274a1e75e611269924584811554ed9cd5af3800a730ae2434608e518ac3deb9423d772920393eb2ce027c66bc5c8f6ae184f777a5bdb95a42a08f7151905b784551c07fc2d9029ffebd2bd94956fa8a68f3d1a6f28b077de8a4f292cadb9921e26bdba990658658621bba337669f1cbf2e7f96fb9d947f2e869882736cb15c7686148c25f030884c637992531d2a6697e5883f023f8608e73fd5ae529cb8da33ea30a22c1550dfeb95d7473de2557a602b7f8b3b5a78d171dd2bfc87ca0eb49047d2431260e51b15a0d4259a23da34dff8411633f950fe4589f36223c367765e1b70de0c810f528f71a2306691e7526dca5e9d4af1e916f373ba758b9be8900165350325ede3fd31f8a913f0211d75f9a31905b3d611041ccc417378a92f566fa7fd673adb68fae829841bdc0c902504096b5378048b1778cb7c3bf888490234ea5be2fe479c89b4fe023b20cfcbcca404ffb275960c03d2ac94506b17bcaf71b99572f7f16e50aa722408082acbb782233672597140e007ace7db87787e5dd824a5367f5ec358f48623bc32240119dc762204a83ac5270b0e05a75514faf1b2bd3874c4d5740fcc3f6a349305530984948d01bc5b2db9e518b32532951034da9eb195c9634d4685a596f370591a81e096f121bf01ffd9ae15ea67cfea13d0bf61252663d70e3182c57b1f66f3245ee81a8045b320b52f9654d7253146cc5766255fd63dc56c6b3daf218063e7b2642c401c706b6cbdc4df26dcbcb220743d668fdc7cd5860ff04278c185ab8e7939cbaf5ec78f617a0ae0e48c2cff34bcdbebc6ce0f7d3694223239cb3fd486a2667d9191959d3b42d203e6b017187fc76bb3751bad5bb48ac7c10de165caaecc5a8a91b64ae2fe6055c88c46c653462c1014 dst=f4a1e38da2d2dee549d1bc4c986f6fc0e37ac3d64053c293c99db3a5d061be5c9ae2432838832c76008c662364e3ed8a459ad7ff2111567e786577609973b3a754529d25b696716edee2d6d0fbe58d466796910f4741cd8d66d8866586a25fa9c3562d352f7c764f9874d890689e615d50abd22ba5a4a4652596679db8aa087be3dc13d58adca60e806039a9a670737d6a83ed64ce54e031662d5267d12bb75fbaae9d9fae4821a6e1ad6d5458a27d6ac8566e95962f07133cfa5a7ac69ddaced982a200299ac6008e7ae600bc860f609a5c91e101805c863ff88a63f6cd11275ec3008d66451add16e07ed25d7388348a6d1825923f844a6272a468c8ff0340406486266e5ac514ff2f8e2ebf5dddc43d742be8ee3caa58d014b4ae9c81fa4c3cfc6195f63c90b24cb6332025ba3d6932b39ecfa15f44cf9a2065b80aa543c6c89116760febb006ce700c5c6713e6bcc44a0108dbf2c1801fe436355d8dcc990f1f27ef2f28fa89f2b1cd031f24f9f6cfaa74d3ceaf07dbeecc216a0741630770b185ea29e948f409c08044a1717ae6b7f639456e466261997ac1f0bf3bbde9cf0544259715d5136719d4a287ed4ded5f06b847785782aab8c155b4826b74a9938c9d33d38a43c8656a19f4ad023d0032667b93687b795fe4adc2f78d350249a86dee7aff1798065f964766368ef9a91d5731bb803abe41bd788e4f636fc95b7e82b634fe803dd7b6b5f67685e2130692cbad22c7142e21e494e7a4cd660c0807589b6e787f0057cf1065f743c301c9866be501077b07e500a69c34d4d8f30abc31650cd9c010b7112775125f6c1e367293f463ced6ed8abc872190c8fa8cb2980301c452e3053ceaadac400888a72955521a2a6d7ee71dc6438c9d3c72c7e21a79801ed57cd73ecb883352b53bc00eb06db808fbc260c1d21d9b94075c771447ef177b1c14e32926d5d96a1d186de7885b568752e527ac9488ad0344475452a5791f0ba227ea7f76e010003e2a9a4a67499e020f1d702ac82dc6ca5137fc3c40db13d5a82713d4362eecde59ee16605a1660a99694d2992de98d1fd3a3ef06a78f96b33176e6d1e8762924f35591e7f3568d820b69496b84ce4e8ab0779077efc56c53056d50330fa12345d5c5a23147513d6359af33289520f9ea131229ecaf5d7d38b15aa3c934d0dc080c17c524f104abf92f6b54692a58226f6a47e45302edd7b8847c947ae555fb88e99956390d1d35c4fd98d3de1224019e6a5dd43087c0aafc92083c3cb0b6c934020b987d3d005e19fa243c4a1e6271510911eb9b63d34a03b525191e2bb033d02ea4b292a7c7cc1f20f27d82262af2b4839202413dd8329f86f20b3fef30cc738c0daeaff33c4cd32dd9eb7205c4a9495582d65f4035fd77687d59d5975aca887c637a9c51e0cb04a4a23b1897ac5ce644fa07cb
raw 5 mc op=1 size=8 mode=20 stride=9 src_off=20 seed=5005 src=2c40c8ef0ceaaffca01cb138cdbbc8523e63ccfb6a80ea2796879dd2c4c74c68bf5ed9fbc34ab3e265ac5071c3b406e01db9b396598bb66519fb1977671cf4f01ace6790797eb8ccbf3e752e7f9f97f91ede165ac9676aa1aeafe0555ce8c418841ccca595a03974db01a5b21ec773b1f0c149f128af1c662a74b1a2073890069819d51b114e66b9bae55ca6cc7ac7c09a9512ee7a83956538dd40f8e21c5d8446dac5b378a9229f2fa10615cf0cf48174d1adc3588653725642375379a96700d0b85014ef56064be2af086d7bd28ff42c31cac9ece08888d6c031156df71c8bce51a0c729805e09504db7823c2760bdc2b28c3df73c1ac2de37bf03722321dc2a84523b71d32a48c97d5d8b8f6a65248d998a3fcbcba462684b6546524d4a4c257877c3a4811c9a7006392409fdcf14346cd1d3523e72cb43639c6de89ba5d95195969534409eb53f707e4c5047021eb6f7dee105cf878811abd06725336f249589a7ca274acb76010b52661db297756448a635f63898444715628b0e441b742d441762165b74da57e8cf3a40ad5bf1e2b28f80c7b910d13153a691bcfd50b2a7fbc93e2fb51b04b4dd04f29caa500d29cc7757b0160d22ebdee4975c94e96de8271225341efa3c6185f31e271faaea8872ab317e96605269f1591e2d40f5d52586bac17adffbeb793d92b1ec89d14a9fc2ef6b8f048f9d718e360b853eb7c1ea1900a1ebc6bfa1ee27cc030964649762207b44d7b1d5639c779ea8cccfa6aa1724953604259910832a80cfb13332dc1c33fae2de6f1f295936a9a37f366daede309ed6d8d19210d0ef7f342c7e41c86ae48b4dc0960e99e915660b2fbeea8fc60bb4be0c23669a42e490b5d2cec9b03d65c3702c02fa7e6425d35780b231b3acc6e609d9f984cf183c6e3a14b1388bd927a71c6513ebcab33ae5602b638823bdb5b4bc0db510f067ecc70e73bc2ff4d8e2b40645aba09294ec8562fc246b8e7d7214bb0a3be36417af3de08783812c2790d9c635338b0e9a978f01d5508845c4da70d2c6f787b7e50367c4faa3391708717ad73795d19b2b5cd33faa42c23dbc0da3aecad43e965f29cf308ab8933c0f086e9bdc424db9811d1688835b3012e47101e23445fbd5eb28f4010b6600c7251bff554e2c8c0ea98411a87d001dff10af4fe5b53f656bc1c947746353258889b7ef2e48cdd16387fc6fd1c99808e867b3c50f933cd972ec9b302f8d2adaf2ca296f321a1e10a4d0b4d197ac91a45264b012a1a83967294ef0093797992e1ece052952a69ff5e20fa3ccf47e5bd766d61956bb62b8d2f299de20f9a45360c6cf2236616555dd51a17ee846ac6bbdf3e1a82865c2bf9256573eb743ea0ee54c599b261863c6d94bb9c3a14db638a46bfb5b90895dd6d4fde3af0649b58567b34ecffd133fffb14c5db16730314010e2 dst=aca438ae784f9ec26d8244a76f90e0c0a4608aaf607f9dd1983da06aa162ad3ea9918a59a0ad2f78905eb24d679b43748b6ebec4ab8768359079c6366a3285876341847e64bbb4576210a79e46d77dec627ed815ef829f773a70bd4844d297bfc891a94f0ea5f48c514101649dd69acb5ca47c0c109aac45dbd32fdbe3f242e1a7126bb9d52ceb7748146fc119730c3a135ce4b1d96ffea7939c2cdf06f70b0b44377fce7ed02f9c99c1de437e7eb4145f9dcbf7622493f060a3ddd2ba76ae2d62db1cb4aab8d8a06e4131d7a1cfa6d96ea260b857611b9a14845f941f081ad71919eb76908db14fc3523ed16e402cadc0eb48aff752fd41569dc26c6b48723fd4540902f87d3b976776cfe8e4b0c3582c39997d16a554a79e150a02e6d80c405331072b4039aa8c00f3a43814001c46d995dea61c8fecb03cd23063ed5b7456a797eca65af6e46304d36e4025191a86464a189204c6486552812002f07b68a439b5300ecc6f8778c1e4d4e353e4d9cc44e5b98d5e879df2d691bab374e4dbf0c3fbc0e1afe0e24a56b97068ec4fa36ff63ba9c94e92d7a99238d4b01247f5a3551fff82b10cf97bb8a7d17c524efa6dd86344598b2891fe236c359576570fca5119c237143884d2aec8792cfcd69463b6b659356113208afde99a6561cfba197026512aad2cef3bd5fadfec75e35897b0d62b3aaf9e870a6631b384a869b8e4bcc86b69e63859c29ee06c945c7365f03da37128ea97825f778724bb33e7ff2694c341e6bc2c979d4bdf805f62890afa254757a318537d8c1ff28739ff0dbb7cab217879c25f3120f6226deb502acce4852a7d33d7aa9cbc203f678e1ca44b28092f29db1da862c88a96783efe616683d0fef64654f6b43b10ff44afb078410f097de3aa86671b32c8eeddbc5d3ec24ec9b4492b55174e79598494f6f35a64bc59e0a6694b7cff22449fca336fd204608a8371162f71aa0c3ae7bf20311eb05cfe72e87e4f4d667e66e362d14a357e7b80e8df1fd0ecb7adc405214fcc9d54c24e90923405c45c516ab9ba2a197fbb006c9f7544b7f21e37de7c0a0737b3b162f4db02b8794ea1ca60e3dd341bd176f964ae8b64f87437ac41b2bf33fc425f56f038091d48dcaa3c2de7ca4ca24da211d15bed4339e510307dcd781eb72c2a5e95cfed59a3e59c1e880e732f161963986f30d98bb83c6c0df3bb627b195c0fd9890e664651625609fe66be03ef60118251fd03c643f5bfafd92b9d5fe7bd42cec9a6a3a3aacf66beefc3864dbf4f3b65dad592663e1035a73a923d43f8412ae7a28b44139d30111f8fb999fa261ba07fc40f23bea010abaaf3264c043bda6172b9f8601aaa094e32e7a3b958dcf935af1d45c307f6fcb390b7e5c4e3af83b76004697e24e963ca22d19f9e1bab2424794658f85e606092570d8e988769382e47
raw 6 ch op=0 tab=0 h=8 x=3 y=5 stride=16 src_off=18 seed=5006 src=2d5778f8b6a91de6222b25e8c7af02c9656718de1b109539b4f836979366e390b6fa3ee89e1c99072090e0ff5db36c9e6a14e472665381cf108b681c0cabf4176d7721ca3f2a654f19e9b9bff67a99cde1f236fb2c582d5d495c73606eb4520aa5b2a59ef625a2afb99ef8f157a9fe65ef9137afbbbb7db01cbd80a9afb1738fd56414568174784c506d28d6277d9026de51d1bcc32c5bc6ec57feb0aa684f8396197dd90391107fd2671722f3c6cd891a6bb6435a72b1d1bd239ca21c336476a931b200050d99d5d5f1dafb2ce7b3b535e65957f96372393a715120a900b4abf0e0499b7088470e97c5c6fc26d7c789e1a2f2007ded9199b1e55441d54fc41a712e9c6b95b94e20f7ef783718230e97fa517d3c281108bf1375238d0c389f7058f7c826276cea3379d0cd2c1fea16247a79bbfb9ee3d2aef66d7f029c62d00cf2ecb0793d7f5aa5441ee9d53ce0ee2c84742f20ea8cf09e946b6d12b70d6b03b491fa0052e5e00524e2339d534c295b5b712286794867f9cb6436a1740a041b343e104e46a4c21a8a7956622c0bde1469709ff71b683f5e1c9d680accbeb5d12c1e20ea5cd74bdc88944279738baa6c3b4a7634065185a0adb3d2199e231b567b331c4e3bacca78d73828a8b9d0ac2d81a73cf2d37c49c649948a10adc6588c2450bae9ee67904fd2bf812c727386d60f0648da8074a00b5c84eaa49ecb120b4e1d741ce55df6f679d507b3f69e6297e0b9b7876edba2def8198dfffce572214417883ff3fa5435717cb9628111ea580ee6698962666ce1d44056be355e26cb748ef89b50bc0a0a000adace34214eb2dd88016786dd1eec49366af39b165fc072a68b6f96377aa61226f10413b441f3af6ce897661cde0a55903023657cd365f357c9eec50f0b6d38cfca840646fb1c0e344986f415d3789a345747ad96bad8d36d023d3f0127f8a5557340dae838e4a758169486cb2aab5d5dcfcd71ffd4e811894678cedb3d15315d3fa03f3c37b54a210117d459134a899bcd9693e46119cf1e6ead9b7fbfc358e1c680c97abbacedac8256fce9c32eaad1cbf8db0726a3547511dd36e42439392fe22ef16e0c9ba7eed78e7fbe7367f43686bbf1bd6e710baa8f009216e6de98e6b36f1278f609b6aafeef422b60383b55fd1f65f0062583ad090007318451ddfc9b796d8bc82f7b7cbc9d909ac818f90d78d3a91d3f116e4265bc506a816114bb42f8262f56fc7ad29ab21487f2b24c917dfd1257f03da3014e058c076214ecbf920c4680f7105deee239e08226e4f76adc37dc4270671d5731a23e61b3a3bafabb47b92d87c2efe6a5336a30b0c25e71a48e24199ffcfc83414d4eea027975b12fb24f79651c22a4b7948b4ae1928bd62a83eda9dd22809b73b60721e23ab87da6c7bc3e75db0ae7b0447f9d0dd02d1c090c1c5510b0 dst=73b74d4868317baec54b1b7799e51e73a391645b885b4390951a1c937e10a2328287464e755758b67e5ccc24626f4c0874a53a454a4b5990b9fb84f4be6680e895b87f4f80908b9e6b463ea577706e747bb8b486998e79b0323fa88171741cc641839487775e5a72b8f135481d0f78468e9d855379a2937d3fb92f000ceb6b74d48baf632cd9d8e0359bbfc97c08e2bee5ed77e16dff4972c19007aae911e64e9a2bbfe8e74700ac56d52a5e9faaa7d5a24333e042cf28b53e3e602c47c08c63cb721b9e4b282a77318408ae78d9463296816e3987a1c271e094b1a74865de77c815dbd5c19d098384e131d3db0dc334f704e0759be08bc274b4b2b2f203e104199dd7ce1ade5345ae7ac05d7f52a6ed1bff06113e0dfdf66d165f55302e1e336965aec08935c465b32f14510247fa2381781f7c96be9391df84fb0ed011a4e6859ec2d6a50218c03a36d124e31f4f50c9492f1c2c9bcf49861e09cf846904b0624b392d69b514689018dcc387a3b8a1b821ff48ee60340abe5754fce28854d91545fcd935d87da1a3b2618d362eccf936811a4d2dde4bf18af6e77065532c5dda39bbdfcc031de40835cf551dafa8ed51bfd06b9df9a1538f1615766b44abeb0fa5e63a54e5c5ddf726d9634babeac7390736d759acc7b5172672d2366972e937dfb5d95b42456f4c5f7772b439b786435524b9de0150d40febd7b9ed63a76df90e219dcef075ae850ce3b23205b6dbe87c352d0c1ad59d0b7961d39968f244202fe75e01d92fe2c7af9bc6814e122cc422ca452a2bf3333e3e713e2a4282ee9a118be6abfd5289db1d64c540e87b9299c20604e07e4bee84f8ad8c714e099d7a5a52f2e86ec0532a7f453bf53b24dd4aa9d2623b6e815959bafcc1247ebb3cf780463637525f26c65387270642c58ee2fada4dae6c3d32e1eb8e58df5852646cd135587be41b1a6269bbfcc18d9ada8cab8da50dfe2c6ddf47d13e1ff50c66586cb2f2fb73e27c56e6b4a3563f62ac9986203d92bbff2fbfdd7cd44603ab475c4611936361a6ce9e458776da1160a17f298bdfd95169d58f0f87f09bc473bd41276ebcc2265dc3d9519145434e5c0cd6068a46e47f25ecfe9530db480c2e36f1aaa7e68b4b03464b2c715370d5a2f15a649c24191bed39657af7525c472bd07b415c7996709672dc4b09571f1b010dee5c061c410d83b1bc1ea287c872395f112ef5d41e4719991878817ef526cdcb94ddd1c88853ab80a133391f631db06d0a8b9c4bc29791402fcf43667c94dd4e77a9c7b281fc2e0556c10a34e7706833e1443e22853a0a1ff3c2fe231e928d6ce256795d202dd9d2c022a553f323bfa435188d95cf209124de16a73c2ce5bcaf474f3b3cc01f7aaf6a06e07d09849761c99c00d26a4a3b6f0be372addae5ce553bd025b71c1fe9968271d4298e7555c4
raw 7 ch op=1 tab=1 h=4 x=7 y=7 stride=8 src_off=10 seed=5007 src=2d6e270261688bd1a4399997c2a23d408d6b65c1cca0414bd269d05b630479b8ad95a4d479ee7f2ddc746f8ef8b3d25cb66e154f731b4c38071cb6c1b23af43fc01fdb0505d512d37393fd4f6d559ba1a406579c9049f01ae409056b817fe0fcc6487d9756a90beb973c4b30908b8818ef60256d4ec6dffb0f0750b0582a561911b05392f1998ae0e6f6f4078180598d230e908b0cd62027a0d0bc6872b44182e75836ff8e7afd60742e282f1880a690c104bec25c5d102f250302f0bfbe61ec83aa15ed1bc32c5ec934ac89ddfbd8753d9be7e405e65cea9f22712ce4084cca126ff36eb88f2f13df3cd6770f872d54009257c3039f086f8492e97f387c6859b8d8e69abaa073f8266092e2a0dcb8096609703984586c1bbe9fe1d4c722f3958a77198aaa57b9cc819a603435d75e35c086a523eb883291a9776298512afc409443cb5d46be169448cb545e2979da3a51f28060cf4959b4182b0abd4ae767e1d3994e367e80f49547b814d389e7bb41539a9ed6fc5835ae4eb30ab8dacfedc23a380a3b76ed105bbc09de8b18696137f12fae6d6f176dec07e82983dc7e19f0b041789789f87bb55c4a80004a6c04cb4cc775125b8dfc1e6f88bf9be1b24d3e0e3e2778423a9ab54deb5e334b81ad7179dbcdb42962313b2837bb012d4dbc422319ba1162ee26b42b4170a7f85d3b618049a24972e4b07a477a9e3cb7576d56b222e898e0f42d4b05834163e2d860985d51f4c906066f5955bb7d552bfb3f98710b7c48e2cf0f5b5fcff1f450efa2d50099d831e75db99a504a03daea86dfe90bec535fc7a881052f2534683cc45b9c4f2b77804c232f40aa576edb076dd4f01d416121204a8eb1e3685254549ab93621720dbda136c29547fa8dee4a4574173ae8acd2b026920b586125cef9dbbeae4442ecef8317ba26812dc92e2fcaec8ce9254fbf724e3d00e3bd1f72421441d476cf7722c7ecb3c526ce1937e5da3d42a4a07936917b97c54b0b4160f8f4ec3d6db12868737f9b85779e0c2b52793aedda626c887008f6d0cac0253c99523d41d2e88bd4c13eb5c12a46c3b00ccc8b08ecdd7e0da2f509dc1234f62c572586fb40d34080213b9a15674ef5ee601eadd132e21c1ff1e6d1e844a472dd188bed4c4739fd88362a3362cc25ea954ddff04af5aac21c5a23a337f930ef7d77c46cd76e428a0cd768c0cd6b1e80d488a2773a74d005680d9829513bdb54c1c035d2052b7bc4310eefd4c0c96e2a63781c3c29e2528a696fd45eff8a8f1be0f667c102ebd79b201a6457e7df31ec7939290a6765940c881a0b9553db175695ce07aebd0eaa14046e0b83331b6360d59cc88105165e5a36da14729d9324a721b4e5e4ebeaad470fb2cfe8da5ee8b4b9231b16d906db56e4b06def768e4b4746c3f68204c6ff6275c03c6854fe86aae90869117e dst=74b1cf2ad13459b94839125acf547944d050b57ca7853c5eabe3acbb351d8d519c8d491ea62d518301a834fe5e3a8faa65f46539a980eefaed9965da4bc57c74230d69a4ccc0cc3a737cd4ada80a5ffc7dc60a133fa65d6d2b0f92ba9d15a1cda9d58a1c14f814831fa2692c9d4857c03e4411431215bc3fa39f2f2535e394070104f30d8387c54922220fd1de9db843b67e0a100290933def83e274cc2bc290f11efe0251bed1bc12e9757ac0d69a95e5e99bc8217bbd791cd9e486d40a6a9934091b88eb977c4ef5c7df844fe4e68abf5f7bbab7e06948aba503ba71c3a1187711cb34f3ad61b8467125d547db5abb2d1d783c3e6e194293cba2f879be4fc85ee6a59a3d3f6cf2f67eb2d21bf489820bc573a56676a6463b16b5a97a8530267f9a5556d232de3e676c8569f08dd900295b5f5310ee3b728236c6b9b3c7d57564a59806f00d4c1d70993308a12583194c4946a6556f562ebabbf39c1757a1bb8be2414c06fca0575f4be3a3bb6297762c5d44027e38ca21a61ced454f2bccc2689038d0bbcf17f7f0aa51b1810cf58276c68ad00c2ac03982b4fb2fb85f64175f53763ce6f9424c59c2cd2fe711556dca1c5c7db0cab1a7fac0f5585f30470ccd310b3e959306e84184399b9980412bbd57147952446de030634a400a032ab9fe97198808589ca4c2c30ff9f48f1674d6d41d380d64189db9a4fbee315d96f63754d6d2b6a891996c3859d0099607c59355f9332e9d29db9e6c9deaffe9e663ac9a8ed64587c727447fb72da0131a5d63fe3ce73b036ada5d8a5b4354764a6089019e52949c73f2bf185c9e31a62941ac5a8fd4e952fa21e8b1f389c5f8c713eb857a09b3331ddfca691138eb14e237c555ae7f22e64e77a375b4d498843568e684a9c2e83ca41ac4b83191af45c8cefb416a7008c12ceb685387bbcb56400c7fc2c446aa4b37138033acc5144730538ed3a834eb8aafcd85a7e35c0ccc6871b1667b66a7985e7b46e90674634a45ddb324615b538a46b2bbb4d75ac06902cc6bfc90f2c1feef4bd2d055c29aa3054192b2a079faafb5733fa205d9ffd435198e72dac10bfe19bc51be46556bca421e475e8829d18a132dbb78a18395d7fd15f21d44afcfba5d4f6971185a3d5da2d1e46d4b05f951ca424d27768601622b4261b3cc9989fb90c730899f7f281da0816c8834aecadf9b558481e193778764e6984f8563eb2ddb29328943f9fbed8914d8bd9fc9ceb09751683bd5e0e07d1e0b4b7195f2d95fbbc26edb007f38d88037137efbffc5e8286371f0d626d69fa77f20fc37326d45022058cb644c15097a59009ecffca14a06fa8d1efea2ab6c1ed5b138bb10f337d417d68994217bd143b07158b370894242cd1d28fc17638577628dd0817fec30abbc4528474009a6773230495210d8dd3fd5f75310cab3b37c40
raw 8 ctx op=0 size=0 mode=0 stride=16 src_off=34 seed=5008 src=2d85d60b0c28fabb27480e46bc9677b8b46fb1a47d30ec5ef0da691f32a210dfa3300ac055c165529758fe1c92b3371a02c9472b80e317a1feac046658c9f46713c89540cb81be57ce3d41e0e42f9d75671b773df439b2d780b69877944b6eeee8df5690b72e752775d99d6fc96d12ccee30132be1d24045015120b700a339a24efb92cd61bf9b737d7ec037dc8322f468ca4f5a5480e688544a7a20390133823898ee251962eb4017f43a3c3d3a7f98689dc7425d496e8e8ce4683f62485f625c2277d93179bfe8bc777e168f10fc3646517571116a469b04d291371f11e3ea34fe9c42ff97171726b4e6f1f93793201f82bd8689507f4558407ebd9ba80c97fe8130c9df8697d054d1ad8d2995617cd3c16336e09ed07869ca9f1b810c47b9bdf66aed2e4287668964f33c4cc4a6450693904b382d92745c81452e06f22774359ae6414ffdd2834d79bee71613c7481f6fd2a0b406c3ca9beba768dcc163bff2a2a26ca91c09246a8ff50ac0814d274ac31a277e680463d202decf3f95d66941320327a6365e9bef9965b303c7e45a79eebde4c3c69c79f232eafcec3e7e0f3465cf43b51aab8d3000bd87214d5e295e4575efb1c8749c315dac1d24417f27a14a32a149c86af2c39e93bddd32afb472105e757f481aaf07daecf3add41ff922e3ba38d775bc1883c25e227d47f0ecf08cfbb86454c0e9317052d5d0e4c8a116265c14da8a64a090317b13cf125e98daea300b9d313cd5b15e6dac5b110b0f9eff6f51d1a4c9804c222a8620cd5a51f24d47d86b540752cc54b0f59fae9906a14aad243f94f9005f408f0245676786c2ceed9a12693f930a7971c373c54921c8dc37d2aa5ea2bdb4aab3a395813078947933e3db4fa6213865ebba2f0f16ca82798fb79c3c18a979f48118ec70813f79508e581218a2d569263a15b1fe1e41ffde9c41a49b54082125cba4a93f4bc44545d9b0080c3cdeef3e63a15ab5a69b38b7abf3551af07564b94420b0ada2c690424fb911a523c166a24bc0100d13c1e5a7696345902edc3d9f84f86829bfd6b72393538693a754a9bbbb683d90f06d8445ec3c0e06ef7eeb3a092abddcff5bd8b9aa73c4b7c0c3da666422cf80eb31581ba93d50b7bdf1f062324b1f9de38ed8c7fc212a2a068c5df6d60b35cfd97067a87c38ac15c31d1463438280fc107f6007587b1e35b783dd2f89d66727af627b5ea415c9c6d04062fb658a593b4e0fdb24eeb10858b6ce454bd6c8dee2881521a3c6cc52a15aeb295ea5b4a54e8af479c05407544688eac7f8fbbb9710a367acd2e76ff6b47603fb34f1e4e4e1d5b82e6e83d673e656a4d8561c1d1476630e3139731e663fe2c1b1981f90185164bbb2b7d88bda53ef2130fb3eee5a8c4f908c1a3a1159b8fdb36419e8c4caaf8f2d821715a601dbc4d8cef14bc6f37d114b dst=0ac055c165529758fe1c92b3371a02c9472b80e317a1feac046658c9f46713c89540cb81be57ce3d41e0e42f9d75671b773df439b2d780b69877944b6eeee8df5690b72e752775d99d6fc96d12ccee30132be1d24045015120b700a339a24efb92cd61bf9b737d7ec037dc8322f468ca4f5a5480e688544a7a20390133823898ee251962eb4017f43a3c3d3a7f98689dc7425d496e8e8ce4683f62485f625c2277d93179bfe8bc777e168f10fc3646517571116a469b04d291371f11e3ea34fe9c42ff97171726b4e6f1f93793201f82bd8689507f4558407ebd9ba80c97fe8130c9df8697d054d1ad8d2995617cd3c16336e09ed07869ca9f1b810c47b9bdf6a32f736660a084a03d83a348b6976c16fa8be03a8ede50950a170afcc4dc421a95cffbeb1c2ff8171aa8f681ded3b7ddd03ea02a8b1de25325e79164957e050542ab6e363b18807aa7fd96ec5f2bb8e3cf495d307d43dc12ed58dc69ab453dc7b5784a6ca4432d472d7feb83ef21764ba09889bd0f1060398fe1868ebdcf45aabada74c841c6b14e3ea342d6cbeb1f0bb60cfa54eb7634817a720eef0a6b9bd1e56c329900f066b4aa50ca08b27203ed4379e88fc39bc1fc656ad539541de32d8bbe3041d54146f38ae299d2e855988f40a7f11b4bdd140b49a022aedf9de289c6507c38b66ef2d83827a77f33e57563695316b73bc8e166625d1f237656857f749a8b079d60ad845463cfeee02858af3e2dbd3951207c18315fda01656ad9813805344e8a345f6dc04ed294bfd9228f02daae894cdbe0817cd646487fab11d177f1b1bf7d3a935aa41454772264d7efbff218a5f126a9534b69388719a285895cb0a3217ff87b6b6a52de35e1eda0923f018a9b0a5e1b96ec306ce60d8aaf95d4880b4e9827e80ec21edbfb5849cb0e1388fb9361171aa4f0ba801db7542eb492b35335d9b3540b9efd9d8e6601c6cd90fbc4c3c817312d2b07f57afaa2c47b0b6044d954bed97a37ec57466f54290eccc3a27814598d35b78c32df3bce595279b20f511e9c38c7055b220e5a34aae2a43cb6141c0d0011f03482c263e4f675dbbe46c654d6d5b6ca2cfa6593472830b9b6860bbe95016e785c122be1a2ccf4f390e1781229b75987b6bf610ae5a2b16d76fbe5d987a74a34d4f5baa57d2cb447253bba7c868a1b84c636a7311f3ef5eab5624053b0b2fa4de4219f269d8e6c207014f1b8129eb94c9b067401b4455d1b9e6dcb140e8422304371a05cdd8ca98c578e9af126e644ade8bd98f51c2220b052304c08d321c08d1fa217c5cee5cb5fb53141554ffb21bcd4c9760d7f67461de6259b216834235a1a58f264b47c072d58e88b174d1709cefb8105cbbdcab09b612aa552650aecd04917b1bc8658635103032d6d161c097f6d1bd23867210e25c1806a949c96146d364b6cd9f1a3bd
raw 9 ctx op=1 size=1 mode=5 stride=8 src_off=18 seed=5009 src=2d9d8515b6e768a6a95782f6b68ab12fdb73fe872dc098700e4c03e40140a6079acb6fac30934b78533b8dab2db39dd84e2478078dabe20af63d520bfd58f48f67704f7a912d6bdb28e885715c0a9f492a2f97de582a75931b632b82a617fce109752f8a17b2de635377f0ad02509d7fed0001e974dea28ff49bf0bda81c1c2b8a46d009d1e5ad0613078c673686eb5bac860f299d29ace907c438d8014d258189d7a74aa44bd921babb4b4961f458a00e36cfc25f35cdecf4c4ce8e05d25cd7359bdac6472f5271afb950a4402420f74f0604fe1eed304b6983b1435b1a7b0a568d4515469fff1c6d2cf56ce3e7f9eb3f7223490f01f61b2bed14fcfdd4b0d5452b7af8036cbca78242c738b14e0aef407955343ce534d514f45d623cf69bddef75bb50b12d55ff922e874462b2ed554b9f7a7385d2f2560f8b28c4baba52a7d6f10025583c8e725226297003acb355ecec23e09ac32ce01eab43136f9b5f9e11aaf6a1d4b71db48d65d640f61cde0d42ec96780178d3185550b2e6a55bbf0f472cfc14d67faddc2229ecdcef25677d00accc5a1675ca07dd7cab75fcfee32eb88826efe23cdb6504b6fb0ef82eb8886fc274cc0703ec1af3339a9f67cfb11034553ccb4f563a2f3951c9486fe2b1f86a45f037d42e0323e67c1ce52d5b82b022acba604bfd517ddc444d9c0331a57761d0542756c4d0571c66066ee97123ec7a2bd08fd5219af61be0b5c3bb4c5c9857826d4e355c09500e005d028b27d786ccf2625ac17984a53a756219efab12cde400b67ff04b540a485e5d1155d6522437a908e8b78070fa8f5be99d4d0a746f347163b4d9b04fe76a9a75abdf1cbd5173770d843472b6c884ec13f2d667a8bb0680580a16698aac2ad0488614d9b77cc90b729c88539f479986dd62df0544d1af5d31c1a11a89835020acfc323250f61696eac3d7e76b115f8d76d6106b54b414bb3a3e492dc5f8b8afad0bce900ff5cbcdddb019ba4a257e6646e16865574eb4d3770ab0ccaafd54a58955cfa1ec95f0eb673e1a1965e8b07de3b43801416b9c5f9bd14ce799e82830b3206f5554d21dad596b7a16d521c4401c28249279ba709f13656633e6714d7fd3553de12a907f54365bae88a8fa9c20f1b926b0dad16a56fbbb1e29d9b6efc7c3811dbfc295daa63654fe08e203309697868a35b42753cd25ea6502af384f4191d847abe68b81ec44c186f4782f891b7753f341ca188bce183002c198dcc128822e44a7d40160f40130366e55d6c72e2e89553654e607a90dee8e29b8ecafbf0bfef5f73d68f30fc155d25d58b31c518c32f9bbfcb44e32f2a778c129159548d8648c2546174c148c06f26a52e5cf0b98ff7dbce48a7bc0690601d7f669030ec82491fd8848115a1d3e03040aef3ae78843d1689d563e2fc8d74179205c9f5beda2de911219 dst=9b968c62664b4486928a6fb14f3567c0b9b1334d4b87658757717ad5a86666654d6d5ed0bc60a46820585d8d93af3dc2479839737b7c4ece76ae2d7075624b670df95af97ee4b31d85e801bc0a3d410b970f3b118fca1b621baf672cf658abdc8a196ce91a4b3479ec03d1f49db914b520e4a57a1591cc386b6b2f6f86d5e62e5bf77c6230e29f1bfd2fb0e1a2c7654c59a030702bb128d44a699709935e78149f057d3623ad72dc8b110db0032e81176b356a98e1d1e803d710eb39ef9d26040638195d2c7621fd7b4e8e32fcf8263c101c96bd185fb7f642c6a8e1c27f2859d609aaf156cd1121c9910cd8207688c89950a9c9868a3644cff8828587352c51e877413283029c4e848794bd52394fabe9504dceb647f9e4d81860500e33540dac03a281652b12f1cee5669acd1996ba7821e001054d8a35c8995c0f7834369521b244668624b4d8dd60f8d01d31ecad514974baa61763f721f5c6353e33dad2de0e538b4189b936fcb3f26324e0552115d4cf779fe8f75077a620d72b73bd930c24b0bfc6be4ca48b9c32fa16c94894f6526ad8cac1a8c9732f21af5d77d28b6a86eef61be78a1cfbdec8e27dd3b16dbcd574a1d66dd050d114b51b48097e4e484a544516ef87fed33ff90a3629eef2c4f7cfbc4475bb3662ddfa1bb4379a598d09e0e76484480dae8b3f05733ad451fcd210366a2baa2f0b174358ba507408b2e0413c8518c9703b8f450db7baa99ae906813f73a2d056c4521619cbebcc9fc471dac6cee1f7b23c1eedfbde9e2ac0a1b6212b5db356289b23304daae0d94366e1c42c66d9b4c3890f4c511222859dd289a075fafa5885af227e856d4c44ffcddbcb384abed8f60a3baa32d7c65fecbaac66b8f1d6e8b436ec24f8819029c1c38b6eda49122c03c0838565014ccd4e2cce8cb5ba6c095d7721797fa3511c5ca4a4e224091b7003bdc78e57b8bb5d469223df52a6a3b48ed1660798e7792085645a0e4d00e3557827f0a9177b5f0c3ee561e396d528d5b7b2648e64b534b0d788688eb07c39824439e6f0591bc64f82b7c5ccaf3d6b4cafa1c7ffaac7f4b8d1280ab2cb9cae91af4299ae76bcc30e422a0e84edaa9feeaf363f83d42d6c9bd3f4027f4155981163a5fc6668d76da291f77faac6b9be84531c8274ee4a982d262d97abda6f118470d804cccf3b20dd6a68e190d1dc82ca9e164661abd5b2b9f3a790a38085f8604965adc9ef077b00a65f7e3bcd5a6b70f4f74b0d61d83dfa48ce3d874108ee10c6edf479b1b260c4084d2665984cbf1a1ea94e6e09b5fe24179e6e2b513d5af32120dd2f9f04f655333b2d7c3aa185614b2716b1411cfddb38a97816063b645afbc66e6eea1ba950b0c56aa2d91b88d20b836b334c16873864153784dbeffd8d56b9b1f0656728cbea1a39adc3505aed53e218870dfe2fca39"#;

// ------------------------------------------------------------------ helpers

/// `fill_case` from the C harness: one 32-bit LCG stream fills `src`
/// first, then `dst` (high byte per step).
fn fill_case(src: &mut [u8], dst: &mut [u8], seed: u32) {
    let mut s = seed;
    for b in src.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (s >> 24) as u8;
    }
    for b in dst.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (s >> 24) as u8;
    }
}

/// FNV-1a 64, as in the C harness (`0xcbf29ce484222325` offset basis,
/// `0x100000001b3` prime; verified against the standard empty/`a`/`abc`
/// check vectors).
fn fnv1a(p: &[u8]) -> u64 {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in p {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// Parsed `key=value` parameters of one transcript line.
struct Params(HashMap<String, i32>);

impl Params {
    fn get(&self, key: &str) -> i32 {
        *self.0.get(key).unwrap_or_else(|| panic!("missing parameter {key}"))
    }
}

/// Run one kernel on `src`/`dst` (already LCG-filled by the caller).
/// `dir`: 0=h 1=v 2=hv 3=hhv 4=hvv 5=hhvv; `mode`: the `mcXY` label as a
/// decimal (10, 20, 1, 2, 11, 12, 21, 22).
#[allow(clippy::too_many_arguments)]
fn run_kernel(kind: &str, p: &Params, src: &[u8], dst: &mut [u8]) {
    match kind {
        "lp" => {
            let op = p.get("op");
            let size = p.get("size");
            let dir = p.get("dir");
            let c1 = p.get("c1");
            let c2 = p.get("c2");
            let stride = p.get("stride") as isize;
            let src_off = p.get("src_off") as usize;
            match (op, size, dir) {
                (0, 8, 0) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_h_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (0, 8, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_v_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (0, 8, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_hv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 8, 3) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_hhv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 8, 4) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_hvv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 8, 5) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_hhvv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 16, 0) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_h_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (0, 16, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_v_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (0, 16, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_hv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 16, 3) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_hhv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 16, 4) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_hvv_lowpass(dst, 0, stride, src, src_off, stride),
                (0, 16, 5) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_hhvv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 8, 0) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_h_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (1, 8, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_v_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (1, 8, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_hv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 8, 3) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_hhv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 8, 4) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_hvv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 8, 5) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_hhvv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 16, 0) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_h_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (1, 16, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_v_lowpass(dst, 0, stride, src, src_off, stride, c1, c2),
                (1, 16, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_hv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 16, 3) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_hhv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 16, 4) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_hvv_lowpass(dst, 0, stride, src, src_off, stride),
                (1, 16, 5) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_hhvv_lowpass(dst, 0, stride, src, src_off, stride),
                _ => panic!("bad lp params"),
            }
        }
        "mc" => {
            let op = p.get("op");
            let size = p.get("size");
            let mode = p.get("mode");
            let stride = p.get("stride") as isize;
            let src_off = p.get("src_off") as usize;
            let f: fn(&mut [u8], usize, isize, &[u8], usize) = match (op, size, mode) {
                (0, 8, 10) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc10_c,
                (0, 8, 20) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc20_c,
                (0, 8, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc01_c,
                (0, 8, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc02_c,
                (0, 8, 11) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc11_c,
                (0, 8, 12) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc12_c,
                (0, 8, 21) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc21_c,
                (0, 8, 22) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel8_mc22_c,
                (0, 16, 10) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc10_c,
                (0, 16, 20) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc20_c,
                (0, 16, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc01_c,
                (0, 16, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc02_c,
                (0, 16, 11) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc11_c,
                (0, 16, 12) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc12_c,
                (0, 16, 21) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc21_c,
                (0, 16, 22) => rustmpeg_rustmpeg_codecs_video::rv30dsp::put_rv30_tpel16_mc22_c,
                (1, 8, 10) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc10_c,
                (1, 8, 20) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc20_c,
                (1, 8, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc01_c,
                (1, 8, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc02_c,
                (1, 8, 11) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc11_c,
                (1, 8, 12) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc12_c,
                (1, 8, 21) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc21_c,
                (1, 8, 22) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel8_mc22_c,
                (1, 16, 10) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc10_c,
                (1, 16, 20) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc20_c,
                (1, 16, 1) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc01_c,
                (1, 16, 2) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc02_c,
                (1, 16, 11) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc11_c,
                (1, 16, 12) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc12_c,
                (1, 16, 21) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc21_c,
                (1, 16, 22) => rustmpeg_rustmpeg_codecs_video::rv30dsp::avg_rv30_tpel16_mc22_c,
                _ => panic!("bad mc params"),
            };
            f(dst, 0, stride, src, src_off);
        }
        "ch" => {
            let op = p.get("op");
            let tab = p.get("tab") as usize;
            let h = p.get("h");
            let x = p.get("x");
            let y = p.get("y");
            let stride = p.get("stride") as isize;
            let src_off = p.get("src_off") as usize;
            let c = Rv30DspContext::default();
            if op == 0 {
                c.put_chroma_pixels_tab[tab](dst, 0, stride, src, src_off, h, x, y);
            } else {
                c.avg_chroma_pixels_tab[tab](dst, 0, stride, src, src_off, h, x, y);
            }
        }
        "ctx" => {
            let op = p.get("op");
            let size = p.get("size") as usize;
            let mode = p.get("mode") as usize;
            let stride = p.get("stride") as isize;
            let src_off = p.get("src_off") as usize;
            let c = Rv30DspContext::default();
            if op == 0 {
                c.put_pixels_tab[size][mode](dst, 0, stride, src, src_off);
            } else {
                c.avg_pixels_tab[size][mode](dst, 0, stride, src, src_off);
            }
        }
        _ => panic!("bad kind {kind}"),
    }
}

fn exec_transcript_line(line: &str) {
    let mut it = line.split_whitespace();
    let kind = it.next().unwrap();
    let _seq = it.next().unwrap();
    let mut params = HashMap::new();
    let mut want = 0u64;
    for tok in it {
        if let Some(h) = tok.strip_prefix("fnv=") {
            want = u64::from_str_radix(h, 16).unwrap();
        } else {
            let (k, v) = tok.split_once('=').unwrap();
            params.insert(k.to_string(), v.parse::<i32>().unwrap());
        }
    }
    let p = Params(params);
    let seed = p.get("seed") as u32;
    let mut src = vec![0u8; SRC_SIZE];
    let mut dst = vec![0u8; DST_SIZE];
    fill_case(&mut src, &mut dst, seed);
    run_kernel(kind, &p, &src, &mut dst);
    assert_eq!(fnv1a(&dst), want, "transcript mismatch: {line}");
}

/// The 324-case digest transcript must match the C harness byte for byte.
#[test]
fn rv30dsp_matches_c_oracle() {
    let mut checked = 0;
    for line in TRANSCRIPT.lines().filter(|l| !l.trim().is_empty()) {
        exec_transcript_line(line);
        checked += 1;
    }
    assert_eq!(checked, 324, "transcript case count");
}

/// The 10 raw fixtures must match byte for byte.
#[test]
fn rv30dsp_raw_fixtures() {
    let mut checked = 0;
    for line in RAW_FIXTURES.lines().filter(|l| !l.trim().is_empty()) {
        let mut it = line.split_whitespace();
        let _raw = it.next().unwrap();
        let _seq = it.next().unwrap();
        let kind = it.next().unwrap();
        let mut params = HashMap::new();
        let mut src_hex = "";
        let mut dst_hex = "";
        for tok in it {
            if let Some(h) = tok.strip_prefix("src=") {
                src_hex = h;
            } else if let Some(h) = tok.strip_prefix("dst=") {
                dst_hex = h;
            } else {
                let (k, v) = tok.split_once('=').unwrap();
                params.insert(k.to_string(), v.parse::<i32>().unwrap());
            }
        }
        let p = Params(params);
        let seed = p.get("seed") as u32;
        let want_src = unhex(src_hex);
        let want_dst = unhex(dst_hex);
        assert_eq!(want_src.len(), RAW_SIZE, "src size");
        assert_eq!(want_dst.len(), RAW_SIZE, "dst size");

        let mut src = vec![0u8; RAW_SIZE];
        let mut dst = vec![0u8; RAW_SIZE];
        fill_case(&mut src, &mut dst, seed);
        assert_eq!(src, want_src[..], "src fill mismatch ({kind})");
        run_kernel(kind, &p, &src, &mut dst);
        assert_eq!(dst, want_dst[..], "dst mismatch ({kind})");
        checked += 1;
    }
    assert_eq!(checked, 10, "expected 10 raw fixtures");
}

// ------------------------------------------------------------------ system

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

/// Walk `ORACLE_FFMPEG` (binary path or directory), the known 9.1
/// static-build location and `PATH` for `name` (e.g. `ffmpeg`), skipping
/// `target/` directories and any binary whose `-version` mentions
/// `rustmpeg`.
fn system_oracle(name: &str) -> Option<(PathBuf, String)> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let consider = |cand: PathBuf| -> Option<(PathBuf, String)> {
        if cand.components().any(|c| c.as_os_str() == "target") || !cand.is_file() {
            return None;
        }
        version_output(&cand)
            .filter(|v| !is_rustmpeg(v))
            .map(|v| (cand, v))
    };
    if let Some(env) = std::env::var_os("ORACLE_FFMPEG") {
        let p = PathBuf::from(env);
        if p.is_dir() {
            if let Some(r) = consider(p.join(exe.as_str())) {
                return Some(r);
            }
        } else if let Some(r) = consider(p) {
            return Some(r);
        }
    }
    for base in [
        "/home/vscode/ffmpeg9-inst/bin",
        "/home/vscode/ffmpeg9-inst",
    ] {
        if let Some(r) = consider(Path::new(base).join(exe.as_str())) {
            return Some(r);
        }
    }
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        if let Some(r) = consider(dir.join(exe.as_str())) {
            return Some(r);
        }
    }
    None
}

/// Real-FFmpeg smoke test: the `rv30` decoder (the only consumer of these
/// kernels) must be present. A functional RV30 decode is not possible (no
/// encoder, no sample checked in); the bit-exactness oracle is the C
/// harness above, cross-validated against the real 9.1 static build.
#[test]
fn system_ffmpeg_oracle() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping external oracle validation");
        return;
    };
    eprintln!("ffmpeg oracle: {ffmpeg:?}");
    eprintln!("ffmpeg version: {version}");
    let decoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-decoders"])
        .output()
        .expect("ffmpeg -decoders");
    let decoders = String::from_utf8_lossy(&decoders.stdout);
    assert!(
        decoders
            .lines()
            .any(|l| l.split_whitespace().nth(1) == Some("rv30")),
        "rv30 decoder missing from oracle ffmpeg:\n{decoders}"
    );
    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
    }
}
