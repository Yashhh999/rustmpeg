//! Oracle tests for the libavcodec core/framework ports of wave 330
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/hpeldsp.c` + `libavcodec/hpeldsp.h` +
//!   `libavcodec/hpel_template.c` + `libavcodec/pel_template.c` +
//!   `libavcodec/pixels.h` + `libavcodec/rnd_avg.h`
//!   ([`rustmpeg_codec_core::hpeldsp`])
//! * `libavcodec/qpeldsp.c` + `libavcodec/qpeldsp.h` +
//!   `libavcodec/hpel_template.c` + `libavcodec/pel_template.c` +
//!   `libavcodec/qpel_template.c` + `libavcodec/copy_block.h` +
//!   `libavcodec/mathtables.c` (`ff_crop_tab`)
//!   ([`rustmpeg_codec_core::qpeldsp`])
//! * `libavcodec/tpeldsp.c` + `libavcodec/tpeldsp.h` +
//!   `libavcodec/pel_template.c` ([`rustmpeg_codec_core::tpeldsp`])
//!
//! # Oracles
//!
//! The expected transcripts below were produced by gcc-compiled C harnesses
//! that `#include` the verbatim FFmpeg release/9.1 sources of the three
//! modules (the same tree as
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavcodec/...`)
//! with minimal stub headers for the unrelated libavutil macros:
//!
//! * `hpeldsp`: compiles `hpeldsp.c` verbatim (which includes
//!   `hpel_template.c`, `pel_template.c`, `bit_depth_template.c`,
//!   `pixels.h`, `rnd_avg.h`). The transcript prints the pointer installed
//!   in every table slot by `ff_hpeldsp_init()`, the documented aliases, and
//!   the FNV-1a digest of the full destination buffer for every callback at
//!   stride 32 and at a tight stride `width + 1`, h = 4, plus h = 0 and
//!   h = 8 cases.
//! * `qpeldsp`: compiles `qpeldsp.c` verbatim with `mathtables.c` (for
//!   `ff_crop_tab`) and `diracdsp.h`. The transcript prints the names
//!   installed in all 96 table slots, the digest of every callback at stride
//!   32, an all-tables stride-17 digest, the public `ff_*_pixels*` helpers,
//!   all 36 `*_old_c` functions and all 18 Dirac wrappers.
//! * `tpeldsp`: compiles `tpeldsp.c` verbatim (which includes
//!   `pel_template.c` and `bit_depth_template.c`). The context is
//!   pre-filled with a sentinel function pointer before `ff_tpeldsp_init()`
//!   so the transcript proves slots 3 and 7 are left untouched; it then
//!   prints digests for all 18 kernels at w=8,h=8, aggregate digests for
//!   widths 2/4/8/16, and the `mc00` non-power-of-two / zero-width / h=0
//!   edge cases.
//!
//! The system `ffmpeg` CLI (9.1) has no surface exposing these internal
//! DSP building blocks (their effects are observable only through full codec
//! implementations outside `rustmpeg-codec-core`), so the C harnesses are
//! the differential oracle.
//!
//! # Skipped PENDING libavcodec entries
//!
//! * Threading / scheduling: `executor.c`, `threadprogress.c`, `pthread.c`,
//!   `pthread_frame.c`, `pthread_slice.c`, `frame_thread_encoder.c`,
//!   `w32thread.c`.
//! * Hardware acceleration / device interop: `hw_base_encode*.c`, `amf*`,
//!   `d3d11va.c`, `d3d12va_*.c`, `dxva2*.c`, `cuviddec.c`, `vaapi*.c`,
//!   `vdpau*.c`, `vulkan*.c`, `nvenc*.c`, `nvdec*.c`, `qsv*.c`,
//!   `mf_utils.c`, `mfenc.c`, `mmaldec.c`, `rkmpp*.c`, `v4l2_*.c`,
//!   `oh*.c`, `audiotoolbox*.c`, `videotoolbox*.c`, `mediacodec*.c`,
//!   `omx*.c`, `ffjni.c`, `jni.c`, and all architecture-specific SIMD init
//!   files (`aarch64/`, `arm/`, `mips/`, `ppc/`, `riscv/`, `x86/`,
//!   `loongarch/`, `sparc/`, `alpha/`).
//! * `fdctdsp.c` / `idctdsp.c` - they dispatch to DCT/IDCT kernels that live
//!   in the codec shards (`rustmpeg-codecs-image/src/jfdctint.rs`,
//!   `jfdctfst.rs`, `rustmpeg-codecs-video/src/faandct.rs`, `jrevdct.rs`,
//!   `idct.rs`, `xvididct.rs`, `faanidct.rs`) rather than codec-core, and
//!   `avdct.c` depends on them. They remain PENDING.
//! * `h264dsp.c`, `h264chroma.c`, `h264qpel.c`, `hevc/dsp.c`, `vvc/dsp.c`,
//!   `vp9dsp.c`, `mpeg4videodsp.c`, `mpegvideoencdsp.c`, `intrax8dsp.c`,
//!   `rv30dsp.c`, `rv40dsp.c`, `rv60dsp.c`, `sbcdsp.c`, `sbrdsp.c`,
//!   `hq_hqadsp.c`, `hqxdsp.c`, `wmv2dsp.c`, `bgmc.c`, `snow_dwt.c`,
//!   `takdsp.c`, `ttaencdsp.c`, `cfhdencdsp.c` - codec-specific DSP
//!   families; `cfhdencdsp` and `mpegvideoencdsp` are encoder/decoder shard
//!   helpers, and the H.26x/VP9/VVC families belong to their codec shards.
//! * `cbs.c`, `cbs_*.c`, `bitstreamfilter.c`, `bsfgraph.c` - unported coded
//!   bitstream syntax family / legacy BSF graph.
//! * `get_buffer.c`, `mpegutils.c`, `avdct.c`, `error_resilience.c`,
//!   `motion_est.c`, `ratecontrol.c`, `psymodel.c` - need codec context
//!   integration not present as standalone codec-core surfaces.
//! * `dsd.c`, `timecode_internal.c`, `log2_tab.c`, `file_open.c`,
//!   `float_scalarproduct.c` - one-line include shims of libavutil sources
//!   already ported in `rustmpeg-util`.
//! * Codec-specific DSP/decoder implementation files (`aac*`, `ac3*`,
//!   `dca*`, `h264*`, `hevc*`, `mpegvideo*`, `vp9*`, ...) belong to the
//!   codec shard crates, not codec-core.
//! * `libavcodec/tests/*` are upstream test programs, not library modules.
//! * Template fragments (`hpel_template.c`, `pel_template.c`,
//!   `qpel_template.c`, `bit_depth_template.c`, `jfdctint_template.c`,
//!   `simple_idct_template.c`, ...) are ported as part of the modules that
//!   include them (`hpeldsp.rs`, `qpeldsp.rs`, `tpeldsp.rs`, ...).

use std::fmt::Write as _;

use rustmpeg_codec_core::hpeldsp::OpPixelsFunc;
use rustmpeg_codec_core::qpeldsp::{QpelDSPContext, QpelMcFunc};
use rustmpeg_codec_core::tpeldsp::{TpelDSPContext, TpelMcFunc};

fn fnv_bytes(data: &[u8]) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

macro_rules! named_entries {
    ($($f:ident),* $(,)?) => {
        [ $( ($f, stringify!($f)) ),* ]
    };
}

// ===========================================================================
// libavcodec/hpeldsp.c + hpeldsp.h + hpel_template.c + pel_template.c
// ===========================================================================

const HPEL_ORACLE: &str = r#"init: fill=01
put[0][0]=put_pixels16_8_c
put[0][1]=put_pixels16_x2_8_c
put[0][2]=put_pixels16_y2_8_c
put[0][3]=put_pixels16_xy2_8_c
put[1][0]=put_pixels8_8_c
put[1][1]=put_pixels8_x2_8_c
put[1][2]=put_pixels8_y2_8_c
put[1][3]=put_pixels8_xy2_8_c
put[2][0]=put_pixels4_8_c
put[2][1]=put_pixels4_x2_8_c
put[2][2]=put_pixels4_y2_8_c
put[2][3]=put_pixels4_xy2_8_c
put[3][0]=put_pixels2_8_c
put[3][1]=put_pixels2_x2_8_c
put[3][2]=put_pixels2_y2_8_c
put[3][3]=put_pixels2_xy2_8_c
avg[0][0]=avg_pixels16_8_c
avg[0][1]=avg_pixels16_x2_8_c
avg[0][2]=avg_pixels16_y2_8_c
avg[0][3]=avg_pixels16_xy2_8_c
avg[1][0]=avg_pixels8_8_c
avg[1][1]=avg_pixels8_x2_8_c
avg[1][2]=avg_pixels8_y2_8_c
avg[1][3]=avg_pixels8_xy2_8_c
avg[2][0]=avg_pixels4_8_c
avg[2][1]=avg_pixels4_x2_8_c
avg[2][2]=avg_pixels4_y2_8_c
avg[2][3]=avg_pixels4_xy2_8_c
avg[3][0]=avg_pixels2_8_c
avg[3][1]=avg_pixels2_x2_8_c
avg[3][2]=avg_pixels2_y2_8_c
avg[3][3]=avg_pixels2_xy2_8_c
put_no_rnd[0][0]=put_pixels16_8_c
put_no_rnd[0][1]=put_no_rnd_pixels16_x2_8_c
put_no_rnd[0][2]=put_no_rnd_pixels16_y2_8_c
put_no_rnd[0][3]=put_no_rnd_pixels16_xy2_8_c
put_no_rnd[1][0]=put_pixels8_8_c
put_no_rnd[1][1]=put_no_rnd_pixels8_x2_8_c
put_no_rnd[1][2]=put_no_rnd_pixels8_y2_8_c
put_no_rnd[1][3]=put_no_rnd_pixels8_xy2_8_c
put_no_rnd[2][0]=?
avg_no_rnd[0]=avg_pixels16_8_c
avg_no_rnd[1]=avg_no_rnd_pixels16_x2_8_c
avg_no_rnd[2]=avg_no_rnd_pixels16_y2_8_c
avg_no_rnd[3]=avg_no_rnd_pixels16_xy2_8_c
alias put_no_rnd[0][0]==put_pixels16_8_c: 1
alias put_no_rnd[1][0]==put_pixels8_8_c: 1
alias avg_no_rnd[0]==avg_pixels16_8_c: 1
alias put_no_rnd[2][0]==sentinel: 1
put[0][0] s32 h4: fnv=54a29213c17da5c3 b0=0b blast=98
put[0][0] s17 h4: fnv=6873d793fe010fe3 b0=0b blast=98
put[0][1] s32 h4: fnv=eb734851fbfaff83 b0=1e blast=98
put[0][1] s17 h4: fnv=d735ec7160742603 b0=1e blast=98
put[0][2] s32 h4: fnv=6b025c92f29aecc3 b0=5b blast=98
put[0][2] s17 h4: fnv=7f1e667bdaafd243 b0=46 blast=98
put[0][3] s32 h4: fnv=53df0adf80ea3d83 b0=6e blast=98
put[0][3] s17 h4: fnv=24b7ac3ef095cdc3 b0=58 blast=98
put[1][0] s32 h4: fnv=8e7b2fc7a3bb0a23 b0=0b blast=98
put[1][0] s9 h4: fnv=2ddbdf4c428d44f3 b0=0b blast=98
put[1][1] s32 h4: fnv=6b04aaef1bfa66c3 b0=1e blast=98
put[1][1] s9 h4: fnv=cac0beef1d465243 b0=1e blast=98
put[1][2] s32 h4: fnv=ac79f46baedc8b63 b0=5b blast=98
put[1][2] s9 h4: fnv=7341594f9ac54f73 b0=32 blast=98
put[1][3] s32 h4: fnv=7671bd62298a0943 b0=6e blast=98
put[1][3] s9 h4: fnv=104a24898fc5af63 b0=44 blast=98
put[2][0] s32 h4: fnv=9b23531936f32db3 b0=0b blast=98
put[2][0] s5 h4: fnv=045ca7884c8a4303 b0=0b blast=98
put[2][1] s32 h4: fnv=351b925154e02b83 b0=1e blast=98
put[2][1] s5 h4: fnv=acc7959b796c98b3 b0=1e blast=98
put[2][2] s32 h4: fnv=35171b5591d99773 b0=5b blast=98
put[2][2] s5 h4: fnv=d26e954acb351b33 b0=68 blast=98
put[2][3] s32 h4: fnv=60ef6a5872137f43 b0=6e blast=98
put[2][3] s5 h4: fnv=68ca3efc5e3d1593 b0=7a blast=98
put[3][0] s32 h4: fnv=667a63b1e5075743 b0=0b blast=98
put[3][0] s3 h4: fnv=d024960021921183 b0=0b blast=98
put[3][1] s32 h4: fnv=58b9a331326d7af3 b0=1e blast=98
put[3][1] s3 h4: fnv=a4bb547419932207 b0=1e blast=98
put[3][2] s32 h4: fnv=38691819a2dfb603 b0=5b blast=98
put[3][2] s3 h4: fnv=df97cbf3a90e0c93 b0=43 blast=98
put[3][3] s32 h4: fnv=1ee81eaa5eded713 b0=6e blast=98
put[3][3] s3 h4: fnv=be6bb4b41b6a48a3 b0=55 blast=98
avg[0][0] s32 h4: fnv=cba2841fa0a6e203 b0=58 blast=98
avg[0][0] s17 h4: fnv=7013d65136d0e4a3 b0=58 blast=98
avg[0][1] s32 h4: fnv=0ebf730be0af8ec3 b0=62 blast=98
avg[0][1] s17 h4: fnv=f49f1d9658288863 b0=62 blast=98
avg[0][2] s32 h4: fnv=efe868c0723fc803 b0=80 blast=98
avg[0][2] s17 h4: fnv=dfc3d2d7c4fd3703 b0=76 blast=98
avg[0][3] s32 h4: fnv=32dde77a97302003 b0=8a blast=98
avg[0][3] s17 h4: fnv=e68c569ac3caad43 b0=7f blast=98
avg[1][0] s32 h4: fnv=71ae5019ff3d1e83 b0=58 blast=98
avg[1][0] s9 h4: fnv=5ce8f414e5645f43 b0=58 blast=98
avg[1][1] s32 h4: fnv=cc5fd7c107c75b43 b0=62 blast=98
avg[1][1] s9 h4: fnv=512b533835591ed3 b0=62 blast=98
avg[1][2] s32 h4: fnv=c2c6de82bf8dc843 b0=80 blast=98
avg[1][2] s9 h4: fnv=b7fc2f042a435203 b0=6c blast=98
avg[1][3] s32 h4: fnv=7e5514d866c25203 b0=8a blast=98
avg[1][3] s9 h4: fnv=274241cd83244663 b0=75 blast=98
avg[2][0] s32 h4: fnv=9edf5dbd51f01663 b0=58 blast=98
avg[2][0] s5 h4: fnv=ab1cb528faed4c9b b0=58 blast=98
avg[2][1] s32 h4: fnv=795feae78f4fb723 b0=62 blast=98
avg[2][1] s5 h4: fnv=84d197557b33192b b0=62 blast=98
avg[2][2] s32 h4: fnv=fd91dd83e7637883 b0=80 blast=98
avg[2][2] s5 h4: fnv=0724c5b12463fb03 b0=87 blast=98
avg[2][3] s32 h4: fnv=3351aa6e6acbef03 b0=8a blast=98
avg[2][3] s5 h4: fnv=befc8af1468cb46b b0=90 blast=98
avg[3][0] s32 h4: fnv=2c3e3c8218778183 b0=58 blast=98
avg[3][0] s3 h4: fnv=5191e7da4db053a7 b0=58 blast=98
avg[3][1] s32 h4: fnv=bbbd38bc79d9ab43 b0=62 blast=98
avg[3][1] s3 h4: fnv=5a2b915344a148bf b0=62 blast=98
avg[3][2] s32 h4: fnv=c6cc466c25032403 b0=80 blast=98
avg[3][2] s3 h4: fnv=60e77daae6d3abef b0=74 blast=98
avg[3][3] s32 h4: fnv=1ee81eaa5eded713 b0=6e blast=98
avg[3][3] s3 h4: fnv=be6bb4b41b6a48a3 b0=55 blast=98
put_no_rnd[0][0] s32 h4: fnv=54a29213c17da5c3 b0=0b blast=98
put_no_rnd[0][0] s17 h4: fnv=6873d793fe010fe3 b0=0b blast=98
put_no_rnd[0][1] s32 h4: fnv=82753d086295f803 b0=1d blast=98
put_no_rnd[0][1] s17 h4: fnv=f74b6801b64430a3 b0=1d blast=98
put_no_rnd[0][2] s32 h4: fnv=6b025c92f29aecc3 b0=5b blast=98
put_no_rnd[0][2] s17 h4: fnv=b48c5fa3ec662a03 b0=45 blast=98
put_no_rnd[0][3] s32 h4: fnv=bb5b2ab7bf604c83 b0=6d blast=98
put_no_rnd[0][3] s17 h4: fnv=24b7ac3ef095cdc3 b0=58 blast=98
put_no_rnd[1][0] s32 h4: fnv=8e7b2fc7a3bb0a23 b0=0b blast=98
put_no_rnd[1][0] s9 h4: fnv=2ddbdf4c428d44f3 b0=0b blast=98
put_no_rnd[1][1] s32 h4: fnv=86d279d3bf3b2e03 b0=1d blast=98
put_no_rnd[1][1] s9 h4: fnv=9207703069ce7e43 b0=1d blast=98
put_no_rnd[1][2] s32 h4: fnv=ac79f46baedc8b63 b0=5b blast=98
put_no_rnd[1][2] s9 h4: fnv=fb56aa72045e1153 b0=31 blast=98
put_no_rnd[1][3] s32 h4: fnv=6f28647ede569a03 b0=6d blast=98
put_no_rnd[1][3] s9 h4: fnv=104a24898fc5af63 b0=44 blast=98
avg_no_rnd[0] s32 h4: fnv=cba2841fa0a6e203 b0=58 blast=98
avg_no_rnd[0] s17 h4: fnv=7013d65136d0e4a3 b0=58 blast=98
avg_no_rnd[1] s32 h4: fnv=88a2e3d6c3eef143 b0=61 blast=98
avg_no_rnd[1] s17 h4: fnv=2a09d468fc3e5be3 b0=61 blast=98
avg_no_rnd[2] s32 h4: fnv=efe868c0723fc803 b0=80 blast=98
avg_no_rnd[2] s17 h4: fnv=b9ac25f3355a3fc3 b0=75 blast=98
avg_no_rnd[3] s32 h4: fnv=a81f1238cec00303 b0=89 blast=98
avg_no_rnd[3] s17 h4: fnv=e68c569ac3caad43 b0=7f blast=98
put[0][0] h0 s32 h0: fnv=383973a8e3c8b783 b0=a5 blast=98
avg[1][1] h0 s32 h0: fnv=383973a8e3c8b783 b0=a5 blast=98
put[0][0] h8 s32 h8: fnv=b4d61875927d3103 b0=0b blast=98
avg[0][0] h8 s32 h8: fnv=01e4bd2e312f6783 b0=58 blast=98"#;

fn hpel_name(f: OpPixelsFunc) -> &'static str {
    use rustmpeg_codec_core::hpeldsp::*;
    let entries: [(OpPixelsFunc, &'static str); 41] = named_entries![
        put_pixels16_8_c,
        put_pixels8_8_c,
        put_pixels4_8_c,
        put_pixels2_8_c,
        avg_pixels16_8_c,
        avg_pixels8_8_c,
        avg_pixels4_8_c,
        avg_pixels2_8_c,
        put_pixels16_x2_8_c,
        put_pixels16_y2_8_c,
        put_pixels16_xy2_8_c,
        put_pixels8_x2_8_c,
        put_pixels8_y2_8_c,
        put_pixels8_xy2_8_c,
        put_pixels4_x2_8_c,
        put_pixels4_y2_8_c,
        put_pixels4_xy2_8_c,
        put_pixels2_x2_8_c,
        put_pixels2_y2_8_c,
        put_pixels2_xy2_8_c,
        avg_pixels16_x2_8_c,
        avg_pixels16_y2_8_c,
        avg_pixels16_xy2_8_c,
        avg_pixels8_x2_8_c,
        avg_pixels8_y2_8_c,
        avg_pixels8_xy2_8_c,
        avg_pixels4_x2_8_c,
        avg_pixels4_y2_8_c,
        avg_pixels4_xy2_8_c,
        avg_pixels2_x2_8_c,
        avg_pixels2_y2_8_c,
        avg_pixels2_xy2_8_c,
        put_no_rnd_pixels16_x2_8_c,
        put_no_rnd_pixels16_y2_8_c,
        put_no_rnd_pixels16_xy2_8_c,
        put_no_rnd_pixels8_x2_8_c,
        put_no_rnd_pixels8_y2_8_c,
        put_no_rnd_pixels8_xy2_8_c,
        avg_no_rnd_pixels16_x2_8_c,
        avg_no_rnd_pixels16_y2_8_c,
        avg_no_rnd_pixels16_xy2_8_c,
    ];
    for (g, name) in entries {
        if std::ptr::fn_addr_eq(f, g) {
            return name;
        }
    }
    "?"
}

fn fill_src(buf: &mut [u8]) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = ((i * 37 + 11) & 0xFF) as u8;
    }
}

fn fill_dst(buf: &mut [u8]) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = ((i * 13 + 0xA5) & 0xFF) as u8;
    }
}

fn hpel_run(out: &mut String, label: &str, f: OpPixelsFunc, stride: isize, h: i32) {
    let mut src = [0u8; 1024];
    let mut dst = [0u8; 1024];
    fill_src(&mut src);
    fill_dst(&mut dst);
    f(&mut dst, &src, stride, h);
    let _ = writeln!(
        out,
        "{label} s{stride} h{h}: fnv={:016x} b0={:02x} blast={:02x}",
        fnv_bytes(&dst),
        dst[0],
        dst[1023]
    );
}

fn hpeldsp_driver_output() -> String {
    use rustmpeg_codec_core::hpeldsp::*;
    let mut out = String::new();
    let mut c = HpelDSPContext::default();
    ff_hpeldsp_init(&mut c, 0);

    let _ = writeln!(
        out,
        "init: fill={:02x}",
        i32::from(std::ptr::fn_addr_eq(
            c.put_pixels_tab[0][0],
            put_pixels16_8_c as OpPixelsFunc
        ))
    );
    for i in 0..4 {
        for j in 0..4 {
            let _ = writeln!(
                out,
                "put[{i}][{j}]={}",
                hpel_name(c.put_pixels_tab[i][j])
            );
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            let _ = writeln!(
                out,
                "avg[{i}][{j}]={}",
                hpel_name(c.avg_pixels_tab[i][j])
            );
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            let f = c.put_no_rnd_pixels_tab[i][j].unwrap();
            let _ = writeln!(out, "put_no_rnd[{i}][{j}]={}", hpel_name(f));
        }
    }
    let _ = writeln!(
        out,
        "put_no_rnd[2][0]={}",
        match c.put_no_rnd_pixels_tab[2][0] {
            Some(f) => hpel_name(f),
            None => "?",
        }
    );
    for j in 0..4 {
        let _ = writeln!(
            out,
            "avg_no_rnd[{j}]={}",
            hpel_name(c.avg_no_rnd_pixels_tab[j])
        );
    }
    let _ = writeln!(
        out,
        "alias put_no_rnd[0][0]==put_pixels16_8_c: {}",
        i32::from(std::ptr::fn_addr_eq(
            c.put_no_rnd_pixels_tab[0][0].unwrap(),
            put_pixels16_8_c as OpPixelsFunc
        ))
    );
    let _ = writeln!(
        out,
        "alias put_no_rnd[1][0]==put_pixels8_8_c: {}",
        i32::from(std::ptr::fn_addr_eq(
            c.put_no_rnd_pixels_tab[1][0].unwrap(),
            put_pixels8_8_c as OpPixelsFunc
        ))
    );
    let _ = writeln!(
        out,
        "alias avg_no_rnd[0]==avg_pixels16_8_c: {}",
        i32::from(std::ptr::fn_addr_eq(
            c.avg_no_rnd_pixels_tab[0],
            avg_pixels16_8_c as OpPixelsFunc
        ))
    );
    let _ = writeln!(
        out,
        "alias put_no_rnd[2][0]==sentinel: {}",
        i32::from(c.put_no_rnd_pixels_tab[2][0].is_none())
    );

    let widths = [16usize, 8, 4, 2];
    for i in 0..4 {
        let w = widths[i];
        for j in 0..4 {
            let label = format!("put[{i}][{j}]");
            hpel_run(&mut out, &label, c.put_pixels_tab[i][j], 32, 4);
            hpel_run(&mut out, &label, c.put_pixels_tab[i][j], w as isize + 1, 4);
        }
    }
    for i in 0..4 {
        let w = widths[i];
        for j in 0..4 {
            let label = format!("avg[{i}][{j}]");
            hpel_run(&mut out, &label, c.avg_pixels_tab[i][j], 32, 4);
            hpel_run(&mut out, &label, c.avg_pixels_tab[i][j], w as isize + 1, 4);
        }
    }
    for i in 0..2 {
        let w = widths[i];
        for j in 0..4 {
            let label = format!("put_no_rnd[{i}][{j}]");
            let f = c.put_no_rnd_pixels_tab[i][j].unwrap();
            hpel_run(&mut out, &label, f, 32, 4);
            hpel_run(&mut out, &label, f, w as isize + 1, 4);
        }
    }
    for j in 0..4 {
        let label = format!("avg_no_rnd[{j}]");
        hpel_run(&mut out, &label, c.avg_no_rnd_pixels_tab[j], 32, 4);
        hpel_run(&mut out, &label, c.avg_no_rnd_pixels_tab[j], 17, 4);
    }
    hpel_run(
        &mut out,
        "put[0][0] h0",
        c.put_pixels_tab[0][0],
        32,
        0,
    );
    hpel_run(
        &mut out,
        "avg[1][1] h0",
        c.avg_pixels_tab[1][1],
        32,
        0,
    );
    hpel_run(
        &mut out,
        "put[0][0] h8",
        c.put_pixels_tab[0][0],
        32,
        8,
    );
    hpel_run(
        &mut out,
        "avg[0][0] h8",
        c.avg_pixels_tab[0][0],
        32,
        8,
    );
    out
}

#[test]
fn hpeldsp_matches_c_oracle() {
    let got = hpeldsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), HPEL_ORACLE);
}

// ===========================================================================
// libavcodec/qpeldsp.c + qpeldsp.h + hpel_template.c + pel_template.c +
// qpel_template.c + copy_block.h + mathtables.c (ff_crop_tab)
// ===========================================================================

const QPEL_ORACLE: &str = r#"put[0]:ff_put_pixels16x16_c,put_qpel16_mc10_c,put_qpel16_mc20_c,put_qpel16_mc30_c,put_qpel16_mc01_c,put_qpel16_mc11_c,put_qpel16_mc21_c,put_qpel16_mc31_c,put_qpel16_mc02_c,put_qpel16_mc12_c,put_qpel16_mc22_c,put_qpel16_mc32_c,put_qpel16_mc03_c,put_qpel16_mc13_c,put_qpel16_mc23_c,put_qpel16_mc33_c
put[1]:ff_put_pixels8x8_c,put_qpel8_mc10_c,put_qpel8_mc20_c,put_qpel8_mc30_c,put_qpel8_mc01_c,put_qpel8_mc11_c,put_qpel8_mc21_c,put_qpel8_mc31_c,put_qpel8_mc02_c,put_qpel8_mc12_c,put_qpel8_mc22_c,put_qpel8_mc32_c,put_qpel8_mc03_c,put_qpel8_mc13_c,put_qpel8_mc23_c,put_qpel8_mc33_c
avg[0]:ff_avg_pixels16x16_c,avg_qpel16_mc10_c,avg_qpel16_mc20_c,avg_qpel16_mc30_c,avg_qpel16_mc01_c,avg_qpel16_mc11_c,avg_qpel16_mc21_c,avg_qpel16_mc31_c,avg_qpel16_mc02_c,avg_qpel16_mc12_c,avg_qpel16_mc22_c,avg_qpel16_mc32_c,avg_qpel16_mc03_c,avg_qpel16_mc13_c,avg_qpel16_mc23_c,avg_qpel16_mc33_c
avg[1]:ff_avg_pixels8x8_c,avg_qpel8_mc10_c,avg_qpel8_mc20_c,avg_qpel8_mc30_c,avg_qpel8_mc01_c,avg_qpel8_mc11_c,avg_qpel8_mc21_c,avg_qpel8_mc31_c,avg_qpel8_mc02_c,avg_qpel8_mc12_c,avg_qpel8_mc22_c,avg_qpel8_mc32_c,avg_qpel8_mc03_c,avg_qpel8_mc13_c,avg_qpel8_mc23_c,avg_qpel8_mc33_c
put_no_rnd[0]:ff_put_pixels16x16_c,put_no_rnd_qpel16_mc10_c,put_no_rnd_qpel16_mc20_c,put_no_rnd_qpel16_mc30_c,put_no_rnd_qpel16_mc01_c,put_no_rnd_qpel16_mc11_c,put_no_rnd_qpel16_mc21_c,put_no_rnd_qpel16_mc31_c,put_no_rnd_qpel16_mc02_c,put_no_rnd_qpel16_mc12_c,put_no_rnd_qpel16_mc22_c,put_no_rnd_qpel16_mc32_c,put_no_rnd_qpel16_mc03_c,put_no_rnd_qpel16_mc13_c,put_no_rnd_qpel16_mc23_c,put_no_rnd_qpel16_mc33_c
put_no_rnd[1]:ff_put_pixels8x8_c,put_no_rnd_qpel8_mc10_c,put_no_rnd_qpel8_mc20_c,put_no_rnd_qpel8_mc30_c,put_no_rnd_qpel8_mc01_c,put_no_rnd_qpel8_mc11_c,put_no_rnd_qpel8_mc21_c,put_no_rnd_qpel8_mc31_c,put_no_rnd_qpel8_mc02_c,put_no_rnd_qpel8_mc12_c,put_no_rnd_qpel8_mc22_c,put_no_rnd_qpel8_mc32_c,put_no_rnd_qpel8_mc03_c,put_no_rnd_qpel8_mc13_c,put_no_rnd_qpel8_mc23_c,put_no_rnd_qpel8_mc33_c
put[0][0] s32: fnv=a955f9d5d4889c83 b0=0b blast=98
put[0][1] s32: fnv=b896ff957e41b5eb b0=13 blast=98
put[0][2] s32: fnv=71177b975daeb60f b0=1b blast=98
put[0][3] s32: fnv=be5c0cd10516f783 b0=26 blast=98
put[0][4] s32: fnv=436de2d676b3209f b0=46 blast=98
put[0][5] s32: fnv=bcb76f026366b80c b0=48 blast=98
put[0][6] s32: fnv=bfc8db6b1048f1d8 b0=4a blast=98
put[0][7] s32: fnv=1f43ed221652aa7d b0=55 blast=98
put[0][8] s32: fnv=992e3fc2e04826ef b0=81 blast=98
put[0][9] s32: fnv=c1517741de8a831b b0=7c blast=98
put[0][10] s32: fnv=f43a9586e2fdd19f b0=78 blast=98
put[0][11] s32: fnv=c417d5d527c21f94 b0=83 blast=98
put[0][12] s32: fnv=ea1f141f12a420df b0=96 blast=98
put[0][13] s32: fnv=efb8a874ccb2f932 b0=94 blast=98
put[0][14] s32: fnv=19786bfe5fc908fd b0=92 blast=98
put[0][15] s32: fnv=11c00575a641238b b0=a1 blast=98
put[1][0] s32: fnv=34c742a6d27dc5c3 b0=0b blast=98
put[1][1] s32: fnv=a743fdbe624cd030 b0=13 blast=98
put[1][2] s32: fnv=5ed0a079bba75165 b0=1b blast=98
put[1][3] s32: fnv=a0ab4f4b5db561b4 b0=26 blast=98
put[1][4] s32: fnv=1f2f741f27351bd2 b0=46 blast=98
put[1][5] s32: fnv=b27fcd887d346514 b0=48 blast=98
put[1][6] s32: fnv=3d6e9255dc7cf779 b0=4a blast=98
put[1][7] s32: fnv=6931af4dc85b37a2 b0=55 blast=98
put[1][8] s32: fnv=d5bb1a14f863e8e0 b0=81 blast=98
put[1][9] s32: fnv=313229229676ca6c b0=7c blast=98
put[1][10] s32: fnv=09302e0edfd7d3a7 b0=78 blast=98
put[1][11] s32: fnv=412869daaeba1b8e b0=83 blast=98
put[1][12] s32: fnv=33ce0a6f0d7a5b52 b0=96 blast=98
put[1][13] s32: fnv=c0d5925271dff4f2 b0=94 blast=98
put[1][14] s32: fnv=b7dc6f688e0f05a7 b0=92 blast=98
put[1][15] s32: fnv=8f2f216984d17a92 b0=a1 blast=98
avg[0][0] s32: fnv=c5e12143b3d61783 b0=58 blast=98
avg[0][1] s32: fnv=37de87c7cb6776e3 b0=5c blast=98
avg[0][2] s32: fnv=7b7f80d9fa84b823 b0=60 blast=98
avg[0][3] s32: fnv=060c6b46513ac93b b0=66 blast=98
avg[0][4] s32: fnv=f5efcdbb44428df5 b0=76 blast=98
avg[0][5] s32: fnv=df1166c817c8a6d8 b0=77 blast=98
avg[0][6] s32: fnv=108e984be94b75ec b0=78 blast=98
avg[0][7] s32: fnv=a48c4d59478951d2 b0=7d blast=98
avg[0][8] s32: fnv=981b8ea1113af6db b0=93 blast=98
avg[0][9] s32: fnv=7ad8351cf1b96c33 b0=91 blast=98
avg[0][10] s32: fnv=88538c4931db68e9 b0=8f blast=98
avg[0][11] s32: fnv=597fe9117189ae14 b0=94 blast=98
avg[0][12] s32: fnv=aeddc12dfefe88f5 b0=9e blast=98
avg[0][13] s32: fnv=a82d06de6e33b14b b0=9d blast=98
avg[0][14] s32: fnv=58ff1c64e1054d1a b0=9c blast=98
avg[0][15] s32: fnv=50ab7630366e3351 b0=a3 blast=98
avg[1][0] s32: fnv=d24fb51ef37e7a83 b0=58 blast=98
avg[1][1] s32: fnv=4d798d750955fc5c b0=5c blast=98
avg[1][2] s32: fnv=1437a4abee3bb772 b0=60 blast=98
avg[1][3] s32: fnv=98bf481ea3db5a48 b0=66 blast=98
avg[1][4] s32: fnv=0251e6b150f69d3b b0=76 blast=98
avg[1][5] s32: fnv=e83280b742dbeb00 b0=77 blast=98
avg[1][6] s32: fnv=27fc9ed8416dfbb4 b0=78 blast=98
avg[1][7] s32: fnv=25ed6e7727e54111 b0=7d blast=98
avg[1][8] s32: fnv=478ba87e689e5004 b0=93 blast=98
avg[1][9] s32: fnv=30a7e4cd8fed5968 b0=91 blast=98
avg[1][10] s32: fnv=50424d972ae552fb b0=8f blast=98
avg[1][11] s32: fnv=612f0454a53aea53 b0=94 blast=98
avg[1][12] s32: fnv=1c1a77c21089daab b0=9e blast=98
avg[1][13] s32: fnv=f36087930336e9a3 b0=9d blast=98
avg[1][14] s32: fnv=7220580cea392847 b0=9c blast=98
avg[1][15] s32: fnv=3a0f7b6b08c80b0d b0=a3 blast=98
put_no_rnd[0][0] s32: fnv=a955f9d5d4889c83 b0=0b blast=98
put_no_rnd[0][1] s32: fnv=8491fd93f66ec1d3 b0=13 blast=98
put_no_rnd[0][2] s32: fnv=1e0bf31c35872647 b0=1b blast=98
put_no_rnd[0][3] s32: fnv=7bf87a86380e5403 b0=25 blast=98
put_no_rnd[0][4] s32: fnv=a81df13702ff9735 b0=46 blast=98
put_no_rnd[0][5] s32: fnv=c279c404b966fffb b0=47 blast=98
put_no_rnd[0][6] s32: fnv=7e590e211fa26904 b0=49 blast=98
put_no_rnd[0][7] s32: fnv=844fe3b82d1caf52 b0=53 blast=98
put_no_rnd[0][8] s32: fnv=992e3fc2e04826ef b0=81 blast=98
put_no_rnd[0][9] s32: fnv=545361c5fddc895e b0=7c blast=98
put_no_rnd[0][10] s32: fnv=72d30e1d0df14b67 b0=78 blast=98
put_no_rnd[0][11] s32: fnv=51ac1205fdbe2954 b0=82 blast=98
put_no_rnd[0][12] s32: fnv=aa56e9b6d8b44e55 b0=96 blast=98
put_no_rnd[0][13] s32: fnv=ae5ef39b97869b30 b0=93 blast=98
put_no_rnd[0][14] s32: fnv=b8edc9c2fba9db34 b0=91 blast=98
put_no_rnd[0][15] s32: fnv=15969333f0d184f2 b0=9f blast=98
put_no_rnd[1][0] s32: fnv=34c742a6d27dc5c3 b0=0b blast=98
put_no_rnd[1][1] s32: fnv=16ab24c080761b5a b0=13 blast=98
put_no_rnd[1][2] s32: fnv=8c3aeeb90ac047ee b0=1b blast=98
put_no_rnd[1][3] s32: fnv=b270df82c41eb561 b0=25 blast=98
put_no_rnd[1][4] s32: fnv=a6e2a3e07e364a51 b0=46 blast=98
put_no_rnd[1][5] s32: fnv=2ef42f056723ae33 b0=47 blast=98
put_no_rnd[1][6] s32: fnv=bcff5df2f00b6e36 b0=49 blast=98
put_no_rnd[1][7] s32: fnv=ec7533faf14561c6 b0=53 blast=98
put_no_rnd[1][8] s32: fnv=d5bb1a14f863e8e0 b0=81 blast=98
put_no_rnd[1][9] s32: fnv=40d54579f2f88b3d b0=7c blast=98
put_no_rnd[1][10] s32: fnv=dd12ff2922fbf142 b0=78 blast=98
put_no_rnd[1][11] s32: fnv=1c6662da4065e0c8 b0=82 blast=98
put_no_rnd[1][12] s32: fnv=130c56c5950265d1 b0=96 blast=98
put_no_rnd[1][13] s32: fnv=1d1e0de4a2e77061 b0=93 blast=98
put_no_rnd[1][14] s32: fnv=bc554da685ec06fd b0=91 blast=98
put_no_rnd[1][15] s32: fnv=89424855437378d2 b0=9f blast=98
all tables stride17 digest: fnv=6e9ba187870132a6
ff_put_pixels8x8_c s32: fnv=34c742a6d27dc5c3 b0=0b blast=98
ff_avg_pixels8x8_c s32: fnv=d24fb51ef37e7a83 b0=58 blast=98
ff_put_pixels16x16_c s32: fnv=a955f9d5d4889c83 b0=0b blast=98
ff_avg_pixels16x16_c s32: fnv=c5e12143b3d61783 b0=58 blast=98
ff_put_pixels8_l2_8 s32: fnv=15b964b8107b1603 b0=09 blast=98
ff_put_qpel8_mc11_old_c s32: fnv=eebb36ffc5febbc1 b0=48 blast=98
ff_put_qpel8_mc31_old_c s32: fnv=dbe8bfcbc2622b26 b0=54 blast=98
ff_put_qpel8_mc12_old_c s32: fnv=4461f43d0f571680 b0=7d blast=98
ff_put_qpel8_mc32_old_c s32: fnv=d9abd696edbd39ce b0=83 blast=98
ff_put_qpel8_mc13_old_c s32: fnv=8eaf040469f71c23 b0=94 blast=98
ff_put_qpel8_mc33_old_c s32: fnv=73bb8baa7805af01 b0=a0 blast=98
ff_put_qpel16_mc11_old_c s32: fnv=940c221c9567d3af b0=48 blast=98
ff_put_qpel16_mc31_old_c s32: fnv=a4d4e46b9c93d2aa b0=54 blast=98
ff_put_qpel16_mc12_old_c s32: fnv=0ac86a06ad389f8c b0=7d blast=98
ff_put_qpel16_mc32_old_c s32: fnv=b6f682dbb478ce0e b0=83 blast=98
ff_put_qpel16_mc13_old_c s32: fnv=84588e22167330fd b0=94 blast=98
ff_put_qpel16_mc33_old_c s32: fnv=ee0c31d04f2b8163 b0=a0 blast=98
ff_put_no_rnd_qpel8_mc11_old_c s32: fnv=ee84280e4e836d98 b0=48 blast=98
ff_put_no_rnd_qpel8_mc31_old_c s32: fnv=3f43d56280a40b18 b0=54 blast=98
ff_put_no_rnd_qpel8_mc12_old_c s32: fnv=2ef2da79dd268112 b0=7c blast=98
ff_put_no_rnd_qpel8_mc32_old_c s32: fnv=bae419ad4ad7d8cc b0=83 blast=98
ff_put_no_rnd_qpel8_mc13_old_c s32: fnv=e2ee49d7ed79532a b0=94 blast=98
ff_put_no_rnd_qpel8_mc33_old_c s32: fnv=d5d97b0ca5ed9455 b0=a0 blast=98
ff_put_no_rnd_qpel16_mc11_old_c s32: fnv=a64f5d4fb9d1b30a b0=48 blast=98
ff_put_no_rnd_qpel16_mc31_old_c s32: fnv=12d4dbb0ce9c38ac b0=54 blast=98
ff_put_no_rnd_qpel16_mc12_old_c s32: fnv=a141bdc84d58ab37 b0=7c blast=98
ff_put_no_rnd_qpel16_mc32_old_c s32: fnv=468d1fb5460fc03f b0=83 blast=98
ff_put_no_rnd_qpel16_mc13_old_c s32: fnv=e6f64de55ae4ee03 b0=94 blast=98
ff_put_no_rnd_qpel16_mc33_old_c s32: fnv=a735009b56f86521 b0=a0 blast=98
ff_avg_qpel8_mc11_old_c s32: fnv=b5102c516304ac44 b0=77 blast=98
ff_avg_qpel8_mc31_old_c s32: fnv=dc59eec2d7bdf01b b0=7d blast=98
ff_avg_qpel8_mc12_old_c s32: fnv=aa080b4d64ce7a12 b0=91 blast=98
ff_avg_qpel8_mc32_old_c s32: fnv=b5b83c895983ec09 b0=94 blast=98
ff_avg_qpel8_mc13_old_c s32: fnv=42780d62fb9f1121 b0=9d blast=98
ff_avg_qpel8_mc33_old_c s32: fnv=9f92dbb15a129fa4 b0=a3 blast=98
ff_avg_qpel16_mc11_old_c s32: fnv=1869be6f7ce65599 b0=77 blast=98
ff_avg_qpel16_mc31_old_c s32: fnv=63466472c0641b0b b0=7d blast=98
ff_avg_qpel16_mc12_old_c s32: fnv=9c1ec5bbc0318054 b0=91 blast=98
ff_avg_qpel16_mc32_old_c s32: fnv=92cb3d639409f897 b0=94 blast=98
ff_avg_qpel16_mc13_old_c s32: fnv=dcbfe7323dd55484 b0=9d blast=98
ff_avg_qpel16_mc33_old_c s32: fnv=424d2023edeee879 b0=a3 blast=98
ff_put_dirac_pixels8_c s32 h8: fnv=34c742a6d27dc5c3 b0=0b blast=98
ff_put_dirac_pixels16_c s32 h8: fnv=b4d61875927d3103 b0=0b blast=98
ff_put_dirac_pixels32_c s32 h8: fnv=806a801587300a83 b0=0b blast=98
ff_put_dirac_pixels8_l2_c s32 h8: fnv=9aad712ded8bc603 b0=15 blast=98
ff_put_dirac_pixels16_l2_c s32 h8: fnv=25cf0b082f8e0083 b0=15 blast=98
ff_put_dirac_pixels32_l2_c s32 h8: fnv=57bd42f382151c03 b0=15 blast=98
ff_put_dirac_pixels8_l4_c s32 h8: fnv=ccdcd177f526b183 b0=28 blast=98
ff_put_dirac_pixels16_l4_c s32 h8: fnv=faa26eeabbcf6943 b0=28 blast=98
ff_put_dirac_pixels32_l4_c s32 h8: fnv=78b6b7080f1c1683 b0=28 blast=98
ff_avg_dirac_pixels8_c s32 h8: fnv=d24fb51ef37e7a83 b0=58 blast=98
ff_avg_dirac_pixels16_c s32 h8: fnv=01e4bd2e312f6783 b0=58 blast=98
ff_avg_dirac_pixels32_c s32 h8: fnv=963c5f96c676f083 b0=58 blast=98
ff_avg_dirac_pixels8_l2_c s32 h8: fnv=0720c94446a66c43 b0=5d blast=98
ff_avg_dirac_pixels16_l2_c s32 h8: fnv=d12123b176d66703 b0=5d blast=98
ff_avg_dirac_pixels32_l2_c s32 h8: fnv=036e3989da28d943 b0=5d blast=98
ff_avg_dirac_pixels8_l4_c s32 h8: fnv=e962f8698bbb64c3 b0=67 blast=98
ff_avg_dirac_pixels16_l4_c s32 h8: fnv=7d6af623f3f1e563 b0=67 blast=98
ff_avg_dirac_pixels32_l4_c s32 h8: fnv=5ea07f3a79a2ce43 b0=67 blast=98"#;

fn qpel_name(f: QpelMcFunc) -> &'static str {
    use rustmpeg_codec_core::qpeldsp::*;
    let entries: [(QpelMcFunc, &'static str); 130] = named_entries![
        ff_put_pixels16x16_c,
        ff_put_pixels8x8_c,
        ff_avg_pixels16x16_c,
        ff_avg_pixels8x8_c,
        put_qpel8_mc10_c,
        put_qpel8_mc20_c,
        put_qpel8_mc30_c,
        put_qpel8_mc01_c,
        put_qpel8_mc02_c,
        put_qpel8_mc03_c,
        put_qpel8_mc11_c,
        put_qpel8_mc31_c,
        put_qpel8_mc13_c,
        put_qpel8_mc33_c,
        put_qpel8_mc21_c,
        put_qpel8_mc23_c,
        put_qpel8_mc12_c,
        put_qpel8_mc32_c,
        put_qpel8_mc22_c,
        put_qpel16_mc10_c,
        put_qpel16_mc20_c,
        put_qpel16_mc30_c,
        put_qpel16_mc01_c,
        put_qpel16_mc02_c,
        put_qpel16_mc03_c,
        put_qpel16_mc11_c,
        put_qpel16_mc31_c,
        put_qpel16_mc13_c,
        put_qpel16_mc33_c,
        put_qpel16_mc21_c,
        put_qpel16_mc23_c,
        put_qpel16_mc12_c,
        put_qpel16_mc32_c,
        put_qpel16_mc22_c,
        avg_qpel8_mc10_c,
        avg_qpel8_mc20_c,
        avg_qpel8_mc30_c,
        avg_qpel8_mc01_c,
        avg_qpel8_mc02_c,
        avg_qpel8_mc03_c,
        avg_qpel8_mc11_c,
        avg_qpel8_mc31_c,
        avg_qpel8_mc13_c,
        avg_qpel8_mc33_c,
        avg_qpel8_mc21_c,
        avg_qpel8_mc23_c,
        avg_qpel8_mc12_c,
        avg_qpel8_mc32_c,
        avg_qpel8_mc22_c,
        avg_qpel16_mc10_c,
        avg_qpel16_mc20_c,
        avg_qpel16_mc30_c,
        avg_qpel16_mc01_c,
        avg_qpel16_mc02_c,
        avg_qpel16_mc03_c,
        avg_qpel16_mc11_c,
        avg_qpel16_mc31_c,
        avg_qpel16_mc13_c,
        avg_qpel16_mc33_c,
        avg_qpel16_mc21_c,
        avg_qpel16_mc23_c,
        avg_qpel16_mc12_c,
        avg_qpel16_mc32_c,
        avg_qpel16_mc22_c,
        put_no_rnd_qpel8_mc10_c,
        put_no_rnd_qpel8_mc20_c,
        put_no_rnd_qpel8_mc30_c,
        put_no_rnd_qpel8_mc01_c,
        put_no_rnd_qpel8_mc02_c,
        put_no_rnd_qpel8_mc03_c,
        put_no_rnd_qpel8_mc11_c,
        put_no_rnd_qpel8_mc31_c,
        put_no_rnd_qpel8_mc13_c,
        put_no_rnd_qpel8_mc33_c,
        put_no_rnd_qpel8_mc21_c,
        put_no_rnd_qpel8_mc23_c,
        put_no_rnd_qpel8_mc12_c,
        put_no_rnd_qpel8_mc32_c,
        put_no_rnd_qpel8_mc22_c,
        put_no_rnd_qpel16_mc10_c,
        put_no_rnd_qpel16_mc20_c,
        put_no_rnd_qpel16_mc30_c,
        put_no_rnd_qpel16_mc01_c,
        put_no_rnd_qpel16_mc02_c,
        put_no_rnd_qpel16_mc03_c,
        put_no_rnd_qpel16_mc11_c,
        put_no_rnd_qpel16_mc31_c,
        put_no_rnd_qpel16_mc13_c,
        put_no_rnd_qpel16_mc33_c,
        put_no_rnd_qpel16_mc21_c,
        put_no_rnd_qpel16_mc23_c,
        put_no_rnd_qpel16_mc12_c,
        put_no_rnd_qpel16_mc32_c,
        put_no_rnd_qpel16_mc22_c,
        ff_put_qpel8_mc11_old_c,
        ff_put_qpel8_mc31_old_c,
        ff_put_qpel8_mc12_old_c,
        ff_put_qpel8_mc32_old_c,
        ff_put_qpel8_mc13_old_c,
        ff_put_qpel8_mc33_old_c,
        ff_put_qpel16_mc11_old_c,
        ff_put_qpel16_mc31_old_c,
        ff_put_qpel16_mc12_old_c,
        ff_put_qpel16_mc32_old_c,
        ff_put_qpel16_mc13_old_c,
        ff_put_qpel16_mc33_old_c,
        ff_put_no_rnd_qpel8_mc11_old_c,
        ff_put_no_rnd_qpel8_mc31_old_c,
        ff_put_no_rnd_qpel8_mc12_old_c,
        ff_put_no_rnd_qpel8_mc32_old_c,
        ff_put_no_rnd_qpel8_mc13_old_c,
        ff_put_no_rnd_qpel8_mc33_old_c,
        ff_put_no_rnd_qpel16_mc11_old_c,
        ff_put_no_rnd_qpel16_mc31_old_c,
        ff_put_no_rnd_qpel16_mc12_old_c,
        ff_put_no_rnd_qpel16_mc32_old_c,
        ff_put_no_rnd_qpel16_mc13_old_c,
        ff_put_no_rnd_qpel16_mc33_old_c,
        ff_avg_qpel8_mc11_old_c,
        ff_avg_qpel8_mc31_old_c,
        ff_avg_qpel8_mc12_old_c,
        ff_avg_qpel8_mc32_old_c,
        ff_avg_qpel8_mc13_old_c,
        ff_avg_qpel8_mc33_old_c,
        ff_avg_qpel16_mc11_old_c,
        ff_avg_qpel16_mc31_old_c,
        ff_avg_qpel16_mc12_old_c,
        ff_avg_qpel16_mc32_old_c,
        ff_avg_qpel16_mc13_old_c,
        ff_avg_qpel16_mc33_old_c,
    ];
    for (g, name) in entries {
        if std::ptr::fn_addr_eq(f, g) {
            return name;
        }
    }
    "?"
}

fn qpel_run(out: &mut String, label: &str, f: QpelMcFunc, stride: isize) {
    let mut src = [0u8; 1024];
    let mut dst = [0u8; 1024];
    fill_src(&mut src);
    fill_dst(&mut dst);
    f(&mut dst, &src, stride);
    let _ = writeln!(
        out,
        "{label} s{stride}: fnv={:016x} b0={:02x} blast={:02x}",
        fnv_bytes(&dst),
        dst[0],
        dst[1023]
    );
}

fn digest_qpel(c: &QpelDSPContext) -> u64 {
    let mut h: u64 = 1_469_598_103_934_665_603;
    for t in 0..3 {
        for sz in 0..2 {
            for mc in 0..16 {
                let f = match t {
                    0 => c.put_qpel_pixels_tab[sz][mc],
                    1 => c.put_no_rnd_qpel_pixels_tab[sz][mc],
                    _ => c.avg_qpel_pixels_tab[sz][mc],
                };
                let mut src = [0u8; 1024];
                let mut dst = [0u8; 1024];
                fill_src(&mut src);
                fill_dst(&mut dst);
                f(&mut dst, &src, 17);
                for &b in &dst {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(1_099_511_628_211);
                }
            }
        }
    }
    h
}

fn qpeldsp_driver_output() -> String {
    use rustmpeg_codec_core::qpeldsp::*;
    let mut out = String::new();
    let mut c = QpelDSPContext::default();
    ff_qpeldsp_init(&mut c);

    for sz in 0..2 {
        let _ = write!(out, "put[{sz}]:");
        for mc in 0..16 {
            let _ = write!(
                out,
                "{}{}",
                if mc == 0 { "" } else { "," },
                qpel_name(c.put_qpel_pixels_tab[sz][mc])
            );
        }
        out.push('\n');
    }
    for sz in 0..2 {
        let _ = write!(out, "avg[{sz}]:");
        for mc in 0..16 {
            let _ = write!(
                out,
                "{}{}",
                if mc == 0 { "" } else { "," },
                qpel_name(c.avg_qpel_pixels_tab[sz][mc])
            );
        }
        out.push('\n');
    }
    for sz in 0..2 {
        let _ = write!(out, "put_no_rnd[{sz}]:");
        for mc in 0..16 {
            let _ = write!(
                out,
                "{}{}",
                if mc == 0 { "" } else { "," },
                qpel_name(c.put_no_rnd_qpel_pixels_tab[sz][mc])
            );
        }
        out.push('\n');
    }

    for sz in 0..2 {
        for mc in 0..16 {
            let label = format!("put[{sz}][{mc}]");
            qpel_run(&mut out, &label, c.put_qpel_pixels_tab[sz][mc], 32);
        }
    }
    for sz in 0..2 {
        for mc in 0..16 {
            let label = format!("avg[{sz}][{mc}]");
            qpel_run(&mut out, &label, c.avg_qpel_pixels_tab[sz][mc], 32);
        }
    }
    for sz in 0..2 {
        for mc in 0..16 {
            let label = format!("put_no_rnd[{sz}][{mc}]");
            qpel_run(
                &mut out,
                &label,
                c.put_no_rnd_qpel_pixels_tab[sz][mc],
                32,
            );
        }
    }
    let _ = writeln!(
        out,
        "all tables stride17 digest: fnv={:016x}",
        digest_qpel(&c)
    );

    {
        let mut src = [0u8; 1024];
        let mut src2 = [0u8; 1024];
        let mut dst = [0u8; 1024];
        fill_src(&mut src);
        for (i, b) in src2.iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        fill_dst(&mut dst);
        ff_put_pixels8x8_c(&mut dst, &src, 32);
        let _ = writeln!(
            out,
            "ff_put_pixels8x8_c s32: fnv={:016x} b0={:02x} blast={:02x}",
            fnv_bytes(&dst),
            dst[0],
            dst[1023]
        );
        fill_dst(&mut dst);
        ff_avg_pixels8x8_c(&mut dst, &src, 32);
        let _ = writeln!(
            out,
            "ff_avg_pixels8x8_c s32: fnv={:016x} b0={:02x} blast={:02x}",
            fnv_bytes(&dst),
            dst[0],
            dst[1023]
        );
        fill_dst(&mut dst);
        ff_put_pixels16x16_c(&mut dst, &src, 32);
        let _ = writeln!(
            out,
            "ff_put_pixels16x16_c s32: fnv={:016x} b0={:02x} blast={:02x}",
            fnv_bytes(&dst),
            dst[0],
            dst[1023]
        );
        fill_dst(&mut dst);
        ff_avg_pixels16x16_c(&mut dst, &src, 32);
        let _ = writeln!(
            out,
            "ff_avg_pixels16x16_c s32: fnv={:016x} b0={:02x} blast={:02x}",
            fnv_bytes(&dst),
            dst[0],
            dst[1023]
        );
        fill_dst(&mut dst);
        ff_put_pixels8_l2_8(&mut dst, &src, &src2, 32, 32, 32, 8);
        let _ = writeln!(
            out,
            "ff_put_pixels8_l2_8 s32: fnv={:016x} b0={:02x} blast={:02x}",
            fnv_bytes(&dst),
            dst[0],
            dst[1023]
        );
    }

    {
        let old_entries: [(QpelMcFunc, &'static str); 36] = named_entries![
            ff_put_qpel8_mc11_old_c,
            ff_put_qpel8_mc31_old_c,
            ff_put_qpel8_mc12_old_c,
            ff_put_qpel8_mc32_old_c,
            ff_put_qpel8_mc13_old_c,
            ff_put_qpel8_mc33_old_c,
            ff_put_qpel16_mc11_old_c,
            ff_put_qpel16_mc31_old_c,
            ff_put_qpel16_mc12_old_c,
            ff_put_qpel16_mc32_old_c,
            ff_put_qpel16_mc13_old_c,
            ff_put_qpel16_mc33_old_c,
            ff_put_no_rnd_qpel8_mc11_old_c,
            ff_put_no_rnd_qpel8_mc31_old_c,
            ff_put_no_rnd_qpel8_mc12_old_c,
            ff_put_no_rnd_qpel8_mc32_old_c,
            ff_put_no_rnd_qpel8_mc13_old_c,
            ff_put_no_rnd_qpel8_mc33_old_c,
            ff_put_no_rnd_qpel16_mc11_old_c,
            ff_put_no_rnd_qpel16_mc31_old_c,
            ff_put_no_rnd_qpel16_mc12_old_c,
            ff_put_no_rnd_qpel16_mc32_old_c,
            ff_put_no_rnd_qpel16_mc13_old_c,
            ff_put_no_rnd_qpel16_mc33_old_c,
            ff_avg_qpel8_mc11_old_c,
            ff_avg_qpel8_mc31_old_c,
            ff_avg_qpel8_mc12_old_c,
            ff_avg_qpel8_mc32_old_c,
            ff_avg_qpel8_mc13_old_c,
            ff_avg_qpel8_mc33_old_c,
            ff_avg_qpel16_mc11_old_c,
            ff_avg_qpel16_mc31_old_c,
            ff_avg_qpel16_mc12_old_c,
            ff_avg_qpel16_mc32_old_c,
            ff_avg_qpel16_mc13_old_c,
            ff_avg_qpel16_mc33_old_c,
        ];
        for (f, label) in old_entries {
            qpel_run(&mut out, label, f, 32);
        }
    }

    {
        type DiracFn = fn(&mut [u8], &[&[u8]; 5], isize, i32);
        let dirac_entries: [(DiracFn, &'static str); 18] = named_entries![
            ff_put_dirac_pixels8_c,
            ff_put_dirac_pixels16_c,
            ff_put_dirac_pixels32_c,
            ff_put_dirac_pixels8_l2_c,
            ff_put_dirac_pixels16_l2_c,
            ff_put_dirac_pixels32_l2_c,
            ff_put_dirac_pixels8_l4_c,
            ff_put_dirac_pixels16_l4_c,
            ff_put_dirac_pixels32_l4_c,
            ff_avg_dirac_pixels8_c,
            ff_avg_dirac_pixels16_c,
            ff_avg_dirac_pixels32_c,
            ff_avg_dirac_pixels8_l2_c,
            ff_avg_dirac_pixels16_l2_c,
            ff_avg_dirac_pixels32_l2_c,
            ff_avg_dirac_pixels8_l4_c,
            ff_avg_dirac_pixels16_l4_c,
            ff_avg_dirac_pixels32_l4_c,
        ];
        let mut planes = [[0u8; 1024]; 5];
        for (p, plane) in planes.iter_mut().enumerate() {
            for (i, b) in plane.iter_mut().enumerate() {
                *b = ((i * 37 + p * 19 + 11) & 0xFF) as u8;
            }
        }
        let ptrs: [&[u8]; 5] = [
            &planes[0], &planes[1], &planes[2], &planes[3], &planes[4],
        ];
        for (f, label) in dirac_entries {
            let mut dst = [0u8; 1024];
            fill_dst(&mut dst);
            f(&mut dst, &ptrs, 32, 8);
            let _ = writeln!(
                out,
                "{label} s32 h8: fnv={:016x} b0={:02x} blast={:02x}",
                fnv_bytes(&dst),
                dst[0],
                dst[1023]
            );
        }
    }

    out
}

#[test]
fn qpeldsp_matches_c_oracle() {
    let got = qpeldsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), QPEL_ORACLE);
}

// ===========================================================================
// libavcodec/tpeldsp.c + tpeldsp.h + pel_template.c
// ===========================================================================

const TPEL_ORACLE: &str = r#"put[0]=put_tpel_pixels_mc00_c
put[1]=put_tpel_pixels_mc10_c
put[2]=put_tpel_pixels_mc20_c
put[3]=sentinel_mc
put[4]=put_tpel_pixels_mc01_c
put[5]=put_tpel_pixels_mc11_c
put[6]=put_tpel_pixels_mc21_c
put[7]=sentinel_mc
put[8]=put_tpel_pixels_mc02_c
put[9]=put_tpel_pixels_mc12_c
put[10]=put_tpel_pixels_mc22_c
avg[0]=avg_tpel_pixels_mc00_c
avg[1]=avg_tpel_pixels_mc10_c
avg[2]=avg_tpel_pixels_mc20_c
avg[3]=sentinel_mc
avg[4]=avg_tpel_pixels_mc01_c
avg[5]=avg_tpel_pixels_mc11_c
avg[6]=avg_tpel_pixels_mc21_c
avg[7]=sentinel_mc
avg[8]=avg_tpel_pixels_mc02_c
avg[9]=avg_tpel_pixels_mc12_c
avg[10]=avg_tpel_pixels_mc22_c
put[0] s32 w8 h8: fnv=34c742a6d27dc5c3 b0=0b blast=98
put[1] s32 w8 h8: fnv=05606297694480aa b0=17 blast=98
put[2] s32 w8 h8: fnv=569ea1582d726e8a b0=24 blast=98
put[4] s32 w8 h8: fnv=faed4cb4961195cb b0=40 blast=98
put[5] s32 w8 h8: fnv=0233c10d339c0ba0 b0=5d blast=98
put[6] s32 w8 h8: fnv=5632b2459e7505d1 b0=63 blast=98
put[8] s32 w8 h8: fnv=25f3191507ecd2c3 b0=76 blast=98
put[9] s32 w8 h8: fnv=31124d66561954e9 b0=78 blast=98
put[10] s32 w8 h8: fnv=4b41df17389ebd40 b0=7e blast=98
avg[0] s32 w8 h8: fnv=d24fb51ef37e7a83 b0=58 blast=98
avg[1] s32 w8 h8: fnv=1186cfa23084e1f1 b0=5e blast=98
avg[2] s32 w8 h8: fnv=410dd221c57cd009 b0=65 blast=98
avg[4] s32 w8 h8: fnv=1e637e71e0bda923 b0=73 blast=98
avg[5] s32 w8 h8: fnv=bbbd8a992b5dc11a b0=81 blast=98
avg[6] s32 w8 h8: fnv=12d153f1de08d544 b0=84 blast=98
avg[8] s32 w8 h8: fnv=40a751cf18f66e4b b0=8e blast=98
avg[9] s32 w8 h8: fnv=feaa0a3eb79ccf5c b0=8f blast=98
avg[10] s32 w8 h8: fnv=cd2a2a2343b15e52 b0=92 blast=98
put widths digest: fnv=1019fd255a92c315
avg widths digest: fnv=2d8c18b71da1ffd2
put[0] w3 noop s32 w3 h4: fnv=383973a8e3c8b783 b0=a5 blast=98
avg[0] w3 noop s32 w3 h4: fnv=383973a8e3c8b783 b0=a5 blast=98
put[5] w0 s32 w0 h4: fnv=383973a8e3c8b783 b0=a5 blast=98
put[5] h0 s32 w8 h0: fnv=383973a8e3c8b783 b0=a5 blast=98"#;

fn sentinel_mc(_dst: &mut [u8], _src: &[u8], _stride: i32, _w: i32, _h: i32) {}

fn tpel_name(f: Option<TpelMcFunc>) -> &'static str {
    use rustmpeg_codec_core::tpeldsp::*;
    let f = match f {
        Some(f) => f,
        None => return "?",
    };
    let entries: [(TpelMcFunc, &'static str); 19] = named_entries![
        put_tpel_pixels_mc00_c,
        put_tpel_pixels_mc10_c,
        put_tpel_pixels_mc20_c,
        put_tpel_pixels_mc01_c,
        put_tpel_pixels_mc11_c,
        put_tpel_pixels_mc21_c,
        put_tpel_pixels_mc02_c,
        put_tpel_pixels_mc12_c,
        put_tpel_pixels_mc22_c,
        avg_tpel_pixels_mc00_c,
        avg_tpel_pixels_mc10_c,
        avg_tpel_pixels_mc20_c,
        avg_tpel_pixels_mc01_c,
        avg_tpel_pixels_mc11_c,
        avg_tpel_pixels_mc21_c,
        avg_tpel_pixels_mc02_c,
        avg_tpel_pixels_mc12_c,
        avg_tpel_pixels_mc22_c,
        sentinel_mc,
    ];
    for (g, name) in entries {
        if std::ptr::fn_addr_eq(f, g) {
            return name;
        }
    }
    "?"
}

fn tpel_run(out: &mut String, label: &str, f: TpelMcFunc, stride: i32, w: i32, h: i32) {
    let mut src = [0u8; 1024];
    let mut dst = [0u8; 1024];
    fill_src(&mut src);
    fill_dst(&mut dst);
    f(&mut dst, &src, stride, w, h);
    let _ = writeln!(
        out,
        "{label} s{stride} w{w} h{h}: fnv={:016x} b0={:02x} blast={:02x}",
        fnv_bytes(&dst),
        dst[0],
        dst[1023]
    );
}

fn digest_tpel_widths(c: &TpelDSPContext, which: usize) -> u64 {
    let idxs = [0usize, 1, 2, 4, 5, 6, 8, 9, 10];
    let widths = [2i32, 4, 8, 16];
    let mut h: u64 = 1_469_598_103_934_665_603;
    for &k in &idxs {
        for &wi in &widths {
            let mut src = [0u8; 1024];
            let mut dst = [0u8; 1024];
            fill_src(&mut src);
            fill_dst(&mut dst);
            let f = if which == 0 {
                c.put_tpel_pixels_tab[k].unwrap()
            } else {
                c.avg_tpel_pixels_tab[k].unwrap()
            };
            f(&mut dst, &src, 32, wi, 4);
            for &b in &dst {
                h ^= u64::from(b);
                h = h.wrapping_mul(1_099_511_628_211);
            }
        }
    }
    h
}

fn tpeldsp_driver_output() -> String {
    use rustmpeg_codec_core::tpeldsp::*;
    let mut out = String::new();
    let mut c = TpelDSPContext {
        put_tpel_pixels_tab: [Some(sentinel_mc); 11],
        avg_tpel_pixels_tab: [Some(sentinel_mc); 11],
    };
    ff_tpeldsp_init(&mut c);
    for i in 0..11 {
        let _ = writeln!(out, "put[{i}]={}", tpel_name(c.put_tpel_pixels_tab[i]));
    }
    for i in 0..11 {
        let _ = writeln!(out, "avg[{i}]={}", tpel_name(c.avg_tpel_pixels_tab[i]));
    }

    let idxs = [0usize, 1, 2, 4, 5, 6, 8, 9, 10];
    for &k in &idxs {
        let label = format!("put[{k}]");
        tpel_run(&mut out, &label, c.put_tpel_pixels_tab[k].unwrap(), 32, 8, 8);
    }
    for &k in &idxs {
        let label = format!("avg[{k}]");
        tpel_run(&mut out, &label, c.avg_tpel_pixels_tab[k].unwrap(), 32, 8, 8);
    }
    let _ = writeln!(
        out,
        "put widths digest: fnv={:016x}",
        digest_tpel_widths(&c, 0)
    );
    let _ = writeln!(
        out,
        "avg widths digest: fnv={:016x}",
        digest_tpel_widths(&c, 1)
    );
    tpel_run(
        &mut out,
        "put[0] w3 noop",
        c.put_tpel_pixels_tab[0].unwrap(),
        32,
        3,
        4,
    );
    tpel_run(
        &mut out,
        "avg[0] w3 noop",
        c.avg_tpel_pixels_tab[0].unwrap(),
        32,
        3,
        4,
    );
    tpel_run(
        &mut out,
        "put[5] w0",
        c.put_tpel_pixels_tab[5].unwrap(),
        32,
        0,
        4,
    );
    tpel_run(
        &mut out,
        "put[5] h0",
        c.put_tpel_pixels_tab[5].unwrap(),
        32,
        8,
        0,
    );
    out
}

#[test]
fn tpeldsp_matches_c_oracle() {
    let got = tpeldsp_driver_output();
    assert_eq!(got.strip_suffix('\n').unwrap_or(&got), TPEL_ORACLE);
}

// ===========================================================================
// Direct API checks for traps and safety boundaries
// ===========================================================================

#[test]
fn hpeldsp_direct_tables_and_traps() {
    use rustmpeg_codec_core::hpeldsp::*;

    let mut c = HpelDSPContext::default();
    ff_hpeldsp_init(&mut c, 0);

    // row [2] of put_no_rnd_pixels_tab is never initialised by C.
    assert!(c.put_no_rnd_pixels_tab[2].iter().all(|f| f.is_none()));
    // C macro aliases.
    assert!(std::ptr::fn_addr_eq(
        c.put_no_rnd_pixels_tab[0][0].unwrap(),
        put_pixels16_8_c as OpPixelsFunc
    ));
    assert!(std::ptr::fn_addr_eq(
        c.put_no_rnd_pixels_tab[1][0].unwrap(),
        put_pixels8_8_c as OpPixelsFunc
    ));
    assert!(std::ptr::fn_addr_eq(
        c.avg_no_rnd_pixels_tab[0],
        avg_pixels16_8_c as OpPixelsFunc
    ));

    // avg_pixels2_xy2_8_c is actually a put (C FIXME non put).
    let src: Vec<u8> = (0..1024).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let mut a = [0xA5u8; 1024];
    let mut b = [0xA5u8; 1024];
    (c.put_pixels_tab[3][3])(&mut a, &src, 32, 4);
    (c.avg_pixels_tab[3][3])(&mut b, &src, 32, 4);
    assert_eq!(a, b);

    // h <= 0 writes nothing.
    let mut untouched = [0x5Au8; 1024];
    put_pixels16_8_c(&mut untouched, &src, 32, 0);
    put_pixels16_x2_8_c(&mut untouched, &src, 32, -2);
    avg_pixels8_y2_8_c(&mut untouched, &src, 32, 0);
    assert!(untouched.iter().all(|&v| v == 0x5A));

    // rnd_avg32/no_rnd_avg32 are bytewise rnd_avg_byte/no_rnd_avg_byte.
    let (x, y) = (0x11_22_33_44u32, 0x55_66_77_88u32);
    let mut r = 0u32;
    let mut n = 0u32;
    for k in 0..4 {
        let xa = ((x >> (8 * k)) & 0xFF) as u8;
        let ya = ((y >> (8 * k)) & 0xFF) as u8;
        r |= u32::from(rnd_avg_byte(xa, ya)) << (8 * k);
        n |= u32::from(no_rnd_avg_byte(xa, ya)) << (8 * k);
    }
    assert_eq!(rnd_avg32(x, y), r);
    assert_eq!(no_rnd_avg32(x, y), n);
}

#[test]
#[should_panic(expected = "negative line_size")]
fn hpeldsp_negative_linesize_is_rejected() {
    use rustmpeg_codec_core::hpeldsp::*;
    let mut block = [0u8; 1024];
    let src = [0u8; 1024];
    put_pixels16_8_c(&mut block, &src, -16, 2);
}

#[test]
fn qpeldsp_direct_tables_and_traps() {
    use rustmpeg_codec_core::qpeldsp::*;

    let mut c = QpelDSPContext::default();
    ff_qpeldsp_init(&mut c);

    assert!(std::ptr::fn_addr_eq(
        c.put_qpel_pixels_tab[0][0],
        ff_put_pixels16x16_c as QpelMcFunc
    ));
    assert!(std::ptr::fn_addr_eq(
        c.put_qpel_pixels_tab[1][0],
        ff_put_pixels8x8_c as QpelMcFunc
    ));
    assert!(std::ptr::fn_addr_eq(
        c.avg_qpel_pixels_tab[0][0],
        ff_avg_pixels16x16_c as QpelMcFunc
    ));
    assert!(std::ptr::fn_addr_eq(
        c.put_no_rnd_qpel_pixels_tab[0][0],
        ff_put_pixels16x16_c as QpelMcFunc
    ));
    assert_eq!(MAX_NEG_CROP, 1024);

    // ff_put_pixels8_l2_8 uses the rounding average, (a + b + 1) >> 1.
    let src1 = [0u8; 1024];
    let src2 = [255u8; 1024];
    let mut dst = [0u8; 1024];
    ff_put_pixels8_l2_8(&mut dst, &src1, &src2, 32, 32, 32, 8);
    assert_eq!(dst[0], 128);
    assert_eq!(dst[7 * 32 + 7], 128);

    // The exported *_old_c paths are not generally identical to the table
    // path (documented trap).
    let mut src = [0u8; 1024];
    fill_src(&mut src);
    let mut t = [0u8; 1024];
    let mut o = [0u8; 1024];
    (c.put_qpel_pixels_tab[1][5])(&mut t, &src, 32);
    ff_put_qpel8_mc11_old_c(&mut o, &src, 32);
    assert_ne!(t, o);
}

#[test]
#[should_panic(expected = "negative stride")]
fn qpeldsp_negative_stride_is_rejected() {
    use rustmpeg_codec_core::qpeldsp::*;
    let mut dst = [0u8; 1024];
    let src = [0u8; 1024];
    ff_put_pixels8x8_c(&mut dst, &src, -8);
}

#[test]
fn tpeldsp_direct_tables_and_traps() {
    use rustmpeg_codec_core::tpeldsp::*;

    let mut c = TpelDSPContext::default();
    assert!(c.put_tpel_pixels_tab[3].is_none());
    assert!(c.put_tpel_pixels_tab[7].is_none());
    assert!(c.avg_tpel_pixels_tab[3].is_none());
    assert!(c.avg_tpel_pixels_tab[7].is_none());

    // ff_tpeldsp_init leaves slots 3 and 7 untouched.
    c.put_tpel_pixels_tab[3] = Some(put_tpel_pixels_mc00_c);
    c.avg_tpel_pixels_tab[7] = Some(avg_tpel_pixels_mc00_c);
    ff_tpeldsp_init(&mut c);
    assert!(c.put_tpel_pixels_tab[3].is_some());
    assert!(c.avg_tpel_pixels_tab[7].is_some());

    // mc00 switch has no default: unsupported widths write nothing.
    let src = [0x5Au8; 1024];
    let mut dst = [0xABu8; 1024];
    put_tpel_pixels_mc00_c(&mut dst, &src, 32, 3, 4);
    avg_tpel_pixels_mc00_c(&mut dst, &src, 32, 0, 4);
    put_tpel_pixels_mc00_c(&mut dst, &src, 32, 32, 4);
    assert!(dst.iter().all(|&v| v == 0xAB));

    // h <= 0 writes nothing.
    put_tpel_pixels_mc11_c(&mut dst, &src, 32, 8, -1);
    avg_tpel_pixels_mc22_c(&mut dst, &src, 32, 8, 0);
    assert!(dst.iter().all(|&v| v == 0xAB));

    // Supported mc00 widths copy the block.
    for &w in &[2i32, 4, 8, 16] {
        let mut d = [0xABu8; 1024];
        put_tpel_pixels_mc00_c(&mut d, &src, 32, w, 3);
        for y in 0..3usize {
            for x in 0..(w as usize) {
                assert_eq!(d[y * 32 + x], 0x5A);
            }
            assert_eq!(d[y * 32 + w as usize], 0xAB);
        }
    }
}

#[test]
#[should_panic(expected = "negative line_size")]
fn tpeldsp_negative_linesize_is_rejected() {
    use rustmpeg_codec_core::tpeldsp::*;
    let mut dst = [0u8; 1024];
    let src = [0u8; 1024];
    put_tpel_pixels_mc10_c(&mut dst, &src, -32, 8, 2);
}
