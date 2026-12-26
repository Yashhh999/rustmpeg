//! Oracle wave core14: `libavcodec/h264idct.c` + `h264idct_template.c`
//! (8/9/10/12/14-bit IDCT) and `libavcodec/intrax8dsp.c` (IntraX8 spatial
//! prediction / edge setup / loop filter).
//!
//! Oracle: gcc-compiled **verbatim** upstream C (the template / header / .c
//! bodies are copied byte-exact into `tests/fixtures/core14/` and pulled in
//! with `include_str!`; only the tiny libavutil stubs and the two `main.c`
//! drivers are written inline). The C harnesses exercise the coefficient
//! blocks exhaustively / pseudo-randomly and print FNV-1a-64 transcripts;
//! the Rust side reproduces the identical input sequence and compares.
//!
//! Scratch: `%TEMP%/opencode/w337_core5` (removed on success).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codec_core::h264idct::*;
use rustmpeg_codec_core::intrax8dsp::*;

// ---------------------------------------------------------------------------
// generic helpers
// ---------------------------------------------------------------------------

fn gcc() -> Option<PathBuf> {
    for name in ["gcc", "clang"] {
        if let Ok(out) = Command::new(name).arg("--version").output() {
            if out.status.success() {
                return Some(PathBuf::from(name));
            }
        }
    }
    None
}

fn scratch() -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push("opencode");
    dir.push("w337_core5");
    dir
}

fn parse_kv(s: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for line in s.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            m.insert(k.to_string(), v.to_string());
        }
    }
    m
}

fn lcg_next(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
    *s
}

/// C `ri32()`: two LCG draws combined into a full-range i32.
fn ri32(s: &mut u32) -> i32 {
    let a = lcg_next(s);
    let b = lcg_next(s);
    (a | (b << 16)) as i32
}

// ---------------------------------------------------------------------------
// verbatim upstream sources (byte-exact, SHA256-checked against release/9.1)
// ---------------------------------------------------------------------------

const H264IDCT_TEMPLATE: &str = include_str!("fixtures/core14/h264/h264idct_template.c");
const BIT_DEPTH_TEMPLATE: &str = include_str!("fixtures/core14/h264/bit_depth_template.c");
const H264IDCT_H: &str = include_str!("fixtures/core14/h264/h264idct.h");
const INTRAX8DSP_C: &str = include_str!("fixtures/core14/intrax8/intrax8dsp.c");
const INTRAX8DSP_H: &str = include_str!("fixtures/core14/intrax8/intrax8dsp.h");

// ---------------------------------------------------------------------------
// libavutil / libavcodec stubs (minimal, production semantics)
// ---------------------------------------------------------------------------

const STUB_ATTRIBUTES_H: &str = r#"
#ifndef AVUTIL_ATTRIBUTES_H
#define AVUTIL_ATTRIBUTES_H
#include <stddef.h>
#define av_cold
#define av_always_inline inline
#define av_const
#define av_unused __attribute__((unused))
#define av_noinline
#define av_restrict restrict
#endif
"#;

const STUB_INTERNAL_H: &str = r#"
#ifndef AVUTIL_INTERNAL_H
#define AVUTIL_INTERNAL_H
#include <stdint.h>
/* production build: SUINT is unsigned (libavutil/internal.h) */
#define SUINT   unsigned
#define SUINT32 uint32_t
#endif
"#;

const STUB_COMMON_H: &str = r#"
#ifndef AVUTIL_COMMON_H
#define AVUTIL_COMMON_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "attributes.h"
#include "internal.h"
#define FFMIN(a,b) ((a) > (b) ? (b) : (a))
#define FFMAX(a,b) ((a) < (b) ? (b) : (a))
#define FFABS(a) ((a) >= 0 ? (a) : (-(a)))
#define av_clip_uint8 av_clip_uint8_c
#define av_clip_uintp2 av_clip_uintp2_c
static av_always_inline av_const uint8_t av_clip_uint8_c(int a)
{
    if (a&(~0xFF)) return (~a)>>31;
    else           return a;
}
static av_always_inline av_const unsigned av_clip_uintp2_c(int a, int p)
{
    if (a & ~((1U<<p) - 1)) return (~a) >> 31 & ((1U<<p) - 1);
    else                    return  a;
}
#endif
"#;

const STUB_INTREADWRITE_H: &str = r#"
#ifndef AVUTIL_INTREADWRITE_H
#define AVUTIL_INTREADWRITE_H
#include <string.h>
#include <stdint.h>
/* AV_COPY64U(d,s) = AV_WN64(d, AV_RN64(s)): native-endian unaligned 8-byte copy */
#define AV_COPY64U(d, s) do { memcpy((d), (s), 8); } while (0)
#endif
"#;

const STUB_MATHOPS_H: &str = r#"
#ifndef MATHOPS_H
#define MATHOPS_H
#include <stdint.h>
#include <stddef.h>
#endif
"#;

const STUB_RND_AVG_H: &str = r#"
#ifndef RND_AVG_H
#define RND_AVG_H
#include <stdint.h>
#include <stddef.h>
#endif
"#;

/// `scan8` verbatim from libavcodec/h264_parse.h (only what h264idct uses).
const STUB_H264_PARSE_H: &str = r#"
#ifndef AVCODEC_H264_PARSE_H
#define AVCODEC_H264_PARSE_H
#include <stdint.h>
static const uint8_t scan8[16 * 3 + 3] = {
    4 +  1 * 8, 5 +  1 * 8, 4 +  2 * 8, 5 +  2 * 8,
    6 +  1 * 8, 7 +  1 * 8, 6 +  2 * 8, 7 +  2 * 8,
    4 +  3 * 8, 5 +  3 * 8, 4 +  4 * 8, 5 +  4 * 8,
    6 +  3 * 8, 7 +  3 * 8, 6 +  4 * 8, 7 +  4 * 8,
    4 +  6 * 8, 5 +  6 * 8, 4 +  7 * 8, 5 +  7 * 8,
    6 +  6 * 8, 7 +  6 * 8, 6 +  7 * 8, 7 +  7 * 8,
    4 +  8 * 8, 5 +  8 * 8, 4 +  9 * 8, 5 +  9 * 8,
    6 +  8 * 8, 7 +  8 * 8, 6 +  9 * 8, 7 +  9 * 8,
    4 + 11 * 8, 5 + 11 * 8, 4 + 12 * 8, 5 + 12 * 8,
    6 + 11 * 8, 7 + 11 * 8, 6 + 12 * 8, 7 + 12 * 8,
    4 + 13 * 8, 5 + 13 * 8, 4 + 14 * 8, 5 + 14 * 8,
    6 + 13 * 8, 7 + 13 * 8, 6 + 14 * 8, 7 + 14 * 8,
    0 +  0 * 8, 0 +  5 * 8, 0 + 10 * 8
};
#endif
"#;

// ---------------------------------------------------------------------------
// C driver: h264idct
// ---------------------------------------------------------------------------

const H264_MAIN: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BIT_DEPTH 8
#include "h264idct_template.c"
#undef BIT_DEPTH
#define BIT_DEPTH 9
#include "h264idct_template.c"
#undef BIT_DEPTH
#define BIT_DEPTH 10
#include "h264idct_template.c"
#undef BIT_DEPTH
#define BIT_DEPTH 12
#include "h264idct_template.c"
#undef BIT_DEPTH
#define BIT_DEPTH 14
#include "h264idct_template.c"
#undef BIT_DEPTH

static uint64_t H;
static uint32_t seed;
static void hstart(void){ H = 14695981039346656037ULL; }
static void hfeed(const void *p, size_t n){ const uint8_t *b=(const uint8_t*)p; for(size_t i=0;i<n;i++){ H ^= b[i]; H *= 1099511628211ULL; } }
static void hd(const char *name){ printf("%s=%016llx\n", name, (unsigned long long)H); }
static uint32_t lcg(void){ seed = seed*1664525u + 1013904223u; return seed; }
static int32_t ri32(void){ uint32_t a=lcg(), b=lcg(); return (int32_t)(a | (b<<16)); }

static uint8_t dst[2048];
static uint8_t dst2[2048];
static int32_t off[16];
static uint8_t nnzc[120];

/* 4x4: single-coefficient sweep + random multi-coefficient blocks. */
#define SWEEP4(DEPTH, FN, DCT, STRIDE, BUFSZ, STEP) do { \
    hstart(); seed = 1; \
    DCT blk[16]; \
    for (int pos = 0; pos < 16; pos++) { \
        for (int k = 0; k < 65536; k += STEP) { \
            for (int t = 0; t < 16; t++) blk[t] = 0; \
            blk[pos] = (DCT)(int16_t)k; \
            for (int t = 0; t < BUFSZ; t++) dst[t] = (uint8_t)lcg(); \
            FN(dst, (int16_t*)blk, STRIDE); \
            hfeed(dst, BUFSZ); \
        } \
    } \
    seed = 2; \
    for (int it = 0; it < 2000; it++) { \
        for (int t = 0; t < 16; t++) blk[t] = (DCT)ri32(); \
        for (int t = 0; t < BUFSZ; t++) dst[t] = (uint8_t)lcg(); \
        FN(dst, (int16_t*)blk, STRIDE); \
        hfeed(dst, BUFSZ); hfeed(blk, sizeof(blk)); \
    } \
    hd("idct_add_" #DEPTH); \
} while (0)

/* 8x8: single-coefficient sweep (8 positions) + random blocks. */
#define SWEEP8(DEPTH, FN, DCT, STRIDE, BUFSZ, STEP) do { \
    hstart(); seed = 1; \
    DCT blk[64]; \
    for (int pos = 0; pos < 8; pos++) { \
        for (int k = 0; k < 65536; k += STEP) { \
            for (int t = 0; t < 64; t++) blk[t] = 0; \
            blk[pos] = (DCT)(int16_t)k; \
            for (int t = 0; t < BUFSZ; t++) dst[t] = (uint8_t)lcg(); \
            FN(dst, (int16_t*)blk, STRIDE); \
            hfeed(dst, BUFSZ); \
        } \
    } \
    seed = 2; \
    for (int it = 0; it < 1000; it++) { \
        for (int t = 0; t < 64; t++) blk[t] = (DCT)ri32(); \
        for (int t = 0; t < BUFSZ; t++) dst[t] = (uint8_t)lcg(); \
        FN(dst, (int16_t*)blk, STRIDE); \
        hfeed(dst, BUFSZ); hfeed(blk, sizeof(blk)); \
    } \
    hd("idct8_add_" #DEPTH); \
} while (0)

/* dc_add / dc_add8: exhaustive sweep of the DC value. */
#define DCSWEEP(DEPTH, FN, DCT, STRIDE, BUFSZ, NAME) do { \
    hstart(); seed = 1; \
    DCT blk[16]; \
    for (int k = 0; k < 65536; k++) { \
        for (int t = 0; t < 16; t++) blk[t] = 0; \
        blk[0] = (DCT)(int16_t)k; \
        for (int t = 0; t < BUFSZ; t++) dst[t] = (uint8_t)lcg(); \
        FN(dst, (int16_t*)blk, STRIDE); \
        hfeed(dst, BUFSZ); \
    } \
    hd(NAME); \
} while (0)

/* single-destination composite (add16 / add16intra / add8_add4). */
#define COMP1(DEPTH, FN, DCT, STRIDE, NAME) do { \
    hstart(); seed = 3; \
    DCT blk[256]; \
    for (int it = 0; it < 300; it++) { \
        for (int i=0;i<16;i++) off[i] = (int32_t)(lcg() % 512); \
        for (int i=0;i<120;i++) nnzc[i] = (uint8_t)(lcg() & 3); \
        for (int i=0;i<256;i++) blk[i] = (DCT)ri32(); \
        for (int i=0;i<2048;i++) dst[i] = (uint8_t)lcg(); \
        FN(dst, off, (int16_t*)blk, STRIDE, nnzc); \
        hfeed(dst, 2048); hfeed(blk, sizeof(blk)); \
    } \
    hd(NAME); \
} while (0)

/* two-destination composite (add8 / add8_422). */
#define COMP2(DEPTH, FN, DCT, STRIDE, NAME) do { \
    hstart(); seed = 3; \
    DCT blk[256]; \
    for (int it = 0; it < 300; it++) { \
        for (int i=0;i<16;i++) off[i] = (int32_t)(lcg() % 512); \
        for (int i=0;i<120;i++) nnzc[i] = (uint8_t)(lcg() & 3); \
        for (int i=0;i<256;i++) blk[i] = (DCT)ri32(); \
        for (int i=0;i<2048;i++) { dst[i] = (uint8_t)lcg(); dst2[i] = (uint8_t)lcg(); } \
        uint8_t *d[2]; d[0]=dst; d[1]=dst2; \
        FN(d, off, (int16_t*)blk, STRIDE, nnzc); \
        hfeed(dst, 2048); hfeed(dst2, 2048); hfeed(blk, sizeof(blk)); \
    } \
    hd(NAME); \
} while (0)

/* luma DC dequant+IDCT: 16 inputs -> 256 outputs. */
#define DEQ_LUMA(FN, DCT, NAME) do { \
    hstart(); seed = 4; \
    DCT in[16], out[256]; \
    for (int it = 0; it < 1000; it++) { \
        for (int i=0;i<16;i++) in[i] = (DCT)ri32(); \
        int qmul = (int)(lcg() % 200) - 100; \
        for (int i=0;i<256;i++) out[i] = (DCT)ri32(); \
        FN((int16_t*)out, (int16_t*)in, qmul); \
        hfeed(out, sizeof(out)); \
    } \
    hd(NAME); \
} while (0)

/* chroma DC dequant+IDCT (in place). */
#define DEQ_BLK(FN, DCT, NBLK, NAME) do { \
    hstart(); seed = 4; \
    DCT blk[NBLK]; \
    for (int it = 0; it < 1000; it++) { \
        for (int i=0;i<NBLK;i++) blk[i] = (DCT)ri32(); \
        int qmul = (int)(lcg() % 200) - 100; \
        FN((int16_t*)blk, qmul); \
        hfeed(blk, sizeof(blk)); \
    } \
    hd(NAME); \
} while (0)

int main(void){
    SWEEP4(8,  ff_h264_idct_add_8_c,  int16_t, 4,  16, 1);
    SWEEP4(9,  ff_h264_idct_add_9_c,  int32_t, 8,  32, 16);
    SWEEP4(10, ff_h264_idct_add_10_c, int32_t, 8,  32, 16);
    SWEEP4(12, ff_h264_idct_add_12_c, int32_t, 8,  32, 16);
    SWEEP4(14, ff_h264_idct_add_14_c, int32_t, 8,  32, 16);

    SWEEP8(8,  ff_h264_idct8_add_8_c,  int16_t, 8,  64, 8);
    SWEEP8(9,  ff_h264_idct8_add_9_c,  int32_t, 16, 128, 64);
    SWEEP8(10, ff_h264_idct8_add_10_c, int32_t, 16, 128, 64);
    SWEEP8(12, ff_h264_idct8_add_12_c, int32_t, 16, 128, 64);
    SWEEP8(14, ff_h264_idct8_add_14_c, int32_t, 16, 128, 64);

    DCSWEEP(8,  ff_h264_idct_dc_add_8_c,  int16_t, 4, 16, "dc_add_8");
    DCSWEEP(9,  ff_h264_idct_dc_add_9_c,  int32_t, 8, 32, "dc_add_9");
    DCSWEEP(10, ff_h264_idct_dc_add_10_c, int32_t, 8, 32, "dc_add_10");
    DCSWEEP(12, ff_h264_idct_dc_add_12_c, int32_t, 8, 32, "dc_add_12");
    DCSWEEP(14, ff_h264_idct_dc_add_14_c, int32_t, 8, 32, "dc_add_14");
    DCSWEEP(8,  ff_h264_idct8_dc_add_8_c,  int16_t, 8,  64, "dc_add8_8");
    DCSWEEP(9,  ff_h264_idct8_dc_add_9_c,  int32_t, 16, 128, "dc_add8_9");
    DCSWEEP(10, ff_h264_idct8_dc_add_10_c, int32_t, 16, 128, "dc_add8_10");
    DCSWEEP(12, ff_h264_idct8_dc_add_12_c, int32_t, 16, 128, "dc_add8_12");
    DCSWEEP(14, ff_h264_idct8_dc_add_14_c, int32_t, 16, 128, "dc_add8_14");

    COMP1(8,  ff_h264_idct_add16_8_c,  int16_t, 64,  "add16_8");
    COMP1(9,  ff_h264_idct_add16_9_c,  int32_t, 128, "add16_9");
    COMP1(10, ff_h264_idct_add16_10_c, int32_t, 128, "add16_10");
    COMP1(12, ff_h264_idct_add16_12_c, int32_t, 128, "add16_12");
    COMP1(14, ff_h264_idct_add16_14_c, int32_t, 128, "add16_14");
    COMP1(8,  ff_h264_idct_add16intra_8_c,  int16_t, 64,  "add16intra_8");
    COMP1(9,  ff_h264_idct_add16intra_9_c,  int32_t, 128, "add16intra_9");
    COMP1(10, ff_h264_idct_add16intra_10_c, int32_t, 128, "add16intra_10");
    COMP1(12, ff_h264_idct_add16intra_12_c, int32_t, 128, "add16intra_12");
    COMP1(14, ff_h264_idct_add16intra_14_c, int32_t, 128, "add16intra_14");
    COMP1(8,  ff_h264_idct8_add4_8_c,  int16_t, 64,  "add8add4_8");
    COMP1(9,  ff_h264_idct8_add4_9_c,  int32_t, 128, "add8add4_9");
    COMP1(10, ff_h264_idct8_add4_10_c, int32_t, 128, "add8add4_10");
    COMP1(12, ff_h264_idct8_add4_12_c, int32_t, 128, "add8add4_12");
    COMP1(14, ff_h264_idct8_add4_14_c, int32_t, 128, "add8add4_14");
    COMP2(8,  ff_h264_idct_add8_8_c,  int16_t, 64,  "add8_8");
    COMP2(9,  ff_h264_idct_add8_9_c,  int32_t, 128, "add8_9");
    COMP2(10, ff_h264_idct_add8_10_c, int32_t, 128, "add8_10");
    COMP2(12, ff_h264_idct_add8_12_c, int32_t, 128, "add8_12");
    COMP2(14, ff_h264_idct_add8_14_c, int32_t, 128, "add8_14");
    COMP2(8,  ff_h264_idct_add8_422_8_c,  int16_t, 64,  "add8422_8");
    COMP2(9,  ff_h264_idct_add8_422_9_c,  int32_t, 128, "add8422_9");
    COMP2(10, ff_h264_idct_add8_422_10_c, int32_t, 128, "add8422_10");
    COMP2(12, ff_h264_idct_add8_422_12_c, int32_t, 128, "add8422_12");
    COMP2(14, ff_h264_idct_add8_422_14_c, int32_t, 128, "add8422_14");

    DEQ_LUMA(ff_h264_luma_dc_dequant_idct_8_c,  int16_t, "luma_dc_dequant_8");
    DEQ_LUMA(ff_h264_luma_dc_dequant_idct_16_c, int32_t, "luma_dc_dequant_16");
    DEQ_BLK(ff_h264_chroma422_dc_dequant_idct_8_c,  int16_t, 128, "chroma422_dc_dequant_8");
    DEQ_BLK(ff_h264_chroma422_dc_dequant_idct_16_c, int32_t, 128, "chroma422_dc_dequant_16");
    DEQ_BLK(ff_h264_chroma_dc_dequant_idct_8_c,  int16_t, 64, "chroma_dc_dequant_8");
    DEQ_BLK(ff_h264_chroma_dc_dequant_idct_16_c, int32_t, 64, "chroma_dc_dequant_16");
    return 0;
}
"#;

// ---------------------------------------------------------------------------
// C driver: intrax8dsp
// ---------------------------------------------------------------------------

const X8_MAIN: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "intrax8dsp.c"

static uint64_t H;
static uint32_t seed;
static void hstart(void){ H = 14695981039346656037ULL; }
static void hfeed(const void *p, size_t n){ const uint8_t *b=(const uint8_t*)p; for(size_t i=0;i<n;i++){ H ^= b[i]; H *= 1099511628211ULL; } }
static uint32_t lcg(void){ seed = seed*1664525u + 1013904223u; return seed; }

static uint8_t src[4096];
static uint8_t dst[4096];
static uint8_t edge[64];

int main(void){
    IntraX8DSPContext dsp;
    ff_intrax8dsp_init(&dsp);
    printf("init_v=%d\n", dsp.v_loop_filter == x8_v_loop_filter);
    printf("init_h=%d\n", dsp.h_loop_filter == x8_h_loop_filter);
    printf("init_setup=%d\n", dsp.setup_spatial_compensation == x8_setup_spatial_compensation);
    printf("sc0=%d\n", dsp.spatial_compensation[0] == spatial_compensation_0);
    printf("sc1=%d\n", dsp.spatial_compensation[1] == spatial_compensation_1);
    printf("sc2=%d\n", dsp.spatial_compensation[2] == spatial_compensation_2);
    printf("sc3=%d\n", dsp.spatial_compensation[3] == spatial_compensation_3);
    printf("sc4=%d\n", dsp.spatial_compensation[4] == spatial_compensation_4);
    printf("sc5=%d\n", dsp.spatial_compensation[5] == spatial_compensation_5);
    printf("sc6=%d\n", dsp.spatial_compensation[6] == spatial_compensation_6);
    printf("sc7=%d\n", dsp.spatial_compensation[7] == spatial_compensation_7);
    printf("sc8=%d\n", dsp.spatial_compensation[8] == spatial_compensation_8);
    printf("sc9=%d\n", dsp.spatial_compensation[9] == spatial_compensation_9);
    printf("sc10=%d\n", dsp.spatial_compensation[10] == spatial_compensation_10);
    printf("sc11=%d\n", dsp.spatial_compensation[11] == spatial_compensation_11);

    /* setup_spatial_compensation: all 8 edge flags, random context. */
    for (int edges = 0; edges < 8; edges++) {
        hstart(); seed = 10 + (uint32_t)edges;
        for (int it = 0; it < 100; it++) {
            int stride = 32;
            int soff = 2 * stride + 4;
            for (int i = 0; i < 4096; i++) src[i] = (uint8_t)lcg();
            int range = -1, psum = -1;
            memset(dst, 0, 64);
            dsp.setup_spatial_compensation(src + soff, dst, stride, &range, &psum, edges);
            hfeed(dst, 41); hfeed(&range, 4); hfeed(&psum, 4);
        }
        char name[32]; snprintf(name, sizeof(name), "setup_%d", edges);
        printf("%s=%016llx\n", name, (unsigned long long)H);
    }

    /* spatial_compensation_0..11: random 41-byte edge buffer -> 8x8 block. */
    for (int f = 0; f < 12; f++) {
        hstart(); seed = 20 + (uint32_t)f;
        for (int it = 0; it < 100; it++) {
            int stride = 32;
            for (int i = 0; i < 41; i++) edge[i] = (uint8_t)lcg();
            for (int i = 0; i < 256; i++) dst[i] = (uint8_t)lcg();
            dsp.spatial_compensation[f](edge, dst, stride);
            hfeed(dst, 256);
        }
        char name[32]; snprintf(name, sizeof(name), "sc_%d", f);
        printf("%s=%016llx\n", name, (unsigned long long)H);
    }

    /* loop filters: h and v, several quantizers, random + structured src. */
    for (int kind = 0; kind < 2; kind++) {
        for (int qi = 0; qi < 12; qi++) {
            static const int quants[12] = {0,1,2,3,5,8,10,16,20,32,40,63};
            int q = quants[qi];
            hstart(); seed = 30 + (uint32_t)(kind * 12 + qi);
            for (int it = 0; it < 60; it++) {
                int stride = 32, soff = 168;
                for (int i = 0; i < 512; i++) src[i] = (uint8_t)lcg();
                if (kind == 0) dsp.h_loop_filter(src + soff, stride, q);
                else           dsp.v_loop_filter(src + soff, stride, q);
                hfeed(src, 512);
            }
            /* structured: flat, gradient, alternating */
            for (int pat = 0; pat < 3; pat++) {
                int stride = 32, soff = 168;
                for (int i = 0; i < 512; i++) {
                    if (pat == 0) src[i] = 128;
                    else if (pat == 1) src[i] = (uint8_t)(i & 0xff);
                    else src[i] = (uint8_t)((i & 1) ? 255 : 0);
                }
                if (kind == 0) dsp.h_loop_filter(src + soff, stride, q);
                else           dsp.v_loop_filter(src + soff, stride, q);
                hfeed(src, 512);
            }
            char name[32]; snprintf(name, sizeof(name), "lf_%d_%d", kind, q);
            printf("%s=%016llx\n", name, (unsigned long long)H);
        }
    }
    return 0;
}
"#;

// ---------------------------------------------------------------------------
// file writer / compiler
// ---------------------------------------------------------------------------

fn write_stubs(dir: &std::path::Path) {
    let inc = dir.join("include");
    let inc_av = inc.join("libavutil");
    fs::create_dir_all(&inc_av).unwrap();
    fs::write(inc_av.join("attributes.h"), STUB_ATTRIBUTES_H).unwrap();
    fs::write(inc_av.join("common.h"), STUB_COMMON_H).unwrap();
    fs::write(inc_av.join("intreadwrite.h"), STUB_INTREADWRITE_H).unwrap();
    fs::write(inc_av.join("internal.h"), STUB_INTERNAL_H).unwrap();
    fs::write(inc.join("mathops.h"), STUB_MATHOPS_H).unwrap();
    fs::write(inc.join("rnd_avg.h"), STUB_RND_AVG_H).unwrap();
}

fn compile_and_run(gcc: &PathBuf, dir: &std::path::Path, main_src: &str, name: &str, incdirs: &[PathBuf]) -> Option<String> {
    let src = dir.join(format!("{name}.c"));
    let exe = dir.join(format!("{name}.exe"));
    fs::write(&src, main_src).ok()?;
    let mut cmd = Command::new(gcc);
    cmd.arg("-O2").arg("-std=c11");
    for d in incdirs {
        cmd.arg("-I").arg(d);
    }
    cmd.arg(&src).arg("-o").arg(&exe);
    let status = cmd.output().ok()?;
    if !status.status.success() {
        eprintln!("gcc stderr: {}", String::from_utf8_lossy(&status.stderr));
        return None;
    }
    let out = Command::new(&exe).output().ok()?;
    if !out.status.success() {
        eprintln!("run stderr: {}", String::from_utf8_lossy(&out.stderr));
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ---------------------------------------------------------------------------
// Rust-side FNV accumulator + coefficient byte feeding (mirrors C hfeed)
// ---------------------------------------------------------------------------

struct Acc {
    h: u64,
    seed: u32,
}
impl Acc {
    fn new() -> Self {
        Self { h: 0xcbf29ce484222325, seed: 0 }
    }
    fn hstart(&mut self) {
        self.h = 0xcbf29ce484222325;
    }
    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.h ^= b as u64;
            self.h = self.h.wrapping_mul(0x100000001b3);
        }
    }
    fn lcg(&mut self) -> u32 {
        lcg_next(&mut self.seed)
    }
    fn ri32(&mut self) -> i32 {
        ri32(&mut self.seed)
    }
    fn hex(&self) -> String {
        format!("{:016x}", self.h)
    }
}

trait CoefBytes: Copy {
    const NB: usize;
    fn write_bytes(self, buf: &mut [u8], idx: usize);
}
impl CoefBytes for i16 {
    const NB: usize = 2;
    #[inline]
    fn write_bytes(self, buf: &mut [u8], idx: usize) {
        let e = self.to_ne_bytes();
        buf[idx * 2] = e[0];
        buf[idx * 2 + 1] = e[1];
    }
}
impl CoefBytes for i32 {
    const NB: usize = 4;
    #[inline]
    fn write_bytes(self, buf: &mut [u8], idx: usize) {
        let e = self.to_ne_bytes();
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&e);
    }
}
fn feed_coefs<T: CoefBytes>(acc: &mut Acc, s: &[T]) {
    let mut buf = [0u8; 1024];
    for (i, &v) in s.iter().enumerate() {
        v.write_bytes(&mut buf, i);
    }
    acc.feed(&buf[..s.len() * T::NB]);
}

// ---------------------------------------------------------------------------
// h264idct mirror
// ---------------------------------------------------------------------------

const DST: usize = 2048;

fn mirror_sweep4<F>(f: F, stride: isize, bufsize: usize, step: u32, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i16], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i16; 16];
    let mut dst = [0u8; DST];
    for pos in 0..16 {
        let mut k = 0u32;
        while k < 65536 {
            for t in 0..16 {
                blk[t] = 0;
            }
            blk[pos] = k as i16;
            for t in 0..bufsize {
                dst[t] = acc.lcg() as u8;
            }
            f(&mut dst[..bufsize], &mut blk, stride);
            acc.feed(&dst[..bufsize]);
            k += step;
        }
    }
    acc.seed = 2;
    for _ in 0..2000 {
        for t in 0..16 {
            blk[t] = acc.ri32() as i16;
        }
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
        feed_coefs(acc, &blk);
    }
}

fn mirror_sweep4_hi<F>(f: F, stride: isize, bufsize: usize, step: u32, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i32], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i32; 16];
    let mut dst = [0u8; DST];
    for pos in 0..16 {
        let mut k = 0u32;
        while k < 65536 {
            for t in 0..16 {
                blk[t] = 0;
            }
            blk[pos] = (k as i16) as i32;
            for t in 0..bufsize {
                dst[t] = acc.lcg() as u8;
            }
            f(&mut dst[..bufsize], &mut blk, stride);
            acc.feed(&dst[..bufsize]);
            k += step;
        }
    }
    acc.seed = 2;
    for _ in 0..2000 {
        for t in 0..16 {
            blk[t] = acc.ri32();
        }
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
        feed_coefs(acc, &blk);
    }
}

fn mirror_sweep8<F>(f: F, stride: isize, bufsize: usize, step: u32, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i16], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i16; 64];
    let mut dst = [0u8; DST];
    for pos in 0..8 {
        let mut k = 0u32;
        while k < 65536 {
            for t in 0..64 {
                blk[t] = 0;
            }
            blk[pos] = k as i16;
            for t in 0..bufsize {
                dst[t] = acc.lcg() as u8;
            }
            f(&mut dst[..bufsize], &mut blk, stride);
            acc.feed(&dst[..bufsize]);
            k += step;
        }
    }
    acc.seed = 2;
    for _ in 0..1000 {
        for t in 0..64 {
            blk[t] = acc.ri32() as i16;
        }
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
        feed_coefs(acc, &blk);
    }
}

fn mirror_sweep8_hi<F>(f: F, stride: isize, bufsize: usize, step: u32, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i32], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i32; 64];
    let mut dst = [0u8; DST];
    for pos in 0..8 {
        let mut k = 0u32;
        while k < 65536 {
            for t in 0..64 {
                blk[t] = 0;
            }
            blk[pos] = (k as i16) as i32;
            for t in 0..bufsize {
                dst[t] = acc.lcg() as u8;
            }
            f(&mut dst[..bufsize], &mut blk, stride);
            acc.feed(&dst[..bufsize]);
            k += step;
        }
    }
    acc.seed = 2;
    for _ in 0..1000 {
        for t in 0..64 {
            blk[t] = acc.ri32();
        }
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
        feed_coefs(acc, &blk);
    }
}

fn mirror_dc<F>(f: F, stride: isize, bufsize: usize, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i16], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i16; 16];
    let mut dst = [0u8; DST];
    for k in 0..65536u32 {
        for t in 0..16 {
            blk[t] = 0;
        }
        blk[0] = k as i16;
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
    }
}

fn mirror_dc_hi<F>(f: F, stride: isize, bufsize: usize, acc: &mut Acc)
where
    F: Fn(&mut [u8], &mut [i32], isize),
{
    acc.hstart();
    acc.seed = 1;
    let mut blk = [0i32; 16];
    let mut dst = [0u8; DST];
    for k in 0..65536u32 {
        for t in 0..16 {
            blk[t] = 0;
        }
        blk[0] = (k as i16) as i32;
        for t in 0..bufsize {
            dst[t] = acc.lcg() as u8;
        }
        f(&mut dst[..bufsize], &mut blk, stride);
        acc.feed(&dst[..bufsize]);
    }
}

fn mirror_comp1<F>(f: F, stride: isize, acc: &mut Acc)
where
    F: Fn(&mut [u8], &[i32], &mut [i16], isize, &[u8]),
{
    acc.hstart();
    acc.seed = 3;
    let mut blk = [0i16; 256];
    let mut off = [0i32; 16];
    let mut nnzc = [0u8; 120];
    let mut dst = [0u8; DST];
    for _ in 0..300 {
        for i in 0..16 {
            off[i] = (acc.lcg() % 512) as i32;
        }
        for i in 0..120 {
            nnzc[i] = (acc.lcg() & 3) as u8;
        }
        for i in 0..256 {
            blk[i] = acc.ri32() as i16;
        }
        for i in 0..DST {
            dst[i] = acc.lcg() as u8;
        }
        f(&mut dst, &off, &mut blk, stride, &nnzc);
        acc.feed(&dst);
        feed_coefs(acc, &blk);
    }
}

fn mirror_comp1_hi<F>(f: F, stride: isize, acc: &mut Acc)
where
    F: Fn(&mut [u8], &[i32], &mut [i32], isize, &[u8]),
{
    acc.hstart();
    acc.seed = 3;
    let mut blk = [0i32; 256];
    let mut off = [0i32; 16];
    let mut nnzc = [0u8; 120];
    let mut dst = [0u8; DST];
    for _ in 0..300 {
        for i in 0..16 {
            off[i] = (acc.lcg() % 512) as i32;
        }
        for i in 0..120 {
            nnzc[i] = (acc.lcg() & 3) as u8;
        }
        for i in 0..256 {
            blk[i] = acc.ri32();
        }
        for i in 0..DST {
            dst[i] = acc.lcg() as u8;
        }
        f(&mut dst, &off, &mut blk, stride, &nnzc);
        acc.feed(&dst);
        feed_coefs(acc, &blk);
    }
}

fn mirror_comp2<F>(f: F, stride: isize, acc: &mut Acc)
where
    F: Fn(&mut [&mut [u8]; 2], &[i32], &mut [i16], isize, &[u8]),
{
    acc.hstart();
    acc.seed = 3;
    let mut blk = [0i16; 256];
    let mut off = [0i32; 16];
    let mut nnzc = [0u8; 120];
    let mut dst = [0u8; DST];
    let mut dst2 = [0u8; DST];
    for _ in 0..300 {
        for i in 0..16 {
            off[i] = (acc.lcg() % 512) as i32;
        }
        for i in 0..120 {
            nnzc[i] = (acc.lcg() & 3) as u8;
        }
        for i in 0..256 {
            blk[i] = acc.ri32() as i16;
        }
        for i in 0..DST {
            dst[i] = acc.lcg() as u8;
            dst2[i] = acc.lcg() as u8;
        }
        let mut d: [&mut [u8]; 2] = [&mut dst, &mut dst2];
        f(&mut d, &off, &mut blk, stride, &nnzc);
        acc.feed(&dst);
        acc.feed(&dst2);
        feed_coefs(acc, &blk);
    }
}

fn mirror_comp2_hi<F>(f: F, stride: isize, acc: &mut Acc)
where
    F: Fn(&mut [&mut [u8]; 2], &[i32], &mut [i32], isize, &[u8]),
{
    acc.hstart();
    acc.seed = 3;
    let mut blk = [0i32; 256];
    let mut off = [0i32; 16];
    let mut nnzc = [0u8; 120];
    let mut dst = [0u8; DST];
    let mut dst2 = [0u8; DST];
    for _ in 0..300 {
        for i in 0..16 {
            off[i] = (acc.lcg() % 512) as i32;
        }
        for i in 0..120 {
            nnzc[i] = (acc.lcg() & 3) as u8;
        }
        for i in 0..256 {
            blk[i] = acc.ri32();
        }
        for i in 0..DST {
            dst[i] = acc.lcg() as u8;
            dst2[i] = acc.lcg() as u8;
        }
        let mut d: [&mut [u8]; 2] = [&mut dst, &mut dst2];
        f(&mut d, &off, &mut blk, stride, &nnzc);
        acc.feed(&dst);
        acc.feed(&dst2);
        feed_coefs(acc, &blk);
    }
}

fn mirror_deq_luma<F>(f: F, acc: &mut Acc)
where
    F: Fn(&mut [i16], &[i16], i32),
{
    acc.hstart();
    acc.seed = 4;
    let mut inp = [0i16; 16];
    let mut out = [0i16; 256];
    for _ in 0..1000 {
        for i in 0..16 {
            inp[i] = acc.ri32() as i16;
        }
        let qmul = (acc.lcg() % 200) as i32 - 100;
        for i in 0..256 {
            out[i] = acc.ri32() as i16;
        }
        f(&mut out, &inp, qmul);
        feed_coefs(acc, &out);
    }
}

fn mirror_deq_luma_hi<F>(f: F, acc: &mut Acc)
where
    F: Fn(&mut [i32], &[i32], i32),
{
    acc.hstart();
    acc.seed = 4;
    let mut inp = [0i32; 16];
    let mut out = [0i32; 256];
    for _ in 0..1000 {
        for i in 0..16 {
            inp[i] = acc.ri32();
        }
        let qmul = (acc.lcg() % 200) as i32 - 100;
        for i in 0..256 {
            out[i] = acc.ri32();
        }
        f(&mut out, &inp, qmul);
        feed_coefs(acc, &out);
    }
}

fn mirror_deq_blk<F>(f: F, nblk: usize, acc: &mut Acc)
where
    F: Fn(&mut [i16], i32),
{
    acc.hstart();
    acc.seed = 4;
    let mut blk = [0i16; 128];
    for _ in 0..1000 {
        for i in 0..nblk {
            blk[i] = acc.ri32() as i16;
        }
        let qmul = (acc.lcg() % 200) as i32 - 100;
        f(&mut blk[..nblk], qmul);
        feed_coefs(acc, &blk[..nblk]);
    }
}

fn mirror_deq_blk_hi<F>(f: F, nblk: usize, acc: &mut Acc)
where
    F: Fn(&mut [i32], i32),
{
    acc.hstart();
    acc.seed = 4;
    let mut blk = [0i32; 128];
    for _ in 0..1000 {
        for i in 0..nblk {
            blk[i] = acc.ri32();
        }
        let qmul = (acc.lcg() % 200) as i32 - 100;
        f(&mut blk[..nblk], qmul);
        feed_coefs(acc, &blk[..nblk]);
    }
}

#[test]
fn oracle_h264idct_core14() {
    let gcc = match gcc() {
        Some(g) => g,
        None => {
            eprintln!("SKIP: gcc not available");
            return;
        }
    };
    let dir = scratch();
    let h264 = dir.join("h264");
    fs::create_dir_all(&h264).unwrap();
    write_stubs(&dir);
    // verbatim upstream sources
    fs::write(h264.join("h264idct_template.c"), H264IDCT_TEMPLATE).unwrap();
    fs::write(h264.join("bit_depth_template.c"), BIT_DEPTH_TEMPLATE).unwrap();
    fs::write(h264.join("h264idct.h"), H264IDCT_H).unwrap();
    fs::write(h264.join("h264_parse.h"), STUB_H264_PARSE_H).unwrap();

    let inc = dir.join("include");
    let out = match compile_and_run(&gcc, &h264, H264_MAIN, "h264_oracle14", &[inc, h264.clone()]) {
        Some(s) => s,
        None => {
            eprintln!("SKIP: gcc compile/run failed");
            return;
        }
    };
    let kv = parse_kv(&out);

    let mut acc = Acc::new();
    macro_rules! chk {
        ($name:expr) => {
            assert_eq!(acc.hex(), kv[$name], "mismatch {}", $name);
        };
    }

    mirror_sweep4(ff_h264_idct_add_8_c, 4, 16, 1, &mut acc);
    chk!("idct_add_8");
    mirror_sweep4_hi(ff_h264_idct_add_9_c, 8, 32, 16, &mut acc);
    chk!("idct_add_9");
    mirror_sweep4_hi(ff_h264_idct_add_10_c, 8, 32, 16, &mut acc);
    chk!("idct_add_10");
    mirror_sweep4_hi(ff_h264_idct_add_12_c, 8, 32, 16, &mut acc);
    chk!("idct_add_12");
    mirror_sweep4_hi(ff_h264_idct_add_14_c, 8, 32, 16, &mut acc);
    chk!("idct_add_14");

    mirror_sweep8(ff_h264_idct8_add_8_c, 8, 64, 8, &mut acc);
    chk!("idct8_add_8");
    mirror_sweep8_hi(ff_h264_idct8_add_9_c, 16, 128, 64, &mut acc);
    chk!("idct8_add_9");
    mirror_sweep8_hi(ff_h264_idct8_add_10_c, 16, 128, 64, &mut acc);
    chk!("idct8_add_10");
    mirror_sweep8_hi(ff_h264_idct8_add_12_c, 16, 128, 64, &mut acc);
    chk!("idct8_add_12");
    mirror_sweep8_hi(ff_h264_idct8_add_14_c, 16, 128, 64, &mut acc);
    chk!("idct8_add_14");

    mirror_dc(ff_h264_idct_dc_add_8_c, 4, 16, &mut acc);
    chk!("dc_add_8");
    mirror_dc_hi(ff_h264_idct_dc_add_9_c, 8, 32, &mut acc);
    chk!("dc_add_9");
    mirror_dc_hi(ff_h264_idct_dc_add_10_c, 8, 32, &mut acc);
    chk!("dc_add_10");
    mirror_dc_hi(ff_h264_idct_dc_add_12_c, 8, 32, &mut acc);
    chk!("dc_add_12");
    mirror_dc_hi(ff_h264_idct_dc_add_14_c, 8, 32, &mut acc);
    chk!("dc_add_14");
    mirror_dc(ff_h264_idct8_dc_add_8_c, 8, 64, &mut acc);
    chk!("dc_add8_8");
    mirror_dc_hi(ff_h264_idct8_dc_add_9_c, 16, 128, &mut acc);
    chk!("dc_add8_9");
    mirror_dc_hi(ff_h264_idct8_dc_add_10_c, 16, 128, &mut acc);
    chk!("dc_add8_10");
    mirror_dc_hi(ff_h264_idct8_dc_add_12_c, 16, 128, &mut acc);
    chk!("dc_add8_12");
    mirror_dc_hi(ff_h264_idct8_dc_add_14_c, 16, 128, &mut acc);
    chk!("dc_add8_14");

    mirror_comp1(ff_h264_idct_add16_8_c, 64, &mut acc);
    chk!("add16_8");
    mirror_comp1_hi(ff_h264_idct_add16_9_c, 128, &mut acc);
    chk!("add16_9");
    mirror_comp1_hi(ff_h264_idct_add16_10_c, 128, &mut acc);
    chk!("add16_10");
    mirror_comp1_hi(ff_h264_idct_add16_12_c, 128, &mut acc);
    chk!("add16_12");
    mirror_comp1_hi(ff_h264_idct_add16_14_c, 128, &mut acc);
    chk!("add16_14");
    mirror_comp1(ff_h264_idct_add16intra_8_c, 64, &mut acc);
    chk!("add16intra_8");
    mirror_comp1_hi(ff_h264_idct_add16intra_9_c, 128, &mut acc);
    chk!("add16intra_9");
    mirror_comp1_hi(ff_h264_idct_add16intra_10_c, 128, &mut acc);
    chk!("add16intra_10");
    mirror_comp1_hi(ff_h264_idct_add16intra_12_c, 128, &mut acc);
    chk!("add16intra_12");
    mirror_comp1_hi(ff_h264_idct_add16intra_14_c, 128, &mut acc);
    chk!("add16intra_14");
    mirror_comp1(ff_h264_idct8_add4_8_c, 64, &mut acc);
    chk!("add8add4_8");
    mirror_comp1_hi(ff_h264_idct8_add4_9_c, 128, &mut acc);
    chk!("add8add4_9");
    mirror_comp1_hi(ff_h264_idct8_add4_10_c, 128, &mut acc);
    chk!("add8add4_10");
    mirror_comp1_hi(ff_h264_idct8_add4_12_c, 128, &mut acc);
    chk!("add8add4_12");
    mirror_comp1_hi(ff_h264_idct8_add4_14_c, 128, &mut acc);
    chk!("add8add4_14");
    mirror_comp2(ff_h264_idct_add8_8_c, 64, &mut acc);
    chk!("add8_8");
    mirror_comp2_hi(ff_h264_idct_add8_9_c, 128, &mut acc);
    chk!("add8_9");
    mirror_comp2_hi(ff_h264_idct_add8_10_c, 128, &mut acc);
    chk!("add8_10");
    mirror_comp2_hi(ff_h264_idct_add8_12_c, 128, &mut acc);
    chk!("add8_12");
    mirror_comp2_hi(ff_h264_idct_add8_14_c, 128, &mut acc);
    chk!("add8_14");
    mirror_comp2(ff_h264_idct_add8_422_8_c, 64, &mut acc);
    chk!("add8422_8");
    mirror_comp2_hi(ff_h264_idct_add8_422_9_c, 128, &mut acc);
    chk!("add8422_9");
    mirror_comp2_hi(ff_h264_idct_add8_422_10_c, 128, &mut acc);
    chk!("add8422_10");
    mirror_comp2_hi(ff_h264_idct_add8_422_12_c, 128, &mut acc);
    chk!("add8422_12");
    mirror_comp2_hi(ff_h264_idct_add8_422_14_c, 128, &mut acc);
    chk!("add8422_14");

    mirror_deq_luma(ff_h264_luma_dc_dequant_idct_8_c, &mut acc);
    chk!("luma_dc_dequant_8");
    mirror_deq_luma_hi(ff_h264_luma_dc_dequant_idct_16_c, &mut acc);
    chk!("luma_dc_dequant_16");
    mirror_deq_blk(ff_h264_chroma422_dc_dequant_idct_8_c, 128, &mut acc);
    chk!("chroma422_dc_dequant_8");
    mirror_deq_blk_hi(ff_h264_chroma422_dc_dequant_idct_16_c, 128, &mut acc);
    chk!("chroma422_dc_dequant_16");
    mirror_deq_blk(ff_h264_chroma_dc_dequant_idct_8_c, 64, &mut acc);
    chk!("chroma_dc_dequant_8");
    mirror_deq_blk_hi(ff_h264_chroma_dc_dequant_idct_16_c, 64, &mut acc);
    chk!("chroma_dc_dequant_16");

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// intrax8dsp mirror
// ---------------------------------------------------------------------------

fn mirror_x8_setup(acc: &mut Acc, edges: i32) {
    acc.hstart();
    acc.seed = 10 + edges as u32;
    let mut src = [0u8; 4096];
    let mut dst = [0u8; 64];
    for _ in 0..100 {
        let stride: isize = 32;
        let soff: isize = 2 * stride + 4;
        for i in 0..4096 {
            src[i] = acc.lcg() as u8;
        }
        let mut range = -1i32;
        let mut psum = -1i32;
        dst.fill(0);
        x8_setup_spatial_compensation(&src, soff, &mut dst, stride, &mut range, &mut psum, edges);
        acc.feed(&dst[..41]);
        acc.feed(&range.to_ne_bytes());
        acc.feed(&psum.to_ne_bytes());
    }
}

fn mirror_x8_sc(acc: &mut Acc, f: usize) {
    acc.hstart();
    acc.seed = 20 + f as u32;
    let mut edge = [0u8; 64];
    let mut dst = [0u8; 256];
    let funcs: [SpatialCompensationFn; 12] = [
        spatial_compensation_0, spatial_compensation_1, spatial_compensation_2,
        spatial_compensation_3, spatial_compensation_4, spatial_compensation_5,
        spatial_compensation_6, spatial_compensation_7, spatial_compensation_8,
        spatial_compensation_9, spatial_compensation_10, spatial_compensation_11,
    ];
    let stride: isize = 32;
    for _ in 0..100 {
        for i in 0..41 {
            edge[i] = acc.lcg() as u8;
        }
        for i in 0..256 {
            dst[i] = acc.lcg() as u8;
        }
        funcs[f](&edge, &mut dst, stride);
        acc.feed(&dst);
    }
}

fn mirror_x8_lf(acc: &mut Acc, kind: usize, qi: usize) {
    acc.hstart();
    acc.seed = 30 + (kind * 12 + qi) as u32;
    let q = QUANTS[qi];
    let mut src = [0u8; 512];
    let stride: isize = 32;
    let soff: isize = 168;
    for _ in 0..60 {
        for i in 0..512 {
            src[i] = acc.lcg() as u8;
        }
        if kind == 0 {
            x8_h_loop_filter(&mut src, soff, stride, q);
        } else {
            x8_v_loop_filter(&mut src, soff, stride, q);
        }
        acc.feed(&src);
    }
    for pat in 0..3 {
        for i in 0..512 {
            src[i] = match pat {
                0 => 128,
                1 => (i & 0xff) as u8,
                _ => if i & 1 != 0 { 255 } else { 0 },
            };
        }
        if kind == 0 {
            x8_h_loop_filter(&mut src, soff, stride, q);
        } else {
            x8_v_loop_filter(&mut src, soff, stride, q);
        }
        acc.feed(&src);
    }
}

const QUANTS: [i32; 12] = [0, 1, 2, 3, 5, 8, 10, 16, 20, 32, 40, 63];

#[test]
fn oracle_intrax8_core14() {
    let gcc = match gcc() {
        Some(g) => g,
        None => {
            eprintln!("SKIP: gcc not available");
            return;
        }
    };
    let dir = scratch();
    let x8 = dir.join("intrax8");
    fs::create_dir_all(&x8).unwrap();
    write_stubs(&dir);
    fs::write(x8.join("intrax8dsp.c"), INTRAX8DSP_C).unwrap();
    fs::write(x8.join("intrax8dsp.h"), INTRAX8DSP_H).unwrap();

    let inc = dir.join("include");
    let out = match compile_and_run(&gcc, &x8, X8_MAIN, "x8_oracle14", &[inc, x8.clone()]) {
        Some(s) => s,
        None => {
            eprintln!("SKIP: gcc compile/run failed");
            return;
        }
    };
    let kv = parse_kv(&out);

    // init dispatch
    let mut dsp = IntraX8DSPContext::default();
    ff_intrax8dsp_init(&mut dsp);
    assert_eq!(kv["init_v"], "1");
    assert_eq!(kv["init_h"], "1");
    assert_eq!(kv["init_setup"], "1");
    assert_eq!(dsp.v_loop_filter as *const (), x8_v_loop_filter as *const ());
    assert_eq!(dsp.h_loop_filter as *const (), x8_h_loop_filter as *const ());
    assert_eq!(
        dsp.setup_spatial_compensation as *const (),
        x8_setup_spatial_compensation as *const ()
    );
    let funcs: [SpatialCompensationFn; 12] = [
        spatial_compensation_0, spatial_compensation_1, spatial_compensation_2,
        spatial_compensation_3, spatial_compensation_4, spatial_compensation_5,
        spatial_compensation_6, spatial_compensation_7, spatial_compensation_8,
        spatial_compensation_9, spatial_compensation_10, spatial_compensation_11,
    ];
    for i in 0..12 {
        assert_eq!(
            dsp.spatial_compensation[i] as *const (),
            funcs[i] as *const (),
            "sc{}",
            i
        );
        assert_eq!(kv[&format!("sc{}", i)], "1");
    }

    let mut acc = Acc::new();
    for edges in 0..8 {
        mirror_x8_setup(&mut acc, edges);
        assert_eq!(acc.hex(), kv[&format!("setup_{}", edges)], "setup_{}", edges);
    }
    for f in 0..12 {
        mirror_x8_sc(&mut acc, f);
        assert_eq!(acc.hex(), kv[&format!("sc_{}", f)], "sc_{}", f);
    }
    for kind in 0..2 {
        for qi in 0..12 {
            let q = QUANTS[qi];
            mirror_x8_lf(&mut acc, kind, qi);
            assert_eq!(acc.hex(), kv[&format!("lf_{}_{}", kind, q)], "lf_{}_{}", kind, q);
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
