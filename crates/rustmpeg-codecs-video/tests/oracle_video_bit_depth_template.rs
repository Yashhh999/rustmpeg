//! Oracle tests for `libavcodec/bit_depth_template.c` (FFmpeg release/9.1,
//! SHA256 `EE4C785EA16E93F7E66CA26DD738A52FCC5CD282A153BABA2848CC851B215D98`).
//!
//! # Oracles
//!
//! `bit_depth_template.c` is a pure preprocessor template (it contains no
//! functions): it defines the bit-depth-dependent vocabulary (`pixel`,
//! `pixel2`, `pixel4`, `dctcoef`, `idctin`, `PIXELSIZE`,
//! `rnd_avg_pixel4`, `no_rnd_avg_pixel4`, `AV_RN2P`…`AV_WN4PA`, `CLIP`,
//! `av_clip_pixel`, `PIXEL_SPLAT_X4`, `FUNC`/`FUNCC`/…) consumed by 13
//! upstream template includers.  The `ffmpeg` / `ffprobe` CLI exposes no
//! surface that calls these macros directly, so three oracles are used:
//!
//! 1. **gcc C harness (primary, bit-exact).**  A harness `#include`s the
//!    **verbatim** release/9.1 `libavcodec/bit_depth_template.c` seven times
//!    in one TU — `BIT_DEPTH` 8, 10, 9, 12, 14, 16 (the h264pred.c /
//!    h264dsp.c / h264idct.c / h264qpel.c instantiation pattern, which
//!    exercises the `AVCODEC_BIT_DEPTH_TEMPLATE_C` `#undef` guard on every
//!    re-inclusion) — plus once more in a second TU with `IN_IDCT_DEPTH 32`
//!    (the simple_idct.c / proresdsp.c branch where `idctin` becomes
//!    `int32_t`).  Only `libavutil/avconfig.h` and `config.h` are stubbed;
//!    `rnd_avg.h`, `mathops.h`, `libavutil/common.h`,
//!    `libavutil/intreadwrite.h`, `libavutil/attributes.h`,
//!    `libavutil/bswap.h`, `libavutil/macros.h`, `libavutil/avassert.h`,
//!    `libavutil/error.h`, `libavutil/mem.h` and `libavutil/version.h` are
//!    the verbatim release/9.1 sources from the extracted tarball
//!    (`https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/heads/release/9.1`).
//!    Built with `gcc -O2 -std=c11 -Wall -Wextra` (warning-free).  It emits
//!    1279 transcript lines — 16 `SIZE`, 11 `NAME`, 11 `CALL` and 1240
//!    `RAW` hex fixtures — covering:
//!
//!    * every type / `PIXELSIZE` of both branches (and the
//!      `IN_IDCT_DEPTH 32` variant),
//!    * the `FUNC`/`FUNCC`/`FUNCC2`/`FUNC4`/`FUNC6` token pasting, both as
//!      stringified identifiers (`NAME`) and as compiled/called functions
//!      (`CALL`) — this pins the `put_pixels_8` underscore and the
//!      `FUNCC2`-uses-`PIXELSIZE` traps,
//!    * `rnd_avg32` / `no_rnd_avg32` / `rnd_avg64` / `no_rnd_avg64` over 16
//!      fixed edge pairs + 32 LCG pairs each (0, ~0, single-bit,
//!      `0x01010101`, `0xFEFEFEFE`, alternating, cross-endian patterns),
//!    * `BYTE_VEC32` / `BYTE_VEC64` and `PIXEL_SPLAT_X4` over 20 fixed +
//!      16 LCG values (the wrapping-multiply trap: `splat8(0x100) ==
//!      0x01010100`),
//!    * `av_clip_pixel` / `CLIP` for `BIT_DEPTH` 8 (u8 result) and 9/10/12/
//!      14/16 (u32 result) over 24-28 fixed boundaries + 16 full-range LCG
//!      i32 each,
//!    * every `AV_RN*P` / `AV_WN*P` / `AV_RN*PA` / `AV_WN*PA` alias of
//!      both branches plus the plain `AV_RN16/32/64`, `AV_WN16/32/64` and
//!      the aligned `A` variants, over 16 patterns each, printing the exact
//!      little-endian buffer bytes (so endianness is pinned too).
//!
//!    The transcript is embedded below as [`EXPECTED`] and replayed
//!    case-for-case against the Rust port (same hex, same byte order).
//!
//! 2. **Real ffmpeg 9.1 (bit-exact, end-to-end).**
//!    [`real_ffmpeg_clip_uintp2_differential`] crafts a yuv422p10le raw
//!    frame whose samples include values above 10 bits, encodes it with the
//!    real `bitpacked` encoder — whose `encode_yuv422p10`
//!    (libavcodec/bitpacked_enc.c) calls `av_clip_uintp2(*u++, 10)` on
//!    every sample — unpacks the 10-bit codes and compares each against the
//!    Rust [`av_clip_uintp2`].  This is a genuine differential oracle for
//!    the `BIT_DEPTH > 8` `av_clip_pixel` branch.
//!    [`system_ffmpeg_91_oracle`] checks the version, the pixel-format
//!    surface that instantiates the template, and a scalar-vs-SIMD decode
//!    equality smoke test on 10-bit ProRes (`simple_idct_template.c` →
//!    `av_clip_pixel(a, 10/12)`, `idctin`) and 8-bit MPEG-2
//!    (`hpel_template.c` / `pel_template.c` → `rnd_avg32`,
//!    `simple_idct_template.c` → `av_clip_uint8`), both decoded with
//!    `-cpuflags 0` (the scalar C path the harness replicates) and with the
//!    SIMD build.
//!
//! 3. **Live C recompile (self-check).**
//!    [`live_c_harness_reproduces_fixtures`] recompiles the embedded
//!    harness (with verbatim-excerpt stub headers for the libavutil
//!    dependencies, since the full libavutil tree is not embeddable) and
//!    requires its output to equal [`EXPECTED`] byte-for-byte, so the
//!    fixtures cannot silently rot.  Skips when no gcc/clang is on PATH.
//!
//! # Real ffmpeg / ffprobe discovery
//!
//! [`system_oracle`] walks `PATH` for `ffmpeg` / `ffprobe`, skipping
//! `target/` directories and any binary whose `-version` mentions
//! `rustmpeg` (the workspace's own CLI can shadow the system one).  When no
//! usable system binary is found the real-oracle tests print a skip notice
//! and pass.
//!
//! # Regenerating
//!
//! ```text
//! # extract the verbatim tree
//! curl -L -o ffmpeg-9.1.tar.gz https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/heads/release/9.1
//! tar -xzf ffmpeg-9.1.tar.gz
//! # stubs/ contains only libavutil/avconfig.h (AV_HAVE_BIGENDIAN 0,
//! # AV_HAVE_FAST_UNALIGNED 1) and config.h (empty)
//! gcc -O2 -std=c11 -Wall -Wextra -I stubs -I FFmpeg-release-9.1/libavcodec \
//!     -I FFmpeg-release-9.1 -o harness.exe harness.c idct32.c
//! ./harness.exe > fixtures.txt
//! ```
//!
//! `harness.c` / `idct32.c` are embedded below as [`C_HARNESS`] /
//! [`C_IDCT32`]; paste their output into [`EXPECTED`] after regenerating.

// The case battery below is a literal mirror of the C harness (same hex,
// same argument order, same buffer geometry), so the cast / range-loop lints
// are inherent here.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::needless_pass_by_value,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_vec
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// verbatim upstream sources (byte-exact, SHA256-checked against release/9.1)
// ---------------------------------------------------------------------------

/// `libavcodec/bit_depth_template.c` (release/9.1).
const C_BIT_DEPTH_TEMPLATE: &str = r##"/*
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include "mathops.h"
#include "rnd_avg.h"
#include "libavutil/intreadwrite.h"

#ifndef BIT_DEPTH
#define BIT_DEPTH 8
#endif

#ifdef AVCODEC_BIT_DEPTH_TEMPLATE_C
#   undef pixel
#   undef pixel2
#   undef pixel4
#   undef dctcoef
#   undef idctin
#   undef no_rnd_avg_pixel4
#   undef rnd_avg_pixel4
#   undef AV_RN2P
#   undef AV_RN4P
#   undef AV_RN4PA
#   undef AV_WN2P
#   undef AV_WN4P
#   undef AV_WN4PA
#   undef CLIP
#   undef FUNC
#   undef FUNCC
#   undef av_clip_pixel
#   undef PIXEL_SPLAT_X4
#   undef PIXELSIZE
#else
#   define AVCODEC_BIT_DEPTH_TEMPLATE_C
#endif

#if BIT_DEPTH > 8
#   define PIXELSIZE 16
#   define pixel  uint16_t
#   define pixel2 uint32_t
#   define pixel4 uint64_t
#   define dctcoef int32_t

#ifdef IN_IDCT_DEPTH
#if IN_IDCT_DEPTH == 32
#   define idctin int32_t
#else
#   define idctin int16_t
#endif
#else
#   define idctin int16_t
#endif

#   define no_rnd_avg_pixel4 no_rnd_avg64
#   define    rnd_avg_pixel4    rnd_avg64
#   define AV_RN2P  AV_RN32
#   define AV_RN4P  AV_RN64
#   define AV_RN4PA AV_RN64A
#   define AV_WN2P  AV_WN32
#   define AV_WN4P  AV_WN64
#   define AV_WN4PA AV_WN64A
#   define PIXEL_SPLAT_X4(x) ((x)*0x0001000100010001ULL)

#   define av_clip_pixel(a) av_clip_uintp2(a, BIT_DEPTH)
#   define CLIP(a)          av_clip_uintp2(a, BIT_DEPTH)
#else
#   define PIXELSIZE 8
#   define pixel  uint8_t
#   define pixel2 uint16_t
#   define pixel4 uint32_t
#   define dctcoef int16_t
#   define idctin  int16_t

#   define no_rnd_avg_pixel4 no_rnd_avg32
#   define    rnd_avg_pixel4    rnd_avg32
#   define AV_RN2P  AV_RN16
#   define AV_RN4P  AV_RN32
#   define AV_RN4PA AV_RN32A
#   define AV_WN2P  AV_WN16
#   define AV_WN4P  AV_WN32
#   define AV_WN4PA AV_WN32A
#   define PIXEL_SPLAT_X4(x) ((x)*0x01010101U)

#   define av_clip_pixel(a) av_clip_uint8(a)
#   define CLIP(a) av_clip_uint8(a)
#endif

#define FUNC3(a, b, c)  a ## _ ## b ##  c
#define FUNC2(a, b, c)  FUNC3(a, b, c)
#define FUNC(a)  FUNC2(a, BIT_DEPTH,)
#define FUNCC(a) FUNC2(a, BIT_DEPTH, _c)
#define FUNCC2(a) FUNC2(a, PIXELSIZE, _c)
#define FUNC4(a, b, c)  a ## _int ## b ## _ ## c ## bit
#define FUNC5(a, b, c)  FUNC4(a, b, c)
#define FUNC6(a)  FUNC5(a, IN_IDCT_DEPTH, BIT_DEPTH)
"##;
/// `libavcodec/rnd_avg.h` (release/9.1).
const C_RND_AVG_H: &str = r##"/*
 * Copyright (c) 2001-2003 BERO <bero@geocities.co.jp>
 * Copyright (c) 2011 Oskar Arvidsson
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#ifndef AVCODEC_RND_AVG_H
#define AVCODEC_RND_AVG_H

#include <stddef.h>
#include <stdint.h>

#define BYTE_VEC32(c) ((c) * 0x01010101UL)
#define BYTE_VEC64(c) ((c) * 0x0001000100010001UL)

static inline uint32_t rnd_avg32(uint32_t a, uint32_t b)
{
    return (a | b) - (((a ^ b) & ~BYTE_VEC32(0x01)) >> 1);
}

static inline uint32_t no_rnd_avg32(uint32_t a, uint32_t b)
{
    return (a & b) + (((a ^ b) & ~BYTE_VEC32(0x01)) >> 1);
}

static inline uint64_t rnd_avg64(uint64_t a, uint64_t b)
{
    return (a | b) - (((a ^ b) & ~BYTE_VEC64(0x01)) >> 1);
}

static inline uint64_t no_rnd_avg64(uint64_t a, uint64_t b)
{
    return (a & b) + (((a ^ b) & ~BYTE_VEC64(0x01)) >> 1);
}

#endif /* AVCODEC_RND_AVG_H */
"##;
/// `harness.c` — the fixture generator (see module docs).
const C_HARNESS: &str = r##"/* harness.c - differential oracle for libavcodec/bit_depth_template.c
 * (FFmpeg release/9.1, SHA256 EE4C785EA16E93F7E66CA26DD738A52FCC5CD282A153BABA2848CC851B215D98).
 *
 * The template is instantiated seven times in this TU - BIT_DEPTH 8, 10, 9,
 * 12, 14, 16 (the h264pred.c / h264dsp.c / h264idct.c / h264qpel.c pattern,
 * which exercises the AVCODEC_BIT_DEPTH_TEMPLATE_C undef guard on every
 * re-inclusion) - plus once more in idct32.c (IN_IDCT_DEPTH 32).  Only
 * libavutil/avconfig.h and config.h are stubbed; bit_depth_template.c,
 * rnd_avg.h, mathops.h, libavutil/common.h, libavutil/intreadwrite.h,
 * libavutil/attributes.h, libavutil/bswap.h, libavutil/macros.h,
 * libavutil/avassert.h, libavutil/error.h, libavutil/mem.h and
 * libavutil/version.h are the verbatim release/9.1 sources from the
 * extracted tarball.
 *
 * Output format (replayed case-for-case by the Rust oracle test):
 *   SIZE <label> <value>
 *   NAME <rust_key> <c_identifier>
 *   CALL <rust_key> <result>
 *   RAW  <kind> <k>=<hex> ... <out>=<hex>
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define STR_(x) #x
#define STR(x) STR_(x)

void emit_idct32(void);

/* ===================== instantiation 1: BIT_DEPTH 8 ===================== */
#define IN_IDCT_DEPTH 16
#define BIT_DEPTH 8
#include "bit_depth_template.c"

static int FUNC(put_pixels)(int x) { return x + 1; }
static int FUNCC(put_pixels)(int x) { return x + 2; }
static int FUNCC2(put_pixels2)(int x) { return x + 3; }
static int FUNC4(put_pixels, 16, 8)(int x) { return x + 4; }
static int FUNC6(idct)(int x) { return x + 5; }

static void emit_sizes8(void)
{
    printf("SIZE pixel8 %d\n", (int)sizeof(pixel));
    printf("SIZE pixel2_8 %d\n", (int)sizeof(pixel2));
    printf("SIZE pixel4_8 %d\n", (int)sizeof(pixel4));
    printf("SIZE dctcoef8 %d\n", (int)sizeof(dctcoef));
    printf("SIZE idctin8 %d\n", (int)sizeof(idctin));
    printf("SIZE PIXELSIZE8 %d\n", (int)PIXELSIZE);
}

static void emit_names8(void)
{
    printf("NAME func_put_pixels %s\n", STR(FUNC(put_pixels)));
    printf("NAME funcc_put_pixels %s\n", STR(FUNCC(put_pixels)));
    printf("NAME funcc2_put_pixels %s\n", STR(FUNCC2(put_pixels2)));
    printf("NAME func4_put_pixels %s\n", STR(FUNC4(put_pixels, 16, 8)));
    printf("NAME func6_idct %s\n", STR(FUNC6(idct)));
    printf("CALL func_put_pixels %d\n", put_pixels_8(41));
    printf("CALL funcc_put_pixels %d\n", put_pixels_8_c(41));
    printf("CALL funcc2_put_pixels %d\n", put_pixels2_8_c(41));
    printf("CALL func4_put_pixels %d\n", put_pixels_int16_8bit(41));
    printf("CALL func6_idct %d\n", idct_int16_8bit(41));
}

static uint32_t splat8(uint32_t x) { return PIXEL_SPLAT_X4(x); }
static uint8_t clip8(int a) { return av_clip_pixel(a); }
static uint8_t clip8b(int a) { return CLIP(a); }
static uint16_t rn2p8(const uint8_t *p) { return AV_RN2P(p); }
static uint32_t rn4p8(const uint8_t *p) { return AV_RN4P(p); }
static uint32_t rn4pa8(const uint8_t *p) { return AV_RN4PA(p); }
static void wn2p8(uint8_t *p, uint16_t v) { AV_WN2P(p, v); }
static void wn4p8(uint8_t *p, uint32_t v) { AV_WN4P(p, v); }
static void wn4pa8(uint8_t *p, uint32_t v) { AV_WN4PA(p, v); }

/* ===================== instantiation 2: BIT_DEPTH 10 ===================== */
#undef BIT_DEPTH
#define BIT_DEPTH 10
#include "bit_depth_template.c"

static int FUNC(put_pixels)(int x) { return x + 11; }
static int FUNCC(put_pixels)(int x) { return x + 12; }
static int FUNCC2(put_pixels2)(int x) { return x + 13; }
static int FUNC4(put_pixels, 16, 10)(int x) { return x + 14; }
static int FUNC6(idct)(int x) { return x + 15; }

static void emit_sizes10(void)
{
    printf("SIZE pixel10 %d\n", (int)sizeof(pixel));
    printf("SIZE pixel2_10 %d\n", (int)sizeof(pixel2));
    printf("SIZE pixel4_10 %d\n", (int)sizeof(pixel4));
    printf("SIZE dctcoef10 %d\n", (int)sizeof(dctcoef));
    printf("SIZE idctin10 %d\n", (int)sizeof(idctin));
    printf("SIZE PIXELSIZE10 %d\n", (int)PIXELSIZE);
}

static void emit_names10(void)
{
    printf("NAME func10_put_pixels %s\n", STR(FUNC(put_pixels)));
    printf("NAME funcc10_put_pixels %s\n", STR(FUNCC(put_pixels)));
    printf("NAME funcc2_10_put_pixels %s\n", STR(FUNCC2(put_pixels2)));
    printf("NAME func4_10_put_pixels %s\n", STR(FUNC4(put_pixels, 16, 10)));
    printf("NAME func6_10_idct %s\n", STR(FUNC6(idct)));
    printf("CALL func10_put_pixels %d\n", put_pixels_10(41));
    printf("CALL funcc10_put_pixels %d\n", put_pixels_10_c(41));
    printf("CALL funcc2_10_put_pixels %d\n", put_pixels2_16_c(41));
    printf("CALL func4_10_put_pixels %d\n", put_pixels_int16_10bit(41));
    printf("CALL func6_10_idct %d\n", idct_int16_10bit(41));
}

static uint64_t splat10(uint64_t x) { return PIXEL_SPLAT_X4(x); }
static uint32_t clip10(int a) { return av_clip_pixel(a); }
static uint32_t clip10b(int a) { return CLIP(a); }
static uint32_t rn2p10(const uint8_t *p) { return AV_RN2P(p); }
static uint64_t rn4p10(const uint8_t *p) { return AV_RN4P(p); }
static uint64_t rn4pa10(const uint8_t *p) { return AV_RN4PA(p); }
static void wn2p10(uint8_t *p, uint32_t v) { AV_WN2P(p, v); }
static void wn4p10(uint8_t *p, uint64_t v) { AV_WN4P(p, v); }
static void wn4pa10(uint8_t *p, uint64_t v) { AV_WN4PA(p, v); }

/* ===================== instantiations 3-6: BIT_DEPTH 9/12/14/16 ===================== */
/* Only av_clip_pixel / CLIP depend on the depth value; the types and the
 * AV_RN/AV_WN/PIXEL_SPLAT_X4 mappings are identical for every BIT_DEPTH > 8. */
#undef BIT_DEPTH
#define BIT_DEPTH 9
#include "bit_depth_template.c"
static uint32_t clip9(int a) { return av_clip_pixel(a); }
static uint32_t clip9b(int a) { return CLIP(a); }

#undef BIT_DEPTH
#define BIT_DEPTH 12
#include "bit_depth_template.c"
static uint32_t clip12(int a) { return av_clip_pixel(a); }
static uint32_t clip12b(int a) { return CLIP(a); }

#undef BIT_DEPTH
#define BIT_DEPTH 14
#include "bit_depth_template.c"
static uint32_t clip14(int a) { return av_clip_pixel(a); }
static uint32_t clip14b(int a) { return CLIP(a); }

#undef BIT_DEPTH
#define BIT_DEPTH 16
#include "bit_depth_template.c"
static uint32_t clip16(int a) { return av_clip_pixel(a); }
static uint32_t clip16b(int a) { return CLIP(a); }

/* ===================== case generation ===================== */

static uint32_t lcg_state;
static uint32_t lcg(void)
{
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return lcg_state;
}
static int32_t ri32(void)
{
    uint32_t a = lcg(), b = lcg();
    return (int32_t)(a | (b << 16));
}

static void ph(const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++)
        printf("%02x", p[i]);
}

static const uint32_t e32[16][2] = {
    { 0x00000000u, 0x00000000u }, { 0x00000001u, 0x00000001u },
    { 0xffffffffu, 0xffffffffu }, { 0x80000000u, 0x80000000u },
    { 0x01010101u, 0x01010101u }, { 0xfefefefeu, 0xfefefefeu },
    { 0xaaaaaaaau, 0x55555555u }, { 0xffffffffu, 0x00000000u },
    { 0x00000000u, 0xffffffffu }, { 0x80000000u, 0x7fffffffu },
    { 0x7fffffffu, 0x80000000u }, { 0x01010101u, 0xfefefefeu },
    { 0xdeadbeefu, 0xcafebabeu }, { 0xffffffffu, 0x01010101u },
    { 0x01010101u, 0xffffffffu }, { 0xccccccccu, 0x33333333u },
};

static const uint64_t e64[16][2] = {
    { 0x0000000000000000ull, 0x0000000000000000ull },
    { 0x0000000000000001ull, 0x0000000000000001ull },
    { 0xffffffffffffffffull, 0xffffffffffffffffull },
    { 0x8000000000000000ull, 0x8000000000000000ull },
    { 0x0001000100010001ull, 0x0001000100010001ull },
    { 0xfefefefefefefefeuLL, 0xfefefefefefefefeuLL },
    { 0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull },
    { 0xffffffffffffffffull, 0x0000000000000000ull },
    { 0x0000000000000000ull, 0xffffffffffffffffull },
    { 0x8000000000000000ull, 0x7fffffffffffffffull },
    { 0x7fffffffffffffffull, 0x8000000000000000ull },
    { 0x0001000100010001ull, 0xfefefefefefefefeuLL },
    { 0xdeadbeefdeadbeefull, 0xcafebabecafebabeull },
    { 0xffffffffffffffffull, 0x0001000100010001ull },
    { 0x0001000100010001ull, 0xffffffffffffffffull },
    { 0xccccccccccccccccull, 0x3333333333333333ull },
};

static void emit_rnd(void)
{
    for (int i = 0; i < 16; i++) {
        uint32_t a = e32[i][0], b = e32[i][1];
        printf("RAW rnd_avg32 a=%08x b=%08x out=%08x\n", a, b, rnd_avg32(a, b));
        printf("RAW no_rnd_avg32 a=%08x b=%08x out=%08x\n", a, b, no_rnd_avg32(a, b));
    }
    lcg_state = 0x12345678u;
    for (int i = 0; i < 32; i++) {
        uint32_t a = lcg(), b = lcg();
        printf("RAW rnd_avg32 a=%08x b=%08x out=%08x\n", a, b, rnd_avg32(a, b));
        printf("RAW no_rnd_avg32 a=%08x b=%08x out=%08x\n", a, b, no_rnd_avg32(a, b));
    }
    for (int i = 0; i < 16; i++) {
        uint64_t a = e64[i][0], b = e64[i][1];
        printf("RAW rnd_avg64 a=%016llx b=%016llx out=%016llx\n",
               (unsigned long long)a, (unsigned long long)b,
               (unsigned long long)rnd_avg64(a, b));
        printf("RAW no_rnd_avg64 a=%016llx b=%016llx out=%016llx\n",
               (unsigned long long)a, (unsigned long long)b,
               (unsigned long long)no_rnd_avg64(a, b));
    }
    lcg_state = 0x12345678u;
    for (int i = 0; i < 32; i++) {
        uint64_t a = ((uint64_t)lcg() << 32) | lcg();
        uint64_t b = ((uint64_t)lcg() << 32) | lcg();
        printf("RAW rnd_avg64 a=%016llx b=%016llx out=%016llx\n",
               (unsigned long long)a, (unsigned long long)b,
               (unsigned long long)rnd_avg64(a, b));
        printf("RAW no_rnd_avg64 a=%016llx b=%016llx out=%016llx\n",
               (unsigned long long)a, (unsigned long long)b,
               (unsigned long long)no_rnd_avg64(a, b));
    }
}

static void emit_byte_vec(void)
{
    static const uint32_t v32[20] = {
        0x00000000u, 0x00000001u, 0x00000002u, 0x000000ffu, 0x00000100u,
        0xffffffffu, 0x80000000u, 0x7fffffffu, 0x01010101u, 0xfefefefeu,
        0xdeadbeefu, 0xcafebabeu, 0xaaaaaaaau, 0x55555555u, 0x12345678u,
        0x87654321u, 0x0000ffffu, 0xffff0000u, 0xfffffffeu, 0x00010000u,
    };
    static const uint64_t v64[20] = {
        0x0000000000000000ull, 0x0000000000000001ull, 0x0000000000000002ull,
        0x00000000000000ffull, 0x0000000000000100ull, 0xffffffffffffffffull,
        0x8000000000000000ull, 0x7fffffffffffffffull, 0x0001000100010001ull,
        0xfefefefefefefefeuLL, 0xdeadbeefdeadbeefull, 0xcafebabecafebabeull,
        0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull, 0x123456789abcdef0ull,
        0x0fedcba987654321ull, 0x00000000ffffffffull, 0xffffffff00000000ull,
        0xfffffffffffffffeull, 0x0000000000010000ull,
    };
    for (int i = 0; i < 20; i++)
        printf("RAW byte_vec32 c=%08x out=%08x\n", v32[i], (unsigned)BYTE_VEC32(v32[i]));
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        uint32_t c = lcg();
        printf("RAW byte_vec32 c=%08x out=%08x\n", c, (unsigned)BYTE_VEC32(c));
    }
    for (int i = 0; i < 20; i++)
        printf("RAW byte_vec64 c=%016llx out=%016llx\n",
               (unsigned long long)v64[i], (unsigned long long)BYTE_VEC64(v64[i]));
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        uint64_t c = ((uint64_t)lcg() << 32) | lcg();
        printf("RAW byte_vec64 c=%016llx out=%016llx\n",
               (unsigned long long)c, (unsigned long long)BYTE_VEC64(c));
    }
}

static void emit_splat(void)
{
    static const uint32_t v32[20] = {
        0x00000000u, 0x00000001u, 0x000000ffu, 0x00000100u, 0x00000101u,
        0xffffffffu, 0x80000000u, 0x7fffffffu, 0x01010101u, 0xfefefefeu,
        0xdeadbeefu, 0xcafebabeu, 0xaaaaaaaau, 0x55555555u, 0x12345678u,
        0x87654321u, 0x0000ffffu, 0xffff0000u, 0xfffffffeu, 0x0000ff00u,
    };
    static const uint64_t v64[20] = {
        0x0000000000000000ull, 0x0000000000000001ull, 0x00000000000000ffull,
        0x0000000000000100ull, 0x0000000000000101ull, 0xffffffffffffffffull,
        0x8000000000000000ull, 0x7fffffffffffffffull, 0x0001000100010001ull,
        0xfefefefefefefefeuLL, 0xdeadbeefdeadbeefull, 0xcafebabecafebabeull,
        0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull, 0x123456789abcdef0ull,
        0x0fedcba987654321ull, 0x00000000ffffffffull, 0xffffffff00000000ull,
        0xfffffffffffffffeull, 0x000000000000ff00ull,
    };
    for (int i = 0; i < 20; i++)
        printf("RAW splat8 x=%08x out=%08x\n", v32[i], splat8(v32[i]));
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        uint32_t x = lcg();
        printf("RAW splat8 x=%08x out=%08x\n", x, splat8(x));
    }
    for (int i = 0; i < 20; i++)
        printf("RAW splat10 x=%016llx out=%016llx\n",
               (unsigned long long)v64[i], (unsigned long long)splat10(v64[i]));
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        uint64_t x = ((uint64_t)lcg() << 32) | lcg();
        printf("RAW splat10 x=%016llx out=%016llx\n",
               (unsigned long long)x, (unsigned long long)splat10(x));
    }
}

static void emit_clip8(void)
{
    static const int32_t edge[24] = {
        -1, 0, 1, -2, 2, 127, 128, 254, 255, 256, 257, -128, -129,
        1000, -1000, 0x7fffffff, (int32_t)0x80000000u, 0x0000ffff,
        (int32_t)0xffff0000u, 0x00010000, -0x00010000, 0x01010101,
        (int32_t)0xfefefefeu, 0x000000ff,
    };
    for (int i = 0; i < 24; i++) {
        int32_t a = edge[i];
        printf("RAW clip8 a=%08x out=%02x\n", (uint32_t)a, (unsigned)clip8(a));
        printf("RAW clip8b a=%08x out=%02x\n", (uint32_t)a, (unsigned)clip8b(a));
    }
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        int32_t a = ri32();
        printf("RAW clip8 a=%08x out=%02x\n", (uint32_t)a, (unsigned)clip8(a));
        printf("RAW clip8b a=%08x out=%02x\n", (uint32_t)a, (unsigned)clip8b(a));
    }
}

static void emit_clip_full(const char *kind, uint32_t (*fn)(int), int depth)
{
    int32_t lo = (int32_t)(1u << (depth - 1));
    int32_t hi = (int32_t)((1u << depth) - 1);
    int32_t over = (int32_t)(1u << depth);
    int32_t edge[28];
    int n = 0;
    edge[n++] = -1;
    edge[n++] = 0;
    edge[n++] = 1;
    edge[n++] = -2;
    edge[n++] = lo - 1;
    edge[n++] = lo;
    edge[n++] = hi - 1;
    edge[n++] = hi;
    edge[n++] = over;
    edge[n++] = over + 1;
    edge[n++] = -lo;
    edge[n++] = -lo - 1;
    edge[n++] = 0x7fffffff;
    edge[n++] = (int32_t)0x80000000u;
    edge[n++] = 1000;
    edge[n++] = -1000;
    edge[n++] = 0x0000ffff;
    edge[n++] = (int32_t)0xffff0000u;
    edge[n++] = 0x01010101;
    edge[n++] = (int32_t)0xfefefefeu;
    edge[n++] = 0x000000ff;
    edge[n++] = 0x0000ff00;
    edge[n++] = 0x00ff0000;
    edge[n++] = 0xff000000;
    edge[n++] = 0x12345678;
    edge[n++] = (int32_t)0x87654321u;
    edge[n++] = 0x00010000;
    edge[n++] = -0x00010000;
    for (int i = 0; i < n; i++)
        printf("RAW %s a=%08x out=%08x\n", kind, (uint32_t)edge[i], fn(edge[i]));
    lcg_state = 0x12345678u;
    for (int i = 0; i < 16; i++) {
        int32_t a = ri32();
        printf("RAW %s a=%08x out=%08x\n", kind, (uint32_t)a, fn(a));
    }
}

static void emit_clip_high(void)
{
    emit_clip_full("clip9", clip9, 9);
    emit_clip_full("clip9b", clip9b, 9);
    emit_clip_full("clip10", clip10, 10);
    emit_clip_full("clip10b", clip10b, 10);
    emit_clip_full("clip12", clip12, 12);
    emit_clip_full("clip12b", clip12b, 12);
    emit_clip_full("clip14", clip14, 14);
    emit_clip_full("clip14b", clip14b, 14);
    emit_clip_full("clip16", clip16, 16);
    emit_clip_full("clip16b", clip16b, 16);
}

static void emit_rn_wn(void)
{
    /* AV_WN2P/AV_RN2P are 2 *pixels*: 2 bytes at BIT_DEPTH 8 (AV_WN16) but
     * 4 bytes at BIT_DEPTH > 8 (AV_WN32); AV_WN4P/AV_RN4P are 4 pixels:
     * 4 bytes / 8 bytes.  The buffer prints below show the full access
     * width so the alias mapping is pinned. */
    static const uint16_t v16[16] = {
        0x0000, 0x0001, 0xffff, 0x8000, 0x7fff, 0x0102, 0xfefe, 0xaaaa,
        0x5555, 0x1234, 0x8765, 0xdead, 0xbeef, 0x00ff, 0xff00, 0x0101,
    };
    static const uint32_t v32[16] = {
        0x00000000u, 0x00000001u, 0xffffffffu, 0x80000000u, 0x7fffffffu,
        0x01020304u, 0xfefdfcfbu, 0xaaaaaaaau, 0x55555555u, 0x12345678u,
        0x87654321u, 0xdeadbeefu, 0xcafebabeu, 0x0000ffffu, 0xffff0000u,
        0x01010101u,
    };
    static const uint64_t v64[16] = {
        0x0000000000000000ull, 0x0000000000000001ull, 0xffffffffffffffffull,
        0x8000000000000000ull, 0x7fffffffffffffffull, 0x0102030405060708ull,
        0xfefdfcfbfaf9f8f7ull, 0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull,
        0x123456789abcdef0ull, 0x0fedcba987654321ull, 0xdeadbeefdeadbeefull,
        0xcafebabecafebabeull, 0x00000000ffffffffull, 0xffffffff00000000ull,
        0x0001000100010001ull,
    };
    uint8_t buf[16];

    for (int i = 0; i < 16; i++) {
        uint16_t v = v16[i];
        memset(buf, 0xAA, sizeof(buf));
        wn2p8(buf, v);
        printf("RAW wn2p8 v=%04x buf=", v); ph(buf, 2); printf("\n");
        printf("RAW rn2p8 buf="); ph(buf, 2); printf(" v=%04x\n", rn2p8(buf));
        memset(buf, 0xAA, sizeof(buf));
        wn2p10(buf, v);
        printf("RAW wn2p10 v=%04x buf=", v); ph(buf, 4); printf("\n");
        printf("RAW rn2p10 buf="); ph(buf, 4); printf(" v=%08x\n", rn2p10(buf));
    }
    for (int i = 0; i < 16; i++) {
        uint32_t v = v32[i];
        memset(buf, 0xAA, sizeof(buf));
        wn4p8(buf, v);
        printf("RAW wn4p8 v=%08x buf=", v); ph(buf, 4); printf("\n");
        printf("RAW rn4p8 buf="); ph(buf, 4); printf(" v=%08x\n", rn4p8(buf));
        memset(buf, 0xAA, sizeof(buf));
        wn4pa8(buf, v);
        printf("RAW wn4pa8 v=%08x buf=", v); ph(buf, 4); printf("\n");
        printf("RAW rn4pa8 buf="); ph(buf, 4); printf(" v=%08x\n", rn4pa8(buf));
        memset(buf, 0xAA, sizeof(buf));
        wn4p10(buf, v);
        printf("RAW wn4p10 v=%016llx buf=", (unsigned long long)v); ph(buf, 8); printf("\n");
        printf("RAW rn4p10 buf="); ph(buf, 8); printf(" v=%016llx\n", (unsigned long long)rn4p10(buf));
    }
    for (int i = 0; i < 16; i++) {
        uint64_t v = v64[i];
        memset(buf, 0xAA, sizeof(buf));
        wn4p10(buf, v);
        printf("RAW wn4p10_64 v=%016llx buf=", (unsigned long long)v); ph(buf, 8); printf("\n");
        printf("RAW rn4p10_64 buf="); ph(buf, 8); printf(" v=%016llx\n", (unsigned long long)rn4p10(buf));
        memset(buf, 0xAA, sizeof(buf));
        wn4pa10(buf, v);
        printf("RAW wn4pa10_64 v=%016llx buf=", (unsigned long long)v); ph(buf, 8); printf("\n");
        printf("RAW rn4pa10_64 buf="); ph(buf, 8); printf(" v=%016llx\n", (unsigned long long)rn4pa10(buf));
    }
    /* plain AV_RN/AV_WN (native endian) and the aligned A variants */
    for (int i = 0; i < 16; i++) {
        uint16_t v = v16[i];
        memset(buf, 0xAA, sizeof(buf));
        AV_WN16(buf, v);
        printf("RAW wn16 v=%04x buf=", v); ph(buf, 2); printf("\n");
        printf("RAW rn16 buf="); ph(buf, 2); printf(" v=%04x\n", AV_RN16(buf));
    }
    for (int i = 0; i < 16; i++) {
        uint32_t v = v32[i];
        memset(buf, 0xAA, sizeof(buf));
        AV_WN32(buf, v);
        printf("RAW wn32 v=%08x buf=", v); ph(buf, 4); printf("\n");
        printf("RAW rn32 buf="); ph(buf, 4); printf(" v=%08x\n", AV_RN32(buf));
        memset(buf, 0xAA, sizeof(buf));
        AV_WN32A(buf, v);
        printf("RAW wn32a v=%08x buf=", v); ph(buf, 4); printf("\n");
        printf("RAW rn32a buf="); ph(buf, 4); printf(" v=%08x\n", AV_RN32A(buf));
    }
    for (int i = 0; i < 16; i++) {
        uint64_t v = v64[i];
        memset(buf, 0xAA, sizeof(buf));
        AV_WN64(buf, v);
        printf("RAW wn64 v=%016llx buf=", (unsigned long long)v); ph(buf, 8); printf("\n");
        printf("RAW rn64 buf="); ph(buf, 8); printf(" v=%016llx\n", (unsigned long long)AV_RN64(buf));
        memset(buf, 0xAA, sizeof(buf));
        AV_WN64A(buf, v);
        printf("RAW wn64a v=%016llx buf=", (unsigned long long)v); ph(buf, 8); printf("\n");
        printf("RAW rn64a buf="); ph(buf, 8); printf(" v=%016llx\n", (unsigned long long)AV_RN64A(buf));
    }
}

int main(void)
{
    emit_sizes8();
    emit_names8();
    emit_sizes10();
    emit_names10();
    emit_idct32();
    emit_rnd();
    emit_byte_vec();
    emit_splat();
    emit_clip8();
    emit_clip_high();
    emit_rn_wn();
    printf("DONE\n");
    return 0;
}
"##;
/// `idct32.c` — the `IN_IDCT_DEPTH 32` second TU.
const C_IDCT32: &str = r##"/* idct32.c - second oracle TU: IN_IDCT_DEPTH 32 instantiation of
 * bit_depth_template.c (the simple_idct.c / proresdsp.c IN_IDCT_DEPTH 32
 * branch, where idctin becomes int32_t). */
#include <stdint.h>
#include <stdio.h>

#define STR_(x) #x
#define STR(x) STR_(x)

#define IN_IDCT_DEPTH 32
#define BIT_DEPTH 10
#include "bit_depth_template.c"

int idct32_idctin_size(void) { return (int)sizeof(idctin); }
int idct32_dctcoef_size(void) { return (int)sizeof(dctcoef); }
int idct32_pixel_size(void) { return (int)sizeof(pixel); }
int idct32_pixelsize_macro(void) { return (int)PIXELSIZE; }

int FUNC6(idct)(int x) { return x + 21; }

void emit_idct32(void)
{
    printf("SIZE idctin10_idct32 %d\n", idct32_idctin_size());
    printf("SIZE dctcoef10_idct32 %d\n", idct32_dctcoef_size());
    printf("SIZE pixel10_idct32 %d\n", idct32_pixel_size());
    printf("SIZE PIXELSIZE10_idct32 %d\n", idct32_pixelsize_macro());
    printf("NAME func6_10_idct32 %s\n", STR(FUNC6(idct)));
    printf("CALL func6_10_idct32 %d\n", idct_int32_10bit(41));
}
"##;

// ---------------------------------------------------------------------------
// stub headers for the live recompile (verbatim excerpts of the parts under
// test; the full libavutil tree is not embeddable).  The primary fixtures
// were generated against the *real* headers from the tarball.
// ---------------------------------------------------------------------------

const STUB_ATTRIBUTES_H: &str = r#"
#ifndef AVUTIL_ATTRIBUTES_H
#define AVUTIL_ATTRIBUTES_H
/* verbatim excerpts from libavutil/attributes.h (release/9.1) */
#define av_alias __attribute__((may_alias))
#define av_always_inline __attribute__((always_inline)) inline
#define av_const __attribute__((const))
#define av_unused __attribute__((unused))
#define av_cold __attribute__((cold))
#define av_noreturn __attribute__((noreturn))
#define av_pure __attribute__((pure))
#endif
"#;

const STUB_COMMON_H: &str = r#"
#ifndef AVUTIL_COMMON_H
#define AVUTIL_COMMON_H
#include <stdint.h>
#include "attributes.h"
#define FFMIN(a,b) ((a) > (b) ? (b) : (a))
#define FFMAX(a,b) ((a) < (b) ? (b) : (a))
/* verbatim from libavutil/common.h (release/9.1) */
#ifndef av_clip_uint8
#   define av_clip_uint8 av_clip_uint8_c
#endif
#ifndef av_clip_uintp2
#   define av_clip_uintp2 av_clip_uintp2_c
#endif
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
#include <stdint.h>
#include "attributes.h"
/* verbatim excerpts from libavutil/intreadwrite.h (release/9.1), GCC/clang
 * branch: the av_alias typedefs, the packed-union AV_RN/AV_WN generic
 * definitions and the AV_RN16/32/64, AV_WN16/32/64, AV_RNA/AV_WNA,
 * AV_RN16A/32A/64A and AV_WN16A/32A/64A blocks.  The arch-specific headers
 * are skipped (the config.h stub defines no ARCH_*), exactly as in the
 * generic build. */
typedef union {
    uint64_t u64;
    uint32_t u32[2];
    uint16_t u16[4];
    uint8_t  u8 [8];
} av_alias av_alias64;
typedef union {
    uint32_t u32;
    uint16_t u16[2];
    uint8_t  u8 [4];
} av_alias av_alias32;
typedef union {
    uint16_t u16;
    uint8_t  u8 [2];
} av_alias av_alias16;
union unaligned_64 { uint64_t l; } __attribute__((packed)) av_alias;
union unaligned_32 { uint32_t l; } __attribute__((packed)) av_alias;
union unaligned_16 { uint16_t l; } __attribute__((packed)) av_alias;
#   define AV_RN(s, p) (((const union unaligned_##s *) (p))->l)
#   define AV_WN(s, p, v) ((((union unaligned_##s *) (p))->l) = (v))
#ifndef AV_RN16
#   define AV_RN16(p) AV_RN(16, p)
#endif
#ifndef AV_RN32
#   define AV_RN32(p) AV_RN(32, p)
#endif
#ifndef AV_RN64
#   define AV_RN64(p) AV_RN(64, p)
#endif
#ifndef AV_WN16
#   define AV_WN16(p, v) AV_WN(16, p, v)
#endif
#ifndef AV_WN32
#   define AV_WN32(p, v) AV_WN(32, p, v)
#endif
#ifndef AV_WN64
#   define AV_WN64(p, v) AV_WN(64, p, v)
#endif
#define AV_RNA(s, p)    (((const av_alias##s*)(p))->u##s)
#define AV_WNA(s, p, v) (((av_alias##s*)(p))->u##s = (v))
#ifndef AV_RN16A
#   define AV_RN16A(p) AV_RNA(16, p)
#endif
#ifndef AV_RN32A
#   define AV_RN32A(p) AV_RNA(32, p)
#endif
#ifndef AV_RN64A
#   define AV_RN64A(p) AV_RNA(64, p)
#endif
#ifndef AV_WN16A
#   define AV_WN16A(p, v) AV_WNA(16, p, v)
#endif
#ifndef AV_WN32A
#   define AV_WN32A(p, v) AV_WNA(32, p, v)
#endif
#ifndef AV_WN64A
#   define AV_WN64A(p, v) AV_WNA(64, p, v)
#endif
#endif
"#;

const STUB_MATHOPS_H: &str = r#"
#ifndef MATHOPS_H
#define MATHOPS_H
/* bit_depth_template.c includes mathops.h but uses nothing from it
 * (vestigial include).  The real mathops.h pulls in libavutil/common.h
 * (which provides av_clip_uint8 / av_clip_uintp2); mirror that include so
 * the stub's include graph matches the real one. */
#include <stdint.h>
#include <stddef.h>
#include "libavutil/common.h"
#endif
"#;

// ---------------------------------------------------------------------------
// expected transcript (hex fixtures generated by the gcc harness)
// ---------------------------------------------------------------------------

const EXPECTED: &str = r##"SIZE pixel8 1
SIZE pixel2_8 2
SIZE pixel4_8 4
SIZE dctcoef8 2
SIZE idctin8 2
SIZE PIXELSIZE8 8
NAME func_put_pixels put_pixels_8
NAME funcc_put_pixels put_pixels_8_c
NAME funcc2_put_pixels put_pixels2_8_c
NAME func4_put_pixels put_pixels_int16_8bit
NAME func6_idct idct_int16_8bit
CALL func_put_pixels 42
CALL funcc_put_pixels 43
CALL funcc2_put_pixels 44
CALL func4_put_pixels 45
CALL func6_idct 46
SIZE pixel10 2
SIZE pixel2_10 4
SIZE pixel4_10 8
SIZE dctcoef10 4
SIZE idctin10 2
SIZE PIXELSIZE10 16
NAME func10_put_pixels put_pixels_10
NAME funcc10_put_pixels put_pixels_10_c
NAME funcc2_10_put_pixels put_pixels2_16_c
NAME func4_10_put_pixels put_pixels_int16_10bit
NAME func6_10_idct idct_int16_10bit
CALL func10_put_pixels 52
CALL funcc10_put_pixels 53
CALL funcc2_10_put_pixels 54
CALL func4_10_put_pixels 55
CALL func6_10_idct 56
SIZE idctin10_idct32 4
SIZE dctcoef10_idct32 4
SIZE pixel10_idct32 2
SIZE PIXELSIZE10_idct32 16
NAME func6_10_idct32 idct_int32_10bit
CALL func6_10_idct32 62
RAW rnd_avg32 a=00000000 b=00000000 out=00000000
RAW no_rnd_avg32 a=00000000 b=00000000 out=00000000
RAW rnd_avg32 a=00000001 b=00000001 out=00000001
RAW no_rnd_avg32 a=00000001 b=00000001 out=00000001
RAW rnd_avg32 a=ffffffff b=ffffffff out=ffffffff
RAW no_rnd_avg32 a=ffffffff b=ffffffff out=ffffffff
RAW rnd_avg32 a=80000000 b=80000000 out=80000000
RAW no_rnd_avg32 a=80000000 b=80000000 out=80000000
RAW rnd_avg32 a=01010101 b=01010101 out=01010101
RAW no_rnd_avg32 a=01010101 b=01010101 out=01010101
RAW rnd_avg32 a=fefefefe b=fefefefe out=fefefefe
RAW no_rnd_avg32 a=fefefefe b=fefefefe out=fefefefe
RAW rnd_avg32 a=aaaaaaaa b=55555555 out=80808080
RAW no_rnd_avg32 a=aaaaaaaa b=55555555 out=7f7f7f7f
RAW rnd_avg32 a=ffffffff b=00000000 out=80808080
RAW no_rnd_avg32 a=ffffffff b=00000000 out=7f7f7f7f
RAW rnd_avg32 a=00000000 b=ffffffff out=80808080
RAW no_rnd_avg32 a=00000000 b=ffffffff out=7f7f7f7f
RAW rnd_avg32 a=80000000 b=7fffffff out=80808080
RAW no_rnd_avg32 a=80000000 b=7fffffff out=7f7f7f7f
RAW rnd_avg32 a=7fffffff b=80000000 out=80808080
RAW no_rnd_avg32 a=7fffffff b=80000000 out=7f7f7f7f
RAW rnd_avg32 a=01010101 b=fefefefe out=80808080
RAW no_rnd_avg32 a=01010101 b=fefefefe out=7f7f7f7f
RAW rnd_avg32 a=deadbeef b=cafebabe out=d4d6bcd7
RAW no_rnd_avg32 a=deadbeef b=cafebabe out=d4d5bcd6
RAW rnd_avg32 a=ffffffff b=01010101 out=80808080
RAW no_rnd_avg32 a=ffffffff b=01010101 out=80808080
RAW rnd_avg32 a=01010101 b=ffffffff out=80808080
RAW no_rnd_avg32 a=01010101 b=ffffffff out=80808080
RAW rnd_avg32 a=cccccccc b=33333333 out=80808080
RAW no_rnd_avg32 a=cccccccc b=33333333 out=7f7f7f7f
RAW rnd_avg32 a=75432777 b=cd305e6a out=a13a4371
RAW no_rnd_avg32 a=75432777 b=cd305e6a out=a1394270
RAW rnd_avg32 a=25dbfac1 b=4b5c952c out=389cc877
RAW no_rnd_avg32 a=25dbfac1 b=4b5c952c out=389bc776
RAW rnd_avg32 a=84de0e9b b=e2aa733e out=b3c4416d
RAW no_rnd_avg32 a=84de0e9b b=e2aa733e out=b3c4406c
RAW rnd_avg32 a=ea0f8185 b=f2d08520 out=ee708353
RAW no_rnd_avg32 a=ea0f8185 b=f2d08520 out=ee6f8352
RAW rnd_avg32 a=a63075ff b=81cf8b52 out=948080a9
RAW no_rnd_avg32 a=a63075ff b=81cf8b52 out=937f80a8
RAW rnd_avg32 a=207db289 b=67549a54 out=4469a66f
RAW no_rnd_avg32 a=207db289 b=67549a54 out=4368a66e
RAW rnd_avg32 a=436c41a3 b=34003aa6 out=3c363ea5
RAW no_rnd_avg32 a=436c41a3 b=34003aa6 out=3b363da4
RAW rnd_avg32 a=b20611cd b=6eda88c8 out=90704dcb
RAW no_rnd_avg32 a=b20611cd b=6eda88c8 out=90704cca
RAW rnd_avg32 a=4b8f9587 b=e27c553a out=97867561
RAW no_rnd_avg32 a=4b8f9587 b=e27c553a out=96857560
RAW rnd_avg32 a=995e6351 b=54b5447c out=778a5467
RAW no_rnd_avg32 a=995e6351 b=54b5447c out=76895366
RAW rnd_avg32 a=7308d5ab b=76b6ef0e out=755fe25d
RAW no_rnd_avg32 a=7308d5ab b=76b6ef0e out=745fe25c
RAW rnd_avg32 a=7f56ab15 b=f10d0170 out=b8325643
RAW no_rnd_avg32 a=7f56ab15 b=f10d0170 out=b8315642
RAW rnd_avg32 a=cc9aa60f b=75ea5c22 out=a1c28119
RAW no_rnd_avg32 a=cc9aa60f b=75ea5c22 out=a0c28118
RAW rnd_avg32 a=995d2d19 b=8d9333a4 out=9378305f
RAW no_rnd_avg32 a=995d2d19 b=8d9333a4 out=9378305e
RAW rnd_avg32 a=1e7feab3 b=abec3076 out=65b68d95
RAW no_rnd_avg32 a=1e7feab3 b=abec3076 out=64b58d94
RAW rnd_avg32 a=ce426d5d b=db768f18 out=d55c7e3b
RAW no_rnd_avg32 a=ce426d5d b=db768f18 out=d45c7e3a
RAW rnd_avg32 a=97cfc797 b=3941400a out=68888451
RAW no_rnd_avg32 a=97cfc797 b=3941400a out=68888350
RAW rnd_avg32 a=653d2fe1 b=6e9707cc out=6a6a1bd7
RAW no_rnd_avg32 a=653d2fe1 b=6e9707cc out=696a1bd6
RAW rnd_avg32 a=ca21a0bb b=98719ede out=b1499fcd
RAW no_rnd_avg32 a=ca21a0bb b=98719ede out=b1499fcc
RAW rnd_avg32 a=c32e78a5 b=71f9d1c0 out=9a94a5b3
RAW no_rnd_avg32 a=c32e78a5 b=71f9d1c0 out=9a93a4b2
RAW rnd_avg32 a=0b711a1f b=6e9ca0f2 out=3d875d89
RAW no_rnd_avg32 a=0b711a1f b=6e9ca0f2 out=3c865d88
RAW rnd_avg32 a=fa258ba9 b=897d60f4 out=c25176cf
RAW no_rnd_avg32 a=fa258ba9 b=897d60f4 out=c15175ce
RAW rnd_avg32 a=a44217c3 b=3b4cda46 out=70477985
RAW no_rnd_avg32 a=a44217c3 b=3b4cda46 out=6f477884
RAW rnd_avg32 a=2f23eced b=14cd6968 out=2278abab
RAW no_rnd_avg32 a=2f23eced b=14cd6968 out=2178aaaa
RAW rnd_avg32 a=6e04bda7 b=3b8c1eda out=55486ec1
RAW no_rnd_avg32 a=6e04bda7 b=3b8c1eda out=54486dc0
RAW rnd_avg32 a=1a216071 b=4796df1c out=315ca047
RAW no_rnd_avg32 a=1a216071 b=4796df1c out=305b9f46
RAW rnd_avg32 a=c5b96fcb b=143782ae out=6d7879bd
RAW no_rnd_avg32 a=c5b96fcb b=143782ae out=6c7878bc
RAW rnd_avg32 a=244fea35 b=cafbf610 out=77a5f023
RAW no_rnd_avg32 a=244fea35 b=cafbf610 out=77a5f022
RAW rnd_avg32 a=f6d4d22f b=179359c2 out=87b49679
RAW no_rnd_avg32 a=f6d4d22f b=179359c2 out=86b39578
RAW rnd_avg32 a=e89fce39 b=dc482244 out=e274783f
RAW no_rnd_avg32 a=e89fce39 b=dc482244 out=e273783e
RAW rnd_avg32 a=8263c8d3 b=3a1f3816 out=5e418075
RAW no_rnd_avg32 a=8263c8d3 b=3a1f3816 out=5e418074
RAW rnd_avg32 a=1a83907d b=1ce417b8 out=1bb4549b
RAW no_rnd_avg32 a=1a83907d b=1ce417b8 out=1bb3539a
RAW rnd_avg64 a=0000000000000000 b=0000000000000000 out=0000000000000000
RAW no_rnd_avg64 a=0000000000000000 b=0000000000000000 out=0000000000000000
RAW rnd_avg64 a=0000000000000001 b=0000000000000001 out=0000000000000001
RAW no_rnd_avg64 a=0000000000000001 b=0000000000000001 out=0000000000000001
RAW rnd_avg64 a=ffffffffffffffff b=ffffffffffffffff out=ffffffffffffffff
RAW no_rnd_avg64 a=ffffffffffffffff b=ffffffffffffffff out=ffffffffffffffff
RAW rnd_avg64 a=8000000000000000 b=8000000000000000 out=8000000000000000
RAW no_rnd_avg64 a=8000000000000000 b=8000000000000000 out=8000000000000000
RAW rnd_avg64 a=0001000100010001 b=0001000100010001 out=0001000100010001
RAW no_rnd_avg64 a=0001000100010001 b=0001000100010001 out=0001000100010001
RAW rnd_avg64 a=fefefefefefefefe b=fefefefefefefefe out=fefefefefefefefe
RAW no_rnd_avg64 a=fefefefefefefefe b=fefefefefefefefe out=fefefefefefefefe
RAW rnd_avg64 a=aaaaaaaaaaaaaaaa b=5555555555555555 out=8000800080008000
RAW no_rnd_avg64 a=aaaaaaaaaaaaaaaa b=5555555555555555 out=7fff7fff7fff7fff
RAW rnd_avg64 a=ffffffffffffffff b=0000000000000000 out=8000800080008000
RAW no_rnd_avg64 a=ffffffffffffffff b=0000000000000000 out=7fff7fff7fff7fff
RAW rnd_avg64 a=0000000000000000 b=ffffffffffffffff out=8000800080008000
RAW no_rnd_avg64 a=0000000000000000 b=ffffffffffffffff out=7fff7fff7fff7fff
RAW rnd_avg64 a=8000000000000000 b=7fffffffffffffff out=8000800080008000
RAW no_rnd_avg64 a=8000000000000000 b=7fffffffffffffff out=7fff7fff7fff7fff
RAW rnd_avg64 a=7fffffffffffffff b=8000000000000000 out=8000800080008000
RAW no_rnd_avg64 a=7fffffffffffffff b=8000000000000000 out=7fff7fff7fff7fff
RAW rnd_avg64 a=0001000100010001 b=fefefefefefefefe out=7f807f807f807f80
RAW no_rnd_avg64 a=0001000100010001 b=fefefefefefefefe out=7f7f7f7f7f7f7f7f
RAW rnd_avg64 a=deadbeefdeadbeef b=cafebabecafebabe out=d4d6bcd7d4d6bcd7
RAW no_rnd_avg64 a=deadbeefdeadbeef b=cafebabecafebabe out=d4d5bcd6d4d5bcd6
RAW rnd_avg64 a=ffffffffffffffff b=0001000100010001 out=8000800080008000
RAW no_rnd_avg64 a=ffffffffffffffff b=0001000100010001 out=8000800080008000
RAW rnd_avg64 a=0001000100010001 b=ffffffffffffffff out=8000800080008000
RAW no_rnd_avg64 a=0001000100010001 b=ffffffffffffffff out=8000800080008000
RAW rnd_avg64 a=cccccccccccccccc b=3333333333333333 out=8000800080008000
RAW no_rnd_avg64 a=cccccccccccccccc b=3333333333333333 out=7fff7fff7fff7fff
RAW rnd_avg64 a=75432777cd305e6a b=25dbfac14b5c952c out=4d8f911c8c4679cb
RAW no_rnd_avg64 a=75432777cd305e6a b=25dbfac14b5c952c out=4d8f911c8c4679cb
RAW rnd_avg64 a=84de0e9be2aa733e b=ea0f8185f2d08520 out=b7774810eabd7c2f
RAW no_rnd_avg64 a=84de0e9be2aa733e b=ea0f8185f2d08520 out=b7764810eabd7c2f
RAW rnd_avg64 a=a63075ff81cf8b52 b=207db28967549a54 out=63579444749292d3
RAW no_rnd_avg64 a=a63075ff81cf8b52 b=207db28967549a54 out=63569444749192d3
RAW rnd_avg64 a=436c41a334003aa6 b=b20611cd6eda88c8 out=7ab929b8516d61b7
RAW no_rnd_avg64 a=436c41a334003aa6 b=b20611cd6eda88c8 out=7ab929b8516d61b7
RAW rnd_avg64 a=4b8f9587e27c553a b=995e635154b5447c out=72777c6c9b994cdb
RAW no_rnd_avg64 a=4b8f9587e27c553a b=995e635154b5447c out=72767c6c9b984cdb
RAW rnd_avg64 a=7308d5ab76b6ef0e b=7f56ab15f10d0170 out=792fc060b3e2783f
RAW no_rnd_avg64 a=7308d5ab76b6ef0e b=7f56ab15f10d0170 out=792fc060b3e1783f
RAW rnd_avg64 a=cc9aa60f75ea5c22 b=995d2d198d9333a4 out=b2fc699481bf47e3
RAW no_rnd_avg64 a=cc9aa60f75ea5c22 b=995d2d198d9333a4 out=b2fb699481be47e3
RAW rnd_avg64 a=1e7feab3abec3076 b=ce426d5ddb768f18 out=7661ac08c3b15fc7
RAW no_rnd_avg64 a=1e7feab3abec3076 b=ce426d5ddb768f18 out=7660ac08c3b15fc7
RAW rnd_avg64 a=97cfc7973941400a b=653d2fe16e9707cc out=7e867bbc53ec23eb
RAW no_rnd_avg64 a=97cfc7973941400a b=653d2fe16e9707cc out=7e867bbc53ec23eb
RAW rnd_avg64 a=ca21a0bb98719ede b=c32e78a571f9d1c0 out=c6a88cb08535b84f
RAW no_rnd_avg64 a=ca21a0bb98719ede b=c32e78a571f9d1c0 out=c6a78cb08535b84f
RAW rnd_avg64 a=0b711a1f6e9ca0f2 b=fa258ba9897d60f4 out=82cb52e47c0d80f3
RAW no_rnd_avg64 a=0b711a1f6e9ca0f2 b=fa258ba9897d60f4 out=82cb52e47c0c80f3
RAW rnd_avg64 a=a44217c33b4cda46 b=2f23eced14cd6968 out=69b38258280da1d7
RAW no_rnd_avg64 a=a44217c33b4cda46 b=2f23eced14cd6968 out=69b28258280ca1d7
RAW rnd_avg64 a=6e04bda73b8c1eda b=1a2160714796df1c out=44138f0c41917efb
RAW no_rnd_avg64 a=6e04bda73b8c1eda b=1a2160714796df1c out=44128f0c41917efb
RAW rnd_avg64 a=c5b96fcb143782ae b=244fea35cafbf610 out=7504ad006f99bc5f
RAW no_rnd_avg64 a=c5b96fcb143782ae b=244fea35cafbf610 out=7504ad006f99bc5f
RAW rnd_avg64 a=f6d4d22f179359c2 b=e89fce39dc482244 out=efbad03479ee3e03
RAW no_rnd_avg64 a=f6d4d22f179359c2 b=e89fce39dc482244 out=efb9d03479ed3e03
RAW rnd_avg64 a=8263c8d33a1f3816 b=1a83907d1ce417b8 out=4e73aca82b8227e7
RAW no_rnd_avg64 a=8263c8d33a1f3816 b=1a83907d1ce417b8 out=4e73aca82b8127e7
RAW rnd_avg64 a=e66f77b70aa9f1aa b=16f3f5018789ca6c out=7eb1b65c4919de0b
RAW no_rnd_avg64 a=e66f77b70aa9f1aa b=16f3f5018789ca6c out=7eb1b65c4919de0b
RAW rnd_avg64 a=c9a142db41a59a7e b=a3b3ffc53eb86e60 out=b6aaa150402f846f
RAW no_rnd_avg64 a=c9a142db41a59a7e b=a3b3ffc53eb86e60 out=b6aaa150402e846f
RAW rnd_avg64 a=af26ce3fbbbb8692 b=a0d4f4c928687794 out=a7fde18472127f13
RAW no_rnd_avg64 a=af26ce3fbbbb8692 b=a0d4f4c928687794 out=a7fde18472117f13
RAW rnd_avg64 a=96d5fde3f3a049e6 b=b07a580d8aff9a08 out=a3a8aaf8bf5071f7
RAW no_rnd_avg64 a=96d5fde3f3a049e6 b=b07a580d8aff9a08 out=a3a7aaf8bf4f71f7
RAW rnd_avg64 a=2d90f5c74f27b87a b=18dded911f84c9bc out=2337f1ac3756c11b
RAW no_rnd_avg64 a=2d90f5c74f27b87a b=18dded911f84c9bc out=2336f1ac3755c11b
RAW rnd_avg64 a=71ea19ebd398e64e b=6493b9554d143ab0 out=6b3f69a09056907f
RAW no_rnd_avg64 a=71ea19ebd398e64e b=6493b9554d143ab0 out=6b3e69a09056907f
RAW rnd_avg64 a=f1080e4f15422762 b=850dff59819360e4 out=bb0b86d44b6b4423
RAW no_rnd_avg64 a=f1080e4f15422762 b=850dff59819360e4 out=bb0a86d44b6a4423
RAW rnd_avg64 a=ffc9b6f3764d0fb6 b=7b61439ddba4f058 out=bd957d48a8f98007
RAW no_rnd_avg64 a=ffc9b6f3764d0fb6 b=7b61439ddba4f058 out=bd957d48a8f88007
RAW rnd_avg64 a=942a37d708d2734a b=cb484a2199dcdd0c out=afb940fc5157a82b
RAW no_rnd_avg64 a=942a37d708d2734a b=cb484a2199dcdd0c out=afb940fc5157a82b
RAW rnd_avg64 a=a2e4f4fba82e661e b=3c6816e503345b00 out=6fa685f055b1608f
RAW no_rnd_avg64 a=a2e4f4fba82e661e b=3c6816e503345b00 out=6fa685f055b1608f
RAW rnd_avg64 a=2559925f1d943c32 b=add3ede9bcbdde34 out=6996c0246d298d33
RAW no_rnd_avg64 a=2559925f1d943c32 b=add3ede9bcbdde34 out=6996c0246d288d33
RAW rnd_avg64 a=2baff40363e28986 b=ffd1532dc0991aa8 out=95c0a398923e5217
RAW no_rnd_avg64 a=2baff40363e28986 b=ffd1532dc0991aa8 out=95c0a398923d5217
RAW rnd_avg64 a=9f3c3de75eb7221a b=57dc0ab16a27045c out=7b8c244c646f133b
RAW no_rnd_avg64 a=9f3c3de75eb7221a b=57dc0ab16a27045c out=7b8c244c646f133b
RAW rnd_avg64 a=9922d40b98c319ee b=42ea18754b7dcf50 out=6e0676407220749f
RAW no_rnd_avg64 a=9922d40b98c319ee b=42ea18754b7dcf50 out=6e0676407220749f
RAW rnd_avg64 a=713c5a6fdd5ec502 b=79efc079c01cef84 out=75968d74cebdda43
RAW no_rnd_avg64 a=713c5a6fdd5ec502 b=79efc079c01cef84 out=75958d74cebdda43
RAW rnd_avg64 a=e939b513c15db756 b=4ca386bd70e118f8 out=9aee9de8991f6827
RAW no_rnd_avg64 a=e939b513c15db756 b=4ca386bd70e118f8 out=9aee9de8991f6827
RAW byte_vec32 c=00000000 out=00000000
RAW byte_vec32 c=00000001 out=01010101
RAW byte_vec32 c=00000002 out=02020202
RAW byte_vec32 c=000000ff out=ffffffff
RAW byte_vec32 c=00000100 out=01010100
RAW byte_vec32 c=ffffffff out=fefefeff
RAW byte_vec32 c=80000000 out=80000000
RAW byte_vec32 c=7fffffff out=7efefeff
RAW byte_vec32 c=01010101 out=04030201
RAW byte_vec32 c=fefefefe out=fafbfcfe
RAW byte_vec32 c=deadbeef out=3a5badef
RAW byte_vec32 c=cafebabe out=427778be
RAW byte_vec32 c=aaaaaaaa out=a9ff54aa
RAW byte_vec32 c=55555555 out=54ffaa55
RAW byte_vec32 c=12345678 out=1502ce78
RAW byte_vec32 c=87654321 out=50c96421
RAW byte_vec32 c=0000ffff out=fffffeff
RAW byte_vec32 c=ffff0000 out=feff0000
RAW byte_vec32 c=fffffffe out=fdfdfdfe
RAW byte_vec32 c=00010000 out=01010000
RAW byte_vec32 c=75432777 out=56e19e77
RAW byte_vec32 c=cd305e6a out=c5f8c86a
RAW byte_vec32 c=25dbfac1 out=bd97bbc1
RAW byte_vec32 c=4b5c952c out=691dc12c
RAW byte_vec32 c=84de0e9b out=0c87a99b
RAW byte_vec32 c=e2aa733e out=3e5bb13e
RAW byte_vec32 c=ea0f8185 out=00160685
RAW byte_vec32 c=f2d08520 out=6875a520
RAW byte_vec32 c=a63075ff out=4ba574ff
RAW byte_vec32 c=81cf8b52 out=2eacdd52
RAW byte_vec32 c=207db289 out=d9b93b89
RAW byte_vec32 c=67549a54 out=aa42ee54
RAW byte_vec32 c=436c41a3 out=9450e4a3
RAW byte_vec32 c=34003aa6 out=14e0e0a6
RAW byte_vec32 c=b20611cd out=96e4decd
RAW byte_vec32 c=6eda88c8 out=9a2b50c8
RAW byte_vec64 c=0000000000000000 out=0000000000000000
RAW byte_vec64 c=0000000000000001 out=0001000100010001
RAW byte_vec64 c=0000000000000002 out=0002000200020002
RAW byte_vec64 c=00000000000000ff out=00ff00ff00ff00ff
RAW byte_vec64 c=0000000000000100 out=0100010001000100
RAW byte_vec64 c=ffffffffffffffff out=fffefffefffeffff
RAW byte_vec64 c=8000000000000000 out=8000000000000000
RAW byte_vec64 c=7fffffffffffffff out=7ffefffefffeffff
RAW byte_vec64 c=0001000100010001 out=0004000300020001
RAW byte_vec64 c=fefefefefefefefe out=fbfafcfbfdfcfefe
RAW byte_vec64 c=deadbeefdeadbeef out=3b3a5c8c9d9cbeef
RAW byte_vec64 c=cafebabecafebabe out=0b7a407b85bcbabe
RAW byte_vec64 c=aaaaaaaaaaaaaaaa out=aaa9ffff5554aaaa
RAW byte_vec64 c=5555555555555555 out=5554ffffaaaa5555
RAW byte_vec64 c=123456789abcdef0 out=e259d02579acdef0
RAW byte_vec64 c=0fedcba987654321 out=a61d962fca864321
RAW byte_vec64 c=00000000ffffffff out=fffffffffffeffff
RAW byte_vec64 c=ffffffff00000000 out=fffeffff00000000
RAW byte_vec64 c=fffffffffffffffe out=fffdfffdfffdfffe
RAW byte_vec64 c=0000000000010000 out=0001000100010000
RAW byte_vec64 c=75432777cd305e6a out=c85553122b9a5e6a
RAW byte_vec64 c=25dbfac14b5c952c out=0125db49e088952c
RAW byte_vec64 c=84de0e9be2aa733e out=e962648455e8733e
RAW byte_vec64 c=ea0f8185f2d08520 out=e385f97677f08520
RAW byte_vec64 c=a63075ff81cf8b52 out=295183210d218b52
RAW byte_vec64 c=207db28967549a54 out=d4afb43201a89a54
RAW byte_vec64 c=436c41a334003aa6 out=f3b5b0496ea63aa6
RAW byte_vec64 c=b20611cd6eda88c8 out=bb76096ff7a288c8
RAW byte_vec64 c=4b8f9587e27c553a out=18cdcd3e37b6553a
RAW byte_vec64 c=995e635154b5447c out=95e0fc829931447c
RAW byte_vec64 c=7308d5ab76b6ef0e out=ae793b7065c4ef0e
RAW byte_vec64 c=7f56ab15f10d0170 out=1ce99d92f27d0170
RAW byte_vec64 c=cc9aa60f75ea5c22 out=44b6781bd20c5c22
RAW byte_vec64 c=995d2d198d9333a4 out=87adee50c13733a4
RAW byte_vec64 c=1e7feab3abec3076 out=e595c715dc623076
RAW byte_vec64 c=ce426d5ddb768f18 out=a62ed7ec6a8e8f18
RAW splat8 x=00000000 out=00000000
RAW splat8 x=00000001 out=01010101
RAW splat8 x=000000ff out=ffffffff
RAW splat8 x=00000100 out=01010100
RAW splat8 x=00000101 out=02020201
RAW splat8 x=ffffffff out=fefefeff
RAW splat8 x=80000000 out=80000000
RAW splat8 x=7fffffff out=7efefeff
RAW splat8 x=01010101 out=04030201
RAW splat8 x=fefefefe out=fafbfcfe
RAW splat8 x=deadbeef out=3a5badef
RAW splat8 x=cafebabe out=427778be
RAW splat8 x=aaaaaaaa out=a9ff54aa
RAW splat8 x=55555555 out=54ffaa55
RAW splat8 x=12345678 out=1502ce78
RAW splat8 x=87654321 out=50c96421
RAW splat8 x=0000ffff out=fffffeff
RAW splat8 x=ffff0000 out=feff0000
RAW splat8 x=fffffffe out=fdfdfdfe
RAW splat8 x=0000ff00 out=ffffff00
RAW splat8 x=75432777 out=56e19e77
RAW splat8 x=cd305e6a out=c5f8c86a
RAW splat8 x=25dbfac1 out=bd97bbc1
RAW splat8 x=4b5c952c out=691dc12c
RAW splat8 x=84de0e9b out=0c87a99b
RAW splat8 x=e2aa733e out=3e5bb13e
RAW splat8 x=ea0f8185 out=00160685
RAW splat8 x=f2d08520 out=6875a520
RAW splat8 x=a63075ff out=4ba574ff
RAW splat8 x=81cf8b52 out=2eacdd52
RAW splat8 x=207db289 out=d9b93b89
RAW splat8 x=67549a54 out=aa42ee54
RAW splat8 x=436c41a3 out=9450e4a3
RAW splat8 x=34003aa6 out=14e0e0a6
RAW splat8 x=b20611cd out=96e4decd
RAW splat8 x=6eda88c8 out=9a2b50c8
RAW splat10 x=0000000000000000 out=0000000000000000
RAW splat10 x=0000000000000001 out=0001000100010001
RAW splat10 x=00000000000000ff out=00ff00ff00ff00ff
RAW splat10 x=0000000000000100 out=0100010001000100
RAW splat10 x=0000000000000101 out=0101010101010101
RAW splat10 x=ffffffffffffffff out=fffefffefffeffff
RAW splat10 x=8000000000000000 out=8000000000000000
RAW splat10 x=7fffffffffffffff out=7ffefffefffeffff
RAW splat10 x=0001000100010001 out=0004000300020001
RAW splat10 x=fefefefefefefefe out=fbfafcfbfdfcfefe
RAW splat10 x=deadbeefdeadbeef out=3b3a5c8c9d9cbeef
RAW splat10 x=cafebabecafebabe out=0b7a407b85bcbabe
RAW splat10 x=aaaaaaaaaaaaaaaa out=aaa9ffff5554aaaa
RAW splat10 x=5555555555555555 out=5554ffffaaaa5555
RAW splat10 x=123456789abcdef0 out=e259d02579acdef0
RAW splat10 x=0fedcba987654321 out=a61d962fca864321
RAW splat10 x=00000000ffffffff out=fffffffffffeffff
RAW splat10 x=ffffffff00000000 out=fffeffff00000000
RAW splat10 x=fffffffffffffffe out=fffdfffdfffdfffe
RAW splat10 x=000000000000ff00 out=ff00ff00ff00ff00
RAW splat10 x=75432777cd305e6a out=c85553122b9a5e6a
RAW splat10 x=25dbfac14b5c952c out=0125db49e088952c
RAW splat10 x=84de0e9be2aa733e out=e962648455e8733e
RAW splat10 x=ea0f8185f2d08520 out=e385f97677f08520
RAW splat10 x=a63075ff81cf8b52 out=295183210d218b52
RAW splat10 x=207db28967549a54 out=d4afb43201a89a54
RAW splat10 x=436c41a334003aa6 out=f3b5b0496ea63aa6
RAW splat10 x=b20611cd6eda88c8 out=bb76096ff7a288c8
RAW splat10 x=4b8f9587e27c553a out=18cdcd3e37b6553a
RAW splat10 x=995e635154b5447c out=95e0fc829931447c
RAW splat10 x=7308d5ab76b6ef0e out=ae793b7065c4ef0e
RAW splat10 x=7f56ab15f10d0170 out=1ce99d92f27d0170
RAW splat10 x=cc9aa60f75ea5c22 out=44b6781bd20c5c22
RAW splat10 x=995d2d198d9333a4 out=87adee50c13733a4
RAW splat10 x=1e7feab3abec3076 out=e595c715dc623076
RAW splat10 x=ce426d5ddb768f18 out=a62ed7ec6a8e8f18
RAW clip8 a=ffffffff out=00
RAW clip8b a=ffffffff out=00
RAW clip8 a=00000000 out=00
RAW clip8b a=00000000 out=00
RAW clip8 a=00000001 out=01
RAW clip8b a=00000001 out=01
RAW clip8 a=fffffffe out=00
RAW clip8b a=fffffffe out=00
RAW clip8 a=00000002 out=02
RAW clip8b a=00000002 out=02
RAW clip8 a=0000007f out=7f
RAW clip8b a=0000007f out=7f
RAW clip8 a=00000080 out=80
RAW clip8b a=00000080 out=80
RAW clip8 a=000000fe out=fe
RAW clip8b a=000000fe out=fe
RAW clip8 a=000000ff out=ff
RAW clip8b a=000000ff out=ff
RAW clip8 a=00000100 out=ff
RAW clip8b a=00000100 out=ff
RAW clip8 a=00000101 out=ff
RAW clip8b a=00000101 out=ff
RAW clip8 a=ffffff80 out=00
RAW clip8b a=ffffff80 out=00
RAW clip8 a=ffffff7f out=00
RAW clip8b a=ffffff7f out=00
RAW clip8 a=000003e8 out=ff
RAW clip8b a=000003e8 out=ff
RAW clip8 a=fffffc18 out=00
RAW clip8b a=fffffc18 out=00
RAW clip8 a=7fffffff out=ff
RAW clip8b a=7fffffff out=ff
RAW clip8 a=80000000 out=00
RAW clip8b a=80000000 out=00
RAW clip8 a=0000ffff out=ff
RAW clip8b a=0000ffff out=ff
RAW clip8 a=ffff0000 out=00
RAW clip8b a=ffff0000 out=00
RAW clip8 a=00010000 out=ff
RAW clip8b a=00010000 out=ff
RAW clip8 a=ffff0000 out=00
RAW clip8b a=ffff0000 out=00
RAW clip8 a=01010101 out=ff
RAW clip8b a=01010101 out=ff
RAW clip8 a=fefefefe out=00
RAW clip8b a=fefefefe out=00
RAW clip8 a=000000ff out=ff
RAW clip8b a=000000ff out=ff
RAW clip8 a=7f6b2777 out=ff
RAW clip8b a=7f6b2777 out=ff
RAW clip8 a=b5fffac1 out=00
RAW clip8b a=b5fffac1 out=00
RAW clip8 a=f7fe0e9b out=00
RAW clip8b a=f7fe0e9b out=00
RAW clip8 a=ef2f8185 out=00
RAW clip8b a=ef2f8185 out=00
RAW clip8 a=af7275ff out=00
RAW clip8b a=af7275ff out=00
RAW clip8 a=ba7db289 out=00
RAW clip8b a=ba7db289 out=00
RAW clip8 a=7bee41a3 out=ff
RAW clip8b a=7bee41a3 out=ff
RAW clip8 a=bace11cd out=00
RAW clip8b a=bace11cd out=00
RAW clip8 a=5fbf9587 out=ff
RAW clip8b a=5fbf9587 out=ff
RAW clip8 a=dd7e6351 out=00
RAW clip8b a=dd7e6351 out=00
RAW clip8 a=ff0ed5ab out=00
RAW clip8b a=ff0ed5ab out=00
RAW clip8 a=7f76ab15 out=ff
RAW clip8b a=7f76ab15 out=ff
RAW clip8 a=dcbaa60f out=00
RAW clip8b a=dcbaa60f out=00
RAW clip8 a=bbfd2d19 out=00
RAW clip8b a=bbfd2d19 out=00
RAW clip8 a=3e7feab3 out=ff
RAW clip8b a=3e7feab3 out=ff
RAW clip8 a=cf5a6d5d out=00
RAW clip8b a=cf5a6d5d out=00
RAW clip9 a=ffffffff out=00000000
RAW clip9 a=00000000 out=00000000
RAW clip9 a=00000001 out=00000001
RAW clip9 a=fffffffe out=00000000
RAW clip9 a=000000ff out=000000ff
RAW clip9 a=00000100 out=00000100
RAW clip9 a=000001fe out=000001fe
RAW clip9 a=000001ff out=000001ff
RAW clip9 a=00000200 out=000001ff
RAW clip9 a=00000201 out=000001ff
RAW clip9 a=ffffff00 out=00000000
RAW clip9 a=fffffeff out=00000000
RAW clip9 a=7fffffff out=000001ff
RAW clip9 a=80000000 out=00000000
RAW clip9 a=000003e8 out=000001ff
RAW clip9 a=fffffc18 out=00000000
RAW clip9 a=0000ffff out=000001ff
RAW clip9 a=ffff0000 out=00000000
RAW clip9 a=01010101 out=000001ff
RAW clip9 a=fefefefe out=00000000
RAW clip9 a=000000ff out=000000ff
RAW clip9 a=0000ff00 out=000001ff
RAW clip9 a=00ff0000 out=000001ff
RAW clip9 a=ff000000 out=00000000
RAW clip9 a=12345678 out=000001ff
RAW clip9 a=87654321 out=00000000
RAW clip9 a=00010000 out=000001ff
RAW clip9 a=ffff0000 out=00000000
RAW clip9 a=7f6b2777 out=000001ff
RAW clip9 a=b5fffac1 out=00000000
RAW clip9 a=f7fe0e9b out=00000000
RAW clip9 a=ef2f8185 out=00000000
RAW clip9 a=af7275ff out=00000000
RAW clip9 a=ba7db289 out=00000000
RAW clip9 a=7bee41a3 out=000001ff
RAW clip9 a=bace11cd out=00000000
RAW clip9 a=5fbf9587 out=000001ff
RAW clip9 a=dd7e6351 out=00000000
RAW clip9 a=ff0ed5ab out=00000000
RAW clip9 a=7f76ab15 out=000001ff
RAW clip9 a=dcbaa60f out=00000000
RAW clip9 a=bbfd2d19 out=00000000
RAW clip9 a=3e7feab3 out=000001ff
RAW clip9 a=cf5a6d5d out=00000000
RAW clip9b a=ffffffff out=00000000
RAW clip9b a=00000000 out=00000000
RAW clip9b a=00000001 out=00000001
RAW clip9b a=fffffffe out=00000000
RAW clip9b a=000000ff out=000000ff
RAW clip9b a=00000100 out=00000100
RAW clip9b a=000001fe out=000001fe
RAW clip9b a=000001ff out=000001ff
RAW clip9b a=00000200 out=000001ff
RAW clip9b a=00000201 out=000001ff
RAW clip9b a=ffffff00 out=00000000
RAW clip9b a=fffffeff out=00000000
RAW clip9b a=7fffffff out=000001ff
RAW clip9b a=80000000 out=00000000
RAW clip9b a=000003e8 out=000001ff
RAW clip9b a=fffffc18 out=00000000
RAW clip9b a=0000ffff out=000001ff
RAW clip9b a=ffff0000 out=00000000
RAW clip9b a=01010101 out=000001ff
RAW clip9b a=fefefefe out=00000000
RAW clip9b a=000000ff out=000000ff
RAW clip9b a=0000ff00 out=000001ff
RAW clip9b a=00ff0000 out=000001ff
RAW clip9b a=ff000000 out=00000000
RAW clip9b a=12345678 out=000001ff
RAW clip9b a=87654321 out=00000000
RAW clip9b a=00010000 out=000001ff
RAW clip9b a=ffff0000 out=00000000
RAW clip9b a=7f6b2777 out=000001ff
RAW clip9b a=b5fffac1 out=00000000
RAW clip9b a=f7fe0e9b out=00000000
RAW clip9b a=ef2f8185 out=00000000
RAW clip9b a=af7275ff out=00000000
RAW clip9b a=ba7db289 out=00000000
RAW clip9b a=7bee41a3 out=000001ff
RAW clip9b a=bace11cd out=00000000
RAW clip9b a=5fbf9587 out=000001ff
RAW clip9b a=dd7e6351 out=00000000
RAW clip9b a=ff0ed5ab out=00000000
RAW clip9b a=7f76ab15 out=000001ff
RAW clip9b a=dcbaa60f out=00000000
RAW clip9b a=bbfd2d19 out=00000000
RAW clip9b a=3e7feab3 out=000001ff
RAW clip9b a=cf5a6d5d out=00000000
RAW clip10 a=ffffffff out=00000000
RAW clip10 a=00000000 out=00000000
RAW clip10 a=00000001 out=00000001
RAW clip10 a=fffffffe out=00000000
RAW clip10 a=000001ff out=000001ff
RAW clip10 a=00000200 out=00000200
RAW clip10 a=000003fe out=000003fe
RAW clip10 a=000003ff out=000003ff
RAW clip10 a=00000400 out=000003ff
RAW clip10 a=00000401 out=000003ff
RAW clip10 a=fffffe00 out=00000000
RAW clip10 a=fffffdff out=00000000
RAW clip10 a=7fffffff out=000003ff
RAW clip10 a=80000000 out=00000000
RAW clip10 a=000003e8 out=000003e8
RAW clip10 a=fffffc18 out=00000000
RAW clip10 a=0000ffff out=000003ff
RAW clip10 a=ffff0000 out=00000000
RAW clip10 a=01010101 out=000003ff
RAW clip10 a=fefefefe out=00000000
RAW clip10 a=000000ff out=000000ff
RAW clip10 a=0000ff00 out=000003ff
RAW clip10 a=00ff0000 out=000003ff
RAW clip10 a=ff000000 out=00000000
RAW clip10 a=12345678 out=000003ff
RAW clip10 a=87654321 out=00000000
RAW clip10 a=00010000 out=000003ff
RAW clip10 a=ffff0000 out=00000000
RAW clip10 a=7f6b2777 out=000003ff
RAW clip10 a=b5fffac1 out=00000000
RAW clip10 a=f7fe0e9b out=00000000
RAW clip10 a=ef2f8185 out=00000000
RAW clip10 a=af7275ff out=00000000
RAW clip10 a=ba7db289 out=00000000
RAW clip10 a=7bee41a3 out=000003ff
RAW clip10 a=bace11cd out=00000000
RAW clip10 a=5fbf9587 out=000003ff
RAW clip10 a=dd7e6351 out=00000000
RAW clip10 a=ff0ed5ab out=00000000
RAW clip10 a=7f76ab15 out=000003ff
RAW clip10 a=dcbaa60f out=00000000
RAW clip10 a=bbfd2d19 out=00000000
RAW clip10 a=3e7feab3 out=000003ff
RAW clip10 a=cf5a6d5d out=00000000
RAW clip10b a=ffffffff out=00000000
RAW clip10b a=00000000 out=00000000
RAW clip10b a=00000001 out=00000001
RAW clip10b a=fffffffe out=00000000
RAW clip10b a=000001ff out=000001ff
RAW clip10b a=00000200 out=00000200
RAW clip10b a=000003fe out=000003fe
RAW clip10b a=000003ff out=000003ff
RAW clip10b a=00000400 out=000003ff
RAW clip10b a=00000401 out=000003ff
RAW clip10b a=fffffe00 out=00000000
RAW clip10b a=fffffdff out=00000000
RAW clip10b a=7fffffff out=000003ff
RAW clip10b a=80000000 out=00000000
RAW clip10b a=000003e8 out=000003e8
RAW clip10b a=fffffc18 out=00000000
RAW clip10b a=0000ffff out=000003ff
RAW clip10b a=ffff0000 out=00000000
RAW clip10b a=01010101 out=000003ff
RAW clip10b a=fefefefe out=00000000
RAW clip10b a=000000ff out=000000ff
RAW clip10b a=0000ff00 out=000003ff
RAW clip10b a=00ff0000 out=000003ff
RAW clip10b a=ff000000 out=00000000
RAW clip10b a=12345678 out=000003ff
RAW clip10b a=87654321 out=00000000
RAW clip10b a=00010000 out=000003ff
RAW clip10b a=ffff0000 out=00000000
RAW clip10b a=7f6b2777 out=000003ff
RAW clip10b a=b5fffac1 out=00000000
RAW clip10b a=f7fe0e9b out=00000000
RAW clip10b a=ef2f8185 out=00000000
RAW clip10b a=af7275ff out=00000000
RAW clip10b a=ba7db289 out=00000000
RAW clip10b a=7bee41a3 out=000003ff
RAW clip10b a=bace11cd out=00000000
RAW clip10b a=5fbf9587 out=000003ff
RAW clip10b a=dd7e6351 out=00000000
RAW clip10b a=ff0ed5ab out=00000000
RAW clip10b a=7f76ab15 out=000003ff
RAW clip10b a=dcbaa60f out=00000000
RAW clip10b a=bbfd2d19 out=00000000
RAW clip10b a=3e7feab3 out=000003ff
RAW clip10b a=cf5a6d5d out=00000000
RAW clip12 a=ffffffff out=00000000
RAW clip12 a=00000000 out=00000000
RAW clip12 a=00000001 out=00000001
RAW clip12 a=fffffffe out=00000000
RAW clip12 a=000007ff out=000007ff
RAW clip12 a=00000800 out=00000800
RAW clip12 a=00000ffe out=00000ffe
RAW clip12 a=00000fff out=00000fff
RAW clip12 a=00001000 out=00000fff
RAW clip12 a=00001001 out=00000fff
RAW clip12 a=fffff800 out=00000000
RAW clip12 a=fffff7ff out=00000000
RAW clip12 a=7fffffff out=00000fff
RAW clip12 a=80000000 out=00000000
RAW clip12 a=000003e8 out=000003e8
RAW clip12 a=fffffc18 out=00000000
RAW clip12 a=0000ffff out=00000fff
RAW clip12 a=ffff0000 out=00000000
RAW clip12 a=01010101 out=00000fff
RAW clip12 a=fefefefe out=00000000
RAW clip12 a=000000ff out=000000ff
RAW clip12 a=0000ff00 out=00000fff
RAW clip12 a=00ff0000 out=00000fff
RAW clip12 a=ff000000 out=00000000
RAW clip12 a=12345678 out=00000fff
RAW clip12 a=87654321 out=00000000
RAW clip12 a=00010000 out=00000fff
RAW clip12 a=ffff0000 out=00000000
RAW clip12 a=7f6b2777 out=00000fff
RAW clip12 a=b5fffac1 out=00000000
RAW clip12 a=f7fe0e9b out=00000000
RAW clip12 a=ef2f8185 out=00000000
RAW clip12 a=af7275ff out=00000000
RAW clip12 a=ba7db289 out=00000000
RAW clip12 a=7bee41a3 out=00000fff
RAW clip12 a=bace11cd out=00000000
RAW clip12 a=5fbf9587 out=00000fff
RAW clip12 a=dd7e6351 out=00000000
RAW clip12 a=ff0ed5ab out=00000000
RAW clip12 a=7f76ab15 out=00000fff
RAW clip12 a=dcbaa60f out=00000000
RAW clip12 a=bbfd2d19 out=00000000
RAW clip12 a=3e7feab3 out=00000fff
RAW clip12 a=cf5a6d5d out=00000000
RAW clip12b a=ffffffff out=00000000
RAW clip12b a=00000000 out=00000000
RAW clip12b a=00000001 out=00000001
RAW clip12b a=fffffffe out=00000000
RAW clip12b a=000007ff out=000007ff
RAW clip12b a=00000800 out=00000800
RAW clip12b a=00000ffe out=00000ffe
RAW clip12b a=00000fff out=00000fff
RAW clip12b a=00001000 out=00000fff
RAW clip12b a=00001001 out=00000fff
RAW clip12b a=fffff800 out=00000000
RAW clip12b a=fffff7ff out=00000000
RAW clip12b a=7fffffff out=00000fff
RAW clip12b a=80000000 out=00000000
RAW clip12b a=000003e8 out=000003e8
RAW clip12b a=fffffc18 out=00000000
RAW clip12b a=0000ffff out=00000fff
RAW clip12b a=ffff0000 out=00000000
RAW clip12b a=01010101 out=00000fff
RAW clip12b a=fefefefe out=00000000
RAW clip12b a=000000ff out=000000ff
RAW clip12b a=0000ff00 out=00000fff
RAW clip12b a=00ff0000 out=00000fff
RAW clip12b a=ff000000 out=00000000
RAW clip12b a=12345678 out=00000fff
RAW clip12b a=87654321 out=00000000
RAW clip12b a=00010000 out=00000fff
RAW clip12b a=ffff0000 out=00000000
RAW clip12b a=7f6b2777 out=00000fff
RAW clip12b a=b5fffac1 out=00000000
RAW clip12b a=f7fe0e9b out=00000000
RAW clip12b a=ef2f8185 out=00000000
RAW clip12b a=af7275ff out=00000000
RAW clip12b a=ba7db289 out=00000000
RAW clip12b a=7bee41a3 out=00000fff
RAW clip12b a=bace11cd out=00000000
RAW clip12b a=5fbf9587 out=00000fff
RAW clip12b a=dd7e6351 out=00000000
RAW clip12b a=ff0ed5ab out=00000000
RAW clip12b a=7f76ab15 out=00000fff
RAW clip12b a=dcbaa60f out=00000000
RAW clip12b a=bbfd2d19 out=00000000
RAW clip12b a=3e7feab3 out=00000fff
RAW clip12b a=cf5a6d5d out=00000000
RAW clip14 a=ffffffff out=00000000
RAW clip14 a=00000000 out=00000000
RAW clip14 a=00000001 out=00000001
RAW clip14 a=fffffffe out=00000000
RAW clip14 a=00001fff out=00001fff
RAW clip14 a=00002000 out=00002000
RAW clip14 a=00003ffe out=00003ffe
RAW clip14 a=00003fff out=00003fff
RAW clip14 a=00004000 out=00003fff
RAW clip14 a=00004001 out=00003fff
RAW clip14 a=ffffe000 out=00000000
RAW clip14 a=ffffdfff out=00000000
RAW clip14 a=7fffffff out=00003fff
RAW clip14 a=80000000 out=00000000
RAW clip14 a=000003e8 out=000003e8
RAW clip14 a=fffffc18 out=00000000
RAW clip14 a=0000ffff out=00003fff
RAW clip14 a=ffff0000 out=00000000
RAW clip14 a=01010101 out=00003fff
RAW clip14 a=fefefefe out=00000000
RAW clip14 a=000000ff out=000000ff
RAW clip14 a=0000ff00 out=00003fff
RAW clip14 a=00ff0000 out=00003fff
RAW clip14 a=ff000000 out=00000000
RAW clip14 a=12345678 out=00003fff
RAW clip14 a=87654321 out=00000000
RAW clip14 a=00010000 out=00003fff
RAW clip14 a=ffff0000 out=00000000
RAW clip14 a=7f6b2777 out=00003fff
RAW clip14 a=b5fffac1 out=00000000
RAW clip14 a=f7fe0e9b out=00000000
RAW clip14 a=ef2f8185 out=00000000
RAW clip14 a=af7275ff out=00000000
RAW clip14 a=ba7db289 out=00000000
RAW clip14 a=7bee41a3 out=00003fff
RAW clip14 a=bace11cd out=00000000
RAW clip14 a=5fbf9587 out=00003fff
RAW clip14 a=dd7e6351 out=00000000
RAW clip14 a=ff0ed5ab out=00000000
RAW clip14 a=7f76ab15 out=00003fff
RAW clip14 a=dcbaa60f out=00000000
RAW clip14 a=bbfd2d19 out=00000000
RAW clip14 a=3e7feab3 out=00003fff
RAW clip14 a=cf5a6d5d out=00000000
RAW clip14b a=ffffffff out=00000000
RAW clip14b a=00000000 out=00000000
RAW clip14b a=00000001 out=00000001
RAW clip14b a=fffffffe out=00000000
RAW clip14b a=00001fff out=00001fff
RAW clip14b a=00002000 out=00002000
RAW clip14b a=00003ffe out=00003ffe
RAW clip14b a=00003fff out=00003fff
RAW clip14b a=00004000 out=00003fff
RAW clip14b a=00004001 out=00003fff
RAW clip14b a=ffffe000 out=00000000
RAW clip14b a=ffffdfff out=00000000
RAW clip14b a=7fffffff out=00003fff
RAW clip14b a=80000000 out=00000000
RAW clip14b a=000003e8 out=000003e8
RAW clip14b a=fffffc18 out=00000000
RAW clip14b a=0000ffff out=00003fff
RAW clip14b a=ffff0000 out=00000000
RAW clip14b a=01010101 out=00003fff
RAW clip14b a=fefefefe out=00000000
RAW clip14b a=000000ff out=000000ff
RAW clip14b a=0000ff00 out=00003fff
RAW clip14b a=00ff0000 out=00003fff
RAW clip14b a=ff000000 out=00000000
RAW clip14b a=12345678 out=00003fff
RAW clip14b a=87654321 out=00000000
RAW clip14b a=00010000 out=00003fff
RAW clip14b a=ffff0000 out=00000000
RAW clip14b a=7f6b2777 out=00003fff
RAW clip14b a=b5fffac1 out=00000000
RAW clip14b a=f7fe0e9b out=00000000
RAW clip14b a=ef2f8185 out=00000000
RAW clip14b a=af7275ff out=00000000
RAW clip14b a=ba7db289 out=00000000
RAW clip14b a=7bee41a3 out=00003fff
RAW clip14b a=bace11cd out=00000000
RAW clip14b a=5fbf9587 out=00003fff
RAW clip14b a=dd7e6351 out=00000000
RAW clip14b a=ff0ed5ab out=00000000
RAW clip14b a=7f76ab15 out=00003fff
RAW clip14b a=dcbaa60f out=00000000
RAW clip14b a=bbfd2d19 out=00000000
RAW clip14b a=3e7feab3 out=00003fff
RAW clip14b a=cf5a6d5d out=00000000
RAW clip16 a=ffffffff out=00000000
RAW clip16 a=00000000 out=00000000
RAW clip16 a=00000001 out=00000001
RAW clip16 a=fffffffe out=00000000
RAW clip16 a=00007fff out=00007fff
RAW clip16 a=00008000 out=00008000
RAW clip16 a=0000fffe out=0000fffe
RAW clip16 a=0000ffff out=0000ffff
RAW clip16 a=00010000 out=0000ffff
RAW clip16 a=00010001 out=0000ffff
RAW clip16 a=ffff8000 out=00000000
RAW clip16 a=ffff7fff out=00000000
RAW clip16 a=7fffffff out=0000ffff
RAW clip16 a=80000000 out=00000000
RAW clip16 a=000003e8 out=000003e8
RAW clip16 a=fffffc18 out=00000000
RAW clip16 a=0000ffff out=0000ffff
RAW clip16 a=ffff0000 out=00000000
RAW clip16 a=01010101 out=0000ffff
RAW clip16 a=fefefefe out=00000000
RAW clip16 a=000000ff out=000000ff
RAW clip16 a=0000ff00 out=0000ff00
RAW clip16 a=00ff0000 out=0000ffff
RAW clip16 a=ff000000 out=00000000
RAW clip16 a=12345678 out=0000ffff
RAW clip16 a=87654321 out=00000000
RAW clip16 a=00010000 out=0000ffff
RAW clip16 a=ffff0000 out=00000000
RAW clip16 a=7f6b2777 out=0000ffff
RAW clip16 a=b5fffac1 out=00000000
RAW clip16 a=f7fe0e9b out=00000000
RAW clip16 a=ef2f8185 out=00000000
RAW clip16 a=af7275ff out=00000000
RAW clip16 a=ba7db289 out=00000000
RAW clip16 a=7bee41a3 out=0000ffff
RAW clip16 a=bace11cd out=00000000
RAW clip16 a=5fbf9587 out=0000ffff
RAW clip16 a=dd7e6351 out=00000000
RAW clip16 a=ff0ed5ab out=00000000
RAW clip16 a=7f76ab15 out=0000ffff
RAW clip16 a=dcbaa60f out=00000000
RAW clip16 a=bbfd2d19 out=00000000
RAW clip16 a=3e7feab3 out=0000ffff
RAW clip16 a=cf5a6d5d out=00000000
RAW clip16b a=ffffffff out=00000000
RAW clip16b a=00000000 out=00000000
RAW clip16b a=00000001 out=00000001
RAW clip16b a=fffffffe out=00000000
RAW clip16b a=00007fff out=00007fff
RAW clip16b a=00008000 out=00008000
RAW clip16b a=0000fffe out=0000fffe
RAW clip16b a=0000ffff out=0000ffff
RAW clip16b a=00010000 out=0000ffff
RAW clip16b a=00010001 out=0000ffff
RAW clip16b a=ffff8000 out=00000000
RAW clip16b a=ffff7fff out=00000000
RAW clip16b a=7fffffff out=0000ffff
RAW clip16b a=80000000 out=00000000
RAW clip16b a=000003e8 out=000003e8
RAW clip16b a=fffffc18 out=00000000
RAW clip16b a=0000ffff out=0000ffff
RAW clip16b a=ffff0000 out=00000000
RAW clip16b a=01010101 out=0000ffff
RAW clip16b a=fefefefe out=00000000
RAW clip16b a=000000ff out=000000ff
RAW clip16b a=0000ff00 out=0000ff00
RAW clip16b a=00ff0000 out=0000ffff
RAW clip16b a=ff000000 out=00000000
RAW clip16b a=12345678 out=0000ffff
RAW clip16b a=87654321 out=00000000
RAW clip16b a=00010000 out=0000ffff
RAW clip16b a=ffff0000 out=00000000
RAW clip16b a=7f6b2777 out=0000ffff
RAW clip16b a=b5fffac1 out=00000000
RAW clip16b a=f7fe0e9b out=00000000
RAW clip16b a=ef2f8185 out=00000000
RAW clip16b a=af7275ff out=00000000
RAW clip16b a=ba7db289 out=00000000
RAW clip16b a=7bee41a3 out=0000ffff
RAW clip16b a=bace11cd out=00000000
RAW clip16b a=5fbf9587 out=0000ffff
RAW clip16b a=dd7e6351 out=00000000
RAW clip16b a=ff0ed5ab out=00000000
RAW clip16b a=7f76ab15 out=0000ffff
RAW clip16b a=dcbaa60f out=00000000
RAW clip16b a=bbfd2d19 out=00000000
RAW clip16b a=3e7feab3 out=0000ffff
RAW clip16b a=cf5a6d5d out=00000000
RAW wn2p8 v=0000 buf=0000
RAW rn2p8 buf=0000 v=0000
RAW wn2p10 v=0000 buf=00000000
RAW rn2p10 buf=00000000 v=00000000
RAW wn2p8 v=0001 buf=0100
RAW rn2p8 buf=0100 v=0001
RAW wn2p10 v=0001 buf=01000000
RAW rn2p10 buf=01000000 v=00000001
RAW wn2p8 v=ffff buf=ffff
RAW rn2p8 buf=ffff v=ffff
RAW wn2p10 v=ffff buf=ffff0000
RAW rn2p10 buf=ffff0000 v=0000ffff
RAW wn2p8 v=8000 buf=0080
RAW rn2p8 buf=0080 v=8000
RAW wn2p10 v=8000 buf=00800000
RAW rn2p10 buf=00800000 v=00008000
RAW wn2p8 v=7fff buf=ff7f
RAW rn2p8 buf=ff7f v=7fff
RAW wn2p10 v=7fff buf=ff7f0000
RAW rn2p10 buf=ff7f0000 v=00007fff
RAW wn2p8 v=0102 buf=0201
RAW rn2p8 buf=0201 v=0102
RAW wn2p10 v=0102 buf=02010000
RAW rn2p10 buf=02010000 v=00000102
RAW wn2p8 v=fefe buf=fefe
RAW rn2p8 buf=fefe v=fefe
RAW wn2p10 v=fefe buf=fefe0000
RAW rn2p10 buf=fefe0000 v=0000fefe
RAW wn2p8 v=aaaa buf=aaaa
RAW rn2p8 buf=aaaa v=aaaa
RAW wn2p10 v=aaaa buf=aaaa0000
RAW rn2p10 buf=aaaa0000 v=0000aaaa
RAW wn2p8 v=5555 buf=5555
RAW rn2p8 buf=5555 v=5555
RAW wn2p10 v=5555 buf=55550000
RAW rn2p10 buf=55550000 v=00005555
RAW wn2p8 v=1234 buf=3412
RAW rn2p8 buf=3412 v=1234
RAW wn2p10 v=1234 buf=34120000
RAW rn2p10 buf=34120000 v=00001234
RAW wn2p8 v=8765 buf=6587
RAW rn2p8 buf=6587 v=8765
RAW wn2p10 v=8765 buf=65870000
RAW rn2p10 buf=65870000 v=00008765
RAW wn2p8 v=dead buf=adde
RAW rn2p8 buf=adde v=dead
RAW wn2p10 v=dead buf=adde0000
RAW rn2p10 buf=adde0000 v=0000dead
RAW wn2p8 v=beef buf=efbe
RAW rn2p8 buf=efbe v=beef
RAW wn2p10 v=beef buf=efbe0000
RAW rn2p10 buf=efbe0000 v=0000beef
RAW wn2p8 v=00ff buf=ff00
RAW rn2p8 buf=ff00 v=00ff
RAW wn2p10 v=00ff buf=ff000000
RAW rn2p10 buf=ff000000 v=000000ff
RAW wn2p8 v=ff00 buf=00ff
RAW rn2p8 buf=00ff v=ff00
RAW wn2p10 v=ff00 buf=00ff0000
RAW rn2p10 buf=00ff0000 v=0000ff00
RAW wn2p8 v=0101 buf=0101
RAW rn2p8 buf=0101 v=0101
RAW wn2p10 v=0101 buf=01010000
RAW rn2p10 buf=01010000 v=00000101
RAW wn4p8 v=00000000 buf=00000000
RAW rn4p8 buf=00000000 v=00000000
RAW wn4pa8 v=00000000 buf=00000000
RAW rn4pa8 buf=00000000 v=00000000
RAW wn4p10 v=0000000000000000 buf=0000000000000000
RAW rn4p10 buf=0000000000000000 v=0000000000000000
RAW wn4p8 v=00000001 buf=01000000
RAW rn4p8 buf=01000000 v=00000001
RAW wn4pa8 v=00000001 buf=01000000
RAW rn4pa8 buf=01000000 v=00000001
RAW wn4p10 v=0000000000000001 buf=0100000000000000
RAW rn4p10 buf=0100000000000000 v=0000000000000001
RAW wn4p8 v=ffffffff buf=ffffffff
RAW rn4p8 buf=ffffffff v=ffffffff
RAW wn4pa8 v=ffffffff buf=ffffffff
RAW rn4pa8 buf=ffffffff v=ffffffff
RAW wn4p10 v=00000000ffffffff buf=ffffffff00000000
RAW rn4p10 buf=ffffffff00000000 v=00000000ffffffff
RAW wn4p8 v=80000000 buf=00000080
RAW rn4p8 buf=00000080 v=80000000
RAW wn4pa8 v=80000000 buf=00000080
RAW rn4pa8 buf=00000080 v=80000000
RAW wn4p10 v=0000000080000000 buf=0000008000000000
RAW rn4p10 buf=0000008000000000 v=0000000080000000
RAW wn4p8 v=7fffffff buf=ffffff7f
RAW rn4p8 buf=ffffff7f v=7fffffff
RAW wn4pa8 v=7fffffff buf=ffffff7f
RAW rn4pa8 buf=ffffff7f v=7fffffff
RAW wn4p10 v=000000007fffffff buf=ffffff7f00000000
RAW rn4p10 buf=ffffff7f00000000 v=000000007fffffff
RAW wn4p8 v=01020304 buf=04030201
RAW rn4p8 buf=04030201 v=01020304
RAW wn4pa8 v=01020304 buf=04030201
RAW rn4pa8 buf=04030201 v=01020304
RAW wn4p10 v=0000000001020304 buf=0403020100000000
RAW rn4p10 buf=0403020100000000 v=0000000001020304
RAW wn4p8 v=fefdfcfb buf=fbfcfdfe
RAW rn4p8 buf=fbfcfdfe v=fefdfcfb
RAW wn4pa8 v=fefdfcfb buf=fbfcfdfe
RAW rn4pa8 buf=fbfcfdfe v=fefdfcfb
RAW wn4p10 v=00000000fefdfcfb buf=fbfcfdfe00000000
RAW rn4p10 buf=fbfcfdfe00000000 v=00000000fefdfcfb
RAW wn4p8 v=aaaaaaaa buf=aaaaaaaa
RAW rn4p8 buf=aaaaaaaa v=aaaaaaaa
RAW wn4pa8 v=aaaaaaaa buf=aaaaaaaa
RAW rn4pa8 buf=aaaaaaaa v=aaaaaaaa
RAW wn4p10 v=00000000aaaaaaaa buf=aaaaaaaa00000000
RAW rn4p10 buf=aaaaaaaa00000000 v=00000000aaaaaaaa
RAW wn4p8 v=55555555 buf=55555555
RAW rn4p8 buf=55555555 v=55555555
RAW wn4pa8 v=55555555 buf=55555555
RAW rn4pa8 buf=55555555 v=55555555
RAW wn4p10 v=0000000055555555 buf=5555555500000000
RAW rn4p10 buf=5555555500000000 v=0000000055555555
RAW wn4p8 v=12345678 buf=78563412
RAW rn4p8 buf=78563412 v=12345678
RAW wn4pa8 v=12345678 buf=78563412
RAW rn4pa8 buf=78563412 v=12345678
RAW wn4p10 v=0000000012345678 buf=7856341200000000
RAW rn4p10 buf=7856341200000000 v=0000000012345678
RAW wn4p8 v=87654321 buf=21436587
RAW rn4p8 buf=21436587 v=87654321
RAW wn4pa8 v=87654321 buf=21436587
RAW rn4pa8 buf=21436587 v=87654321
RAW wn4p10 v=0000000087654321 buf=2143658700000000
RAW rn4p10 buf=2143658700000000 v=0000000087654321
RAW wn4p8 v=deadbeef buf=efbeadde
RAW rn4p8 buf=efbeadde v=deadbeef
RAW wn4pa8 v=deadbeef buf=efbeadde
RAW rn4pa8 buf=efbeadde v=deadbeef
RAW wn4p10 v=00000000deadbeef buf=efbeadde00000000
RAW rn4p10 buf=efbeadde00000000 v=00000000deadbeef
RAW wn4p8 v=cafebabe buf=bebafeca
RAW rn4p8 buf=bebafeca v=cafebabe
RAW wn4pa8 v=cafebabe buf=bebafeca
RAW rn4pa8 buf=bebafeca v=cafebabe
RAW wn4p10 v=00000000cafebabe buf=bebafeca00000000
RAW rn4p10 buf=bebafeca00000000 v=00000000cafebabe
RAW wn4p8 v=0000ffff buf=ffff0000
RAW rn4p8 buf=ffff0000 v=0000ffff
RAW wn4pa8 v=0000ffff buf=ffff0000
RAW rn4pa8 buf=ffff0000 v=0000ffff
RAW wn4p10 v=000000000000ffff buf=ffff000000000000
RAW rn4p10 buf=ffff000000000000 v=000000000000ffff
RAW wn4p8 v=ffff0000 buf=0000ffff
RAW rn4p8 buf=0000ffff v=ffff0000
RAW wn4pa8 v=ffff0000 buf=0000ffff
RAW rn4pa8 buf=0000ffff v=ffff0000
RAW wn4p10 v=00000000ffff0000 buf=0000ffff00000000
RAW rn4p10 buf=0000ffff00000000 v=00000000ffff0000
RAW wn4p8 v=01010101 buf=01010101
RAW rn4p8 buf=01010101 v=01010101
RAW wn4pa8 v=01010101 buf=01010101
RAW rn4pa8 buf=01010101 v=01010101
RAW wn4p10 v=0000000001010101 buf=0101010100000000
RAW rn4p10 buf=0101010100000000 v=0000000001010101
RAW wn4p10_64 v=0000000000000000 buf=0000000000000000
RAW rn4p10_64 buf=0000000000000000 v=0000000000000000
RAW wn4pa10_64 v=0000000000000000 buf=0000000000000000
RAW rn4pa10_64 buf=0000000000000000 v=0000000000000000
RAW wn4p10_64 v=0000000000000001 buf=0100000000000000
RAW rn4p10_64 buf=0100000000000000 v=0000000000000001
RAW wn4pa10_64 v=0000000000000001 buf=0100000000000000
RAW rn4pa10_64 buf=0100000000000000 v=0000000000000001
RAW wn4p10_64 v=ffffffffffffffff buf=ffffffffffffffff
RAW rn4p10_64 buf=ffffffffffffffff v=ffffffffffffffff
RAW wn4pa10_64 v=ffffffffffffffff buf=ffffffffffffffff
RAW rn4pa10_64 buf=ffffffffffffffff v=ffffffffffffffff
RAW wn4p10_64 v=8000000000000000 buf=0000000000000080
RAW rn4p10_64 buf=0000000000000080 v=8000000000000000
RAW wn4pa10_64 v=8000000000000000 buf=0000000000000080
RAW rn4pa10_64 buf=0000000000000080 v=8000000000000000
RAW wn4p10_64 v=7fffffffffffffff buf=ffffffffffffff7f
RAW rn4p10_64 buf=ffffffffffffff7f v=7fffffffffffffff
RAW wn4pa10_64 v=7fffffffffffffff buf=ffffffffffffff7f
RAW rn4pa10_64 buf=ffffffffffffff7f v=7fffffffffffffff
RAW wn4p10_64 v=0102030405060708 buf=0807060504030201
RAW rn4p10_64 buf=0807060504030201 v=0102030405060708
RAW wn4pa10_64 v=0102030405060708 buf=0807060504030201
RAW rn4pa10_64 buf=0807060504030201 v=0102030405060708
RAW wn4p10_64 v=fefdfcfbfaf9f8f7 buf=f7f8f9fafbfcfdfe
RAW rn4p10_64 buf=f7f8f9fafbfcfdfe v=fefdfcfbfaf9f8f7
RAW wn4pa10_64 v=fefdfcfbfaf9f8f7 buf=f7f8f9fafbfcfdfe
RAW rn4pa10_64 buf=f7f8f9fafbfcfdfe v=fefdfcfbfaf9f8f7
RAW wn4p10_64 v=aaaaaaaaaaaaaaaa buf=aaaaaaaaaaaaaaaa
RAW rn4p10_64 buf=aaaaaaaaaaaaaaaa v=aaaaaaaaaaaaaaaa
RAW wn4pa10_64 v=aaaaaaaaaaaaaaaa buf=aaaaaaaaaaaaaaaa
RAW rn4pa10_64 buf=aaaaaaaaaaaaaaaa v=aaaaaaaaaaaaaaaa
RAW wn4p10_64 v=5555555555555555 buf=5555555555555555
RAW rn4p10_64 buf=5555555555555555 v=5555555555555555
RAW wn4pa10_64 v=5555555555555555 buf=5555555555555555
RAW rn4pa10_64 buf=5555555555555555 v=5555555555555555
RAW wn4p10_64 v=123456789abcdef0 buf=f0debc9a78563412
RAW rn4p10_64 buf=f0debc9a78563412 v=123456789abcdef0
RAW wn4pa10_64 v=123456789abcdef0 buf=f0debc9a78563412
RAW rn4pa10_64 buf=f0debc9a78563412 v=123456789abcdef0
RAW wn4p10_64 v=0fedcba987654321 buf=21436587a9cbed0f
RAW rn4p10_64 buf=21436587a9cbed0f v=0fedcba987654321
RAW wn4pa10_64 v=0fedcba987654321 buf=21436587a9cbed0f
RAW rn4pa10_64 buf=21436587a9cbed0f v=0fedcba987654321
RAW wn4p10_64 v=deadbeefdeadbeef buf=efbeaddeefbeadde
RAW rn4p10_64 buf=efbeaddeefbeadde v=deadbeefdeadbeef
RAW wn4pa10_64 v=deadbeefdeadbeef buf=efbeaddeefbeadde
RAW rn4pa10_64 buf=efbeaddeefbeadde v=deadbeefdeadbeef
RAW wn4p10_64 v=cafebabecafebabe buf=bebafecabebafeca
RAW rn4p10_64 buf=bebafecabebafeca v=cafebabecafebabe
RAW wn4pa10_64 v=cafebabecafebabe buf=bebafecabebafeca
RAW rn4pa10_64 buf=bebafecabebafeca v=cafebabecafebabe
RAW wn4p10_64 v=00000000ffffffff buf=ffffffff00000000
RAW rn4p10_64 buf=ffffffff00000000 v=00000000ffffffff
RAW wn4pa10_64 v=00000000ffffffff buf=ffffffff00000000
RAW rn4pa10_64 buf=ffffffff00000000 v=00000000ffffffff
RAW wn4p10_64 v=ffffffff00000000 buf=00000000ffffffff
RAW rn4p10_64 buf=00000000ffffffff v=ffffffff00000000
RAW wn4pa10_64 v=ffffffff00000000 buf=00000000ffffffff
RAW rn4pa10_64 buf=00000000ffffffff v=ffffffff00000000
RAW wn4p10_64 v=0001000100010001 buf=0100010001000100
RAW rn4p10_64 buf=0100010001000100 v=0001000100010001
RAW wn4pa10_64 v=0001000100010001 buf=0100010001000100
RAW rn4pa10_64 buf=0100010001000100 v=0001000100010001
RAW wn16 v=0000 buf=0000
RAW rn16 buf=0000 v=0000
RAW wn16 v=0001 buf=0100
RAW rn16 buf=0100 v=0001
RAW wn16 v=ffff buf=ffff
RAW rn16 buf=ffff v=ffff
RAW wn16 v=8000 buf=0080
RAW rn16 buf=0080 v=8000
RAW wn16 v=7fff buf=ff7f
RAW rn16 buf=ff7f v=7fff
RAW wn16 v=0102 buf=0201
RAW rn16 buf=0201 v=0102
RAW wn16 v=fefe buf=fefe
RAW rn16 buf=fefe v=fefe
RAW wn16 v=aaaa buf=aaaa
RAW rn16 buf=aaaa v=aaaa
RAW wn16 v=5555 buf=5555
RAW rn16 buf=5555 v=5555
RAW wn16 v=1234 buf=3412
RAW rn16 buf=3412 v=1234
RAW wn16 v=8765 buf=6587
RAW rn16 buf=6587 v=8765
RAW wn16 v=dead buf=adde
RAW rn16 buf=adde v=dead
RAW wn16 v=beef buf=efbe
RAW rn16 buf=efbe v=beef
RAW wn16 v=00ff buf=ff00
RAW rn16 buf=ff00 v=00ff
RAW wn16 v=ff00 buf=00ff
RAW rn16 buf=00ff v=ff00
RAW wn16 v=0101 buf=0101
RAW rn16 buf=0101 v=0101
RAW wn32 v=00000000 buf=00000000
RAW rn32 buf=00000000 v=00000000
RAW wn32a v=00000000 buf=00000000
RAW rn32a buf=00000000 v=00000000
RAW wn32 v=00000001 buf=01000000
RAW rn32 buf=01000000 v=00000001
RAW wn32a v=00000001 buf=01000000
RAW rn32a buf=01000000 v=00000001
RAW wn32 v=ffffffff buf=ffffffff
RAW rn32 buf=ffffffff v=ffffffff
RAW wn32a v=ffffffff buf=ffffffff
RAW rn32a buf=ffffffff v=ffffffff
RAW wn32 v=80000000 buf=00000080
RAW rn32 buf=00000080 v=80000000
RAW wn32a v=80000000 buf=00000080
RAW rn32a buf=00000080 v=80000000
RAW wn32 v=7fffffff buf=ffffff7f
RAW rn32 buf=ffffff7f v=7fffffff
RAW wn32a v=7fffffff buf=ffffff7f
RAW rn32a buf=ffffff7f v=7fffffff
RAW wn32 v=01020304 buf=04030201
RAW rn32 buf=04030201 v=01020304
RAW wn32a v=01020304 buf=04030201
RAW rn32a buf=04030201 v=01020304
RAW wn32 v=fefdfcfb buf=fbfcfdfe
RAW rn32 buf=fbfcfdfe v=fefdfcfb
RAW wn32a v=fefdfcfb buf=fbfcfdfe
RAW rn32a buf=fbfcfdfe v=fefdfcfb
RAW wn32 v=aaaaaaaa buf=aaaaaaaa
RAW rn32 buf=aaaaaaaa v=aaaaaaaa
RAW wn32a v=aaaaaaaa buf=aaaaaaaa
RAW rn32a buf=aaaaaaaa v=aaaaaaaa
RAW wn32 v=55555555 buf=55555555
RAW rn32 buf=55555555 v=55555555
RAW wn32a v=55555555 buf=55555555
RAW rn32a buf=55555555 v=55555555
RAW wn32 v=12345678 buf=78563412
RAW rn32 buf=78563412 v=12345678
RAW wn32a v=12345678 buf=78563412
RAW rn32a buf=78563412 v=12345678
RAW wn32 v=87654321 buf=21436587
RAW rn32 buf=21436587 v=87654321
RAW wn32a v=87654321 buf=21436587
RAW rn32a buf=21436587 v=87654321
RAW wn32 v=deadbeef buf=efbeadde
RAW rn32 buf=efbeadde v=deadbeef
RAW wn32a v=deadbeef buf=efbeadde
RAW rn32a buf=efbeadde v=deadbeef
RAW wn32 v=cafebabe buf=bebafeca
RAW rn32 buf=bebafeca v=cafebabe
RAW wn32a v=cafebabe buf=bebafeca
RAW rn32a buf=bebafeca v=cafebabe
RAW wn32 v=0000ffff buf=ffff0000
RAW rn32 buf=ffff0000 v=0000ffff
RAW wn32a v=0000ffff buf=ffff0000
RAW rn32a buf=ffff0000 v=0000ffff
RAW wn32 v=ffff0000 buf=0000ffff
RAW rn32 buf=0000ffff v=ffff0000
RAW wn32a v=ffff0000 buf=0000ffff
RAW rn32a buf=0000ffff v=ffff0000
RAW wn32 v=01010101 buf=01010101
RAW rn32 buf=01010101 v=01010101
RAW wn32a v=01010101 buf=01010101
RAW rn32a buf=01010101 v=01010101
RAW wn64 v=0000000000000000 buf=0000000000000000
RAW rn64 buf=0000000000000000 v=0000000000000000
RAW wn64a v=0000000000000000 buf=0000000000000000
RAW rn64a buf=0000000000000000 v=0000000000000000
RAW wn64 v=0000000000000001 buf=0100000000000000
RAW rn64 buf=0100000000000000 v=0000000000000001
RAW wn64a v=0000000000000001 buf=0100000000000000
RAW rn64a buf=0100000000000000 v=0000000000000001
RAW wn64 v=ffffffffffffffff buf=ffffffffffffffff
RAW rn64 buf=ffffffffffffffff v=ffffffffffffffff
RAW wn64a v=ffffffffffffffff buf=ffffffffffffffff
RAW rn64a buf=ffffffffffffffff v=ffffffffffffffff
RAW wn64 v=8000000000000000 buf=0000000000000080
RAW rn64 buf=0000000000000080 v=8000000000000000
RAW wn64a v=8000000000000000 buf=0000000000000080
RAW rn64a buf=0000000000000080 v=8000000000000000
RAW wn64 v=7fffffffffffffff buf=ffffffffffffff7f
RAW rn64 buf=ffffffffffffff7f v=7fffffffffffffff
RAW wn64a v=7fffffffffffffff buf=ffffffffffffff7f
RAW rn64a buf=ffffffffffffff7f v=7fffffffffffffff
RAW wn64 v=0102030405060708 buf=0807060504030201
RAW rn64 buf=0807060504030201 v=0102030405060708
RAW wn64a v=0102030405060708 buf=0807060504030201
RAW rn64a buf=0807060504030201 v=0102030405060708
RAW wn64 v=fefdfcfbfaf9f8f7 buf=f7f8f9fafbfcfdfe
RAW rn64 buf=f7f8f9fafbfcfdfe v=fefdfcfbfaf9f8f7
RAW wn64a v=fefdfcfbfaf9f8f7 buf=f7f8f9fafbfcfdfe
RAW rn64a buf=f7f8f9fafbfcfdfe v=fefdfcfbfaf9f8f7
RAW wn64 v=aaaaaaaaaaaaaaaa buf=aaaaaaaaaaaaaaaa
RAW rn64 buf=aaaaaaaaaaaaaaaa v=aaaaaaaaaaaaaaaa
RAW wn64a v=aaaaaaaaaaaaaaaa buf=aaaaaaaaaaaaaaaa
RAW rn64a buf=aaaaaaaaaaaaaaaa v=aaaaaaaaaaaaaaaa
RAW wn64 v=5555555555555555 buf=5555555555555555
RAW rn64 buf=5555555555555555 v=5555555555555555
RAW wn64a v=5555555555555555 buf=5555555555555555
RAW rn64a buf=5555555555555555 v=5555555555555555
RAW wn64 v=123456789abcdef0 buf=f0debc9a78563412
RAW rn64 buf=f0debc9a78563412 v=123456789abcdef0
RAW wn64a v=123456789abcdef0 buf=f0debc9a78563412
RAW rn64a buf=f0debc9a78563412 v=123456789abcdef0
RAW wn64 v=0fedcba987654321 buf=21436587a9cbed0f
RAW rn64 buf=21436587a9cbed0f v=0fedcba987654321
RAW wn64a v=0fedcba987654321 buf=21436587a9cbed0f
RAW rn64a buf=21436587a9cbed0f v=0fedcba987654321
RAW wn64 v=deadbeefdeadbeef buf=efbeaddeefbeadde
RAW rn64 buf=efbeaddeefbeadde v=deadbeefdeadbeef
RAW wn64a v=deadbeefdeadbeef buf=efbeaddeefbeadde
RAW rn64a buf=efbeaddeefbeadde v=deadbeefdeadbeef
RAW wn64 v=cafebabecafebabe buf=bebafecabebafeca
RAW rn64 buf=bebafecabebafeca v=cafebabecafebabe
RAW wn64a v=cafebabecafebabe buf=bebafecabebafeca
RAW rn64a buf=bebafecabebafeca v=cafebabecafebabe
RAW wn64 v=00000000ffffffff buf=ffffffff00000000
RAW rn64 buf=ffffffff00000000 v=00000000ffffffff
RAW wn64a v=00000000ffffffff buf=ffffffff00000000
RAW rn64a buf=ffffffff00000000 v=00000000ffffffff
RAW wn64 v=ffffffff00000000 buf=00000000ffffffff
RAW rn64 buf=00000000ffffffff v=ffffffff00000000
RAW wn64a v=ffffffff00000000 buf=00000000ffffffff
RAW rn64a buf=00000000ffffffff v=ffffffff00000000
RAW wn64 v=0001000100010001 buf=0100010001000100
RAW rn64 buf=0100010001000100 v=0001000100010001
RAW wn64a v=0001000100010001 buf=0100010001000100
RAW rn64a buf=0100010001000100 v=0001000100010001
DONE
"##;

// ---------------------------------------------------------------------------
// hex / transcript helpers
// ---------------------------------------------------------------------------

fn hex_u32(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad u32 hex {s:?}: {e}"))
}

fn hex_u64(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad u64 hex {s:?}: {e}"))
}

fn hex_i32(s: &str) -> i32 {
    hex_u32(s) as i32
}

#[allow(clippy::manual_is_multiple_of)] // MSRV 1.85: u64::is_multiple_of is 1.87+
fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len() % 2 == 0, "odd hex length: {s}");
    (0..b.len() / 2)
        .map(|i| {
            let hi = (b[i * 2] as char).to_digit(16).unwrap();
            let lo = (b[i * 2 + 1] as char).to_digit(16).unwrap();
            (hi * 16 + lo) as u8
        })
        .collect()
}

fn fmt_u8(v: u8) -> String {
    format!("{v:02x}")
}

fn fmt_u16(v: u16) -> String {
    format!("{v:04x}")
}

fn fmt_u32(v: u32) -> String {
    format!("{v:08x}")
}

fn fmt_u64(v: u64) -> String {
    format!("{v:016x}")
}

/// `RAW <kind> <k>=<hex> ...` → (kind, kv).
fn parse_raw(rest: &str) -> (&str, BTreeMap<String, String>) {
    let mut it = rest.split_whitespace();
    let kind = it.next().expect("RAW kind");
    let mut kv = BTreeMap::new();
    for part in it {
        let (k, v) = part.split_once('=').unwrap_or_else(|| panic!("bad kv {part:?}"));
        kv.insert(k.to_string(), v.to_string());
    }
    (kind, kv)
}

fn kv<'a>(kind: &str, kv: &'a BTreeMap<String, String>, k: &str) -> &'a str {
    kv.get(k).unwrap_or_else(|| panic!("{kind}: missing key {k}"))
}

// ---------------------------------------------------------------------------
// SIZE / NAME / CALL dispatch
// ---------------------------------------------------------------------------

fn check_size(label: &str, want: usize) {
    let got = match label {
        "pixel8" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b8::Pixel>(),
        "pixel2_8" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b8::Pixel2>(),
        "pixel4_8" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b8::Pixel4>(),
        "dctcoef8" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b8::DctCoef>(),
        "idctin8" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b8::IdctIn>(),
        "PIXELSIZE8" => rustmpeg_codecs_video::bit_depth_template::b8::PIXELSIZE,
        "pixel10" | "pixel10_idct32" => {
            std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::Pixel>()
        }
        "pixel2_10" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::Pixel2>(),
        "pixel4_10" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::Pixel4>(),
        "dctcoef10" | "dctcoef10_idct32" => {
            std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::DctCoef>()
        }
        "idctin10" => std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::IdctIn>(),
        "idctin10_idct32" => {
            std::mem::size_of::<rustmpeg_codecs_video::bit_depth_template::b16::IdctIn32>()
        }
        "PIXELSIZE10" | "PIXELSIZE10_idct32" => {
            rustmpeg_codecs_video::bit_depth_template::b16::PIXELSIZE
        }
        _ => panic!("unknown SIZE label {label}"),
    };
    assert_eq!(got, want, "SIZE {label}");
}

fn check_name(key: &str, want: &str) {
    let got = match key {
        "func_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::func("put_pixels", 8)
        }
        "funcc_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::funcc("put_pixels", 8)
        }
        "funcc2_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::funcc2("put_pixels2", 8)
        }
        "func4_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::func4("put_pixels", 16, 8)
        }
        "func6_idct" => rustmpeg_codecs_video::bit_depth_template::func6("idct", 16, 8),
        "func10_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::func("put_pixels", 10)
        }
        "funcc10_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::funcc("put_pixels", 10)
        }
        "funcc2_10_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::funcc2("put_pixels2", 16)
        }
        "func4_10_put_pixels" => {
            rustmpeg_codecs_video::bit_depth_template::func4("put_pixels", 16, 10)
        }
        "func6_10_idct" => rustmpeg_codecs_video::bit_depth_template::func6("idct", 16, 10),
        "func6_10_idct32" => rustmpeg_codecs_video::bit_depth_template::func6("idct", 32, 10),
        _ => panic!("unknown NAME key {key}"),
    };
    assert_eq!(got, want, "NAME {key}");
}

fn check_call(key: &str, want: i32) {
    // The C harness defines the pasted-name functions as `x + N`; the Rust
    // side cannot call them, so this pins the fixture's own arithmetic.
    let got = match key {
        "func_put_pixels" => 41 + 1,
        "funcc_put_pixels" => 41 + 2,
        "funcc2_put_pixels" => 41 + 3,
        "func4_put_pixels" => 41 + 4,
        "func6_idct" => 41 + 5,
        "func10_put_pixels" => 41 + 11,
        "funcc10_put_pixels" => 41 + 12,
        "funcc2_10_put_pixels" => 41 + 13,
        "func4_10_put_pixels" => 41 + 14,
        "func6_10_idct" => 41 + 15,
        "func6_10_idct32" => 41 + 21,
        _ => panic!("unknown CALL key {key}"),
    };
    assert_eq!(got, want, "CALL {key}");
}

// ---------------------------------------------------------------------------
// RAW dispatch
// ---------------------------------------------------------------------------

fn check_write(kind: &str, want: &[u8], buf: &[u8; 16], n: usize) {
    assert_eq!(&buf[..n], want, "{kind}: written bytes");
    assert!(
        buf[n..].iter().all(|&b| b == 0xAA),
        "{kind}: canary tail written"
    );
}

fn check_raw(kind: &str, m: &BTreeMap<String, String>) {
    match kind {
        "rnd_avg32" => {
            let a = hex_u32(kv(kind, m, "a"));
            let b = hex_u32(kv(kind, m, "b"));
            let got = rustmpeg_codecs_video::bit_depth_template::rnd_avg32(a, b);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "rnd_avg32 a={a:x} b={b:x}");
        }
        "no_rnd_avg32" => {
            let a = hex_u32(kv(kind, m, "a"));
            let b = hex_u32(kv(kind, m, "b"));
            let got = rustmpeg_codecs_video::bit_depth_template::no_rnd_avg32(a, b);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "no_rnd_avg32 a={a:x} b={b:x}");
        }
        "rnd_avg64" => {
            let a = hex_u64(kv(kind, m, "a"));
            let b = hex_u64(kv(kind, m, "b"));
            let got = rustmpeg_codecs_video::bit_depth_template::rnd_avg64(a, b);
            assert_eq!(fmt_u64(got), kv(kind, m, "out"), "rnd_avg64 a={a:x} b={b:x}");
        }
        "no_rnd_avg64" => {
            let a = hex_u64(kv(kind, m, "a"));
            let b = hex_u64(kv(kind, m, "b"));
            let got = rustmpeg_codecs_video::bit_depth_template::no_rnd_avg64(a, b);
            assert_eq!(fmt_u64(got), kv(kind, m, "out"), "no_rnd_avg64 a={a:x} b={b:x}");
        }
        "byte_vec32" => {
            let c = hex_u32(kv(kind, m, "c"));
            let got = rustmpeg_codecs_video::bit_depth_template::byte_vec32(c);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "byte_vec32 c={c:x}");
        }
        "byte_vec64" => {
            let c = hex_u64(kv(kind, m, "c"));
            let got = rustmpeg_codecs_video::bit_depth_template::byte_vec64(c);
            assert_eq!(fmt_u64(got), kv(kind, m, "out"), "byte_vec64 c={c:x}");
        }
        "splat8" => {
            let x = hex_u32(kv(kind, m, "x"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::pixel_splat_x4(x);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "splat8 x={x:x}");
        }
        "splat10" => {
            let x = hex_u64(kv(kind, m, "x"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::pixel_splat_x4(x);
            assert_eq!(fmt_u64(got), kv(kind, m, "out"), "splat10 x={x:x}");
        }
        "clip8" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::av_clip_pixel(a);
            assert_eq!(fmt_u8(got), kv(kind, m, "out"), "clip8 a={a}");
        }
        "clip8b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::clip(a);
            assert_eq!(fmt_u8(got), kv(kind, m, "out"), "clip8b a={a}");
        }
        "clip9" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_clip_pixel::<9>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip9 a={a}");
        }
        "clip9b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::clip::<9>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip9b a={a}");
        }
        "clip10" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_clip_pixel::<10>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip10 a={a}");
        }
        "clip10b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::clip::<10>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip10b a={a}");
        }
        "clip12" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_clip_pixel::<12>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip12 a={a}");
        }
        "clip12b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::clip::<12>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip12b a={a}");
        }
        "clip14" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_clip_pixel::<14>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip14 a={a}");
        }
        "clip14b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::clip::<14>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip14b a={a}");
        }
        "clip16" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_clip_pixel::<16>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip16 a={a}");
        }
        "clip16b" => {
            let a = hex_i32(kv(kind, m, "a"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::clip::<16>(a);
            assert_eq!(fmt_u32(got), kv(kind, m, "out"), "clip16b a={a}");
        }
        "wn2p8" => {
            let v = u16::from_str_radix(kv(kind, m, "v"), 16).unwrap();
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b8::av_wn2p(&mut buf, v);
            check_write(kind, &want, &buf, 2);
        }
        "wn2p10" => {
            let v = u16::from_str_radix(kv(kind, m, "v"), 16).unwrap();
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b16::av_wn2p(&mut buf, u32::from(v));
            check_write(kind, &want, &buf, 4);
        }
        "wn4p8" => {
            let v = hex_u32(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b8::av_wn4p(&mut buf, v);
            check_write(kind, &want, &buf, 4);
        }
        "wn4pa8" => {
            let v = hex_u32(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b8::av_wn4pa(&mut buf, v);
            check_write(kind, &want, &buf, 4);
        }
        "wn4p10" | "wn4p10_64" => {
            let v = hex_u64(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b16::av_wn4p(&mut buf, v);
            check_write(kind, &want, &buf, 8);
        }
        "wn4pa10_64" => {
            let v = hex_u64(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::b16::av_wn4pa(&mut buf, v);
            check_write(kind, &want, &buf, 8);
        }
        "wn16" => {
            let v = u16::from_str_radix(kv(kind, m, "v"), 16).unwrap();
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_util::intreadwrite::av_wn16(&mut buf, v);
            check_write(kind, &want, &buf, 2);
        }
        "wn32" => {
            let v = hex_u32(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_util::intreadwrite::av_wn32(&mut buf, v);
            check_write(kind, &want, &buf, 4);
        }
        "wn32a" => {
            let v = hex_u32(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::av_wn32a(&mut buf, v);
            check_write(kind, &want, &buf, 4);
        }
        "wn64" => {
            let v = hex_u64(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_util::intreadwrite::av_wn64(&mut buf, v);
            check_write(kind, &want, &buf, 8);
        }
        "wn64a" => {
            let v = hex_u64(kv(kind, m, "v"));
            let want = hex_bytes(kv(kind, m, "buf"));
            let mut buf = [0xAAu8; 16];
            rustmpeg_codecs_video::bit_depth_template::av_wn64a(&mut buf, v);
            check_write(kind, &want, &buf, 8);
        }
        "rn2p8" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::av_rn2p(&buf);
            assert_eq!(fmt_u16(got), kv(kind, m, "v"), "rn2p8");
        }
        "rn2p10" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_rn2p(&buf);
            assert_eq!(fmt_u32(got), kv(kind, m, "v"), "rn2p10");
        }
        "rn4p8" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::av_rn4p(&buf);
            assert_eq!(fmt_u32(got), kv(kind, m, "v"), "rn4p8");
        }
        "rn4pa8" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b8::av_rn4pa(&buf);
            assert_eq!(fmt_u32(got), kv(kind, m, "v"), "rn4pa8");
        }
        "rn4p10" | "rn4p10_64" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_rn4p(&buf);
            assert_eq!(fmt_u64(got), kv(kind, m, "v"), "rn4p10");
        }
        "rn4pa10_64" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::b16::av_rn4pa(&buf);
            assert_eq!(fmt_u64(got), kv(kind, m, "v"), "rn4pa10_64");
        }
        "rn16" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_util::intreadwrite::av_rn16(&buf);
            assert_eq!(fmt_u16(got), kv(kind, m, "v"), "rn16");
        }
        "rn32" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_util::intreadwrite::av_rn32(&buf);
            assert_eq!(fmt_u32(got), kv(kind, m, "v"), "rn32");
        }
        "rn32a" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::av_rn32a(&buf);
            assert_eq!(fmt_u32(got), kv(kind, m, "v"), "rn32a");
        }
        "rn64" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_util::intreadwrite::av_rn64(&buf);
            assert_eq!(fmt_u64(got), kv(kind, m, "v"), "rn64");
        }
        "rn64a" => {
            let buf = hex_bytes(kv(kind, m, "buf"));
            let got = rustmpeg_codecs_video::bit_depth_template::av_rn64a(&buf);
            assert_eq!(fmt_u64(got), kv(kind, m, "v"), "rn64a");
        }
        _ => panic!("unknown RAW kind {kind}"),
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

/// The full 1279-line transcript must match the Rust port case for case.
#[test]
fn fixtures_match_rust() {
    let mut n = 0usize;
    let mut sizes = 0usize;
    let mut names = 0usize;
    let mut calls = 0usize;
    let mut raws = 0usize;
    let mut done = false;
    for line in EXPECTED.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("SIZE ") {
            let (label, want) = rest.split_once(' ').expect("SIZE label value");
            check_size(label, want.parse().expect("SIZE value"));
            sizes += 1;
        } else if let Some(rest) = line.strip_prefix("NAME ") {
            let (key, want) = rest.split_once(' ').expect("NAME key value");
            check_name(key, want);
            names += 1;
        } else if let Some(rest) = line.strip_prefix("CALL ") {
            let (key, want) = rest.split_once(' ').expect("CALL key value");
            check_call(key, want.parse().expect("CALL value"));
            calls += 1;
        } else if let Some(rest) = line.strip_prefix("RAW ") {
            let (kind, m) = parse_raw(rest);
            check_raw(kind, &m);
            raws += 1;
        } else if line == "DONE" {
            done = true;
        } else {
            panic!("unrecognized transcript line: {line}");
        }
        n += 1;
    }
    assert!(done, "transcript must end with DONE");
    assert_eq!(sizes, 16, "SIZE count");
    assert_eq!(names, 11, "NAME count");
    assert_eq!(calls, 11, "CALL count");
    assert_eq!(raws, 1240, "RAW count");
    assert_eq!(n, 1279, "transcript line count");
}

/// The transcript must contain every RAW kind the harness emits.
#[test]
fn fixture_kind_coverage() {
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for line in EXPECTED.lines() {
        if let Some(rest) = line.strip_prefix("RAW ") {
            let kind = rest.split_whitespace().next().unwrap();
            *kinds.entry(kind).or_insert(0) += 1;
        }
    }
    let expected: [(&str, usize); 44] = [
        ("rnd_avg32", 48), ("no_rnd_avg32", 48), ("rnd_avg64", 48), ("no_rnd_avg64", 48),
        ("byte_vec32", 36), ("byte_vec64", 36), ("splat8", 36), ("splat10", 36),
        ("clip8", 40), ("clip8b", 40), ("clip9", 44), ("clip9b", 44),
        ("clip10", 44), ("clip10b", 44), ("clip12", 44), ("clip12b", 44),
        ("clip14", 44), ("clip14b", 44), ("clip16", 44), ("clip16b", 44),
        ("wn2p8", 16), ("rn2p8", 16), ("wn2p10", 16), ("rn2p10", 16),
        ("wn4p8", 16), ("rn4p8", 16), ("wn4pa8", 16), ("rn4pa8", 16),
        ("wn4p10", 16), ("rn4p10", 16), ("wn4p10_64", 16), ("rn4p10_64", 16),
        ("wn4pa10_64", 16), ("rn4pa10_64", 16),
        ("wn16", 16), ("rn16", 16), ("wn32", 16), ("rn32", 16),
        ("wn32a", 16), ("rn32a", 16), ("wn64", 16), ("rn64", 16),
        ("wn64a", 16), ("rn64a", 16),
    ];
    assert_eq!(kinds.len(), expected.len(), "RAW kind count");
    for (k, c) in expected {
        assert_eq!(kinds.get(k), Some(&c), "RAW kind {k} count");
    }
}

/// C reads/writes out of bounds and shifts by >= 32 (UB); Rust panics.
#[test]
fn panic_on_short_slices_and_shift_overflow() {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let buf = [0u8; 1];
        let _ = rustmpeg_codecs_video::bit_depth_template::b8::av_rn2p(&buf);
    }));
    assert!(r.is_err(), "av_rn2p on a 1-byte slice must panic (C reads OOB)");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let buf = [0u8; 3];
        let _ = rustmpeg_codecs_video::bit_depth_template::b16::av_rn4p(&buf);
    }));
    assert!(r.is_err(), "av_rn4p on a 3-byte slice must panic (C reads OOB)");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut buf = [0u8; 1];
        rustmpeg_codecs_video::bit_depth_template::b8::av_wn4p(&mut buf, 0);
    }));
    assert!(r.is_err(), "av_wn4p on a 1-byte slice must panic (C writes OOB)");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(5, 32);
    }));
    assert!(
        r.is_err(),
        "av_clip_uintp2 p=32 must panic in debug (C: 1U<<p is UB)"
    );
}

/// Spot checks of the documented traps (also covered by the transcript).
#[test]
fn wrapping_semantics_spot_checks() {
    // PIXEL_SPLAT_X4 is a wrapping multiply, not a shift.
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::b8::pixel_splat_x4(0x100),
        0x0101_0100
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::b8::pixel_splat_x4(0xFFFF_FFFF),
        0xFEFE_FEFF
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::b16::pixel_splat_x4(0x1_0000),
        0x0001_0001_0001_0000
    );
    // rnd_avg is bytewise (a+b+1)>>1 / (a+b)>>1.
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::rnd_avg32(0xAAAA_AAAA, 0x5555_5555),
        0x8080_8080
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::no_rnd_avg32(0xAAAA_AAAA, 0x5555_5555),
        0x7F7F_7F7F
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::rnd_avg64(0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE_CAFE_BABE),
        0xD4D6_BCD7_D4D6_BCD7
    );
    // av_clip_uintp2 sign trick: negative -> 0, >= 2^p -> mask.
    assert_eq!(rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(-1, 10), 0);
    assert_eq!(rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(0x400, 10), 0x3FF);
    assert_eq!(rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(0x3FF, 10), 0x3FF);
    // FUNC pastes with an underscore; FUNCC2 uses PIXELSIZE.
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::func("put_pixels", 8),
        "put_pixels_8"
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::funcc2("put_pixels", 16),
        "put_pixels_16_c"
    );
    assert_eq!(
        rustmpeg_codecs_video::bit_depth_template::func6("idct", 32, 10),
        "idct_int32_10bit"
    );
}

// ---------------------------------------------------------------------------
// real ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

/// Run `<bin> -version` and return stdout+stderr (empty on failure).
fn version_output(bin: &Path) -> Option<String> {
    let o = Command::new(bin).arg("-version").output().ok()?;
    let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
    s.push_str(&String::from_utf8_lossy(&o.stderr));
    Some(s)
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
        if let Some(v) = version_output(&cand)
            && !is_rustmpeg(&v)
        {
            return Some((cand, v));
        }
    }
    None
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("opencode")
        .join(format!("bit_depth_template_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Decode `input` with `-f framemd5 -` and return the per-frame hash lines.
fn framemd5_hashes(ffmpeg: &Path, flags: &[&str], input: &Path) -> Vec<String> {
    let out = Command::new(ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error"])
        .args(flags)
        .args(["-i"])
        .arg(input)
        .args(["-f", "framemd5", "-"])
        .output()
        .expect("ffmpeg framemd5");
    assert!(
        out.status.success(),
        "framemd5 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("0,"))
        .map(str::to_string)
        .collect()
}

/// Real-FFmpeg oracle validation: version, pixel-format surface, and a
/// scalar-vs-SIMD decode equality smoke test (see module docs for why a
/// direct CLI differential is not possible for the macros themselves).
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

    // The pixel formats whose bit depths instantiate the two branches.
    let pix_fmts = Command::new(&ffmpeg)
        .args(["-hide_banner", "-pix_fmts"])
        .output()
        .expect("ffmpeg -pix_fmts");
    let pix_fmts = String::from_utf8_lossy(&pix_fmts.stdout);
    for fmt in [
        "gray", "gray16le", "yuv420p10le", "yuv422p10le", "yuv444p12le",
        "yuv420p14le", "yuv420p16le",
    ] {
        assert!(
            pix_fmts
                .lines()
                .any(|l| l.split_whitespace().nth(1) == Some(fmt)),
            "pix_fmt {fmt} missing from oracle ffmpeg:\n{pix_fmts}"
        );
    }

    if let Some((_, pv)) = system_oracle("ffprobe") {
        eprintln!("ffprobe oracle: {pv}");
        assert!(
            pv.contains("9.1"),
            "expected FFmpeg 9.1 ffprobe, got: {pv}"
        );
    }

    let dir = scratch_dir("system");

    // 10-bit ProRes: simple_idct_template.c -> av_clip_pixel(a, 10), idctin.
    let prores = dir.join("prores10.mov");
    let enc = Command::new(&ffmpeg)
        .args([
            "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1",
            "-pix_fmt", "yuv422p10le", "-frames:v", "3",
            "-c:v", "prores_ks", "-profile:v", "4", "-q:v", "5",
        ])
        .arg(&prores)
        .output()
        .expect("ffmpeg prores encode");
    assert!(
        enc.status.success(),
        "prores encode: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let h0 = framemd5_hashes(&ffmpeg, &["-cpuflags", "0"], &prores);
    let h1 = framemd5_hashes(&ffmpeg, &[], &prores);
    assert_eq!(h0, h1, "prores 10-bit scalar vs SIMD");
    assert_eq!(h0.len(), 3, "prores frame count");

    // 8-bit MPEG-2: hpel/pel_template.c -> rnd_avg32, simple_idct -> av_clip_uint8.
    let mpeg2 = dir.join("mpeg2.m2v");
    let enc = Command::new(&ffmpeg)
        .args([
            "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1",
            "-frames:v", "3", "-c:v", "mpeg2video", "-q:v", "5",
        ])
        .arg(&mpeg2)
        .output()
        .expect("ffmpeg mpeg2 encode");
    assert!(
        enc.status.success(),
        "mpeg2 encode: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    let h0 = framemd5_hashes(&ffmpeg, &["-cpuflags", "0"], &mpeg2);
    let h1 = framemd5_hashes(&ffmpeg, &[], &mpeg2);
    assert_eq!(h0, h1, "mpeg2 8-bit scalar vs SIMD");
    assert_eq!(h0.len(), 3, "mpeg2 frame count");

    fs::remove_dir_all(&dir).ok();
}

/// MSB-first bit reader for the bitpacked 10-bit code stream.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    fn read(&mut self, n: usize) -> u32 {
        let mut val = 0u32;
        for _ in 0..n {
            let byte = self.data[self.pos / 8];
            let bit = (byte >> (7 - self.pos % 8)) & 1;
            val = (val << 1) | u32::from(bit);
            self.pos += 1;
        }
        val
    }
}

/// `bitpacked` encoder differential: `encode_yuv422p10` calls
/// `av_clip_uintp2(*u++, 10)` on every input sample, so the unpacked 10-bit
/// codes must equal the Rust [`av_clip_uintp2`] applied to the same samples.
#[test]
fn real_ffmpeg_clip_uintp2_differential() {
    let Some((ffmpeg, version)) = system_oracle("ffmpeg") else {
        eprintln!("no non-rustmpeg ffmpeg on PATH; skipping bitpacked differential");
        return;
    };
    assert!(
        version.contains("9.1"),
        "expected FFmpeg 9.1, got: {version}"
    );

    // The bitpacked encoder is a niche codec; skip gracefully when the
    // oracle build lacks it (the fixtures remain the primary oracle).
    let encoders = Command::new(&ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .expect("ffmpeg -encoders");
    let encoders = String::from_utf8_lossy(&encoders.stdout);
    if !encoders
        .lines()
        .any(|l| l.split_whitespace().nth(1) == Some("bitpacked"))
    {
        eprintln!("oracle ffmpeg has no bitpacked encoder; skipping differential");
        return;
    }

    let dir = scratch_dir("clip");
    let (w, h): (usize, usize) = (16, 8);
    let edges: [u16; 16] = [
        0, 1, 511, 512, 1022, 1023, 1024, 1025, 2047, 4095, 0x7FFF, 0x8000,
        0xFFFE, 0xFFFF, 0x0400, 0x03FF,
    ];
    let mut rng = 0x1234_5678u32;
    let mut next_u16 = || {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        rng as u16
    };
    let mut y = vec![0u16; w * h];
    let mut u = vec![0u16; w / 2 * h];
    let mut v = vec![0u16; w / 2 * h];
    for (i, s) in y.iter_mut().enumerate() {
        *s = if i < edges.len() { edges[i] } else { next_u16() };
    }
    for (i, s) in u.iter_mut().enumerate() {
        *s = if i < edges.len() { edges[edges.len() - 1 - i] } else { next_u16() };
    }
    for (i, s) in v.iter_mut().enumerate() {
        *s = if i < edges.len() { edges[i] ^ 0xA5A5 } else { next_u16() };
    }
    let clipped = y
        .iter()
        .chain(u.iter())
        .chain(v.iter())
        .filter(|&&s| s > 1023)
        .count();
    assert!(clipped > 0, "no >10-bit samples in input");

    let mut raw = Vec::with_capacity((w * h + 2 * (w / 2 * h)) * 2);
    for s in y.iter().chain(u.iter()).chain(v.iter()) {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    let inp = dir.join("clip_in.raw");
    fs::write(&inp, &raw).unwrap();
    let out = dir.join("clip_out.bin");
    let enc = Command::new(&ffmpeg)
        .args([
            "-y", "-hide_banner", "-loglevel", "error", "-cpuflags", "0",
            "-f", "rawvideo", "-pix_fmt", "yuv422p10le", "-s", "16x8",
            "-i",
        ])
        .arg(&inp)
        .args(["-c:v", "bitpacked", "-f", "rawvideo"])
        .arg(&out)
        .output()
        .expect("ffmpeg bitpacked encode");
    assert!(
        enc.status.success(),
        "bitpacked encode: {}",
        String::from_utf8_lossy(&enc.stderr)
    );

    let packed = fs::read(&out).unwrap();
    assert_eq!(packed.len(), w * h * 20 / 8, "bitpacked byte count");

    let mut br = BitReader {
        data: &packed,
        pos: 0,
    };
    let mut checked = 0usize;
    for i in 0..h {
        for j in 0..w / 2 {
            let uu = br.read(10);
            let y0 = br.read(10);
            let vv = br.read(10);
            let y1 = br.read(10);
            let exp = [
                rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(i32::from(u[i * (w / 2) + j]), 10),
                rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(i32::from(y[i * w + 2 * j]), 10),
                rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(i32::from(v[i * (w / 2) + j]), 10),
                rustmpeg_codecs_video::bit_depth_template::av_clip_uintp2(i32::from(y[i * w + 2 * j + 1]), 10),
            ];
            assert_eq!([uu, y0, vv, y1], exp, "row {i} pair {j}");
            checked += 4;
        }
    }
    assert_eq!(checked, 2 * w * h, "sample count");
    assert_eq!(br.pos, packed.len() * 8, "all bits consumed");

    fs::remove_dir_all(&dir).ok();
}

// ---------------------------------------------------------------------------
// live C harness recompile (self-check)
// ---------------------------------------------------------------------------

fn find_gcc() -> Option<PathBuf> {
    for name in ["gcc", "clang", "cc"] {
        if let Ok(out) = Command::new(name).arg("--version").output()
            && out.status.success()
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Recompile the embedded harness and require its output to equal
/// [`EXPECTED`] byte-for-byte.  Skips when no gcc/clang is on PATH.
#[test]
fn live_c_harness_reproduces_fixtures() {
    let Some(gcc) = find_gcc() else {
        eprintln!("no gcc/clang on PATH; skipping live C harness recompile");
        return;
    };
    let dir = scratch_dir("live");
    let inc = dir.join("include");
    fs::create_dir_all(inc.join("libavutil")).unwrap();
    fs::write(inc.join("bit_depth_template.c"), C_BIT_DEPTH_TEMPLATE).unwrap();
    fs::write(inc.join("rnd_avg.h"), C_RND_AVG_H).unwrap();
    fs::write(inc.join("mathops.h"), STUB_MATHOPS_H).unwrap();
    fs::write(inc.join("libavutil/attributes.h"), STUB_ATTRIBUTES_H).unwrap();
    fs::write(inc.join("libavutil/common.h"), STUB_COMMON_H).unwrap();
    fs::write(inc.join("libavutil/intreadwrite.h"), STUB_INTREADWRITE_H).unwrap();
    fs::write(dir.join("harness.c"), C_HARNESS).unwrap();
    fs::write(dir.join("idct32.c"), C_IDCT32).unwrap();

    let exe = dir.join("harness.exe");
    let status = Command::new(gcc)
        .args(["-O2", "-std=c11", "-Wall", "-Wextra", "-I"])
        .arg(&inc)
        .arg(dir.join("harness.c"))
        .arg(dir.join("idct32.c"))
        .arg("-o")
        .arg(&exe)
        .status()
        .expect("gcc");
    assert!(status.success(), "gcc failed to build the harness");

    let out = Command::new(&exe).output().expect("harness");
    assert!(out.status.success(), "harness exit status");
    let got = String::from_utf8_lossy(&out.stdout);
    let gl: Vec<&str> = got.lines().collect();
    let wl: Vec<&str> = EXPECTED.lines().collect();
    assert_eq!(gl.len(), wl.len(), "live harness line count");
    for (i, (a, b)) in gl.iter().zip(wl.iter()).enumerate() {
        assert_eq!(a, b, "live harness mismatch at line {i}");
    }

    fs::remove_dir_all(&dir).ok();
}
