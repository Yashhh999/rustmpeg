//! `libavfilter/palette.c` + `libavfilter/palette.h` (FFmpeg release/9.1)
//! — literal port of the integer sRGB <-> OkLab colour-conversion helpers
//! and the `ff_lowbias32` hash shared by `vf_palettegen` / `vf_paletteuse`.
//!
//! # Coverage
//!
//! * The two file-static lookup tables `srgb2linear[256]` (sRGB EOTF,
//!   16-bit) and `linear2srgb[512]` (sRGB OETF, 9-bit index), copied
//!   verbatim from the C source.
//! * [`ff_linear_int_to_srgb_u8`] — 16-bit linear light to 8-bit sRGB
//!   component, with the `x <= 0` / `x >= K` clamps and the
//!   `linear2srgb` linear interpolation `(m*(y1-y0) + K/2)/K + y0`.
//! * [`cbrt01_int`] — the file-static integer cube root on `[0;1]`
//!   (polynomial initial approximation + two Halley iterations, all in
//!   `int64_t` with the `(a + b/2)/b` rounding). Exposed `pub` like
//!   `bbox`'s file-static `bbox_8`/`bbox_16` kernels so the oracle can
//!   replay the direct sweep.
//! * [`div_round64`] — the file-static sign-aware rounded division
//!   `(a^b)<0 ? (a-b/2)/b : (a+b/2)/b`. Exposed `pub` for the same
//!   reason.
//! * [`Lab`] (`struct Lab { int32_t L, a, b; }`),
//!   [`ff_srgb_u8_to_oklab_int`] (sRGB u32 -> OkLab) and
//!   [`ff_oklab_int_to_srgb_u8`] (OkLab -> sRGB u32).
//! * [`ff_lowbias32`] — the lowbias32 hash
//!   (`https://nullprogram.com/blog/2018/07/31/`).
//!
//! # Mapping onto the local model
//!
//! * `K = (1<<16)-1`, `K2 = (int64_t)K*K`, `P = (1<<9)-1` are private
//!   `const`s mirroring the C `#define`s.
//! * The C `uint16_t` / `uint8_t` tables become `[u16; 256]` /
//!   `[u8; 512]`; indexing is bounds-checked (the C indices are provably
//!   in range: `i = xP/K < P` so `i+1 <= P`).
//! * All C `int32_t` / `int64_t` / `uint32_t` parameters keep their
//!   width. C truncating division (`/`, `%`) maps to Rust `/`, `%`
//!   (both truncate toward zero); C `int64_t` -> `int32_t` assignments
//!   map to `as i32` (two's-complement truncation, matching gcc).
//! * The reference build is `gcc -O2 -fwrapv`, so every signed
//!   multiplication / addition that can overflow uses `wrapping_*`:
//!   `cbrt01_int`'s `u*u*u` and the `l_*l_*l_` cubes in
//!   [`ff_oklab_int_to_srgb_u8`] (the `Lab` input is public, so `l_` can
//!   reach ~3.9e9 and the cube overflows `int64_t`), and
//!   [`div_round64`]'s `a ± b/2`. Where the C expression provably stays
//!   in range (the `27015LL*r + ...` LMS sums, the `13792LL*l_ + ...`
//!   OkLab sums, the final `267169LL*l + ...` sRGB sums) plain
//!   arithmetic is used.
//! * `ff_linear_int_to_srgb_u8`'s `x * P` and `m * (y1 - y0)` stay in
//!   `int32_t` for all reachable `x` (`0 < x < K`), so no wrapping is
//!   needed there.
//!
//! # Traps / documented limits
//!
//! * **`div_round64` panics on `b == 0` and on `(a, b) ==
//!   (i64::MIN, -1)`** — the same cases that are undefined behaviour
//!   (division by zero / `idiv` overflow) in C. The oracle harness
//!   never generates them; the C callers always pass `b = K`.
//! * **`cbrt01_int` returns `K` for `x >= K` and `0` for `x <= 0`**
//!   before any arithmetic; the polynomial + Halley path only runs on
//!   `0 < x < K`, where `u` is provably positive and `den > 0`.
//! * **`ff_srgb_u8_to_oklab_int` ignores the alpha byte**: only
//!   `srgb >> 16 & 0xff`, `srgb >> 8 & 0xff`, `srgb & 0xff` are
//!   table-looked-up, so the full `u32` range is valid input.
//! * **`ff_oklab_int_to_srgb_u8` truncates `int64_t` to `int32_t`** at
//!   the `l = l_*l_*l_ / K2` assignments and at the
//!   `ff_linear_int_to_srgb_u8(...)` argument (C implicit conversion);
//!   both are modelled with `as i32`. The returned `r<<16 | g<<8 | b`
//!   is a `u32` with the top byte zero.
//! * No `unsafe`, no external crates, no floating point anywhere — the
//!   whole file is deterministic integer arithmetic.
//!
//! # Oracle
//!
//! `tests/oracle_filter_palette.rs` replays
//! `tests/fixtures/oracle_filter_palette.txt`, the transcript of a C
//! harness that `#include`s the **verbatim** release/9.1
//! `libavfilter/palette.c` (copied from the release/9.1 tree at
//! `/home/vscode/ffmpeg9`, commit `08fe207`, byte-identical to
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/palette.c`)
//! and compiles it with `gcc -O2 -fwrapv` (gcc 12.2.0). Including the
//! `.c` reaches the file-static `cbrt01_int()` / `div_round64()` so
//! they get direct oracle coverage too. The harness drives ~230k
//! deterministic cases: exhaustive `ff_linear_int_to_srgb_u8` over
//! `[0; 65535]`, exhaustive `ff_lowbias32` over `[0; 65535]`,
//! exhaustive `cbrt01_int` over `[0; 65536]`, exhaustive
//! `div_round64` over a curated `int64_t` pair grid, channel sweeps +
//! splitmix64-random sRGB values through `ff_srgb_u8_to_oklab_int`,
//! their round-trips plus a 12^3 extreme-`Lab` grid + random `Lab`
//! through `ff_oklab_int_to_srgb_u8`, and `int32_t` boundary / random
//! samples for the clamps. Every case dumps the exact C result; the
//! Rust port is replayed on the same inputs and compared field-for-field.
//!
//! No live-ffmpeg test: `palette.c`'s helpers are internal to
//! libavfilter and only reachable through `palettegen` / `paletteuse`,
//! whose CLI output also depends on the histogram, k-means box
//! quantisation and k-d-tree nearest-colour search of those filters
//! (not ported here), so a CLI differential would not isolate this
//! file — the same reasoning as `generate_wave_table.rs`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::unreadable_literal
)]

/// `K` — `#define K ((1 << 16) - 1)` (65535).
const K: i32 = (1 << 16) - 1;
/// `K2` — `#define K2 ((int64_t)K*K)` (4294836225).
const K2: i64 = K as i64 * K as i64;
/// `P` — `#define P ((1 << 9) - 1)` (511).
const P: i32 = (1 << 9) - 1;

/// `srgb2linear[256]` — sRGB EOTF table, `f(x) = x < 0.04045 ?
/// x/12.92 : ((x+0.055)/1.055)^2.4` remapped to `[0; K]` and rounded.
/// Verbatim from `palette.c`.
static SRGB2LINEAR: [u16; 256] = [
    0x0000, 0x0014, 0x0028, 0x003c, 0x0050, 0x0063, 0x0077, 0x008b,
    0x009f, 0x00b3, 0x00c7, 0x00db, 0x00f1, 0x0108, 0x0120, 0x0139,
    0x0154, 0x016f, 0x018c, 0x01ab, 0x01ca, 0x01eb, 0x020e, 0x0232,
    0x0257, 0x027d, 0x02a5, 0x02ce, 0x02f9, 0x0325, 0x0353, 0x0382,
    0x03b3, 0x03e5, 0x0418, 0x044d, 0x0484, 0x04bc, 0x04f6, 0x0532,
    0x056f, 0x05ad, 0x05ed, 0x062f, 0x0673, 0x06b8, 0x06fe, 0x0747,
    0x0791, 0x07dd, 0x082a, 0x087a, 0x08ca, 0x091d, 0x0972, 0x09c8,
    0x0a20, 0x0a79, 0x0ad5, 0x0b32, 0x0b91, 0x0bf2, 0x0c55, 0x0cba,
    0x0d20, 0x0d88, 0x0df2, 0x0e5e, 0x0ecc, 0x0f3c, 0x0fae, 0x1021,
    0x1097, 0x110e, 0x1188, 0x1203, 0x1280, 0x1300, 0x1381, 0x1404,
    0x1489, 0x1510, 0x159a, 0x1625, 0x16b2, 0x1741, 0x17d3, 0x1866,
    0x18fb, 0x1993, 0x1a2c, 0x1ac8, 0x1b66, 0x1c06, 0x1ca7, 0x1d4c,
    0x1df2, 0x1e9a, 0x1f44, 0x1ff1, 0x20a0, 0x2150, 0x2204, 0x22b9,
    0x2370, 0x242a, 0x24e5, 0x25a3, 0x2664, 0x2726, 0x27eb, 0x28b1,
    0x297b, 0x2a46, 0x2b14, 0x2be3, 0x2cb6, 0x2d8a, 0x2e61, 0x2f3a,
    0x3015, 0x30f2, 0x31d2, 0x32b4, 0x3399, 0x3480, 0x3569, 0x3655,
    0x3742, 0x3833, 0x3925, 0x3a1a, 0x3b12, 0x3c0b, 0x3d07, 0x3e06,
    0x3f07, 0x400a, 0x4110, 0x4218, 0x4323, 0x4430, 0x453f, 0x4651,
    0x4765, 0x487c, 0x4995, 0x4ab1, 0x4bcf, 0x4cf0, 0x4e13, 0x4f39,
    0x5061, 0x518c, 0x52b9, 0x53e9, 0x551b, 0x5650, 0x5787, 0x58c1,
    0x59fe, 0x5b3d, 0x5c7e, 0x5dc2, 0x5f09, 0x6052, 0x619e, 0x62ed,
    0x643e, 0x6591, 0x66e8, 0x6840, 0x699c, 0x6afa, 0x6c5b, 0x6dbe,
    0x6f24, 0x708d, 0x71f8, 0x7366, 0x74d7, 0x764a, 0x77c0, 0x7939,
    0x7ab4, 0x7c32, 0x7db3, 0x7f37, 0x80bd, 0x8246, 0x83d1, 0x855f,
    0x86f0, 0x8884, 0x8a1b, 0x8bb4, 0x8d50, 0x8eef, 0x9090, 0x9235,
    0x93dc, 0x9586, 0x9732, 0x98e2, 0x9a94, 0x9c49, 0x9e01, 0x9fbb,
    0xa179, 0xa339, 0xa4fc, 0xa6c2, 0xa88b, 0xaa56, 0xac25, 0xadf6,
    0xafca, 0xb1a1, 0xb37b, 0xb557, 0xb737, 0xb919, 0xbaff, 0xbce7,
    0xbed2, 0xc0c0, 0xc2b1, 0xc4a5, 0xc69c, 0xc895, 0xca92, 0xcc91,
    0xce94, 0xd099, 0xd2a1, 0xd4ad, 0xd6bb, 0xd8cc, 0xdae0, 0xdcf7,
    0xdf11, 0xe12e, 0xe34e, 0xe571, 0xe797, 0xe9c0, 0xebec, 0xee1b,
    0xf04d, 0xf282, 0xf4ba, 0xf6f5, 0xf933, 0xfb74, 0xfdb8, 0xffff,
];

/// `linear2srgb[P + 1]` — sRGB OETF table, `f(x) = x < 0.0031308 ?
/// x*12.92 : 1.055*x^(1/2.4)-0.055` remapped to `[0; 0xff]` and rounded,
/// reduced to 9-bit precision. Verbatim from `palette.c`.
static LINEAR2SRGB: [u8; 512] = [
    0x00, 0x06, 0x0d, 0x12, 0x16, 0x19, 0x1c, 0x1f,
    0x22, 0x24, 0x26, 0x28, 0x2a, 0x2c, 0x2e, 0x30,
    0x32, 0x33, 0x35, 0x36, 0x38, 0x39, 0x3b, 0x3c,
    0x3d, 0x3e, 0x40, 0x41, 0x42, 0x43, 0x45, 0x46,
    0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e,
    0x4f, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56,
    0x56, 0x57, 0x58, 0x59, 0x5a, 0x5b, 0x5b, 0x5c,
    0x5d, 0x5e, 0x5f, 0x5f, 0x60, 0x61, 0x62, 0x62,
    0x63, 0x64, 0x65, 0x65, 0x66, 0x67, 0x67, 0x68,
    0x69, 0x6a, 0x6a, 0x6b, 0x6c, 0x6c, 0x6d, 0x6e,
    0x6e, 0x6f, 0x6f, 0x70, 0x71, 0x71, 0x72, 0x73,
    0x73, 0x74, 0x74, 0x75, 0x76, 0x76, 0x77, 0x77,
    0x78, 0x79, 0x79, 0x7a, 0x7a, 0x7b, 0x7b, 0x7c,
    0x7d, 0x7d, 0x7e, 0x7e, 0x7f, 0x7f, 0x80, 0x80,
    0x81, 0x81, 0x82, 0x82, 0x83, 0x84, 0x84, 0x85,
    0x85, 0x86, 0x86, 0x87, 0x87, 0x88, 0x88, 0x89,
    0x89, 0x8a, 0x8a, 0x8b, 0x8b, 0x8c, 0x8c, 0x8c,
    0x8d, 0x8d, 0x8e, 0x8e, 0x8f, 0x8f, 0x90, 0x90,
    0x91, 0x91, 0x92, 0x92, 0x93, 0x93, 0x93, 0x94,
    0x94, 0x95, 0x95, 0x96, 0x96, 0x97, 0x97, 0x97,
    0x98, 0x98, 0x99, 0x99, 0x9a, 0x9a, 0x9a, 0x9b,
    0x9b, 0x9c, 0x9c, 0x9c, 0x9d, 0x9d, 0x9e, 0x9e,
    0x9f, 0x9f, 0x9f, 0xa0, 0xa0, 0xa1, 0xa1, 0xa1,
    0xa2, 0xa2, 0xa3, 0xa3, 0xa3, 0xa4, 0xa4, 0xa5,
    0xa5, 0xa5, 0xa6, 0xa6, 0xa6, 0xa7, 0xa7, 0xa8,
    0xa8, 0xa8, 0xa9, 0xa9, 0xa9, 0xaa, 0xaa, 0xab,
    0xab, 0xab, 0xac, 0xac, 0xac, 0xad, 0xad, 0xae,
    0xae, 0xae, 0xaf, 0xaf, 0xaf, 0xb0, 0xb0, 0xb0,
    0xb1, 0xb1, 0xb1, 0xb2, 0xb2, 0xb3, 0xb3, 0xb3,
    0xb4, 0xb4, 0xb4, 0xb5, 0xb5, 0xb5, 0xb6, 0xb6,
    0xb6, 0xb7, 0xb7, 0xb7, 0xb8, 0xb8, 0xb8, 0xb9,
    0xb9, 0xb9, 0xba, 0xba, 0xba, 0xbb, 0xbb, 0xbb,
    0xbc, 0xbc, 0xbc, 0xbd, 0xbd, 0xbd, 0xbe, 0xbe,
    0xbe, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc1,
    0xc1, 0xc1, 0xc1, 0xc2, 0xc2, 0xc2, 0xc3, 0xc3,
    0xc3, 0xc4, 0xc4, 0xc4, 0xc5, 0xc5, 0xc5, 0xc6,
    0xc6, 0xc6, 0xc6, 0xc7, 0xc7, 0xc7, 0xc8, 0xc8,
    0xc8, 0xc9, 0xc9, 0xc9, 0xc9, 0xca, 0xca, 0xca,
    0xcb, 0xcb, 0xcb, 0xcc, 0xcc, 0xcc, 0xcc, 0xcd,
    0xcd, 0xcd, 0xce, 0xce, 0xce, 0xce, 0xcf, 0xcf,
    0xcf, 0xd0, 0xd0, 0xd0, 0xd0, 0xd1, 0xd1, 0xd1,
    0xd2, 0xd2, 0xd2, 0xd2, 0xd3, 0xd3, 0xd3, 0xd4,
    0xd4, 0xd4, 0xd4, 0xd5, 0xd5, 0xd5, 0xd6, 0xd6,
    0xd6, 0xd6, 0xd7, 0xd7, 0xd7, 0xd7, 0xd8, 0xd8,
    0xd8, 0xd9, 0xd9, 0xd9, 0xd9, 0xda, 0xda, 0xda,
    0xda, 0xdb, 0xdb, 0xdb, 0xdc, 0xdc, 0xdc, 0xdc,
    0xdd, 0xdd, 0xdd, 0xdd, 0xde, 0xde, 0xde, 0xde,
    0xdf, 0xdf, 0xdf, 0xe0, 0xe0, 0xe0, 0xe0, 0xe1,
    0xe1, 0xe1, 0xe1, 0xe2, 0xe2, 0xe2, 0xe2, 0xe3,
    0xe3, 0xe3, 0xe3, 0xe4, 0xe4, 0xe4, 0xe4, 0xe5,
    0xe5, 0xe5, 0xe5, 0xe6, 0xe6, 0xe6, 0xe6, 0xe7,
    0xe7, 0xe7, 0xe7, 0xe8, 0xe8, 0xe8, 0xe8, 0xe9,
    0xe9, 0xe9, 0xe9, 0xea, 0xea, 0xea, 0xea, 0xeb,
    0xeb, 0xeb, 0xeb, 0xec, 0xec, 0xec, 0xec, 0xed,
    0xed, 0xed, 0xed, 0xee, 0xee, 0xee, 0xee, 0xef,
    0xef, 0xef, 0xef, 0xef, 0xf0, 0xf0, 0xf0, 0xf0,
    0xf1, 0xf1, 0xf1, 0xf1, 0xf2, 0xf2, 0xf2, 0xf2,
    0xf3, 0xf3, 0xf3, 0xf3, 0xf3, 0xf4, 0xf4, 0xf4,
    0xf4, 0xf5, 0xf5, 0xf5, 0xf5, 0xf6, 0xf6, 0xf6,
    0xf6, 0xf6, 0xf7, 0xf7, 0xf7, 0xf7, 0xf8, 0xf8,
    0xf8, 0xf8, 0xf9, 0xf9, 0xf9, 0xf9, 0xf9, 0xfa,
    0xfa, 0xfa, 0xfa, 0xfb, 0xfb, 0xfb, 0xfb, 0xfb,
    0xfc, 0xfc, 0xfc, 0xfc, 0xfd, 0xfd, 0xfd, 0xfd,
    0xfd, 0xfe, 0xfe, 0xfe, 0xfe, 0xff, 0xff, 0xff,
];

/// `Lab` — `struct Lab { int32_t L, a, b; }` from `palette.h`.
///
/// Field order matches the C struct (`L`, `a`, `b`).
#[allow(non_snake_case)] // field name mirrors the C header exactly
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lab {
    pub L: i32,
    pub a: i32,
    pub b: i32,
}

/// `ff_linear_int_to_srgb_u8()` — map a 16-bit linear value to an sRGB
/// 8-bit colour component (gamma compressed from optical to electrical
/// value).
///
/// Clamps: `x <= 0` -> `0`, `x >= K` -> `0xff`. Otherwise the
/// `linear2srgb` table is linearly interpolated:
/// `xP = x*P`, `i = xP/K`, `m = xP%K`,
/// `(m*(y1-y0) + K/2)/K + y0`.
pub fn ff_linear_int_to_srgb_u8(x: i32) -> u8 {
    if x <= 0 {
        return 0;
    } else if x >= K {
        return 0xff;
    }
    // C: const int32_t xP = x * P; — 0 < x < K keeps xP < 33.5e6, no overflow.
    let x_p = x.wrapping_mul(P);
    let i = x_p / K;
    let m = x_p % K;
    let y0 = i32::from(LINEAR2SRGB[i as usize]);
    let y1 = i32::from(LINEAR2SRGB[(i + 1) as usize]);
    // C: return (m * (y1 - y0) + K/2) / K + y0; — m < K, y1-y0 <= 255.
    ((m.wrapping_mul(y1 - y0).wrapping_add(K / 2)) / K + y0) as u8
}

/// `cbrt01_int()` — integer cube root working only within `[0;1]`.
///
/// File-static in C; exposed `pub` for direct oracle coverage (like
/// `bbox`'s file-static kernels). Clamps `x <= 0` -> `0`, `x >= K` ->
/// `K`; otherwise the polynomial initial approximation
/// `x³ - 2.19893x² + 2.01593x + 0.219407` (truncating, no rounding)
/// followed by two Halley iterations
/// `u = (u*(2x + u³/K2) + den/2)/den`, `den = x + (2u³ + K2/2)/K2`.
///
/// Panics: never for any `i32` input (all intermediate `int64_t` values
/// stay in range; `den > 0` on the `0 < x < K` path).
pub fn cbrt01_int(x: i32) -> i32 {
    let mut u: i64;

    // C: if (x <= 0) return 0; if (x >= K) return K;
    if x <= 0 {
        return 0;
    }
    if x >= K {
        return K;
    }

    // C: u = x*(x*(x + -144107LL) / K + 132114LL) / K + 14379LL;
    // All operands are int64_t (the LL suffixes); division truncates.
    let x64 = i64::from(x);
    u = x64 * (x64 * (x64 + -144107i64) / i64::from(K) + 132114i64) / i64::from(K) + 14379i64;

    // C: for (int i = 0; i < 2; i++) { ... } — two Halley iterations.
    for _ in 0..2 {
        let u3 = u * u * u;
        let den = x64 + (2 * u3 + K2 / 2) / K2;
        u = (u * (2 * x64 + (u3 + K2 / 2) / K2) + den / 2) / den;
    }

    // C: return u; (int64_t -> int32_t truncation; u <= ~67922 here).
    u as i32
}

/// `div_round64()` — sign-aware rounded division.
///
/// File-static in C; exposed `pub` for direct oracle coverage.
/// `(a^b) < 0 ? (a - b/2)/b : (a + b/2)/b`, with `int64_t` truncating
/// division and `-fwrapv` wrapping on `a ± b/2` overflow.
///
/// Panics: on `b == 0` and on `(a, b) == (i64::MIN, -1)` — the same
/// cases that are undefined behaviour in C (division by zero / `idiv`
/// overflow). The C callers always pass `b = K`.
pub fn div_round64(a: i64, b: i64) -> i64 {
    if (a ^ b) < 0 {
        (a.wrapping_sub(b / 2)) / b
    } else {
        (a.wrapping_add(b / 2)) / b
    }
}

/// `ff_srgb_u8_to_oklab_int()` — sRGB (non-linear) u32 to OkLab.
///
/// The alpha byte is ignored (only the low 24 bits are table-looked-up).
/// The LMS sums can reach `K + 1` ("lms can actually be slightly over K
/// due to rounded coefficients"); `cbrt01_int` clamps those to `K`.
///
/// `@see https://bottosson.github.io/posts/oklab/`
pub fn ff_srgb_u8_to_oklab_int(srgb: u32) -> Lab {
    let r = i32::from(SRGB2LINEAR[((srgb >> 16) & 0xff) as usize]);
    let g = i32::from(SRGB2LINEAR[((srgb >> 8) & 0xff) as usize]);
    let b = i32::from(SRGB2LINEAR[(srgb & 0xff) as usize]);

    // C: (27015LL*r + 35149LL*g + 3372LL*b + K/2) / K — int64_t maths,
    // result fits int32_t (max 65536).
    let l = (27015i64 * i64::from(r)
        + 35149i64 * i64::from(g)
        + 3372i64 * i64::from(b)
        + i64::from(K) / 2)
        / i64::from(K);
    let m = (13887i64 * i64::from(r)
        + 44610i64 * i64::from(g)
        + 7038i64 * i64::from(b)
        + i64::from(K) / 2)
        / i64::from(K);
    let s = (5787i64 * i64::from(r)
        + 18462i64 * i64::from(g)
        + 41286i64 * i64::from(b)
        + i64::from(K) / 2)
        / i64::from(K);
    let l = l as i32;
    let m = m as i32;
    let s = s as i32;

    let l_ = cbrt01_int(l);
    let m_ = cbrt01_int(m);
    let s_ = cbrt01_int(s);

    // C: .L = div_round64( 13792LL*l_ +  52010LL*m_ -   267LL*s_, K) etc.
    // div_round64 returns int64_t; the struct fields are int32_t.
    Lab {
        L: div_round64(
            13792i64 * i64::from(l_) + 52010i64 * i64::from(m_) - 267i64 * i64::from(s_),
            i64::from(K),
        ) as i32,
        a: div_round64(
            129628i64 * i64::from(l_) - 159158i64 * i64::from(m_) + 29530i64 * i64::from(s_),
            i64::from(K),
        ) as i32,
        b: div_round64(
            1698i64 * i64::from(l_) + 51299i64 * i64::from(m_) - 52997i64 * i64::from(s_),
            i64::from(K),
        ) as i32,
    }
}

/// `ff_oklab_int_to_srgb_u8()` — OkLab to sRGB (non-linear) u32.
///
/// The inverse LMS sums `l_`/`m_`/`s_` are `int64_t`; the cubes
/// `l_*l_*l_ / K2` are `int64_t` multiplications that wrap (`-fwrapv`)
/// for extreme `Lab` inputs and are then truncated to `int32_t`. The
/// final `267169LL*l + ...` sums are `int64_t` and truncated to
/// `int32_t` at the `ff_linear_int_to_srgb_u8` call (C implicit
/// conversion).
///
/// `@see https://bottosson.github.io/posts/oklab/`
pub fn ff_oklab_int_to_srgb_u8(c: Lab) -> u32 {
    let l_ = i64::from(c.L)
        + div_round64(25974i64 * i64::from(c.a), i64::from(K))
        + div_round64(14143i64 * i64::from(c.b), i64::from(K));
    let m_ = i64::from(c.L)
        + div_round64(-6918i64 * i64::from(c.a), i64::from(K))
        + div_round64(-4185i64 * i64::from(c.b), i64::from(K));
    let s_ = i64::from(c.L)
        + div_round64(-5864i64 * i64::from(c.a), i64::from(K))
        + div_round64(-84638i64 * i64::from(c.b), i64::from(K));

    // C: const int32_t l = l_*l_*l_ / K2; — int64_t cube (wraps under
    // -fwrapv for extreme inputs) then int64_t -> int32_t truncation.
    let l = (l_.wrapping_mul(l_).wrapping_mul(l_) / K2) as i32;
    let m = (m_.wrapping_mul(m_).wrapping_mul(m_) / K2) as i32;
    let s = (s_.wrapping_mul(s_).wrapping_mul(s_) / K2) as i32;

    // C: ff_linear_int_to_srgb_u8((267169LL*l + -216771LL*m + 15137LL*s + K/2) / K)
    // etc. — int64_t sum, implicit truncation to the int32_t parameter.
    let r_arg = (267169i64 * i64::from(l)
        + -216771i64 * i64::from(m)
        + 15137i64 * i64::from(s)
        + i64::from(K) / 2)
        / i64::from(K);
    let g_arg = (-83127i64 * i64::from(l)
        + 171030i64 * i64::from(m)
        + -22368i64 * i64::from(s)
        + i64::from(K) / 2)
        / i64::from(K);
    let b_arg = (-275i64 * i64::from(l)
        + -46099i64 * i64::from(m)
        + 111909i64 * i64::from(s)
        + i64::from(K) / 2)
        / i64::from(K);
    let r = ff_linear_int_to_srgb_u8(r_arg as i32);
    let g = ff_linear_int_to_srgb_u8(g_arg as i32);
    let b = ff_linear_int_to_srgb_u8(b_arg as i32);

    // C: return r<<16 | g<<8 | b; (uint32_t)
    (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
}

/// `ff_lowbias32()` — lowbias32 hash from
/// <https://nullprogram.com/blog/2018/07/31/>.
///
/// Used by `vf_palettegen` / `vf_paletteuse` to hash colours into their
/// histogram / cache buckets.
pub fn ff_lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}
