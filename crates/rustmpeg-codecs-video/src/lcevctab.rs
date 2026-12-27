//! LCEVC lookup tables — literal port of `libavcodec/lcevctab.c`
//! (FFmpeg release/9.1) plus the constants its headers define.
//!
//! # Source files
//!
//! * `libavcodec/lcevctab.c` — the two `const` tables (the whole file;
//!   there are no functions to port).
//! * `libavcodec/lcevctab.h` — `struct FFLCEVCDim { uint16_t width;
//!   uint16_t height; }` and the `EXTERN` table declarations.
//! * `libavcodec/lcevc.h` — the `LCEVC_BASE_DEPTH_TYPE_*`,
//!   `LCEVC_ENHANCEMENT_DEPTH_TYPE_*` and `LCEVC_CHROMA_SAMPLING_TYPE_*`
//!   enums used as the tables' designators / indices.
//! * `libavutil/pixfmt.h` — the `AVPixelFormat` values the depth table
//!   stores (native-endian aliases, see below).
//!
//! # Ported items
//!
//! * [`FFLcevcDim`] — `struct FFLCEVCDim` (identical 4-byte layout: two
//!   `uint16_t`, no padding).
//! * [`FF_LCEVC_RESOLUTION_TYPE`] — `ff_lcevc_resolution_type[63]`.
//! * [`FF_LCEVC_DEPTH_TYPE`] — `ff_lcevc_depth_type[4][4]`, indexed
//!   `[bit_depth][chroma_format_idc]`.
//! * [`LCEVC_BASE_DEPTH_TYPE_8`] .. [`LCEVC_BASE_DEPTH_TYPE_14`],
//!   [`LCEVC_ENHANCEMENT_DEPTH_TYPE_8`] .. [`LCEVC_ENHANCEMENT_DEPTH_TYPE_14`]
//!   and [`LCEVC_CHROMA_SAMPLING_TYPE_400`] ..
//!   [`LCEVC_CHROMA_SAMPLING_TYPE_444`] — the `lcevc.h` enums that index
//!   the tables (the C consumers are `lcevc_parser.c`'s `parse_nal_unit`
//!   and `lcevcdec.c`'s `ff_lcevc_parse_frame`).
//!
//! # Representation notes
//!
//! * The C `const` arrays become Rust `const` arrays: same values, same
//!   order, compile-time initialised, immutable.
//! * `enum AVPixelFormat` is a C `int` enum; the crate models pixel formats
//!   as `i32` everywhere (`rustmpeg_util::pixfmt`), so the depth table is
//!   `[[i32; 4]; 4]`.
//! * The C depth table uses the native-endian aliases (`AV_PIX_FMT_GRAY10`,
//!   `AV_PIX_FMT_YUV420P10`, ...). `AV_PIX_FMT_NE(be, le)` in `pixfmt.h`
//!   resolves to the `*LE` enumerator on this little-endian host, so the
//!   table stores `AV_PIX_FMT_GRAY10LE` (168), `AV_PIX_FMT_YUV420P10LE`
//!   (62), ... exactly like a C build on this platform.
//!
//! # Traps
//!
//! * **Only 51 of the 63 resolution entries are initialised in C.** The
//!   initializer stops at `{ 7680, 4800 }` (index 50); indices 51..=62 are
//!   zero-initialised `{0, 0}` by C's aggregate rules. `resolution_type == 0`
//!   is *also* `{0, 0}` — the C parser (`lcevc_parser.c`) and decoder
//!   (`lcevcdec.c`) therefore write width = height = 0 for both.
//! * **`resolution_type < 63` is the custom-dimension sentinel.** The C
//!   consumers only read the table when `resolution_type < 63`; 63 means
//!   "custom" and the width/height come from the bitstream instead. The
//!   table itself has no entry 63.
//! * **The C designators are enum *values*, not indices.**
//!   `[LCEVC_BASE_DEPTH_TYPE_8]` in the initializer is index 0
//!   (`LCEVC_BASE_DEPTH_TYPE_8 == 0`), `[LCEVC_BASE_DEPTH_TYPE_10]` is
//!   index 1, and so on — the numbers 8/10/12/14 are the bit depths, not
//!   the array indices.
//! * **Out-of-range indices are UB in C, a panic in Rust.** The C tables
//!   are plain arrays with no bounds checks; the depth/chroma indices are
//!   2-bit bitstream fields (always 0..=3) and the resolution index is
//!   guarded by the `< 63` check. Rust indexing panics instead — callers
//!   must keep the same guards.
//! * **No `unsafe` is needed.** The crate forbids `unsafe_code` and the C
//!   file has no functions, pointers or alignment tricks; the memory image
//!   of `struct FFLCEVCDim` is two `u16` with no padding on every ABI.
//!
//! # Documented limits
//!
//! * The port is data-only: there is nothing to compute, so there are no
//!   integer-overflow or rounding concerns. The oracle tests pin the exact
//!   bytes (`tests/oracle_video_lcevctab.rs`).
//! * Pixel formats are exposed as the stable `i32` enum values, not a Rust
//!   enum type (crate-wide convention, see `rustmpeg_util::pixfmt`).
//! * `av_assert*`-style invariants from the C consumers (e.g. that
//!   `chroma_format_idc <= 3`) are not modelled; the tables are just data.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate
)]

use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUV444P10LE,
};

/// `LCEVC_BASE_DEPTH_TYPE_8` (`libavcodec/lcevc.h`, Table 23): 8-bit base.
pub const LCEVC_BASE_DEPTH_TYPE_8: i32 = 0;
/// `LCEVC_BASE_DEPTH_TYPE_10`: 10-bit base.
pub const LCEVC_BASE_DEPTH_TYPE_10: i32 = 1;
/// `LCEVC_BASE_DEPTH_TYPE_12`: 12-bit base.
pub const LCEVC_BASE_DEPTH_TYPE_12: i32 = 2;
/// `LCEVC_BASE_DEPTH_TYPE_14`: 14-bit base.
pub const LCEVC_BASE_DEPTH_TYPE_14: i32 = 3;

/// `LCEVC_ENHANCEMENT_DEPTH_TYPE_8` (`libavcodec/lcevc.h`, Table 24).
pub const LCEVC_ENHANCEMENT_DEPTH_TYPE_8: i32 = 0;
/// `LCEVC_ENHANCEMENT_DEPTH_TYPE_10`.
pub const LCEVC_ENHANCEMENT_DEPTH_TYPE_10: i32 = 1;
/// `LCEVC_ENHANCEMENT_DEPTH_TYPE_12`.
pub const LCEVC_ENHANCEMENT_DEPTH_TYPE_12: i32 = 2;
/// `LCEVC_ENHANCEMENT_DEPTH_TYPE_14`.
pub const LCEVC_ENHANCEMENT_DEPTH_TYPE_14: i32 = 3;

/// `LCEVC_CHROMA_SAMPLING_TYPE_400` (`libavcodec/lcevc.h`, Table 21).
pub const LCEVC_CHROMA_SAMPLING_TYPE_400: i32 = 0;
/// `LCEVC_CHROMA_SAMPLING_TYPE_420`.
pub const LCEVC_CHROMA_SAMPLING_TYPE_420: i32 = 1;
/// `LCEVC_CHROMA_SAMPLING_TYPE_422`.
pub const LCEVC_CHROMA_SAMPLING_TYPE_422: i32 = 2;
/// `LCEVC_CHROMA_SAMPLING_TYPE_444`.
pub const LCEVC_CHROMA_SAMPLING_TYPE_444: i32 = 3;

// AVPixelFormat values not re-exported by `rustmpeg_util::pixfmt` (the numbers
// are the stable FFmpeg enum values; the C `AV_PIX_FMT_*` native aliases are
// little-endian on this platform, like `lcevc_parser.rs`).
const AV_PIX_FMT_GRAY10: i32 = 168; // AV_PIX_FMT_GRAY10LE
const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE
const AV_PIX_FMT_GRAY14: i32 = 181; // AV_PIX_FMT_GRAY14LE
const AV_PIX_FMT_YUV420P12: i32 = 123; // AV_PIX_FMT_YUV420P12LE
const AV_PIX_FMT_YUV422P12: i32 = 127; // AV_PIX_FMT_YUV422P12LE
const AV_PIX_FMT_YUV444P12: i32 = 131; // AV_PIX_FMT_YUV444P12LE
const AV_PIX_FMT_YUV420P14: i32 = 125; // AV_PIX_FMT_YUV420P14LE
const AV_PIX_FMT_YUV422P14: i32 = 129; // AV_PIX_FMT_YUV422P14LE
const AV_PIX_FMT_YUV444P14: i32 = 133; // AV_PIX_FMT_YUV444P14LE

/// `struct FFLCEVCDim` (`libavcodec/lcevctab.h`): one entry of the
/// resolution table. Identical layout to the C struct (two `uint16_t`,
/// 4 bytes, no padding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FFLcevcDim {
    /// `width`.
    pub width: u16,
    /// `height`.
    pub height: u16,
}

impl FFLcevcDim {
    /// The zero entry (`{ 0, 0 }`).
    pub const ZERO: Self = Self {
        width: 0,
        height: 0,
    };
}

/// `ff_lcevc_resolution_type` (`libavcodec/lcevctab.c`), 63 entries.
///
/// The C initializer only fills indices 0..=50; the remaining 12 entries are
/// zero-initialised `{0, 0}` (reproduced here as [`FFLcevcDim::ZERO`]).
/// Index 0 is `{0, 0}` as well; 63 is the custom-dimension sentinel and has
/// no entry.
pub const FF_LCEVC_RESOLUTION_TYPE: [FFLcevcDim; 63] = [
    FFLcevcDim::ZERO,
    FFLcevcDim {
        width: 360,
        height: 200,
    },
    FFLcevcDim {
        width: 400,
        height: 240,
    },
    FFLcevcDim {
        width: 480,
        height: 320,
    },
    FFLcevcDim {
        width: 640,
        height: 360,
    },
    FFLcevcDim {
        width: 640,
        height: 480,
    },
    FFLcevcDim {
        width: 768,
        height: 480,
    },
    FFLcevcDim {
        width: 800,
        height: 600,
    },
    FFLcevcDim {
        width: 852,
        height: 480,
    },
    FFLcevcDim {
        width: 854,
        height: 480,
    },
    FFLcevcDim {
        width: 856,
        height: 480,
    },
    FFLcevcDim {
        width: 960,
        height: 540,
    },
    FFLcevcDim {
        width: 960,
        height: 640,
    },
    FFLcevcDim {
        width: 1024,
        height: 576,
    },
    FFLcevcDim {
        width: 1024,
        height: 600,
    },
    FFLcevcDim {
        width: 1024,
        height: 768,
    },
    FFLcevcDim {
        width: 1152,
        height: 864,
    },
    FFLcevcDim {
        width: 1280,
        height: 720,
    },
    FFLcevcDim {
        width: 1280,
        height: 800,
    },
    FFLcevcDim {
        width: 1280,
        height: 1024,
    },
    FFLcevcDim {
        width: 1360,
        height: 768,
    },
    FFLcevcDim {
        width: 1366,
        height: 768,
    },
    FFLcevcDim {
        width: 1400,
        height: 1050,
    },
    FFLcevcDim {
        width: 1440,
        height: 900,
    },
    FFLcevcDim {
        width: 1600,
        height: 1200,
    },
    FFLcevcDim {
        width: 1680,
        height: 1050,
    },
    FFLcevcDim {
        width: 1920,
        height: 1080,
    },
    FFLcevcDim {
        width: 1920,
        height: 1200,
    },
    FFLcevcDim {
        width: 2048,
        height: 1080,
    },
    FFLcevcDim {
        width: 2048,
        height: 1152,
    },
    FFLcevcDim {
        width: 2048,
        height: 1536,
    },
    FFLcevcDim {
        width: 2160,
        height: 1440,
    },
    FFLcevcDim {
        width: 2560,
        height: 1440,
    },
    FFLcevcDim {
        width: 2560,
        height: 1600,
    },
    FFLcevcDim {
        width: 2560,
        height: 2048,
    },
    FFLcevcDim {
        width: 3200,
        height: 1800,
    },
    FFLcevcDim {
        width: 3200,
        height: 2048,
    },
    FFLcevcDim {
        width: 3200,
        height: 2400,
    },
    FFLcevcDim {
        width: 3440,
        height: 1440,
    },
    FFLcevcDim {
        width: 3840,
        height: 1600,
    },
    FFLcevcDim {
        width: 3840,
        height: 2160,
    },
    FFLcevcDim {
        width: 3840,
        height: 2400,
    },
    FFLcevcDim {
        width: 4096,
        height: 2160,
    },
    FFLcevcDim {
        width: 4096,
        height: 3072,
    },
    FFLcevcDim {
        width: 5120,
        height: 2880,
    },
    FFLcevcDim {
        width: 5120,
        height: 3200,
    },
    FFLcevcDim {
        width: 5120,
        height: 4096,
    },
    FFLcevcDim {
        width: 6400,
        height: 4096,
    },
    FFLcevcDim {
        width: 6400,
        height: 4800,
    },
    FFLcevcDim {
        width: 7680,
        height: 4320,
    },
    FFLcevcDim {
        width: 7680,
        height: 4800,
    },
    // The C initializer stops here; indices 51..=62 are {0, 0}.
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
    FFLcevcDim::ZERO,
];

/// `ff_lcevc_depth_type` (`libavcodec/lcevctab.c`), `[bit_depth][chroma_format_idc]`.
///
/// Native-endian pixel formats: on this little-endian host the C
/// `AV_PIX_FMT_YUV420P10` / `AV_PIX_FMT_GRAY10` / ... aliases resolve to the
/// `*LE` enum values (the 10-bit ones are imported from
/// `rustmpeg_util::pixfmt`, the rest are the stable enum numbers above).
pub const FF_LCEVC_DEPTH_TYPE: [[i32; 4]; 4] = [
    // LCEVC_BASE_DEPTH_TYPE_8
    [
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV444P,
    ],
    // LCEVC_BASE_DEPTH_TYPE_10
    [
        AV_PIX_FMT_GRAY10,
        AV_PIX_FMT_YUV420P10LE,
        AV_PIX_FMT_YUV422P10LE,
        AV_PIX_FMT_YUV444P10LE,
    ],
    // LCEVC_BASE_DEPTH_TYPE_12
    [
        AV_PIX_FMT_GRAY12,
        AV_PIX_FMT_YUV420P12,
        AV_PIX_FMT_YUV422P12,
        AV_PIX_FMT_YUV444P12,
    ],
    // LCEVC_BASE_DEPTH_TYPE_14
    [
        AV_PIX_FMT_GRAY14,
        AV_PIX_FMT_YUV420P14,
        AV_PIX_FMT_YUV422P14,
        AV_PIX_FMT_YUV444P14,
    ],
];

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact memory image of the C `ff_lcevc_resolution_type[63]`
    /// (63 x `struct FFLCEVCDim { uint16_t width; uint16_t height; }`,
    /// 4 bytes each, little-endian), generated by an independent script
    /// that parses the release/9.1 C source.
    const C_RESOLUTION_MEMORY_IMAGE_HEX: &str = "000000006801c8009001f000e0014001800268018002e0010003e001200358025403e0015603e0015803e001c0031c02c0038002000440020004580200040003800460030005d0020005200300050004500500035605000378051a04a00584034006b00490061a04800738048007b0040008380400088004000800067008a005000aa005000a4006000a0008800c0807800c0008800c6009700da005000f4006000f7008000f6009001070080010000c0014400b0014800c00140010001900100019c012001ee010001ec012000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

    /// The exact memory image of the C `ff_lcevc_depth_type[4][4]`
    /// (16 x `enum AVPixelFormat` = 4 bytes each, little-endian).
    const C_DEPTH_MEMORY_IMAGE_HEX: &str = "08000000000000000400000005000000a80000003e0000004000000044000000a60000007b0000007f00000083000000b50000007d0000008100000085000000";

    fn hex_bytes(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len() / 2);
        let mut i = 0;
        while i + 1 < b.len() {
            let hi = (b[i] as char).to_digit(16).unwrap() as u8;
            let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        out
    }

    /// The Rust resolution table must be byte-identical to the C array's
    /// memory image (the oracle for every entry, not just spot checks).
    #[test]
    fn resolution_table_memory_image() {
        let mut img = Vec::with_capacity(63 * 4);
        for d in &FF_LCEVC_RESOLUTION_TYPE {
            img.extend_from_slice(&d.width.to_le_bytes());
            img.extend_from_slice(&d.height.to_le_bytes());
        }
        assert_eq!(img.len(), 63 * 4);
        assert_eq!(img, hex_bytes(C_RESOLUTION_MEMORY_IMAGE_HEX));
    }

    /// The Rust depth table must be byte-identical to the C array's memory
    /// image (including the native-endian `*LE` pixel format values).
    #[test]
    fn depth_table_memory_image() {
        let mut img = Vec::with_capacity(16 * 4);
        for row in &FF_LCEVC_DEPTH_TYPE {
            for &v in row {
                img.extend_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(img.len(), 16 * 4);
        assert_eq!(img, hex_bytes(C_DEPTH_MEMORY_IMAGE_HEX));
    }

    /// Structural spot checks: length, the two zero regions and known
    /// entries.
    #[test]
    fn resolution_table_entries() {
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE.len(), 63);
        assert_eq!(FF_LCEVC_RESOLUTION_TYPE[0], FFLcevcDim::ZERO);
        assert_eq!(
            FF_LCEVC_RESOLUTION_TYPE[1],
            FFLcevcDim {
                width: 360,
                height: 200
            }
        );
        assert_eq!(
            FF_LCEVC_RESOLUTION_TYPE[26],
            FFLcevcDim {
                width: 1920,
                height: 1080
            }
        );
        assert_eq!(
            FF_LCEVC_RESOLUTION_TYPE[29],
            FFLcevcDim {
                width: 2048,
                height: 1152
            }
        );
        assert_eq!(
            FF_LCEVC_RESOLUTION_TYPE[50],
            FFLcevcDim {
                width: 7680,
                height: 4800
            }
        );
        for (i, d) in FF_LCEVC_RESOLUTION_TYPE.iter().enumerate().skip(51) {
            assert_eq!(*d, FFLcevcDim::ZERO, "index {i}");
        }
    }

    /// Every (bit_depth, chroma_format_idc) combination, with the C enum
    /// values as comments.
    #[test]
    fn depth_table_entries() {
        assert_eq!(FF_LCEVC_DEPTH_TYPE[0], [8, 0, 4, 5], "8-bit row");
        assert_eq!(FF_LCEVC_DEPTH_TYPE[1], [168, 62, 64, 68], "10-bit row");
        assert_eq!(FF_LCEVC_DEPTH_TYPE[2], [166, 123, 127, 131], "12-bit row");
        assert_eq!(FF_LCEVC_DEPTH_TYPE[3], [181, 125, 129, 133], "14-bit row");
    }

    /// The `lcevc.h` enums index the depth table rows / columns.
    #[test]
    fn lcevc_h_constants_index_tables() {
        assert_eq!(LCEVC_BASE_DEPTH_TYPE_8, 0);
        assert_eq!(LCEVC_BASE_DEPTH_TYPE_10, 1);
        assert_eq!(LCEVC_BASE_DEPTH_TYPE_12, 2);
        assert_eq!(LCEVC_BASE_DEPTH_TYPE_14, 3);
        assert_eq!(LCEVC_ENHANCEMENT_DEPTH_TYPE_8, 0);
        assert_eq!(LCEVC_ENHANCEMENT_DEPTH_TYPE_10, 1);
        assert_eq!(LCEVC_ENHANCEMENT_DEPTH_TYPE_12, 2);
        assert_eq!(LCEVC_ENHANCEMENT_DEPTH_TYPE_14, 3);
        assert_eq!(LCEVC_CHROMA_SAMPLING_TYPE_400, 0);
        assert_eq!(LCEVC_CHROMA_SAMPLING_TYPE_420, 1);
        assert_eq!(LCEVC_CHROMA_SAMPLING_TYPE_422, 2);
        assert_eq!(LCEVC_CHROMA_SAMPLING_TYPE_444, 3);
        // ff_lcevc_parse_frame's two lookups (lcevcdec.c):
        //   ff_lcevc_depth_type[enhancement_depth_type][chroma_sampling_type]
        //   ff_lcevc_depth_type[base_depth_type][chroma_sampling_type]
        assert_eq!(
            FF_LCEVC_DEPTH_TYPE[LCEVC_ENHANCEMENT_DEPTH_TYPE_10 as usize]
                [LCEVC_CHROMA_SAMPLING_TYPE_420 as usize],
            62
        );
        assert_eq!(
            FF_LCEVC_DEPTH_TYPE[LCEVC_BASE_DEPTH_TYPE_14 as usize]
                [LCEVC_CHROMA_SAMPLING_TYPE_444 as usize],
            133
        );
    }
}
