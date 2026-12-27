//! AC-3 and E-AC-3 decoder tables.
//!
//! Literal port of `libavcodec/ac3dec_data.c` (FFmpeg release/9.1).
//!
//! The C module keeps four tables in writable static storage and fills them
//! once from `ff_ac3_init_static()` (guarded by `AVOnce`). Rust cannot expose
//! writable statics under `#![forbid(unsafe_code)]`, so those four tables live
//! in [`OnceLock`]s and are handed out through accessor functions that carry
//! the same names as the C variables. The remaining eight tables are
//! compile-time constants, exactly as in C.
//!
//! All integer math is bit-exact: [`symmetric_dequant`] reproduces C's
//! truncating `int` division, and every table value is verified against a
//! gcc-compiled harness of the upstream C file (see
//! `tests/oracle_video_ac3dec_data.rs`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::unreadable_literal
)]

use std::sync::OnceLock;

/// `SYMMETRIC_DEQUANT(code, levels)` / `symmetric_dequant()`:
/// symmetrical dequantization, reference Section 7.3.3 Expansion of Mantissas
/// for Symmetrical Quantization (Tables 7.19 to 7.23).
///
/// C truncating `int` division; Rust `/` on `i32` truncates identically.
#[must_use]
pub const fn symmetric_dequant(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) * (1 << 24)) / levels
}

/**
 * Table used to ungroup 3 values stored in 5 bits.
 * Used by bap=1 mantissas and GAQ.
 * ff_ac3_ungroup_3_in_5_bits_tab[i] = { i/9, (i%9)/3, (i%9)%3 }
 */
pub const FF_AC3_UNGROUP_3_IN_5_BITS_TAB: [[u8; 3]; 32] = [
    [0, 0, 0],
    [0, 0, 1],
    [0, 0, 2],
    [0, 1, 0],
    [0, 1, 1],
    [0, 1, 2],
    [0, 2, 0],
    [0, 2, 1],
    [0, 2, 2],
    [1, 0, 0],
    [1, 0, 1],
    [1, 0, 2],
    [1, 1, 0],
    [1, 1, 1],
    [1, 1, 2],
    [1, 2, 0],
    [1, 2, 1],
    [1, 2, 2],
    [2, 0, 0],
    [2, 0, 1],
    [2, 0, 2],
    [2, 1, 0],
    [2, 1, 1],
    [2, 1, 2],
    [2, 2, 0],
    [2, 2, 1],
    [2, 2, 2],
    [3, 0, 0],
    [3, 0, 1],
    [3, 0, 2],
    [3, 1, 0],
    [3, 1, 1],
];

/**
 * table for ungrouping 3 values in 7 bits.
 * used for exponents and bap=2 mantissas
 *
 * Filled by [`ff_ac3_init_static`] (C: writable `uint8_t [128][3]`).
 */
static FF_AC3_UNGROUP_3_IN_7_BITS_TAB: OnceLock<[[u8; 3]; 128]> = OnceLock::new();

/// Accessor for `ff_ac3_ungroup_3_in_7_bits_tab` (initialises on first use).
#[must_use]
pub fn ff_ac3_ungroup_3_in_7_bits_tab() -> &'static [[u8; 3]; 128] {
    FF_AC3_UNGROUP_3_IN_7_BITS_TAB.get_or_init(|| {
        let mut tab = [[0u8; 3]; 128];
        for i in 0..128 {
            // reference: Section 7.1.3 Exponent Decoding
            tab[i] = [
                (i / 25) as u8,
                ((i % 25) / 5) as u8,
                ((i % 25) % 5) as u8,
            ];
        }
        tab
    })
}

/**
 * Symmetrical Dequantization
 * reference: Section 7.3.3 Expansion of Mantissas for Symmetrical Quantization
 *            Tables 7.19 to 7.23
 *
 * Table 7.21. The extra entry is padding to avoid range checks (zero in C).
 */
pub const FF_AC3_BAP3_MANTISSAS: [i32; 8] = [
    symmetric_dequant(0, 7),
    symmetric_dequant(1, 7),
    symmetric_dequant(2, 7),
    symmetric_dequant(3, 7),
    symmetric_dequant(4, 7),
    symmetric_dequant(5, 7),
    symmetric_dequant(6, 7),
    0,
];

/**
 * Table 7.23. The extra entry is padding to avoid range checks (zero in C).
 */
pub const FF_AC3_BAP5_MANTISSAS: [i32; 16] = [
    symmetric_dequant(0, 15),
    symmetric_dequant(1, 15),
    symmetric_dequant(2, 15),
    symmetric_dequant(3, 15),
    symmetric_dequant(4, 15),
    symmetric_dequant(5, 15),
    symmetric_dequant(6, 15),
    symmetric_dequant(7, 15),
    symmetric_dequant(8, 15),
    symmetric_dequant(9, 15),
    symmetric_dequant(10, 15),
    symmetric_dequant(11, 15),
    symmetric_dequant(12, 15),
    symmetric_dequant(13, 15),
    symmetric_dequant(14, 15),
    0,
];

/// Grouped mantissa tables (C: writable statics filled by `ff_ac3_init_static`).
static FF_AC3_BAP1_MANTISSAS: OnceLock<[[i32; 3]; 32]> = OnceLock::new();
static FF_AC3_BAP2_MANTISSAS: OnceLock<[[i32; 3]; 128]> = OnceLock::new();
static FF_AC3_BAP4_MANTISSAS: OnceLock<[[i32; 2]; 128]> = OnceLock::new();

/// Accessor for `ff_ac3_bap1_mantissas` (initialises on first use).
#[must_use]
pub fn ff_ac3_bap1_mantissas() -> &'static [[i32; 3]; 32] {
    FF_AC3_BAP1_MANTISSAS.get_or_init(|| {
        let mut tab = [[0i32; 3]; 32];
        for i in 0..32 {
            // reference: Section 7.3.5 Ungrouping of Mantissas
            let u = FF_AC3_UNGROUP_3_IN_5_BITS_TAB[i];
            tab[i] = [
                symmetric_dequant(i32::from(u[0]), 3),
                symmetric_dequant(i32::from(u[1]), 3),
                symmetric_dequant(i32::from(u[2]), 3),
            ];
        }
        tab
    })
}

/// Accessor for `ff_ac3_bap2_mantissas` (initialises on first use).
#[must_use]
pub fn ff_ac3_bap2_mantissas() -> &'static [[i32; 3]; 128] {
    FF_AC3_BAP2_MANTISSAS.get_or_init(|| {
        let mut tab = [[0i32; 3]; 128];
        let ungroup = ff_ac3_ungroup_3_in_7_bits_tab();
        for i in 0..128 {
            let u = ungroup[i];
            tab[i] = [
                symmetric_dequant(i32::from(u[0]), 5),
                symmetric_dequant(i32::from(u[1]), 5),
                symmetric_dequant(i32::from(u[2]), 5),
            ];
        }
        tab
    })
}

/// Accessor for `ff_ac3_bap4_mantissas` (initialises on first use).
#[must_use]
pub fn ff_ac3_bap4_mantissas() -> &'static [[i32; 2]; 128] {
    FF_AC3_BAP4_MANTISSAS.get_or_init(|| {
        let mut tab = [[0i32; 2]; 128];
        for i in 0..128 {
            tab[i] = [
                symmetric_dequant((i / 11) as i32, 11),
                symmetric_dequant((i % 11) as i32, 11),
            ];
        }
        tab
    })
}

/// `ff_ac3_init_static()`: initialise the runtime tables (idempotent,
/// thread-safe; C guards the same with `AVOnce`).
pub fn ff_ac3_init_static() {
    let _ = ff_ac3_ungroup_3_in_7_bits_tab();
    let _ = ff_ac3_bap1_mantissas();
    let _ = ff_ac3_bap2_mantissas();
    let _ = ff_ac3_bap4_mantissas();
}

/**
 * Quantization table: levels for symmetric. bits for asymmetric.
 * reference: Table 7.18 Mapping of bap to Quantizer
 */
pub const FF_AC3_QUANTIZATION_TAB: [u8; 16] = [
    0, 3, 5, 7, 11, 15, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16,
];

/**
 * Table for default stereo downmixing coefficients
 * reference: Section 7.8.2 Downmixing Into Two Channels
 *
 * The entries are indices into the AC-3 gain-level table (see
 * `libavcodec/ac3tab.c`), not linear coefficients themselves.
 */
pub const FF_AC3_DEFAULT_COEFFS: [[[u8; 2]; 5]; 8] = [
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[4, 4], [0, 0], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [6, 6], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [8, 8], [0, 0]],
    [[2, 7], [7, 2], [6, 7], [7, 6], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [6, 7], [7, 6]],
];

pub const FF_EAC3_HEBAP_TAB: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12,
    13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18,
    18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/** Table E2.15 Default Spectral Extension Banding Structure */
pub const FF_EAC3_DEFAULT_SPX_BAND_STRUCT: [u8; 17] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
];

/** Adjustments in dB gain (LFE, +10 to -21 dB) */
pub const FF_EAC3_GAIN_LEVELS_LFE: [f32; 32] = [
    3.162275, 2.818382, 2.511886, 2.238719, 1.995261, 1.778278, 1.584893, 1.412536, 1.258924,
    1.122018, 1.000000, 0.891251, 0.794328, 0.707946, 0.630957, 0.562341, 0.501187, 0.446683,
    0.398107, 0.354813, 0.316227, 0.281838, 0.251188, 0.223872, 0.199526, 0.177828, 0.158489,
    0.141253, 0.125892, 0.112201, 0.100000, 0.089125,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_dequant_spot_checks() {
        assert_eq!(symmetric_dequant(0, 3), -5_592_405);
        assert_eq!(symmetric_dequant(1, 3), 0);
        assert_eq!(symmetric_dequant(2, 3), 5_592_405);
        assert_eq!(symmetric_dequant(3, 7), 0);
        assert_eq!(symmetric_dequant(6, 7), 7_190_235);
        assert_eq!(symmetric_dequant(14, 15), 7_829_367);
    }

    #[test]
    fn table_lengths() {
        assert_eq!(FF_AC3_UNGROUP_3_IN_5_BITS_TAB.len(), 32);
        assert_eq!(FF_AC3_BAP3_MANTISSAS.len(), 8);
        assert_eq!(FF_AC3_BAP5_MANTISSAS.len(), 16);
        assert_eq!(FF_AC3_QUANTIZATION_TAB.len(), 16);
        assert_eq!(FF_AC3_DEFAULT_COEFFS.len(), 8);
        assert_eq!(FF_EAC3_HEBAP_TAB.len(), 64);
        assert_eq!(FF_EAC3_DEFAULT_SPX_BAND_STRUCT.len(), 17);
        assert_eq!(FF_EAC3_GAIN_LEVELS_LFE.len(), 32);
    }

    #[test]
    fn runtime_tables_are_consistent() {
        ff_ac3_init_static();
        let u7 = ff_ac3_ungroup_3_in_7_bits_tab();
        assert_eq!(u7[0], [0, 0, 0]);
        assert_eq!(u7[127], [5, 0, 2]);
        assert_eq!(ff_ac3_bap1_mantissas()[0], [symmetric_dequant(0, 3); 3]);
        assert_eq!(ff_ac3_bap2_mantissas()[0], [symmetric_dequant(0, 5); 3]);
        assert_eq!(ff_ac3_bap4_mantissas()[0], [symmetric_dequant(0, 11); 2]);
    }
}
