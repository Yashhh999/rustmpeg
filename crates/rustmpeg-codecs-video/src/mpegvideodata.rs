//! `libavcodec/mpegvideodata.c` (`FFmpeg` release/9.1) port: the MPEG-1/2
//! video data tables shared by the codec cores.
//!
//! The C file consists of nothing but five `const uint8_t` arrays (no
//! functions), so the port is the same tables, entry for entry, under the
//! exact C symbol names. Consumers:
//!
//! - `ff_default_chroma_qscale_table` / `ff_mpeg2_non_linear_qscale`: chroma
//!   quantiser scaling (`mpeg12enc.c`, `mpeg12dec.c`, `mpegvideo.c`).
//! - `ff_mpeg12_dc_scale_table`: intra DC coefficient scaling, indexed by the
//!   `dc_scale` derived from `picture_structure` (`mpeg12dec.c`,
//!   `mpeg12enc.c`).
//! - `ff_alternate_horizontal_scan` / `ff_alternate_vertical_scan`: the
//!   alternate MPEG-2 scan orders (`mpeg12dec.c`, `mpeg12enc.c`,
//!   `mpegvideo.c`).
//!
//! Oracle: the fixtures in `tests/oracle_video_mpegvideodata.rs` were hex-dumped
//! from the pinned release/9.1 C file compiled verbatim with gcc (it includes
//! only `<stdint.h>`), and every table was additionally located byte for byte
//! inside the shipped ffmpeg 9.1 binary.

/// `ff_default_chroma_qscale_table[32]` (mpegvideodata.c): identity chroma
/// qscale table, `table[i] == i`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_default_chroma_qscale_table: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// `ff_mpeg2_non_linear_qscale[32]` (mpegvideodata.c): MPEG-2 non-linear
/// quantiser scale, used when `q_scale_type == 1`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_mpeg2_non_linear_qscale: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];

/// `ff_mpeg12_dc_scale_table[4][32]` (mpegvideodata.c): intra DC coefficient
/// scale, indexed by `dc_scale` (0..=3); row `k` is the constant `8 >> k`.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_mpeg12_dc_scale_table: [[u8; 32]; 4] = [
    [
        8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        8, 8,
    ],
    [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4,
    ],
    [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        2, 2,
    ],
    [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1,
    ],
];

/// `ff_alternate_horizontal_scan[64]` (mpegvideodata.c): alternate MPEG-2
/// horizontal scan order.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_alternate_horizontal_scan: [u8; 64] = [
    0, 1, 2, 3, 8, 9, 16, 17, 10, 11, 4, 5, 6, 7, 15, 14, 13, 12, 19, 18, 24, 25, 32, 33, 26, 27,
    20, 21, 22, 23, 28, 29, 30, 31, 34, 35, 40, 41, 48, 49, 42, 43, 36, 37, 38, 39, 44, 45, 46, 47,
    50, 51, 56, 57, 58, 59, 52, 53, 54, 55, 60, 61, 62, 63,
];

/// `ff_alternate_vertical_scan[64]` (mpegvideodata.c): alternate MPEG-2
/// vertical scan order.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_alternate_vertical_scan: [u8; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_invariants() {
        // ff_default_chroma_qscale_table is the identity.
        for (i, &v) in ff_default_chroma_qscale_table.iter().enumerate() {
            assert_eq!(v, u8::try_from(i).unwrap(), "default chroma qscale[{i}]");
        }

        // ff_mpeg2_non_linear_qscale starts 0..=7 and is strictly increasing.
        for (i, &v) in ff_mpeg2_non_linear_qscale.iter().enumerate().take(8) {
            assert_eq!(v, u8::try_from(i).unwrap());
        }
        for w in ff_mpeg2_non_linear_qscale.windows(2) {
            assert!(w[1] > w[0], "non-linear qscale monotone");
        }

        // ff_mpeg12_dc_scale_table row k is the constant 8 >> k.
        for (k, row) in ff_mpeg12_dc_scale_table.iter().enumerate() {
            for (i, &v) in row.iter().enumerate() {
                assert_eq!(v, 8u8 >> k, "dc scale row {k} entry {i}");
            }
        }

        // Both alternate scans are permutations of 0..=63.
        for scan in [
            &ff_alternate_horizontal_scan[..],
            &ff_alternate_vertical_scan[..],
        ] {
            let mut seen = [false; 64];
            for &v in scan {
                assert!((v as usize) < 64, "scan value {v} out of range");
                seen[v as usize] = true;
            }
            assert!(seen.iter().all(|&s| s), "scan is a permutation of 0..=63");
        }
    }
}
