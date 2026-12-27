//! `libavcodec/wmv2data.c` (`FFmpeg` release/9.1) port: the two coefficient
//! scan tables shared by the WMV2 and VC-1 interlaced / ABT decode paths.
//!
//! The C file consists of nothing but two `const uint8_t[64]` arrays (no
//! functions), so the port is the same tables, entry for entry, under the
//! exact C symbol names. Consumers:
//!
//! - `ff_wmv2_scantableA` / `ff_wmv2_scantableB`: the 8x4 (8 wide, 4 tall)
//!   and 4x8 (4 wide, 8 tall) coefficient scan orders of an 8x8 block.
//!   `wmv2dec.c` (`wmv2_decode_inter_block`) selects table A for ABT
//!   `abt_type == 1` and table B for `abt_type == 2`, passing the chosen
//!   table as the `scantable` argument of `ff_msmpeg4_decode_block` (which
//!   scatters coefficients with `block[scan_table[i]] = level`);
//!   `vc1.c` (`ff_vc1_decode_sequence_header`) installs them as
//!   `s->zz_8x4` / `s->zz_4x8` for the non-advanced (simple/main) VC-1
//!   profiles.
//!
//! C trap: each array is *declared* with 64 elements but only the first 32
//! are explicitly initialized. The remaining 32 entries are zero-filled by
//! C's aggregate-initialization rules, and consumers index the arrays as
//! full `[u8; 64]` (the decode loop above walks `scan_table[i]` with `i`
//! up to 63, and the VC-1 `zz_8x4` / `zz_4x8` pointers are typed
//! `const uint8_t *`). The zero tail is therefore part of the layout and
//! is reproduced here entry for entry.
//!
//! Oracle: the fixtures in `tests/oracle_video_wmv2data.rs` were hex-dumped
//! from the pinned release/9.1 C file compiled verbatim with gcc (it
//! includes only `<stdint.h>`, so it builds standalone), and every table
//! was additionally located byte for byte inside the shipped ffmpeg 9.1
//! binary (`ffmpeg-9.1-full_build`, Gyan: `ff_wmv2_scantableB` at
//! 0x08f2c540 and `ff_wmv2_scantableA` at 0x08f2c580, each followed by 32
//! zero bytes).

/// `ff_wmv2_scantableA[64]` (wmv2data.c): 8x4 coefficient scan order (top
/// half of an 8x8 block), used by the WMV2 ABT path and the VC-1
/// simple/main profiles. The first 32 entries are a permutation of 0..=31;
/// entries 32..=63 are the implicit C zero-fill.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_wmv2_scantableA: [u8; 64] = [
    0x00, 0x01, 0x02, 0x08, 0x03, 0x09, 0x0A, 0x10,
    0x04, 0x0B, 0x11, 0x18, 0x12, 0x0C, 0x05, 0x13,
    0x19, 0x0D, 0x14, 0x1A, 0x1B, 0x06, 0x15, 0x1C,
    0x0E, 0x16, 0x1D, 0x07, 0x1E, 0x0F, 0x17, 0x1F,
    // The C source declares [64] but explicitly initializes only the first
    // 32 entries; C aggregate initialization zero-fills the tail.
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `ff_wmv2_scantableB[64]` (wmv2data.c): 4x8 coefficient scan order (left
/// half of an 8x8 block), used by the WMV2 ABT path and the VC-1
/// simple/main profiles. The first 32 entries are a permutation of
/// `{row * 8 + col : row < 8, col < 4}`; entries 32..=63 are the implicit
/// C zero-fill.
#[allow(non_upper_case_globals)] // keep the exact C symbol name
pub const ff_wmv2_scantableB: [u8; 64] = [
    0x00, 0x08, 0x01, 0x10, 0x09, 0x18, 0x11, 0x02,
    0x20, 0x0A, 0x19, 0x28, 0x12, 0x30, 0x21, 0x1A,
    0x38, 0x29, 0x22, 0x03, 0x31, 0x39, 0x0B, 0x2A,
    0x13, 0x32, 0x1B, 0x3A, 0x23, 0x2B, 0x33, 0x3B,
    // The C source declares [64] but explicitly initializes only the first
    // 32 entries; C aggregate initialization zero-fills the tail.
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

#[cfg(test)]
mod tests {
    use super::*;

    const FF_WMV2_SCANTABLE_A_HEX: &str = concat!(
        "0001020803090a10040b1118120c0513190d141a1b06151c0e161d071e0f171f",
        "0000000000000000000000000000000000000000000000000000000000000000",
    );
    const FF_WMV2_SCANTABLE_B_HEX: &str = concat!(
        "0008011009181102200a19281230211a3829220331390b2a13321b3a232b333b",
        "0000000000000000000000000000000000000000000000000000000000000000",
    );

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s = s.trim();
        assert_eq!(s.len() % 2, 0, "odd hex string length");
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex digit"))
            .collect()
    }

    #[test]
    fn tables_match_c_source_hex() {
        let want = hex_bytes(FF_WMV2_SCANTABLE_A_HEX);
        assert_eq!(want.len(), 64);
        assert_eq!(&ff_wmv2_scantableA[..], &want[..]);

        let want = hex_bytes(FF_WMV2_SCANTABLE_B_HEX);
        assert_eq!(want.len(), 64);
        assert_eq!(&ff_wmv2_scantableB[..], &want[..]);
    }

    #[test]
    fn c_aggregate_initialization_zero_tail() {
        // Both C arrays are declared [64] with only 32 explicit initializers.
        assert_eq!(ff_wmv2_scantableA.len(), 64);
        assert_eq!(ff_wmv2_scantableB.len(), 64);
        assert!(
            ff_wmv2_scantableA[32..].iter().all(|&v| v == 0),
            "table A tail must be the C zero-fill"
        );
        assert!(
            ff_wmv2_scantableB[32..].iter().all(|&v| v == 0),
            "table B tail must be the C zero-fill"
        );
    }

    #[test]
    fn scan_table_structure() {
        // Table A: 8x4 scan of the top half of an 8x8 block -> a
        // permutation of 0..=31, DC coefficient (position 0) first.
        let mut seen = [false; 32];
        for &v in &ff_wmv2_scantableA[..32] {
            assert!(v < 32, "table A value {v} out of range");
            let vi = usize::from(v);
            assert!(!seen[vi], "table A value {v} duplicated");
            seen[vi] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "table A must be a permutation of 0..=31"
        );
        assert_eq!(ff_wmv2_scantableA[0], 0, "table A DC first");

        // Table B: 4x8 scan of the left half of an 8x8 block -> exactly the
        // set {row * 8 + col : row < 8, col < 4}, each position once, DC
        // coefficient (position 0) first.
        let mut seen = [false; 64];
        for &v in &ff_wmv2_scantableB[..32] {
            let v = usize::from(v);
            assert!(v < 64, "table B value {v} out of range");
            assert!(!seen[v], "table B value {v} duplicated");
            seen[v] = true;
            assert!(
                v % 8 < 4,
                "table B value {v} outside the 4x8 left half"
            );
        }
        for row in 0..8 {
            for col in 0..4 {
                assert!(seen[row * 8 + col], "table B missing {row}x{col}");
            }
        }
        assert_eq!(ff_wmv2_scantableB[0], 0, "table B DC first");
    }

    #[test]
    fn matches_pre_existing_copies() {
        // msmpeg4_tables.rs (included as crate::msmpeg4::tables) carries the
        // UPPER_CASE copies used by the WMV2 decoder's ABT path; they must
        // agree entry for entry with this canonical wmv2data.c port.
        assert_eq!(
            crate::msmpeg4::tables::WMV2_SCANTABLE_A,
            ff_wmv2_scantableA
        );
        assert_eq!(
            crate::msmpeg4::tables::WMV2_SCANTABLE_B,
            ff_wmv2_scantableB
        );
    }
}
