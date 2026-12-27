//! HQ/HQA common data - literal port of `libavcodec/hq_common.c` and
//! `libavcodec/hq_common.h` (`FFmpeg` release/9.1).
//!
//! The C file contains no functions, only the static decode table
//! `ff_hq_cbp_vlc` that the Canopus HQ/HQA decoder uses to read the coded
//! block pattern (CBP). `hq_common.h` fixes the table root at
//! [`HQ_CBP_VLC_BITS`] (5) bits, so the flat table has `1 << 5 == 32`
//! entries indexed by the next 5 bits of the stream (MSB first): the caller
//! peeks 5 bits, looks up `ff_hq_cbp_vlc[peek]`, returns `.sym` and skips
//! `.len` bits.
//!
//! # Table format
//!
//! Each entry is a [`VLCElem`], the `{ sym, len }` member of the
//! `libavcodec/vlc.h` `VLCElem` union (`VLCBaseType sym; VLCBaseType len;`,
//! with `VLCBaseType = int16_t`). The struct is `#[repr(C)]` so it matches
//! the C layout byte for byte: size 4, align 2, `sym` at offset 0, `len` at
//! offset 2.
//!
//! The table is emitted by the C preprocessor macros
//! `ELEM(sym,len) = { .sym = sym << 4 | sym, .len = len }` and
//!
//! * `LEN2(0xF)` = `REPEAT(REPEAT(REPEAT(ELEM(0xF, 2))))` -> 8 entries of
//!   `(0xFF, 2)` (codeword `00`),
//! * nine `LEN4` groups = `REPEAT(ELEM(sym, 4))` -> 2 entries each of
//!   `(sym << 4 | sym, 4)`,
//! * six `LEN5` groups = `ELEM(sym, 5)` -> 1 entry each of
//!   `(sym << 4 | sym, 5)`.
//!
//! The 16 symbols `0x0..=0xF` each appear exactly once: a complete,
//! prefix-free Huffman code (Kraft sum 1). The port below expands the macro
//! sequence literally; the oracle test checks the bytes against a
//! gcc-compiled build of the real `hq_common.c` and against the real
//! ffmpeg 9.1 binary.
//!
//! # Documented limits
//!
//! * Only the `{ sym, len }` view of the `VLCElem` union is modelled. The
//!   run-length view (`{ int16_t level; int8_t len8; uint8_t run; }`) is
//!   never used by this table and is not needed to read it.
//! * `hq_common.c` defines no functions, so this module exports only the
//!   constant, the type and the table; no helpers are invented.
//! * The crate forbids `unsafe_code`; this port is pure safe data and
//!   contains no `unsafe` block.

/// `HQ_CBP_VLC_BITS` (`hq_common.h`): root width of [`FF_HQ_CBP_VLC`].
pub const HQ_CBP_VLC_BITS: usize = 5;

/// `VLCElem` (`libavcodec/vlc.h`), the `{ sym, len }` union member:
/// `VLCBaseType sym; VLCBaseType len;` with `VLCBaseType = int16_t`.
///
/// `#[repr(C)]` gives the exact C layout (size 4, align 2, `sym` at offset
/// 0, `len` at offset 2) so the table bytes are identical to the C array.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VLCElem {
    /// Decoded symbol. For this table the C initializer is `sym << 4 | sym`,
    /// i.e. the 4-bit value duplicated into both nibbles (`0x00..=0xFF`).
    pub sym: i16,
    /// Code length in bits (2, 4 or 5 for this table).
    pub len: i16,
}

/// `ff_hq_cbp_vlc` (`hq_common.c`): the 32-entry (`1 << HQ_CBP_VLC_BITS`)
/// HQ coded-block-pattern decode table, indexed by the next 5 stream bits.
///
/// Literal expansion of the C `LEN2`/`LEN4`/`LEN5` macro sequence.
pub static FF_HQ_CBP_VLC: [VLCElem; 1 << HQ_CBP_VLC_BITS] = [
    // LEN2(0xF): REPEAT(REPEAT(REPEAT(ELEM(0xF, 2)))) -> 8 x (0xFF, 2).
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    VLCElem { sym: 0xFF, len: 2 },
    // LEN4(sym): REPEAT(ELEM(sym, 4)) -> 2 x (sym << 4 | sym, 4).
    // LEN4(0x0)
    VLCElem { sym: 0x00, len: 4 },
    VLCElem { sym: 0x00, len: 4 },
    // LEN4(0xE)
    VLCElem { sym: 0xEE, len: 4 },
    VLCElem { sym: 0xEE, len: 4 },
    // LEN4(0xD)
    VLCElem { sym: 0xDD, len: 4 },
    VLCElem { sym: 0xDD, len: 4 },
    // LEN4(0xB)
    VLCElem { sym: 0xBB, len: 4 },
    VLCElem { sym: 0xBB, len: 4 },
    // LEN4(0x7)
    VLCElem { sym: 0x77, len: 4 },
    VLCElem { sym: 0x77, len: 4 },
    // LEN4(0x3)
    VLCElem { sym: 0x33, len: 4 },
    VLCElem { sym: 0x33, len: 4 },
    // LEN4(0xC)
    VLCElem { sym: 0xCC, len: 4 },
    VLCElem { sym: 0xCC, len: 4 },
    // LEN4(0x5)
    VLCElem { sym: 0x55, len: 4 },
    VLCElem { sym: 0x55, len: 4 },
    // LEN4(0xA)
    VLCElem { sym: 0xAA, len: 4 },
    VLCElem { sym: 0xAA, len: 4 },
    // LEN5(sym): ELEM(sym, 5) -> 1 x (sym << 4 | sym, 5).
    // LEN5(0x9)
    VLCElem { sym: 0x99, len: 5 },
    // LEN5(0x6)
    VLCElem { sym: 0x66, len: 5 },
    // LEN5(0x1)
    VLCElem { sym: 0x11, len: 5 },
    // LEN5(0x2)
    VLCElem { sym: 0x22, len: 5 },
    // LEN5(0x4)
    VLCElem { sym: 0x44, len: 5 },
    // LEN5(0x8)
    VLCElem { sym: 0x88, len: 5 },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_layout_and_len() {
        assert_eq!(HQ_CBP_VLC_BITS, 5);
        assert_eq!(FF_HQ_CBP_VLC.len(), 1 << HQ_CBP_VLC_BITS);
        assert_eq!(FF_HQ_CBP_VLC.len(), 32);
        // C VLCElem union member: int16 sym; int16 len (4 bytes, align 2).
        assert_eq!(core::mem::size_of::<VLCElem>(), 4);
        assert_eq!(core::mem::align_of::<VLCElem>(), 2);
        assert_eq!(core::mem::offset_of!(VLCElem, sym), 0);
        assert_eq!(core::mem::offset_of!(VLCElem, len), 2);
    }

    #[test]
    fn table_is_complete_prefix_code() {
        // 16 distinct codewords, Kraft sum 1, symbols a permutation of 0..=15.
        let mut distinct: Vec<(i16, i16)> = Vec::new();
        for e in &FF_HQ_CBP_VLC {
            if !distinct.contains(&(e.sym, e.len)) {
                distinct.push((e.sym, e.len));
            }
        }
        assert_eq!(distinct.len(), 16);
        let mut kraft = 0u32;
        for &(sym, len) in &distinct {
            let slots = 1u32 << (5 - i32::from(len));
            kraft += slots;
            let count = FF_HQ_CBP_VLC
                .iter()
                .filter(|e| e.sym == sym && e.len == len)
                .count();
            assert_eq!(count, slots as usize);
        }
        assert_eq!(kraft, 32);
        let mut syms: Vec<i16> = distinct.iter().map(|&(s, _)| s).collect();
        syms.sort_unstable();
        let expected: Vec<i16> = (0i16..16).map(|s| (s << 4) | s).collect();
        assert_eq!(syms, expected);
    }

    #[test]
    fn spot_check_entries() {
        // LEN2(0xF) -> 8 x (0xFF, 2); LEN4(0x0) -> (0x00, 4); LEN5(0x8) -> (0x88, 5).
        assert_eq!(FF_HQ_CBP_VLC[0], VLCElem { sym: 0xFF, len: 2 });
        assert_eq!(FF_HQ_CBP_VLC[7], VLCElem { sym: 0xFF, len: 2 });
        assert_eq!(FF_HQ_CBP_VLC[8], VLCElem { sym: 0x00, len: 4 });
        assert_eq!(FF_HQ_CBP_VLC[25], VLCElem { sym: 0xAA, len: 4 });
        assert_eq!(FF_HQ_CBP_VLC[26], VLCElem { sym: 0x99, len: 5 });
        assert_eq!(FF_HQ_CBP_VLC[31], VLCElem { sym: 0x88, len: 5 });
    }
}
