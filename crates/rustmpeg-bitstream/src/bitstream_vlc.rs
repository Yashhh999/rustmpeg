//! `libavcodec/bitstream_template.h` VLC-integrated readers (FFmpeg
//! release/9.1): `priv_set_idx`, `read_vlc` and `read_vlc_multi`, for
//! both the big-endian (`BitstreamContextBe`) and little-endian
//! (`BitstreamContextLe`) contexts.
//!
//! These are the `bits_read_vlc` / `bits_read_vlc_multi` functions that
//! sit at the bottom of `bitstream_template.h` and decode from a
//! flat [`VlcElem`] table (built by [`crate::vlc`]) or a
//! [`VlcMultiElem`] joint table (built by [`crate::vlc_multi`]).
//!
//! # Literal port notes
//!
//! * `priv_set_idx` is a private helper of the template; it is an
//!   inherent method here (same semantics: `*nb_bits = -*n; idx =
//!   peek(*nb_bits) + code; *n = table[idx].len; return table[idx].sym`).
//! * `read_vlc` / `read_vlc_multi` are the `BS_FUNC(...)` instantiations
//!   for both endiannesses. The bit-consumption primitives (`peek`,
//!   `priv_skip_remaining`) are shared with the rest of the template
//!   port, so the bit order is exactly the context's.
//! * `AV_COPY64U(dst, Jtable[idx].val8)` copies the whole 8-byte
//!   `VLC_MULTI_ELEM` record (6 value bytes + `len` + `num`); the Rust
//!   port copies [`VlcMultiElem::as_bytes`].
//! * `AV_WN16(dst, code)` is a native-endian 16-bit store; the oracle is
//!   little-endian, so the port writes `code as u16` little-endian.
//! * Invalid codes: upstream leaves the bit position undefined when
//!   `max_depth > 1` and the final `n < 0` (a negative shift is UB in
//!   C). The safe port skips nothing when `n <= 0` (documented
//!   deviation); for `max_depth == 1` an invalid entry has `n == 0`,
//!   which matches upstream's "no bits removed".
//! * `table[idx]` / `jtable[idx]` are indexed directly, like every other
//!   table decode in this crate; a malformed table is a caller bug.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use crate::bitstream::{BitstreamContextBe, BitstreamContextLe};
use crate::vlc::VlcElem;
use crate::vlc_multi::VlcMultiElem;

macro_rules! impl_bitstream_vlc {
    ($name:ident) => {
        impl<'a> $name<'a> {
            /// `priv_set_idx` (`bitstream_template.h`).
            #[inline]
            fn priv_set_idx(
                &mut self,
                code: i32,
                n: &mut i32,
                nb_bits: &mut i32,
                table: &[VlcElem],
            ) -> i32 {
                *nb_bits = -*n;
                let idx = (self.peek(*nb_bits as u32) as i32 + code) as usize;
                *n = table[idx].len;
                table[idx].sym
            }

            /// `read_vlc` (`bitstream_template.h`).
            ///
            /// `bits` must equal `nb_bits` at table init; `max_depth`
            /// is the number of table levels (`(max_len + bits - 1) / bits`).
            pub fn read_vlc(&mut self, table: &[VlcElem], bits: i32, max_depth: i32) -> i32 {
                let mut nb_bits = 0i32;
                let idx = self.peek(bits as u32) as usize;
                let mut code = table[idx].sym;
                let mut n = table[idx].len;

                if max_depth > 1 && n < 0 {
                    self.priv_skip_remaining(bits as u32);
                    code = self.priv_set_idx(code, &mut n, &mut nb_bits, table);
                    if max_depth > 2 && n < 0 {
                        self.priv_skip_remaining(nb_bits as u32);
                        code = self.priv_set_idx(code, &mut n, &mut nb_bits, table);
                    }
                }
                if n > 0 {
                    self.priv_skip_remaining(n as u32);
                }

                code
            }

            /// `read_vlc_multi` (`bitstream_template.h`).
            ///
            /// Returns the number of symbols parsed (0 for an invalid
            /// code). `dst` receives up to 8 bytes: the raw
            /// [`VlcMultiElem`] record for a joint entry, or one/two
            /// bytes of the single symbol otherwise.
            pub fn read_vlc_multi(
                &mut self,
                dst: &mut [u8; 8],
                jtable: &[VlcMultiElem],
                table: &[VlcElem],
                bits: i32,
                max_depth: i32,
                symbols_size: i32,
            ) -> i32 {
                let idx = self.peek(bits as u32) as usize;
                let mut nb_bits = 0i32;
                let mut code;
                let mut n = jtable[idx].len as i32;
                let ret;
                if jtable[idx].num != 0 {
                    dst.copy_from_slice(&jtable[idx].as_bytes());
                    ret = jtable[idx].num as i32;
                } else {
                    code = table[idx].sym;
                    n = table[idx].len;
                    if max_depth > 1 && n < 0 {
                        self.priv_skip_remaining(bits as u32);
                        code = self.priv_set_idx(code, &mut n, &mut nb_bits, table);
                        if max_depth > 2 && n < 0 {
                            self.priv_skip_remaining(nb_bits as u32);
                            code = self.priv_set_idx(code, &mut n, &mut nb_bits, table);
                        }
                    }
                    if symbols_size == 1 {
                        dst[0] = code as u8;
                    } else {
                        dst[..2].copy_from_slice(&(code as u16).to_le_bytes());
                    }
                    ret = i32::from(n > 0);
                }
                if n > 0 {
                    self.priv_skip_remaining(n as u32);
                }

                ret
            }
        }
    };
}

impl_bitstream_vlc!(BitstreamContextBe);
impl_bitstream_vlc!(BitstreamContextLe);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vlc::{ff_vlc_init_from_lengths_flags, VLC_INIT_LE};

    /// Prefix code `0, 10, 110, 111` (symbols 0..3), canonical order.
    const LENS4: [i8; 4] = [1, 2, 3, 3];

    fn table() -> Vec<VlcElem> {
        ff_vlc_init_from_lengths_flags(2, 4, &LENS4, 1, None, 0, 0, 0)
            .unwrap()
            .table()
            .to_vec()
    }

    #[test]
    fn read_vlc_be_levels() {
        let table = table();
        // 0 -> sym0 (1 bit), 10 -> sym1 (2 bits), 110 -> sym2, 111 -> sym3.
        // Bit string 0 10 110 111 = 010110111 -> 0x5B 0x80.
        let buf = [0x5Bu8, 0x80, 0, 0, 0, 0, 0, 0];
        let mut bc = BitstreamContextBe::init(&buf, 16).unwrap();
        assert_eq!(bc.read_vlc(&table, 2, 2), 0);
        assert_eq!(bc.tell(), 1);
        assert_eq!(bc.read_vlc(&table, 2, 2), 1);
        assert_eq!(bc.tell(), 3);
        assert_eq!(bc.read_vlc(&table, 2, 2), 2);
        assert_eq!(bc.tell(), 6);
        assert_eq!(bc.read_vlc(&table, 2, 2), 3);
        assert_eq!(bc.tell(), 9);
    }

    #[test]
    fn read_vlc_le_levels() {
        let table = table();
        // LE reader: same codes, LSB-first within each 64-bit word.
        let buf = [0b0000_0000u8, 0b0000_0000, 0, 0, 0, 0, 0, 0];
        let mut bc = BitstreamContextLe::init(&buf, 16).unwrap();
        // All-zero bits: code 0 (1 bit) repeated.
        for _ in 0..8 {
            assert_eq!(bc.read_vlc(&table, 2, 2), 0);
        }
        assert_eq!(bc.tell(), 8);
    }

    #[test]
    fn read_vlc_multi_joint_entry() {
        use crate::vlc_multi::ff_vlc_init_multi_from_lengths;
        // lens 000,001,01,1 -> root prefix 11 is a joint entry {3,3}.
        let lens = [3i8, 3, 2, 1];
        let (_, multi) =
            ff_vlc_init_multi_from_lengths(3, 4, 4, &lens, 1, None, 0, 0, 0).unwrap();
        let table = ff_vlc_init_from_lengths_flags(3, 4, &lens, 1, None, 0, 0, 0)
            .unwrap()
            .table()
            .to_vec();
        // 11 -> joint entry with symbols {3,3}, len 2, num 2.
        let buf = [0b1100_0000u8, 0, 0, 0, 0, 0, 0, 0];
        let mut bc = BitstreamContextBe::init(&buf, 8).unwrap();
        let mut dst = [0u8; 8];
        let n = bc.read_vlc_multi(&mut dst, &multi.table, &table, 3, 2, 1);
        assert_eq!(n, 2);
        assert_eq!(&dst[..2], &[3, 3]);
        assert_eq!(bc.tell(), 2);
    }

    #[test]
    fn read_vlc_multi_single_entry() {
        use crate::vlc_multi::ff_vlc_init_multi_from_lengths;
        let lens = [3i8, 3, 2, 1];
        let (_, multi) =
            ff_vlc_init_multi_from_lengths(3, 4, 4, &lens, 1, None, 0, 0, 0).unwrap();
        let table = ff_vlc_init_from_lengths_flags(3, 4, &lens, 1, None, 0, 0, 0)
            .unwrap()
            .table()
            .to_vec();
        // 1 -> single-symbol root entry (sym 3, len 1).
        let buf = [0b1000_0000u8, 0, 0, 0, 0, 0, 0, 0];
        let mut bc = BitstreamContextBe::init(&buf, 8).unwrap();
        let mut dst = [0u8; 8];
        let n = bc.read_vlc_multi(&mut dst, &multi.table, &table, 3, 2, 1);
        assert_eq!(n, 1);
        assert_eq!(dst[0], 3);
        assert_eq!(bc.tell(), 1);
    }

    #[test]
    fn read_vlc_invalid_no_consume() {
        // Incomplete table: code 11 is not present (lens 1,2,3,3 leaves
        // 0b11 as a subtable; make a table with a hole instead).
        let lens = [2, 2];
        let t = ff_vlc_init_from_lengths_flags(2, 2, &lens, 1, None, 0, 0, 0)
            .unwrap()
            .table()
            .to_vec();
        let buf = [0b1100_0000u8, 0, 0, 0, 0, 0, 0, 0];
        let mut bc = BitstreamContextBe::init(&buf, 8).unwrap();
        // 0b11 is invalid (len 0, sym -1); max_depth 1 -> no bits consumed.
        assert_eq!(bc.read_vlc(&t, 2, 1), -1);
        assert_eq!(bc.tell(), 0);
        let _ = VLC_INIT_LE;
    }
}
