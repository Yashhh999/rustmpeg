//! `libavcodec/vlc.h` multi-symbol VLC API + the `vlc_multi_gen` /
//! `add_level` / `ff_vlc_init_multi_from_lengths` / `ff_vlc_free_multi`
//! functions of `libavcodec/vlc.c` (FFmpeg release/9.1).
//!
//! A `VLC_MULTI` table decodes up to [`VLC_MULTI_MAX_SYMBOLS`] symbols per
//! lookup: each root entry either holds a single symbol (`num == 1`,
//! copied from the ordinary `VLC` table) or a *joint* entry (`num > 1`)
//! holding the first `num` symbols of every code that shares the root
//! prefix. This is the table format consumed by `bits_read_vlc_multi()`
//! in `bitstream_template.h` (ported in [`crate::bitstream_vlc`]).
//!
//! # Literal port notes
//!
//! * `VLC_MULTI_ELEM` is a C union of `uint8_t val8[6]` and
//!   `uint16_t val16[3]` followed by `int8_t len` and `uint8_t num`
//!   (8 bytes total). The Rust type keeps the byte view (`val8`) as the
//!   storage and offers `val16`/`set_val16` accessors that reinterpret
//!   it little-endian, exactly like the union on the x86 oracle. The
//!   whole 8-byte record is what `AV_COPY64` copies upstream.
//! * `add_level` / `vlc_multi_gen` are transcribed statement-for-
//!   statement, including the `i >= max` pair loop (`j == 1` reads
//!   `buf[i - 1]`). Upstream reads `buf[-1]` when `max == 0` and the
//!   `l >= curlimit` guard does not fire first â€” that is undefined
//!   behaviour in C; the safe port returns instead of reading out of
//!   bounds (documented deviation, unreachable for valid codebooks).
//! * `vlc_multi_gen` assumes `buf` is the canonical "left nodes first"
//!   order produced by `ff_vlc_init_from_lengths` (it is *not* sorted by
//!   length); the `minbits`/`maxbits`/`max` computation inspects the
//!   last `count0` entries exactly as upstream.
//! * The root table is built by the crate's single-symbol engine, which
//!   caps the root at 16 bits ([`crate::vlc::VLC_MAX_CODEBITS`] style
//!   `MAX_LEVEL_BITS`). Upstream would allocate a `1 << nb_bits` root
//!   for `nb_bits > 16`; decode results are identical for every table
//!   used in the FFmpeg tree (all use `nb_bits <= 16`).
//! * `VLC_INIT_INPUT_LE` is ignored (as upstream documents for the
//!   from-lengths family); `VLC_INIT_OUTPUT_LE` affects only the
//!   single-symbol table, which is built by the shared engine.
//!
//! # Type aliases
//!
//! [`VLCBaseType`] is `int16_t` and [`RL_VLC_ELEM`] is `VLCElem`
//! (`crate::vlc::VlcElem`), matching `vlc.h`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    non_camel_case_types
)]

use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::vlc::{
    vlc_codes_from_lengths, vlc_finish_with_codes, InitCode, VlcData, VlcCode, VlcTable,
};

/// `VLC_MULTI_MAX_SYMBOLS` (`vlc.h`).
pub const VLC_MULTI_MAX_SYMBOLS: usize = 6;

/// `VLCBaseType` (`vlc.h`): `typedef int16_t VLCBaseType`.
pub type VLCBaseType = i16;

/// `RL_VLC_ELEM` (`vlc.h`): `typedef VLCElem RL_VLC_ELEM`.
pub type RL_VLC_ELEM = crate::vlc::VlcElem;

/// `VLC_MULTI_ELEM` (`vlc.h`): the 8-byte union record.
///
/// `val8` is the canonical storage (the C union's byte view); `len` is
/// the joint code length in bits (`-31..32` upstream) and `num` the
/// number of symbols stored (1 for a single-symbol root entry).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VlcMultiElem {
    /// Union byte view: `val8[VLC_MULTI_MAX_SYMBOLS]` / `val16[3]`.
    pub val8: [u8; VLC_MULTI_MAX_SYMBOLS],
    /// `int8_t len`.
    pub len: i8,
    /// `uint8_t num`.
    pub num: u8,
}

impl VlcMultiElem {
    /// `val8[i]`.
    #[inline]
    #[must_use]
    pub const fn val8(&self, i: usize) -> u8 {
        self.val8[i]
    }

    /// `val8[i] = v`.
    #[inline]
    pub fn set_val8(&mut self, i: usize, v: u8) {
        self.val8[i] = v;
    }

    /// `val16[i]` (little-endian reinterpretation of the union).
    #[inline]
    #[must_use]
    pub fn val16(&self, i: usize) -> u16 {
        u16::from_le_bytes([self.val8[2 * i], self.val8[2 * i + 1]])
    }

    /// `val16[i] = v` (little-endian reinterpretation of the union).
    #[inline]
    pub fn set_val16(&mut self, i: usize, v: u16) {
        let b = v.to_le_bytes();
        self.val8[2 * i] = b[0];
        self.val8[2 * i + 1] = b[1];
    }

    /// The raw 8-byte record (`AV_COPY64` view): `val8[6]`, `len`, `num`.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[..VLC_MULTI_MAX_SYMBOLS].copy_from_slice(&self.val8);
        out[VLC_MULTI_MAX_SYMBOLS] = self.len as u8;
        out[VLC_MULTI_MAX_SYMBOLS + 1] = self.num;
        out
    }
}

/// `VLC_MULTI` (`vlc.h`): a flat multi-symbol table.
///
/// Upstream also tracks `table_allocated`; the owned `Vec` makes it
/// implicit, so only `table_size` (the `1 << nb_bits` root size) is kept.
#[derive(Clone, Debug, Default)]
pub struct VlcMulti {
    /// `table`.
    pub table: Vec<VlcMultiElem>,
    /// `table_size`.
    pub table_size: usize,
}

impl VlcMulti {
    /// Root table view (the first `table_size` entries).
    #[must_use]
    pub fn root(&self) -> &[VlcMultiElem] {
        &self.table[..self.table_size.min(self.table.len())]
    }
}

/// `add_level` (`vlc.c`), literal transcription.
#[allow(clippy::too_many_arguments)]
fn add_level(
    table: &mut [VlcMultiElem],
    is16bit: bool,
    num: usize,
    numbits: i32,
    buf: &[InitCode],
    curcode: u32,
    curlen: i32,
    curlimit: i32,
    curlevel: i32,
    minlen: i32,
    max: usize,
    levelcnt: &mut [u32; VLC_MULTI_MAX_SYMBOLS - 1],
    mut info: VlcMultiElem,
) {
    let max_symbols: i32 = if is16bit {
        (VLC_MULTI_MAX_SYMBOLS / 2) as i32
    } else {
        VLC_MULTI_MAX_SYMBOLS as i32
    };
    let mut i: isize = num as isize - 1;
    while i >= max as isize {
        for j in 0..2 {
            let t: isize = if j == 1 { i - 1 } else { i };
            // C reads buf[t] unconditionally; t == -1 is UB upstream and
            // unreachable for valid codebooks (the guard below returns
            // first). The safe port returns instead of reading OOB.
            if t < 0 || t as usize >= buf.len() {
                return;
            }
            let l0 = buf[t as usize].bits as i32;
            let sym = buf[t as usize].symbol;
            if l0 >= curlimit {
                return;
            }
            let code = curcode.wrapping_add(buf[t as usize].code >> curlen as u32);
            let newlimit = curlimit - l0;
            let l = l0 + curlen;
            if is16bit {
                info.set_val16(curlevel as usize, sym as u16);
            } else {
                info.set_val8(curlevel as usize, (sym & 0xFF) as u8);
            }

            if curlevel != 0 {
                // let's not add single entries
                let val = code >> (32 - numbits) as u32;
                let nb = val.wrapping_add(1u32 << (numbits - l) as u32);
                info.len = l as i8;
                info.num = (curlevel + 1) as u8;
                let mut v = val;
                while v < nb {
                    table[v as usize] = info;
                    v += 1;
                }
                levelcnt[(curlevel - 1) as usize] += 1;
            }

            if curlevel + 1 < max_symbols && newlimit >= minlen {
                add_level(
                    table, is16bit, num, numbits, buf, code, l, newlimit, curlevel + 1,
                    minlen, max, levelcnt, info,
                );
            }
        }
        i -= 1;
    }
}

/// `vlc_multi_gen` (`vlc.c`), literal transcription.
fn vlc_multi_gen(single: &VlcTable, is16bit: bool, nb_codes: usize, buf: &[InitCode]) -> VlcMulti {
    let numbits = single.bits();
    let root_size = 1usize << numbits;
    let mut table = vec![VlcMultiElem::default(); root_size];
    let mut count = [0u32; VLC_MULTI_MAX_SYMBOLS - 1];
    let info = VlcMultiElem::default();
    let mut count0 = 0usize;

    let mut j = 0usize;
    while j < root_size {
        if single.table()[j].len > 0 {
            count0 += 1;
            j += (1usize << (numbits - single.table()[j].len)) - 1;
        }
        j += 1;
    }

    let mut minbits = 32i32;
    let mut maxbits = 0i32;
    let start = nb_codes.saturating_sub(count0);
    for n in start..nb_codes {
        minbits = minbits.min(buf[n].bits as i32);
        maxbits = maxbits.max(buf[n].bits as i32);
    }
    // av_assert0(maxbits <= numbits) â€” holds for every valid codebook.

    let mut max = nb_codes;
    while max > start {
        // We can only add a code that fits with the shortest other code
        // into the table (upstream comment).
        if buf[max - 1].bits as i32 + minbits > numbits {
            break;
        }
        max -= 1;
    }

    for (j, slot) in table.iter_mut().enumerate() {
        let e = single.table()[j];
        slot.len = e.len as i8;
        slot.num = if e.len > 0 { 1 } else { 0 };
        if is16bit {
            slot.set_val16(0, e.sym as u16);
        } else {
            slot.set_val8(0, (e.sym & 0xFF) as u8);
        }
    }

    add_level(
        &mut table,
        is16bit,
        nb_codes,
        numbits,
        buf,
        0,
        0,
        maxbits.min(numbits),
        0,
        minbits,
        max,
        &mut count,
        info,
    );

    VlcMulti {
        table,
        table_size: root_size,
    }
}

/// `ff_vlc_init_multi_from_lengths` (`vlc.c`).
///
/// Builds both the ordinary single-symbol [`VlcTable`] and the
/// multi-symbol [`VlcMulti`] table from the same canonical length list.
/// Returns `AVERROR_INVALIDDATA` for the same malformed inputs as
/// `ff_vlc_init_from_lengths` (too-long codes, overdetermined tree).
#[allow(clippy::too_many_arguments)]
pub fn ff_vlc_init_multi_from_lengths(
    nb_bits: i32,
    nb_elems: i32,
    nb_codes: usize,
    lens: &[i8],
    lens_wrap: usize,
    symbols: Option<VlcData<'_>>,
    symbols_wrap: usize,
    offset: i32,
    flags: i32,
) -> Result<(VlcTable, VlcMulti), i32> {
    if !(1..=30).contains(&nb_bits) {
        return Err(AVERROR_INVALIDDATA);
    }
    let buf = vlc_codes_from_lengths(
        nb_bits, nb_codes, lens, lens_wrap, symbols, symbols_wrap, offset,
    )?;
    let entries: Vec<VlcCode> = buf
        .iter()
        .map(|c| VlcCode {
            sym: c.symbol,
            len: c.bits as i32,
            code: c.code >> (32 - c.bits as u32),
        })
        .collect();
    // build_table mutates the VLCcode buffer in place (subtable codes are
    // re-based); vlc_multi_gen reads the mutated buffer, exactly as
    // upstream.
    let (single, codes) = vlc_finish_with_codes(nb_bits, buf, entries, flags)?;
    let is16bit = nb_elems > 256;
    let multi = vlc_multi_gen(&single, is16bit, codes.len(), &codes);
    Ok((single, multi))
}

/// `ff_vlc_free_multi` (`vlc.c`). In Rust the `Vec` is freed on drop;
/// this clears it explicitly (subsequent use decodes nothing).
pub fn ff_vlc_free_multi(vlc: &mut VlcMulti) {
    vlc.table.clear();
    vlc.table_size = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vlc::{VlcData, VLC_INIT_LE};

    /// Canonical length list `000, 001, 01, 1` (symbols 0..3), in
    /// "left nodes first" order. The root prefix `11` becomes a joint
    /// entry decoding the two 1-bit codes `1`,`1` -> symbols {3,3}.
    fn lens_joint() -> [i8; 4] {
        [3, 3, 2, 1]
    }

    #[test]
    fn multi_basic_roundtrip() {
        let (single, multi) = ff_vlc_init_multi_from_lengths(
            3, 4, 4, &lens_joint(), 1, None, 0, 0, 0,
        )
        .unwrap();
        assert_eq!(single.bits(), 3);
        assert_eq!(multi.table_size, 8);
        // Single-symbol root entries.
        assert_eq!(multi.table[0].num, 1);
        assert_eq!(multi.table[0].val8(0), 0);
        assert_eq!(multi.table[0].len, 3);
        assert_eq!(multi.table[2].num, 1);
        assert_eq!(multi.table[2].val8(0), 2);
        assert_eq!(multi.table[2].len, 2);
        assert_eq!(multi.table[4].num, 1);
        assert_eq!(multi.table[4].val8(0), 3);
        assert_eq!(multi.table[4].len, 1);
        // Joint entries at root indices 6/7 (prefix 11x): two 1-bit
        // codes -> symbols {3,3}, combined length 2.
        assert_eq!(multi.table[6].num, 2);
        assert_eq!(multi.table[6].len, 2);
        assert_eq!(multi.table[6].val8(0), 3);
        assert_eq!(multi.table[6].val8(1), 3);
        assert_eq!(multi.table[7].num, 2);
        assert_eq!(multi.table[7].val8(0), 3);
        // Freeing is a no-op for correctness.
        let mut m = multi;
        ff_vlc_free_multi(&mut m);
        assert!(m.table.is_empty());
        let _ = VlcData::U8(&[0]);
        let _ = VLC_INIT_LE;
    }

    #[test]
    fn multi_16bit_symbols() {
        // nb_elems > 256 selects the val16 union view.
        let lens = [1, 1];
        let (_single, multi) =
            ff_vlc_init_multi_from_lengths(1, 300, 2, &lens, 1, None, 0, 0, 0).unwrap();
        assert_eq!(multi.table_size, 2);
        assert_eq!(multi.table[0].val16(0), 0);
        assert_eq!(multi.table[1].val16(0), 1);
        assert_eq!(multi.table[0].num, 1);
    }

    #[test]
    fn multi_rejects_overdetermined() {
        // 3 codes of length 1 is overdetermined.
        let lens = [1, 1, 1];
        let r = ff_vlc_init_multi_from_lengths(1, 3, 3, &lens, 1, None, 0, 0, 0);
        assert_eq!(r.err(), Some(AVERROR_INVALIDDATA));
    }
}

