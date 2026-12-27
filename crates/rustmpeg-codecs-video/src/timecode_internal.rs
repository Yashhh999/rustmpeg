//! SMPTE 12M timecode unpacking -- literal port of `libavcodec/timecode_internal.c`
//! (FFmpeg release/9.1).
//!
//! Upstream, `libavcodec/timecode_internal.c` is a one-line shim:
//!
//! ```c
//! #include "libavutil/timecode_internal.c"
//! ```
//!
//! so the code ported here is exactly `libavutil/timecode_internal.c`:
//!
//! * `static unsigned bcd2uint(uint8_t bcd)` -- BCD (6/7-bit) decode. Any
//!   nibble above 9 makes the whole field decode to 0 (the C code returns 0,
//!   it does not saturate or skip the nibble).
//! * `void ff_timecode_set_smpte(unsigned *drop, unsigned *hh, unsigned *mm,
//!   unsigned *ss, unsigned *ff, AVRational rate, uint32_t tcsmpte,
//!   int prevent_df, int skip_field)` -- unpack a 32-bit SMPTE 12M binary
//!   timecode word into its components.
//!
//! ## Rust mapping
//!
//! The C output-pointer signature becomes a tuple return
//! `(drop, hh, mm, ss, ff)`, matching the sibling port in
//! `rustmpeg_util::timecode` (the crate has `#![forbid(unsafe_code)]`, so no
//! raw pointers). The C `int prevent_df` / `int skip_field` become `bool`:
//! the C code only ever tests them with `!x`, so any non-zero value is
//! "true" and `bool` is the exact image of that domain.
//!
//! Bit-exactness notes:
//!
//! * `*ff <<= 1` is a 32-bit unsigned shift that discards the top bit; the
//!   Rust `u32 <<= 1` is identical.
//! * `tcsmpte & 1<<30 && !prevent_df` / `tcsmpte & 1<<7` /
//!   `tcsmpte & 1<<23` rely on C operator precedence (`<<` binds tighter
//!   than `&`); the port keeps the same parenthesization.
//! * `av_cmp_q(rate, {30,1}) == 1` is the *only* gate for the >30 fps field
//!   handling -- a rate that compares equal to 30/1 (e.g. 60/2) does NOT
//!   take the field path; 30000/1001 (29.97) compares less and also does not,
//!   while 60000/1001 (59.94) compares greater and does. The port calls the
//!   workspace's literal `rustmpeg_util::rational::av_cmp_q`.
//!
//! No `unsafe`, no external crates, no panics: every shift/mask is on a
//! `u32` and every field extract is masked before the `as u8` cast.
//!
//! # Provenance
//!
//! The two functions are transcribed verbatim from
//! <https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavutil/timecode_internal.c>
//! (the file included by `libavcodec/timecode_internal.c`). The oracle
//! (`tests/oracle_video_timecode_internal.rs`) compares against a gcc-compiled
//! harness of that exact C source plus a live `ffprobe` WSD-demuxer check.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::doc_markdown)]

use rustmpeg_util::rational::{av_cmp_q, AVRational};

/// `static unsigned bcd2uint(uint8_t bcd)` (timecode_internal.c).
///
/// Decodes a 6- or 7-bit BCD field. Returns 0 when either nibble is above 9
/// (the C code does not validate or saturate).
#[inline]
fn bcd2uint(bcd: u8) -> u32 {
    let low = u32::from(bcd & 0xf);
    let high = u32::from(bcd >> 4);
    if low > 9 || high > 9 {
        return 0;
    }
    low + 10 * high
}

/// `void ff_timecode_set_smpte(unsigned *drop, unsigned *hh, unsigned *mm,
///                              unsigned *ss, unsigned *ff, AVRational rate,
///                              uint32_t tcsmpte, int prevent_df,
///                              int skip_field)` (timecode_internal.c).
///
/// Unpacks a 32-bit SMPTE 12M binary timecode word. Returns
/// `(drop, hh, mm, ss, ff)`.
///
/// * `drop` is 1 when bit 30 is set and `prevent_df` is false.
/// * For rates that compare greater than 30/1, `ff` is doubled and (unless
///   `skip_field`) the field bit is added: bit 7 for a 50/1 rate, bit 23
///   otherwise.
#[must_use]
pub fn ff_timecode_set_smpte(
    rate: AVRational,
    tcsmpte: u32,
    prevent_df: bool,
    skip_field: bool,
) -> (u32, u32, u32, u32, u32) {
    let hh = bcd2uint((tcsmpte & 0x3f) as u8); // 6-bit hours
    let mm = bcd2uint(((tcsmpte >> 8) & 0x7f) as u8); // 7-bit minutes
    let ss = bcd2uint(((tcsmpte >> 16) & 0x7f) as u8); // 7-bit seconds
    let mut ff = bcd2uint(((tcsmpte >> 24) & 0x3f) as u8); // 6-bit frames
    let drop = u32::from(tcsmpte & (1 << 30) != 0 && !prevent_df); // 1-bit drop if not arbitrary bit

    if av_cmp_q(rate, AVRational::new(30, 1)) == 1 {
        ff <<= 1;
        if !skip_field {
            if av_cmp_q(rate, AVRational::new(50, 1)) == 0 {
                ff += u32::from(tcsmpte & (1 << 7) != 0);
            } else {
                ff += u32::from(tcsmpte & (1 << 23) != 0);
            }
        }
    }
    (drop, hh, mm, ss, ff)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `bcd2uint` reference table for all 256 byte values, dumped by the
    /// gcc-compiled C oracle (`tests/oracle_video_timecode_internal.rs`
    /// harness, verbatim upstream `bcd2uint`). One byte per value, hex.
    const BCD2UINT: &str = "000102030405060708090000000000000a0b0c0d0e0f101112130000000000001415161718191a1b1c1d0000000000001e1f202122232425262700000000000028292a2b2c2d2e2f303100000000000032333435363738393a3b0000000000003c3d3e3f404142434445000000000000464748494a4b4c4d4e4f000000000000505152535455565758590000000000005a5b5c5d5e5f60616263000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";

    fn bcd2uint_table() -> [u8; 256] {
        let bytes = BCD2UINT.as_bytes();
        assert_eq!(bytes.len(), 512);
        let mut out = [0u8; 256];
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = (bytes[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (bytes[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            *slot = (hi << 4) | lo;
        }
        out
    }

    #[test]
    fn bcd2uint_exhaustive_matches_c_table() {
        let table = bcd2uint_table();
        for (b, want) in table.iter().enumerate() {
            assert_eq!(bcd2uint(b as u8), u32::from(*want), "bcd2uint({b:#04x})");
        }
    }

    #[test]
    fn bcd2uint_spot_values() {
        assert_eq!(bcd2uint(0x00), 0);
        assert_eq!(bcd2uint(0x09), 9);
        assert_eq!(bcd2uint(0x12), 12);
        assert_eq!(bcd2uint(0x99), 99);
        assert_eq!(bcd2uint(0x0a), 0); // low nibble invalid
        assert_eq!(bcd2uint(0xa0), 0); // high nibble invalid
        assert_eq!(bcd2uint(0xff), 0);
    }

    #[test]
    fn ff_timecode_set_smpte_known_vectors() {
        let r30 = AVRational::new(30, 1);
        let r50 = AVRational::new(50, 1);
        let r60 = AVRational::new(60, 1);
        let r2997 = AVRational::new(30000, 1001);
        // 01:02:03:04 non-drop, 30 fps.
        assert_eq!(
            ff_timecode_set_smpte(r30, 0x0403_0201, false, false),
            (0, 1, 2, 3, 4)
        );
        // drop bit set, prevent_df off -> drop = 1
        assert_eq!(
            ff_timecode_set_smpte(r30, 0x0403_0201 | 0x4000_0000, false, false),
            (1, 1, 2, 3, 4)
        );
        // drop bit set, prevent_df on -> drop = 0
        assert_eq!(
            ff_timecode_set_smpte(r30, 0x0403_0201 | 0x4000_0000, true, false),
            (0, 1, 2, 3, 4)
        );
        // 50 fps: field bit 7 doubles ff and adds the field bit.
        assert_eq!(
            ff_timecode_set_smpte(r50, 0x0403_0201 | 0x0000_0080, false, false),
            (0, 1, 2, 3, 9)
        );
        // 50 fps with skip_field: only the doubling, no field bit.
        assert_eq!(
            ff_timecode_set_smpte(r50, 0x0403_0201 | 0x0000_0080, false, true),
            (0, 1, 2, 3, 8)
        );
        // 60 fps: field bit is 23, not 7.
        assert_eq!(
            ff_timecode_set_smpte(r60, 0x0403_0201 | 0x0080_0000, false, false),
            (0, 1, 2, 3, 9)
        );
        // 60 fps: bit 7 is ignored.
        assert_eq!(
            ff_timecode_set_smpte(r60, 0x0403_0201 | 0x0000_0080, false, false),
            (0, 1, 2, 3, 8)
        );
        // 29.97 (30000/1001) compares LESS than 30/1, so no field path.
        assert_eq!(
            ff_timecode_set_smpte(r2997, 0x0403_0201 | 0x0080_0000, false, false),
            (0, 1, 2, 3, 4)
        );
        // 59.94 (60000/1001) compares greater than 30/1, so it takes the
        // field path and uses bit 23 (not 50/1).
        assert_eq!(
            ff_timecode_set_smpte(AVRational::new(60000, 1001), 0x0403_0201 | 0x0080_0000, false, false),
            (0, 1, 2, 3, 9)
        );
        // 60/2 compares equal to 30/1, so no field path.
        assert_eq!(
            ff_timecode_set_smpte(AVRational::new(60, 2), 0x0403_0201 | 0x0080_0000, false, false),
            (0, 1, 2, 3, 4)
        );
        // BCD-invalid fields decode to 0.
        assert_eq!(
            ff_timecode_set_smpte(r30, 0xFFFF_FFFF, false, false),
            (1, 0, 0, 0, 0)
        );
    }

    #[test]
    fn ff_timecode_set_smpte_bcd_field_sweep() {
        // For each field position, sweep every byte value and verify the
        // decoded component against the C bcd2uint table. The field masks
        // (0x3f / 0x7f) mean only the low bits of the swept byte are seen.
        let rate = AVRational::new(30, 1);
        let table = bcd2uint_table();
        for v in 0..=255u32 {
            let (_, hh, _, _, _) = ff_timecode_set_smpte(rate, v, false, false);
            assert_eq!(hh, u32::from(table[(v & 0x3f) as usize]), "hours {v:#x}");
            let (_, _, mm, _, _) = ff_timecode_set_smpte(rate, v << 8, false, false);
            assert_eq!(mm, u32::from(table[(v & 0x7f) as usize]), "minutes {v:#x}");
            let (_, _, _, ss, _) = ff_timecode_set_smpte(rate, v << 16, false, false);
            assert_eq!(ss, u32::from(table[(v & 0x7f) as usize]), "seconds {v:#x}");
            let (_, _, _, _, ff) = ff_timecode_set_smpte(rate, v << 24, false, false);
            assert_eq!(ff, u32::from(table[(v & 0x3f) as usize]), "frames {v:#x}");
        }
    }
}