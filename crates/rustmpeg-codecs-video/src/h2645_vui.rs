//! `libavcodec/h2645_vui.c` — Common H.264/HEVC VUI Parameter decoding
//! (FFmpeg release/9.1), ported literally.
//!
//! # Ported functions
//!
//! * [`ff_h2645_decode_common_vui_params`] — the whole translation unit. It
//!   decodes the codec-independent prefix of the H.264 (`vui_parameters()`)
//!   and HEVC (`vui_parameters()`) syntax: aspect ratio / SAR, overscan,
//!   video signal type + colour description, and chroma sample location.
//!   The codec-specific remainder (timing info, HRD, bitstream
//!   restriction) stays in the callers (`h264_ps.c` / `hevc_ps.c`), which
//!   invoke this function first thing inside their `decode_vui_parameters`.
//!
//! # Rust model of the C structures
//!
//! * [`H2645Vui`] mirrors `H2645VUI` (h2645_vui.h) field-for-field. The C
//!   `enum AVColorPrimaries` / `enum AVColorTransferCharacteristic` /
//!   `enum AVColorSpace` / `enum AVChromaLocation` members are plain `i32`
//!   (house convention, see `rustmpeg-util::csp`); the `int` flags hold
//!   0/1 exactly like C.
//! * `logctx` is `Option<&OptObject>` (house convention, see
//!   `rustmpeg-codecs-video::mpegpicture`). The three `av_log` calls
//!   ("Decoding VUI" DEBUG, "Invalid SAR %d/%d ..." WARNING, "Unknown SAR
//!   index: %u." WARNING) are DROPPED — house convention for codec modules
//!   (see `rustmpeg-codecs-video::cbs_h2645`); logging never changes the
//!   decoded values. The `logctx` parameter is kept for C-signature
//!   fidelity and is accepted but unused.
//! * `ff_h2645_pixel_aspect` is the shared table from
//!   [`crate::h2645data::FF_H2645_PIXEL_ASPECT`] (17 entries; index 255 is
//!   the `EXTENDED_SAR` case handled here, not in the table).
//!
//! # Documented limits / C subtleties reproduced
//!
//! * `aspect_ratio_idc` in 17..=254 (unknown index) leaves `sar`
//!   UNTOUCHED: only the `idc < 17`, `idc == EXTENDED_SAR` and
//!   `aspect_ratio_info_present_flag == 0` branches assign it. This is
//!   upstream behavior, not a port bug. Callers such as `h264_ps.c`
//!   pre-set `sar = {0, 1}` before parsing VUI.
//! * `EXTENDED_SAR` (255) with `num == 0 || den == 0` logs
//!   "Invalid SAR %d/%d ..." and resets `sar = {0, 1}`.
//! * Colour primaries / transfer / matrix values whose name lookup
//!   returns NULL are normalised to the matching `*_UNSPECIFIED` (2).
//!   The explicit `*_RESERVED0` / `*_RESERVED` checks catch 0/3 which
//!   DO have names ("reserved" in pixdesc.c). Primaries 13..=21 have
//!   NULL names (unset table slots), transfer 19..=255 and space
//!   18..=255 are out of table range.
//! * `chroma_sample_loc_type_top_field <= 5U` is an UNSIGNED compare in C
//!   (the `int` field converts to `unsigned int`); reproduced with
//!   `as u32`. Values 0..=5 map to `chroma_location = top + 1` (1..=6);
//!   everything else — including 6..=31 and the table-only
//!   `get_ue_golomb_31` sentinel 32 — maps to `AVCHROMA_LOC_UNSPECIFIED`.
//! * `get_ue_golomb_31` is the 9-bit table-only reader (golomb.h): an
//!   out-of-range Exp-Golomb code returns the table value (32 for an
//!   all-zero 32-bit window, 31 for the `000001000` prefix that ue(31)
//!   and ue(32) share) and consumes the table length. Range discipline
//!   is the caller's. In particular a bitstream `ue(32)` chroma location
//!   reads back as 31 — this matches C exactly.
//! * Reads use `rustmpeg-bitstream`'s checked `GetBitContext`: past-end
//!   bits read as zero and the index clamps at `size_in_bits_plus8`.
//! * The C function is `void`: no allocation, no error return. Inputs
//!   above `INT_MAX` bits are outside the C contract.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::unreadable_literal,
    clippy::verbose_bit_mask
)]

use rustmpeg_bitstream::{get_ue_golomb_31, GetBitContext};
use rustmpeg_util::csp::{
    AVCOL_PRI_RESERVED, AVCOL_PRI_RESERVED0, AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_RESERVED,
    AVCOL_SPC_UNSPECIFIED, AVCOL_TRC_RESERVED, AVCOL_TRC_RESERVED0, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::hwcontext_videotoolbox::{
    av_color_primaries_name, av_color_space_name, av_color_transfer_name, AVCHROMA_LOC_LEFT,
    AVCHROMA_LOC_UNSPECIFIED,
};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::rational::AVRational;

use crate::h2645data::FF_H2645_PIXEL_ASPECT;

/// `EXTENDED_SAR` (h2645_vui.c): `aspect_ratio_idc` value that signals an
/// explicit 16-bit numerator / denominator instead of a table index.
const EXTENDED_SAR: i32 = 255;

/// `H2645VUI` (h2645_vui.h): the codec-independent VUI prefix shared by
/// H.264 and HEVC.
///
/// Fields are updated in place by [`ff_h2645_decode_common_vui_params`]
/// exactly like the C struct assignments: a field whose present-flag branch
/// is not taken keeps its previous value (notably `sar` for an unknown
/// `aspect_ratio_idc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct H2645Vui {
    /// `AVRational sar` — sample aspect ratio; `{0, 1}` = unspecified.
    pub sar: AVRational,
    /// `int aspect_ratio_idc` — last decoded `aspect_ratio_idc` (0..=255).
    pub aspect_ratio_idc: i32,
    /// `int aspect_ratio_info_present_flag`.
    pub aspect_ratio_info_present_flag: i32,
    /// `int overscan_info_present_flag`.
    pub overscan_info_present_flag: i32,
    /// `int overscan_appropriate_flag`.
    pub overscan_appropriate_flag: i32,
    /// `int video_signal_type_present_flag`.
    pub video_signal_type_present_flag: i32,
    /// `int video_format` (0..=7).
    pub video_format: i32,
    /// `int video_full_range_flag`.
    pub video_full_range_flag: i32,
    /// `int colour_description_present_flag`.
    pub colour_description_present_flag: i32,
    /// `enum AVColorPrimaries colour_primaries`.
    pub colour_primaries: i32,
    /// `enum AVColorTransferCharacteristic transfer_characteristics`.
    pub transfer_characteristics: i32,
    /// `enum AVColorSpace matrix_coeffs`.
    pub matrix_coeffs: i32,
    /// `int chroma_loc_info_present_flag`.
    pub chroma_loc_info_present_flag: i32,
    /// `int chroma_sample_loc_type_top_field`.
    pub chroma_sample_loc_type_top_field: i32,
    /// `int chroma_sample_loc_type_bottom_field`.
    pub chroma_sample_loc_type_bottom_field: i32,
    /// `enum AVChromaLocation chroma_location`.
    pub chroma_location: i32,
}

/// `ff_h2645_decode_common_vui_params(GetBitContext *gb, H2645VUI *vui, void *logctx)`.
///
/// Decodes the common H.264/HEVC VUI prefix from `gb` into `vui` in place.
/// `logctx` is the C logging context; the upstream `av_log` diagnostics are
/// dropped (house convention, see module docs) so it is accepted but unused.
pub fn ff_h2645_decode_common_vui_params(
    gb: &mut GetBitContext,
    vui: &mut H2645Vui,
    logctx: Option<&OptObject>,
) {
    // C: av_log(logctx, AV_LOG_DEBUG, "Decoding VUI\n"); — dropped (house
    // convention, see module docs).
    let _ = logctx;

    vui.aspect_ratio_info_present_flag = gb.get_bits1() as i32;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as i32;
        // C: `idc < FF_ARRAY_ELEMS(ff_h2645_pixel_aspect)` — int vs
        // size_t, the int converts to unsigned (idc is 0..=255 here).
        if (vui.aspect_ratio_idc as u32) < FF_H2645_PIXEL_ASPECT.len() as u32 {
            vui.sar = FF_H2645_PIXEL_ASPECT[vui.aspect_ratio_idc as usize];
        } else if vui.aspect_ratio_idc == EXTENDED_SAR {
            vui.sar.num = gb.get_bits(16) as i32;
            vui.sar.den = gb.get_bits(16) as i32;
            if vui.sar.num == 0 || vui.sar.den == 0 {
                // C: av_log(logctx, AV_LOG_WARNING, "Invalid SAR %d/%d in
                // bitstream, treating as unspecified.\n", ...) — dropped.
                vui.sar = AVRational { num: 0, den: 1 };
            }
        } else {
            // C: av_log(logctx, AV_LOG_WARNING, "Unknown SAR index: %u.\n",
            // ...) — dropped. NOTE: upstream leaves vui->sar untouched here.
        }
    } else {
        vui.sar = AVRational { num: 0, den: 1 };
    }

    vui.overscan_info_present_flag = gb.get_bits1() as i32;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = gb.get_bits1() as i32;
    }

    vui.video_signal_type_present_flag = gb.get_bits1() as i32;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = gb.get_bits(3) as i32;
        vui.video_full_range_flag = gb.get_bits1() as i32;
        vui.colour_description_present_flag = gb.get_bits1() as i32;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = gb.get_bits(8) as i32;
            vui.transfer_characteristics = gb.get_bits(8) as i32;
            vui.matrix_coeffs = gb.get_bits(8) as i32;

            // Set invalid values to "unspecified" (pixdesc.c name tables).
            if vui.colour_primaries == AVCOL_PRI_RESERVED0
                || vui.colour_primaries == AVCOL_PRI_RESERVED
                || av_color_primaries_name(vui.colour_primaries).is_none()
            {
                vui.colour_primaries = AVCOL_PRI_UNSPECIFIED;
            }
            if vui.transfer_characteristics == AVCOL_TRC_RESERVED0
                || vui.transfer_characteristics == AVCOL_TRC_RESERVED
                || av_color_transfer_name(vui.transfer_characteristics).is_none()
            {
                vui.transfer_characteristics = AVCOL_TRC_UNSPECIFIED;
            }
            if vui.matrix_coeffs == AVCOL_SPC_RESERVED
                || av_color_space_name(vui.matrix_coeffs).is_none()
            {
                vui.matrix_coeffs = AVCOL_SPC_UNSPECIFIED;
            }
        }
    }

    vui.chroma_loc_info_present_flag = gb.get_bits1() as i32;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb);
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb);
        // C: `<= 5U` — unsigned compare (the int field converts to unsigned).
        if (vui.chroma_sample_loc_type_top_field as u32) <= 5 {
            vui.chroma_location = vui.chroma_sample_loc_type_top_field + 1;
        } else {
            vui.chroma_location = AVCHROMA_LOC_UNSPECIFIED;
        }
    } else {
        vui.chroma_location = AVCHROMA_LOC_LEFT;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::golomb_tables::{FF_GOLOMB_VLC_LEN, FF_UE_GOLOMB_VLC_CODE};

    /// Minimal MSB-first bit writer for fixtures (independent of
    /// `PutBitContext`).
    struct BitWriter {
        bytes: Vec<u8>,
        bit: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit: 0,
            }
        }
        fn put(&mut self, n: u32, v: u32) {
            for i in (0..n).rev() {
                let b = ((v >> i) & 1) as u8;
                if self.bit & 7 == 0 {
                    self.bytes.push(0);
                }
                self.bytes[self.bit / 8] |= b << (7 - self.bit % 8);
                self.bit += 1;
            }
        }
        fn ue(&mut self, v: u32) {
            let code = v + 1;
            let n = 32 - code.leading_zeros();
            self.put(n - 1, 0);
            self.put(n, code);
        }
        fn into_bytes(self) -> Vec<u8> {
            self.bytes
        }
    }

    /// Independent bit-indexed transcription of `ff_h2645_decode_common_vui_params`
    /// for differential testing: no `GetBitContext`, no name lookups (the
    /// pixdesc.c name-table ranges are hardcoded). Mirrors the C control
    /// flow exactly, including the `get_ue_golomb_31` table semantics.
    struct RefBits<'a> {
        buf: &'a [u8],
        index: usize,
        size_in_bits: usize,
        size_in_bits_plus8: usize,
    }

    impl<'a> RefBits<'a> {
        fn new(buf: &'a [u8]) -> Self {
            let size_in_bits = buf.len() * 8;
            Self {
                buf,
                index: 0,
                size_in_bits,
                size_in_bits_plus8: size_in_bits + 8,
            }
        }
        fn bit_at(&self, i: usize) -> u32 {
            if i < self.size_in_bits {
                ((self.buf[i / 8] >> (7 - i % 8)) & 1) as u32
            } else {
                0
            }
        }
        fn read(&mut self, n: u32) -> u32 {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.bit_at(self.index);
                self.index = (self.index + 1).min(self.size_in_bits_plus8);
            }
            v
        }
        fn read1(&mut self) -> u32 {
            self.read(1)
        }
        fn peek32(&self) -> u32 {
            let mut v = 0u32;
            for k in 0..32 {
                v = (v << 1) | self.bit_at(self.index + k);
            }
            v
        }
        fn ue31(&mut self) -> i32 {
            let idx = (self.peek32() >> 23) as usize;
            let len = FF_GOLOMB_VLC_LEN[idx] as usize;
            self.index = (self.index + len).min(self.size_in_bits_plus8);
            FF_UE_GOLOMB_VLC_CODE[idx] as i32
        }
    }

    // pixdesc.c name-table validity, hardcoded for the differential reference.
    fn ref_pri_name_some(p: i32) -> bool {
        (0..=12).contains(&p) || p == 22 || p == 256
    }
    fn ref_trc_name_some(t: i32) -> bool {
        (0..=18).contains(&t) || t == 256
    }
    fn ref_spc_name_some(s: i32) -> bool {
        (0..=17).contains(&s)
    }

    fn ref_decode(buf: &[u8], vui: &mut H2645Vui) -> usize {
        let mut gb = RefBits::new(buf);
        vui.aspect_ratio_info_present_flag = gb.read1() as i32;
        if vui.aspect_ratio_info_present_flag != 0 {
            vui.aspect_ratio_idc = gb.read(8) as i32;
            if vui.aspect_ratio_idc < 17 {
                vui.sar = FF_H2645_PIXEL_ASPECT[vui.aspect_ratio_idc as usize];
            } else if vui.aspect_ratio_idc == EXTENDED_SAR {
                vui.sar.num = gb.read(16) as i32;
                vui.sar.den = gb.read(16) as i32;
                if vui.sar.num == 0 || vui.sar.den == 0 {
                    vui.sar = AVRational { num: 0, den: 1 };
                }
            }
        } else {
            vui.sar = AVRational { num: 0, den: 1 };
        }
        vui.overscan_info_present_flag = gb.read1() as i32;
        if vui.overscan_info_present_flag != 0 {
            vui.overscan_appropriate_flag = gb.read1() as i32;
        }
        vui.video_signal_type_present_flag = gb.read1() as i32;
        if vui.video_signal_type_present_flag != 0 {
            vui.video_format = gb.read(3) as i32;
            vui.video_full_range_flag = gb.read1() as i32;
            vui.colour_description_present_flag = gb.read1() as i32;
            if vui.colour_description_present_flag != 0 {
                vui.colour_primaries = gb.read(8) as i32;
                vui.transfer_characteristics = gb.read(8) as i32;
                vui.matrix_coeffs = gb.read(8) as i32;
                if vui.colour_primaries == 0
                    || vui.colour_primaries == 3
                    || !ref_pri_name_some(vui.colour_primaries)
                {
                    vui.colour_primaries = 2;
                }
                if vui.transfer_characteristics == 0
                    || vui.transfer_characteristics == 3
                    || !ref_trc_name_some(vui.transfer_characteristics)
                {
                    vui.transfer_characteristics = 2;
                }
                if vui.matrix_coeffs == 3 || !ref_spc_name_some(vui.matrix_coeffs) {
                    vui.matrix_coeffs = 2;
                }
            }
        }
        vui.chroma_loc_info_present_flag = gb.read1() as i32;
        if vui.chroma_loc_info_present_flag != 0 {
            vui.chroma_sample_loc_type_top_field = gb.ue31();
            vui.chroma_sample_loc_type_bottom_field = gb.ue31();
            if (vui.chroma_sample_loc_type_top_field as u32) <= 5 {
                vui.chroma_location = vui.chroma_sample_loc_type_top_field + 1;
            } else {
                vui.chroma_location = 0;
            }
        } else {
            vui.chroma_location = 1;
        }
        gb.index
    }

    /// Non-zero sentinel so the differential tests catch any field the
    /// function writes when it should not (and vice versa).
    fn sentinel() -> H2645Vui {
        H2645Vui {
            sar: AVRational { num: 123, den: 456 },
            aspect_ratio_idc: 0x71,
            aspect_ratio_info_present_flag: 0x72,
            overscan_info_present_flag: 0x73,
            overscan_appropriate_flag: 0x74,
            video_signal_type_present_flag: 0x75,
            video_format: 0x76,
            video_full_range_flag: 0x77,
            colour_description_present_flag: 0x78,
            colour_primaries: 0x79,
            transfer_characteristics: 0x7a,
            matrix_coeffs: 0x7b,
            chroma_loc_info_present_flag: 0x7c,
            chroma_sample_loc_type_top_field: 0x7d,
            chroma_sample_loc_type_bottom_field: 0x7e,
            chroma_location: 0x7f,
        }
    }

    fn decode_port(buf: &[u8], vui: &mut H2645Vui) -> i32 {
        let mut gb = GetBitContext::init_get_bits(buf);
        ff_h2645_decode_common_vui_params(&mut gb, vui, None);
        gb.get_bits_count()
    }

    fn assert_eq_vui(a: &H2645Vui, b: &H2645Vui, ctx: &str) {
        assert_eq!(a.sar, b.sar, "{ctx} sar");
        assert_eq!(a.aspect_ratio_idc, b.aspect_ratio_idc, "{ctx} aspect_ratio_idc");
        assert_eq!(a.aspect_ratio_info_present_flag, b.aspect_ratio_info_present_flag, "{ctx} aspect_ratio_info_present_flag");
        assert_eq!(a.overscan_info_present_flag, b.overscan_info_present_flag, "{ctx} overscan_info_present_flag");
        assert_eq!(a.overscan_appropriate_flag, b.overscan_appropriate_flag, "{ctx} overscan_appropriate_flag");
        assert_eq!(a.video_signal_type_present_flag, b.video_signal_type_present_flag, "{ctx} video_signal_type_present_flag");
        assert_eq!(a.video_format, b.video_format, "{ctx} video_format");
        assert_eq!(a.video_full_range_flag, b.video_full_range_flag, "{ctx} video_full_range_flag");
        assert_eq!(a.colour_description_present_flag, b.colour_description_present_flag, "{ctx} colour_description_present_flag");
        assert_eq!(a.colour_primaries, b.colour_primaries, "{ctx} colour_primaries");
        assert_eq!(a.transfer_characteristics, b.transfer_characteristics, "{ctx} transfer_characteristics");
        assert_eq!(a.matrix_coeffs, b.matrix_coeffs, "{ctx} matrix_coeffs");
        assert_eq!(a.chroma_loc_info_present_flag, b.chroma_loc_info_present_flag, "{ctx} chroma_loc_info_present_flag");
        assert_eq!(a.chroma_sample_loc_type_top_field, b.chroma_sample_loc_type_top_field, "{ctx} chroma_sample_loc_type_top_field");
        assert_eq!(a.chroma_sample_loc_type_bottom_field, b.chroma_sample_loc_type_bottom_field, "{ctx} chroma_sample_loc_type_bottom_field");
        assert_eq!(a.chroma_location, b.chroma_location, "{ctx} chroma_location");
    }

    /// Differential: port vs independent reference over a buffer, from a
    /// sentinel start state, comparing every field and the bit count.
    fn check_diff(buf: &[u8], ctx: &str) {
        let mut a = sentinel();
        let mut b = sentinel();
        let consumed_port = decode_port(buf, &mut a);
        let consumed_ref = ref_decode(buf, &mut b);
        assert_eq!(consumed_port, consumed_ref as i32, "{ctx} consumed bits");
        assert_eq_vui(&a, &b, ctx);
    }

    #[test]
    fn all_flags_absent() {
        // 0,0,0,0 -> sar {0,1}, chroma_location LEFT, 4 bits.
        let mut w = BitWriter::new();
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0);
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        let consumed = decode_port(&buf, &mut vui);
        assert_eq!(consumed, 4);
        assert_eq!(vui.sar, AVRational { num: 0, den: 1 });
        assert_eq!(vui.chroma_location, AVCHROMA_LOC_LEFT);
        assert_eq!(vui.aspect_ratio_info_present_flag, 0);
        assert_eq!(vui.overscan_info_present_flag, 0);
        assert_eq!(vui.video_signal_type_present_flag, 0);
        assert_eq!(vui.chroma_loc_info_present_flag, 0);
    }

    #[test]
    fn sar_table_all_indices() {
        for idc in 0..=16i32 {
            let mut w = BitWriter::new();
            w.put(1, 1);
            w.put(8, idc as u32);
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 0);
            let buf = w.into_bytes();
            let mut vui = H2645Vui::default();
            let consumed = decode_port(&buf, &mut vui);
            assert_eq!(consumed, 12, "idc {idc}");
            assert_eq!(vui.sar, FF_H2645_PIXEL_ASPECT[idc as usize], "idc {idc}");
            assert_eq!(vui.aspect_ratio_idc, idc);
            assert_eq!(vui.aspect_ratio_info_present_flag, 1);
        }
    }

    #[test]
    fn sar_extended() {
        // idc 255, num 0x1234 den 0x5678.
        let mut w = BitWriter::new();
        w.put(1, 1);
        w.put(8, 255);
        w.put(16, 0x1234);
        w.put(16, 0x5678);
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0);
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        assert_eq!(decode_port(&buf, &mut vui), 44);
        assert_eq!(vui.sar, AVRational { num: 0x1234, den: 0x5678 });
        assert_eq!(vui.aspect_ratio_idc, 255);
    }

    #[test]
    fn sar_extended_zero_resets() {
        for (num, den) in [(0u32, 1001u32), (1000, 0), (0, 0)] {
            let mut w = BitWriter::new();
            w.put(1, 1);
            w.put(8, 255);
            w.put(16, num);
            w.put(16, den);
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 0);
            let buf = w.into_bytes();
            let mut vui = H2645Vui::default();
            assert_eq!(decode_port(&buf, &mut vui), 44, "num {num} den {den}");
            assert_eq!(vui.sar, AVRational { num: 0, den: 1 }, "num {num} den {den}");
        }
    }

    #[test]
    fn sar_unknown_idc_leaves_untouched() {
        // The C code does not assign sar for idc 17..=254.
        for idc in [17i32, 100, 254] {
            let mut w = BitWriter::new();
            w.put(1, 1);
            w.put(8, idc as u32);
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 0);
            let buf = w.into_bytes();
            let mut vui = sentinel();
            let before = vui.sar;
            assert_eq!(decode_port(&buf, &mut vui), 12);
            assert_eq!(vui.sar, before, "idc {idc} must leave sar untouched");
            assert_eq!(vui.aspect_ratio_idc, idc);
        }
    }

    #[test]
    fn overscan() {
        let mut w = BitWriter::new();
        w.put(1, 0); // aspect absent
        w.put(1, 1); // overscan present
        w.put(1, 1); // appropriate
        w.put(1, 0);
        w.put(1, 0);
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        assert_eq!(decode_port(&buf, &mut vui), 5);
        assert_eq!(vui.overscan_info_present_flag, 1);
        assert_eq!(vui.overscan_appropriate_flag, 1);
    }

    #[test]
    fn video_signal_colour_valid() {
        let mut w = BitWriter::new();
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 1); // video signal present
        w.put(3, 5); // video_format
        w.put(1, 1); // full range
        w.put(1, 1); // colour description present
        w.put(8, 1); // bt709
        w.put(8, 16); // smpte2084
        w.put(8, 9); // bt2020nc
        w.put(1, 0);
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        assert_eq!(decode_port(&buf, &mut vui), 33);
        assert_eq!(vui.video_signal_type_present_flag, 1);
        assert_eq!(vui.video_format, 5);
        assert_eq!(vui.video_full_range_flag, 1);
        assert_eq!(vui.colour_description_present_flag, 1);
        assert_eq!(vui.colour_primaries, 1);
        assert_eq!(vui.transfer_characteristics, 16);
        assert_eq!(vui.matrix_coeffs, 9);
    }

    #[test]
    fn video_signal_colour_normalisation() {
        // (pri, trc, matrix) -> expected after invalid->unspecified.
        let cases: &[(i32, i32, i32, i32, i32, i32)] = &[
            (0, 1, 1, 2, 1, 1),
            (3, 1, 1, 2, 1, 1),
            (13, 1, 1, 2, 1, 1),
            (21, 1, 1, 2, 1, 1),
            (22, 1, 1, 22, 1, 1),
            (255, 1, 1, 2, 1, 1),
            (1, 0, 1, 1, 2, 1),
            (1, 3, 1, 1, 2, 1),
            (1, 19, 1, 1, 2, 1),
            (1, 18, 1, 1, 18, 1),
            (1, 255, 1, 1, 2, 1),
            (1, 1, 3, 1, 1, 2),
            (1, 1, 18, 1, 1, 2),
            (1, 1, 17, 1, 1, 17),
            (1, 1, 0, 1, 1, 0),
            (1, 1, 2, 1, 1, 2),
            (1, 1, 255, 1, 1, 2),
        ];
        for &(pri, trc, matrix, ep, et, em) in cases {
            let mut w = BitWriter::new();
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 1);
            w.put(3, 5);
            w.put(1, 0);
            w.put(1, 1);
            w.put(8, pri as u32);
            w.put(8, trc as u32);
            w.put(8, matrix as u32);
            w.put(1, 0);
            let buf = w.into_bytes();
            let mut vui = H2645Vui::default();
            decode_port(&buf, &mut vui);
            assert_eq!(vui.colour_primaries, ep, "pri {pri}");
            assert_eq!(vui.transfer_characteristics, et, "trc {trc}");
            assert_eq!(vui.matrix_coeffs, em, "matrix {matrix}");
        }
    }

    #[test]
    fn chroma_loc() {
        // top 0..=5 -> chroma_location top+1; 6..=31 -> UNSPECIFIED.
        for (top, want) in [(0i32, 1i32), (1, 2), (5, 6), (6, 0), (31, 0)] {
            let mut w = BitWriter::new();
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 0);
            w.put(1, 1); // chroma loc present
            w.ue(top as u32);
            w.ue(top as u32);
            let buf = w.into_bytes();
            let mut vui = H2645Vui::default();
            decode_port(&buf, &mut vui);
            assert_eq!(vui.chroma_loc_info_present_flag, 1);
            assert_eq!(vui.chroma_sample_loc_type_top_field, top);
            assert_eq!(vui.chroma_sample_loc_type_bottom_field, top);
            assert_eq!(vui.chroma_location, want, "top {top}");
        }
    }

    #[test]
    fn chroma_loc_ue31_sentinel() {
        // ue(32) shares its 9-bit prefix with ue(31): get_ue_golomb_31
        // returns 31 (the C table sentinel), not 32.
        let mut w = BitWriter::new();
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 1);
        w.ue(32);
        w.ue(32);
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        decode_port(&buf, &mut vui);
        assert_eq!(vui.chroma_sample_loc_type_top_field, 31);
        assert_eq!(vui.chroma_sample_loc_type_bottom_field, 31);
        assert_eq!(vui.chroma_location, AVCHROMA_LOC_UNSPECIFIED);
    }

    #[test]
    fn chroma_loc_absent_is_left() {
        let mut w = BitWriter::new();
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0);
        w.put(1, 0); // chroma loc absent
        let buf = w.into_bytes();
        let mut vui = H2645Vui::default();
        assert_eq!(decode_port(&buf, &mut vui), 4);
        assert_eq!(vui.chroma_location, AVCHROMA_LOC_LEFT);
    }

    #[test]
    fn empty_and_edge_buffers() {
        for buf in [
            vec![],
            vec![0x00],
            vec![0xff],
            vec![0x80],
            vec![0x01],
            vec![0x00, 0x00],
            vec![0xff, 0xff, 0xff, 0xff],
        ] {
            check_diff(&buf, &format!("edge {buf:02x?}"));
        }
    }

    #[test]
    fn differential_random() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for iter in 0..4000u32 {
            let len = (next() % 48) as usize;
            let buf: Vec<u8> = (0..len).map(|_| (next() >> 24) as u8).collect();
            check_diff(&buf, &format!("rand {iter}"));
        }
    }

    #[test]
    fn differential_structured() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for iter in 0..4000u32 {
            let mut w = BitWriter::new();
            // aspect ratio
            if next() & 1 != 0 {
                w.put(1, 1);
                let idc = next() % 256;
                w.put(8, idc as u32);
                if idc == 255 {
                    w.put(16, (next() % 65536) as u32);
                    w.put(16, (next() % 65536) as u32);
                }
            } else {
                w.put(1, 0);
            }
            // overscan
            if next() & 1 != 0 {
                w.put(1, 1);
                w.put(1, (next() & 1) as u32);
            } else {
                w.put(1, 0);
            }
            // video signal
            if next() & 1 != 0 {
                w.put(1, 1);
                w.put(3, (next() % 8) as u32);
                w.put(1, (next() & 1) as u32);
                if next() & 1 != 0 {
                    w.put(1, 1);
                    w.put(8, (next() % 256) as u32);
                    w.put(8, (next() % 256) as u32);
                    w.put(8, (next() % 256) as u32);
                } else {
                    w.put(1, 0);
                }
            } else {
                w.put(1, 0);
            }
            // chroma loc (ue values across the _31 sentinel boundary)
            if next() & 1 != 0 {
                w.put(1, 1);
                w.ue((next() % 40) as u32);
                w.ue((next() % 40) as u32);
            } else {
                w.put(1, 0);
            }
            let buf = w.into_bytes();
            check_diff(&buf, &format!("struct {iter}"));
        }
    }
}
