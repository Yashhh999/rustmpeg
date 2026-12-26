/*
 * LCEVC helper functions for muxers
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavformat/lcevc.c` (pure subset).
//!
//! Ports the version-1 config-record parse path of
//! [`ff_lcvec_parse_config_record`] and the
//! [`LCEVCDecoderConfigurationRecord`] struct.
//!
//! # Scope / limits
//!
//! `ff_lcvec_parse_config_record()` in C also parses Annex B / raw NALU
//! streams by splitting H.2645-style LCEVC NALUs and rewriting them. That
//! path depends on `ff_h2645_packet_split` and `libavcodec` bitstream
//! internals not present in this crate. Only the `buf[0] == 1`
//! (already-formatted LCEVCDecoderConfigurationRecord) path is ported.
//! For non-version-1 inputs this returns `AVERROR_INVALIDDATA` only when the
//! C would also reject early (size <= 0); otherwise it returns
//! `AVERROR_PATCHWELCOME` to signal the unported NALU-parsing path.
//!
//! `ff_isom_write_lvcc()` is not ported (depends on h2645 packet split).

#![allow(clippy::doc_markdown)]

use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

use crate::bits::GetBits;

/// `LCEVCDecoderConfigurationRecord` (libavformat/lcevc.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LCEVCDecoderConfigurationRecord {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub sublevel_idc: u8,
    pub chroma_format_idc: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub processed_planes_type_flag: u8,
    pub picture_type_bit_flag: u8,
    pub field_type_bit_flag: u8,
}

/// `ff_lcvec_parse_config_record()` (libavformat/lcevc.c) -- version-1 path.
///
/// Parses an already-formatted LCEVCDecoderConfigurationRecord (`buf[0] == 1`).
///
/// Returns 0 on success, negative AVERROR on failure.
pub fn ff_lcvec_parse_config_record(
    lvcc: &mut LCEVCDecoderConfigurationRecord,
    buf: &[u8],
) -> i32 {
    if buf.is_empty() {
        return AVERROR_INVALIDDATA;
    }

    if buf[0] == 1 {
        if buf.len() < 13 {
            return AVERROR_INVALIDDATA;
        }

        let mut gb = GetBits::init_get_bits(&buf[..13]);
        // 8 bits version
        gb.skip_bits(8);
        *lvcc = LCEVCDecoderConfigurationRecord::default();
        lvcc.profile_idc = gb.get_bits(8) as u8;
        lvcc.level_idc = gb.get_bits(8) as u8;
        lvcc.chroma_format_idc = gb.get_bits(2) as u8;
        lvcc.bit_depth_luma_minus8 = gb.get_bits(3) as u8;
        lvcc.bit_depth_chroma_minus8 = gb.get_bits(3) as u8;
        gb.skip_bits(8);
        lvcc.pic_width_in_luma_samples = gb.get_bits_long(32) as u32;
        lvcc.pic_height_in_luma_samples = gb.get_bits_long(32) as u32;
        return 0;
    }

    // Annex B / raw NALU path requires ff_h2645_packet_split (libavcodec).
    AVERROR_PATCHWELCOME
}
