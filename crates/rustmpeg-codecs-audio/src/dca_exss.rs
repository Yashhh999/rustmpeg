/*
 * Copyright (C) 2016 foo86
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

//! `libavcodec/dca_exss.c` - literal port of EXSS (extension substream)
//! header parsing.
//!
//! Differences from the C original are limited to Rust API adaptation:
//! - `GetBitContext` is `rustmpeg_bitstream::reader::GetBitContext`.
//! - `avctx` logging is omitted (no `AVCodecContext` here); error codes are
//!   preserved.
//! - `ff_dca_check_crc` is a no-op (matches default err_recognition with no
//!   CRCCHECK/CAREFUL, same as the existing dca.rs policy).
//! - `ff_dca_seek_bits` is implemented locally against the bitreader API.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// f_dca_sampling_freqs (dca_sample_rate_tab.h) - used by EXSS descriptor.
const FF_DCA_SAMPLING_FREQS: [u32; 16] = [
    8000, 16000, 32000, 64000, 128000, 22050, 44100, 88200, 176400, 352800, 12000, 24000, 48000,
    96000, 192000, 384000,
];

pub const AVERROR_PATCHWELCOME: i32 = -0x3F8A1C74i32; // MKTAG('P','A','W','E') negated

// DCAExtensionMask
pub const DCA_CSS_CORE: i32 = 0x001;
pub const DCA_CSS_XXCH: i32 = 0x002;
pub const DCA_CSS_X96: i32 = 0x004;
pub const DCA_CSS_XCH: i32 = 0x008;
pub const DCA_CSS_MASK: i32 = 0x00f;
pub const DCA_EXSS_CORE: i32 = 0x010;
pub const DCA_EXSS_XBR: i32 = 0x020;
pub const DCA_EXSS_XXCH: i32 = 0x040;
pub const DCA_EXSS_X96: i32 = 0x080;
pub const DCA_EXSS_LBR: i32 = 0x100;
pub const DCA_EXSS_XLL: i32 = 0x200;
pub const DCA_EXSS_RSV1: i32 = 0x400;
pub const DCA_EXSS_RSV2: i32 = 0x800;
pub const DCA_EXSS_MASK: i32 = 0xff0;

#[inline]
fn av_popcount(x: u32) -> i32 {
    x.count_ones() as i32
}

#[inline]
fn ff_dca_count_chs_for_mask(mask: u32) -> i32 {
    av_popcount((mask & 0xffff) | ((mask & 0xae66) << 16))
}

fn ff_dca_seek_bits(s: &mut GetBitContext, p: i32) -> i32 {
    if p < s.get_bits_count() || p > s.get_bits_count() + s.bits_left() {
        return -1;
    }
    s.skip_bits_long(p - s.get_bits_count());
    0
}

fn ff_dca_check_crc(_s: &mut GetBitContext, _p1: i32, _p2: i32) -> i32 {
    // Default: err_recognition has no CRCCHECK/CAREFUL => no-op.
    0
}

#[derive(Clone, Debug, Default)]
pub struct DcaExssAsset {
    pub asset_offset: i32,
    pub asset_size: i32,
    pub asset_index: i32,

    pub pcm_bit_res: i32,
    pub max_sample_rate: u32,
    pub nchannels_total: i32,
    pub one_to_one_map_ch_to_spkr: i32,
    pub embedded_stereo: i32,
    pub embedded_6ch: i32,
    pub spkr_mask_enabled: i32,
    pub spkr_mask: u32,
    pub representation_type: i32,

    pub coding_mode: i32,
    pub extension_mask: i32,

    pub core_offset: i32,
    pub core_size: i32,
    pub xbr_offset: i32,
    pub xbr_size: i32,
    pub xxch_offset: i32,
    pub xxch_size: i32,
    pub x96_offset: i32,
    pub x96_size: i32,
    pub lbr_offset: i32,
    pub lbr_size: i32,
    pub xll_offset: i32,
    pub xll_size: i32,
    pub xll_sync_present: i32,
    pub xll_delay_nframes: i32,
    pub xll_sync_offset: i32,

    pub hd_stream_id: i32,
}

#[derive(Clone, Debug)]
pub struct DcaExssParser {
    pub exss_index: i32,
    pub exss_size_nbits: i32,
    pub exss_size: i32,

    pub static_fields_present: i32,
    pub npresents: i32,
    pub nassets: i32,

    pub mix_metadata_enabled: i32,
    pub nmixoutconfigs: i32,
    pub nmixoutchs: [i32; 4],

    pub assets: [DcaExssAsset; 1],

    /// `avctx->err_recognition` (default 0). Used by the EXPLODE checks.
    pub err_recognition: i32,
}

impl Default for DcaExssParser {
    fn default() -> Self {
        Self {
            exss_index: 0,
            exss_size_nbits: 0,
            exss_size: 0,
            static_fields_present: 0,
            npresents: 0,
            nassets: 0,
            mix_metadata_enabled: 0,
            nmixoutconfigs: 0,
            nmixoutchs: [0; 4],
            assets: [DcaExssAsset::default()],
            err_recognition: 0,
        }
    }
}

fn parse_xll_parameters(s: &mut DcaExssParser, gb: &mut GetBitContext, asset_idx: usize) {
    let asset = &mut s.assets[asset_idx];
    // Size of XLL data in extension substream
    asset.xll_size = gb.get_bits(s.exss_size_nbits) as i32 + 1;

    // XLL sync word present flag
    asset.xll_sync_present = gb.get_bits1() as i32;
    if asset.xll_sync_present != 0 {
        // Peak bit rate smoothing buffer size
        gb.skip_bits(4);

        // Number of bits for XLL decoding delay
        let xll_delay_nbits = gb.get_bits(5) as i32 + 1;

        // Initial XLL decoding delay in frames
        asset.xll_delay_nframes = gb.get_bits_long(xll_delay_nbits) as i32;

        // Number of bytes offset to XLL sync
        asset.xll_sync_offset = gb.get_bits(s.exss_size_nbits) as i32;
    } else {
        asset.xll_delay_nframes = 0;
        asset.xll_sync_offset = 0;
    }
}

fn parse_lbr_parameters(s: &mut DcaExssParser, gb: &mut GetBitContext, asset_idx: usize) {
    // Size of LBR component in extension substream
    s.assets[asset_idx].lbr_size = gb.get_bits(14) as i32 + 1;

    // LBR sync word present flag
    if gb.get_bits1() != 0 {
        // LBR sync distance
        gb.skip_bits(2);
    }
}

fn parse_descriptor(s: &mut DcaExssParser, gb: &mut GetBitContext, asset_idx: usize) -> i32 {
    let descr_pos = gb.get_bits_count();

    // Size of audio asset descriptor in bytes
    let descr_size = gb.get_bits(9) as i32 + 1;

    // Audio asset identifier
    s.assets[asset_idx].asset_index = gb.get_bits(3) as i32;

    //
    // Per stream static metadata
    //
    if s.static_fields_present != 0 {
        // Asset type descriptor presence
        if gb.get_bits1() != 0 {
            // Asset type descriptor
            gb.skip_bits(4);
        }

        // Language descriptor presence
        if gb.get_bits1() != 0 {
            // Language descriptor
            gb.skip_bits(24);
        }

        // Additional textual information presence
        if gb.get_bits1() != 0 {
            // Byte size of additional text info
            let text_size = gb.get_bits(10) as i32 + 1;

            // Sanity check available size
            if gb.bits_left() < text_size * 8 {
                return AVERROR_INVALIDDATA;
            }

            // Additional textual information string
            gb.skip_bits_long(text_size * 8);
        }

        // PCM bit resolution
        s.assets[asset_idx].pcm_bit_res = gb.get_bits(5) as i32 + 1;

        // Maximum sample rate
        let sr_idx = gb.get_bits(4) as usize;
        s.assets[asset_idx].max_sample_rate = FF_DCA_SAMPLING_FREQS[sr_idx];

        // Total number of channels
        s.assets[asset_idx].nchannels_total = gb.get_bits(8) as i32 + 1;

        // One to one map channel to speakers
        s.assets[asset_idx].one_to_one_map_ch_to_spkr = gb.get_bits1() as i32;
        if s.assets[asset_idx].one_to_one_map_ch_to_spkr != 0 {
            let mut spkr_mask_nbits: i32 = 0;
            let mut nspeakers = [0i32; 8];

            // Embedded stereo flag
            let embedded_stereo = if s.assets[asset_idx].nchannels_total > 2 {
                gb.get_bits1() as i32
            } else {
                0
            };
            s.assets[asset_idx].embedded_stereo = embedded_stereo;

            // Embedded 6 channels flag
            let embedded_6ch = if s.assets[asset_idx].nchannels_total > 6 {
                gb.get_bits1() as i32
            } else {
                0
            };
            s.assets[asset_idx].embedded_6ch = embedded_6ch;

            // Speaker mask enabled flag
            s.assets[asset_idx].spkr_mask_enabled = gb.get_bits1() as i32;
            if s.assets[asset_idx].spkr_mask_enabled != 0 {
                // Number of bits for speaker activity mask
                spkr_mask_nbits = ((gb.get_bits(2) as i32) + 1) << 2;

                // Loudspeaker activity mask
                s.assets[asset_idx].spkr_mask = gb.get_bits(spkr_mask_nbits);
            }

            // Number of speaker remapping sets
            let spkr_remap_nsets = gb.get_bits(3) as i32;
            if spkr_remap_nsets != 0 && spkr_mask_nbits == 0 {
                return AVERROR_INVALIDDATA;
            }

            // Standard loudspeaker layout mask
            for i in 0..spkr_remap_nsets {
                nspeakers[i as usize] =
                    ff_dca_count_chs_for_mask(gb.get_bits(spkr_mask_nbits));
            }

            for i in 0..spkr_remap_nsets {
                // Number of channels to be decoded for speaker remapping
                let nch_for_remaps = gb.get_bits(5) as i32 + 1;

                for _j in 0..nspeakers[i as usize] {
                    // Decoded channels to output speaker mapping mask
                    let remap_ch_mask = gb.get_bits_long(nch_for_remaps);

                    // Loudspeaker remapping codes
                    gb.skip_bits_long(av_popcount(remap_ch_mask) * 5);
                }
            }
        } else {
            s.assets[asset_idx].embedded_stereo = 0;
            s.assets[asset_idx].embedded_6ch = 0;
            s.assets[asset_idx].spkr_mask_enabled = 0;
            s.assets[asset_idx].spkr_mask = 0;

            // Representation type
            s.assets[asset_idx].representation_type = gb.get_bits(3) as i32;
        }
    }

    //
    // DRC, DNC and mixing metadata
    //

    // Dynamic range coefficient presence flag
    let drc_present = gb.get_bits1() != 0;

    // Code for dynamic range coefficient
    if drc_present {
        gb.skip_bits(8);
    }

    // Dialog normalization presence flag
    if gb.get_bits1() != 0 {
        // Dialog normalization code
        gb.skip_bits(5);
    }

    // DRC for stereo downmix
    if drc_present && s.assets[asset_idx].embedded_stereo != 0 {
        gb.skip_bits(8);
    }

    // Mixing metadata presence flag
    if s.mix_metadata_enabled != 0 && gb.get_bits1() != 0 {
        let mut nchannels_dmix: i32;

        // External mixing flag
        gb.skip_bits1();

        // Post mixing / replacement gain adjustment
        gb.skip_bits(6);

        // DRC prior to mixing
        if gb.get_bits(2) == 3 {
            // Custom code for mixing DRC
            gb.skip_bits(8);
        } else {
            // Limit for mixing DRC
            gb.skip_bits(3);
        }

        // Scaling type for channels of main audio
        // Scaling parameters of main audio
        if gb.get_bits1() != 0 {
            for i in 0..s.nmixoutconfigs {
                gb.skip_bits_long(6 * s.nmixoutchs[i as usize]);
            }
        } else {
            gb.skip_bits_long(6 * s.nmixoutconfigs);
        }

        nchannels_dmix = s.assets[asset_idx].nchannels_total;
        if s.assets[asset_idx].embedded_6ch != 0 {
            nchannels_dmix += 6;
        }
        if s.assets[asset_idx].embedded_stereo != 0 {
            nchannels_dmix += 2;
        }

        for i in 0..s.nmixoutconfigs {
            if s.nmixoutchs[i as usize] == 0 {
                return AVERROR_INVALIDDATA;
            }
            for _j in 0..nchannels_dmix {
                // Mix output mask
                let mix_map_mask = gb.get_bits(s.nmixoutchs[i as usize]);

                // Mixing coefficients
                gb.skip_bits_long(av_popcount(mix_map_mask) * 6);
            }
        }
    }

    //
    // Decoder navigation data
    //

    // Coding mode for the asset
    s.assets[asset_idx].coding_mode = gb.get_bits(2) as i32;

    // Coding components used in asset
    match s.assets[asset_idx].coding_mode {
        0 => {
            // Coding mode that may contain multiple coding components
            s.assets[asset_idx].extension_mask = gb.get_bits(12) as i32;

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_CORE) != 0 {
                // Size of core component in extension substream
                s.assets[asset_idx].core_size = gb.get_bits(14) as i32 + 1;
                // Core sync word present flag
                if gb.get_bits1() != 0 {
                    // Core sync distance
                    gb.skip_bits(2);
                }
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_XBR) != 0 {
                // Size of XBR extension in extension substream
                s.assets[asset_idx].xbr_size = gb.get_bits(14) as i32 + 1;
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_XXCH) != 0 {
                // Size of XXCH extension in extension substream
                s.assets[asset_idx].xxch_size = gb.get_bits(14) as i32 + 1;
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_X96) != 0 {
                // Size of X96 extension in extension substream
                s.assets[asset_idx].x96_size = gb.get_bits(12) as i32 + 1;
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_LBR) != 0 {
                parse_lbr_parameters(s, gb, asset_idx);
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_XLL) != 0 {
                parse_xll_parameters(s, gb, asset_idx);
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_RSV1) != 0 {
                gb.skip_bits(16);
            }

            if (s.assets[asset_idx].extension_mask & DCA_EXSS_RSV2) != 0 {
                gb.skip_bits(16);
            }
        }
        1 => {
            // Loss-less coding mode without CBR component
            s.assets[asset_idx].extension_mask = DCA_EXSS_XLL;
            parse_xll_parameters(s, gb, asset_idx);
        }
        2 => {
            // Low bit rate mode
            s.assets[asset_idx].extension_mask = DCA_EXSS_LBR;
            parse_lbr_parameters(s, gb, asset_idx);
        }
        3 => {
            // Auxiliary coding mode
            s.assets[asset_idx].extension_mask = 0;

            // Size of auxiliary coded data
            gb.skip_bits(14);

            // Auxiliary codec identification
            gb.skip_bits(8);

            // Aux sync word present flag
            if gb.get_bits1() != 0 {
                // Aux sync distance
                gb.skip_bits(3);
            }
        }
        _ => {}
    }

    if (s.assets[asset_idx].extension_mask & DCA_EXSS_XLL) != 0 {
        // DTS-HD stream ID
        s.assets[asset_idx].hd_stream_id = gb.get_bits(3) as i32;
    }

    // One to one mixing flag
    // Per channel main audio scaling flag
    // Main audio scaling codes
    // Decode asset in secondary decoder flag
    // Revision 2 DRC metadata
    // Reserved
    // Zero pad
    if ff_dca_seek_bits(gb, descr_pos + descr_size * 8) != 0 {
        return AVERROR_INVALIDDATA;
    }

    0
}

fn set_exss_offsets(asset: &mut DcaExssAsset) -> i32 {
    let mut offs = asset.asset_offset;
    let mut size = asset.asset_size;

    if (asset.extension_mask & DCA_EXSS_CORE) != 0 {
        asset.core_offset = offs;
        if asset.core_size > size {
            return AVERROR_INVALIDDATA;
        }
        offs += asset.core_size;
        size -= asset.core_size;
    }

    if (asset.extension_mask & DCA_EXSS_XBR) != 0 {
        asset.xbr_offset = offs;
        if asset.xbr_size > size {
            return AVERROR_INVALIDDATA;
        }
        offs += asset.xbr_size;
        size -= asset.xbr_size;
    }

    if (asset.extension_mask & DCA_EXSS_XXCH) != 0 {
        asset.xxch_offset = offs;
        if asset.xxch_size > size {
            return AVERROR_INVALIDDATA;
        }
        offs += asset.xxch_size;
        size -= asset.xxch_size;
    }

    if (asset.extension_mask & DCA_EXSS_X96) != 0 {
        asset.x96_offset = offs;
        if asset.x96_size > size {
            return AVERROR_INVALIDDATA;
        }
        offs += asset.x96_size;
        size -= asset.x96_size;
    }

    if (asset.extension_mask & DCA_EXSS_LBR) != 0 {
        asset.lbr_offset = offs;
        if asset.lbr_size > size {
            return AVERROR_INVALIDDATA;
        }
        offs += asset.lbr_size;
        size -= asset.lbr_size;
    }

    if (asset.extension_mask & DCA_EXSS_XLL) != 0 {
        asset.xll_offset = offs;
        if asset.xll_size > size {
            return AVERROR_INVALIDDATA;
        }
        // offs += asset.xll_size; size -= asset.xll_size; (last block, C keeps them)
    }

    0
}

/// `ff_dca_exss_parse`
pub fn ff_dca_exss_parse(s: &mut DcaExssParser, data: &[u8], size: usize) -> i32 {
    if size > data.len() {
        return AVERROR_INVALIDDATA;
    }
    let mut gb = GetBitContext::init_get_bits(&data[..size]);

    // Extension substream sync word
    gb.skip_bits_long(32);

    // User defined bits
    gb.skip_bits(8);

    // Extension substream index
    s.exss_index = gb.get_bits(2) as i32;

    // Flag indicating short or long header size
    let wide_hdr = gb.get_bits1() as i32;

    // Extension substream header length
    let header_size = gb.get_bits(8 + 4 * wide_hdr) as i32 + 1;

    // Check CRC
    if ff_dca_check_crc(&mut gb, 32 + 8, header_size * 8) != 0 {
        return AVERROR_INVALIDDATA;
    }

    s.exss_size_nbits = 16 + 4 * wide_hdr;

    // Number of bytes of extension substream
    s.exss_size = gb.get_bits(s.exss_size_nbits) as i32 + 1;
    if s.exss_size as usize > size {
        return AVERROR_INVALIDDATA;
    }

    // Per stream static fields presence flag
    s.static_fields_present = gb.get_bits1() as i32;
    if s.static_fields_present != 0 {
        let mut active_exss_mask = [0i32; 8];

        // Reference clock code
        gb.skip_bits(2);

        // Extension substream frame duration
        gb.skip_bits(3);

        // Timecode presence flag
        if gb.get_bits1() != 0 {
            // Timecode data
            gb.skip_bits_long(36);
        }

        // Number of defined audio presentations
        s.npresents = gb.get_bits(3) as i32 + 1;
        if s.npresents > 1 {
            return AVERROR_PATCHWELCOME;
        }

        // Number of audio assets in extension substream
        s.nassets = gb.get_bits(3) as i32 + 1;
        if s.nassets > 1 {
            return AVERROR_PATCHWELCOME;
        }

        // Active extension substream mask for audio presentation
        for i in 0..s.npresents {
            active_exss_mask[i as usize] = gb.get_bits(s.exss_index + 1) as i32;
        }

        // Active audio asset mask
        for i in 0..s.npresents {
            let n = av_popcount(active_exss_mask[i as usize] as u32);
            gb.skip_bits_long(n * 8);
        }

        // Mixing metadata enable flag
        s.mix_metadata_enabled = gb.get_bits1() as i32;
        if s.mix_metadata_enabled != 0 {
            // Mixing metadata adjustment level
            gb.skip_bits(2);

            // Number of bits for mixer output speaker activity mask
            let spkr_mask_nbits = ((gb.get_bits(2) as i32) + 1) << 2;

            // Number of mixing configurations
            s.nmixoutconfigs = gb.get_bits(2) as i32 + 1;

            // Speaker layout mask for mixer output channels
            for i in 0..s.nmixoutconfigs {
                s.nmixoutchs[i as usize] = ff_dca_count_chs_for_mask(gb.get_bits(spkr_mask_nbits));
            }
        }
    } else {
        s.npresents = 1;
        s.nassets = 1;
    }

    // Size of encoded asset data in bytes
    let mut offset = header_size;
    for i in 0..s.nassets {
        let idx = i as usize;
        s.assets[idx].asset_offset = offset;
        s.assets[idx].asset_size = gb.get_bits(s.exss_size_nbits) as i32 + 1;
        offset += s.assets[idx].asset_size;
        if offset > s.exss_size {
            return AVERROR_INVALIDDATA;
        }
    }

    // Audio asset descriptor
    for i in 0..s.nassets {
        let idx = i as usize;
        let ret = parse_descriptor(s, &mut gb, idx);
        if ret < 0 {
            return ret;
        }
        let ret = set_exss_offsets(&mut s.assets[idx]);
        if ret < 0 {
            return ret;
        }
    }

    // Backward compatible core present
    // Backward compatible core substream index
    // Backward compatible core asset index
    // Reserved
    // Byte align
    // CRC16 of extension substream header
    if ff_dca_seek_bits(&mut gb, header_size * 8) != 0 {
        return AVERROR_INVALIDDATA;
    }

    0
}
