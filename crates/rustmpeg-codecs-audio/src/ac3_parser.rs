/*
 * AC-3 parser
 * Port of `libavcodec/ac3_parser.c` (FFmpeg release/9.1).
 *
 * Differences from C are representation-level:
 * - no AVCodecParserContext/AVCodecContext integration here; this module
 *   exposes the header/sync parsing core (`Ac3HeaderInfo`, syncword scan,
 *   `ff_ac3_parse_header`, `ac3_sync`-equivalent helpers).
 * - bit reading uses `rustmpeg_bitstream::reader::GetBitContext`.
 */

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_arguments
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::ac3_channel_layout_tab::FF_AC3_CHANNEL_LAYOUT_TAB;
use crate::ac3_tables::{BITRATE_TAB, CHANNELS_TAB, FRAME_SIZE_TAB, SAMPLE_RATE_TAB};

/// `AC3_HEADER_SIZE`.
pub const AC3_HEADER_SIZE: usize = 7;

/// `AC3_PARSE_ERROR_SYNC`.
pub const AC3_PARSE_ERROR_SYNC: i32 = -0x1030c0a;
/// `AC3_PARSE_ERROR_BSID`.
pub const AC3_PARSE_ERROR_BSID: i32 = -0x2030c0a;
/// `AC3_PARSE_ERROR_SAMPLE_RATE`.
pub const AC3_PARSE_ERROR_SAMPLE_RATE: i32 = -0x3030c0a;
/// `AC3_PARSE_ERROR_FRAME_SIZE`.
pub const AC3_PARSE_ERROR_FRAME_SIZE: i32 = -0x4030c0a;
/// `AC3_PARSE_ERROR_FRAME_TYPE`.
pub const AC3_PARSE_ERROR_FRAME_TYPE: i32 = -0x5030c0a;
/// `AC3_PARSE_ERROR_CRC`.
pub const AC3_PARSE_ERROR_CRC: i32 = -0x6030c0a;
/// `AC3_PARSE_ERROR_CHANNEL_CFG`.
pub const AC3_PARSE_ERROR_CHANNEL_CFG: i32 = -0x7030c0a;
/// `AC3_PARSE_ERROR_CHANNEL_MAP`.
pub const AC3_PARSE_ERROR_CHANNEL_MAP: i32 = -0x8030c0a;

/// AC-3 channel mode: dual mono.
pub const AC3_CHMODE_DUALMONO: u8 = 0;
/// AC-3 channel mode: mono.
pub const AC3_CHMODE_MONO: u8 = 1;
/// AC-3 channel mode: stereo.
pub const AC3_CHMODE_STEREO: u8 = 2;
/// AC-3 channel mode: 2/2.
pub const AC3_CHMODE_2F2R: u8 = 4;

/// E-AC-3 frame type: independent.
pub const EAC3_FRAME_TYPE_INDEPENDENT: u8 = 0;
/// E-AC-3 frame type: dependent.
pub const EAC3_FRAME_TYPE_DEPENDENT: u8 = 1;
/// E-AC-3 frame type: AC-3 convert.
pub const EAC3_FRAME_TYPE_AC3_CONVERT: u8 = 2;
/// E-AC-3 frame type: reserved.
pub const EAC3_FRAME_TYPE_RESERVED: u8 = 3;

/// E-AC-3 reduced sample rate code.
pub const EAC3_SR_CODE_REDUCED: u8 = 3;

/// Dolby surround mode not indicated.
pub const AC3_DSURMOD_NOTINDICATED: u8 = 0;

/// `EAC3_MAX_CHANNELS`.
pub const EAC3_MAX_CHANNELS: i32 = 16;

/// `eac3_blocks`.
const EAC3_BLOCKS: [u8; 4] = [1, 2, 3, 6];

/// Table for center mix levels (Section 5.4.2.4 cmixlev).
const CENTER_LEVELS: [u8; 4] = [4, 5, 6, 5];

/// Table for surround mix levels (Section 5.4.2.5 surmixlev).
const SURROUND_LEVELS: [u8; 4] = [4, 6, 7, 6];

/// `ff_eac3_custom_channel_map_locations` (from ac3dec_data.c) as
/// (name-ish, bitmask) pairs; only the bitmask is needed for parsing.
const EAC3_CUSTOM_CHANNEL_MAP_LOCATIONS: [(i32, u64); 16] = [
    (0, 1u64 << 3),   // LFE
    (0, 1u64 << 2),   // left surround
    (0, 1u64 << 1),   // right surround
    (0, 1u64 << 0),   // center
    (0, 1u64 << 7),   // left front
    (0, 1u64 << 6),   // right front
    (0, 1u64 << 8),   // left side surround
    (0, 1u64 << 9),   // right side surround
    (0, 1u64 << 10),  // left back surround
    (0, 1u64 << 11),  // right back surround
    (0, 1u64 << 4),   // left front center
    (0, 1u64 << 5),   // right front center
    (0, 1u64 << 12),  // left back center
    (0, 1u64 << 13),  // right back center
    (0, 1u64 << 14),  // left wide
    (0, 1u64 << 15),  // right wide
];

/// Port of `AC3HeaderInfo`.
#[derive(Debug, Clone, Default)]
pub struct Ac3HeaderInfo {
    /// Sync word (16 bits).
    pub sync_word: u16,
    /// CRC-1 (AC-3 only).
    pub crc1: u16,
    /// Sample rate code.
    pub sr_code: u8,
    /// Bitstream id.
    pub bitstream_id: u8,
    /// Bitstream mode.
    pub bitstream_mode: u8,
    /// Channel mode.
    pub channel_mode: u8,
    /// LFE on.
    pub lfe_on: u8,
    /// Frame type (E-AC-3).
    pub frame_type: u8,
    /// Substream id (E-AC-3).
    pub substreamid: i32,
    /// Center mix level.
    pub center_mix_level: u8,
    /// Surround mix level.
    pub surround_mix_level: u8,
    /// Channel map present (E-AC-3 dependent stream).
    pub channel_map_present: u8,
    /// Channel map (E-AC-3 dependent stream).
    pub channel_map: u16,
    /// Number of audio blocks.
    pub num_blocks: u8,
    /// Dolby surround mode.
    pub dolby_surround_mode: u8,
    /// Dolby surround EX mode.
    pub dolby_surround_ex_mode: u8,
    /// Dolby headphone mode.
    pub dolby_headphone_mode: u8,
    /// LFE mix level exists.
    pub lfe_mix_level_exists: u8,
    /// LFE mix level.
    pub lfe_mix_level: u8,
    /// Preferred stereo downmix mode.
    pub preferred_downmix: u8,
    /// Center mix level for Lt/Rt.
    pub center_mix_level_ltrt: u8,
    /// Surround mix level for Lt/Rt.
    pub surround_mix_level_ltrt: u8,
    /// Preferred stereo downmix mode for Lo/Ro.
    pub preferred_downmix_loro: u8,
    /// Center mix level for Lo/Ro.
    pub center_mix_level_loro: u8,
    /// Surround mix level for Lo/Ro.
    pub surround_mix_level_loro: u8,
    /// E-AC-3 extension type A.
    pub eac3_extension_type_a: u8,
    /// E-AC-3 complexity index type A.
    pub complexity_index_type_a: u8,
    /// Dialog normalization, per program.
    pub dialog_normalization: [i32; 2],
    /// Compression exists, per program.
    pub compression_exists: [u8; 2],
    /// Heavy dynamic range, per program.
    pub heavy_dynamic_range: [u8; 2],
    /// Sample rate.
    pub sample_rate: i32,
    /// Bit rate.
    pub bit_rate: i32,
    /// Channels.
    pub channels: i32,
    /// Frame size.
    pub frame_size: i32,
    /// AC-3 bit rate code (AC-3 only, -1 for E-AC-3).
    pub ac3_bit_rate_code: i32,
    /// Frame size code (AC-3 only).
    pub frame_size_code: u8,
    /// Sample rate shift.
    pub sr_shift: u8,
    /// Substream info.
    pub substream_info: i32,
    /// Channel layout mask.
    pub channel_layout: u64,
}

fn sign_extend(value: i32, bits: u32) -> i32 {
    let shift = 32 - bits as i32;
    (value << shift) >> shift
}

fn av_clip(v: i32, min: i32, max: i32) -> i32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

fn av_popcount64(mut v: u64) -> i32 {
    let mut c = 0i32;
    while v != 0 {
        c += (v & 1) as i32;
        v >>= 1;
    }
    c
}

/// `ff_ac3_find_syncword()`.
#[must_use]
pub fn ff_ac3_find_syncword(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    let mut i = 1usize;
    while i < buf.len() {
        if buf[i] == 0x77 || buf[i] == 0x0B {
            if (buf[i] ^ buf[i - 1]) == (0x77 ^ 0x0B) {
                return Some(i - 1);
            } else if i + 1 < buf.len() && (buf[i] ^ buf[i + 1]) == (0x77 ^ 0x0B) {
                return Some(i);
            }
        }
        i += 2;
    }
    None
}

fn ac3_parse_header(gbc: &mut GetBitContext, hdr: &mut Ac3HeaderInfo) -> Result<(), i32> {
    for i in 0..(if hdr.channel_mode != 0 { 1 } else { 2 }) {
        hdr.dialog_normalization[i] = -(gbc.get_bits(5) as i32);
        hdr.compression_exists[i] = gbc.get_bits1() as u8;
        if hdr.compression_exists[i] != 0 {
            hdr.heavy_dynamic_range[i] = gbc.get_bits(8) as u8;
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(8); // skip language code
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(7); // skip audio production information
        }
    }

    gbc.skip_bits(2); // skip copyright bit and original bitstream bit

    if hdr.bitstream_id != 6 {
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode1
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode2
        }
    } else {
        if gbc.get_bits1() != 0 {
            hdr.preferred_downmix = gbc.get_bits(2) as u8;
            hdr.center_mix_level_ltrt = gbc.get_bits(3) as u8;
            hdr.surround_mix_level_ltrt = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
            hdr.center_mix_level = gbc.get_bits(3) as u8;
            hdr.surround_mix_level = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
        }
        if gbc.get_bits1() != 0 {
            hdr.dolby_surround_ex_mode = gbc.get_bits(2) as u8;
            hdr.dolby_headphone_mode = gbc.get_bits(2) as u8;
            gbc.skip_bits(10); // skip adconvtyp (1), xbsi2 (8), encinfo (1)
        }
    }

    if gbc.get_bits1() != 0 {
        let mut i = gbc.get_bits(6) as i32;
        loop {
            gbc.skip_bits(8);
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }

    Ok(())
}
fn eac3_parse_header(gbc: &mut GetBitContext, hdr: &mut Ac3HeaderInfo) -> Result<(), i32> {
    if hdr.frame_type == EAC3_FRAME_TYPE_RESERVED {
        return Err(AC3_PARSE_ERROR_FRAME_TYPE);
    }
    if hdr.substreamid != 0 {
        return Err(AC3_PARSE_ERROR_FRAME_TYPE);
    }

    gbc.skip_bits(5); // skip bitstream id

    for i in 0..(if hdr.channel_mode != 0 { 1 } else { 2 }) {
        hdr.dialog_normalization[i] = -(gbc.get_bits(5) as i32);
        hdr.compression_exists[i] = gbc.get_bits1() as u8;
        if hdr.compression_exists[i] != 0 {
            hdr.heavy_dynamic_range[i] = gbc.get_bits(8) as u8;
        }
    }

    if hdr.frame_type == EAC3_FRAME_TYPE_DEPENDENT {
        hdr.channel_map_present = gbc.get_bits1() as u8;
        if hdr.channel_map_present != 0 {
            let mut channel_layout: u64 = 0;
            let channel_map = gbc.get_bits(16) as u16;
            for i in 0..16 {
                if channel_map & (1u16 << (EAC3_MAX_CHANNELS as u16 - i as u16 - 1)) != 0 {
                    channel_layout |= EAC3_CUSTOM_CHANNEL_MAP_LOCATIONS[i].1;
                }
            }
            if av_popcount64(channel_layout) > EAC3_MAX_CHANNELS {
                return Err(AC3_PARSE_ERROR_CHANNEL_MAP);
            }
            hdr.channel_map = channel_map;
        }
    }

    if gbc.get_bits1() != 0 {
        if hdr.channel_mode > AC3_CHMODE_STEREO {
            hdr.preferred_downmix = gbc.get_bits(2) as u8;
            if hdr.channel_mode & 1 != 0 {
                hdr.center_mix_level_ltrt = gbc.get_bits(3) as u8;
                hdr.center_mix_level = gbc.get_bits(3) as u8;
            }
            if hdr.channel_mode & 4 != 0 {
                hdr.surround_mix_level_ltrt = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
                hdr.surround_mix_level = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
            }
        }

        if hdr.lfe_on != 0 {
            hdr.lfe_mix_level_exists = gbc.get_bits1() as u8;
            if hdr.lfe_mix_level_exists != 0 {
                hdr.lfe_mix_level = gbc.get_bits(5) as u8;
            }
        }

        if hdr.frame_type == EAC3_FRAME_TYPE_INDEPENDENT {
            for _ in 0..(if hdr.channel_mode != 0 { 1 } else { 2 }) {
                if gbc.get_bits1() != 0 {
                    gbc.skip_bits(6); // skip program scale factor
                }
            }
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(6); // skip external program scale factor
            }
            match gbc.get_bits(2) {
                1 => gbc.skip_bits(5),
                2 => gbc.skip_bits(12),
                3 => {
                    let mix_data_size = ((gbc.get_bits(5) as i32) + 2) << 3;
                    gbc.skip_bits_long(mix_data_size);
                }
                _ => {}
            }
            if hdr.channel_mode < AC3_CHMODE_STEREO {
                for _ in 0..(if hdr.channel_mode != 0 { 1 } else { 2 }) {
                    if gbc.get_bits1() != 0 {
                        gbc.skip_bits(8); // skip pan mean direction index
                        gbc.skip_bits(6); // skip reserved paninfo bits
                    }
                }
            }
            if gbc.get_bits1() != 0 {
                for blk in 0..hdr.num_blocks {
                    if hdr.num_blocks == 1 || gbc.get_bits1() != 0 {
                        gbc.skip_bits(5);
                    } else if blk == 0 {
                        // no-op, just to mirror structure
                    }
                }
            }
        }
    }

    if gbc.get_bits1() != 0 {
        hdr.bitstream_mode = gbc.get_bits(3) as u8;
        gbc.skip_bits(2); // skip copyright bit and original bitstream bit
        if hdr.channel_mode == AC3_CHMODE_STEREO {
            hdr.dolby_surround_mode = gbc.get_bits(2) as u8;
            hdr.dolby_headphone_mode = gbc.get_bits(2) as u8;
        }
        if hdr.channel_mode >= AC3_CHMODE_2F2R {
            hdr.dolby_surround_ex_mode = gbc.get_bits(2) as u8;
        }
        for _ in 0..(if hdr.channel_mode != 0 { 1 } else { 2 }) {
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(8); // skip mix level, room type, and A/D converter type
            }
        }
        if hdr.sr_code != EAC3_SR_CODE_REDUCED {
            let _ = gbc.get_bits1(); // skip source sample rate code
        }
    }

    if hdr.frame_type == EAC3_FRAME_TYPE_INDEPENDENT && hdr.num_blocks != 6 {
        let _ = gbc.get_bits1(); // skip converter synchronization flag
    }

    if hdr.frame_type == EAC3_FRAME_TYPE_AC3_CONVERT && (hdr.num_blocks == 6 || gbc.get_bits1() != 0) {
        gbc.skip_bits(6); // skip frame size code
    }

    if gbc.get_bits1() != 0 {
        let addbsil = gbc.get_bits(6) as i32;
        let mut i = 0;
        while i < addbsil + 1 {
            if i == 0 {
                gbc.skip_bits(7);
                hdr.eac3_extension_type_a = gbc.get_bits1() as u8;
                if hdr.eac3_extension_type_a != 0 {
                    hdr.complexity_index_type_a = gbc.get_bits(8) as u8;
                    i += 1;
                }
            } else {
                gbc.skip_bits(8); // skip additional bit stream info
            }
            i += 1;
        }
    }

    Ok(())
}

/// Port of `ff_ac3_parse_header()`.
pub fn ff_ac3_parse_header(gbc: &mut GetBitContext, hdr: &mut Ac3HeaderInfo) -> Result<i32, i32> {
    *hdr = Ac3HeaderInfo::default();

    hdr.sync_word = gbc.get_bits(16) as u16;
    if hdr.sync_word != 0x0B77 {
        return Err(AC3_PARSE_ERROR_SYNC);
    }

    // read ahead to bsid to distinguish between AC-3 and E-AC-3
    hdr.bitstream_id = (gbc.show_bits_long(29) & 0x1F) as u8;
    if hdr.bitstream_id > 16 {
        return Err(AC3_PARSE_ERROR_BSID);
    }

    hdr.num_blocks = 6;
    hdr.ac3_bit_rate_code = -1;

    // set default mix levels
    hdr.center_mix_level = 5; // -4.5dB
    hdr.surround_mix_level = 6; // -6.0dB

    // set default dolby surround mode
    hdr.dolby_surround_mode = AC3_DSURMOD_NOTINDICATED;

    if hdr.bitstream_id <= 10 {
        // Normal AC-3
        hdr.crc1 = gbc.get_bits(16) as u16;
        hdr.sr_code = gbc.get_bits(2) as u8;
        if hdr.sr_code == 3 {
            return Err(AC3_PARSE_ERROR_SAMPLE_RATE);
        }

        let frame_size_code = gbc.get_bits(6) as u8;
        if frame_size_code > 37 {
            return Err(AC3_PARSE_ERROR_FRAME_SIZE);
        }
        hdr.frame_size_code = frame_size_code;

        hdr.ac3_bit_rate_code = (frame_size_code >> 1) as i32;

        let _bsid = gbc.get_bits(5); // skip bsid, already got it

        hdr.bitstream_mode = gbc.get_bits(3) as u8;
        hdr.channel_mode = gbc.get_bits(3) as u8;

        if hdr.channel_mode == AC3_CHMODE_STEREO {
            hdr.dolby_surround_mode = gbc.get_bits(2) as u8;
        } else {
            if (hdr.channel_mode & 1) != 0 && hdr.channel_mode != AC3_CHMODE_MONO {
                hdr.center_mix_level = CENTER_LEVELS[gbc.get_bits(2) as usize];
            }
            if (hdr.channel_mode & 4) != 0 {
                hdr.surround_mix_level = SURROUND_LEVELS[gbc.get_bits(2) as usize];
            }
        }
        hdr.lfe_on = gbc.get_bits1() as u8;

        hdr.sr_shift = (i32::max(hdr.bitstream_id as i32, 8) - 8) as u8;
        hdr.sample_rate = SAMPLE_RATE_TAB[hdr.sr_code as usize] >> hdr.sr_shift;
        hdr.bit_rate = (BITRATE_TAB[hdr.ac3_bit_rate_code as usize] * 1000) >> hdr.sr_shift;
        hdr.channels = CHANNELS_TAB[hdr.channel_mode as usize] as i32 + hdr.lfe_on as i32;
        hdr.frame_size = FRAME_SIZE_TAB[frame_size_code as usize][hdr.sr_code as usize] as i32 * 2;
        hdr.frame_type = EAC3_FRAME_TYPE_AC3_CONVERT; // EAC3_FRAME_TYPE_INDEPENDENT;
        hdr.substreamid = 0;

        ac3_parse_header(gbc, hdr)?;
    } else {
        // Enhanced AC-3
        hdr.crc1 = 0;
        hdr.frame_type = gbc.get_bits(2) as u8;
        if hdr.frame_type == EAC3_FRAME_TYPE_RESERVED {
            return Err(AC3_PARSE_ERROR_FRAME_TYPE);
        }

        hdr.substreamid = gbc.get_bits(3) as i32;

        hdr.frame_size = ((gbc.get_bits(11) as i32) + 1) << 1;
        if hdr.frame_size < AC3_HEADER_SIZE as i32 {
            return Err(AC3_PARSE_ERROR_FRAME_SIZE);
        }

        hdr.sr_code = gbc.get_bits(2) as u8;
        if hdr.sr_code == 3 {
            let sr_code2 = gbc.get_bits(2) as u8;
            if sr_code2 == 3 {
                return Err(AC3_PARSE_ERROR_SAMPLE_RATE);
            }
            hdr.sample_rate = SAMPLE_RATE_TAB[sr_code2 as usize] / 2;
            hdr.sr_shift = 1;
        } else {
            hdr.num_blocks = EAC3_BLOCKS[gbc.get_bits(2) as usize];
            hdr.sample_rate = SAMPLE_RATE_TAB[hdr.sr_code as usize];
            hdr.sr_shift = 0;
        }

        hdr.channel_mode = gbc.get_bits(3) as u8;
        hdr.lfe_on = gbc.get_bits1() as u8;

        hdr.bit_rate = (8i64 * hdr.frame_size as i64 * hdr.sample_rate as i64
            / (hdr.num_blocks as i64 * 256)) as i32;
        hdr.channels = CHANNELS_TAB[hdr.channel_mode as usize] as i32 + hdr.lfe_on as i32;

        eac3_parse_header(gbc, hdr)?;
    }
    hdr.channel_layout = u64::from(FF_AC3_CHANNEL_LAYOUT_TAB[hdr.channel_mode as usize]);
    if hdr.lfe_on != 0 {
        hdr.channel_layout |= 1u64 << 3; // AV_CH_LOW_FREQUENCY
    }

    Ok(gbc.get_bits_count())
}
/// `avpriv_ac3_parse_header()`-equivalent: parse header from raw bytes.
/// Returns bits consumed on success.
pub fn avpriv_ac3_parse_header(buf: &[u8]) -> Result<(Ac3HeaderInfo, i32), i32> {
    let mut hdr = Ac3HeaderInfo::default();
    if buf.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut gbc = GetBitContext::init_get_bits(buf);
    let bits = ff_ac3_parse_header(&mut gbc, &mut hdr).map_err(|_| AVERROR_INVALIDDATA)?;
    Ok((hdr, bits))
}

/// `av_ac3_parse_header()`-equivalent.
/// On success returns `(bitstream_id, frame_size)`.
pub fn av_ac3_parse_header(buf: &[u8]) -> Result<(u8, u16), i32> {
    let size = usize::min(32, buf.len());
    if size == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tmp = [0u8; 32 + 64];
    tmp[..size].copy_from_slice(&buf[..size]);
    // padding already zero
    let mut gbc = GetBitContext::init_get_bits(&tmp[..size + 64]);
    let mut hdr = Ac3HeaderInfo::default();
    ff_ac3_parse_header(&mut gbc, &mut hdr).map_err(|_| AVERROR_INVALIDDATA)?;
    Ok((hdr.bitstream_id, hdr.frame_size as u16))
}

/// Port of `ac3_sync()`.
///
/// Returns `(frame_size, new_frame_start, need_next_header)` on success, or
/// 0-sized result on failure.
#[must_use]
pub fn ac3_sync(state: u64) -> Option<(i32, bool, bool)> {
    // union { uint64_t u64; uint8_t u8[8+AV_INPUT_BUFFER_PADDING_SIZE] } tmp = { av_be2ne64(state) };
    let mut tmp = [0u8; 8 + 64];
    let be = state.to_be_bytes();
    tmp[..8].copy_from_slice(&be);

    if tmp[1] == 0x77 && tmp[2] == 0x0b {
        tmp.swap(1, 2);
        tmp.swap(3, 4);
        tmp.swap(5, 6);
    }

    // init_get_bits(&gbc, tmp.u8+8-AC3_HEADER_SIZE, 54);
    let start = 8usize.saturating_sub(AC3_HEADER_SIZE);
    let mut gbc = GetBitContext::init_get_bits(&tmp[start..start + 7 + 64]);
    let mut hdr = Ac3HeaderInfo::default();
    if ff_ac3_parse_header(&mut gbc, &mut hdr).is_err() {
        return None;
    }

    let new_frame_start = hdr.frame_type != EAC3_FRAME_TYPE_DEPENDENT;
    let need_next_header = new_frame_start || (hdr.frame_type != EAC3_FRAME_TYPE_AC3_CONVERT);
    Some((hdr.frame_size, new_frame_start, need_next_header))
}
