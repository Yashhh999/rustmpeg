//! `libavformat/codecstring.c` -- RFC 6381 / 3GPP codec strings for HLS/DASH
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_make_codec_str`] (`ff_make_codec_str`)
//! - [`av_mime_codec_str`] (`av_mime_codec_str`)
//! - the static helper `set_vp9_codec_str` and the `codecs[]` table
//! - the supporting `ff_lcvec_parse_config_record()` helper and the static
//!   `write_nalu()` from `libavformat/lcevc.c` (the only LCEVC helper
//!   `codecstring.c` calls; [`ff_lcvec_parse_config_record`] is public so the
//!   LCEVC path can be tested directly). The small LCEVC-only subset of
//!   `libavcodec/h2645_parse.c` (`ff_h2645_packet_split` /
//!   `ff_h2645_extract_rbsp` / `get_bit_length`) is reproduced privately.
//!
//! # Rust model
//!
//! * `struct AVBPrint *out` is `&mut AVBPrint`.
//! * `const AVRational *frame_rate` is `Option<AVRational>`; C `NULL` is
//!   `None` (`av_mime_codec_str` passes `&frame_rate`).
//! * `void *logctx` and `av_log()` are absent: the C warnings ("Could not
//!   find VP9 profile and/or level", "Incomplete RFC 6381 codec string for
//!   mp4v") have no output here and do not affect the return value.
//! * `par->extradata` is `Vec<u8>`; an empty vector models `NULL`
//!   extradata. Reads that C performs on the AV_INPUT_BUFFER_PADDING_SIZE
//!   zero-padded extradata tail return zero bytes here.
//! * The LCEVC `ff_lcvec_parse_config_record()` `logctx` is equally omitted.
//!   Upstream `codecstring.c` declares `LCEVCDecoderConfigurationRecord lvcc;`
//!   uninitialized before calling it; the port uses `Default::default()`
//!   (all zero). Only `profile_idc` and `level_idc` are read by
//!   `codecstring.c`, and both are the fields the parser fills.
//!
//! # Documented limits
//!
//! * `ff_h2645_packet_split()` is only ported for the LCEVC codec path: it
//!   implements Annex B start-code splitting, RBSP extraction with
//!   emulation-prevention removal and skipped-byte positions, trailing-zero
//!   trimming and the two-byte LCEVC NAL header. NALFF input (`is_nalff=0`
//!   for the LCEVC parse record) is not needed and not ported.
//! * `ff_lcvec_parse_config_record()` uses `ffio_open_null_buf()` for the
//!   discarded NAL rewrite buffer, exactly like C; the null buffer keeps
//!   position/size but discards bytes.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_AC3, AV_CODEC_ID_AV1, AV_CODEC_ID_EAC3, AV_CODEC_ID_FLAC,
    AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3,
    AV_CODEC_ID_MPEG4, AV_CODEC_ID_NONE, AV_CODEC_ID_OPUS, AV_CODEC_ID_VORBIS,
    AV_CODEC_ID_VP8, AV_CODEC_ID_VP9,
};
use rustmpeg_codec_core::codec_par::{
    AV_LEVEL_UNKNOWN, AVCodecParameters, AV_PROFILE_UNKNOWN,
};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::{AVRational, av_fourcc_make_string};

use crate::av1::{AV1SequenceParameters, ff_av1_parse_seq_header};
use crate::aviobuf::{AVIOContext, DynBuffer, ffio_open_null_buf};
use crate::bits::GetBits;
use crate::errno::EINVAL;
use crate::nal::ff_nal_unit_extract_rbsp;
use crate::vpcc::ff_isom_get_vpcc_features;

/// `MKTAG('h','v','c','1')`.
pub const MKTAG_HVC1: u32 = u32::from_le_bytes(*b"hvc1");

/// `static const struct codec_string codecs[]` (common WebM codecs that are
/// not part of RFC 6381).
const CODECS: &[(i32, &str)] = &[
    (AV_CODEC_ID_VP8, "vp8"),
    (AV_CODEC_ID_VP9, "vp9"),
    (AV_CODEC_ID_VORBIS, "vorbis"),
    (AV_CODEC_ID_OPUS, "opus"),
    (AV_CODEC_ID_FLAC, "flac"),
    (AV_CODEC_ID_NONE, ""),
];

/// Zero-padded byte read (C extradata has `AV_INPUT_BUFFER_PADDING_SIZE`
/// zero bytes past the end).
#[inline]
fn at(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

/// `AV_RB32()` over a zero-padded buffer.
fn rb32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([
        at(buf, off),
        at(buf, off + 1),
        at(buf, off + 2),
        at(buf, off + 3),
    ])
}

/// `AV_RB24()` over a zero-padded buffer.
fn rb24(buf: &[u8], off: usize) -> u32 {
    (u32::from(at(buf, off)) << 16)
        | (u32::from(at(buf, off + 1)) << 8)
        | u32::from(at(buf, off + 2))
}

/// `AV_RB16()` over a zero-padded buffer.
fn rb16(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([at(buf, off), at(buf, off + 1)])
}

// ===========================================================================
// LCEVC support (libavformat/lcevc.c + the LCEVC subset of
// libavcodec/h2645_parse.c / h2645_parse.h / lcevc_parse.h)
// ===========================================================================

/// LCEVC NAL unit type: non-IDR (libavcodec/lcevc.h).
pub const LCEVC_NON_IDR_NUT: i32 = 28;
/// LCEVC NAL unit type: IDR (libavcodec/lcevc.h).
pub const LCEVC_IDR_NUT: i32 = 29;

/// `enum` payload types (libavcodec/lcevc.h Table 19).
pub mod lcevc_payload_type {
    pub const SEQUENCE_CONFIG: u32 = 0;
    pub const GLOBAL_CONFIG: u32 = 1;
    pub const PICTURE_CONFIG: u32 = 2;
    pub const ENCODED_DATA: u32 = 3;
    pub const ENCODED_DATA_TILED: u32 = 4;
    pub const ADDITIONAL_INFO: u32 = 5;
    pub const FILLER: u32 = 6;
}

/// `typedef struct LCEVCDecoderConfigurationRecord` (libavformat/lcevc.h).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

/// `ff_lcevc_resolution_type[63]` (libavcodec/lcevctab.c).
const LCEVC_RESOLUTION_TYPE: [(u32, u32); 63] = [
    (0, 0),
    (360, 200),
    (400, 240),
    (480, 320),
    (640, 360),
    (640, 480),
    (768, 480),
    (800, 600),
    (852, 480),
    (854, 480),
    (856, 480),
    (960, 540),
    (960, 640),
    (1024, 576),
    (1024, 600),
    (1024, 768),
    (1152, 864),
    (1280, 720),
    (1280, 800),
    (1280, 1024),
    (1360, 768),
    (1366, 768),
    (1400, 1050),
    (1440, 900),
    (1600, 1200),
    (1680, 1050),
    (1920, 1080),
    (1920, 1200),
    (2048, 1080),
    (2048, 1152),
    (2048, 1536),
    (2160, 1440),
    (2560, 1440),
    (2560, 1600),
    (2560, 2048),
    (3200, 1800),
    (3200, 2048),
    (3200, 2400),
    (3440, 1440),
    (3840, 1600),
    (3840, 2160),
    (3840, 2400),
    (4096, 2160),
    (4096, 3072),
    (5120, 2880),
    (5120, 3200),
    (5120, 4096),
    (6400, 4096),
    (6400, 4800),
    (7680, 4320),
    (7680, 4800),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
];

/// `get_mb()` (libavcodec/lcevc_parse.h): up to ten 7-bit groups, MSB first.
fn get_mb(gb: &mut GetBits) -> u64 {
    let mut mb: u64 = 0;
    let mut i = 0;
    loop {
        let byte = gb.get_bits(8);
        let bits = u64::from(byte & 0x7f);
        let more = byte & 0x80;
        mb = (mb << 7) | bits;
        i += 1;
        if i == 10 || more == 0 {
            break;
        }
    }
    mb
}

/// One LCEVC NAL unit produced by the LCEVC-only `ff_h2645_packet_split`.
#[derive(Debug, Clone, Default)]
struct LcevcNal {
    /// `nal->data` / `nal->size`: unescaped RBSP bytes.
    data: Vec<u8>,
    /// `nal->raw_data` / `nal->raw_size`: raw bytes consumed (after the
    /// start code, before the next start code).
    raw_data: Vec<u8>,
    /// `nal->skipped_bytes_pos`: RBSP indices of the second zero byte of each
    /// removed `00 00 03` escape.
    skipped_bytes_pos: Vec<usize>,
    /// `nal->size_bits`.
    size_bits: i32,
    /// `nal->type`.
    type_: i32,
}

/// `ff_h2645_extract_rbsp()` for the LCEVC path (no small padding). Returns
/// `(rbsp, raw_consumed, skipped_bytes_pos)`.
fn h2645_extract_rbsp(src: &[u8]) -> (Vec<u8>, usize, Vec<usize>) {
    let mut length = src.len();
    let mut i = 0usize;

    // Locate the first 00 00 03 (escape) or 00 00 01 (start code).
    while i + 2 < length {
        if src[i] == 0 && src[i + 1] == 0 && (src[i + 2] == 3 || src[i + 2] == 1) {
            if src[i + 2] == 1 {
                // start code, so we must be past the end
                length = i;
            }
            break;
        }
        i += 1;
    }
    if i > length {
        i = length;
    }

    let mut dst: Vec<u8> = src[..i].to_vec();
    let mut si = i;
    let mut skipped = Vec::new();

    while si + 2 < length {
        // remove escapes (very rare 1:2^22)
        if src[si + 2] > 3 {
            dst.push(src[si]);
            dst.push(src[si + 1]);
            si += 2;
        } else if src[si] == 0 && src[si + 1] == 0 && src[si + 2] != 0 {
            if src[si + 2] == 3 {
                dst.push(0);
                dst.push(0);
                si += 3;
                skipped.push(dst.len() - 1);
                continue;
            } else {
                // next start code
                break;
            }
        } else {
            dst.push(src[si]);
            si += 1;
        }
    }
    while si < length {
        dst.push(src[si]);
        si += 1;
    }

    (dst, si, skipped)
}

/// `find_next_start_code()` (h2645_parse.c): bytes to skip to get just past
/// the next start code.
fn find_next_start_code(buf: &[u8], pos: usize) -> usize {
    let remaining = buf.len() - pos;
    if remaining <= 3 {
        return remaining;
    }
    let mut i = 0usize;
    while i + 3 < remaining {
        if buf[pos + i] == 0 && buf[pos + i + 1] == 0 && buf[pos + i + 2] == 1 {
            break;
        }
        i += 1;
    }
    i + 3
}

/// `get_bit_length()` (h2645_parse.c) with `min_size = 1` for LCEVC.
fn get_bit_length(nal: &LcevcNal, min_size: usize, skip_trailing_zeros: bool) -> i32 {
    let mut size = nal.data.len();
    let mut trailing_padding = 0usize;

    if skip_trailing_zeros {
        while size > 0 && nal.data[size - 1] == 0 {
            size -= 1;
        }
    }

    if size == 0 {
        return 0;
    }

    if size <= min_size {
        if nal.data.len() < min_size {
            return AVERROR_INVALIDDATA;
        }
        size = min_size;
    } else {
        let v = nal.data[size - 1];
        if v != 0 {
            trailing_padding = v.trailing_zeros() as usize + 1;
        }
    }

    if size > (i32::MAX / 8) as usize {
        return averror(crate::errno::ERANGE);
    }
    (size * 8) as i32 - trailing_padding as i32
}

/// The LCEVC-only subset of `ff_h2645_packet_split()` (Annex B, no NALFF).
fn lcevc_packet_split(buf: &[u8]) -> Result<Vec<LcevcNal>, i32> {
    let mut nals: Vec<LcevcNal> = Vec::new();
    let mut pos = 0usize;

    while buf.len() - pos >= 4 {
        // find_next_start_code(): skip to just past the next start code.
        let skip = find_next_start_code(buf, pos);
        pos += skip;

        if pos >= buf.len() {
            if !nals.is_empty() {
                return Ok(nals);
            }
            return Err(AVERROR_INVALIDDATA);
        }

        let extract_length = buf.len() - pos;
        let (data, consumed, skipped_bytes_pos) = h2645_extract_rbsp(&buf[pos..pos + extract_length]);
        let raw_data = buf[pos..pos + consumed].to_vec();
        pos += consumed;

        let mut nal = LcevcNal {
            data,
            raw_data,
            skipped_bytes_pos,
            size_bits: 0,
            type_: 0,
        };

        let mut skip_trailing_zeros = true;
        if buf.len() - pos >= 4 && rb32(buf, pos) == 0x0000_01E0 {
            skip_trailing_zeros = false;
        }
        nal.size_bits = get_bit_length(&nal, 1, skip_trailing_zeros);

        if nal.data.is_empty() || nal.size_bits <= 0 {
            continue;
        }

        let mut gb = GetBits::init_get_bits_size(&nal.data, nal.size_bits);
        if gb.get_bits1() != 0 {
            // forbidden_zero_bit
            continue;
        }
        if gb.get_bits1() != 1 {
            // forbidden_one_bit
            continue;
        }
        nal.type_ = gb.get_bits(5) as i32;
        nals.push(nal);
    }

    Ok(nals)
}

/// Write one rewritten LCEVC NAL into `pb` (the `write_nalu` static helper of
/// libavformat/lcevc.c).
fn write_lcevc_nalu(
    lvcc: &mut LCEVCDecoderConfigurationRecord,
    pb: &mut AVIOContext<DynBuffer>,
    nal: &LcevcNal,
) -> i32 {
    let start = pb.avio_tell();
    let mut sc = 0i32;
    let mut gc = 0i32;
    let mut skipped_byte_pos = 0usize;
    let mut nalu_length_final = 3i32;

    let mut gbc_pos = 0usize;
    let mut raw_pos = 0usize;

    pb.avio_wb16(0); // size placeholder
    // bytestream2_get_be16(&gbc): reads two bytes, advancing only when both exist.
    let header = if nal.data.len() >= 2 {
        let v = u16::from_be_bytes([nal.data[0], nal.data[1]]);
        gbc_pos = 2;
        v
    } else {
        0
    };
    pb.avio_wb16(u32::from(header)); // nal_unit_header
    raw_pos = raw_pos.min(nal.raw_data.len());
    raw_pos = (raw_pos + 2).min(nal.raw_data.len());

    while nal.data.len().saturating_sub(gbc_pos) > 1 && (sc == 0 || gc == 0) {
        let mut gb = GetBits::init_get_bits_size(
            &nal.data[gbc_pos..],
            ((nal.data.len() - gbc_pos) as i32) * 8,
        );

        let payload_size_type = gb.get_bits(3);
        let payload_type = gb.get_bits(5);
        let mut payload_size: u64 = u64::from(payload_size_type);
        if payload_size_type == 6 {
            return AVERROR_PATCHWELCOME;
        }
        if payload_size_type == 7 {
            payload_size = get_mb(&mut gb);
        }

        let header_bytes = (gb.get_bits_count() >> 3) as u64;
        if payload_size > (i32::MAX as u64) - header_bytes {
            return AVERROR_INVALIDDATA;
        }

        let block_size = (payload_size as i32) + (header_bytes as i32);
        let mut raw_block_size = block_size;
        if block_size >= nal.data.len().saturating_sub(gbc_pos) as i32 {
            return AVERROR_INVALIDDATA;
        }

        let block_end = gbc_pos + block_size as usize;
        while skipped_byte_pos < nal.skipped_bytes_pos.len() {
            if nal.skipped_bytes_pos[skipped_byte_pos] >= block_end {
                break;
            }
            raw_block_size += 1;
            skipped_byte_pos += 1;
        }

        match payload_type {
            lcevc_payload_type::SEQUENCE_CONFIG => {
                if sc == 0 {
                    lvcc.profile_idc = gb.get_bits(4) as u8;
                    lvcc.level_idc = gb.get_bits(4) as u8;
                    lvcc.sublevel_idc = gb.get_bits(2) as u8;

                    let rbs = raw_block_size.max(0) as usize;
                    if raw_pos + rbs > nal.raw_data.len() {
                        return AVERROR_INVALIDDATA;
                    }
                    pb.avio_write(&nal.raw_data[raw_pos..raw_pos + rbs]);
                    nalu_length_final += raw_block_size;
                    sc = 1;
                }
            }
            lcevc_payload_type::GLOBAL_CONFIG => {
                if gc == 0 {
                    lvcc.processed_planes_type_flag = gb.get_bits1() as u8;
                    let resolution_type = gb.get_bits(6);
                    gb.skip_bits1();
                    lvcc.chroma_format_idc = gb.get_bits(2) as u8;
                    gb.skip_bits(2);
                    let bit_depth = (gb.get_bits(2) as u8) * 2; // enhancement_depth_type
                    lvcc.bit_depth_luma_minus8 = bit_depth;
                    lvcc.bit_depth_chroma_minus8 = bit_depth;

                    if resolution_type < 63 {
                        lvcc.pic_width_in_luma_samples =
                            LCEVC_RESOLUTION_TYPE[resolution_type as usize].0;
                        lvcc.pic_height_in_luma_samples =
                            LCEVC_RESOLUTION_TYPE[resolution_type as usize].1;
                    } else {
                        let temporal_step_width_modifier_signalled_flag = gb.get_bits1();
                        gb.skip_bits(3);
                        let upsample_type = gb.get_bits(3);
                        let level1_filtering_signalled_flag = gb.get_bits1();
                        gb.skip_bits(4);
                        let tile_dimensions_type = gb.get_bits(2);
                        gb.skip_bits(4);
                        if lvcc.processed_planes_type_flag != 0 {
                            gb.skip_bits(8);
                        }
                        if temporal_step_width_modifier_signalled_flag != 0 {
                            gb.skip_bits(8);
                        }
                        if upsample_type == 4 {
                            gb.skip_bits_long(64);
                        }
                        if level1_filtering_signalled_flag != 0 {
                            gb.skip_bits(8);
                        }
                        if tile_dimensions_type != 0 {
                            if tile_dimensions_type == 3 {
                                gb.skip_bits_long(32);
                            }
                            gb.skip_bits(8);
                        }

                        lvcc.pic_width_in_luma_samples = gb.get_bits(16);
                        lvcc.pic_height_in_luma_samples = gb.get_bits(16);
                    }

                    if lvcc.pic_width_in_luma_samples != 0
                        && lvcc.pic_height_in_luma_samples != 0
                    {
                        let rbs = raw_block_size.max(0) as usize;
                        if raw_pos + rbs > nal.raw_data.len() {
                            return AVERROR_INVALIDDATA;
                        }
                        pb.avio_write(&nal.raw_data[raw_pos..raw_pos + rbs]);
                        nalu_length_final += raw_block_size;
                        gc = 1;
                    }
                }
            }
            lcevc_payload_type::PICTURE_CONFIG => {
                let no_enhancement_bit_flag = gb.get_bits1();
                gb.skip_bits(4);
                lvcc.picture_type_bit_flag = gb.get_bits1() as u8;
                gb.skip_bits(2);

                if no_enhancement_bit_flag == 0 {
                    gb.skip_bits(16);
                }

                lvcc.field_type_bit_flag = if lvcc.picture_type_bit_flag != 0 {
                    gb.get_bits1() as u8
                } else {
                    0
                };
            }
            lcevc_payload_type::ADDITIONAL_INFO => {
                let rbs = raw_block_size.max(0) as usize;
                if raw_pos + rbs > nal.raw_data.len() {
                    return AVERROR_INVALIDDATA;
                }
                pb.avio_write(&nal.raw_data[raw_pos..raw_pos + rbs]);
                nalu_length_final += raw_block_size;
            }
            _ => {}
        }

        gbc_pos = (gbc_pos + block_size.max(0) as usize).min(nal.data.len());
        raw_pos = (raw_pos + raw_block_size.max(0) as usize).min(nal.raw_data.len());
    }

    if sc == 0 || gc == 0 {
        return AVERROR_INVALIDDATA;
    }

    pb.avio_w8(0x80); // rbsp_alignment bits

    let end = pb.avio_tell();
    pb.avio_seek(start, 0);
    pb.avio_wb16(nalu_length_final as u32);
    pb.avio_seek(end, 0);

    0
}

/// `ff_lcvec_parse_config_record()` (libavformat/lcevc.c): parse either an
/// ISO LCEVC configuration record (first byte 1, >= 13 bytes) or Annex B
/// LCEVC NAL units into `lvcc`.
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

        let mut gb = GetBits::init_get_bits_size(&buf[..13], 13 * 8);
        *lvcc = LCEVCDecoderConfigurationRecord::default();

        gb.skip_bits(8);
        lvcc.profile_idc = gb.get_bits(8) as u8;
        lvcc.level_idc = gb.get_bits(8) as u8;
        lvcc.chroma_format_idc = gb.get_bits(2) as u8;
        lvcc.bit_depth_luma_minus8 = gb.get_bits(3) as u8;
        lvcc.bit_depth_chroma_minus8 = gb.get_bits(3) as u8;
        gb.skip_bits(8);
        lvcc.pic_width_in_luma_samples = gb.get_bits_long(32);
        lvcc.pic_height_in_luma_samples = gb.get_bits_long(32);

        return 0;
    }

    let nals = match lcevc_packet_split(buf) {
        Ok(n) => n,
        Err(e) => return e,
    };
    let mut pb = ffio_open_null_buf();
    let mut found = false;

    for nal in &nals {
        if nal.type_ == LCEVC_IDR_NUT || nal.type_ == LCEVC_NON_IDR_NUT {
            let ret = write_lcevc_nalu(lvcc, &mut pb, nal);
            if ret < 0 {
                return ret;
            }
            found = true;
        }
    }

    if !found {
        return AVERROR_INVALIDDATA;
    }

    0
}

// ===========================================================================
// codecstring.c
// ===========================================================================

/// `set_vp9_codec_str()`.
fn set_vp9_codec_str(
    par: &AVCodecParameters,
    frame_rate: Option<AVRational>,
    out: &mut rustmpeg_util::bprint::AVBPrint,
) {
    let mut vpcc = crate::vpcc::VPCC::default();
    let ret = ff_isom_get_vpcc_features(par, &[], frame_rate, &mut vpcc);
    if ret == 0 {
        out.av_bprintf(format_args!(
            "vp09.{:02}.{:02}.{:02}",
            vpcc.profile, vpcc.level, vpcc.bitdepth
        ));
    } else {
        // Default to just vp9 in case of error while finding out profile or level
        out.av_bprintf(format_args!("vp9"));
    }
}

/// `ff_make_codec_str()`: append the codec string for `par` to `out`.
/// Returns 0 or a negative AVERROR code.
pub fn ff_make_codec_str(
    par: &AVCodecParameters,
    frame_rate: Option<&AVRational>,
    out: &mut rustmpeg_util::bprint::AVBPrint,
) -> i32 {
    // common Webm codecs are not part of RFC 6381
    for &(id, str_) in CODECS {
        if id == AV_CODEC_ID_NONE {
            break;
        }
        if id == par.codec_id {
            if id == AV_CODEC_ID_VP9 {
                set_vp9_codec_str(par, frame_rate.copied(), out);
            } else {
                out.av_bprintf(format_args!("{str_}"));
            }
            return 0;
        }
    }

    if par.codec_id == AV_CODEC_ID_H264 {
        // RFC 6381
        if par.extradata.is_empty() {
            return averror(EINVAL);
        }
        let data = &par.extradata;
        let p_off;
        if rb32(data, 0) == 0x01 && (at(data, 4) & 0x1F) == 7 {
            p_off = 5;
        } else if rb24(data, 0) == 0x01 && (at(data, 3) & 0x1F) == 7 {
            p_off = 4;
        } else if at(data, 0) == 0x01 {
            // avcC
            p_off = 1;
        } else {
            return averror(EINVAL);
        }
        out.av_bprintf(format_args!(
            "avc1.{:02x}{:02x}{:02x}",
            at(data, p_off),
            at(data, p_off + 1),
            at(data, p_off + 2)
        ));
    } else if par.codec_id == AV_CODEC_ID_HEVC {
        // 3GPP TS 26.244
        let data = &par.extradata;
        let mut profile = AV_PROFILE_UNKNOWN;
        let mut profile_compatibility: u32 = AV_PROFILE_UNKNOWN as u32;
        let mut tier: u8 = 0;
        let mut level = AV_LEVEL_UNKNOWN;
        let mut constraints = String::new();

        if par.profile != AV_PROFILE_UNKNOWN {
            profile = par.profile;
        }
        if par.level != AV_LEVEL_UNKNOWN {
            level = par.level;
        }

        let mut off = 0usize;
        /* check the boundary of data which from current position is small than extradata_size */
        while !data.is_empty() && off + 19 < data.len() {
            /* get HEVC SPS NAL and seek to profile_tier_level */
            if (at(data, off) | at(data, off + 1) | at(data, off + 2)) == 0
                && at(data, off + 3) == 1
                && (at(data, off + 4) & 0x7E) == 0x42
            {
                /* skip start code + nalu header */
                let nal_off = off + 6;
                /* process by reference General NAL unit syntax */
                let remain_size = data.len() - nal_off;
                let (rbsp_buf, rbsp_size) =
                    ff_nal_unit_extract_rbsp(&data[nal_off..nal_off + remain_size], 0);
                let rbsp_size = rbsp_size as usize;
                if rbsp_size < 13 {
                    break;
                }
                /* skip sps_video_parameter_set_id u(4),
                 *      sps_max_sub_layers_minus1    u(3),
                 *  and sps_temporal_id_nesting_flag u(1)
                 *
                 * TIER represents the general_tier_flag, with 'L' indicating the flag is 0,
                 * and 'H' indicating the flag is 1
                 */
                tier = if (rbsp_buf[1] & 0x20) == 0 { b'L' } else { b'H' };
                profile = i32::from(rbsp_buf[1] & 0x1f);
                /* PROFILE_COMPATIBILITY is general_profile_compatibility_flags, but in reverse bit order,
                 * in a hexadecimal representation (leading zeroes may be omitted).
                 */
                let mut flags = u32::from_be_bytes([
                    rbsp_buf[2], rbsp_buf[3], rbsp_buf[4], rbsp_buf[5],
                ]);
                /* revise these bits to get the profile compatibility value */
                flags = ((flags & 0x5555_5555) << 1) | ((flags >> 1) & 0x5555_5555);
                flags = ((flags & 0x3333_3333) << 2) | ((flags >> 2) & 0x3333_3333);
                flags = ((flags & 0x0F0F_0F0F) << 4) | ((flags >> 4) & 0x0F0F_0F0F);
                flags = ((flags & 0x00FF_00FF) << 8) | ((flags >> 8) & 0x00FF_00FF);
                profile_compatibility = (flags << 16) | (flags >> 16);
                /* skip 8 + 8 + 32
                 * CONSTRAINTS is a hexadecimal representation of the general_constraint_indicator_flags.
                 * each byte is separated by a '.', and trailing zero bytes may be omitted.
                 * drop the trailing zero bytes refer to ISO/IEC14496-15.
                 */
                let high_nibble = rbsp_buf[7] >> 4;
                constraints = if high_nibble != 0 {
                    format!("{:02x}.{:x}", rbsp_buf[6], high_nibble)
                } else {
                    format!("{:02x}", rbsp_buf[6])
                };
                /* skip 8 + 8 + 32 + 4 + 43 + 1 bit */
                level = i32::from(rbsp_buf[12]);
                break;
            }
            off += 1;
        }
        if par.codec_tag == MKTAG_HVC1
            && profile != AV_PROFILE_UNKNOWN
            && profile_compatibility != AV_PROFILE_UNKNOWN as u32
            && tier != 0
            && level != AV_LEVEL_UNKNOWN
            && !constraints.is_empty()
        {
            out.av_bprintf(format_args!(
                "{}.{}.{:x}.{}{}.{}",
                av_fourcc_make_string(par.codec_tag),
                profile,
                profile_compatibility,
                tier as char,
                level,
                constraints
            ));
        } else {
            return averror(EINVAL);
        }
    } else if par.codec_id == AV_CODEC_ID_LCEVC {
        let mut lvcc = LCEVCDecoderConfigurationRecord::default();
        if par.extradata.is_empty() {
            return averror(EINVAL);
        }
        let err = ff_lcvec_parse_config_record(&mut lvcc, &par.extradata);
        if err < 0 {
            return err;
        }
        out.av_bprintf(format_args!("lvc1.vprf{}.vlev{}", lvcc.profile_idc, lvcc.level_idc));
    } else if par.codec_id == AV_CODEC_ID_AV1 {
        // https://aomediacodec.github.io/av1-isobmff/#codecsparam
        if par.extradata.is_empty() {
            return averror(EINVAL);
        }
        let mut seq = AV1SequenceParameters::default();
        let err = ff_av1_parse_seq_header(&mut seq, &par.extradata);
        if err < 0 {
            return err;
        }

        out.av_bprintf(format_args!(
            "av01.{:01}.{:02}{}.{:02}",
            seq.profile,
            seq.level,
            if seq.tier != 0 { "H" } else { "M" },
            seq.bitdepth
        ));
        if seq.color_description_present_flag != 0 {
            out.av_bprintf(format_args!(
                ".{:01}.{}{}{}.{:02}.{:02}.{:02}.{:01}",
                seq.monochrome,
                seq.chroma_subsampling_x,
                seq.chroma_subsampling_y,
                seq.chroma_sample_position,
                seq.color_primaries,
                seq.transfer_characteristics,
                seq.matrix_coefficients,
                seq.color_range
            ));
        }
    } else if par.codec_id == AV_CODEC_ID_MPEG4 {
        // RFC 6381
        out.av_bprintf(format_args!("mp4v.20"));
        // Unimplemented, should output ProfileLevelIndication as a decimal number
    } else if par.codec_id == AV_CODEC_ID_MP2 {
        out.av_bprintf(format_args!("mp4a.40.33"));
    } else if par.codec_id == AV_CODEC_ID_MP3 {
        out.av_bprintf(format_args!("mp4a.40.34"));
    } else if par.codec_id == AV_CODEC_ID_AAC {
        // RFC 6381
        let mut aot = 2i32;
        if par.extradata.len() >= 2 {
            aot = i32::from(par.extradata[0] >> 3);
            if aot == 31 {
                aot = i32::from((rb16(&par.extradata, 0) >> 5) & 0x3f) + 32;
            }
        } else if par.profile != AV_PROFILE_UNKNOWN {
            aot = par.profile + 1;
        }
        out.av_bprintf(format_args!("mp4a.40.{aot}"));
    } else if par.codec_id == AV_CODEC_ID_AC3 {
        out.av_bprintf(format_args!("ac-3"));
    } else if par.codec_id == AV_CODEC_ID_EAC3 {
        out.av_bprintf(format_args!("ec-3"));
    } else {
        return averror(EINVAL);
    }
    0
}

/// `av_mime_codec_str()`: `ff_make_codec_str(NULL, par, &frame_rate, out)`.
pub fn av_mime_codec_str(
    par: &AVCodecParameters,
    frame_rate: AVRational,
    out: &mut rustmpeg_util::bprint::AVBPrint,
) -> i32 {
    ff_make_codec_str(par, Some(&frame_rate), out)
}
