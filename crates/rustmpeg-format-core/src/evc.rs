//! `libavformat/evc.c` -- EVC helper functions for muxers
//! (FFmpeg release/9.1), plus the inline helpers of `libavformat/evc.h`
//! and the EVC constants of `libavcodec/evc.h` they use.
//!
//! Ported literally:
//! - [`evc_get_nalu_type`] and [`evc_read_nal_unit_length`] (`evc.h`)
//! - [`EVCDecoderConfigurationRecord`], [`EVCNALUnitArray`]
//! - [`evcc_parse_sps`] (static `evcc_parse_sps`)
//! - [`evcc_array_add_nal_unit`] (static `evcc_array_add_nal_unit`)
//! - [`evcc_init`], [`evcc_close`], [`evcc_write`]
//! - [`ff_isom_write_evcc`]
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut AVIOContext<O>`; the C `uint8_t **nalUnit`
//!   arrays own owned `Vec<u8>` copies of the referenced NAL units.
//! * `AVERROR(ENOMEM)` from `av_reallocp_array` is not modellable (`Vec`
//!   aborts on OOM), so the reallocation failure branches disappear.
//! * `ff_isom_write_evcc(pb, data, size, ...)` takes the data slice; the C
//!   `int size` is `data.len()` (inputs above `INT_MAX` are outside the C
//!   contract).
//! * `GetBitContext` is [`crate::bits::GetBits`] with checked-mode semantics;
//!   reads past the end of the passed data return zero bits like C's checked
//!   reader.
//! * `av_log(..., AV_LOG_TRACE, ...)` calls in `evcc_write` are absent (there
//!   is no log context) and have no effect on the output.
//!
//! # Documented skips
//!
//! * `av_reallocp_array()` failure paths (`AVERROR(ENOMEM)`).
//! * `av_log()` trace output in `evcc_write()`.
//!
//! # Limits
//!
//! * [`evc_get_nalu_type`] and [`evc_read_nal_unit_length`] read missing bytes
//!   past the end of their slice as zero, matching the zero-padded packet
//!   buffers the C inline helpers are called with; callers must still pass a
//!   `bits_size` consistent with the C contract.
//! * [`evcc_write`] writes at most the bytes actually stored in each
//!   [`EVCNALUnitArray::nal_unit`] entry when `nal_unit_length` is larger
//!   (C would read past the stored pointer for an inconsistent hand-built
//!   record).
//!
//! # Traps
//!
//! * `evcc_parse_sps()` validates `chroma_format_idc` and the bit depths
//!   *after* storing them in 8-bit fields, so values are truncated mod 256
//!   before the `> 3` / `> 6` checks, exactly like the C `uint8_t` fields.
//! * `pic_width_in_luma_samples` / `pic_height_in_luma_samples` are stored
//!   as `uint16_t` (truncated), and `nalUnitLength` is `uint16_t` (NAL sizes
//!   above 65535 truncate in the produced record).
//! * `ff_isom_write_evcc()` rejects input shorter than 8 bytes and passes
//!   through input whose first byte is 1 ("already evcC-formatted").
//! * `evcc_write()` rejects a record without an SPS (`sps_count == 0`) or
//!   with more than [`EVC_MAX_SPS_COUNT`] SPS NAL units, writing nothing.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names
)]

use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};

use crate::aviobuf::AVIOContext;
use crate::bits::{GetBits, get_ue_golomb_long};
use crate::errno::EINVAL;

// ---------------------------------------------------------------------------
// libavcodec/evc.h
// ---------------------------------------------------------------------------

/// `EVC_NALU_LENGTH_PREFIX_SIZE` (4 bytes).
pub const EVC_NALU_LENGTH_PREFIX_SIZE: i32 = 4;
/// `EVC_NALU_HEADER_SIZE` (2 bytes).
pub const EVC_NALU_HEADER_SIZE: i32 = 2;

/// `EVC_MAX_SPS_COUNT`.
pub const EVC_MAX_SPS_COUNT: u32 = 16;
/// `EVC_MAX_PPS_COUNT`.
pub const EVC_MAX_PPS_COUNT: u32 = 64;
/// `EVC_MAX_APS_COUNT`.
pub const EVC_MAX_APS_COUNT: u32 = 32;
/// `EVC_MAX_SH_COUNT`.
pub const EVC_MAX_SH_COUNT: u32 = 64;
/// `EVC_MAX_CPB_CNT`.
pub const EVC_MAX_CPB_CNT: u32 = 32;
/// `EVC_MAX_LUMA_PS`.
pub const EVC_MAX_LUMA_PS: u32 = 35_651_584;
/// `EVC_MAX_NUM_REF_PICS`.
pub const EVC_MAX_NUM_REF_PICS: u32 = 21;
/// `EVC_MAX_NUM_RPLS`.
pub const EVC_MAX_NUM_RPLS: u32 = 64;
/// `EVC_MAX_WIDTH`.
pub const EVC_MAX_WIDTH: u32 = 16_888;
/// `EVC_MAX_HEIGHT`.
pub const EVC_MAX_HEIGHT: u32 = 16_888;
/// `EVC_MAX_TILE_ROWS`.
pub const EVC_MAX_TILE_ROWS: u32 = 22;
/// `EVC_MAX_TILE_COLUMNS`.
pub const EVC_MAX_TILE_COLUMNS: u32 = 20;
/// `EVC_MAX_SLICE_SEGMENTS`.
pub const EVC_MAX_SLICE_SEGMENTS: u32 = 600;

// enum EVCNALUnitType
/// `EVC_NOIDR_NUT`.
pub const EVC_NOIDR_NUT: i32 = 0;
/// `EVC_IDR_NUT`.
pub const EVC_IDR_NUT: i32 = 1;
/// `EVC_RSV_VCL_NUT02`.
pub const EVC_RSV_VCL_NUT02: i32 = 2;
/// `EVC_RSV_VCL_NUT03`.
pub const EVC_RSV_VCL_NUT03: i32 = 3;
/// `EVC_RSV_VCL_NUT04`.
pub const EVC_RSV_VCL_NUT04: i32 = 4;
/// `EVC_RSV_VCL_NUT05`.
pub const EVC_RSV_VCL_NUT05: i32 = 5;
/// `EVC_RSV_VCL_NUT06`.
pub const EVC_RSV_VCL_NUT06: i32 = 6;
/// `EVC_RSV_VCL_NUT07`.
pub const EVC_RSV_VCL_NUT07: i32 = 7;
/// `EVC_RSV_VCL_NUT08`.
pub const EVC_RSV_VCL_NUT08: i32 = 8;
/// `EVC_RSV_VCL_NUT09`.
pub const EVC_RSV_VCL_NUT09: i32 = 9;
/// `EVC_RSV_VCL_NUT10`.
pub const EVC_RSV_VCL_NUT10: i32 = 10;
/// `EVC_RSV_VCL_NUT11`.
pub const EVC_RSV_VCL_NUT11: i32 = 11;
/// `EVC_RSV_VCL_NUT12`.
pub const EVC_RSV_VCL_NUT12: i32 = 12;
/// `EVC_RSV_VCL_NUT13`.
pub const EVC_RSV_VCL_NUT13: i32 = 13;
/// `EVC_RSV_VCL_NUT14`.
pub const EVC_RSV_VCL_NUT14: i32 = 14;
/// `EVC_RSV_VCL_NUT15`.
pub const EVC_RSV_VCL_NUT15: i32 = 15;
/// `EVC_RSV_VCL_NUT16`.
pub const EVC_RSV_VCL_NUT16: i32 = 16;
/// `EVC_RSV_VCL_NUT17`.
pub const EVC_RSV_VCL_NUT17: i32 = 17;
/// `EVC_RSV_VCL_NUT18`.
pub const EVC_RSV_VCL_NUT18: i32 = 18;
/// `EVC_RSV_VCL_NUT19`.
pub const EVC_RSV_VCL_NUT19: i32 = 19;
/// `EVC_RSV_VCL_NUT20`.
pub const EVC_RSV_VCL_NUT20: i32 = 20;
/// `EVC_RSV_VCL_NUT21`.
pub const EVC_RSV_VCL_NUT21: i32 = 21;
/// `EVC_RSV_VCL_NUT22`.
pub const EVC_RSV_VCL_NUT22: i32 = 22;
/// `EVC_RSV_VCL_NUT23`.
pub const EVC_RSV_VCL_NUT23: i32 = 23;
/// `EVC_SPS_NUT`.
pub const EVC_SPS_NUT: i32 = 24;
/// `EVC_PPS_NUT`.
pub const EVC_PPS_NUT: i32 = 25;
/// `EVC_APS_NUT`.
pub const EVC_APS_NUT: i32 = 26;
/// `EVC_FD_NUT`.
pub const EVC_FD_NUT: i32 = 27;
/// `EVC_SEI_NUT`.
pub const EVC_SEI_NUT: i32 = 28;
/// `EVC_RSV_NONVCL29`.
pub const EVC_RSV_NONVCL29: i32 = 29;
/// `EVC_RSV_NONVCL30`.
pub const EVC_RSV_NONVCL30: i32 = 30;
/// `EVC_RSV_NONVCL31`.
pub const EVC_RSV_NONVCL31: i32 = 31;
/// `EVC_RSV_NONVCL32`.
pub const EVC_RSV_NONVCL32: i32 = 32;
/// `EVC_RSV_NONVCL33`.
pub const EVC_RSV_NONVCL33: i32 = 33;
/// `EVC_RSV_NONVCL34`.
pub const EVC_RSV_NONVCL34: i32 = 34;
/// `EVC_RSV_NONVCL35`.
pub const EVC_RSV_NONVCL35: i32 = 35;
/// `EVC_RSV_NONVCL36`.
pub const EVC_RSV_NONVCL36: i32 = 36;
/// `EVC_RSV_NONVCL37`.
pub const EVC_RSV_NONVCL37: i32 = 37;
/// `EVC_RSV_NONVCL38`.
pub const EVC_RSV_NONVCL38: i32 = 38;
/// `EVC_RSV_NONVCL39`.
pub const EVC_RSV_NONVCL39: i32 = 39;
/// `EVC_RSV_NONVCL40`.
pub const EVC_RSV_NONVCL40: i32 = 40;
/// `EVC_RSV_NONVCL41`.
pub const EVC_RSV_NONVCL41: i32 = 41;
/// `EVC_RSV_NONVCL42`.
pub const EVC_RSV_NONVCL42: i32 = 42;
/// `EVC_RSV_NONVCL43`.
pub const EVC_RSV_NONVCL43: i32 = 43;
/// `EVC_RSV_NONVCL44`.
pub const EVC_RSV_NONVCL44: i32 = 44;
/// `EVC_RSV_NONVCL45`.
pub const EVC_RSV_NONVCL45: i32 = 45;
/// `EVC_RSV_NONVCL46`.
pub const EVC_RSV_NONVCL46: i32 = 46;
/// `EVC_RSV_NONVCL47`.
pub const EVC_RSV_NONVCL47: i32 = 47;
/// `EVC_RSV_NONVCL48`.
pub const EVC_RSV_NONVCL48: i32 = 48;
/// `EVC_RSV_NONVCL49`.
pub const EVC_RSV_NONVCL49: i32 = 49;
/// `EVC_RSV_NONVCL50`.
pub const EVC_RSV_NONVCL50: i32 = 50;
/// `EVC_RSV_NONVCL51`.
pub const EVC_RSV_NONVCL51: i32 = 51;
/// `EVC_RSV_NONVCL52`.
pub const EVC_RSV_NONVCL52: i32 = 52;
/// `EVC_RSV_NONVCL53`.
pub const EVC_RSV_NONVCL53: i32 = 53;
/// `EVC_RSV_NONVCL54`.
pub const EVC_RSV_NONVCL54: i32 = 54;
/// `EVC_RSV_NONVCL55`.
pub const EVC_RSV_NONVCL55: i32 = 55;
/// `EVC_UNSPEC_NUT56`.
pub const EVC_UNSPEC_NUT56: i32 = 56;
/// `EVC_UNSPEC_NUT57`.
pub const EVC_UNSPEC_NUT57: i32 = 57;
/// `EVC_UNSPEC_NUT58`.
pub const EVC_UNSPEC_NUT58: i32 = 58;
/// `EVC_UNSPEC_NUT59`.
pub const EVC_UNSPEC_NUT59: i32 = 59;
/// `EVC_UNSPEC_NUT60`.
pub const EVC_UNSPEC_NUT60: i32 = 60;
/// `EVC_UNSPEC_NUT61`.
pub const EVC_UNSPEC_NUT61: i32 = 61;
/// `EVC_UNSPEC_NUT62`.
pub const EVC_UNSPEC_NUT62: i32 = 62;

// enum EVCSliceType
/// `EVC_SLICE_TYPE_B`.
pub const EVC_SLICE_TYPE_B: i32 = 0;
/// `EVC_SLICE_TYPE_P`.
pub const EVC_SLICE_TYPE_P: i32 = 1;
/// `EVC_SLICE_TYPE_I`.
pub const EVC_SLICE_TYPE_I: i32 = 2;

// ---------------------------------------------------------------------------
// libavformat/evc.h
// ---------------------------------------------------------------------------

/// `static inline int evc_get_nalu_type(const uint8_t *p, int bits_size)`.
pub fn evc_get_nalu_type(p: &[u8], bits_size: i32) -> i32 {
    let mut unit_type_plus1: i32 = 0;

    if bits_size >= EVC_NALU_HEADER_SIZE {
        let first = p.first().copied().unwrap_or(0);
        // forbidden_zero_bit
        if (first & 0x80) != 0 {
            // Cannot get bitstream information. Malformed bitstream.
            return -1;
        }
        // nal_unit_type
        unit_type_plus1 = i32::from((first >> 1) & 0x3F);
    }

    unit_type_plus1 - 1
}

/// `static inline uint32_t evc_read_nal_unit_length(const uint8_t *bits, int bits_size)`.
pub fn evc_read_nal_unit_length(bits: &[u8], bits_size: i32) -> u32 {
    if bits_size >= EVC_NALU_LENGTH_PREFIX_SIZE {
        u32::from_be_bytes([
            bits.first().copied().unwrap_or(0),
            bits.get(1).copied().unwrap_or(0),
            bits.get(2).copied().unwrap_or(0),
            bits.get(3).copied().unwrap_or(0),
        ])
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// EVC decoder configuration record
// ---------------------------------------------------------------------------

/// `SPS_INDEX` (anonymous enum in evc.c).
pub const SPS_INDEX: usize = 0;
/// `PPS_INDEX`.
pub const PPS_INDEX: usize = 1;
/// `APS_INDEX`.
pub const APS_INDEX: usize = 2;
/// `SEI_INDEX`.
pub const SEI_INDEX: usize = 3;
/// `NB_ARRAYS`.
pub const NB_ARRAYS: usize = 4;

/// `typedef struct EVCNALUnitArray` (ISO/IEC 14496-15:2021 12.3.3.3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EVCNALUnitArray {
    /// When equal to 1, all NAL units of the given type are in the array.
    pub array_completeness: u8,
    /// Type of the NAL units in the array.
    pub nal_unit_type: u8,
    /// Number of NAL units of the indicated type.
    pub num_nalus: u16,
    /// Length in bytes of each NAL unit (`uint16_t *nalUnitLength`).
    pub nal_unit_length: Vec<u16>,
    /// The SPS, PPS, APS or SEI NAL units (`uint8_t **nalUnit`).
    pub nal_unit: Vec<Vec<u8>>,
}

/// `typedef struct EVCDecoderConfigurationRecord` (ISO/IEC 14496-15:2021
/// 12.3.3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EVCDecoderConfigurationRecord {
    /// 8 bits.
    pub configuration_version: u8,
    /// 8 bits.
    pub profile_idc: u8,
    /// 8 bits.
    pub level_idc: u8,
    /// 32 bits.
    pub toolset_idc_h: u32,
    /// 32 bits.
    pub toolset_idc_l: u32,
    /// 2 bits.
    pub chroma_format_idc: u8,
    /// 3 bits.
    pub bit_depth_luma_minus8: u8,
    /// 3 bits.
    pub bit_depth_chroma_minus8: u8,
    /// 16 bits.
    pub pic_width_in_luma_samples: u16,
    /// 16 bits.
    pub pic_height_in_luma_samples: u16,
    /// 2 bits.
    pub length_size_minus_one: u8,
    /// 8 bits.
    pub num_of_arrays: u8,
    /// The four NAL unit arrays (SPS, PPS, APS, SEI).
    pub arrays: [EVCNALUnitArray; NB_ARRAYS],
}

impl Default for EVCDecoderConfigurationRecord {
    fn default() -> Self {
        Self {
            configuration_version: 0,
            profile_idc: 0,
            level_idc: 0,
            toolset_idc_h: 0,
            toolset_idc_l: 0,
            chroma_format_idc: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            pic_width_in_luma_samples: 0,
            pic_height_in_luma_samples: 0,
            length_size_minus_one: 0,
            num_of_arrays: 0,
            arrays: std::array::from_fn(|_| EVCNALUnitArray::default()),
        }
    }
}

/// `static int evcc_parse_sps(const uint8_t *bs, int bs_size,
///                              EVCDecoderConfigurationRecord *evcc)`.
pub fn evcc_parse_sps(bs: &[u8], bs_size: i32, evcc: &mut EVCDecoderConfigurationRecord) -> i32 {
    // bs += EVC_NALU_HEADER_SIZE; bs_size -= EVC_NALU_HEADER_SIZE;
    let bs_size = bs_size.wrapping_sub(EVC_NALU_HEADER_SIZE);
    if !(0..=i32::MAX / 8).contains(&bs_size) {
        return averror(EINVAL);
    }
    let sps = if bs.len() >= EVC_NALU_HEADER_SIZE as usize {
        &bs[EVC_NALU_HEADER_SIZE as usize..]
    } else {
        &[]
    };
    let mut gb = GetBits::init_get_bits_size(sps, bs_size * 8);

    let sps_seq_parameter_set_id = get_ue_golomb_long(&mut gb);
    if sps_seq_parameter_set_id >= EVC_MAX_SPS_COUNT {
        return AVERROR_INVALIDDATA;
    }

    // the Baseline profile is indicated by profile_idc equal to 0
    // the Main profile is indicated by profile_idc equal to 1
    evcc.profile_idc = gb.get_bits(8) as u8;
    evcc.level_idc = gb.get_bits(8) as u8;
    evcc.toolset_idc_h = gb.get_bits_long(32);
    evcc.toolset_idc_l = gb.get_bits_long(32);

    // 0 - monochrome
    // 1 - 4:2:0
    // 2 - 4:2:2
    // 3 - 4:4:4
    evcc.chroma_format_idc = get_ue_golomb_long(&mut gb) as u8;
    if evcc.chroma_format_idc > 3 {
        return AVERROR_INVALIDDATA;
    }

    evcc.pic_width_in_luma_samples = get_ue_golomb_long(&mut gb) as u16;
    evcc.pic_height_in_luma_samples = get_ue_golomb_long(&mut gb) as u16;

    evcc.bit_depth_luma_minus8 = get_ue_golomb_long(&mut gb) as u8;
    evcc.bit_depth_chroma_minus8 = get_ue_golomb_long(&mut gb) as u8;
    // EVCDecoderConfigurationRecord can't store values > 7. Limit it to bit depth 14.
    if evcc.bit_depth_luma_minus8 > 6 || evcc.bit_depth_chroma_minus8 > 6 {
        return AVERROR_INVALIDDATA;
    }

    0
}

/// `static int evcc_array_add_nal_unit(const uint8_t *nal_buf,
///     uint32_t nal_size, uint8_t nal_type, int ps_array_completeness,
///     EVCNALUnitArray *array)`.
///
/// The C function stores the `nal_buf` pointer; the Rust model stores a copy
/// of the (at most `nal_size`) bytes. `nalUnitLength` keeps the C `uint16_t`
/// truncation of `nal_size`.
pub fn evcc_array_add_nal_unit(
    nal_buf: &[u8],
    nal_size: u32,
    nal_type: u8,
    ps_array_completeness: i32,
    array: &mut EVCNALUnitArray,
) -> i32 {
    let copy_len = (nal_size as usize).min(nal_buf.len());
    array.nal_unit.push(nal_buf[..copy_len].to_vec());
    // array->nalUnitLength[numNalus] = nal_size; (uint16_t)
    array.nal_unit_length.push(nal_size as u16);
    array.nal_unit_type = nal_type;
    array.num_nalus = array.num_nalus.wrapping_add(1);

    /*
     * When the sample entry name is 'evc1', the default and mandatory value of
     * array_completeness is 1 for arrays of all types of parameter sets, and 0
     * for all other arrays.
     */
    if i32::from(nal_type) == EVC_SPS_NUT
        || i32::from(nal_type) == EVC_PPS_NUT
        || i32::from(nal_type) == EVC_APS_NUT
    {
        array.array_completeness = ps_array_completeness as u8;
    }

    0
}

/// `static void evcc_init(EVCDecoderConfigurationRecord *evcc)`.
pub fn evcc_init(evcc: &mut EVCDecoderConfigurationRecord) {
    *evcc = EVCDecoderConfigurationRecord::default();
    evcc.configuration_version = 1;
    evcc.length_size_minus_one = 3; // 4 bytes
}

/// `static void evcc_close(EVCDecoderConfigurationRecord *evcc)`.
pub fn evcc_close(evcc: &mut EVCDecoderConfigurationRecord) {
    for array in &mut evcc.arrays {
        array.num_nalus = 0;
        array.nal_unit_length.clear();
        array.nal_unit.clear();
    }
}

/// `static int evcc_write(AVIOContext *pb, EVCDecoderConfigurationRecord *evcc)`.
pub fn evcc_write<O>(pb: &mut AVIOContext<O>, evcc: &EVCDecoderConfigurationRecord) -> i32 {
    /*
     * We need at least one SPS.
     */
    let sps_count = evcc.arrays[SPS_INDEX].num_nalus;
    if sps_count == 0 || sps_count > EVC_MAX_SPS_COUNT as u16 {
        return AVERROR_INVALIDDATA;
    }

    /* unsigned int(8) configurationVersion = 1; */
    pb.avio_w8(i32::from(evcc.configuration_version));

    /* unsigned int(8) profile_idc */
    pb.avio_w8(i32::from(evcc.profile_idc));

    /* unsigned int(8) level_idc */
    pb.avio_w8(i32::from(evcc.level_idc));

    /* unsigned int(32) toolset_idc_h */
    pb.avio_wb32(evcc.toolset_idc_h);

    /* unsigned int(32) toolset_idc_l */
    pb.avio_wb32(evcc.toolset_idc_l);

    /*
     * unsigned int(2) chroma_format_idc;
     * unsigned int(3) bit_depth_luma_minus8;
     * unsigned int(3) bit_depth_chroma_minus8;
     */
    pb.avio_w8(
        (i32::from(evcc.chroma_format_idc) << 6
            | i32::from(evcc.bit_depth_luma_minus8) << 3
            | i32::from(evcc.bit_depth_chroma_minus8))
            & 0xFF,
    );

    /* unsigned int(16) pic_width_in_luma_samples; */
    pb.avio_wb16(u32::from(evcc.pic_width_in_luma_samples));

    /* unsigned int(16) pic_height_in_luma_samples; */
    pb.avio_wb16(u32::from(evcc.pic_height_in_luma_samples));

    /*
     * unsigned int(6) reserved = '000000'b;
     * unsigned int(2) lengthSizeMinusOne;
     */
    pb.avio_w8(i32::from(evcc.length_size_minus_one & 0x3));

    /* unsigned int(8) numOfArrays; */
    pb.avio_w8(i32::from(evcc.num_of_arrays));

    for array in &evcc.arrays {
        if array.num_nalus == 0 {
            continue;
        }

        /*
         * bit(1) array_completeness;
         * unsigned int(1) reserved = 0;
         * unsigned int(6) NAL_unit_type;
         */
        pb.avio_w8(
            (i32::from(array.array_completeness) << 7 | i32::from(array.nal_unit_type) & 0x3F)
                & 0xFF,
        );

        /* unsigned int(16) numNalus; */
        pb.avio_wb16(u32::from(array.num_nalus));

        for j in 0..array.num_nalus as usize {
            let len = array.nal_unit_length.get(j).copied().unwrap_or(0);
            /* unsigned int(16) nalUnitLength; */
            pb.avio_wb16(u32::from(len));

            /* bit(8*nalUnitLength) nalUnit; */
            if let Some(nal) = array.nal_unit.get(j) {
                let n = (len as usize).min(nal.len());
                pb.avio_write(&nal[..n]);
            }
        }
    }

    0
}

/// `int ff_isom_write_evcc(AVIOContext *pb, const uint8_t *data,
///                          int size, int ps_array_completeness)`.
///
/// Writes an `evcC` decoder configuration record into `pb`. Returns 0 on
/// success or a negative `AVERROR`.
pub fn ff_isom_write_evcc<O>(
    pb: &mut AVIOContext<O>,
    data: &[u8],
    ps_array_completeness: i32,
) -> i32 {
    let size = data.len();
    let mut bytes_to_read = size as i32;
    let mut offset = 0usize;
    let mut ret;

    if size < 8 {
        /* We can't write a valid evcC from the provided data */
        return AVERROR_INVALIDDATA;
    } else if data[0] == 1 {
        /* Data is already evcC-formatted */
        pb.avio_write(data);
        return 0;
    }

    let mut evcc = EVCDecoderConfigurationRecord::default();
    evcc_init(&mut evcc);

    while bytes_to_read > EVC_NALU_LENGTH_PREFIX_SIZE {
        let nalu_size =
            evc_read_nal_unit_length(&data[offset..], EVC_NALU_LENGTH_PREFIX_SIZE) as usize;
        if nalu_size == 0 {
            break;
        }

        offset += EVC_NALU_LENGTH_PREFIX_SIZE as usize;
        bytes_to_read -= EVC_NALU_LENGTH_PREFIX_SIZE;

        if (bytes_to_read as usize) < nalu_size {
            break;
        }

        let nalu_type = evc_get_nalu_type(&data[offset..], bytes_to_read);
        if !(EVC_NOIDR_NUT..=EVC_UNSPEC_NUT62).contains(&nalu_type) {
            ret = AVERROR_INVALIDDATA;
            evcc_close(&mut evcc);
            return ret;
        }

        // @see ISO/IEC 14496-15:2021 Coding of audio-visual objects - Part 15: section 12.3.3.3
        // NAL_unit_type indicates the type of the NAL units in the following array (which shall be all of that type);
        // - it takes a value as defined in ISO/IEC 23094-1;
        // - it is restricted to take one of the values indicating a SPS, PPS, APS, or SEI NAL unit.
        let array_index = match nalu_type {
            EVC_SPS_NUT => Some(SPS_INDEX),
            EVC_PPS_NUT => Some(PPS_INDEX),
            EVC_APS_NUT => Some(APS_INDEX),
            EVC_SEI_NUT => Some(SEI_INDEX),
            _ => None,
        };

        if let Some(idx) = array_index {
            ret = evcc_array_add_nal_unit(
                &data[offset..offset + nalu_size],
                nalu_size as u32,
                nalu_type as u8,
                ps_array_completeness,
                &mut evcc.arrays[idx],
            );
            if ret < 0 {
                evcc_close(&mut evcc);
                return ret;
            }
            if evcc.arrays[idx].num_nalus == 1 {
                evcc.num_of_arrays = evcc.num_of_arrays.wrapping_add(1);
            }

            if nalu_type == EVC_SPS_NUT {
                ret = evcc_parse_sps(&data[offset..], nalu_size as i32, &mut evcc);
                if ret < 0 {
                    evcc_close(&mut evcc);
                    return ret;
                }
            }
        }

        offset += nalu_size;
        bytes_to_read -= nalu_size as i32;
    }

    ret = evcc_write(pb, &evcc);
    evcc_close(&mut evcc);
    ret
}
