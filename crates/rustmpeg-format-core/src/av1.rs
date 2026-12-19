//! `libavformat/av1.c` -- AV1 helper functions for muxers (FFmpeg
//! release/9.1), plus the `libavcodec/av1_parse.h` / `libavcodec/av1.h`
//! helpers it uses.
//!
//! Ported literally:
//! - `parse_obu_header` (av1_parse.h) as [`parse_obu_header`]
//! - `get_obu_bit_length` (av1_parse.h) as [`get_obu_bit_length`]
//! - `av1_filter_obus`, [`ff_av1_filter_obus`], [`ff_av1_filter_obus_buf`]
//! - `uvlc`, `parse_color_config`, `parse_sequence_header`,
//!   [`ff_av1_parse_seq_header`]
//! - [`ff_isom_write_av1c`]
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut AVIOContext<O>`; a NULL `pb` is `None`.
//! * `ff_av1_filter_obus_buf`'s `uint8_t **out` / `int *size` / `int *offset`
//!   are [`Av1FilteredBuffer`]: `data` is the C `*out` pointer (borrowed input
//!   when `offset >= 0`, otherwise the allocated filtered buffer with
//!   `AV_INPUT_BUFFER_PADDING_SIZE` zero padding), `size` is `*size` and
//!   `offset` is `*offset`.
//! * `GetBitContext` lives in [`crate::bits`]; `get_leb128` is
//!   [`crate::bits::get_leb128`].
//! * `memset(seq_params, 0, ...)` is `AV1SequenceParameters::default()`.
//!
//! # Documented skips
//!
//! * `ff_av1_framerate` is declared in `av1_parse.h` but defined elsewhere
//!   (not in `av1.c`).
//! * `AVERROR(ENOMEM)` from `av_malloc` is not modellable (`Vec` aborts on
//!   OOM); the corresponding error path disappears.
//!
//! # Limits
//!
//! * The C code takes `int size`; the ports take slices, so callers with more
//!   than `INT_MAX` bytes are outside the C contract as well. The filter's
//!   byte offset is a C `int` (`off`), so positions past `INT_MAX` truncate
//!   exactly like the C cast.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::struct_field_names
)]

use std::borrow::Cow;

use rustmpeg_util::csp::{
    AVCOL_PRI_BT709, AVCOL_PRI_UNSPECIFIED, AVCOL_SPC_RGB, AVCOL_SPC_UNSPECIFIED,
    AVCOL_TRC_IEC61966_2_1, AVCOL_TRC_UNSPECIFIED,
};
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::aviobuf::{AVIOContext, avio_close_dyn_buf, avio_get_dyn_buf, avio_open_dyn_buf};
use crate::bits::{GetBits, get_leb128};
use crate::errno::ERANGE;

// ---------------------------------------------------------------------------
// libavcodec/av1.h OBU types
// ---------------------------------------------------------------------------

/// `AV1_OBU_SEQUENCE_HEADER`.
pub const AV1_OBU_SEQUENCE_HEADER: i32 = 1;
/// `AV1_OBU_TEMPORAL_DELIMITER`.
pub const AV1_OBU_TEMPORAL_DELIMITER: i32 = 2;
/// `AV1_OBU_FRAME_HEADER`.
pub const AV1_OBU_FRAME_HEADER: i32 = 3;
/// `AV1_OBU_TILE_GROUP`.
pub const AV1_OBU_TILE_GROUP: i32 = 4;
/// `AV1_OBU_METADATA`.
pub const AV1_OBU_METADATA: i32 = 5;
/// `AV1_OBU_FRAME`.
pub const AV1_OBU_FRAME: i32 = 6;
/// `AV1_OBU_REDUNDANT_FRAME_HEADER`.
pub const AV1_OBU_REDUNDANT_FRAME_HEADER: i32 = 7;
/// `AV1_OBU_TILE_LIST`.
pub const AV1_OBU_TILE_LIST: i32 = 8;
/// `AV1_OBU_PADDING`.
pub const AV1_OBU_PADDING: i32 = 15;

/// `MAX_OBU_HEADER_SIZE` = 2 + 8.
pub const MAX_OBU_HEADER_SIZE: usize = 10;

/// `AV1SequenceParameters` (libavformat/av1.h).
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AV1SequenceParameters {
    pub profile: u8,
    pub level: u8,
    pub tier: u8,
    pub bitdepth: u8,
    pub monochrome: u8,
    pub chroma_subsampling_x: u8,
    pub chroma_subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub color_description_present_flag: u8,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: u8,
}

/// Decoded OBU header (`parse_obu_header` out-parameters + return value).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObuHeader {
    /// `*obu_size`.
    pub obu_size: i64,
    /// `*start_pos`.
    pub start_pos: i32,
    /// `*type`.
    pub type_: i32,
    /// `*temporal_id`.
    pub temporal_id: i32,
    /// `*spatial_id`.
    pub spatial_id: i32,
    /// Return value: total OBU size (header + payload).
    pub size: i32,
}

/// `parse_obu_header()` (libavcodec/av1_parse.h).
///
/// Returns `AVERROR_INVALIDDATA` where the C returns it (forbidden bit,
/// truncated header, payload past the buffer).
pub fn parse_obu_header(buf: &[u8], buf_size: i32) -> Result<ObuHeader, i32> {
    // init_get_bits8() rejects negative sizes.
    if buf_size < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let n = (buf_size as usize).min(MAX_OBU_HEADER_SIZE).min(buf.len());
    let mut gb = GetBits::init_get_bits(&buf[..n]);

    if gb.get_bits1() != 0 {
        // obu_forbidden_bit
        return Err(AVERROR_INVALIDDATA);
    }

    let type_ = gb.get_bits(4) as i32;
    let extension_flag = gb.get_bits1() != 0;
    let has_size_flag = gb.get_bits1() != 0;
    gb.skip_bits1(); // obu_reserved_1bit

    let (temporal_id, spatial_id) = if extension_flag {
        let temporal_id = gb.get_bits(3) as i32;
        let spatial_id = gb.get_bits(2) as i32;
        gb.skip_bits(3); // extension_header_reserved_3bits
        (temporal_id, spatial_id)
    } else {
        (0, 0)
    };

    let obu_size = if has_size_flag {
        get_leb128(&mut gb)
    } else {
        i64::from(buf_size - 1 - i32::from(extension_flag))
    };

    if gb.get_bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let start_pos = gb.get_bits_count() / 8;
    let size = obu_size + i64::from(start_pos);
    if size > i64::from(buf_size) {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(ObuHeader {
        obu_size,
        start_pos,
        type_,
        temporal_id,
        spatial_id,
        size: size as i32,
    })
}

/// `get_obu_bit_length()` (libavcodec/av1_parse.h): payload bits excluding
/// trailing one bit and padding, or `AVERROR(ERANGE)` on overflow.
pub fn get_obu_bit_length(buf: &[u8], size: i32, type_: i32) -> i32 {
    let mut size = size;

    // There are no trailing bits on these.
    if type_ == AV1_OBU_TILE_GROUP || type_ == AV1_OBU_TILE_LIST || type_ == AV1_OBU_FRAME {
        if size > i32::MAX / 8 {
            return -ERANGE;
        }
        return size * 8;
    }

    while size > 0 && buf[(size - 1) as usize] == 0 {
        size -= 1;
    }

    if size == 0 {
        return 0;
    }

    let v = buf[(size - 1) as usize];

    if size > i32::MAX / 8 {
        return -ERANGE;
    }
    size *= 8;

    // Remove the trailing_one_bit and following trailing zeros.
    if v != 0 {
        size -= i32::from(v.trailing_zeros() as u8) + 1;
    }

    size
}

// ---------------------------------------------------------------------------
// OBU filtering
// ---------------------------------------------------------------------------

enum FilterState {
    StartNotFound,
    StartFound,
    EndFound,
    OffsetImpossible,
}

/// `av1_filter_obus()`: strip out OBUs not meant for ISOBMFF sample data.
///
/// `pb == None` models the C NULL context (count only). `offset` is the
/// optional `int *offset` out-parameter.
fn av1_filter_obus<O>(
    mut pb: Option<&mut AVIOContext<O>>,
    buf: &[u8],
    offset: Option<&mut i32>,
) -> i32 {
    let mut state = FilterState::StartNotFound;
    let mut off: i32 = 0;
    let mut size: i32 = 0;
    let mut pos: usize = 0;

    while pos < buf.len() {
        let hdr = match parse_obu_header(&buf[pos..], (buf.len() - pos) as i32) {
            Ok(h) => h,
            Err(e) => return e,
        };
        let len = hdr.size as usize;

        match hdr.type_ {
            AV1_OBU_TEMPORAL_DELIMITER
            | AV1_OBU_REDUNDANT_FRAME_HEADER
            | AV1_OBU_TILE_LIST
            | AV1_OBU_PADDING => {
                if matches!(state, FilterState::StartFound) {
                    state = FilterState::EndFound;
                }
            }
            _ => {
                if matches!(state, FilterState::StartNotFound) {
                    off = pos as i32;
                    state = FilterState::StartFound;
                } else if matches!(state, FilterState::EndFound) {
                    state = FilterState::OffsetImpossible;
                }
                if let Some(pb) = pb.as_mut() {
                    pb.avio_write(&buf[pos..pos + len]);
                }
                size = size.wrapping_add(len as i32);
            }
        }
        pos += len;
    }

    if let Some(offset) = offset {
        *offset = if matches!(state, FilterState::OffsetImpossible) {
            -1
        } else {
            off
        };
    }

    size
}

/// `ff_av1_filter_obus()`.
pub fn ff_av1_filter_obus<O>(pb: &mut AVIOContext<O>, buf: &[u8]) -> i32 {
    av1_filter_obus(Some(pb), buf, None)
}

/// Result of [`ff_av1_filter_obus_buf`]: the C `*out` / `*size` / `*offset`
/// triple. `data` is borrowed from the input exactly when `offset >= 0`
/// (the C zero-copy case).
#[derive(Debug, Clone)]
pub struct Av1FilteredBuffer<'a> {
    pub data: Cow<'a, [u8]>,
    pub size: i32,
    pub offset: i32,
}

/// `ff_av1_filter_obus_buf()`.
pub fn ff_av1_filter_obus_buf(input: &[u8]) -> Result<Av1FilteredBuffer<'_>, i32> {
    let mut off: i32 = 0;
    let len = av1_filter_obus::<()>(None, input, Some(&mut off));
    if len < 0 {
        return Err(len);
    }
    if off >= 0 {
        return Ok(Av1FilteredBuffer {
            data: Cow::Borrowed(input),
            size: len,
            offset: off,
        });
    }

    let mut pb = avio_open_dyn_buf();
    let ret = av1_filter_obus(Some(&mut pb), input, None);
    debug_assert_eq!(ret, len);
    let (size, data) = avio_close_dyn_buf(pb);
    Ok(Av1FilteredBuffer {
        data: Cow::Owned(data),
        size,
        offset: 0,
    })
}

// ---------------------------------------------------------------------------
// Sequence header parsing
// ---------------------------------------------------------------------------

/// `uvlc()`: skip a universal variable-length code.
fn uvlc(gb: &mut GetBits) {
    let mut leading_zeros = 0;
    while leading_zeros < 32 {
        if gb.get_bits_left() < 1 || gb.get_bits1() != 0 {
            break;
        }
        leading_zeros += 1;
    }

    if leading_zeros >= 32 {
        return;
    }

    gb.skip_bits_long(leading_zeros);
}

/// `parse_color_config()`.
fn parse_color_config(seq: &mut AV1SequenceParameters, gb: &mut GetBits) -> i32 {
    let mut twelve_bit = 0;
    let high_bitdepth = gb.get_bits1();
    if i32::from(seq.profile) == rustmpeg_codec_core::profiles::AV_PROFILE_AV1_PROFESSIONAL
        && high_bitdepth != 0
    {
        twelve_bit = gb.get_bits1();
    }

    seq.bitdepth = (8 + (high_bitdepth * 2) + (twelve_bit * 2)) as u8;

    if i32::from(seq.profile) == rustmpeg_codec_core::profiles::AV_PROFILE_AV1_HIGH {
        seq.monochrome = 0;
    } else {
        seq.monochrome = gb.get_bits1() as u8;
    }

    seq.color_description_present_flag = gb.get_bits1() as u8;
    if seq.color_description_present_flag != 0 {
        seq.color_primaries = gb.get_bits(8) as u8;
        seq.transfer_characteristics = gb.get_bits(8) as u8;
        seq.matrix_coefficients = gb.get_bits(8) as u8;
    } else {
        seq.color_primaries = AVCOL_PRI_UNSPECIFIED as u8;
        seq.transfer_characteristics = AVCOL_TRC_UNSPECIFIED as u8;
        seq.matrix_coefficients = AVCOL_SPC_UNSPECIFIED as u8;
    }

    if seq.monochrome != 0 {
        seq.color_range = gb.get_bits1() as u8;
        seq.chroma_subsampling_x = 1;
        seq.chroma_subsampling_y = 1;
        seq.chroma_sample_position = 0;
        return 0;
    } else if i32::from(seq.color_primaries) == AVCOL_PRI_BT709
        && i32::from(seq.transfer_characteristics) == AVCOL_TRC_IEC61966_2_1
        && i32::from(seq.matrix_coefficients) == AVCOL_SPC_RGB
    {
        seq.chroma_subsampling_x = 0;
        seq.chroma_subsampling_y = 0;
    } else {
        seq.color_range = gb.get_bits1() as u8;

        if i32::from(seq.profile) == rustmpeg_codec_core::profiles::AV_PROFILE_AV1_MAIN {
            seq.chroma_subsampling_x = 1;
            seq.chroma_subsampling_y = 1;
        } else if i32::from(seq.profile) == rustmpeg_codec_core::profiles::AV_PROFILE_AV1_HIGH {
            seq.chroma_subsampling_x = 0;
            seq.chroma_subsampling_y = 0;
        } else if twelve_bit != 0 {
            seq.chroma_subsampling_x = gb.get_bits1() as u8;
            if seq.chroma_subsampling_x != 0 {
                seq.chroma_subsampling_y = gb.get_bits1() as u8;
            } else {
                seq.chroma_subsampling_y = 0;
            }
        } else {
            seq.chroma_subsampling_x = 1;
            seq.chroma_subsampling_y = 0;
        }
        if seq.chroma_subsampling_x != 0 && seq.chroma_subsampling_y != 0 {
            seq.chroma_sample_position = gb.get_bits(2) as u8;
        }
    }

    gb.skip_bits1(); // separate_uv_delta_q

    0
}

/// `parse_sequence_header()`.
fn parse_sequence_header(
    seq: &mut AV1SequenceParameters,
    buf: &[u8],
    size: i32,
) -> i32 {
    let size_bits = get_obu_bit_length(buf, size, AV1_OBU_SEQUENCE_HEADER);
    if size_bits < 0 {
        return size_bits;
    }
    // init_get_bits() rejects bit_size > INT_MAX - 7; get_obu_bit_length
    // already bounds size_bits by INT_MAX - 7.
    let mut gb = GetBits::init_get_bits_size(buf, size_bits);

    *seq = AV1SequenceParameters::default();

    seq.profile = gb.get_bits(3) as u8;

    gb.skip_bits1(); // still_picture
    let reduced_still_picture_header = gb.get_bits1() != 0;

    if reduced_still_picture_header {
        seq.level = gb.get_bits(5) as u8;
        seq.tier = 0;
    } else {
        let mut decoder_model_info_present_flag = 0;
        let mut buffer_delay_length_minus_1 = 0;

        if gb.get_bits1() != 0 {
            // timing_info_present_flag
            gb.skip_bits_long(32); // num_units_in_display_tick
            gb.skip_bits_long(32); // time_scale

            if gb.get_bits1() != 0 {
                // equal_picture_interval
                uvlc(&mut gb); // num_ticks_per_picture_minus_1
            }

            decoder_model_info_present_flag = gb.get_bits1();
            if decoder_model_info_present_flag != 0 {
                buffer_delay_length_minus_1 = gb.get_bits(5);
                gb.skip_bits_long(32); // num_units_in_decoding_tick
                gb.skip_bits(10); // buffer_removal_time_length_minus_1 (5)
                //                  frame_presentation_time_length_minus_1 (5)
            }
        }

        let initial_display_delay_present_flag = gb.get_bits1();

        let operating_points_cnt_minus_1 = gb.get_bits(5);
        for i in 0..=operating_points_cnt_minus_1 {
            gb.skip_bits(12); // operating_point_idc
            let seq_level_idx = gb.get_bits(5);

            let seq_tier = if seq_level_idx > 7 { gb.get_bits1() } else { 0 };

            if decoder_model_info_present_flag != 0 && gb.get_bits1() != 0 {
                // decoder_model_present_for_this_op
                gb.skip_bits_long(buffer_delay_length_minus_1 as i32 + 1); // decoder_buffer_delay
                gb.skip_bits_long(buffer_delay_length_minus_1 as i32 + 1); // encoder_buffer_delay
                gb.skip_bits1(); // low_delay_mode_flag
            }

            if initial_display_delay_present_flag != 0 && gb.get_bits1() != 0 {
                // initial_display_delay_present_for_this_op
                gb.skip_bits(4); // initial_display_delay_minus_1
            }

            if i == 0 {
                seq.level = seq_level_idx as u8;
                seq.tier = seq_tier as u8;
            }
        }
    }

    let frame_width_bits_minus_1 = gb.get_bits(4);
    let frame_height_bits_minus_1 = gb.get_bits(4);

    gb.skip_bits((frame_width_bits_minus_1 + 1) as i32); // max_frame_width_minus_1
    gb.skip_bits((frame_height_bits_minus_1 + 1) as i32); // max_frame_height_minus_1

    if !reduced_still_picture_header && gb.get_bits1() != 0 {
        // frame_id_numbers_present_flag
        gb.skip_bits(7); // delta_frame_id_length_minus_2 (4), additional_frame_id_length_minus_1 (3)
    }

    gb.skip_bits(3); // use_128x128_superblock (1), enable_filter_intra (1), enable_intra_edge_filter (1)

    if !reduced_still_picture_header {
        gb.skip_bits(4); // enable_interintra_compound (1), enable_masked_compound (1)
        //                  enable_warped_motion (1), enable_dual_filter (1)

        let enable_order_hint = gb.get_bits1();
        if enable_order_hint != 0 {
            gb.skip_bits(2); // enable_jnt_comp (1), enable_ref_frame_mvs (1)
        }

        let seq_force_screen_content_tools = if gb.get_bits1() != 0 {
            // seq_choose_screen_content_tools
            2
        } else {
            gb.get_bits1()
        };

        if seq_force_screen_content_tools != 0 && gb.get_bits1() == 0 {
            // !seq_choose_integer_mv
            gb.skip_bits1(); // seq_force_integer_mv
        }

        if enable_order_hint != 0 {
            gb.skip_bits(3); // order_hint_bits_minus_1
        }
    }

    gb.skip_bits(3); // enable_superres (1), enable_cdef (1), enable_restoration (1)

    parse_color_config(seq, &mut gb);

    gb.skip_bits1(); // film_grain_params_present

    if gb.get_bits_left() != 0 {
        return AVERROR_INVALIDDATA;
    }

    0
}

/// `ff_av1_parse_seq_header()`: parse a sequence header OBU, or an av1C
/// configuration record (first bit set).
pub fn ff_av1_parse_seq_header(seq: &mut AV1SequenceParameters, buf: &[u8]) -> i32 {
    let mut size = buf.len() as i32;
    let mut pos = 0usize;
    if size <= 0 {
        return AVERROR_INVALIDDATA;
    }

    let is_av1c = (buf[0] & 0x80) != 0;
    if is_av1c {
        let version = buf[0] & 0x7F;
        if version != 1 || size < 4 {
            return AVERROR_INVALIDDATA;
        }
        let mut gb = GetBits::init_get_bits_size(&buf[..4], 32);

        *seq = AV1SequenceParameters::default();

        gb.skip_bits(8);
        seq.profile = gb.get_bits(3) as u8;
        seq.level = gb.get_bits(5) as u8;
        seq.tier = gb.get_bits(1) as u8;
        seq.bitdepth = (gb.get_bits1() * 2 + 8) as u8;
        seq.bitdepth += (gb.get_bits1() * 2) as u8;
        seq.monochrome = gb.get_bits(1) as u8;
        seq.chroma_subsampling_x = gb.get_bits(1) as u8;
        seq.chroma_subsampling_y = gb.get_bits(1) as u8;
        seq.chroma_sample_position = gb.get_bits(2) as u8;
        seq.color_primaries = AVCOL_PRI_UNSPECIFIED as u8;
        seq.transfer_characteristics = AVCOL_TRC_UNSPECIFIED as u8;
        seq.matrix_coefficients = AVCOL_SPC_UNSPECIFIED as u8;

        size -= 4;
        pos += 4;
    }

    while size > 0 {
        let hdr = match parse_obu_header(&buf[pos..], size) {
            Ok(h) => h,
            Err(e) => return e,
        };

        if hdr.type_ == AV1_OBU_SEQUENCE_HEADER {
            if hdr.obu_size == 0 {
                return AVERROR_INVALIDDATA;
            }
            let start = pos + hdr.start_pos as usize;
            return parse_sequence_header(
                seq,
                &buf[start..start + hdr.obu_size as usize],
                hdr.obu_size as i32,
            );
        }
        size -= hdr.size;
        pos += hdr.size as usize;
    }

    if is_av1c { 0 } else { AVERROR_INVALIDDATA }
}

/// `ff_isom_write_av1c()`: write an AV1CodecConfigurationRecord + optional
/// sequence header OBU + metadata OBUs.
pub fn ff_isom_write_av1c<O>(
    pb: &mut AVIOContext<O>,
    buf: &[u8],
    write_seq_header: bool,
) -> i32 {
    if buf.is_empty() {
        return AVERROR_INVALIDDATA;
    }

    if (buf[0] & 0x80) != 0 {
        // Already an AV1CodecConfigurationRecord.
        let config_record_version = buf[0] & 0x7f;
        if config_record_version != 1 || buf.len() < 4 {
            return AVERROR_INVALIDDATA;
        }
        pb.avio_write(buf);
        return 0;
    }

    let mut meta_pb = avio_open_dyn_buf();
    let mut seq_params = AV1SequenceParameters::default();
    let mut nb_seq = 0i32;
    let mut seq_start = 0usize;
    let mut seq_size = 0usize;

    let mut pos = 0usize;
    while pos < buf.len() {
        let hdr = match parse_obu_header(&buf[pos..], (buf.len() - pos) as i32) {
            Ok(h) => h,
            Err(e) => return e,
        };
        let len = hdr.size as usize;

        match hdr.type_ {
            AV1_OBU_SEQUENCE_HEADER => {
                nb_seq += 1;
                if hdr.obu_size == 0 || nb_seq > 1 {
                    return AVERROR_INVALIDDATA;
                }
                let start = pos + hdr.start_pos as usize;
                let ret = parse_sequence_header(
                    &mut seq_params,
                    &buf[start..start + hdr.obu_size as usize],
                    hdr.obu_size as i32,
                );
                if ret < 0 {
                    return ret;
                }
                seq_start = pos;
                seq_size = len;
            }
            AV1_OBU_METADATA => {
                if hdr.obu_size == 0 {
                    return AVERROR_INVALIDDATA;
                }
                meta_pb.avio_write(&buf[pos..pos + len]);
            }
            _ => {}
        }
        pos += len;
    }

    if nb_seq == 0 {
        return AVERROR_INVALIDDATA;
    }

    // init_put_bits(&pbc, header, sizeof(header)); the 32 put fields are
    // folded into one big-endian word.
    let header: u32 = (1 << 31)
        | (1 << 24) // marker + version
        | (u32::from(seq_params.profile) << 21)
        | (u32::from(seq_params.level) << 16)
        | (u32::from(seq_params.tier) << 15)
        | (u32::from(seq_params.bitdepth > 8) << 14)
        | (u32::from(seq_params.bitdepth == 12) << 13)
        | (u32::from(seq_params.monochrome) << 12)
        | (u32::from(seq_params.chroma_subsampling_x) << 11)
        | (u32::from(seq_params.chroma_subsampling_y) << 10)
        | (u32::from(seq_params.chroma_sample_position) << 8);

    pb.avio_write(&header.to_be_bytes());
    if write_seq_header {
        pb.avio_write(&buf[seq_start..seq_start + seq_size]);
    }

    let (meta_size, meta) = avio_get_dyn_buf(&mut meta_pb);
    if meta_size != 0 {
        pb.avio_write(&meta[..meta_size as usize]);
    }

    0
}
