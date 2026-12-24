//! VP9 coded-bitstream syntax - literal port of `libavcodec/cbs_vp9.c`,
//! `libavcodec/cbs_vp9_syntax_template.c` and `libavcodec/cbs_vp9.h`
//! (FFmpeg release/9.1).
//!
//! The C file plugs into the generic CBS framework; this port keeps the same
//! split/read/write/assemble logic and the same cross-frame reference state as
//! a self-contained API. Everything is big-endian `GetBitContext` /
//! `PutBitContext` except the superframe frame-size list which is
//! little-endian (`fle`).
//!
//! Notes:
//! * `Vp9CbsContext` mirrors `CodedBitstreamVP9Context` (including the 8-entry
//!   `ref[]` array that persists across frames and is cleared by
//!   [`flush`]).
//! * `Vp9RawFrame` mirrors `VP9RawFrame`: the parsed header plus the bytes
//!   after the header (`frame->data` / `frame->data_size`).
//! * `write_unit`/`assemble_fragment` return `AVERROR_INVALIDDATA` where the
//!   C syntax macros would reject an out-of-range field instead of panicking,
//!   and `AVERROR(ENOSPC)` is not reachable because the backing writer grows
//!   automatically.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

// Miscellaneous constants (section 3).
pub const VP9_REFS_PER_FRAME: usize = 3;
pub const VP9_MIN_TILE_WIDTH_B64: i32 = 4;
pub const VP9_MAX_TILE_WIDTH_B64: i32 = 64;
pub const VP9_NUM_REF_FRAMES: usize = 8;
pub const VP9_MAX_REF_FRAMES: usize = 4;
pub const VP9_MAX_SEGMENTS: usize = 8;
pub const VP9_SEG_LVL_MAX: usize = 4;

// Frame types (section 7.2).
pub const VP9_KEY_FRAME: u8 = 0;
pub const VP9_NON_KEY_FRAME: u8 = 1;

// Frame sync bytes (section 7.2.1).
pub const VP9_FRAME_SYNC_0: u32 = 0x49;
pub const VP9_FRAME_SYNC_1: u32 = 0x83;
pub const VP9_FRAME_SYNC_2: u32 = 0x42;

// Color space values (section 7.2.2).
pub const VP9_CS_UNKNOWN: u8 = 0;
pub const VP9_CS_BT_601: u8 = 1;
pub const VP9_CS_BT_709: u8 = 2;
pub const VP9_CS_SMPTE_170: u8 = 3;
pub const VP9_CS_SMPTE_240: u8 = 4;
pub const VP9_CS_BT_2020: u8 = 5;
pub const VP9_CS_RESERVED: u8 = 6;
pub const VP9_CS_RGB: u8 = 7;

// Reference frame types (section 7.4.12).
pub const VP9_INTRA_FRAME: usize = 0;
pub const VP9_LAST_FRAME: usize = 1;
pub const VP9_GOLDEN_FRAME: usize = 2;
pub const VP9_ALTREF_FRAME: usize = 3;

// Superframe properties (section B.3).
pub const VP9_MAX_FRAMES_IN_SUPERFRAME: usize = 8;
pub const VP9_SUPERFRAME_MARKER: u8 = 6;

/// `VP9RawFrameHeader` (`cbs_vp9.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9RawFrameHeader {
    pub frame_marker: u8,
    pub profile_low_bit: u8,
    pub profile_high_bit: u8,

    pub show_existing_frame: u8,
    pub frame_to_show_map_idx: u8,

    pub frame_type: u8,
    pub show_frame: u8,
    pub error_resilient_mode: u8,

    // Color config.
    pub ten_or_twelve_bit: u8,
    pub color_space: u8,
    pub color_range: u8,
    pub subsampling_x: u8,
    pub subsampling_y: u8,

    pub refresh_frame_flags: u8,

    pub intra_only: u8,
    pub reset_frame_context: u8,

    pub ref_frame_idx: [u8; VP9_REFS_PER_FRAME],
    pub ref_frame_sign_bias: [u8; VP9_MAX_REF_FRAMES],

    pub allow_high_precision_mv: u8,

    pub refresh_frame_context: u8,
    pub frame_parallel_decoding_mode: u8,

    pub frame_context_idx: u8,

    // Frame/render size.
    pub found_ref: [u8; VP9_REFS_PER_FRAME],
    pub frame_width_minus_1: u16,
    pub frame_height_minus_1: u16,
    pub render_and_frame_size_different: u8,
    pub render_width_minus_1: u16,
    pub render_height_minus_1: u16,

    // Interpolation filter.
    pub is_filter_switchable: u8,
    pub raw_interpolation_filter_type: u8,

    // Loop filter params.
    pub loop_filter_level: u8,
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: u8,
    pub loop_filter_delta_update: u8,
    pub update_ref_delta: [u8; VP9_MAX_REF_FRAMES],
    pub loop_filter_ref_deltas: [i8; VP9_MAX_REF_FRAMES],
    pub update_mode_delta: [u8; 2],
    pub loop_filter_mode_deltas: [i8; 2],

    // Quantization params.
    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_uv_dc: i8,
    pub delta_q_uv_ac: i8,

    // Segmentation params.
    pub segmentation_enabled: u8,
    pub segmentation_update_map: u8,
    pub segmentation_tree_probs: [u8; 7],
    pub segmentation_temporal_update: u8,
    pub segmentation_pred_prob: [u8; 3],
    pub segmentation_update_data: u8,
    pub segmentation_abs_or_delta_update: u8,
    pub feature_enabled: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    pub feature_value: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    pub feature_sign: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],

    // Tile info.
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,

    pub header_size_in_bytes: u16,
}

/// `VP9RawFrame` (`cbs_vp9.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vp9RawFrame {
    pub header: Vp9RawFrameHeader,
    /// Remaining bytes after the uncompressed header (`frame->data` in C).
    pub data: Vec<u8>,
}

/// `VP9RawSuperframeIndex` (`cbs_vp9.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9RawSuperframeIndex {
    pub superframe_marker: u8,
    pub bytes_per_framesize_minus_1: u8,
    pub frames_in_superframe_minus_1: u8,
    pub frame_sizes: [u32; VP9_MAX_FRAMES_IN_SUPERFRAME],
}

/// `VP9ReferenceFrameState` (`cbs_vp9.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9ReferenceFrameState {
    pub frame_width: i32,
    pub frame_height: i32,
    pub subsampling_x: i32,
    pub subsampling_y: i32,
    pub bit_depth: i32,
}

/// `CodedBitstreamVP9Context` (`cbs_vp9.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vp9CbsContext {
    pub profile: i32,

    // Frame dimensions in 8x8 mode info blocks.
    pub mi_cols: u16,
    pub mi_rows: u16,
    // Frame dimensions in 64x64 superblocks.
    pub sb64_cols: u16,
    pub sb64_rows: u16,

    pub frame_width: i32,
    pub frame_height: i32,

    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub bit_depth: i32,

    pub loop_filter_ref_deltas: [i8; VP9_MAX_REF_FRAMES],
    pub loop_filter_mode_deltas: [i8; 2],
    pub segmentation_tree_probs: [u8; 7],
    pub segmentation_pred_prob: [u8; 3],
    pub feature_enabled: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    pub feature_value: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
    pub feature_sign: [[u8; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],

    pub ref_frames: [Vp9ReferenceFrameState; VP9_NUM_REF_FRAMES],
}

impl Default for Vp9CbsContext {
    fn default() -> Self {
        Self {
            profile: 0,
            mi_cols: 0,
            mi_rows: 0,
            sb64_cols: 0,
            sb64_rows: 0,
            frame_width: 0,
            frame_height: 0,
            subsampling_x: 0,
            subsampling_y: 0,
            bit_depth: 0,
            loop_filter_ref_deltas: [0; VP9_MAX_REF_FRAMES],
            loop_filter_mode_deltas: [0; 2],
            segmentation_tree_probs: [0; 7],
            segmentation_pred_prob: [0; 3],
            feature_enabled: [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
            feature_value: [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
            feature_sign: [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS],
            ref_frames: [Vp9ReferenceFrameState::default(); VP9_NUM_REF_FRAMES],
        }
    }
}

// ---------------------------------------------------------------------------
// Basic read/write helpers (cbs_vp9.c)
// ---------------------------------------------------------------------------

/// `ff_cbs_read_unsigned` / `ff_cbs_read_simple_unsigned` semantics.
fn read_unsigned(
    gbc: &mut GetBitContext<'_>,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    if width < 0 || width > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gbc.bits_left() < width {
        return Err(AVERROR_INVALIDDATA);
    }
    let value = if width == 0 { 0 } else { gbc.get_bits(width) };
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `f(width, name)` / `ff_cbs_read_simple_unsigned`.
fn f(gbc: &mut GetBitContext<'_>, width: i32) -> Result<u32, i32> {
    read_unsigned(gbc, width, 0, max_uint_bits(width))
}

/// `fixed(width, name, value)`.
fn fixed(gbc: &mut GetBitContext<'_>, width: i32, value: u32) -> Result<(), i32> {
    let _ = read_unsigned(gbc, width, value, value)?;
    Ok(())
}

/// `MAX_UINT_BITS(width)` for 0 <= width <= 32.
fn max_uint_bits(width: i32) -> u32 {
    if width >= 32 {
        u32::MAX
    } else if width <= 0 {
        0
    } else {
        (1u32 << width) - 1
    }
}

/// `ff_cbs_write_unsigned` / `ff_cbs_write_simple_unsigned` semantics.
fn write_unsigned(
    pbc: &mut PutBitContext,
    width: i32,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> Result<(), i32> {
    if width < 0 || width > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    pbc.put_bits(width, u64::from(value));
    Ok(())
}

/// `f(width, name)` write side.
fn wf(pbc: &mut PutBitContext, width: i32, value: u32) -> Result<(), i32> {
    write_unsigned(pbc, width, value, 0, max_uint_bits(width))
}

/// `fixed(width, name, value)` write side.
fn wfixed(pbc: &mut PutBitContext, width: i32, value: u32) -> Result<(), i32> {
    write_unsigned(pbc, width, value, value, value)
}

/// `cbs_vp9_read_s`: `width` bits of magnitude plus a sign bit.
fn read_s(gbc: &mut GetBitContext<'_>, width: i32) -> Result<i8, i32> {
    if gbc.bits_left() < width + 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let magnitude = gbc.get_bits(width);
    let sign = gbc.get_bits1();
    let value: i32 = if sign != 0 {
        -(magnitude as i32)
    } else {
        magnitude as i32
    };
    Ok(value as i8)
}

/// `cbs_vp9_write_s`.
fn write_s(pbc: &mut PutBitContext, width: i32, value: i8) {
    let sign = value < 0;
    let magnitude = if sign {
        (-(value as i32)) as u32
    } else {
        value as u32
    };
    pbc.put_bits(width, u64::from(magnitude));
    pbc.put_bits(1, u64::from(sign));
}

/// `cbs_vp9_read_increment`.
fn read_increment(gbc: &mut GetBitContext<'_>, range_min: u32, range_max: u32) -> Result<u32, i32> {
    if range_min > range_max || range_max - range_min >= 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut value = range_min;
    while value < range_max {
        if gbc.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if gbc.get_bits1() != 0 {
            value += 1;
        } else {
            break;
        }
    }
    Ok(value)
}

/// `cbs_vp9_write_increment`.
fn write_increment(
    pbc: &mut PutBitContext,
    range_min: u32,
    range_max: u32,
    value: u32,
) -> Result<(), i32> {
    if range_min > range_max || range_max - range_min >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    let len = if value == range_max {
        range_max - range_min
    } else {
        value - range_min + 1
    };
    if len > 0 {
        // put_bits(pbc, len, (1 << len) - 1 - (value != range_max));
        let bits = (1u64 << len) - 1 - u64::from(value != range_max);
        pbc.put_bits(len as i32, bits);
    }
    Ok(())
}

/// `cbs_vp9_read_le`: read `width` bits as a little-endian value (`width % 8 == 0`).
fn read_le(gbc: &mut GetBitContext<'_>, width: i32) -> Result<u32, i32> {
    if width < 0 || width % 8 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gbc.bits_left() < width {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut value = 0u32;
    let mut b = 0;
    while b < width {
        value |= gbc.get_bits(8) << b;
        b += 8;
    }
    Ok(value)
}

/// `cbs_vp9_write_le`.
fn write_le(pbc: &mut PutBitContext, width: i32, value: u32) {
    let mut b = 0;
    while b < width {
        pbc.put_bits(8, u64::from((value >> b) & 0xff));
        b += 8;
    }
}

// ---------------------------------------------------------------------------
// Read syntax (cbs_vp9_syntax_template.c with READ)
// ---------------------------------------------------------------------------

fn read_frame_sync_code(gbc: &mut GetBitContext<'_>) -> Result<(), i32> {
    fixed(gbc, 8, VP9_FRAME_SYNC_0)?;
    fixed(gbc, 8, VP9_FRAME_SYNC_1)?;
    fixed(gbc, 8, VP9_FRAME_SYNC_2)
}

fn read_color_config(
    gbc: &mut GetBitContext<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    if ctx.profile >= 2 {
        h.ten_or_twelve_bit = f(gbc, 1)? as u8;
        ctx.bit_depth = if h.ten_or_twelve_bit != 0 { 12 } else { 10 };
    } else {
        ctx.bit_depth = 8;
    }

    h.color_space = f(gbc, 3)? as u8;

    if h.color_space != VP9_CS_RGB {
        h.color_range = f(gbc, 1)? as u8;
        if ctx.profile == 1 || ctx.profile == 3 {
            h.subsampling_x = f(gbc, 1)? as u8;
            h.subsampling_y = f(gbc, 1)? as u8;
            fixed(gbc, 1, 0)?;
        } else {
            h.subsampling_x = 1;
            h.subsampling_y = 1;
        }
    } else {
        h.color_range = 1;
        if ctx.profile == 1 || ctx.profile == 3 {
            h.subsampling_x = 0;
            h.subsampling_y = 0;
            fixed(gbc, 1, 0)?;
        }
    }

    ctx.subsampling_x = h.subsampling_x;
    ctx.subsampling_y = h.subsampling_y;
    Ok(())
}

fn read_frame_size(
    gbc: &mut GetBitContext<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.frame_width_minus_1 = f(gbc, 16)? as u16;
    h.frame_height_minus_1 = f(gbc, 16)? as u16;

    ctx.frame_width = i32::from(h.frame_width_minus_1) + 1;
    ctx.frame_height = i32::from(h.frame_height_minus_1) + 1;

    ctx.mi_cols = ((ctx.frame_width + 7) >> 3) as u16;
    ctx.mi_rows = ((ctx.frame_height + 7) >> 3) as u16;
    ctx.sb64_cols = ((i32::from(ctx.mi_cols) + 7) >> 3) as u16;
    ctx.sb64_rows = ((i32::from(ctx.mi_rows) + 7) >> 3) as u16;
    Ok(())
}

fn read_render_size(gbc: &mut GetBitContext<'_>, h: &mut Vp9RawFrameHeader) -> Result<(), i32> {
    h.render_and_frame_size_different = f(gbc, 1)? as u8;
    if h.render_and_frame_size_different != 0 {
        h.render_width_minus_1 = f(gbc, 16)? as u16;
        h.render_height_minus_1 = f(gbc, 16)? as u16;
    }
    Ok(())
}

fn read_frame_size_with_refs(
    gbc: &mut GetBitContext<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut found = false;
    for i in 0..VP9_REFS_PER_FRAME {
        h.found_ref[i] = f(gbc, 1)? as u8;
        if h.found_ref[i] != 0 {
            let refi = ctx.ref_frames[h.ref_frame_idx[i] as usize];
            ctx.frame_width = refi.frame_width;
            ctx.frame_height = refi.frame_height;
            ctx.subsampling_x = refi.subsampling_x as u8;
            ctx.subsampling_y = refi.subsampling_y as u8;
            ctx.bit_depth = refi.bit_depth;
            found = true;
            break;
        }
    }
    if !found {
        read_frame_size(gbc, ctx, h)?;
    } else {
        ctx.mi_cols = ((ctx.frame_width + 7) >> 3) as u16;
        ctx.mi_rows = ((ctx.frame_height + 7) >> 3) as u16;
        ctx.sb64_cols = ((i32::from(ctx.mi_cols) + 7) >> 3) as u16;
        ctx.sb64_rows = ((i32::from(ctx.mi_rows) + 7) >> 3) as u16;
    }
    read_render_size(gbc, h)
}

fn read_interpolation_filter(
    gbc: &mut GetBitContext<'_>,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.is_filter_switchable = f(gbc, 1)? as u8;
    if h.is_filter_switchable == 0 {
        h.raw_interpolation_filter_type = f(gbc, 2)? as u8;
    }
    Ok(())
}

fn read_loop_filter_params(
    gbc: &mut GetBitContext<'_>,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.loop_filter_level = f(gbc, 6)? as u8;
    h.loop_filter_sharpness = f(gbc, 3)? as u8;

    h.loop_filter_delta_enabled = f(gbc, 1)? as u8;
    if h.loop_filter_delta_enabled != 0 {
        h.loop_filter_delta_update = f(gbc, 1)? as u8;
        if h.loop_filter_delta_update != 0 {
            for i in 0..VP9_MAX_REF_FRAMES {
                h.update_ref_delta[i] = f(gbc, 1)? as u8;
                if h.update_ref_delta[i] != 0 {
                    h.loop_filter_ref_deltas[i] = read_s(gbc, 6)?;
                }
            }
            for i in 0..2 {
                h.update_mode_delta[i] = f(gbc, 1)? as u8;
                if h.update_mode_delta[i] != 0 {
                    h.loop_filter_mode_deltas[i] = read_s(gbc, 6)?;
                }
            }
        }
    } else {
        h.loop_filter_delta_update = 0;
    }
    Ok(())
}

fn read_delta_q(gbc: &mut GetBitContext<'_>) -> Result<i8, i32> {
    let delta_coded = f(gbc, 1)? as u8;
    if delta_coded != 0 {
        read_s(gbc, 4)
    } else {
        Ok(0)
    }
}

fn read_quantization_params(
    gbc: &mut GetBitContext<'_>,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.base_q_idx = f(gbc, 8)? as u8;
    h.delta_q_y_dc = read_delta_q(gbc)?;
    h.delta_q_uv_dc = read_delta_q(gbc)?;
    h.delta_q_uv_ac = read_delta_q(gbc)?;
    Ok(())
}

fn read_prob(gbc: &mut GetBitContext<'_>) -> Result<u8, i32> {
    let prob_coded = f(gbc, 1)? as u8;
    if prob_coded != 0 {
        Ok(f(gbc, 8)? as u8)
    } else {
        Ok(255)
    }
}

fn read_segmentation_params(
    gbc: &mut GetBitContext<'_>,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    const SEGMENTATION_FEATURE_BITS: [i32; VP9_SEG_LVL_MAX] = [8, 6, 2, 0];
    const SEGMENTATION_FEATURE_SIGNED: [u8; VP9_SEG_LVL_MAX] = [1, 1, 0, 0];

    h.segmentation_enabled = f(gbc, 1)? as u8;
    if h.segmentation_enabled != 0 {
        h.segmentation_update_map = f(gbc, 1)? as u8;
        if h.segmentation_update_map != 0 {
            for i in 0..7 {
                h.segmentation_tree_probs[i] = read_prob(gbc)?;
            }
            h.segmentation_temporal_update = f(gbc, 1)? as u8;
            for i in 0..3 {
                if h.segmentation_temporal_update != 0 {
                    h.segmentation_pred_prob[i] = read_prob(gbc)?;
                } else {
                    h.segmentation_pred_prob[i] = 255;
                }
            }
        }

        h.segmentation_update_data = f(gbc, 1)? as u8;
        if h.segmentation_update_data != 0 {
            h.segmentation_abs_or_delta_update = f(gbc, 1)? as u8;
            for i in 0..VP9_MAX_SEGMENTS {
                for j in 0..VP9_SEG_LVL_MAX {
                    h.feature_enabled[i][j] = f(gbc, 1)? as u8;
                    if h.feature_enabled[i][j] != 0 && SEGMENTATION_FEATURE_BITS[j] != 0 {
                        h.feature_value[i][j] = f(gbc, SEGMENTATION_FEATURE_BITS[j])? as u8;
                        if SEGMENTATION_FEATURE_SIGNED[j] != 0 {
                            h.feature_sign[i][j] = f(gbc, 1)? as u8;
                        } else {
                            h.feature_sign[i][j] = 0;
                        }
                    } else {
                        h.feature_value[i][j] = 0;
                        h.feature_sign[i][j] = 0;
                    }
                }
            }
        }
    } else {
        h.segmentation_update_data = 0;
    }
    Ok(())
}

fn read_tile_info(
    gbc: &mut GetBitContext<'_>,
    ctx: &Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut min_log2_tile_cols = 0i32;
    while (VP9_MAX_TILE_WIDTH_B64 << min_log2_tile_cols) < i32::from(ctx.sb64_cols) {
        min_log2_tile_cols += 1;
    }
    let mut max_log2_tile_cols = 0i32;
    while (i32::from(ctx.sb64_cols) >> (max_log2_tile_cols + 1)) >= VP9_MIN_TILE_WIDTH_B64 {
        max_log2_tile_cols += 1;
    }

    h.tile_cols_log2 =
        read_increment(gbc, min_log2_tile_cols as u32, max_log2_tile_cols as u32)? as u8;

    h.tile_rows_log2 = read_increment(gbc, 0, 2)? as u8;
    Ok(())
}

fn read_uncompressed_header(
    gbc: &mut GetBitContext<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    h.frame_marker = f(gbc, 2)? as u8;

    h.profile_low_bit = f(gbc, 1)? as u8;
    h.profile_high_bit = f(gbc, 1)? as u8;
    ctx.profile = (i32::from(h.profile_high_bit) << 1) + i32::from(h.profile_low_bit);
    if ctx.profile == 3 {
        fixed(gbc, 1, 0)?;
    }

    h.show_existing_frame = f(gbc, 1)? as u8;
    if h.show_existing_frame != 0 {
        h.frame_to_show_map_idx = f(gbc, 3)? as u8;
        h.header_size_in_bytes = 0;
        h.refresh_frame_flags = 0x00;
        h.loop_filter_level = 0;
        return Ok(());
    }

    h.frame_type = f(gbc, 1)? as u8;
    h.show_frame = f(gbc, 1)? as u8;
    h.error_resilient_mode = f(gbc, 1)? as u8;

    if h.frame_type == VP9_KEY_FRAME {
        read_frame_sync_code(gbc)?;
        read_color_config(gbc, ctx, h)?;
        read_frame_size(gbc, ctx, h)?;
        read_render_size(gbc, h)?;

        h.refresh_frame_flags = 0xff;
    } else {
        if h.show_frame == 0 {
            h.intra_only = f(gbc, 1)? as u8;
        } else {
            h.intra_only = 0;
        }

        if h.error_resilient_mode == 0 {
            h.reset_frame_context = f(gbc, 2)? as u8;
        } else {
            h.reset_frame_context = 0;
        }

        if h.intra_only == 1 {
            read_frame_sync_code(gbc)?;

            if ctx.profile > 0 {
                read_color_config(gbc, ctx, h)?;
            } else {
                h.color_space = VP9_CS_BT_601;
                h.subsampling_x = 1;
                h.subsampling_y = 1;
                ctx.bit_depth = 8;
                ctx.subsampling_x = h.subsampling_x;
                ctx.subsampling_y = h.subsampling_y;
            }

            h.refresh_frame_flags = f(gbc, 8)? as u8;

            read_frame_size(gbc, ctx, h)?;
            read_render_size(gbc, h)?;
        } else {
            h.refresh_frame_flags = f(gbc, 8)? as u8;

            for i in 0..VP9_REFS_PER_FRAME {
                h.ref_frame_idx[i] = f(gbc, 3)? as u8;
                h.ref_frame_sign_bias[VP9_LAST_FRAME + i] = f(gbc, 1)? as u8;
            }

            read_frame_size_with_refs(gbc, ctx, h)?;
            h.allow_high_precision_mv = f(gbc, 1)? as u8;
            read_interpolation_filter(gbc, h)?;
        }
    }

    if h.error_resilient_mode == 0 {
        h.refresh_frame_context = f(gbc, 1)? as u8;
        h.frame_parallel_decoding_mode = f(gbc, 1)? as u8;
    } else {
        h.refresh_frame_context = 0;
        h.frame_parallel_decoding_mode = 1;
    }

    h.frame_context_idx = f(gbc, 2)? as u8;

    read_loop_filter_params(gbc, h)?;
    read_quantization_params(gbc, h)?;
    read_segmentation_params(gbc, h)?;
    read_tile_info(gbc, ctx, h)?;

    h.header_size_in_bytes = f(gbc, 16)? as u16;

    for i in 0..VP9_NUM_REF_FRAMES {
        if h.refresh_frame_flags & (1 << i) != 0 {
            ctx.ref_frames[i] = Vp9ReferenceFrameState {
                frame_width: ctx.frame_width,
                frame_height: ctx.frame_height,
                subsampling_x: i32::from(ctx.subsampling_x),
                subsampling_y: i32::from(ctx.subsampling_y),
                bit_depth: ctx.bit_depth,
            };
        }
    }

    // Update top-level loop filter and segmentation state with changes
    // from this frame.
    if h.frame_type == VP9_KEY_FRAME || h.intra_only != 0 || h.error_resilient_mode != 0 {
        // setup_past_independence() - fill with the initial values.
        ctx.loop_filter_ref_deltas[VP9_INTRA_FRAME] = 1;
        ctx.loop_filter_ref_deltas[VP9_LAST_FRAME] = 0;
        ctx.loop_filter_ref_deltas[VP9_GOLDEN_FRAME] = -1;
        ctx.loop_filter_ref_deltas[VP9_ALTREF_FRAME] = -1;

        ctx.loop_filter_mode_deltas[0] = 0;
        ctx.loop_filter_mode_deltas[1] = 0;

        ctx.feature_enabled = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_value = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_sign = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
    }

    // Modify previous state based on updates in this frame.
    if h.loop_filter_delta_update != 0 {
        for i in 0..VP9_MAX_REF_FRAMES {
            if h.update_ref_delta[i] != 0 {
                ctx.loop_filter_ref_deltas[i] = h.loop_filter_ref_deltas[i];
            }
        }
        for i in 0..2 {
            if h.update_mode_delta[i] != 0 {
                ctx.loop_filter_mode_deltas[i] = h.loop_filter_mode_deltas[i];
            }
        }
    }

    if h.segmentation_update_data != 0 {
        ctx.feature_enabled = h.feature_enabled;
        ctx.feature_value = h.feature_value;
        ctx.feature_sign = h.feature_sign;

        if h.segmentation_update_map != 0 {
            ctx.segmentation_tree_probs = h.segmentation_tree_probs;
            ctx.segmentation_pred_prob = h.segmentation_pred_prob;
        }
    }

    Ok(())
}

fn read_trailing_bits(gbc: &mut GetBitContext<'_>) -> Result<(), i32> {
    while gbc.get_bits_count() % 8 != 0 {
        fixed(gbc, 1, 0)?;
    }
    Ok(())
}

/// `cbs_vp9_read_frame`.
pub fn read_frame(
    gbc: &mut GetBitContext<'_>,
    ctx: &mut Vp9CbsContext,
    h: &mut Vp9RawFrameHeader,
) -> Result<(), i32> {
    read_uncompressed_header(gbc, ctx, h)?;
    read_trailing_bits(gbc)
}

// ---------------------------------------------------------------------------
// Write syntax (cbs_vp9_syntax_template.c with WRITE)
// ---------------------------------------------------------------------------

fn write_frame_sync_code(pbc: &mut PutBitContext) -> Result<(), i32> {
    wfixed(pbc, 8, VP9_FRAME_SYNC_0)?;
    wfixed(pbc, 8, VP9_FRAME_SYNC_1)?;
    wfixed(pbc, 8, VP9_FRAME_SYNC_2)
}

fn write_color_config(
    pbc: &mut PutBitContext,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    if ctx.profile >= 2 {
        wf(pbc, 1, u32::from(h.ten_or_twelve_bit))?;
        ctx.bit_depth = if h.ten_or_twelve_bit != 0 { 12 } else { 10 };
    } else {
        ctx.bit_depth = 8;
    }

    wf(pbc, 3, u32::from(h.color_space))?;

    if h.color_space != VP9_CS_RGB {
        wf(pbc, 1, u32::from(h.color_range))?;
        if ctx.profile == 1 || ctx.profile == 3 {
            wf(pbc, 1, u32::from(h.subsampling_x))?;
            wf(pbc, 1, u32::from(h.subsampling_y))?;
            wfixed(pbc, 1, 0)?;
        }
    } else if ctx.profile == 1 || ctx.profile == 3 {
        wfixed(pbc, 1, 0)?;
    }

    ctx.subsampling_x = h.subsampling_x;
    ctx.subsampling_y = h.subsampling_y;
    Ok(())
}

fn write_frame_size(
    pbc: &mut PutBitContext,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    wf(pbc, 16, u32::from(h.frame_width_minus_1))?;
    wf(pbc, 16, u32::from(h.frame_height_minus_1))?;

    ctx.frame_width = i32::from(h.frame_width_minus_1) + 1;
    ctx.frame_height = i32::from(h.frame_height_minus_1) + 1;

    ctx.mi_cols = ((ctx.frame_width + 7) >> 3) as u16;
    ctx.mi_rows = ((ctx.frame_height + 7) >> 3) as u16;
    ctx.sb64_cols = ((i32::from(ctx.mi_cols) + 7) >> 3) as u16;
    ctx.sb64_rows = ((i32::from(ctx.mi_rows) + 7) >> 3) as u16;
    Ok(())
}

fn write_render_size(pbc: &mut PutBitContext, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    wf(pbc, 1, u32::from(h.render_and_frame_size_different))?;
    if h.render_and_frame_size_different != 0 {
        wf(pbc, 16, u32::from(h.render_width_minus_1))?;
        wf(pbc, 16, u32::from(h.render_height_minus_1))?;
    }
    Ok(())
}

fn write_frame_size_with_refs(
    pbc: &mut PutBitContext,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut found = false;
    for i in 0..VP9_REFS_PER_FRAME {
        wf(pbc, 1, u32::from(h.found_ref[i]))?;
        if h.found_ref[i] != 0 {
            let refi = ctx.ref_frames[h.ref_frame_idx[i] as usize];
            ctx.frame_width = refi.frame_width;
            ctx.frame_height = refi.frame_height;
            ctx.subsampling_x = refi.subsampling_x as u8;
            ctx.subsampling_y = refi.subsampling_y as u8;
            ctx.bit_depth = refi.bit_depth;
            found = true;
            break;
        }
    }
    if !found {
        write_frame_size(pbc, ctx, h)?;
    } else {
        ctx.mi_cols = ((ctx.frame_width + 7) >> 3) as u16;
        ctx.mi_rows = ((ctx.frame_height + 7) >> 3) as u16;
        ctx.sb64_cols = ((i32::from(ctx.mi_cols) + 7) >> 3) as u16;
        ctx.sb64_rows = ((i32::from(ctx.mi_rows) + 7) >> 3) as u16;
    }
    write_render_size(pbc, h)
}

fn write_interpolation_filter(pbc: &mut PutBitContext, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    wf(pbc, 1, u32::from(h.is_filter_switchable))?;
    if h.is_filter_switchable == 0 {
        wf(pbc, 2, u32::from(h.raw_interpolation_filter_type))?;
    }
    Ok(())
}

fn write_loop_filter_params(pbc: &mut PutBitContext, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    wf(pbc, 6, u32::from(h.loop_filter_level))?;
    wf(pbc, 3, u32::from(h.loop_filter_sharpness))?;

    wf(pbc, 1, u32::from(h.loop_filter_delta_enabled))?;
    if h.loop_filter_delta_enabled != 0 {
        wf(pbc, 1, u32::from(h.loop_filter_delta_update))?;
        if h.loop_filter_delta_update != 0 {
            for i in 0..VP9_MAX_REF_FRAMES {
                wf(pbc, 1, u32::from(h.update_ref_delta[i]))?;
                if h.update_ref_delta[i] != 0 {
                    write_s(pbc, 6, h.loop_filter_ref_deltas[i]);
                }
            }
            for i in 0..2 {
                wf(pbc, 1, u32::from(h.update_mode_delta[i]))?;
                if h.update_mode_delta[i] != 0 {
                    write_s(pbc, 6, h.loop_filter_mode_deltas[i]);
                }
            }
        }
    }
    Ok(())
}

fn write_delta_q(pbc: &mut PutBitContext, value: i8) -> Result<(), i32> {
    let coded = u32::from(value != 0);
    wf(pbc, 1, coded)?;
    if value != 0 {
        write_s(pbc, 4, value);
    }
    Ok(())
}

fn write_quantization_params(pbc: &mut PutBitContext, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    wf(pbc, 8, u32::from(h.base_q_idx))?;
    write_delta_q(pbc, h.delta_q_y_dc)?;
    write_delta_q(pbc, h.delta_q_uv_dc)?;
    write_delta_q(pbc, h.delta_q_uv_ac)?;
    Ok(())
}

fn write_prob(pbc: &mut PutBitContext, value: u8) -> Result<(), i32> {
    let coded = u32::from(value != 255);
    wf(pbc, 1, coded)?;
    if value != 255 {
        wf(pbc, 8, u32::from(value))?;
    }
    Ok(())
}

fn write_segmentation_params(pbc: &mut PutBitContext, h: &Vp9RawFrameHeader) -> Result<(), i32> {
    const SEGMENTATION_FEATURE_BITS: [i32; VP9_SEG_LVL_MAX] = [8, 6, 2, 0];
    const SEGMENTATION_FEATURE_SIGNED: [u8; VP9_SEG_LVL_MAX] = [1, 1, 0, 0];

    wf(pbc, 1, u32::from(h.segmentation_enabled))?;
    if h.segmentation_enabled != 0 {
        wf(pbc, 1, u32::from(h.segmentation_update_map))?;
        if h.segmentation_update_map != 0 {
            for i in 0..7 {
                write_prob(pbc, h.segmentation_tree_probs[i])?;
            }
            wf(pbc, 1, u32::from(h.segmentation_temporal_update))?;
            for i in 0..3 {
                if h.segmentation_temporal_update != 0 {
                    write_prob(pbc, h.segmentation_pred_prob[i])?;
                }
            }
        }

        wf(pbc, 1, u32::from(h.segmentation_update_data))?;
        if h.segmentation_update_data != 0 {
            wf(pbc, 1, u32::from(h.segmentation_abs_or_delta_update))?;
            for i in 0..VP9_MAX_SEGMENTS {
                for j in 0..VP9_SEG_LVL_MAX {
                    wf(pbc, 1, u32::from(h.feature_enabled[i][j]))?;
                    if h.feature_enabled[i][j] != 0 && SEGMENTATION_FEATURE_BITS[j] != 0 {
                        wf(
                            pbc,
                            SEGMENTATION_FEATURE_BITS[j],
                            u32::from(h.feature_value[i][j]),
                        )?;
                        if SEGMENTATION_FEATURE_SIGNED[j] != 0 {
                            wf(pbc, 1, u32::from(h.feature_sign[i][j]))?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn write_tile_info(
    pbc: &mut PutBitContext,
    ctx: &Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    let mut min_log2_tile_cols = 0i32;
    while (VP9_MAX_TILE_WIDTH_B64 << min_log2_tile_cols) < i32::from(ctx.sb64_cols) {
        min_log2_tile_cols += 1;
    }
    let mut max_log2_tile_cols = 0i32;
    while (i32::from(ctx.sb64_cols) >> (max_log2_tile_cols + 1)) >= VP9_MIN_TILE_WIDTH_B64 {
        max_log2_tile_cols += 1;
    }

    write_increment(
        pbc,
        min_log2_tile_cols as u32,
        max_log2_tile_cols as u32,
        u32::from(h.tile_cols_log2),
    )?;
    write_increment(pbc, 0, 2, u32::from(h.tile_rows_log2))?;
    Ok(())
}

fn write_uncompressed_header(
    pbc: &mut PutBitContext,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    wf(pbc, 2, u32::from(h.frame_marker))?;

    wf(pbc, 1, u32::from(h.profile_low_bit))?;
    wf(pbc, 1, u32::from(h.profile_high_bit))?;
    ctx.profile = (i32::from(h.profile_high_bit) << 1) + i32::from(h.profile_low_bit);
    if ctx.profile == 3 {
        wfixed(pbc, 1, 0)?;
    }

    wf(pbc, 1, u32::from(h.show_existing_frame))?;
    if h.show_existing_frame != 0 {
        wf(pbc, 3, u32::from(h.frame_to_show_map_idx))?;
        return Ok(());
    }

    wf(pbc, 1, u32::from(h.frame_type))?;
    wf(pbc, 1, u32::from(h.show_frame))?;
    wf(pbc, 1, u32::from(h.error_resilient_mode))?;

    if h.frame_type == VP9_KEY_FRAME {
        write_frame_sync_code(pbc)?;
        write_color_config(pbc, ctx, h)?;
        write_frame_size(pbc, ctx, h)?;
        write_render_size(pbc, h)?;
    } else {
        if h.show_frame == 0 {
            wf(pbc, 1, u32::from(h.intra_only))?;
        }

        if h.error_resilient_mode == 0 {
            wf(pbc, 2, u32::from(h.reset_frame_context))?;
        }

        if h.intra_only == 1 {
            write_frame_sync_code(pbc)?;

            if ctx.profile > 0 {
                write_color_config(pbc, ctx, h)?;
            } else {
                ctx.bit_depth = 8;
                ctx.subsampling_x = h.subsampling_x;
                ctx.subsampling_y = h.subsampling_y;
            }

            wf(pbc, 8, u32::from(h.refresh_frame_flags))?;
            write_frame_size(pbc, ctx, h)?;
            write_render_size(pbc, h)?;
        } else {
            wf(pbc, 8, u32::from(h.refresh_frame_flags))?;

            for i in 0..VP9_REFS_PER_FRAME {
                wf(pbc, 3, u32::from(h.ref_frame_idx[i]))?;
                wf(pbc, 1, u32::from(h.ref_frame_sign_bias[VP9_LAST_FRAME + i]))?;
            }

            write_frame_size_with_refs(pbc, ctx, h)?;
            wf(pbc, 1, u32::from(h.allow_high_precision_mv))?;
            write_interpolation_filter(pbc, h)?;
        }
    }

    if h.error_resilient_mode == 0 {
        wf(pbc, 1, u32::from(h.refresh_frame_context))?;
        wf(pbc, 1, u32::from(h.frame_parallel_decoding_mode))?;
    }

    wf(pbc, 2, u32::from(h.frame_context_idx))?;

    write_loop_filter_params(pbc, h)?;
    write_quantization_params(pbc, h)?;
    write_segmentation_params(pbc, h)?;
    write_tile_info(pbc, ctx, h)?;

    wf(pbc, 16, u32::from(h.header_size_in_bytes))?;

    // Mirror the state updates the syntax template performs on write.
    for i in 0..VP9_NUM_REF_FRAMES {
        if h.refresh_frame_flags & (1 << i) != 0 {
            ctx.ref_frames[i] = Vp9ReferenceFrameState {
                frame_width: ctx.frame_width,
                frame_height: ctx.frame_height,
                subsampling_x: i32::from(ctx.subsampling_x),
                subsampling_y: i32::from(ctx.subsampling_y),
                bit_depth: ctx.bit_depth,
            };
        }
    }

    if h.frame_type == VP9_KEY_FRAME || h.intra_only != 0 || h.error_resilient_mode != 0 {
        ctx.loop_filter_ref_deltas[VP9_INTRA_FRAME] = 1;
        ctx.loop_filter_ref_deltas[VP9_LAST_FRAME] = 0;
        ctx.loop_filter_ref_deltas[VP9_GOLDEN_FRAME] = -1;
        ctx.loop_filter_ref_deltas[VP9_ALTREF_FRAME] = -1;

        ctx.loop_filter_mode_deltas[0] = 0;
        ctx.loop_filter_mode_deltas[1] = 0;

        ctx.feature_enabled = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_value = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
        ctx.feature_sign = [[0; VP9_SEG_LVL_MAX]; VP9_MAX_SEGMENTS];
    }

    if h.loop_filter_delta_update != 0 {
        for i in 0..VP9_MAX_REF_FRAMES {
            if h.update_ref_delta[i] != 0 {
                ctx.loop_filter_ref_deltas[i] = h.loop_filter_ref_deltas[i];
            }
        }
        for i in 0..2 {
            if h.update_mode_delta[i] != 0 {
                ctx.loop_filter_mode_deltas[i] = h.loop_filter_mode_deltas[i];
            }
        }
    }

    if h.segmentation_update_data != 0 {
        ctx.feature_enabled = h.feature_enabled;
        ctx.feature_value = h.feature_value;
        ctx.feature_sign = h.feature_sign;

        if h.segmentation_update_map != 0 {
            ctx.segmentation_tree_probs = h.segmentation_tree_probs;
            ctx.segmentation_pred_prob = h.segmentation_pred_prob;
        }
    }

    Ok(())
}

fn write_trailing_bits(pbc: &mut PutBitContext) -> Result<(), i32> {
    while pbc.put_bits_count() % 8 != 0 {
        pbc.put_bits(1, 0);
    }
    Ok(())
}

/// `cbs_vp9_write_frame`.
pub fn write_frame(
    pbc: &mut PutBitContext,
    ctx: &mut Vp9CbsContext,
    h: &Vp9RawFrameHeader,
) -> Result<(), i32> {
    write_uncompressed_header(pbc, ctx, h)?;
    write_trailing_bits(pbc)
}

// ---------------------------------------------------------------------------
// Superframe index (cbs_vp9.c / cbs_vp9_syntax_template.c)
// ---------------------------------------------------------------------------

/// `cbs_vp9_read_superframe_index`.
pub fn read_superframe_index(gbc: &mut GetBitContext<'_>) -> Result<Vp9RawSuperframeIndex, i32> {
    let mut sfi = Vp9RawSuperframeIndex::default();
    sfi.superframe_marker = f(gbc, 3)? as u8;
    sfi.bytes_per_framesize_minus_1 = f(gbc, 2)? as u8;
    sfi.frames_in_superframe_minus_1 = f(gbc, 3)? as u8;

    for i in 0..=sfi.frames_in_superframe_minus_1 as usize {
        let width = 8 * (i32::from(sfi.bytes_per_framesize_minus_1) + 1);
        sfi.frame_sizes[i] = read_le(gbc, width)?;
    }

    sfi.superframe_marker = f(gbc, 3)? as u8;
    sfi.bytes_per_framesize_minus_1 = f(gbc, 2)? as u8;
    sfi.frames_in_superframe_minus_1 = f(gbc, 3)? as u8;
    Ok(sfi)
}

/// `cbs_vp9_write_superframe_index`.
pub fn write_superframe_index(
    pbc: &mut PutBitContext,
    sfi: &Vp9RawSuperframeIndex,
) -> Result<(), i32> {
    wf(pbc, 3, u32::from(sfi.superframe_marker))?;
    wf(pbc, 2, u32::from(sfi.bytes_per_framesize_minus_1))?;
    wf(pbc, 3, u32::from(sfi.frames_in_superframe_minus_1))?;

    for i in 0..=sfi.frames_in_superframe_minus_1 as usize {
        let width = 8 * (i32::from(sfi.bytes_per_framesize_minus_1) + 1);
        write_le(pbc, width, sfi.frame_sizes[i]);
    }

    wf(pbc, 3, u32::from(sfi.superframe_marker))?;
    wf(pbc, 2, u32::from(sfi.bytes_per_framesize_minus_1))?;
    wf(pbc, 3, u32::from(sfi.frames_in_superframe_minus_1))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Fragment operations (cbs_vp9.c)
// ---------------------------------------------------------------------------

/// `cbs_vp9_split_fragment`: splits a VP9 superframe into its component frame
/// byte ranges (each returned as an owned byte vector). Empty input returns
/// `AVERROR_INVALIDDATA`.
pub fn split_fragment(data: &[u8]) -> Result<Vec<Vec<u8>>, i32> {
    if data.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }

    // Last byte in the packet.
    let superframe_header = data[data.len() - 1];

    if (superframe_header & 0xe0) == 0xc0 {
        let index_size = 2
            + (((superframe_header & 0x18) >> 3) as usize + 1)
                * ((superframe_header & 0x07) as usize + 1);

        if index_size > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        let index_data = &data[data.len() - index_size..];
        let mut gbc = GetBitContext::init_get_bits(index_data);
        let sfi = read_superframe_index(&mut gbc)?;

        let mut units = Vec::new();
        let mut pos: usize = 0;
        let frames = sfi.frames_in_superframe_minus_1 as usize + 1;
        for i in 0..frames {
            let size = sfi.frame_sizes[i] as usize;
            let remaining = data.len() - index_size;
            if pos > remaining || size > remaining - pos {
                return Err(AVERROR_INVALIDDATA);
            }
            units.push(data[pos..pos + size].to_vec());
            pos += size;
        }
        // C logs a warning for extra padding at the end of the superframe;
        // it is not an error.
        Ok(units)
    } else {
        Ok(vec![data.to_vec()])
    }
}

/// `cbs_vp9_read_unit`: parse one VP9 frame from bytes.
pub fn read_unit(ctx: &mut Vp9CbsContext, data: &[u8]) -> Result<Vp9RawFrame, i32> {
    let mut gbc = GetBitContext::init_get_bits(data);
    let mut frame = Vp9RawFrame::default();
    read_frame(&mut gbc, ctx, &mut frame.header)?;

    let pos = gbc.get_bits_count();
    // av_assert0(pos % 8 == 0);
    if pos % 8 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let pos = (pos / 8) as usize;
    // av_assert0(pos <= unit->data_size);
    if pos > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }

    if pos != data.len() {
        frame.data = data[pos..].to_vec();
    }

    Ok(frame)
}

/// `cbs_vp9_write_unit`: serialize the header and append the trailing bytes.
pub fn write_unit(ctx: &mut Vp9CbsContext, frame: &Vp9RawFrame) -> Result<Vec<u8>, i32> {
    let mut pbc = PutBitContext::new();
    write_frame(&mut pbc, ctx, &frame.header)?;
    let mut out = pbc.finish();
    out.extend_from_slice(&frame.data);
    Ok(out)
}

/// `cbs_vp9_assemble_fragment`: stitch already-serialized frame units into a
/// single frame or a superframe (literal port of the C assembler).
pub fn assemble_units(units: &[Vec<u8>]) -> Result<Vec<u8>, i32> {
    if units.len() == 1 {
        // Output is just the content of the single frame.
        return Ok(units[0].clone());
    }

    // Build superframe out of frames.
    if units.len() > VP9_MAX_FRAMES_IN_SUPERFRAME {
        return Err(AVERROR_EINVAL);
    }

    let mut max: usize = 0;
    for u in units {
        if max < u.len() {
            max = u.len();
        }
    }

    let size_len: usize = if max < 2 {
        1
    } else {
        (usize::BITS as usize - 1 - max.leading_zeros() as usize) / 8 + 1
    };
    if size_len > 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut sfi = Vp9RawSuperframeIndex {
        superframe_marker: VP9_SUPERFRAME_MARKER,
        bytes_per_framesize_minus_1: (size_len - 1) as u8,
        frames_in_superframe_minus_1: (units.len() - 1) as u8,
        frame_sizes: [0; VP9_MAX_FRAMES_IN_SUPERFRAME],
    };

    let mut size = 2usize;
    for (i, u) in units.iter().enumerate() {
        size += size_len + u.len();
        sfi.frame_sizes[i] = u.len() as u32;
    }

    let mut data = Vec::with_capacity(size);
    for u in units {
        data.extend_from_slice(u);
    }
    let mut pbc = PutBitContext::with_capacity(2 + units.len() * size_len);
    write_superframe_index(&mut pbc, &sfi)?;
    let index = pbc.finish();
    // The C assembler writes the superframe index at the end; the size math
    // above guarantees exactly 2 + nb_units * size_len bytes.
    if data.len() + index.len() != size {
        return Err(AVERROR_INVALIDDATA);
    }
    data.extend_from_slice(&index);
    Ok(data)
}

/// `cbs_vp9_assemble_fragment` for parsed frames: serialize every frame with
/// `write_unit` (updating `ctx` like the C framework does before assembling)
/// then assemble the unit bitstreams.
pub fn assemble_fragment(ctx: &mut Vp9CbsContext, frames: &[Vp9RawFrame]) -> Result<Vec<u8>, i32> {
    let mut units = Vec::with_capacity(frames.len());
    for frame in frames {
        units.push(write_unit(ctx, frame)?);
    }
    assemble_units(&units)
}

/// `cbs_vp9_flush`: clear the reference frame state.
pub fn flush(ctx: &mut Vp9CbsContext) {
    ctx.ref_frames = [Vp9ReferenceFrameState::default(); VP9_NUM_REF_FRAMES];
}
