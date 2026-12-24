//! VP8 coded-bitstream syntax - literal port of `libavcodec/cbs_vp8.c`,
//! `libavcodec/cbs_vp8_syntax_template.c` and `libavcodec/cbs_vp8.h`
//! (FFmpeg release/9.1).
//!
//! The C file plugs into the generic CBS framework; this port keeps the same
//! split/read/write/assemble logic and the same bit-level behaviour as a
//! self-contained API. `Vp8RawFrameHeader` mirrors `VP8RawFrameHeader` field
//! for field, and the uncompressed header is read with the little-endian bit
//! reader (`init_get_bits8_le` + `get_bits_le`), while the compressed header
//! uses the ported VP8 boolean decoder (`CBSVP8BoolDecoder`).
//!
//! As in C, `cbs_vp8_write_unit` and `cbs_vp8_assemble_fragment` return
//! `AVERROR_PATCHWELCOME` (the upstream type has no writer). `read_unit`
//! records the update flags and the updated values only; un-updated
//! `coeff_prob` entries stay 0 because the C framework allocates zeroed unit
//! content and `cbs_vp8` never fills in the default probability tables.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_util::AVERROR_PATCHWELCOME;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `VP8_START_CODE_0`.
pub const VP8_START_CODE_0: u8 = 0x9D;
/// `VP8_START_CODE_1`.
pub const VP8_START_CODE_1: u8 = 0x01;
/// `VP8_START_CODE_2`.
pub const VP8_START_CODE_2: u8 = 0x2A;

/// `VP8_KEY_FRAME`.
pub const VP8_KEY_FRAME: u8 = 0;
/// `VP8_NON_KEY_FRAME`.
pub const VP8_NON_KEY_FRAME: u8 = 1;

/// `DEFAULT_PROB` (`cbs_vp8.c`).
const DEFAULT_PROB: u8 = 0x80;

/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;

/// `ff_vp8_token_update_probs[4][8][3][11]` (`vp8data.c`, verbatim).
pub const FF_VP8_TOKEN_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255],
            [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255],
            [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255],
            [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
];

/// `VP8RawFrameHeader` (`cbs_vp8.h`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vp8RawFrameHeader {
    // frame tag
    pub frame_type: u8,
    pub profile: u8,
    pub show_frame: u8,
    pub first_partition_length_in_bytes: u32,

    pub width: u16,
    pub horizontal_scale: u8,
    pub height: u16,
    pub vertical_scale: u8,

    // frame header
    pub color_space: u8,
    pub clamping_type: u8,

    // segmentation
    pub segmentation_enable: u8,
    pub update_segment_map: u8,
    pub update_segment_feature_data: u8,
    pub segment_feature_mode: u8,
    pub segment_qp_update: [u8; 4],
    pub segment_qp: [i8; 4],
    pub segment_loop_filter_level_update: [u8; 4],
    pub segment_loop_filter_level: [i8; 4],
    pub segment_probs_update: [u8; 3],
    pub segment_probs: [u8; 3],

    // loop filter
    pub loop_filter_type: u8,
    pub loop_filter_level: u8,
    pub loop_filter_sharpness: u8,
    pub mode_ref_lf_delta_enable: u8,
    pub mode_ref_lf_delta_update: u8,
    pub ref_lf_deltas_update: [u8; 4],
    pub ref_lf_deltas: [i8; 4],
    pub mode_lf_deltas_update: [u8; 4],
    pub mode_lf_deltas: [i8; 4],

    pub log2_token_partitions: u8,

    // qp
    pub base_qindex: u8,
    pub y1dc_delta_q_present: u8,
    pub y1dc_delta_q: i8,
    pub y2dc_delta_q_present: u8,
    pub y2dc_delta_q: i8,
    pub y2ac_delta_q_present: u8,
    pub y2ac_delta_q: i8,
    pub uvdc_delta_q_present: u8,
    pub uvdc_delta_q: i8,
    pub uvac_delta_q_present: u8,
    pub uvac_delta_q: i8,

    // ref
    pub refresh_golden_frame: u8,
    pub refresh_alternate_frame: u8,
    pub copy_buffer_to_golden: u8,
    pub copy_buffer_to_alternate: u8,
    pub ref_frame_sign_bias_golden: u8,
    pub ref_frame_sign_bias_alternate: u8,
    pub refresh_last_frame: u8,
    pub refresh_entropy_probs: u8,

    // token probs
    pub coeff_prob_update: [[[[u8; 11]; 3]; 8]; 4],
    pub coeff_prob: [[[[u8; 11]; 3]; 8]; 4],

    pub mb_no_skip_coeff: u8,
    pub prob_skip_false: u8,

    pub prob_intra: u8,
    pub prob_last: u8,
    pub prob_golden: u8,

    pub intra_16x16_prob_update: u8,
    pub intra_16x16_prob: [u8; 4],

    pub intra_chrome_prob_update: u8,
    pub intra_chrome_prob: [u8; 3],

    // mv probs
    pub mv_prob_update: [[u8; 19]; 2],
    pub mv_prob: [[u8; 19]; 2],
}

/// `VP8RawFrame` (`cbs_v8.h`): the parsed header plus the remaining bytes
/// after the header (`frame->data` / `frame->data_size` in C).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Vp8RawFrame {
    pub header: Vp8RawFrameHeader,
    /// Bytes after the parsed header (`unit->data + pos`).
    pub data: Vec<u8>,
}

/// `CBSVP8BoolDecoder` (`cbs_vp8.c`).
#[derive(Debug)]
pub struct Vp8BoolDecoder<'a> {
    gbc: GetBitContext<'a>,
    value: u8,
    range: u8,
    count: u8,
}

impl<'a> Vp8BoolDecoder<'a> {
    /// `cbs_vp8_bool_decoder_init`.
    #[must_use]
    pub fn init(gbc: GetBitContext<'a>) -> Self {
        Self {
            gbc,
            value: 0,
            range: 255,
            count: 0,
        }
    }

    /// `cbs_vp8_bool_decoder_fill_value`.
    fn fill_value(&mut self) -> bool {
        let bits = 8 - self.count;
        if self.count == 8 {
            return true;
        }
        if self.gbc.bits_left() >= i32::from(bits) {
            // Trap: even though the unit reader uses init_get_bits8_le, the
            // C bool decoder calls plain `get_bits` (big-endian), not
            // `get_bits_le`.
            self.value |= self.gbc.get_bits(i32::from(bits)) as u8;
            self.count += bits;
        }
        self.count == 8
    }

    /// `cbs_vp8_bool_decoder_read_bool`.
    pub fn read_bool(&mut self, prob: u8, output: &mut u8) -> Result<(), i32> {
        let split = (1i32 + (((i32::from(self.range) - 1) * i32::from(prob)) >> 8)) as u8;

        if !self.fill_value() {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.value >= split {
            *output = 1;
            self.range -= split;
            self.value -= split;
        } else {
            *output = 0;
            self.range = split;
        }

        while self.range < 128 {
            self.value <<= 1;
            self.range <<= 1;
            self.count = self.count.wrapping_sub(1);
        }

        Ok(())
    }

    /// `cbs_vp8_bool_decoder_read_literal`.
    pub fn read_literal(&mut self, prob: u8, num_bits: u32, output: &mut u32) -> Result<(), i32> {
        *output = 0;
        let mut num_bits = num_bits;
        while num_bits > 0 {
            let mut bit_output: u8 = 0;
            self.read_bool(prob, &mut bit_output)?;
            *output = (*output << 1) | u32::from(bit_output);
            num_bits -= 1;
        }
        Ok(())
    }

    /// `cbs_vp8_bool_decoder_read_unsigned`.
    fn read_unsigned(&mut self, width: i32, prob: u8, write_to: &mut u32) -> Result<(), i32> {
        if !(0..=8).contains(&width) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut value: u32 = 0;
        self.read_literal(prob, width as u32, &mut value)?;
        *write_to = value;
        Ok(())
    }

    /// `cbs_vp8_bool_decoder_read_signed`.
    fn read_signed(&mut self, width: i32, prob: u8, write_to: &mut i32) -> Result<(), i32> {
        if !(0..=8).contains(&width) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut value: u32 = 0;
        self.read_literal(prob, width as u32, &mut value)?;
        let mut sign: u8 = 0;
        self.read_bool(prob, &mut sign)?;
        let mut value = value as i32;
        if sign != 0 {
            value = -value;
        }
        *write_to = value;
        Ok(())
    }
}

/// `cbs_vp8_read_unsigned_le`.
fn read_unsigned_le(
    gbc: &mut GetBitContext<'_>,
    width: i32,
    range_min: u32,
    range_max: u32,
) -> Result<u32, i32> {
    if !(1..=24).contains(&width) {
        return Err(AVERROR_INVALIDDATA);
    }
    if gbc.bits_left() < width {
        return Err(AVERROR_INVALIDDATA);
    }
    let value = gbc.get_bits_le(width);
    if value < range_min || value > range_max {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `MAX_UINT_BITS(width)` for 1 <= width <= 24.
#[inline]
fn max_uint_bits(width: i32) -> u32 {
    (1u32 << width) - 1
}

/// `f(width, name)` in the uncompressed header (`cbs_vp8_read_unsigned_le`).
fn f(gbc: &mut GetBitContext<'_>, width: i32) -> Result<u32, i32> {
    read_unsigned_le(gbc, width, 0, max_uint_bits(width))
}

/// `fixed(width, name, value)`.
fn fixed(gbc: &mut GetBitContext<'_>, width: i32, value: u32) -> Result<(), i32> {
    let _ = read_unsigned_le(gbc, width, value, value)?;
    Ok(())
}

/// `bc_f(width, name)`: bool-decoder unsigned with DEFAULT_PROB, field u8.
fn bc_f(bd: &mut Vp8BoolDecoder<'_>, width: i32) -> Result<u32, i32> {
    let mut value = 0u32;
    bd.read_unsigned(width, DEFAULT_PROB, &mut value)?;
    Ok(value)
}

/// `bc_b(name)`: bool-decoder 1-bit unsigned with DEFAULT_PROB.
fn bc_b(bd: &mut Vp8BoolDecoder<'_>) -> Result<u8, i32> {
    Ok(bc_f(bd, 1)? as u8)
}

/// `bc_b_prob(prob, name)`: bool-decoder 1-bit unsigned with explicit prob.
fn bc_b_prob(bd: &mut Vp8BoolDecoder<'_>, prob: u8) -> Result<u8, i32> {
    let mut value = 0u32;
    bd.read_unsigned(1, prob, &mut value)?;
    Ok(value as u8)
}

/// `bc_s(width, name)`: bool-decoder signed, truncated to i8 on store.
fn bc_s(bd: &mut Vp8BoolDecoder<'_>, width: i32) -> Result<i8, i32> {
    let mut value = 0i32;
    bd.read_signed(width, DEFAULT_PROB, &mut value)?;
    Ok(value as i8)
}

/// `cbs_vp8_read_uncompressed_header` (the `frame_tag` syntax function).
fn read_uncompressed_header(
    gbc: &mut GetBitContext<'_>,
    h: &mut Vp8RawFrameHeader,
) -> Result<(), i32> {
    // f(1, frame_type);
    h.frame_type = f(gbc, 1)? as u8;
    // f(3, profile);
    h.profile = f(gbc, 3)? as u8;
    // f(1, show_frame);
    h.show_frame = f(gbc, 1)? as u8;
    // f(19, first_partition_length_in_bytes);
    h.first_partition_length_in_bytes = f(gbc, 19)?;

    if h.frame_type == VP8_KEY_FRAME {
        // fixed(8, start_code_0, VP8_START_CODE_0);
        fixed(gbc, 8, u32::from(VP8_START_CODE_0))?;
        // fixed(8, start_code_1, VP8_START_CODE_1);
        fixed(gbc, 8, u32::from(VP8_START_CODE_1))?;
        // fixed(8, start_code_2, VP8_START_CODE_2);
        fixed(gbc, 8, u32::from(VP8_START_CODE_2))?;

        // f(14, width);
        h.width = f(gbc, 14)? as u16;
        // f(2, horizontal_scale);
        h.horizontal_scale = f(gbc, 2)? as u8;
        // f(14, height);
        h.height = f(gbc, 14)? as u16;
        // f(2, vertical_scale);
        h.vertical_scale = f(gbc, 2)? as u8;
    }

    Ok(())
}

/// `update_segmentation` (`cbs_vp8_syntax_template.c`).
fn update_segmentation(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    h.update_segment_map = bc_b(bd)?;
    h.update_segment_feature_data = bc_b(bd)?;

    if h.update_segment_feature_data != 0 {
        h.segment_feature_mode = bc_b(bd)?;
        // quantizer
        for i in 0..4 {
            h.segment_qp_update[i] = bc_b(bd)?;
            if h.segment_qp_update[i] != 0 {
                h.segment_qp[i] = bc_s(bd, 7)?;
            }
        }
        // loop filter
        for i in 0..4 {
            h.segment_loop_filter_level_update[i] = bc_b(bd)?;
            if h.segment_loop_filter_level_update[i] != 0 {
                h.segment_loop_filter_level[i] = bc_s(bd, 6)?;
            }
        }
    }

    if h.update_segment_map != 0 {
        for i in 0..3 {
            h.segment_probs_update[i] = bc_b(bd)?;
            if h.segment_probs_update[i] != 0 {
                h.segment_probs[i] = bc_f(bd, 8)? as u8;
            }
        }
    }

    Ok(())
}

/// `mode_ref_lf_deltas`.
fn mode_ref_lf_deltas(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    h.mode_ref_lf_delta_enable = bc_f(bd, 1)? as u8;
    if h.mode_ref_lf_delta_enable != 0 {
        h.mode_ref_lf_delta_update = bc_b(bd)?;
        if h.mode_ref_lf_delta_update != 0 {
            // ref_lf_deltas
            for i in 0..4 {
                h.ref_lf_deltas_update[i] = bc_b(bd)?;
                if h.ref_lf_deltas_update[i] != 0 {
                    h.ref_lf_deltas[i] = bc_s(bd, 6)?;
                }
            }
            // mode_lf_deltas
            for i in 0..4 {
                h.mode_lf_deltas_update[i] = bc_b(bd)?;
                if h.mode_lf_deltas_update[i] != 0 {
                    h.mode_lf_deltas[i] = bc_s(bd, 6)?;
                }
            }
        }
    }
    Ok(())
}

/// `quantization_params`.
fn quantization_params(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    h.base_qindex = bc_f(bd, 7)? as u8;

    h.y1dc_delta_q_present = bc_b(bd)?;
    if h.y1dc_delta_q_present != 0 {
        h.y1dc_delta_q = bc_s(bd, 4)?;
    }
    h.y2dc_delta_q_present = bc_b(bd)?;
    if h.y2dc_delta_q_present != 0 {
        h.y2dc_delta_q = bc_s(bd, 4)?;
    }
    h.y2ac_delta_q_present = bc_b(bd)?;
    if h.y2ac_delta_q_present != 0 {
        h.y2ac_delta_q = bc_s(bd, 4)?;
    }
    h.uvdc_delta_q_present = bc_b(bd)?;
    if h.uvdc_delta_q_present != 0 {
        h.uvdc_delta_q = bc_s(bd, 4)?;
    }
    h.uvac_delta_q_present = bc_b(bd)?;
    if h.uvac_delta_q_present != 0 {
        h.uvac_delta_q = bc_s(bd, 4)?;
    }
    Ok(())
}

/// `update_token_probs`.
fn update_token_probs(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for l in 0..11 {
                    let prob = FF_VP8_TOKEN_UPDATE_PROBS[i][j][k][l];
                    let update = bc_b_prob(bd, prob)?;
                    h.coeff_prob_update[i][j][k][l] = update;
                    if update != 0 {
                        h.coeff_prob[i][j][k][l] = bc_f(bd, 8)? as u8;
                    }
                }
            }
        }
    }
    Ok(())
}

/// `update_mv_probs`.
fn update_mv_probs(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    for i in 0..2 {
        for j in 0..19 {
            h.mv_prob_update[i][j] = bc_b(bd)?;
            if h.mv_prob_update[i][j] != 0 {
                h.mv_prob[i][j] = bc_f(bd, 7)? as u8;
            }
        }
    }
    Ok(())
}

/// `frame_header` (`cbs_vp8_syntax_template.c`).
fn frame_header(bd: &mut Vp8BoolDecoder<'_>, h: &mut Vp8RawFrameHeader) -> Result<(), i32> {
    if h.frame_type == VP8_KEY_FRAME {
        h.color_space = bc_f(bd, 1)? as u8;
        h.clamping_type = bc_f(bd, 1)? as u8;
    }

    h.segmentation_enable = bc_f(bd, 1)? as u8;
    if h.segmentation_enable != 0 {
        update_segmentation(bd, h)?;
    }

    h.loop_filter_type = bc_f(bd, 1)? as u8;
    h.loop_filter_level = bc_f(bd, 6)? as u8;
    h.loop_filter_sharpness = bc_f(bd, 3)? as u8;

    mode_ref_lf_deltas(bd, h)?;

    h.log2_token_partitions = bc_f(bd, 2)? as u8;

    quantization_params(bd, h)?;

    if h.frame_type != VP8_KEY_FRAME {
        h.refresh_golden_frame = bc_f(bd, 1)? as u8;
        h.refresh_alternate_frame = bc_f(bd, 1)? as u8;
        if h.refresh_golden_frame == 0 {
            h.copy_buffer_to_golden = bc_f(bd, 2)? as u8;
        }
        if h.refresh_alternate_frame == 0 {
            h.copy_buffer_to_alternate = bc_f(bd, 2)? as u8;
        }
        h.ref_frame_sign_bias_golden = bc_f(bd, 1)? as u8;
        h.ref_frame_sign_bias_alternate = bc_f(bd, 1)? as u8;
    }
    h.refresh_entropy_probs = bc_f(bd, 1)? as u8;
    if h.frame_type != VP8_KEY_FRAME {
        h.refresh_last_frame = bc_f(bd, 1)? as u8;
    }

    update_token_probs(bd, h)?;

    h.mb_no_skip_coeff = bc_f(bd, 1)? as u8;
    if h.mb_no_skip_coeff != 0 {
        h.prob_skip_false = bc_f(bd, 8)? as u8;
    }

    if h.frame_type != VP8_KEY_FRAME {
        h.prob_intra = bc_f(bd, 8)? as u8;
        h.prob_last = bc_f(bd, 8)? as u8;
        h.prob_golden = bc_f(bd, 8)? as u8;

        // intra_16x16_prob
        h.intra_16x16_prob_update = bc_b(bd)?;
        if h.intra_16x16_prob_update != 0 {
            for i in 0..4 {
                h.intra_16x16_prob[i] = bc_f(bd, 8)? as u8;
            }
        }

        // intra_chroma_prob
        h.intra_chrome_prob_update = bc_b(bd)?;
        if h.intra_chrome_prob_update != 0 {
            for i in 0..3 {
                h.intra_chrome_prob[i] = bc_f(bd, 8)? as u8;
            }
        }

        update_mv_probs(bd, h)?;
    }

    Ok(())
}

/// `cbs_vp8_split_fragment` for one packet: rejects empty input with
/// `AVERROR_INVALIDDATA`, otherwise yields a single unit holding all bytes.
pub fn split_fragment(data: &[u8]) -> Result<Vec<Vec<u8>>, i32> {
    if data.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(vec![data.to_vec()])
}

/// `cbs_vp8_read_unit`: parse one VP8 frame header.
pub fn read_unit(data: &[u8]) -> Result<Vp8RawFrame, i32> {
    // init_get_bits8_le() rejects byte_size > INT_MAX / 8 with AVERROR(EINVAL).
    if data.len() > (i32::MAX as usize) / 8 {
        return Err(AVERROR_EINVAL);
    }
    let mut frame = Vp8RawFrame::default();
    let mut gbc = GetBitContext::init_get_bits(data);

    read_uncompressed_header(&mut gbc, &mut frame.header)?;

    let pos = gbc.get_bits_count();
    // av_assert0(pos % 8 == 0);
    if pos % 8 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut bool_decoder = Vp8BoolDecoder::init(gbc);
    frame_header(&mut bool_decoder, &mut frame.header)?;

    let mut pos = bool_decoder.gbc.get_bits_count();
    // Position may not be byte-aligned after compressed header; Round up byte
    // count for accurate data positioning.
    pos = (pos + 7) / 8;
    // av_assert0(pos <= unit->data_size);
    if pos < 0 || pos as usize > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    frame.data = data[pos as usize..].to_vec();

    Ok(frame)
}

/// `cbs_vp8_write_unit`: upstream returns `AVERROR_PATCHWELCOME`.
pub fn write_unit(_frame: &Vp8RawFrame) -> Result<Vec<u8>, i32> {
    Err(AVERROR_PATCHWELCOME)
}

/// `cbs_vp8_assemble_fragment`: upstream returns `AVERROR_PATCHWELCOME`.
pub fn assemble_fragment(_units: &[Vp8RawFrame]) -> Result<Vec<u8>, i32> {
    Err(AVERROR_PATCHWELCOME)
}
