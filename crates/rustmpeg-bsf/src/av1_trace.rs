//! AV1 CBS tracing for `trace_headers`
//! (`libavcodec/cbs_av1.c` / `cbs_av1_syntax_template.c`, READ side,
//! release/9.1).
//!
//! Literal port of the C read path with the trace calls enabled.  The
//! parsing state (`CodedBitstreamAV1Context`, `AV1RawSequenceHeader`,
//! `AV1RawFrameHeader`) is the subset already ported in [`crate::av1_cbs`];
//! this module only adds the tracing syntax reader and the OBU-level
//! dispatch of `cbs_av1_read_unit`.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

use crate::av1_cbs::{
    AV1_CSP_COLOCATED, AV1_CSP_UNKNOWN, AV1_FRAME_INTER, AV1_FRAME_INTRA_ONLY, AV1_FRAME_KEY,
    AV1_FRAME_SWITCH, AV1_GM_ABS_ALPHA_BITS, AV1_GM_ABS_TRANS_BITS, AV1_GM_ABS_TRANS_ONLY_BITS,
    AV1_GM_ALPHA_PREC_BITS, AV1_GM_TRANS_ONLY_PREC_BITS, AV1_GM_TRANS_PREC_BITS,
    AV1_INTERPOLATION_FILTER_SWITCHABLE, AV1_MAX_SEGMENTS, AV1_MAX_TILE_AREA, AV1_MAX_TILE_COLS,
    AV1_MAX_TILE_ROWS, AV1_MAX_TILE_WIDTH, AV1_NUM_REF_FRAMES, AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER,
    AV1_OBU_METADATA, AV1_OBU_PADDING, AV1_OBU_REDUNDANT_FRAME_HEADER, AV1_OBU_SEQUENCE_HEADER,
    AV1_OBU_TEMPORAL_DELIMITER, AV1_OBU_TILE_GROUP, AV1_OBU_TILE_LIST, AV1_ONLY_4X4,
    AV1_PRIMARY_REF_NONE, AV1_REF_FRAME_ALTREF, AV1_REF_FRAME_ALTREF2, AV1_REF_FRAME_BWDREF,
    AV1_REF_FRAME_GOLDEN, AV1_REF_FRAME_INTRA, AV1_REF_FRAME_LAST, AV1_REF_FRAME_LAST2,
    AV1_REF_FRAME_LAST3, AV1_REFS_PER_FRAME, AV1_RESTORE_NONE, AV1_SEG_LVL_ALT_Q, AV1_SEG_LVL_MAX,
    AV1_SELECT_INTEGER_MV, AV1_SELECT_SCREEN_CONTENT_TOOLS, AV1_SUPERRES_DENOM_MIN,
    AV1_SUPERRES_NUM, AV1_TOTAL_REFS_PER_FRAME, AV1_TX_MODE_LARGEST, AV1_TX_MODE_SELECT,
    AV1_WARP_MODEL_AFFINE, AV1_WARP_MODEL_IDENTITY, AV1_WARP_MODEL_ROTZOOM,
    AV1_WARP_MODEL_TRANSLATION, CbsAv1Context, FrameHeader, SequenceHeader,
};

use crate::h264_cbs::max_uint_bits;
use crate::trace_headers::Tr;

const AV1_SCALABILITY_SS: u64 = 14;

/// Subscript list helper: `SUBSCRIPTS(subs, ...)` in the C syntax macros.
fn subs(values: &[i32]) -> Vec<i32> {
    if values.is_empty() {
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(values.len() + 1);
        out.push(values.len() as i32);
        out.extend_from_slice(values);
        out
    }
}

/// `av_log2` for 32-bit values (floor log2).
fn av_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// `cbs_av1_tile_log2`.
fn tile_log2(blksize: i32, target: i32) -> i32 {
    let mut k = 0;
    while (blksize << k) < target {
        k += 1;
    }
    k
}

/// `cbs_av1_get_relative_dist`.
fn get_relative_dist(seq: &SequenceHeader, a: u32, b: u32) -> i32 {
    if seq.enable_order_hint == 0 {
        return 0;
    }
    let mut diff = a.wrapping_sub(b);
    let m = 1u32 << seq.order_hint_bits_minus_1;
    diff = (diff & (m - 1)).wrapping_sub(diff & m);
    diff as i32
}

/// Reads one bit at bit offset `pos`.
fn bit_at(data: &[u8], pos: usize) -> u8 {
    let byte = data.get(pos >> 3).copied().unwrap_or(0);
    (byte >> (7 - (pos & 7))) & 1
}

// ---------------------------------------------------------------------------
// AV1 trace primitives (cbs_av1.c)
// ---------------------------------------------------------------------------

impl<'a> Tr<'a> {
    pub(crate) fn av1_fb(&mut self, width: i32, name: &str) -> Result<u32, i32> {
        self.u(width, name, &[], 0, u32::MAX)
    }

    pub(crate) fn av1_fc(
        &mut self,
        width: i32,
        name: &str,
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        self.u(width, name, &[], range_min, range_max)
    }

    pub(crate) fn av1_flags(&mut self, name: &str, subscripts: &[i32]) -> Result<u32, i32> {
        self.u(1, name, subscripts, 0, 1)
    }

    pub(crate) fn av1_fbs(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
    ) -> Result<u32, i32> {
        self.u(width, name, subscripts, 0, max_uint_bits(width))
    }

    pub(crate) fn av1_fcs(
        &mut self,
        width: i32,
        name: &str,
        range_min: u32,
        range_max: u32,
        subscripts: &[i32],
    ) -> Result<u32, i32> {
        self.u(width, name, subscripts, range_min, range_max)
    }

    pub(crate) fn av1_sus(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
    ) -> Result<i32, i32> {
        self.i(
            width,
            name,
            subscripts,
            -(1i32 << (width - 1)),
            (1i32 << (width - 1)) - 1,
        )
    }

    /// `cbs_av1_read_uvlc`.
    pub(crate) fn av1_uvlc(
        &mut self,
        name: &str,
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        let mut zeroes = 0u32;
        while zeroes < 32 {
            if self.gb.bits_left() < 1 {
                self.lines
                    .push(format!("Invalid uvlc code at {name}: bitstream ended."));
                return Err(AVERROR_INVALIDDATA);
            }
            if self.gb.get_bits1() != 0 {
                break;
            }
            zeroes += 1;
        }
        if zeroes >= 32 {
            self.lines.push(format!(
                "Thirty-two zero bits in {name} uvlc code: considered invalid due to \
                 conflicting standard and reference decoder behaviour."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        if self.gb.bits_left() < zeroes as i32 {
            self.lines
                .push(format!("Invalid uvlc code at {name}: bitstream ended."));
            return Err(AVERROR_INVALIDDATA);
        }
        let bits_value = self.gb.get_bits_long(zeroes as i32);
        let value = bits_value + (1u32 << zeroes) - 1;
        let length = self.gb.get_bits_count() - start.get_bits_count();
        self.trace_element(start, length, name, &[], i64::from(value));
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `cbs_av1_read_ns`.
    pub(crate) fn av1_ns(&mut self, n: u32, name: &str, subscripts: &[i32]) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        debug_assert!(n > 0);
        let w = av_log2(n) + 1;
        let m = (1u32 << w) - n;
        if self.gb.bits_left() < w as i32 {
            self.lines.push(format!(
                "Invalid non-symmetric value at {name}: bitstream ended."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        let v = if w > 1 {
            self.gb.get_bits(w as i32 - 1)
        } else {
            0
        };
        let value = if v < m {
            v
        } else {
            let extra_bit = self.gb.get_bits1();
            (v << 1) - m + extra_bit
        };
        let length = self.gb.get_bits_count() - start.get_bits_count();
        self.trace_element(start, length, name, subscripts, i64::from(value));
        Ok(value)
    }

    /// `cbs_av1_read_increment`.
    pub(crate) fn av1_increment(
        &mut self,
        range_min: u32,
        range_max: u32,
        name: &str,
    ) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        debug_assert!(range_min <= range_max && range_max - range_min < 32);
        let mut value = range_min;
        while value < range_max {
            if self.gb.bits_left() < 1 {
                self.lines.push(format!(
                    "Invalid increment value at {name}: bitstream ended."
                ));
                return Err(AVERROR_INVALIDDATA);
            }
            if self.gb.get_bits1() != 0 {
                value += 1;
            } else {
                break;
            }
        }
        let length = self.gb.get_bits_count() - start.get_bits_count();
        self.trace_element(start, length, name, &[], i64::from(value));
        Ok(value)
    }

    /// `cbs_av1_read_subexp`.
    pub(crate) fn av1_subexp(
        &mut self,
        range_max: u32,
        name: &str,
        subscripts: &[i32],
    ) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        debug_assert!(range_max > 0);
        let max_len = av_log2(range_max - 1) - 3;
        let len = self.av1_increment(0, max_len, "subexp_more_bits")?;
        let (range_bits, range_offset) = if len != 0 {
            (2 + len, 1u32 << (2 + len))
        } else {
            (3, 0)
        };
        let value = if len < max_len {
            self.ub(range_bits as i32, "subexp_bits", &[])?
        } else {
            self.av1_ns(range_max - range_offset, "subexp_final_bits", &[])?
        };
        let value = value + range_offset;
        // CBS_TRACE_READ_END_VALUE_ONLY: no bits, position of the start.
        self.trace_element(start, 0, name, subscripts, i64::from(value));
        Ok(value)
    }

    /// `delta_q(name)` macro.
    pub(crate) fn av1_delta_q(&mut self, name: &str) -> Result<i8, i32> {
        let delta_coded = self.av1_flags(&format!("{name}.delta_coded"), &[])?;
        if delta_coded != 0 {
            Ok(self.av1_sus(7, &format!("{name}.delta_q"), &[])? as i8)
        } else {
            Ok(0)
        }
    }

    /// `cbs_av1_read_leb128`.
    pub(crate) fn av1_leb128(&mut self, name: &str) -> Result<u64, i32> {
        let start = self.gb.clone_ctx();
        let mut value: u64 = 0;
        for i in 0..8 {
            if self.gb.bits_left() < 8 {
                self.lines
                    .push(format!("Invalid leb128 at {name}: bitstream ended."));
                return Err(AVERROR_INVALIDDATA);
            }
            let byte = self.gb.get_bits(8);
            value |= u64::from(byte & 0x7f) << (i * 7);
            if byte & 0x80 == 0 {
                break;
            }
        }
        if value > u64::from(u32::MAX) {
            return Err(AVERROR_INVALIDDATA);
        }
        let length = self.gb.get_bits_count() - start.get_bits_count();
        self.trace_element(start, length, name, &[], value as i64);
        Ok(value)
    }

    /// `cbs_av1_get_payload_bytes_left`.
    pub(crate) fn av1_payload_bytes_left(&self) -> usize {
        let mut tmp = self.gb.clone_ctx();
        let mut size = 0usize;
        let mut i = 0usize;
        while tmp.bits_left() >= 8 {
            if tmp.get_bits(8) != 0 {
                size = i;
            }
            i += 1;
        }
        size
    }

    /// `cbs_av1_read_trailing_bits`.
    fn av1_trailing_bits(&mut self, nb_bits: i32) -> Result<(), i32> {
        debug_assert!(nb_bits > 0);
        self.fixed(1, "trailing_one_bit", 1)?;
        let mut nb = nb_bits - 1;
        while nb > 0 {
            self.fixed(1, "trailing_zero_bit", 0)?;
            nb -= 1;
        }
        Ok(())
    }

    /// `cbs_av1_read_byte_alignment`.
    fn av1_byte_alignment(&mut self) -> Result<(), i32> {
        while self.position() % 8 != 0 {
            self.fixed(1, "zero_bit", 0)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// OBU level state and dispatch (cbs_av1.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct Av1ObuHeader {
    obu_type: u8,
    obu_extension_flag: u8,
    obu_has_size_field: u8,
    temporal_id: u8,
    spatial_id: u8,
}

/// CBS state of the AV1 trace: the shared `CodedBitstreamAV1Context` plus the
/// currently active sequence/frame header, mirroring the C private context.
#[derive(Default)]
pub(crate) struct Av1TraceState {
    cbs: CbsAv1Context,
    seq: SequenceHeader,
    have_seq: bool,
    fh: FrameHeader,
}

impl Clone for Av1TraceState {
    fn clone(&self) -> Self {
        Self {
            cbs: self.cbs.clone(),
            seq: self.seq.clone(),
            have_seq: self.have_seq,
            fh: self.fh.clone(),
        }
    }
}

impl std::fmt::Debug for Av1TraceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Av1TraceState")
    }
}

impl Av1TraceState {
    /// `cbs_av1_split_fragment` + `cbs_av1_read_unit` for every OBU.
    pub(crate) fn read_fragment(
        &mut self,
        data: &[u8],
        header: bool,
        lines: &mut Vec<String>,
    ) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let units = crate::av1_cbs::split_fragment(data, header)?;
        for (i, unit) in units.iter().enumerate() {
            let mut tr = Tr::new(&unit.raw);
            let result = self.read_unit(&mut tr, unit);
            lines.append(&mut tr.lines);
            if let Err(err) = result {
                lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    unit.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `cbs_av1_read_unit`.
    fn read_unit(&mut self, tr: &mut Tr, unit: &crate::av1_cbs::Av1Unit) -> Result<(), i32> {
        let mut oh = Av1ObuHeader::default();
        self.read_obu_header(tr, &mut oh)?;

        let obu_size: u64 = if oh.obu_has_size_field != 0 {
            tr.av1_leb128("obu_size")?
        } else {
            if unit.raw.len() < 1 + oh.obu_extension_flag as usize {
                tr.lines.push(format!(
                    "Invalid OBU length: unit too short ({}).",
                    unit.raw.len()
                ));
                return Err(AVERROR_INVALIDDATA);
            }
            (unit.raw.len() - 1 - oh.obu_extension_flag as usize) as u64
        };
        let start_pos = tr.position();

        match oh.obu_type {
            AV1_OBU_SEQUENCE_HEADER => {
                self.sequence_header_obu(tr)?;
                self.have_seq = true;
            }
            AV1_OBU_TEMPORAL_DELIMITER => {
                tr.header("Temporal Delimiter");
                self.cbs.seen_frame_header = false;
            }
            AV1_OBU_FRAME_HEADER => self.frame_header_obu(tr, false)?,
            AV1_OBU_REDUNDANT_FRAME_HEADER => self.frame_header_obu(tr, true)?,
            AV1_OBU_FRAME => {
                self.frame_obu(tr)?;
                self.tile_group_obu(tr, unit)?;
            }
            AV1_OBU_TILE_GROUP => {
                self.tile_group_obu(tr, unit)?;
            }
            AV1_OBU_TILE_LIST => {
                self.tile_list_obu(tr)?;
                Self::ref_tile_data(tr, unit.raw.len())?;
            }
            AV1_OBU_METADATA => self.metadata_obu(tr)?,
            AV1_OBU_PADDING => self.padding_obu(tr)?,
            _ => return Err(rustmpeg_util::error::averror(38)), // AVERROR(ENOSYS)
        }

        let end_pos = tr.position();
        debug_assert!(end_pos <= unit.raw.len() as i32 * 8);

        if obu_size > 0
            && oh.obu_type != AV1_OBU_TILE_GROUP
            && oh.obu_type != AV1_OBU_TILE_LIST
            && oh.obu_type != AV1_OBU_FRAME
        {
            let nb_bits = (obu_size * 8)
                .wrapping_add(start_pos as u64)
                .wrapping_sub(end_pos as u64) as u32 as i32;
            if nb_bits <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            tr.av1_trailing_bits(nb_bits)?;
        }
        Ok(())
    }

    /// `obu_header()`.
    fn read_obu_header(&mut self, tr: &mut Tr, oh: &mut Av1ObuHeader) -> Result<(), i32> {
        tr.header("OBU header");
        tr.fixed(1, "obu_forbidden_bit", 0)?;
        oh.obu_type = tr.av1_fc(4, "obu_type", 0, AV1_OBU_PADDING as u32)? as u8;
        oh.obu_extension_flag = tr.av1_flags("obu_extension_flag", &[])? as u8;
        oh.obu_has_size_field = tr.av1_flags("obu_has_size_field", &[])? as u8;
        tr.fixed(1, "obu_reserved_1bit", 0)?;
        if oh.obu_extension_flag != 0 {
            oh.temporal_id = tr.av1_fb(3, "temporal_id")? as u8;
            oh.spatial_id = tr.av1_fb(2, "spatial_id")? as u8;
            tr.fixed(3, "extension_header_reserved_3bits", 0)?;
        }
        self.cbs.temporal_id = oh.temporal_id;
        self.cbs.spatial_id = oh.spatial_id;
        Ok(())
    }

    /// `cbs_av1_ref_tile_data`: only the error checks matter for tracing.
    fn ref_tile_data(tr: &mut Tr, unit_size: usize) -> Result<(), i32> {
        let pos = tr.position();
        if pos >= 8 * unit_size as i32 {
            tr.lines.push(format!(
                "Bitstream ended before any data in tile group ({pos} bits read)."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        debug_assert!(pos % 8 == 0);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Sequence header (cbs_av1_syntax_template.c)
    // -----------------------------------------------------------------------

    fn color_config(
        &mut self,
        tr: &mut Tr,
        cc: &mut crate::av1_cbs::ColorConfig,
        seq_profile: u8,
    ) -> Result<(), i32> {
        cc.high_bitdepth = tr.av1_flags("high_bitdepth", &[])? as u8;
        if seq_profile == 2 && cc.high_bitdepth != 0 {
            cc.twelve_bit = tr.av1_flags("twelve_bit", &[])? as u8;
            self.cbs.bit_depth = if cc.twelve_bit != 0 { 12 } else { 10 };
        } else {
            self.cbs.bit_depth = if cc.high_bitdepth != 0 { 10 } else { 8 };
        }
        if seq_profile == 1 {
            cc.mono_chrome = 0;
        } else {
            cc.mono_chrome = tr.av1_flags("mono_chrome", &[])? as u8;
        }
        self.cbs.num_planes = if cc.mono_chrome != 0 { 1 } else { 3 };

        cc.color_description_present_flag =
            tr.av1_flags("color_description_present_flag", &[])? as u8;
        if cc.color_description_present_flag != 0 {
            cc.color_primaries = tr.av1_fb(8, "color_primaries")? as u8;
            cc.transfer_characteristics = tr.av1_fb(8, "transfer_characteristics")? as u8;
            cc.matrix_coefficients = tr.av1_fb(8, "matrix_coefficients")? as u8;
        } else {
            cc.color_primaries = 2; // AVCOL_PRI_UNSPECIFIED
            cc.transfer_characteristics = 2; // AVCOL_TRC_UNSPECIFIED
            cc.matrix_coefficients = 2; // AVCOL_SPC_UNSPECIFIED
        }

        if cc.mono_chrome != 0 {
            cc.color_range = tr.av1_flags("color_range", &[])? as u8;
            cc.subsampling_x = 1;
            cc.subsampling_y = 1;
            cc.chroma_sample_position = AV1_CSP_UNKNOWN;
            cc.separate_uv_delta_q = 0;
        } else if cc.color_primaries == 1
            && cc.transfer_characteristics == 13
            && cc.matrix_coefficients == 0
        {
            cc.color_range = 1;
            cc.subsampling_x = 0;
            cc.subsampling_y = 0;
            cc.separate_uv_delta_q = tr.av1_flags("separate_uv_delta_q", &[])? as u8;
        } else {
            cc.color_range = tr.av1_flags("color_range", &[])? as u8;
            if seq_profile == 0 {
                cc.subsampling_x = 1;
                cc.subsampling_y = 1;
            } else if seq_profile == 1 {
                cc.subsampling_x = 0;
                cc.subsampling_y = 0;
            } else if self.cbs.bit_depth == 12 {
                cc.subsampling_x = tr.av1_fb(1, "subsampling_x")? as u8;
                if cc.subsampling_x != 0 {
                    cc.subsampling_y = tr.av1_fb(1, "subsampling_y")? as u8;
                } else {
                    cc.subsampling_y = 0;
                }
            } else {
                cc.subsampling_x = 1;
                cc.subsampling_y = 0;
            }
            if cc.subsampling_x != 0 && cc.subsampling_y != 0 {
                cc.chroma_sample_position = tr.av1_fc(
                    2,
                    "chroma_sample_position",
                    AV1_CSP_UNKNOWN as u32,
                    AV1_CSP_COLOCATED as u32,
                )? as u8;
            }
            cc.separate_uv_delta_q = tr.av1_flags("separate_uv_delta_q", &[])? as u8;
        }
        Ok(())
    }

    fn timing_info(&mut self, tr: &mut Tr, ti: &mut crate::av1_cbs::TimingInfo) -> Result<(), i32> {
        ti.num_units_in_display_tick = tr.av1_fc(32, "num_units_in_display_tick", 1, u32::MAX)?;
        ti.time_scale = tr.av1_fc(32, "time_scale", 1, u32::MAX)?;
        ti.equal_picture_interval = tr.av1_flags("equal_picture_interval", &[])? as u8;
        if ti.equal_picture_interval != 0 {
            ti.num_ticks_per_picture_minus_1 =
                tr.av1_uvlc("num_ticks_per_picture_minus_1", 0, u32::MAX - 1)?;
        }
        Ok(())
    }

    fn decoder_model_info(
        &mut self,
        tr: &mut Tr,
        dmi: &mut crate::av1_cbs::DecoderModelInfo,
    ) -> Result<(), i32> {
        dmi.buffer_delay_length_minus_1 = tr.av1_fb(5, "buffer_delay_length_minus_1")? as u8;
        dmi.num_units_in_decoding_tick =
            tr.av1_fc(32, "num_units_in_decoding_tick", 1, u32::MAX)?;
        dmi.buffer_removal_time_length_minus_1 =
            tr.av1_fb(5, "buffer_removal_time_length_minus_1")? as u8;
        dmi.frame_presentation_time_length_minus_1 =
            tr.av1_fb(5, "frame_presentation_time_length_minus_1")? as u8;
        Ok(())
    }

    /// `sequence_header_obu`.
    fn sequence_header_obu(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("Sequence Header");
        self.cbs.seen_frame_header = false;
        let mut seq = self.seq.clone();

        seq.seq_profile = tr.av1_fc(3, "seq_profile", 0, 2)? as u8;
        seq.still_picture = tr.av1_flags("still_picture", &[])? as u8;
        seq.reduced_still_picture_header = tr.av1_flags("reduced_still_picture_header", &[])? as u8;

        if seq.reduced_still_picture_header != 0 {
            seq.timing_info_present_flag = 0;
            seq.decoder_model_info_present_flag = 0;
            seq.initial_display_delay_present_flag = 0;
            seq.operating_points_cnt_minus_1 = 0;
            seq.operating_point_idc[0] = 0;
            seq.seq_level_idx[0] = tr.av1_fb(5, "seq_level_idx[0]")? as u8;
            seq.seq_tier[0] = 0;
            seq.decoder_model_present_for_this_op[0] = 0;
            seq.initial_display_delay_present_for_this_op[0] = 0;
        } else {
            seq.timing_info_present_flag = tr.av1_flags("timing_info_present_flag", &[])? as u8;
            if seq.timing_info_present_flag != 0 {
                let mut ti = seq.timing_info.clone();
                self.timing_info(tr, &mut ti)?;
                seq.timing_info = ti;
                seq.decoder_model_info_present_flag =
                    tr.av1_flags("decoder_model_info_present_flag", &[])? as u8;
                if seq.decoder_model_info_present_flag != 0 {
                    let mut dmi = seq.decoder_model_info.clone();
                    self.decoder_model_info(tr, &mut dmi)?;
                    seq.decoder_model_info = dmi;
                }
            } else {
                seq.decoder_model_info_present_flag = 0;
            }

            seq.initial_display_delay_present_flag =
                tr.av1_flags("initial_display_delay_present_flag", &[])? as u8;
            seq.operating_points_cnt_minus_1 = tr.av1_fb(5, "operating_points_cnt_minus_1")? as u8;
            for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                seq.operating_point_idc[i] =
                    tr.av1_fbs(12, "operating_point_idc[i]", &subs(&[i as i32]))? as u16;
                seq.seq_level_idx[i] = tr.av1_fbs(5, "seq_level_idx[i]", &subs(&[i as i32]))? as u8;
                if seq.seq_level_idx[i] > 7 {
                    seq.seq_tier[i] = tr.av1_flags("seq_tier[i]", &subs(&[i as i32]))? as u8;
                } else {
                    seq.seq_tier[i] = 0;
                }
                if seq.decoder_model_info_present_flag != 0 {
                    seq.decoder_model_present_for_this_op[i] = tr
                        .av1_flags("decoder_model_present_for_this_op[i]", &subs(&[i as i32]))?
                        as u8;
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let n = seq.decoder_model_info.buffer_delay_length_minus_1 as i32 + 1;
                        seq.decoder_buffer_delay[i] =
                            tr.av1_fbs(n, "decoder_buffer_delay[i]", &subs(&[i as i32]))?;
                        seq.encoder_buffer_delay[i] =
                            tr.av1_fbs(n, "encoder_buffer_delay[i]", &subs(&[i as i32]))?;
                        seq.low_delay_mode_flag[i] =
                            tr.av1_flags("low_delay_mode_flag[i]", &subs(&[i as i32]))? as u8;
                    }
                } else {
                    seq.decoder_model_present_for_this_op[i] = 0;
                }
                if seq.initial_display_delay_present_flag != 0 {
                    seq.initial_display_delay_present_for_this_op[i] = tr.av1_flags(
                        "initial_display_delay_present_for_this_op[i]",
                        &subs(&[i as i32]),
                    )? as u8;
                    if seq.initial_display_delay_present_for_this_op[i] != 0 {
                        seq.initial_display_delay_minus_1[i] =
                            tr.av1_fbs(4, "initial_display_delay_minus_1[i]", &subs(&[i as i32]))?
                                as u8;
                    }
                }
            }
        }

        seq.frame_width_bits_minus_1 = tr.av1_fb(4, "frame_width_bits_minus_1")? as u8;
        seq.frame_height_bits_minus_1 = tr.av1_fb(4, "frame_height_bits_minus_1")? as u8;
        seq.max_frame_width_minus_1 = tr.av1_fb(
            seq.frame_width_bits_minus_1 as i32 + 1,
            "max_frame_width_minus_1",
        )? as u16;
        seq.max_frame_height_minus_1 = tr.av1_fb(
            seq.frame_height_bits_minus_1 as i32 + 1,
            "max_frame_height_minus_1",
        )? as u16;

        if seq.reduced_still_picture_header != 0 {
            seq.frame_id_numbers_present_flag = 0;
        } else {
            seq.frame_id_numbers_present_flag =
                tr.av1_flags("frame_id_numbers_present_flag", &[])? as u8;
        }
        if seq.frame_id_numbers_present_flag != 0 {
            seq.delta_frame_id_length_minus_2 =
                tr.av1_fb(4, "delta_frame_id_length_minus_2")? as u8;
            seq.additional_frame_id_length_minus_1 =
                tr.av1_fb(3, "additional_frame_id_length_minus_1")? as u8;
        }

        seq.use_128x128_superblock = tr.av1_flags("use_128x128_superblock", &[])? as u8;
        seq.enable_filter_intra = tr.av1_flags("enable_filter_intra", &[])? as u8;
        seq.enable_intra_edge_filter = tr.av1_flags("enable_intra_edge_filter", &[])? as u8;

        if seq.reduced_still_picture_header != 0 {
            seq.enable_interintra_compound = 0;
            seq.enable_masked_compound = 0;
            seq.enable_warped_motion = 0;
            seq.enable_dual_filter = 0;
            seq.enable_order_hint = 0;
            seq.enable_jnt_comp = 0;
            seq.enable_ref_frame_mvs = 0;
            seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
            seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
        } else {
            seq.enable_interintra_compound = tr.av1_flags("enable_interintra_compound", &[])? as u8;
            seq.enable_masked_compound = tr.av1_flags("enable_masked_compound", &[])? as u8;
            seq.enable_warped_motion = tr.av1_flags("enable_warped_motion", &[])? as u8;
            seq.enable_dual_filter = tr.av1_flags("enable_dual_filter", &[])? as u8;
            seq.enable_order_hint = tr.av1_flags("enable_order_hint", &[])? as u8;
            if seq.enable_order_hint != 0 {
                seq.enable_jnt_comp = tr.av1_flags("enable_jnt_comp", &[])? as u8;
                seq.enable_ref_frame_mvs = tr.av1_flags("enable_ref_frame_mvs", &[])? as u8;
            } else {
                seq.enable_jnt_comp = 0;
                seq.enable_ref_frame_mvs = 0;
            }
            seq.seq_choose_screen_content_tools =
                tr.av1_flags("seq_choose_screen_content_tools", &[])? as u8;
            if seq.seq_choose_screen_content_tools != 0 {
                seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
            } else {
                seq.seq_force_screen_content_tools =
                    tr.av1_fb(1, "seq_force_screen_content_tools")? as u8;
            }
            if seq.seq_force_screen_content_tools > 0 {
                seq.seq_choose_integer_mv = tr.av1_flags("seq_choose_integer_mv", &[])? as u8;
                if seq.seq_choose_integer_mv != 0 {
                    seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
                } else {
                    seq.seq_force_integer_mv = tr.av1_fb(1, "seq_force_integer_mv")? as u8;
                }
            } else {
                seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
            }
            if seq.enable_order_hint != 0 {
                seq.order_hint_bits_minus_1 = tr.av1_fb(3, "order_hint_bits_minus_1")? as u8;
            }
        }

        seq.enable_superres = tr.av1_flags("enable_superres", &[])? as u8;
        seq.enable_cdef = tr.av1_flags("enable_cdef", &[])? as u8;
        seq.enable_restoration = tr.av1_flags("enable_restoration", &[])? as u8;

        let mut cc = seq.color_config.clone();
        let profile = seq.seq_profile;
        self.color_config(tr, &mut cc, profile)?;
        seq.color_config = cc;

        seq.film_grain_params_present = tr.av1_flags("film_grain_params_present", &[])? as u8;
        self.seq = seq;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Frame header (cbs_av1_syntax_template.c)
    // -----------------------------------------------------------------------

    fn superres_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = &self.seq;
        if seq.enable_superres != 0 {
            self.fh.use_superres = tr.av1_flags("use_superres", &[])? as u8;
        } else {
            self.fh.use_superres = 0;
        }
        let denom = if self.fh.use_superres != 0 {
            self.fh.coded_denom = tr.av1_fb(3, "coded_denom")? as u8;
            self.fh.coded_denom as i32 + AV1_SUPERRES_DENOM_MIN
        } else {
            AV1_SUPERRES_NUM
        };
        self.cbs.upscaled_width = self.cbs.frame_width;
        self.cbs.frame_width = (self.cbs.upscaled_width * AV1_SUPERRES_NUM + denom / 2) / denom;
        Ok(())
    }

    fn frame_size(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = &self.seq;
        if self.fh.frame_size_override_flag != 0 {
            self.fh.frame_width_minus_1 = tr.av1_fb(
                seq.frame_width_bits_minus_1 as i32 + 1,
                "frame_width_minus_1",
            )? as u16;
            self.fh.frame_height_minus_1 = tr.av1_fb(
                seq.frame_height_bits_minus_1 as i32 + 1,
                "frame_height_minus_1",
            )? as u16;
        } else {
            self.fh.frame_width_minus_1 = seq.max_frame_width_minus_1;
            self.fh.frame_height_minus_1 = seq.max_frame_height_minus_1;
        }
        self.cbs.frame_width = self.fh.frame_width_minus_1 as i32 + 1;
        self.cbs.frame_height = self.fh.frame_height_minus_1 as i32 + 1;
        self.superres_params(tr)
    }

    fn render_size(&mut self, tr: &mut Tr) -> Result<(), i32> {
        self.fh.render_and_frame_size_different =
            tr.av1_flags("render_and_frame_size_different", &[])? as u8;
        if self.fh.render_and_frame_size_different != 0 {
            self.fh.render_width_minus_1 = tr.av1_fb(16, "render_width_minus_1")? as u16;
            self.fh.render_height_minus_1 = tr.av1_fb(16, "render_height_minus_1")? as u16;
        } else {
            self.fh.render_width_minus_1 = self.fh.frame_width_minus_1;
            self.fh.render_height_minus_1 = self.fh.frame_height_minus_1;
        }
        self.cbs.render_width = self.fh.render_width_minus_1 as i32 + 1;
        self.cbs.render_height = self.fh.render_height_minus_1 as i32 + 1;
        Ok(())
    }

    fn frame_size_with_refs(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let mut i = 0usize;
        while i < AV1_REFS_PER_FRAME {
            self.fh.found_ref[i] = tr.av1_flags("found_ref[i]", &subs(&[i as i32]))? as u8;
            if self.fh.found_ref[i] != 0 {
                let rf = self.cbs.refs[self.fh.ref_frame_idx[i] as usize].clone();
                if !rf.valid {
                    tr.lines.push(format!(
                        "Missing reference frame needed for frame size (ref = {i}, \
                         ref_frame_idx = {}).",
                        self.fh.ref_frame_idx[i]
                    ));
                    return Err(AVERROR_INVALIDDATA);
                }
                self.fh.frame_width_minus_1 = (rf.upscaled_width - 1) as u16;
                self.fh.frame_height_minus_1 = (rf.frame_height - 1) as u16;
                self.fh.render_width_minus_1 = (rf.render_width - 1) as u16;
                self.fh.render_height_minus_1 = (rf.render_height - 1) as u16;
                self.cbs.upscaled_width = rf.upscaled_width;
                self.cbs.frame_width = self.cbs.upscaled_width;
                self.cbs.frame_height = rf.frame_height;
                self.cbs.render_width = rf.render_width;
                self.cbs.render_height = rf.render_height;
                break;
            }
            i += 1;
        }
        if i >= AV1_REFS_PER_FRAME {
            self.frame_size(tr)?;
            self.render_size(tr)?;
        } else {
            self.superres_params(tr)?;
        }
        Ok(())
    }

    fn interpolation_filter(&mut self, tr: &mut Tr) -> Result<(), i32> {
        self.fh.is_filter_switchable = tr.av1_flags("is_filter_switchable", &[])? as u8;
        if self.fh.is_filter_switchable != 0 {
            self.fh.interpolation_filter = AV1_INTERPOLATION_FILTER_SWITCHABLE;
        } else {
            self.fh.interpolation_filter = tr.av1_fb(2, "interpolation_filter")? as u8;
        }
        Ok(())
    }

    fn tile_info(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        let mi_cols = 2 * ((self.cbs.frame_width + 7) >> 3);
        let mi_rows = 2 * ((self.cbs.frame_height + 7) >> 3);
        let sb_cols = if seq.use_128x128_superblock != 0 {
            (mi_cols + 31) >> 5
        } else {
            (mi_cols + 15) >> 4
        };
        let sb_rows = if seq.use_128x128_superblock != 0 {
            (mi_rows + 31) >> 5
        } else {
            (mi_rows + 15) >> 4
        };
        let sb_shift = if seq.use_128x128_superblock != 0 {
            5
        } else {
            4
        };
        let sb_size = sb_shift + 2;
        let max_tile_width_sb = AV1_MAX_TILE_WIDTH as i32 >> sb_size;
        let mut max_tile_area_sb = AV1_MAX_TILE_AREA as i32 >> (2 * sb_size);

        let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols = tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS as i32));
        let max_log2_tile_rows = tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS as i32));
        let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

        self.fh.uniform_tile_spacing_flag = tr.av1_flags("uniform_tile_spacing_flag", &[])? as u8;

        if self.fh.uniform_tile_spacing_flag != 0 {
            self.fh.tile_cols_log2 = tr.av1_increment(
                min_log2_tile_cols as u32,
                max_log2_tile_cols as u32,
                "tile_cols_log2",
            )? as u8;
            let tile_width_sb =
                (sb_cols + (1 << self.fh.tile_cols_log2) - 1) >> self.fh.tile_cols_log2;
            {
                let mut j = 0usize;
                let mut off = 0i32;
                while off < sb_cols {
                    self.fh.tile_start_col_sb[j] = off as u8;
                    j += 1;
                    off += tile_width_sb;
                }
            }
            self.fh.tile_cols = ((sb_cols + tile_width_sb - 1) / tile_width_sb) as u16;
            let min_log2_tile_rows = (min_log2_tiles - self.fh.tile_cols_log2 as i32).max(0);
            self.fh.tile_rows_log2 = tr.av1_increment(
                min_log2_tile_rows as u32,
                max_log2_tile_rows as u32,
                "tile_rows_log2",
            )? as u8;
            let tile_height_sb =
                (sb_rows + (1 << self.fh.tile_rows_log2) - 1) >> self.fh.tile_rows_log2;
            {
                let mut j = 0usize;
                let mut off = 0i32;
                while off < sb_rows {
                    self.fh.tile_start_row_sb[j] = off as u8;
                    j += 1;
                    off += tile_height_sb;
                }
            }
            self.fh.tile_rows = ((sb_rows + tile_height_sb - 1) / tile_height_sb) as u16;

            let mut i = 0usize;
            while i < self.fh.tile_cols as usize - 1 {
                self.fh.width_in_sbs_minus_1[i] = (tile_width_sb - 1) as u8;
                i += 1;
            }
            self.fh.width_in_sbs_minus_1[i] =
                (sb_cols - (self.fh.tile_cols as i32 - 1) * tile_width_sb - 1) as u8;
            let mut i = 0usize;
            while i < self.fh.tile_rows as usize - 1 {
                self.fh.height_in_sbs_minus_1[i] = (tile_height_sb - 1) as u8;
                i += 1;
            }
            self.fh.height_in_sbs_minus_1[i] =
                (sb_rows - (self.fh.tile_rows as i32 - 1) * tile_height_sb - 1) as u8;
        } else {
            let mut widest_tile_sb = 0i32;
            let mut start_sb = 0i32;
            let mut i = 0usize;
            while start_sb < sb_cols && i < AV1_MAX_TILE_COLS {
                self.fh.tile_start_col_sb[i] = start_sb as u8;
                let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
                self.fh.width_in_sbs_minus_1[i] = tr.av1_ns(
                    max_width as u32,
                    "width_in_sbs_minus_1[i]",
                    &subs(&[i as i32]),
                )? as u8;
                let size_sb = self.fh.width_in_sbs_minus_1[i] as i32 + 1;
                widest_tile_sb = size_sb.max(widest_tile_sb);
                start_sb += size_sb;
                i += 1;
            }
            self.fh.tile_cols_log2 = tile_log2(1, i as i32) as u8;
            self.fh.tile_cols = i as u16;

            if min_log2_tiles > 0 {
                max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
            } else {
                max_tile_area_sb = sb_rows * sb_cols;
            }
            let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);

            start_sb = 0;
            i = 0;
            while start_sb < sb_rows && i < AV1_MAX_TILE_ROWS {
                self.fh.tile_start_row_sb[i] = start_sb as u8;
                let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
                self.fh.height_in_sbs_minus_1[i] = tr.av1_ns(
                    max_height as u32,
                    "height_in_sbs_minus_1[i]",
                    &subs(&[i as i32]),
                )? as u8;
                let size_sb = self.fh.height_in_sbs_minus_1[i] as i32 + 1;
                start_sb += size_sb;
                i += 1;
            }
            self.fh.tile_rows_log2 = tile_log2(1, i as i32) as u8;
            self.fh.tile_rows = i as u16;
        }

        if self.fh.tile_cols_log2 > 0 || self.fh.tile_rows_log2 > 0 {
            self.fh.context_update_tile_id = tr.av1_fb(
                self.fh.tile_cols_log2 as i32 + self.fh.tile_rows_log2 as i32,
                "context_update_tile_id",
            )? as u16;
            self.fh.tile_size_bytes_minus1 = tr.av1_fb(2, "tile_size_bytes_minus1")? as u8;
        } else {
            self.fh.context_update_tile_id = 0;
        }

        self.cbs.tile_cols = self.fh.tile_cols;
        self.cbs.tile_rows = self.fh.tile_rows;
        Ok(())
    }

    fn quantization_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        self.fh.base_q_idx = tr.av1_fb(8, "base_q_idx")? as u8;
        self.fh.delta_q_y_dc = tr.av1_delta_q("delta_q_y_dc")?;
        if self.cbs.num_planes > 1 {
            if seq.color_config.separate_uv_delta_q != 0 {
                self.fh.diff_uv_delta = tr.av1_flags("diff_uv_delta", &[])? as u8;
            } else {
                self.fh.diff_uv_delta = 0;
            }
            self.fh.delta_q_u_dc = tr.av1_delta_q("delta_q_u_dc")?;
            self.fh.delta_q_u_ac = tr.av1_delta_q("delta_q_u_ac")?;
            if self.fh.diff_uv_delta != 0 {
                self.fh.delta_q_v_dc = tr.av1_delta_q("delta_q_v_dc")?;
                self.fh.delta_q_v_ac = tr.av1_delta_q("delta_q_v_ac")?;
            } else {
                self.fh.delta_q_v_dc = self.fh.delta_q_u_dc;
                self.fh.delta_q_v_ac = self.fh.delta_q_u_ac;
            }
        } else {
            self.fh.delta_q_u_dc = 0;
            self.fh.delta_q_u_ac = 0;
            self.fh.delta_q_v_dc = 0;
            self.fh.delta_q_v_ac = 0;
        }
        self.fh.using_qmatrix = tr.av1_flags("using_qmatrix", &[])? as u8;
        if self.fh.using_qmatrix != 0 {
            self.fh.qm_y = tr.av1_fb(4, "qm_y")? as u8;
            self.fh.qm_u = tr.av1_fb(4, "qm_u")? as u8;
            if seq.color_config.separate_uv_delta_q != 0 {
                self.fh.qm_v = tr.av1_fb(4, "qm_v")? as u8;
            } else {
                self.fh.qm_v = self.fh.qm_u;
            }
        }
        Ok(())
    }

    fn segmentation_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        const BITS: [u8; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
        const SIGN: [u8; AV1_SEG_LVL_MAX] = [1, 1, 1, 1, 1, 0, 0, 0];
        const DEFAULT_FEATURE_ENABLED: [u8; AV1_SEG_LVL_MAX] = [0; AV1_SEG_LVL_MAX];
        const DEFAULT_FEATURE_VALUE: [i16; AV1_SEG_LVL_MAX] = [0; AV1_SEG_LVL_MAX];

        self.fh.segmentation_enabled = tr.av1_flags("segmentation_enabled", &[])? as u8;
        if self.fh.segmentation_enabled != 0 {
            if self.fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                self.fh.segmentation_update_map = 1;
                self.fh.segmentation_temporal_update = 0;
                self.fh.segmentation_update_data = 1;
            } else {
                self.fh.segmentation_update_map =
                    tr.av1_flags("segmentation_update_map", &[])? as u8;
                if self.fh.segmentation_update_map != 0 {
                    self.fh.segmentation_temporal_update =
                        tr.av1_flags("segmentation_temporal_update", &[])? as u8;
                } else {
                    self.fh.segmentation_temporal_update = 0;
                }
                self.fh.segmentation_update_data =
                    tr.av1_flags("segmentation_update_data", &[])? as u8;
            }

            for i in 0..AV1_MAX_SEGMENTS {
                let (ref_feature_enabled, ref_feature_value) =
                    if self.fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                        (DEFAULT_FEATURE_ENABLED, DEFAULT_FEATURE_VALUE)
                    } else {
                        let r = &self.cbs.refs
                            [self.fh.ref_frame_idx[self.fh.primary_ref_frame as usize] as usize];
                        (r.feature_enabled[i], r.feature_value[i])
                    };
                for j in 0..AV1_SEG_LVL_MAX {
                    if self.fh.segmentation_update_data != 0 {
                        self.fh.feature_enabled[i][j] = tr
                            .av1_flags("feature_enabled[i][j]", &subs(&[i as i32, j as i32]))?
                            as u8;
                        if self.fh.feature_enabled[i][j] != 0 && BITS[j] > 0 {
                            if SIGN[j] != 0 {
                                self.fh.feature_value[i][j] = tr.av1_sus(
                                    1 + BITS[j] as i32,
                                    "feature_value[i][j]",
                                    &subs(&[i as i32, j as i32]),
                                )?
                                    as i16;
                            } else {
                                self.fh.feature_value[i][j] = tr.av1_fbs(
                                    BITS[j] as i32,
                                    "feature_value[i][j]",
                                    &subs(&[i as i32, j as i32]),
                                )?
                                    as i16;
                            }
                        } else {
                            self.fh.feature_value[i][j] = 0;
                        }
                    } else {
                        self.fh.feature_enabled[i][j] = ref_feature_enabled[j];
                        self.fh.feature_value[i][j] = ref_feature_value[j];
                    }
                }
            }
        } else {
            for i in 0..AV1_MAX_SEGMENTS {
                for j in 0..AV1_SEG_LVL_MAX {
                    self.fh.feature_enabled[i][j] = 0;
                    self.fh.feature_value[i][j] = 0;
                }
            }
        }
        Ok(())
    }

    fn delta_q_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if self.fh.base_q_idx > 0 {
            self.fh.delta_q_present = tr.av1_flags("delta_q_present", &[])? as u8;
        } else {
            self.fh.delta_q_present = 0;
        }
        if self.fh.delta_q_present != 0 {
            self.fh.delta_q_res = tr.av1_fb(2, "delta_q_res")? as u8;
        }
        Ok(())
    }

    fn delta_lf_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if self.fh.delta_q_present != 0 {
            if self.fh.allow_intrabc == 0 {
                self.fh.delta_lf_present = tr.av1_flags("delta_lf_present", &[])? as u8;
            } else {
                self.fh.delta_lf_present = 0;
            }
            if self.fh.delta_lf_present != 0 {
                self.fh.delta_lf_res = tr.av1_fb(2, "delta_lf_res")? as u8;
                self.fh.delta_lf_multi = tr.av1_flags("delta_lf_multi", &[])? as u8;
            } else {
                self.fh.delta_lf_res = 0;
                self.fh.delta_lf_multi = 0;
            }
        } else {
            self.fh.delta_lf_present = 0;
            self.fh.delta_lf_res = 0;
            self.fh.delta_lf_multi = 0;
        }
        Ok(())
    }

    fn loop_filter_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        const DEFAULT_REF_DELTAS: [i8; AV1_TOTAL_REFS_PER_FRAME] = [1, 0, 0, 0, -1, 0, -1, -1];
        const DEFAULT_MODE_DELTAS: [i8; 2] = [0, 0];

        if self.cbs.coded_lossless || self.fh.allow_intrabc != 0 {
            self.fh.loop_filter_level[0] = 0;
            self.fh.loop_filter_level[1] = 0;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_INTRA] = 1;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST] = 0;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST2] = 0;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST3] = 0;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_BWDREF] = 0;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_GOLDEN] = -1;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF] = -1;
            self.fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF2] = -1;
            self.fh.loop_filter_mode_deltas[0] = 0;
            self.fh.loop_filter_mode_deltas[1] = 0;
            return Ok(());
        }

        self.fh.loop_filter_level[0] = tr.av1_fb(6, "loop_filter_level[0]")? as u8;
        self.fh.loop_filter_level[1] = tr.av1_fb(6, "loop_filter_level[1]")? as u8;
        if self.cbs.num_planes > 1 {
            if self.fh.loop_filter_level[0] != 0 || self.fh.loop_filter_level[1] != 0 {
                self.fh.loop_filter_level[2] = tr.av1_fb(6, "loop_filter_level[2]")? as u8;
                self.fh.loop_filter_level[3] = tr.av1_fb(6, "loop_filter_level[3]")? as u8;
            }
        }
        self.fh.loop_filter_sharpness = tr.av1_fb(3, "loop_filter_sharpness")? as u8;
        self.fh.loop_filter_delta_enabled = tr.av1_flags("loop_filter_delta_enabled", &[])? as u8;
        if self.fh.loop_filter_delta_enabled != 0 {
            let (ref_ref_deltas, ref_mode_deltas) =
                if self.fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                    (DEFAULT_REF_DELTAS, DEFAULT_MODE_DELTAS)
                } else {
                    let r = &self.cbs.refs
                        [self.fh.ref_frame_idx[self.fh.primary_ref_frame as usize] as usize];
                    (r.loop_filter_ref_deltas, r.loop_filter_mode_deltas)
                };
            self.fh.loop_filter_delta_update = tr.av1_flags("loop_filter_delta_update", &[])? as u8;
            for i in 0..AV1_TOTAL_REFS_PER_FRAME {
                if self.fh.loop_filter_delta_update != 0 {
                    self.fh.update_ref_delta[i] =
                        tr.av1_flags("update_ref_delta[i]", &subs(&[i as i32]))? as u8;
                } else {
                    self.fh.update_ref_delta[i] = 0;
                }
                if self.fh.update_ref_delta[i] != 0 {
                    self.fh.loop_filter_ref_deltas[i] =
                        tr.av1_sus(7, "loop_filter_ref_deltas[i]", &subs(&[i as i32]))? as i8;
                } else {
                    self.fh.loop_filter_ref_deltas[i] = ref_ref_deltas[i];
                }
            }
            for i in 0..2 {
                if self.fh.loop_filter_delta_update != 0 {
                    self.fh.update_mode_delta[i] =
                        tr.av1_flags("update_mode_delta[i]", &subs(&[i as i32]))? as u8;
                } else {
                    self.fh.update_mode_delta[i] = 0;
                }
                if self.fh.update_mode_delta[i] != 0 {
                    self.fh.loop_filter_mode_deltas[i] =
                        tr.av1_sus(7, "loop_filter_mode_deltas[i]", &subs(&[i as i32]))? as i8;
                } else {
                    self.fh.loop_filter_mode_deltas[i] = ref_mode_deltas[i];
                }
            }
        } else {
            self.fh.loop_filter_ref_deltas = DEFAULT_REF_DELTAS;
            self.fh.loop_filter_mode_deltas = DEFAULT_MODE_DELTAS;
        }
        Ok(())
    }

    fn cdef_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        if self.cbs.coded_lossless || self.fh.allow_intrabc != 0 || seq.enable_cdef == 0 {
            self.fh.cdef_damping_minus_3 = 0;
            self.fh.cdef_bits = 0;
            self.fh.cdef_y_pri_strength[0] = 0;
            self.fh.cdef_y_sec_strength[0] = 0;
            self.fh.cdef_uv_pri_strength[0] = 0;
            self.fh.cdef_uv_sec_strength[0] = 0;
            return Ok(());
        }
        self.fh.cdef_damping_minus_3 = tr.av1_fb(2, "cdef_damping_minus_3")? as u8;
        self.fh.cdef_bits = tr.av1_fb(2, "cdef_bits")? as u8;
        for i in 0..(1usize << self.fh.cdef_bits) {
            self.fh.cdef_y_pri_strength[i] =
                tr.av1_fbs(4, "cdef_y_pri_strength[i]", &subs(&[i as i32]))? as u8;
            self.fh.cdef_y_sec_strength[i] =
                tr.av1_fbs(2, "cdef_y_sec_strength[i]", &subs(&[i as i32]))? as u8;
            if self.fh.cdef_y_sec_strength[i] == 3 {
                self.fh.cdef_y_sec_strength[i] += 1;
            }
            if self.cbs.num_planes > 1 {
                self.fh.cdef_uv_pri_strength[i] =
                    tr.av1_fbs(4, "cdef_uv_pri_strength[i]", &subs(&[i as i32]))? as u8;
                self.fh.cdef_uv_sec_strength[i] =
                    tr.av1_fbs(2, "cdef_uv_sec_strength[i]", &subs(&[i as i32]))? as u8;
                if self.fh.cdef_uv_sec_strength[i] == 3 {
                    self.fh.cdef_uv_sec_strength[i] += 1;
                }
            }
        }
        Ok(())
    }

    fn lr_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        if self.cbs.all_lossless || self.fh.allow_intrabc != 0 || seq.enable_restoration == 0 {
            return Ok(());
        }
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        for i in 0..self.cbs.num_planes as usize {
            self.fh.lr_type[i] = tr.av1_fbs(2, "lr_type[i]", &subs(&[i as i32]))? as u8;
            if self.fh.lr_type[i] != AV1_RESTORE_NONE {
                uses_lr = true;
                if i > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            if seq.use_128x128_superblock != 0 {
                self.fh.lr_unit_shift = tr.av1_increment(1, 2, "lr_unit_shift")? as u8;
            } else {
                self.fh.lr_unit_shift = tr.av1_increment(0, 2, "lr_unit_shift")? as u8;
            }
            if seq.color_config.subsampling_x != 0
                && seq.color_config.subsampling_y != 0
                && uses_chroma_lr
            {
                self.fh.lr_uv_shift = tr.av1_fb(1, "lr_uv_shift")? as u8;
            } else {
                self.fh.lr_uv_shift = 0;
            }
        }
        Ok(())
    }

    fn read_tx_mode(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if self.cbs.coded_lossless {
            self.fh.tx_mode = AV1_ONLY_4X4;
        } else {
            self.fh.tx_mode = tr.av1_increment(
                AV1_TX_MODE_LARGEST as u32,
                AV1_TX_MODE_SELECT as u32,
                "tx_mode",
            )? as u8;
        }
        Ok(())
    }

    fn frame_reference_mode(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if self.fh.frame_type == AV1_FRAME_INTRA_ONLY || self.fh.frame_type == AV1_FRAME_KEY {
            self.fh.reference_select = 0;
        } else {
            self.fh.reference_select = tr.av1_flags("reference_select", &[])? as u8;
        }
        Ok(())
    }

    fn skip_mode_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        let skip_mode_allowed;
        if self.fh.frame_type == AV1_FRAME_KEY
            || self.fh.frame_type == AV1_FRAME_INTRA_ONLY
            || self.fh.reference_select == 0
            || seq.enable_order_hint == 0
        {
            skip_mode_allowed = false;
        } else {
            let mut forward_idx: i32 = -1;
            let mut backward_idx: i32 = -1;
            let mut forward_hint = 0u32;
            let mut backward_hint = 0u32;
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_hint = self.cbs.refs[self.fh.ref_frame_idx[i] as usize].order_hint as u32;
                let dist = get_relative_dist(&seq, ref_hint, self.cbs.order_hint as u32);
                if dist < 0 {
                    if forward_idx < 0 || get_relative_dist(&seq, ref_hint, forward_hint) > 0 {
                        forward_idx = i as i32;
                        forward_hint = ref_hint;
                    }
                } else if dist > 0
                    && (backward_idx < 0 || get_relative_dist(&seq, ref_hint, backward_hint) < 0)
                {
                    backward_idx = i as i32;
                    backward_hint = ref_hint;
                }
            }
            if forward_idx < 0 {
                skip_mode_allowed = false;
            } else if backward_idx >= 0 {
                skip_mode_allowed = true;
            } else {
                let mut second_forward_idx: i32 = -1;
                let mut second_forward_hint = 0u32;
                for i in 0..AV1_REFS_PER_FRAME {
                    let ref_hint =
                        self.cbs.refs[self.fh.ref_frame_idx[i] as usize].order_hint as u32;
                    if get_relative_dist(&seq, ref_hint, forward_hint) < 0
                        && (second_forward_idx < 0
                            || get_relative_dist(&seq, ref_hint, second_forward_hint) > 0)
                    {
                        second_forward_idx = i as i32;
                        second_forward_hint = ref_hint;
                    }
                }
                skip_mode_allowed = second_forward_idx >= 0;
            }
        }
        if skip_mode_allowed {
            self.fh.skip_mode_present = tr.av1_flags("skip_mode_present", &[])? as u8;
        } else {
            self.fh.skip_mode_present = 0;
        }
        Ok(())
    }

    fn global_motion_param(
        &mut self,
        tr: &mut Tr,
        warp_type: u8,
        rf: usize,
        idx: usize,
    ) -> Result<(), i32> {
        let abs_bits = if idx < 2 {
            if warp_type == AV1_WARP_MODEL_TRANSLATION {
                AV1_GM_ABS_TRANS_ONLY_BITS - u32::from(self.fh.allow_high_precision_mv == 0)
            } else {
                AV1_GM_ABS_TRANS_BITS
            }
        } else {
            AV1_GM_ABS_ALPHA_BITS
        };
        let _prec_bits = if idx < 2 {
            if warp_type == AV1_WARP_MODEL_TRANSLATION {
                AV1_GM_TRANS_ONLY_PREC_BITS - u32::from(self.fh.allow_high_precision_mv == 0)
            } else {
                AV1_GM_TRANS_PREC_BITS
            }
        } else {
            AV1_GM_ALPHA_PREC_BITS
        };
        let num_syms = 2 * (1 << abs_bits) + 1;
        self.fh.gm_params[rf][idx] = tr.av1_subexp(
            num_syms,
            "gm_params[ref][idx]",
            &subs(&[rf as i32, idx as i32]),
        )?;
        Ok(())
    }

    fn global_motion_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if self.fh.frame_type == AV1_FRAME_KEY || self.fh.frame_type == AV1_FRAME_INTRA_ONLY {
            return Ok(());
        }
        for rf in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            self.fh.is_global[rf] = tr.av1_flags("is_global[ref]", &subs(&[rf as i32]))? as u8;
            let warp_type;
            if self.fh.is_global[rf] != 0 {
                self.fh.is_rot_zoom[rf] =
                    tr.av1_flags("is_rot_zoom[ref]", &subs(&[rf as i32]))? as u8;
                if self.fh.is_rot_zoom[rf] != 0 {
                    warp_type = AV1_WARP_MODEL_ROTZOOM;
                } else {
                    self.fh.is_translation[rf] =
                        tr.av1_flags("is_translation[ref]", &subs(&[rf as i32]))? as u8;
                    warp_type = if self.fh.is_translation[rf] != 0 {
                        AV1_WARP_MODEL_TRANSLATION
                    } else {
                        AV1_WARP_MODEL_AFFINE
                    };
                }
            } else {
                warp_type = AV1_WARP_MODEL_IDENTITY;
            }
            if warp_type >= AV1_WARP_MODEL_ROTZOOM {
                self.global_motion_param(tr, warp_type, rf, 2)?;
                self.global_motion_param(tr, warp_type, rf, 3)?;
                if warp_type == AV1_WARP_MODEL_AFFINE {
                    self.global_motion_param(tr, warp_type, rf, 4)?;
                    self.global_motion_param(tr, warp_type, rf, 5)?;
                }
            }
            if warp_type >= AV1_WARP_MODEL_TRANSLATION {
                self.global_motion_param(tr, warp_type, rf, 0)?;
                self.global_motion_param(tr, warp_type, rf, 1)?;
            }
        }
        Ok(())
    }

    fn film_grain_params(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let seq = self.seq.clone();
        if seq.film_grain_params_present == 0
            || (self.fh.show_frame == 0 && self.fh.showable_frame == 0)
        {
            return Ok(());
        }
        let fg = &mut self.fh.film_grain;
        fg.apply_grain = tr.av1_flags("apply_grain", &[])? as u8;
        if fg.apply_grain == 0 {
            return Ok(());
        }
        fg.grain_seed = tr.av1_fb(16, "grain_seed")? as u16;
        if self.fh.frame_type == AV1_FRAME_INTER {
            fg.update_grain = tr.av1_flags("update_grain", &[])? as u8;
        } else {
            fg.update_grain = 1;
        }
        if fg.update_grain == 0 {
            fg.film_grain_params_ref_idx = tr.av1_fb(3, "film_grain_params_ref_idx")? as u8;
            return Ok(());
        }
        fg.num_y_points = tr.av1_fc(4, "num_y_points", 0, 14)? as u8;
        for i in 0..fg.num_y_points as usize {
            let lo = if i != 0 {
                fg.point_y_value[i - 1] as u32 + 1
            } else {
                0
            };
            let hi = 255 - (fg.num_y_points as u32 - i as u32 - 1);
            fg.point_y_value[i] =
                tr.av1_fcs(8, "point_y_value[i]", lo, hi, &subs(&[i as i32]))? as u8;
            fg.point_y_scaling[i] = tr.av1_fbs(8, "point_y_scaling[i]", &subs(&[i as i32]))? as u8;
        }
        if seq.color_config.mono_chrome != 0 {
            fg.chroma_scaling_from_luma = 0;
        } else {
            fg.chroma_scaling_from_luma = tr.av1_flags("chroma_scaling_from_luma", &[])? as u8;
        }
        if seq.color_config.mono_chrome != 0
            || fg.chroma_scaling_from_luma != 0
            || (seq.color_config.subsampling_x == 1
                && seq.color_config.subsampling_y == 1
                && fg.num_y_points == 0)
        {
            fg.num_cb_points = 0;
            fg.num_cr_points = 0;
        } else {
            fg.num_cb_points = tr.av1_fc(4, "num_cb_points", 0, 10)? as u8;
            for i in 0..fg.num_cb_points as usize {
                let lo = if i != 0 {
                    fg.point_cb_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cb_points as u32 - i as u32 - 1);
                fg.point_cb_value[i] =
                    tr.av1_fcs(8, "point_cb_value[i]", lo, hi, &subs(&[i as i32]))? as u8;
                fg.point_cb_scaling[i] =
                    tr.av1_fbs(8, "point_cb_scaling[i]", &subs(&[i as i32]))? as u8;
            }
            fg.num_cr_points = tr.av1_fc(4, "num_cr_points", 0, 10)? as u8;
            for i in 0..fg.num_cr_points as usize {
                let lo = if i != 0 {
                    fg.point_cr_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cr_points as u32 - i as u32 - 1);
                fg.point_cr_value[i] =
                    tr.av1_fcs(8, "point_cr_value[i]", lo, hi, &subs(&[i as i32]))? as u8;
                fg.point_cr_scaling[i] =
                    tr.av1_fbs(8, "point_cr_scaling[i]", &subs(&[i as i32]))? as u8;
            }
        }
        fg.grain_scaling_minus_8 = tr.av1_fb(2, "grain_scaling_minus_8")? as u8;
        fg.ar_coeff_lag = tr.av1_fb(2, "ar_coeff_lag")? as u8;
        let num_pos_luma = 2 * fg.ar_coeff_lag as usize * (fg.ar_coeff_lag as usize + 1);
        let num_pos_chroma;
        if fg.num_y_points != 0 {
            num_pos_chroma = num_pos_luma + 1;
            for i in 0..num_pos_luma {
                fg.ar_coeffs_y_plus_128[i] =
                    tr.av1_fbs(8, "ar_coeffs_y_plus_128[i]", &subs(&[i as i32]))? as u8;
            }
        } else {
            num_pos_chroma = num_pos_luma;
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cb_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cb_plus_128[i] =
                    tr.av1_fbs(8, "ar_coeffs_cb_plus_128[i]", &subs(&[i as i32]))? as u8;
            }
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cr_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cr_plus_128[i] =
                    tr.av1_fbs(8, "ar_coeffs_cr_plus_128[i]", &subs(&[i as i32]))? as u8;
            }
        }
        fg.ar_coeff_shift_minus_6 = tr.av1_fb(2, "ar_coeff_shift_minus_6")? as u8;
        fg.grain_scale_shift = tr.av1_fb(2, "grain_scale_shift")? as u8;
        if fg.num_cb_points != 0 {
            fg.cb_mult = tr.av1_fb(8, "cb_mult")? as u8;
            fg.cb_luma_mult = tr.av1_fb(8, "cb_luma_mult")? as u8;
            fg.cb_offset = tr.av1_fb(9, "cb_offset")? as u16;
        }
        if fg.num_cr_points != 0 {
            fg.cr_mult = tr.av1_fb(8, "cr_mult")? as u8;
            fg.cr_luma_mult = tr.av1_fb(8, "cr_luma_mult")? as u8;
            fg.cr_offset = tr.av1_fb(9, "cr_offset")? as u16;
        }
        fg.overlap_flag = tr.av1_flags("overlap_flag", &[])? as u8;
        fg.clip_to_restricted_range = tr.av1_flags("clip_to_restricted_range", &[])? as u8;
        Ok(())
    }

    /// `uncompressed_header`.
    fn uncompressed_header(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if !self.have_seq {
            tr.lines
                .push("No sequence header available: unable to decode frame header.".to_owned());
            return Err(AVERROR_INVALIDDATA);
        }
        let seq = self.seq.clone();
        let id_len = seq.additional_frame_id_length_minus_1 as i32
            + seq.delta_frame_id_length_minus_2 as i32
            + 3;
        let all_frames: u8 = ((1u32 << AV1_NUM_REF_FRAMES) - 1) as u8;
        let frame_is_intra: bool;

        if seq.reduced_still_picture_header != 0 {
            self.fh.show_existing_frame = 0;
            self.fh.frame_type = AV1_FRAME_KEY;
            self.fh.show_frame = 1;
            self.fh.showable_frame = 0;
            frame_is_intra = true;
        } else {
            self.fh.show_existing_frame = tr.av1_flags("show_existing_frame", &[])? as u8;
            if self.fh.show_existing_frame != 0 {
                self.fh.frame_to_show_map_idx = tr.av1_fb(3, "frame_to_show_map_idx")? as u8;
                let rf = self.cbs.refs[self.fh.frame_to_show_map_idx as usize].clone();
                if !rf.valid {
                    tr.lines.push(format!(
                        "Missing reference frame needed for show_existing_frame \
                         (frame_to_show_map_idx = {}).",
                        self.fh.frame_to_show_map_idx
                    ));
                    return Err(AVERROR_INVALIDDATA);
                }
                if seq.decoder_model_info_present_flag != 0
                    && seq.timing_info.equal_picture_interval == 0
                {
                    self.fh.frame_presentation_time = tr.av1_fb(
                        seq.decoder_model_info
                            .frame_presentation_time_length_minus_1 as i32
                            + 1,
                        "frame_presentation_time",
                    )?;
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    self.fh.display_frame_id = tr.av1_fb(id_len, "display_frame_id")?;
                }
                self.fh.frame_type = rf.frame_type;
                if self.fh.frame_type == AV1_FRAME_KEY {
                    self.fh.refresh_frame_flags = all_frames;
                    self.fh.current_frame_id = rf.frame_id;
                    self.cbs.upscaled_width = rf.upscaled_width;
                    self.cbs.frame_width = rf.frame_width;
                    self.cbs.frame_height = rf.frame_height;
                    self.cbs.render_width = rf.render_width;
                    self.cbs.render_height = rf.render_height;
                    self.cbs.bit_depth = rf.bit_depth;
                    self.cbs.order_hint = rf.order_hint;
                    self.cbs.loop_filter_ref_deltas = rf.loop_filter_ref_deltas;
                    self.cbs.loop_filter_mode_deltas = rf.loop_filter_mode_deltas;
                    self.cbs.feature_enabled = rf.feature_enabled;
                    self.cbs.feature_value = rf.feature_value;
                } else {
                    self.fh.refresh_frame_flags = 0;
                }
                self.fh.frame_width_minus_1 = rf.upscaled_width as u16 - 1;
                self.fh.frame_height_minus_1 = rf.frame_height as u16 - 1;
                self.fh.render_width_minus_1 = rf.render_width as u16 - 1;
                self.fh.render_height_minus_1 = rf.render_height as u16 - 1;
                self.cbs.update_refs(&seq, &self.fh);
                return Ok(());
            }

            self.fh.frame_type = tr.av1_fb(2, "frame_type")? as u8;
            frame_is_intra =
                self.fh.frame_type == AV1_FRAME_INTRA_ONLY || self.fh.frame_type == AV1_FRAME_KEY;
            self.fh.show_frame = tr.av1_flags("show_frame", &[])? as u8;
            if self.fh.show_frame != 0
                && seq.decoder_model_info_present_flag != 0
                && seq.timing_info.equal_picture_interval == 0
            {
                self.fh.frame_presentation_time = tr.av1_fb(
                    seq.decoder_model_info
                        .frame_presentation_time_length_minus_1 as i32
                        + 1,
                    "frame_presentation_time",
                )?;
            }
            if self.fh.show_frame != 0 {
                self.fh.showable_frame = u8::from(self.fh.frame_type != AV1_FRAME_KEY);
            } else {
                self.fh.showable_frame = tr.av1_flags("showable_frame", &[])? as u8;
            }
            if self.fh.frame_type == AV1_FRAME_SWITCH
                || (self.fh.frame_type == AV1_FRAME_KEY && self.fh.show_frame != 0)
            {
                self.fh.error_resilient_mode = 1;
            } else {
                self.fh.error_resilient_mode = tr.av1_flags("error_resilient_mode", &[])? as u8;
            }
        }

        if self.fh.frame_type == AV1_FRAME_KEY && self.fh.show_frame != 0 {
            for i in 0..AV1_NUM_REF_FRAMES {
                self.cbs.refs[i].valid = false;
                self.cbs.refs[i].order_hint = 0;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                self.cbs.order_hints[i + AV1_REF_FRAME_LAST] = 0;
            }
        }

        self.fh.disable_cdf_update = tr.av1_flags("disable_cdf_update", &[])? as u8;

        if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
            self.fh.allow_screen_content_tools =
                tr.av1_flags("allow_screen_content_tools", &[])? as u8;
        } else {
            self.fh.allow_screen_content_tools = seq.seq_force_screen_content_tools;
        }
        if self.fh.allow_screen_content_tools != 0 {
            if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
                self.fh.force_integer_mv = tr.av1_flags("force_integer_mv", &[])? as u8;
            } else {
                self.fh.force_integer_mv = seq.seq_force_integer_mv;
            }
        } else {
            self.fh.force_integer_mv = 0;
        }

        if seq.frame_id_numbers_present_flag != 0 {
            self.fh.current_frame_id = tr.av1_fb(id_len, "current_frame_id")?;
            let diff_len = seq.delta_frame_id_length_minus_2 as i32 + 2;
            for i in 0..AV1_NUM_REF_FRAMES {
                if self.fh.current_frame_id > (1u32 << diff_len) {
                    if self.cbs.refs[i].frame_id > self.fh.current_frame_id
                        || self.cbs.refs[i].frame_id
                            < (self.fh.current_frame_id - (1u32 << diff_len))
                    {
                        self.cbs.refs[i].valid = false;
                    }
                } else if self.cbs.refs[i].frame_id > self.fh.current_frame_id
                    && self.cbs.refs[i].frame_id
                        < ((1u32 << id_len) + self.fh.current_frame_id - (1u32 << diff_len))
                {
                    self.cbs.refs[i].valid = false;
                }
            }
        } else {
            self.fh.current_frame_id = 0;
        }

        if self.fh.frame_type == AV1_FRAME_SWITCH {
            self.fh.frame_size_override_flag = 1;
        } else if seq.reduced_still_picture_header != 0 {
            self.fh.frame_size_override_flag = 0;
        } else {
            self.fh.frame_size_override_flag = tr.av1_flags("frame_size_override_flag", &[])? as u8;
        }

        let order_hint_bits = seq.order_hint_bits();
        if order_hint_bits > 0 {
            self.fh.order_hint = tr.av1_fb(order_hint_bits as i32, "order_hint")? as u8;
        } else {
            self.fh.order_hint = 0;
        }
        self.cbs.order_hint = self.fh.order_hint;

        if frame_is_intra || self.fh.error_resilient_mode != 0 {
            self.fh.primary_ref_frame = AV1_PRIMARY_REF_NONE as u8;
        } else {
            self.fh.primary_ref_frame = tr.av1_fb(3, "primary_ref_frame")? as u8;
        }

        if seq.decoder_model_info_present_flag != 0 {
            self.fh.buffer_removal_time_present_flag =
                tr.av1_flags("buffer_removal_time_present_flag", &[])? as u8;
            if self.fh.buffer_removal_time_present_flag != 0 {
                for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let op_pt_idc = seq.operating_point_idc[i] as u32;
                        let in_temporal_layer = (op_pt_idc >> self.cbs.temporal_id) & 1;
                        let in_spatial_layer = (op_pt_idc >> (self.cbs.spatial_id + 8)) & 1;
                        if seq.operating_point_idc[i] == 0
                            || (in_temporal_layer != 0 && in_spatial_layer != 0)
                        {
                            let n = seq.decoder_model_info.buffer_removal_time_length_minus_1
                                as i32
                                + 1;
                            self.fh.buffer_removal_time[i] =
                                tr.av1_fbs(n, "buffer_removal_time[i]", &subs(&[i as i32]))?;
                        }
                    }
                }
            }
        }

        if self.fh.frame_type == AV1_FRAME_SWITCH
            || (self.fh.frame_type == AV1_FRAME_KEY && self.fh.show_frame != 0)
        {
            self.fh.refresh_frame_flags = all_frames;
        } else {
            self.fh.refresh_frame_flags = tr.av1_fb(8, "refresh_frame_flags")? as u8;
        }

        if !frame_is_intra || self.fh.refresh_frame_flags != all_frames {
            if seq.enable_order_hint != 0 {
                for i in 0..AV1_NUM_REF_FRAMES {
                    if self.fh.error_resilient_mode != 0 {
                        self.fh.ref_order_hint[i] = tr.av1_fbs(
                            order_hint_bits as i32,
                            "ref_order_hint[i]",
                            &subs(&[i as i32]),
                        )? as u8;
                    } else {
                        self.fh.ref_order_hint[i] = self.cbs.refs[i].order_hint;
                    }
                    if self.fh.ref_order_hint[i] != self.cbs.refs[i].order_hint {
                        self.cbs.refs[i].valid = false;
                    }
                }
            }
        }

        if self.fh.frame_type == AV1_FRAME_KEY || self.fh.frame_type == AV1_FRAME_INTRA_ONLY {
            self.frame_size(tr)?;
            self.render_size(tr)?;
            if self.fh.allow_screen_content_tools != 0
                && self.cbs.upscaled_width == self.cbs.frame_width
            {
                self.fh.allow_intrabc = tr.av1_flags("allow_intrabc", &[])? as u8;
            } else {
                self.fh.allow_intrabc = 0;
            }
        } else {
            if seq.enable_order_hint == 0 {
                self.fh.frame_refs_short_signaling = 0;
            } else {
                self.fh.frame_refs_short_signaling =
                    tr.av1_flags("frame_refs_short_signaling", &[])? as u8;
                if self.fh.frame_refs_short_signaling != 0 {
                    self.fh.last_frame_idx = tr.av1_fb(3, "last_frame_idx")? as u8;
                    self.fh.golden_frame_idx = tr.av1_fb(3, "golden_frame_idx")? as u8;
                    self.cbs.set_frame_refs(&mut tr.gb, &seq, &mut self.fh)?;
                }
            }
            for i in 0..AV1_REFS_PER_FRAME {
                if self.fh.frame_refs_short_signaling == 0 {
                    self.fh.ref_frame_idx[i] =
                        tr.av1_fbs(3, "ref_frame_idx[i]", &subs(&[i as i32]))? as i8;
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    self.fh.delta_frame_id_minus1[i] = tr.av1_fbs(
                        seq.delta_frame_id_length_minus_2 as i32 + 2,
                        "delta_frame_id_minus1[i]",
                        &subs(&[i as i32]),
                    )?;
                }
            }
            if self.fh.frame_size_override_flag != 0 && self.fh.error_resilient_mode == 0 {
                self.frame_size_with_refs(tr)?;
            } else {
                self.frame_size(tr)?;
                self.render_size(tr)?;
            }
            if self.fh.force_integer_mv != 0 {
                self.fh.allow_high_precision_mv = 0;
            } else {
                self.fh.allow_high_precision_mv =
                    tr.av1_flags("allow_high_precision_mv", &[])? as u8;
            }
            self.interpolation_filter(tr)?;
            self.fh.is_motion_mode_switchable =
                tr.av1_flags("is_motion_mode_switchable", &[])? as u8;
            if self.fh.error_resilient_mode != 0 || seq.enable_ref_frame_mvs == 0 {
                self.fh.use_ref_frame_mvs = 0;
            } else {
                self.fh.use_ref_frame_mvs = tr.av1_flags("use_ref_frame_mvs", &[])? as u8;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_frame = AV1_REF_FRAME_LAST + i;
                let hint = self.cbs.refs[self.fh.ref_frame_idx[i] as usize].order_hint;
                self.cbs.order_hints[ref_frame] = hint;
                if seq.enable_order_hint == 0 {
                    self.cbs.ref_frame_sign_bias[ref_frame] = 0;
                } else {
                    self.cbs.ref_frame_sign_bias[ref_frame] = u8::from(
                        get_relative_dist(&seq, hint as u32, self.fh.order_hint as u32) > 0,
                    );
                }
            }
            self.fh.allow_intrabc = 0;
        }

        if seq.reduced_still_picture_header != 0 || self.fh.disable_cdf_update != 0 {
            self.fh.disable_frame_end_update_cdf = 1;
        } else {
            self.fh.disable_frame_end_update_cdf =
                tr.av1_flags("disable_frame_end_update_cdf", &[])? as u8;
        }

        self.tile_info(tr)?;
        self.quantization_params(tr)?;
        self.segmentation_params(tr)?;
        self.delta_q_params(tr)?;
        self.delta_lf_params(tr)?;

        self.cbs.coded_lossless = true;
        for i in 0..AV1_MAX_SEGMENTS {
            let mut qindex = if self.fh.feature_enabled[i][AV1_SEG_LVL_ALT_Q] != 0 {
                self.fh.base_q_idx as i32 + self.fh.feature_value[i][AV1_SEG_LVL_ALT_Q] as i32
            } else {
                self.fh.base_q_idx as i32
            };
            qindex = qindex.max(0).min(255);
            if qindex != 0
                || self.fh.delta_q_y_dc != 0
                || self.fh.delta_q_u_ac != 0
                || self.fh.delta_q_u_dc != 0
                || self.fh.delta_q_v_ac != 0
                || self.fh.delta_q_v_dc != 0
            {
                self.cbs.coded_lossless = false;
            }
        }
        self.cbs.all_lossless =
            self.cbs.coded_lossless && self.cbs.frame_width == self.cbs.upscaled_width;

        self.loop_filter_params(tr)?;
        self.cdef_params(tr)?;
        self.lr_params(tr)?;
        self.read_tx_mode(tr)?;
        self.frame_reference_mode(tr)?;
        self.skip_mode_params(tr)?;

        if frame_is_intra || self.fh.error_resilient_mode != 0 || seq.enable_warped_motion == 0 {
            self.fh.allow_warped_motion = 0;
        } else {
            self.fh.allow_warped_motion = tr.av1_flags("allow_warped_motion", &[])? as u8;
        }
        self.fh.reduced_tx_set = tr.av1_flags("reduced_tx_set", &[])? as u8;
        self.global_motion_params(tr)?;
        self.film_grain_params(tr)?;

        // av_log(ctx->log_ctx, AV_LOG_DEBUG, "Frame %d:  size %dx%d  ...")
        tr.lines.push(format!(
            "Frame {}:  size {}x{}  upscaled {}  render {}x{}  subsample {}x{}  \
             bitdepth {}  tiles {}x{}.",
            self.cbs.order_hint,
            self.cbs.frame_width,
            self.cbs.frame_height,
            self.cbs.upscaled_width,
            self.cbs.render_width,
            self.cbs.render_height,
            seq.color_config.subsampling_x + 1,
            seq.color_config.subsampling_y + 1,
            self.cbs.bit_depth,
            self.cbs.tile_rows,
            self.cbs.tile_cols
        ));

        self.cbs.update_refs(&seq, &self.fh);
        Ok(())
    }

    /// `frame_header_obu`.
    fn frame_header_obu(&mut self, tr: &mut Tr, redundant: bool) -> Result<(), i32> {
        if self.cbs.seen_frame_header {
            if !redundant {
                tr.lines
                    .push("Invalid repeated frame header OBU.".to_owned());
                return Err(AVERROR_INVALIDDATA);
            }
            tr.header("Redundant Frame Header");
            let size = self.cbs.frame_header_size;
            let stored = self.cbs.frame_header.clone();
            let mut fh = GetBitContext::init_get_bits(&stored);
            let mut i = 0usize;
            while i < size {
                let b = ((size - i) as i32).min(8);
                let val = fh.get_bits(b);
                tr.u(
                    b,
                    "frame_header_copy[i]",
                    &subs(&[(i / 8) as i32]),
                    val,
                    val,
                )?;
                i += 8;
            }
        } else {
            if redundant {
                tr.header("Redundant Frame Header (used as Frame Header)");
            } else {
                tr.header("Frame Header");
            }
            let start_pos = tr.position();
            self.uncompressed_header(tr)?;
            self.cbs.tile_num = 0;
            if self.fh.show_existing_frame != 0 {
                self.cbs.seen_frame_header = false;
            } else {
                self.cbs.seen_frame_header = true;
                let end_pos = tr.position();
                let fh_bits = end_pos - start_pos;
                self.cbs.frame_header_size = fh_bits as usize;
                let mut bytes = vec![0u8; ((fh_bits + 7) / 8) as usize];
                let buffer = tr.gb.buffer();
                for k in 0..fh_bits {
                    if bit_at(buffer, (start_pos + k) as usize) != 0 {
                        bytes[(k / 8) as usize] |= 1 << (7 - (k % 8));
                    }
                }
                self.cbs.frame_header = bytes;
            }
        }
        Ok(())
    }

    /// `frame_obu`.
    fn frame_obu(&mut self, tr: &mut Tr) -> Result<(), i32> {
        self.frame_header_obu(tr, false)?;
        tr.av1_byte_alignment()?;
        Ok(())
    }

    /// `tile_group_obu` (with the `cbs_av1_ref_tile_data` calls of
    /// `cbs_av1_read_unit` around it).
    fn tile_group_obu(&mut self, tr: &mut Tr, unit: &crate::av1_cbs::Av1Unit) -> Result<(), i32> {
        if !self.cbs.seen_frame_header {
            return Err(AVERROR_INVALIDDATA);
        }
        Self::ref_tile_data(tr, unit.raw.len())?;

        tr.header("Tile Group");
        let num_tiles = self.cbs.tile_cols as i32 * self.cbs.tile_rows as i32;
        let tile_start_and_end_present_flag = if num_tiles > 1 {
            tr.av1_flags("tile_start_and_end_present_flag", &[])? as u8
        } else {
            0
        };
        let tg_end;
        if num_tiles == 1 || tile_start_and_end_present_flag == 0 {
            tg_end = num_tiles as u32 - 1;
        } else {
            let tile_bits =
                tile_log2(1, self.cbs.tile_cols as i32) + tile_log2(1, self.cbs.tile_rows as i32);
            let tg_start = tr.av1_fc(
                tile_bits,
                "tg_start",
                self.cbs.tile_num as u32,
                num_tiles as u32 - 1,
            )?;
            tg_end = tr.av1_fc(tile_bits, "tg_end", tg_start, num_tiles as u32 - 1)?;
        }
        self.cbs.tile_num = (tg_end + 1) as u16;
        tr.av1_byte_alignment()?;
        if tg_end == num_tiles as u32 - 1 {
            self.cbs.seen_frame_header = false;
        }

        Self::ref_tile_data(tr, unit.raw.len())?;
        Ok(())
    }

    /// `tile_list_obu`.
    fn tile_list_obu(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.av1_fb(8, "output_frame_width_in_tiles_minus_1")?;
        tr.av1_fb(8, "output_frame_height_in_tiles_minus_1")?;
        tr.av1_fb(16, "tile_count_minus_1")?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Metadata (cbs_av1_syntax_template.c)
    // -----------------------------------------------------------------------

    fn metadata_obu(&mut self, tr: &mut Tr) -> Result<(), i32> {
        let metadata_type = tr.av1_leb128("metadata_type")?;
        match metadata_type {
            1 => self.metadata_hdr_cll(tr),
            2 => self.metadata_hdr_mdcv(tr),
            3 => self.metadata_scalability(tr),
            4 => self.metadata_itut_t35(tr),
            5 => self.metadata_timecode(tr),
            _ => {
                tr.header("Unknown Metadata");
                let payload_size = tr.av1_payload_bytes_left();
                for i in 0..payload_size {
                    tr.av1_fbs(8, "payload[i]", &subs(&[i as i32]))?;
                }
                Ok(())
            }
        }
    }

    fn metadata_hdr_cll(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("HDR CLL Metadata");
        tr.av1_fb(16, "max_cll")?;
        tr.av1_fb(16, "max_fall")?;
        Ok(())
    }

    fn metadata_hdr_mdcv(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("HDR MDCV Metadata");
        for i in 0..3 {
            tr.av1_fbs(16, "primary_chromaticity_x[i]", &subs(&[i as i32]))?;
            tr.av1_fbs(16, "primary_chromaticity_y[i]", &subs(&[i as i32]))?;
        }
        tr.av1_fb(16, "white_point_chromaticity_x")?;
        tr.av1_fb(16, "white_point_chromaticity_y")?;
        tr.av1_fb(32, "luminance_max")?;
        tr.av1_fb(32, "luminance_min")?;
        Ok(())
    }

    fn metadata_scalability(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("Scalability Metadata");
        let scalability_mode_idc = tr.av1_fb(8, "scalability_mode_idc")?;
        if u64::from(scalability_mode_idc) == AV1_SCALABILITY_SS {
            self.scalability_structure(tr)?;
        }
        Ok(())
    }

    fn scalability_structure(&mut self, tr: &mut Tr) -> Result<(), i32> {
        if !self.have_seq {
            tr.lines.push(
                "No sequence header available: unable to parse scalability metadata.".to_owned(),
            );
            return Err(AVERROR_INVALIDDATA);
        }
        let seq = self.seq.clone();
        let spatial_layers_cnt_minus_1 = tr.av1_fb(2, "spatial_layers_cnt_minus_1")?;
        let spatial_layer_dimensions_present_flag =
            tr.av1_flags("spatial_layer_dimensions_present_flag", &[])?;
        let spatial_layer_description_present_flag =
            tr.av1_flags("spatial_layer_description_present_flag", &[])?;
        let temporal_group_description_present_flag =
            tr.av1_flags("temporal_group_description_present_flag", &[])?;
        tr.av1_fc(3, "scalability_structure_reserved_3bits", 0, 0)?;
        if spatial_layer_dimensions_present_flag != 0 {
            for i in 0..=spatial_layers_cnt_minus_1 {
                tr.av1_fcs(
                    16,
                    "spatial_layer_max_width[i]",
                    0,
                    u32::from(seq.max_frame_width_minus_1) + 1,
                    &subs(&[i as i32]),
                )?;
                tr.av1_fcs(
                    16,
                    "spatial_layer_max_height[i]",
                    0,
                    u32::from(seq.max_frame_height_minus_1) + 1,
                    &subs(&[i as i32]),
                )?;
            }
        }
        if spatial_layer_description_present_flag != 0 {
            for i in 0..=spatial_layers_cnt_minus_1 {
                tr.av1_fbs(8, "spatial_layer_ref_id[i]", &subs(&[i as i32]))?;
            }
        }
        if temporal_group_description_present_flag != 0 {
            let temporal_group_size = tr.av1_fb(8, "temporal_group_size")?;
            for i in 0..temporal_group_size {
                tr.av1_fbs(3, "temporal_group_temporal_id[i]", &subs(&[i as i32]))?;
                tr.av1_flags(
                    "temporal_group_temporal_switching_up_point_flag[i]",
                    &subs(&[i as i32]),
                )?;
                tr.av1_flags(
                    "temporal_group_spatial_switching_up_point_flag[i]",
                    &subs(&[i as i32]),
                )?;
                let temporal_group_ref_cnt =
                    tr.av1_fbs(3, "temporal_group_ref_cnt[i]", &subs(&[i as i32]))?;
                for j in 0..temporal_group_ref_cnt {
                    tr.av1_fbs(
                        8,
                        "temporal_group_ref_pic_diff[i][j]",
                        &subs(&[i as i32, j as i32]),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn metadata_itut_t35(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("ITU-T T.35 Metadata");
        let itu_t_t35_country_code = tr.av1_fb(8, "itu_t_t35_country_code")?;
        if itu_t_t35_country_code == 0xff {
            tr.av1_fb(8, "itu_t_t35_country_code_extension_byte")?;
        }
        let payload_size = tr.av1_payload_bytes_left();
        for i in 0..payload_size {
            tr.av1_fcs(
                8,
                "itu_t_t35_payload_bytes[i]",
                0x00,
                0xff,
                &subs(&[i as i32]),
            )?;
        }
        Ok(())
    }

    fn metadata_timecode(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("Timecode Metadata");
        tr.av1_fb(5, "counting_type")?;
        let full_timestamp_flag = tr.av1_flags("full_timestamp_flag", &[])?;
        tr.av1_flags("discontinuity_flag", &[])?;
        tr.av1_flags("cnt_dropped_flag", &[])?;
        tr.av1_fb(9, "n_frames")?;
        if full_timestamp_flag != 0 {
            tr.av1_fc(6, "seconds_value", 0, 59)?;
            tr.av1_fc(6, "minutes_value", 0, 59)?;
            tr.av1_fc(5, "hours_value", 0, 23)?;
        } else {
            let seconds_flag = tr.av1_flags("seconds_flag", &[])?;
            if seconds_flag != 0 {
                tr.av1_fc(6, "seconds_value", 0, 59)?;
                let minutes_flag = tr.av1_flags("minutes_flag", &[])?;
                if minutes_flag != 0 {
                    tr.av1_fc(6, "minutes_value", 0, 59)?;
                    let hours_flag = tr.av1_flags("hours_flag", &[])?;
                    if hours_flag != 0 {
                        tr.av1_fc(5, "hours_value", 0, 23)?;
                    }
                }
            }
        }
        let time_offset_length = tr.av1_fb(5, "time_offset_length")?;
        if time_offset_length > 0 {
            tr.av1_fb(time_offset_length as i32, "time_offset_value")?;
        }
        Ok(())
    }

    fn padding_obu(&mut self, tr: &mut Tr) -> Result<(), i32> {
        tr.header("Padding");
        let payload_size = tr.av1_payload_bytes_left();
        for i in 0..payload_size {
            tr.av1_fcs(8, "obu_padding_byte[i]", 0x00, 0xff, &subs(&[i as i32]))?;
        }
        Ok(())
    }
}
