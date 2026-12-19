//! `trace_headers` bitstream filter
//! (`libavcodec/bsf/trace_headers.c`, release/9.1).
//!
//! Logs the syntax elements of every coded bitstream unit of a packet through
//! the Coded Bitstream layer, then passes the packet through unchanged.  The
//! log format is the one of `ff_cbs_trace_read_log` (`libavcodec/cbs.c`):
//!
//! ```text
//! <position>  <name><padding><bits> = <value>
//! ```
//!
//! with `position` left-justified in 10 columns, the element name, the raw
//! bits right-aligned to `61 - strlen(name)` columns (or `bits + 2` when the
//! name and bits together do not fit in 60), and the decoded value.  `[i]`
//! placeholders in element names are replaced by the subscript arguments of
//! the element.  Section headers ("Sequence Parameter Set", ...) are logged
//! without a position, exactly like `ff_cbs_trace_header`.
//!
//! The filter is log-only: [`TraceHeadersBsf::filter`] returns the input
//! packet unchanged.  Collected log lines (extradata trace from `init` plus
//! every packet) are exposed through [`TraceHeadersBsf::log_lines`] /
//! [`TraceHeadersBsf::take_log_lines`]; the av_log prefix of the C output
//! (`[trace_headers @ 0x...] `) has no Rust equivalent and is not part of
//! the lines.
//!
//! # Covered codecs
//!
//! * H.264: every unit type of the C CBS implementation is decomposed and
//!   traced (SPS, SPS extension, PPS, slice headers, AUD, SEI, filler,
//!   end of sequence/stream), including the SEI message types of
//!   `cbs_h264.c` / `cbs_sei.c` (buffering period, picture timing, pan-scan
//!   rectangle, recovery point, film grain, frame packing, display
//!   orientation, filler, user data, decoded picture hash, mastering display,
//!   content light level, alternative transfer characteristics, ambient
//!   viewing environment).
//! * HEVC: NAL unit header, VPS, SPS, PPS (including the range/multilayer/SCC
//!   extensions), AUD, filler data and slice segment headers (including the
//!   reference picture list modification and prediction weight table) are
//!   decomposed and traced, with the same `profile_tier_level`, HRD, VUI,
//!   short-term RPS and scaling list syntax as C.
//! * AV1: every OBU the C CBS implementation decomposes is traced - OBU
//!   header and size, sequence header, temporal delimiter, frame header
//!   (full uncompressed header including tile info, quantization,
//!   segmentation, delta q/lf, loop filter, CDEF, loop restoration, tx mode,
//!   reference mode, skip mode, global motion and film grain), tile group,
//!   tile list, metadata (HDR CLL/MDCV, scalability, ITU-T T.35, timecode,
//!   unknown) and padding - including the `Frame %d: ...` debug line of
//!   `uncompressed_header`.
//! * MPEG-2: every unit type of the C CBS implementation (sequence header,
//!   sequence/sequence display/quant matrix/picture display/picture coding
//!   extensions, picture header, group of pictures, user data, sequence end
//!   and slice headers), with the same context-dependent fields.
//!
//! The `nal_unit_type: ...` debug lines that `ff_h2645_packet_split` emits
//! before the syntax trace are reproduced for H.264 and HEVC.
//!
//! # Documented limits
//!
//! * VVC is accepted by `init` (the C filter lists all CBS codec ids) but its
//!   units are not traced: the local CBS module only parses the subsets used
//!   by the metadata filters, and a partial trace cannot match the oracle.
//!   Only the packet header line is logged for it.
//! * HEVC SEI messages are not decomposed (nothing is traced for those
//!   units).
//! * Units that the C CBS layer does not decompose either (`ENOSYS`) are
//!   reported with the same `Decomposition unimplemented for unit ...`
//!   verbose message as C.
//! * An empty extradata is treated as absent (C tests the pointer, which
//!   Rust's `Vec` cannot distinguish).
//! * The verbose/warning lines of the NAL splitting for units dropped before
//!   the fragment is built (empty NAL units, invalid NAL headers) and the
//!   "bytes left at end of AVCC header" warning are not reproduced.
//! * Packet timestamps/flags shown in the `Packet:` line come from the
//!   [`AVPacket`] fields; the av_log prefix is not part of the log lines.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AV1, AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_VVC,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket};

use crate::filter_units::{h2645_packet_split, split_avcc_extradata};
use crate::h264_cbs::{
    H264_MAX_DPB_FRAMES, H264_MAX_HEIGHT, H264_MAX_MB_HEIGHT, H264_MAX_MB_PIC_SIZE,
    H264_MAX_MB_WIDTH, H264_MAX_WIDTH, H264RawHrd, H264RawNalUnitHeader, H264RawSps, H264RawVui,
    max_uint_bits,
};
use crate::h265_cbs::{HEVC_MAX_HEIGHT, HEVC_MAX_WIDTH};

// ---------------------------------------------------------------------------
// Trace log
// ---------------------------------------------------------------------------

/// One syntax element trace (`ff_cbs_trace_read_log`).
///
/// `bits` is the raw bit string of the element, `value` the decoded value.
fn format_trace(position: i32, name: &str, bits: &str, value: i64) -> String {
    let name_len = name.len() as i32;
    let bits_len = bits.len() as i32;
    let pad = if name_len + bits_len > 60 {
        bits_len + 2
    } else {
        61 - name_len
    };
    if pad >= 0 {
        format!(
            "{position:<10}  {name}{bits:>pad$} = {value}",
            pad = pad as usize
        )
    } else {
        // C `%*s` with a negative width left-justifies.
        format!(
            "{position:<10}  {name}{bits:<pad$} = {value}",
            pad = (-pad) as usize
        )
    }
}

/// Substitutes `[i]` placeholders in a syntax element name by the subscript
/// values, literal port of the loop in `ff_cbs_trace_read_log`: `subscripts`
/// holds the count first, then the values.
fn substitute_name(name: &str, subscripts: &[i32]) -> String {
    let count = subscripts.first().copied().unwrap_or(0);
    let src = name.as_bytes();
    let mut out = String::with_capacity(name.len());
    let mut n = 0i32;
    let mut i = 0usize;
    while i < src.len() {
        if src[i] == b'[' {
            if n < count {
                n += 1;
                out.push('[');
                out.push_str(&subscripts[n as usize].to_string());
                i += 1;
                while i < src.len() && src[i] != b']' {
                    i += 1;
                }
            } else {
                while i < src.len() && src[i] != b']' {
                    out.push(src[i] as char);
                    i += 1;
                }
            }
        } else {
            out.push(src[i] as char);
            i += 1;
        }
    }
    out
}

/// Bit reader carrying the trace log of one coded bitstream unit.
pub(crate) struct Tr<'a> {
    pub(crate) gb: GetBitContext<'a>,
    pub(crate) lines: Vec<String>,
}

impl<'a> Tr<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(data),
            lines: Vec::new(),
        }
    }

    /// Sub-reader over the same buffer limited to `end_bit` (C
    /// `init_get_bits(&payload_gbc, rw->buffer, end_bit)` followed by a skip
    /// to `start_bit`).
    fn sub_limited(&self, start_bit: i32, end_bit: i32) -> Self {
        let end_byte = ((end_bit / 8) as usize).min(self.gb.buffer().len());
        let mut gb = GetBitContext::init_get_bits(&self.gb.buffer()[..end_byte]);
        gb.skip_bits_long(start_bit);
        Self {
            gb,
            lines: Vec::new(),
        }
    }

    pub(crate) fn position(&self) -> i32 {
        self.gb.get_bits_count()
    }

    pub(crate) fn bits_left(&self) -> i32 {
        self.gb.bits_left()
    }

    pub(crate) fn byte_alignment(&self) -> i32 {
        self.gb.get_bits_count() % 8
    }

    pub(crate) fn show_bits(&self, n: i32) -> u32 {
        self.gb.show_bits(n)
    }

    pub(crate) fn skip_bits_long(&mut self, n: i32) {
        self.gb.skip_bits_long(n);
    }

    /// `ff_cbs_h2645_read_more_rbsp_data`.
    fn more_rbsp_data(&self) -> bool {
        let bits_left = self.gb.bits_left();
        if bits_left > 8 {
            return true;
        }
        if bits_left == 0 {
            return false;
        }
        (self.gb.show_bits(bits_left) & max_uint_bits(bits_left - 1)) != 0
    }

    /// `ff_cbs_trace_header`.
    pub(crate) fn header(&mut self, name: &str) {
        self.lines.push(name.to_owned());
    }

    /// `ff_cbs_trace_read_log`: re-reads the bits from the saved start
    /// context and formats one element line.
    pub(crate) fn trace_element(
        &mut self,
        start: GetBitContext<'a>,
        length: i32,
        name: &str,
        subscripts: &[i32],
        value: i64,
    ) {
        let position = start.get_bits_count();
        debug_assert!(length < 256);
        let mut g = start;
        let mut bits = String::with_capacity(length.max(0) as usize);
        for _ in 0..length {
            bits.push(if g.get_bits1() != 0 { '1' } else { '0' });
        }
        let name = substitute_name(name, subscripts);
        self.lines.push(format_trace(position, &name, &bits, value));
    }

    /// `ff_cbs_read_unsigned` (`u(width, name, range_min, range_max)`).
    pub(crate) fn u(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        debug_assert!(width > 0 && width <= 32);
        let start = self.gb.clone_ctx();
        if self.gb.bits_left() < width {
            self.lines
                .push(format!("Invalid value at {name}: bitstream ended."));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(width);
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ub(width, name)` (`ff_cbs_read_simple_unsigned`).
    pub(crate) fn ub(&mut self, width: i32, name: &str, subscripts: &[i32]) -> Result<u32, i32> {
        self.u(width, name, subscripts, 0, u32::MAX)
    }

    /// `flag(name)`.
    pub(crate) fn flag(&mut self, name: &str) -> Result<u8, i32> {
        Ok(self.ub(1, name, &[])? as u8)
    }

    /// `fixed(width, name, value)`.
    pub(crate) fn fixed(&mut self, width: i32, name: &str, value: u32) -> Result<(), i32> {
        self.u(width, name, &[], value, value)?;
        Ok(())
    }

    /// `ff_cbs_read_signed` (`i(width, name, range_min, range_max)`).
    pub(crate) fn i(
        &mut self,
        width: i32,
        name: &str,
        subscripts: &[i32],
        range_min: i32,
        range_max: i32,
    ) -> Result<i32, i32> {
        debug_assert!(width > 0 && width <= 32);
        let start = self.gb.clone_ctx();
        if self.gb.bits_left() < width {
            self.lines
                .push(format!("Invalid value at {name}: bitstream ended."));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_sbits(width);
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_ue_golomb`.
    pub(crate) fn ue(
        &mut self,
        name: &str,
        subscripts: &[i32],
        range_min: u32,
        range_max: u32,
    ) -> Result<u32, i32> {
        let start = self.gb.clone_ctx();
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            if max_length >= 32 {
                self.lines.push(format!(
                    "Invalid ue-golomb code at {name}: more than 31 zeroes."
                ));
            } else {
                self.lines.push(format!(
                    "Invalid ue-golomb code at {name}: bitstream ended."
                ));
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);
        if self.gb.bits_left() < leading_zeroes + 1 {
            self.lines.push(format!(
                "Invalid ue-golomb code at {name}: bitstream ended."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        let value = self.gb.get_bits_long(leading_zeroes + 1) - 1;
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }

    /// `ff_cbs_read_se_golomb`.
    pub(crate) fn se(
        &mut self,
        name: &str,
        subscripts: &[i32],
        range_min: i32,
        range_max: i32,
    ) -> Result<i32, i32> {
        let start = self.gb.clone_ctx();
        let max_length = self.gb.bits_left().min(32);
        let leading_bits = if max_length > 0 {
            self.gb.show_bits_long(max_length)
        } else {
            0
        };
        if leading_bits == 0 {
            if max_length >= 32 {
                self.lines.push(format!(
                    "Invalid se-golomb code at {name}: more than 31 zeroes."
                ));
            } else {
                self.lines.push(format!(
                    "Invalid se-golomb code at {name}: bitstream ended."
                ));
            }
            return Err(AVERROR_INVALIDDATA);
        }
        let leading_zeroes = max_length - 1 - av_log2(leading_bits);
        self.gb.skip_bits_long(leading_zeroes);
        if self.gb.bits_left() < leading_zeroes + 1 {
            self.lines.push(format!(
                "Invalid se-golomb code at {name}: bitstream ended."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        let unsigned_value = self.gb.get_bits_long(leading_zeroes + 1);
        let value: i32 = if unsigned_value & 1 != 0 {
            ((unsigned_value / 2) as i32).wrapping_neg()
        } else {
            (unsigned_value / 2) as i32
        };
        self.trace_element(
            start,
            self.gb.get_bits_count() - start.get_bits_count(),
            name,
            subscripts,
            i64::from(value),
        );
        if value < range_min || value > range_max {
            self.lines.push(format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}]."
            ));
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(value)
    }
}

/// `av_log2()` for non-zero values.
fn av_log2(v: u32) -> i32 {
    debug_assert!(v != 0);
    31 - v.leading_zeros() as i32
}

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

// ---------------------------------------------------------------------------
// H.264
// ---------------------------------------------------------------------------

const H264_NAL_PPS: u32 = 8;
const H264_NAL_END_SEQUENCE: u32 = 10;
const H264_NAL_END_STREAM: u32 = 11;
const H264_NAL_SPS_EXT: u32 = 13;

const H264_MAX_SPS_COUNT: usize = 32;
const H264_MAX_PPS_COUNT: usize = 256;
const H264_MAX_RPLM_COUNT: usize = 32;
const H264_MAX_MMCO_COUNT: usize = 66;

// SEI payload types (`libavcodec/sei.h`).
const SEI_TYPE_BUFFERING_PERIOD: u32 = 0;
const SEI_TYPE_PIC_TIMING: u32 = 1;
const SEI_TYPE_PAN_SCAN_RECT: u32 = 2;
const SEI_TYPE_FILLER_PAYLOAD: u32 = 3;
const SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35: u32 = 4;
const SEI_TYPE_USER_DATA_UNREGISTERED: u32 = 5;
const SEI_TYPE_RECOVERY_POINT: u32 = 6;
const SEI_TYPE_FILM_GRAIN_CHARACTERISTICS: u32 = 19;
const SEI_TYPE_FRAME_PACKING_ARRANGEMENT: u32 = 45;
const SEI_TYPE_DISPLAY_ORIENTATION: u32 = 47;
const SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
const SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO: u32 = 144;
const SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS: u32 = 147;
const SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT: u32 = 148;
const SEI_TYPE_DECODED_PICTURE_HASH: u32 = 132;

const MAX_FRAGMENT_SEI_MESSAGES: u32 = 1024;

/// `H264RawPPS` fields used after the PPS is stored (by the slice header).
#[derive(Clone, Debug, Default)]
struct H264Pps {
    pic_parameter_set_id: u32,
    seq_parameter_set_id: u32,
    entropy_coding_mode_flag: u8,
    bottom_field_pic_order_in_frame_present_flag: u8,
    num_slice_groups_minus1: u32,
    slice_group_map_type: u32,
    slice_group_change_rate_minus1: u32,
    num_ref_idx_l0_default_active_minus1: u32,
    num_ref_idx_l1_default_active_minus1: u32,
    weighted_pred_flag: u8,
    weighted_bipred_idc: u8,
    chroma_qp_index_offset: i32,
    deblocking_filter_control_present_flag: u8,
    redundant_pic_cnt_present_flag: u8,
}

/// `H264RawSliceHeader` fields needed by the trace and later elements.
#[derive(Clone, Debug, Default)]
struct H264SliceHeader {
    nal_unit_header: H264RawNalUnitHeader,
    first_mb_in_slice: u32,
    slice_type: u32,
    pic_parameter_set_id: u32,
    frame_num: u32,
    field_pic_flag: u8,
    bottom_field_flag: u8,
    num_ref_idx_l0_active_minus1: u32,
    num_ref_idx_l1_active_minus1: u32,
    disable_deblocking_filter_idc: u32,
}

/// H.264 CBS state shared between the units of a fragment (and between
/// fragments, like `CodedBitstreamH264Context`).
#[derive(Clone, Debug)]
struct H264State {
    sps: [Option<Box<H264RawSps>>; H264_MAX_SPS_COUNT],
    pps: [Option<Box<H264Pps>>; H264_MAX_PPS_COUNT],
    active_sps: Option<usize>,
    active_pps: Option<usize>,
    last_slice_nal_unit_type: u8,
    sei_count: u32,
    mp4: bool,
    nal_length_size: usize,
}

impl Default for H264State {
    fn default() -> Self {
        Self {
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            active_sps: None,
            active_pps: None,
            last_slice_nal_unit_type: 0,
            sei_count: 0,
            mp4: false,
            nal_length_size: 0,
        }
    }
}

impl H264State {
    fn replace_sps(&mut self, id: usize, sps: Box<H264RawSps>) {
        // cbs_h2645_replace_ps: an active parameter set that is replaced is
        // cleared.
        if self.active_sps == Some(id) {
            self.active_sps = None;
        }
        self.sps[id] = Some(sps);
    }

    fn replace_pps(&mut self, id: usize, pps: Box<H264Pps>) {
        if self.active_pps == Some(id) {
            self.active_pps = None;
        }
        self.pps[id] = Some(pps);
    }
}

/// `h264_nal_type_name` (`libavcodec/h2645_parse.c`).
fn h264_nal_type_name(nal_type: i32) -> &'static str {
    const NAMES: [&str; 32] = [
        "Unspecified 0",
        "Coded slice of a non-IDR picture",
        "Coded slice data partition A",
        "Coded slice data partition B",
        "Coded slice data partition C",
        "IDR",
        "SEI",
        "SPS",
        "PPS",
        "AUD",
        "End of sequence",
        "End of stream",
        "Filler data",
        "SPS extension",
        "Prefix",
        "Subset SPS",
        "Depth parameter set",
        "Reserved 17",
        "Reserved 18",
        "Auxiliary coded picture without partitioning",
        "Slice extension",
        "Slice extension for a depth view or a 3D-AVC texture view",
        "Reserved 22",
        "Reserved 23",
        "Unspecified 24",
        "Unspecified 25",
        "Unspecified 26",
        "Unspecified 27",
        "Unspecified 28",
        "Unspecified 29",
        "Unspecified 30",
        "Unspecified 31",
    ];
    NAMES[nal_type.clamp(0, 31) as usize]
}

// ---------------------------------------------------------------------------
// H.264 syntax (cbs_h264_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

fn h264_rbsp_trailing_bits(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "rbsp_stop_one_bit", 1)?;
    while tr.byte_alignment() != 0 {
        tr.fixed(1, "rbsp_alignment_zero_bit", 0)?;
    }
    Ok(())
}

fn h264_nal_unit_header(
    tr: &mut Tr,
    header: &mut H264RawNalUnitHeader,
    valid_type_mask: u32,
) -> Result<(), i32> {
    tr.fixed(1, "forbidden_zero_bit", 0)?;
    header.nal_ref_idc = tr.ub(2, "nal_ref_idc", &[])? as u8;
    header.nal_unit_type = tr.ub(5, "nal_unit_type", &[])? as u8;

    if (1u32 << header.nal_unit_type) & valid_type_mask == 0 {
        tr.lines
            .push(format!("Invalid NAL unit type {}.", header.nal_unit_type));
        return Err(AVERROR_INVALIDDATA);
    }

    if header.nal_unit_type == 14 || header.nal_unit_type == 20 || header.nal_unit_type == 21 {
        if header.nal_unit_type != 21 {
            header.svc_extension_flag = tr.flag("svc_extension_flag")?;
        } else {
            header.avc_3d_extension_flag = tr.flag("avc_3d_extension_flag")?;
        }
        if header.svc_extension_flag != 0 {
            tr.lines.push("SVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        } else if header.avc_3d_extension_flag != 0 {
            tr.lines.push("3DAVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        } else {
            tr.lines.push("MVC not supported.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        }
    }
    Ok(())
}

fn h264_scaling_list(
    tr: &mut Tr,
    delta_scale: &mut [i8; 64],
    size_of_scaling_list: i32,
) -> Result<(), i32> {
    let mut scale = 8i32;
    for i in 0..size_of_scaling_list as usize {
        delta_scale[i] = tr.se("delta_scale[i]", &subs(&[i as i32]), -128, 127)? as i8;
        scale = (scale + i32::from(delta_scale[i]) + 256) % 256;
        if scale == 0 {
            break;
        }
    }
    Ok(())
}

fn h264_hrd_parameters(tr: &mut Tr, hrd: &mut H264RawHrd) -> Result<(), i32> {
    hrd.cpb_cnt_minus1 = tr.ue("cpb_cnt_minus1", &[], 0, 31)? as u8;
    hrd.bit_rate_scale = tr.ub(4, "bit_rate_scale", &[])? as u8;
    hrd.cpb_size_scale = tr.ub(4, "cpb_size_scale", &[])? as u8;

    for i in 0..=hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[i] = tr.ue(
            "bit_rate_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        hrd.cpb_size_value_minus1[i] = tr.ue(
            "cpb_size_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        hrd.cbr_flag[i] = tr.ub(1, "cbr_flag[i]", &subs(&[i as i32]))? as u8;
    }

    hrd.initial_cpb_removal_delay_length_minus1 =
        tr.ub(5, "initial_cpb_removal_delay_length_minus1", &[])? as u8;
    hrd.cpb_removal_delay_length_minus1 = tr.ub(5, "cpb_removal_delay_length_minus1", &[])? as u8;
    hrd.dpb_output_delay_length_minus1 = tr.ub(5, "dpb_output_delay_length_minus1", &[])? as u8;
    hrd.time_offset_length = tr.ub(5, "time_offset_length", &[])? as u8;
    Ok(())
}

fn h264_vui_parameters(
    tr: &mut Tr,
    vui: &mut H264RawVui,
    profile_idc: u8,
    constraint_set3_flag: u8,
) -> Result<(), i32> {
    vui.aspect_ratio_info_present_flag = tr.flag("aspect_ratio_info_present_flag")?;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = tr.ub(8, "aspect_ratio_idc", &[])? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = tr.ub(16, "sar_width", &[])? as u16;
            vui.sar_height = tr.ub(16, "sar_height", &[])? as u16;
        }
    }

    vui.overscan_info_present_flag = tr.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = tr.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = tr.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = tr.ub(3, "video_format", &[])? as u8;
        vui.video_full_range_flag = tr.flag("video_full_range_flag")?;
        vui.colour_description_present_flag = tr.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = tr.ub(8, "colour_primaries", &[])? as u8;
            vui.transfer_characteristics = tr.ub(8, "transfer_characteristics", &[])? as u8;
            vui.matrix_coefficients = tr.ub(8, "matrix_coefficients", &[])? as u8;
        }
    }

    vui.chroma_loc_info_present_flag = tr.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            tr.ue("chroma_sample_loc_type_top_field", &[], 0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            tr.ue("chroma_sample_loc_type_bottom_field", &[], 0, 5)? as u8;
    }

    vui.timing_info_present_flag = tr.flag("timing_info_present_flag")?;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = tr.u(32, "num_units_in_tick", &[], 1, u32::MAX)?;
        vui.time_scale = tr.u(32, "time_scale", &[], 1, u32::MAX)?;
        vui.fixed_frame_rate_flag = tr.flag("fixed_frame_rate_flag")?;
    }

    vui.nal_hrd_parameters_present_flag = tr.flag("nal_hrd_parameters_present_flag")?;
    if vui.nal_hrd_parameters_present_flag != 0 {
        h264_hrd_parameters(tr, &mut vui.nal_hrd_parameters)?;
    }

    vui.vcl_hrd_parameters_present_flag = tr.flag("vcl_hrd_parameters_present_flag")?;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        h264_hrd_parameters(tr, &mut vui.vcl_hrd_parameters)?;
    }

    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = tr.flag("low_delay_hrd_flag")?;
    }

    vui.pic_struct_present_flag = tr.flag("pic_struct_present_flag")?;

    vui.bitstream_restriction_flag = tr.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag =
            tr.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.max_bytes_per_pic_denom = tr.ue("max_bytes_per_pic_denom", &[], 0, 16)? as u8;
        vui.max_bits_per_mb_denom = tr.ue("max_bits_per_mb_denom", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_horizontal =
            tr.ue("log2_max_mv_length_horizontal", &[], 0, 16)? as u8;
        vui.log2_max_mv_length_vertical = tr.ue("log2_max_mv_length_vertical", &[], 0, 16)? as u8;
        vui.max_num_reorder_frames =
            tr.ue("max_num_reorder_frames", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
        vui.max_dec_frame_buffering =
            tr.ue("max_dec_frame_buffering", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
    } else {
        vui.motion_vectors_over_pic_boundaries_flag = 1;
        vui.max_bytes_per_pic_denom = 2;
        vui.max_bits_per_mb_denom = 1;
        vui.log2_max_mv_length_horizontal = 15;
        vui.log2_max_mv_length_vertical = 15;
        let (reorder, buffering) = h264_default_dpb_values(profile_idc, constraint_set3_flag);
        vui.max_num_reorder_frames = reorder;
        vui.max_dec_frame_buffering = buffering;
    }
    Ok(())
}

fn h264_default_dpb_values(profile_idc: u8, constraint_set3_flag: u8) -> (u8, u8) {
    if (profile_idc == 44
        || profile_idc == 86
        || profile_idc == 100
        || profile_idc == 110
        || profile_idc == 122
        || profile_idc == 244)
        && constraint_set3_flag != 0
    {
        (0, 0)
    } else {
        (H264_MAX_DPB_FRAMES as u8, H264_MAX_DPB_FRAMES as u8)
    }
}

fn h264_vui_parameters_default(vui: &mut H264RawVui, profile_idc: u8, constraint_set3_flag: u8) {
    vui.aspect_ratio_idc = 0;
    vui.video_format = 5;
    vui.video_full_range_flag = 0;
    vui.colour_primaries = 2;
    vui.transfer_characteristics = 2;
    vui.matrix_coefficients = 2;
    vui.chroma_sample_loc_type_top_field = 0;
    vui.chroma_sample_loc_type_bottom_field = 0;
    vui.fixed_frame_rate_flag = 0;
    vui.low_delay_hrd_flag = 1;
    vui.pic_struct_present_flag = 0;
    vui.motion_vectors_over_pic_boundaries_flag = 1;
    vui.max_bytes_per_pic_denom = 2;
    vui.max_bits_per_mb_denom = 1;
    vui.log2_max_mv_length_horizontal = 15;
    vui.log2_max_mv_length_vertical = 15;
    let (reorder, buffering) = h264_default_dpb_values(profile_idc, constraint_set3_flag);
    vui.max_num_reorder_frames = reorder;
    vui.max_dec_frame_buffering = buffering;
}

fn h264_sps(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut s = H264RawSps::default();

    tr.header("Sequence Parameter Set");

    h264_nal_unit_header(
        tr,
        &mut s.nal_unit_header,
        1 << crate::h264_cbs::H264_NAL_SPS,
    )?;

    s.profile_idc = tr.ub(8, "profile_idc", &[])? as u8;
    s.constraint_set0_flag = tr.flag("constraint_set0_flag")?;
    s.constraint_set1_flag = tr.flag("constraint_set1_flag")?;
    s.constraint_set2_flag = tr.flag("constraint_set2_flag")?;
    s.constraint_set3_flag = tr.flag("constraint_set3_flag")?;
    s.constraint_set4_flag = tr.flag("constraint_set4_flag")?;
    s.constraint_set5_flag = tr.flag("constraint_set5_flag")?;
    s.reserved_zero_2bits = tr.u(2, "reserved_zero_2bits", &[], 0, 0)? as u8;
    s.level_idc = tr.ub(8, "level_idc", &[])? as u8;

    s.seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)? as u8;

    if s.profile_idc == 100
        || s.profile_idc == 110
        || s.profile_idc == 122
        || s.profile_idc == 244
        || s.profile_idc == 44
        || s.profile_idc == 83
        || s.profile_idc == 86
        || s.profile_idc == 118
        || s.profile_idc == 128
        || s.profile_idc == 138
    {
        s.chroma_format_idc = tr.ue("chroma_format_idc", &[], 0, 3)? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = tr.flag("separate_colour_plane_flag")?;
        }
        s.bit_depth_luma_minus8 = tr.ue("bit_depth_luma_minus8", &[], 0, 6)? as u8;
        s.bit_depth_chroma_minus8 = tr.ue("bit_depth_chroma_minus8", &[], 0, 6)? as u8;
        s.qpprime_y_zero_transform_bypass_flag = tr.flag("qpprime_y_zero_transform_bypass_flag")?;
        s.seq_scaling_matrix_present_flag = tr.flag("seq_scaling_matrix_present_flag")?;
        if s.seq_scaling_matrix_present_flag != 0 {
            for i in 0..(if s.chroma_format_idc != 3 { 8 } else { 12 }) {
                s.seq_scaling_list_present_flag[i] =
                    tr.ub(1, "seq_scaling_list_present_flag[i]", &subs(&[i as i32]))? as u8;
                if s.seq_scaling_list_present_flag[i] != 0 {
                    if i < 6 {
                        h264_scaling_list(tr, &mut s.scaling_list_4x4[i].delta_scale, 16)?;
                    } else {
                        h264_scaling_list(tr, &mut s.scaling_list_8x8[i - 6].delta_scale, 64)?;
                    }
                }
            }
        }
    }

    s.log2_max_frame_num_minus4 = tr.ue("log2_max_frame_num_minus4", &[], 0, 12)? as u8;
    s.pic_order_cnt_type = tr.ue("pic_order_cnt_type", &[], 0, 2)? as u8;
    if s.pic_order_cnt_type == 0 {
        s.log2_max_pic_order_cnt_lsb_minus4 =
            tr.ue("log2_max_pic_order_cnt_lsb_minus4", &[], 0, 12)? as u8;
    } else if s.pic_order_cnt_type == 1 {
        s.delta_pic_order_always_zero_flag = tr.flag("delta_pic_order_always_zero_flag")?;
        s.offset_for_non_ref_pic = tr.se("offset_for_non_ref_pic", &[], i32::MIN + 1, i32::MAX)?;
        s.offset_for_top_to_bottom_field = tr.se(
            "offset_for_top_to_bottom_field",
            &[],
            i32::MIN + 1,
            i32::MAX,
        )?;
        s.num_ref_frames_in_pic_order_cnt_cycle =
            tr.ue("num_ref_frames_in_pic_order_cnt_cycle", &[], 0, 255)? as u8;
        for i in 0..s.num_ref_frames_in_pic_order_cnt_cycle as usize {
            s.offset_for_ref_frame[i] = tr.se(
                "offset_for_ref_frame[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
        }
    }

    s.max_num_ref_frames = tr.ue("max_num_ref_frames", &[], 0, H264_MAX_DPB_FRAMES)? as u8;
    s.gaps_in_frame_num_allowed_flag = tr.flag("gaps_in_frame_num_allowed_flag")?;

    s.pic_width_in_mbs_minus1 = tr.ue("pic_width_in_mbs_minus1", &[], 0, H264_MAX_MB_WIDTH)? as u16;
    s.pic_height_in_map_units_minus1 =
        tr.ue("pic_height_in_map_units_minus1", &[], 0, H264_MAX_MB_HEIGHT)? as u16;

    s.frame_mbs_only_flag = tr.flag("frame_mbs_only_flag")?;
    if s.frame_mbs_only_flag == 0 {
        s.mb_adaptive_frame_field_flag = tr.flag("mb_adaptive_frame_field_flag")?;
    }

    s.direct_8x8_inference_flag = tr.flag("direct_8x8_inference_flag")?;

    s.frame_cropping_flag = tr.flag("frame_cropping_flag")?;
    if s.frame_cropping_flag != 0 {
        s.frame_crop_left_offset = tr.ue("frame_crop_left_offset", &[], 0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_right_offset =
            tr.ue("frame_crop_right_offset", &[], 0, H264_MAX_WIDTH)? as u16;
        s.frame_crop_top_offset = tr.ue("frame_crop_top_offset", &[], 0, H264_MAX_HEIGHT)? as u16;
        s.frame_crop_bottom_offset =
            tr.ue("frame_crop_bottom_offset", &[], 0, H264_MAX_HEIGHT)? as u16;
    }

    s.vui_parameters_present_flag = tr.flag("vui_parameters_present_flag")?;
    if s.vui_parameters_present_flag != 0 {
        h264_vui_parameters(tr, &mut s.vui, s.profile_idc, s.constraint_set3_flag)?;
    } else {
        h264_vui_parameters_default(&mut s.vui, s.profile_idc, s.constraint_set3_flag);
    }

    h264_rbsp_trailing_bits(tr)?;

    st.replace_sps(s.seq_parameter_set_id as usize, Box::new(s));
    Ok(())
}

fn h264_sps_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence Parameter Set Extension");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_SPS_EXT)?;

    let _seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)?;
    let aux_format_idc = tr.ue("aux_format_idc", &[], 0, 3)?;
    if aux_format_idc != 0 {
        let bit_depth_aux_minus8 = tr.ue("bit_depth_aux_minus8", &[], 0, 4)?;
        let _alpha_incr_flag = tr.flag("alpha_incr_flag")?;
        let bits = bit_depth_aux_minus8 + 9;
        let _alpha_opaque_value = tr.ub(bits as i32, "alpha_opaque_value", &[])?;
        let _alpha_transparent_value = tr.ub(bits as i32, "alpha_transparent_value", &[])?;
    }
    let _additional_extension_flag = tr.flag("additional_extension_flag")?;

    h264_rbsp_trailing_bits(tr)
}

fn h264_pps(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut p = H264Pps::default();

    tr.header("Picture Parameter Set");

    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_PPS)?;

    p.pic_parameter_set_id = tr.ue("pic_parameter_set_id", &[], 0, 255)?;
    p.seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)?;

    let sps = st.sps[p.seq_parameter_set_id as usize]
        .as_deref()
        .ok_or_else(|| AVERROR_INVALIDDATA)?
        .clone();

    p.entropy_coding_mode_flag = tr.flag("entropy_coding_mode_flag")?;
    p.bottom_field_pic_order_in_frame_present_flag =
        tr.flag("bottom_field_pic_order_in_frame_present_flag")?;

    p.num_slice_groups_minus1 = tr.ue("num_slice_groups_minus1", &[], 0, 7)?;
    if p.num_slice_groups_minus1 > 0 {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);

        p.slice_group_map_type = tr.ue("slice_group_map_type", &[], 0, 6)?;
        if p.slice_group_map_type == 0 {
            for i_group in 0..=p.num_slice_groups_minus1 {
                let _run_length_minus1 = tr.ue(
                    "run_length_minus1[i]",
                    &subs(&[i_group as i32]),
                    0,
                    pic_size - 1,
                )?;
            }
        } else if p.slice_group_map_type == 2 {
            for i_group in 0..p.num_slice_groups_minus1 {
                let top_left = tr.ue("top_left[i]", &subs(&[i_group as i32]), 0, pic_size - 1)?;
                let _bottom_right = tr.ue(
                    "bottom_right[i]",
                    &subs(&[i_group as i32]),
                    top_left,
                    pic_size - 1,
                )?;
            }
        } else if p.slice_group_map_type == 3
            || p.slice_group_map_type == 4
            || p.slice_group_map_type == 5
        {
            let _slice_group_change_direction_flag =
                tr.flag("slice_group_change_direction_flag")?;
            p.slice_group_change_rate_minus1 =
                tr.ue("slice_group_change_rate_minus1", &[], 0, pic_size - 1)?;
        } else if p.slice_group_map_type == 6 {
            let pic_size_in_map_units_minus1 = tr.ue(
                "pic_size_in_map_units_minus1",
                &[],
                pic_size - 1,
                pic_size - 1,
            )?;
            for i in 0..=pic_size_in_map_units_minus1 {
                let _slice_group_id = tr.ub(
                    av_log2(2 * p.num_slice_groups_minus1 + 1),
                    "slice_group_id[i]",
                    &subs(&[i as i32]),
                )?;
            }
        }
    }

    p.num_ref_idx_l0_default_active_minus1 =
        tr.ue("num_ref_idx_l0_default_active_minus1", &[], 0, 31)?;
    p.num_ref_idx_l1_default_active_minus1 =
        tr.ue("num_ref_idx_l1_default_active_minus1", &[], 0, 31)?;

    p.weighted_pred_flag = tr.flag("weighted_pred_flag")?;
    p.weighted_bipred_idc = tr.u(2, "weighted_bipred_idc", &[], 0, 2)? as u8;

    let _pic_init_qp_minus26 = tr.se(
        "pic_init_qp_minus26",
        &[],
        -26 - 6 * i32::from(sps.bit_depth_luma_minus8),
        25,
    )?;
    let _pic_init_qs_minus26 = tr.se("pic_init_qs_minus26", &[], -26, 25)?;
    p.chroma_qp_index_offset = tr.se("chroma_qp_index_offset", &[], -12, 12)?;

    p.deblocking_filter_control_present_flag = tr.flag("deblocking_filter_control_present_flag")?;
    let _constrained_intra_pred_flag = tr.flag("constrained_intra_pred_flag")?;
    p.redundant_pic_cnt_present_flag = tr.flag("redundant_pic_cnt_present_flag")?;

    if tr.more_rbsp_data() {
        let _transform_8x8_mode_flag = tr.flag("transform_8x8_mode_flag")?;
        let pic_scaling_matrix_present_flag = tr.flag("pic_scaling_matrix_present_flag")?;
        if pic_scaling_matrix_present_flag != 0 {
            let count = 6
                + (if sps.chroma_format_idc != 3 { 2 } else { 6 })
                    * i32::from(_transform_8x8_mode_flag != 0);
            for i in 0..count {
                let present = tr.ub(1, "pic_scaling_list_present_flag[i]", &subs(&[i]))?;
                if present != 0 {
                    if i < 6 {
                        let mut list = [0i8; 64];
                        h264_scaling_list(tr, &mut list, 16)?;
                    } else {
                        let mut list = [0i8; 64];
                        h264_scaling_list(tr, &mut list, 64)?;
                    }
                }
            }
        }
        let _second_chroma_qp_index_offset =
            tr.se("second_chroma_qp_index_offset", &[], -12, 12)?;
    }

    h264_rbsp_trailing_bits(tr)?;

    st.replace_pps(p.pic_parameter_set_id as usize, Box::new(p));
    Ok(())
}

fn h264_aud(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Access Unit Delimiter");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_AUD)?;
    let _primary_pic_type = tr.ub(3, "primary_pic_type", &[])?;
    h264_rbsp_trailing_bits(tr)
}

fn h264_filler(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Filler Data");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_FILLER_DATA)?;
    while tr.show_bits(8) == 0xff {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    h264_rbsp_trailing_bits(tr)
}

fn h264_end_of_sequence(tr: &mut Tr) -> Result<(), i32> {
    tr.header("End of Sequence");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_END_SEQUENCE)
}

fn h264_end_of_stream(tr: &mut Tr) -> Result<(), i32> {
    tr.header("End of Stream");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << H264_NAL_END_STREAM)
}

// ---------------------------------------------------------------------------
// H.264 SEI messages (cbs_h264_syntax_template.c / cbs_sei_syntax_template.c)
// ---------------------------------------------------------------------------

fn h264_sei(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Supplemental Enhancement Information");
    let mut header = H264RawNalUnitHeader::default();
    h264_nal_unit_header(tr, &mut header, 1 << crate::h264_cbs::H264_NAL_SEI)?;
    sei_message_list(tr, st)?;
    h264_rbsp_trailing_bits(tr)
}

fn sei_message_list(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    loop {
        let mut payload_type = 0u32;
        let mut payload_size = 0u32;

        while tr.show_bits(8) == 0xff {
            tr.fixed(8, "ff_byte", 0xff)?;
            payload_type += 255;
        }
        payload_type += tr.u(8, "last_payload_type_byte", &[], 0, 254)?;

        while tr.show_bits(8) == 0xff {
            tr.fixed(8, "ff_byte", 0xff)?;
            payload_size += 255;
        }
        payload_size += tr.u(8, "last_payload_size_byte", &[], 0, 254)?;

        // There must be space remaining for both the payload and the
        // trailing bits on the SEI NAL unit.
        if i64::from(payload_size) + 1 > i64::from(tr.bits_left() / 8) {
            tr.lines.push(format!(
                "Invalid SEI message: payload_size too large ({payload_size} bytes)."
            ));
            return Err(AVERROR_INVALIDDATA);
        }

        // C: init_get_bits(&payload_gbc, rw->buffer, get_bits_count(rw) +
        // 8 * payload_size); skip_bits_long(&payload_gbc, get_bits_count(rw));
        let payload_start = tr.position();
        let payload_end = payload_start + 8 * payload_size as i32;
        let mut payload = tr.sub_limited(payload_start, payload_end);

        if st.sei_count >= MAX_FRAGMENT_SEI_MESSAGES {
            tr.lines
                .push("Too many SEI messages in a fragment.".to_owned());
            return Err(AVERROR_PATCHWELCOME);
        }
        st.sei_count += 1;

        sei_message(st, payload_type, payload_size, &mut payload)?;
        tr.lines.append(&mut payload.lines);

        tr.skip_bits_long(8 * payload_size as i32);

        if !tr.more_rbsp_data() {
            break;
        }
    }
    Ok(())
}

/// `cbs_sei_read_message` (`message()` in cbs_sei_syntax_template.c).
fn sei_message(
    st: &mut H264State,
    payload_type: u32,
    payload_size: u32,
    payload: &mut Tr,
) -> Result<(), i32> {
    let start_position = payload.position();

    let result = match payload_type {
        SEI_TYPE_BUFFERING_PERIOD => sei_buffering_period(payload, st),
        SEI_TYPE_PIC_TIMING => sei_pic_timing(payload, st),
        SEI_TYPE_PAN_SCAN_RECT => sei_pan_scan_rect(payload),
        SEI_TYPE_RECOVERY_POINT => sei_recovery_point(payload),
        SEI_TYPE_FILM_GRAIN_CHARACTERISTICS => sei_film_grain_characteristics(payload, st),
        SEI_TYPE_FRAME_PACKING_ARRANGEMENT => sei_frame_packing_arrangement(payload),
        SEI_TYPE_DISPLAY_ORIENTATION => sei_display_orientation(payload),
        SEI_TYPE_FILLER_PAYLOAD => sei_filler_payload(payload, payload_size),
        SEI_TYPE_USER_DATA_REGISTERED_ITU_T_T35 => sei_user_data_registered(payload, payload_size),
        SEI_TYPE_USER_DATA_UNREGISTERED => sei_user_data_unregistered(payload, payload_size),
        SEI_TYPE_DECODED_PICTURE_HASH => sei_decoded_picture_hash(payload),
        SEI_TYPE_MASTERING_DISPLAY_COLOUR_VOLUME => sei_mastering_display_colour_volume(payload),
        SEI_TYPE_CONTENT_LIGHT_LEVEL_INFO => sei_content_light_level_info(payload),
        SEI_TYPE_ALTERNATIVE_TRANSFER_CHARACTERISTICS => {
            sei_alternative_transfer_characteristics(payload)
        }
        SEI_TYPE_AMBIENT_VIEWING_ENVIRONMENT => sei_ambient_viewing_environment(payload),
        _ => {
            // No type descriptor: the payload is carried as raw bytes.
            for i in 0..payload_size {
                let _ = payload.ub(8, "payload_byte[i]", &subs(&[i as i32]))?;
            }
            return Ok(());
        }
    };
    result?;

    let current_position = payload.position();
    let bits_written = current_position - start_position;

    if payload.byte_alignment() != 0 || bits_written < 8 * payload_size as i32 {
        let mut bits_left = 8 * payload_size as i32 - bits_written;
        if bits_left < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tmp = payload.gb.clone_ctx();
        if bits_left > 8 {
            tmp.skip_bits_long(bits_left - 8);
        }
        let trailing_bits = tmp.get_bits(bits_left.min(8));
        if trailing_bits == 0 {
            // The trailing bits must contain a bit_equal_to_one, so they
            // can't all be zero.
            return Err(AVERROR_INVALIDDATA);
        }
        let trailing_zero_bits = trailing_bits.trailing_zeros();
        let extension_bit_length = bits_left - 1 - trailing_zero_bits as i32;

        bits_left = extension_bit_length;
        while bits_left > 0 {
            let length = bits_left.min(8);
            let _ = payload.u(
                length,
                "reserved_payload_extension_data",
                &[],
                0,
                max_uint_bits(length),
            )?;
            bits_left -= length;
        }

        payload.fixed(1, "bit_equal_to_one", 1)?;
        while payload.byte_alignment() != 0 {
            payload.fixed(1, "bit_equal_to_zero", 0)?;
        }
    }

    Ok(())
}

fn sei_buffering_period(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Buffering Period");

    let seq_parameter_set_id = tr.ue("seq_parameter_set_id", &[], 0, 31)? as usize;
    let Some(sps) = st.sps[seq_parameter_set_id].as_deref().cloned() else {
        tr.lines
            .push(format!("SPS id {seq_parameter_set_id} not available."));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(seq_parameter_set_id);

    if sps.vui.nal_hrd_parameters_present_flag != 0 {
        for i in 0..=sps.vui.nal_hrd_parameters.cpb_cnt_minus1 as usize {
            let length = i32::from(
                sps.vui
                    .nal_hrd_parameters
                    .initial_cpb_removal_delay_length_minus1,
            ) + 1;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay[SchedSelIdx]",
                &subs(&[i as i32]),
                1,
                max_uint_bits(length),
            )?;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay_offset[SchedSelIdx]",
                &subs(&[i as i32]),
                0,
                max_uint_bits(length),
            )?;
        }
    }

    if sps.vui.vcl_hrd_parameters_present_flag != 0 {
        for i in 0..=sps.vui.vcl_hrd_parameters.cpb_cnt_minus1 as usize {
            let length = i32::from(
                sps.vui
                    .vcl_hrd_parameters
                    .initial_cpb_removal_delay_length_minus1,
            ) + 1;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay[SchedSelIdx]",
                &subs(&[i as i32]),
                1,
                max_uint_bits(length),
            )?;
            let _ = tr.u(
                length,
                "initial_cpb_removal_delay_offset[SchedSelIdx]",
                &subs(&[i as i32]),
                0,
                max_uint_bits(length),
            )?;
        }
    }

    Ok(())
}

fn sei_pic_timestamp(tr: &mut Tr, sps: &H264RawSps) -> Result<(), i32> {
    let _ct_type = tr.u(2, "ct_type", &[], 0, 2)?;
    let _nuit_field_based_flag = tr.flag("nuit_field_based_flag")?;
    let _counting_type = tr.u(5, "counting_type", &[], 0, 6)?;
    let full_timestamp_flag = tr.flag("full_timestamp_flag")?;
    let _discontinuity_flag = tr.flag("discontinuity_flag")?;
    let _cnt_dropped_flag = tr.flag("cnt_dropped_flag")?;
    let _n_frames = tr.ub(8, "n_frames", &[])?;
    if full_timestamp_flag != 0 {
        let _seconds_value = tr.u(6, "seconds_value", &[], 0, 59)?;
        let _minutes_value = tr.u(6, "minutes_value", &[], 0, 59)?;
        let _hours_value = tr.u(5, "hours_value", &[], 0, 23)?;
    } else {
        let seconds_flag = tr.flag("seconds_flag")?;
        if seconds_flag != 0 {
            let _seconds_value = tr.u(6, "seconds_value", &[], 0, 59)?;
            let minutes_flag = tr.flag("minutes_flag")?;
            if minutes_flag != 0 {
                let _minutes_value = tr.u(6, "minutes_value", &[], 0, 59)?;
                let hours_flag = tr.flag("hours_flag")?;
                if hours_flag != 0 {
                    let _hours_value = tr.u(5, "hours_value", &[], 0, 23)?;
                }
            }
        }
    }

    let time_offset_length = if sps.vui.nal_hrd_parameters_present_flag != 0 {
        sps.vui.nal_hrd_parameters.time_offset_length
    } else if sps.vui.vcl_hrd_parameters_present_flag != 0 {
        sps.vui.vcl_hrd_parameters.time_offset_length
    } else {
        24
    };

    if time_offset_length > 0 {
        let _time_offset = tr.i(
            i32::from(time_offset_length),
            "time_offset",
            &[],
            -(1i32 << (time_offset_length - 1)),
            (1i32 << (time_offset_length - 1)) - 1,
        )?;
    }

    Ok(())
}

fn sei_pic_timing(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Picture Timing");

    let sps = match st.active_sps.and_then(|i| st.sps[i].as_deref().cloned()) {
        Some(sps) => Some(sps),
        None => {
            // If there is exactly one possible SPS but it is not yet active
            // then just assume that it should be the active one.
            let mut k: Option<usize> = None;
            let mut unique = true;
            for (i, entry) in st.sps.iter().enumerate() {
                if entry.is_some() {
                    if k.is_some() {
                        unique = false;
                        break;
                    }
                    k = Some(i);
                }
            }
            if unique {
                k.and_then(|i| st.sps[i].as_deref().cloned())
            } else {
                None
            }
        }
    };
    let Some(sps) = sps else {
        tr.lines.push("No active SPS for pic_timing.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    };

    if sps.vui.nal_hrd_parameters_present_flag != 0 || sps.vui.vcl_hrd_parameters_present_flag != 0
    {
        let hrd: &H264RawHrd = if sps.vui.nal_hrd_parameters_present_flag != 0 {
            &sps.vui.nal_hrd_parameters
        } else {
            &sps.vui.vcl_hrd_parameters
        };
        let _cpb_removal_delay = tr.ub(
            i32::from(hrd.cpb_removal_delay_length_minus1) + 1,
            "cpb_removal_delay",
            &[],
        )?;
        let _dpb_output_delay = tr.ub(
            i32::from(hrd.dpb_output_delay_length_minus1) + 1,
            "dpb_output_delay",
            &[],
        )?;
    }

    if sps.vui.pic_struct_present_flag != 0 {
        const NUM_CLOCK_TS: [u8; 9] = [1, 1, 1, 2, 2, 3, 3, 2, 3];
        let pic_struct = tr.u(4, "pic_struct", &[], 0, 8)?;
        if pic_struct > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..NUM_CLOCK_TS[pic_struct as usize] as usize {
            let clock_timestamp_flag = tr.ub(1, "clock_timestamp_flag[i]", &subs(&[i as i32]))?;
            if clock_timestamp_flag != 0 {
                sei_pic_timestamp(tr, &sps)?;
            }
        }
    }

    Ok(())
}

fn sei_pan_scan_rect(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Pan-Scan Rectangle");
    let _pan_scan_rect_id = tr.ue("pan_scan_rect_id", &[], 0, u32::MAX - 1)?;
    let cancel_flag = tr.flag("pan_scan_rect_cancel_flag")?;
    if cancel_flag == 0 {
        let pan_scan_cnt_minus1 = tr.ue("pan_scan_cnt_minus1", &[], 0, 2)?;
        for i in 0..=pan_scan_cnt_minus1 as usize {
            let _ = tr.se(
                "pan_scan_rect_left_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_right_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_top_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            let _ = tr.se(
                "pan_scan_rect_bottom_offset[i]",
                &subs(&[i as i32]),
                i32::MIN + 1,
                i32::MAX,
            )?;
        }
        let _ = tr.ue("pan_scan_rect_repetition_period", &[], 0, 16384)?;
    }
    Ok(())
}

fn sei_recovery_point(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Recovery Point");
    let _recovery_frame_cnt = tr.ue("recovery_frame_cnt", &[], 0, 65535)?;
    let _exact_match_flag = tr.flag("exact_match_flag")?;
    let _broken_link_flag = tr.flag("broken_link_flag")?;
    let _changing_slice_group_idc = tr.u(2, "changing_slice_group_idc", &[], 0, 2)?;
    Ok(())
}

fn sei_film_grain_characteristics(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    tr.header("Film Grain Characteristics");

    // Film grain needs the active SPS (or the single available one).
    let sps = match st.active_sps.and_then(|i| st.sps[i].as_deref().cloned()) {
        Some(sps) => Some(sps),
        None => {
            let mut k: Option<usize> = None;
            let mut unique = true;
            for (i, entry) in st.sps.iter().enumerate() {
                if entry.is_some() {
                    if k.is_some() {
                        unique = false;
                        break;
                    }
                    k = Some(i);
                }
            }
            if unique {
                k.and_then(|i| st.sps[i].as_deref().cloned())
            } else {
                None
            }
        }
    };

    let cancel_flag = tr.flag("film_grain_characteristics_cancel_flag")?;
    if cancel_flag == 0 {
        let film_grain_model_id = tr.u(2, "film_grain_model_id", &[], 0, 1)?;
        let separate_colour_description_present_flag =
            tr.flag("separate_colour_description_present_flag")?;
        let (film_grain_bit_depth_luma_minus8, film_grain_bit_depth_chroma_minus8) =
            if separate_colour_description_present_flag != 0 {
                let luma = tr.ub(3, "film_grain_bit_depth_luma_minus8", &[])?;
                let chroma = tr.ub(3, "film_grain_bit_depth_chroma_minus8", &[])?;
                let _film_grain_full_range_flag = tr.flag("film_grain_full_range_flag")?;
                let _film_grain_colour_primaries = tr.ub(8, "film_grain_colour_primaries", &[])?;
                let _film_grain_transfer_characteristics =
                    tr.ub(8, "film_grain_transfer_characteristics", &[])?;
                let _film_grain_matrix_coefficients =
                    tr.ub(8, "film_grain_matrix_coefficients", &[])?;
                (luma, chroma)
            } else if let Some(sps) = &sps {
                (
                    u32::from(sps.bit_depth_luma_minus8),
                    u32::from(sps.bit_depth_chroma_minus8),
                )
            } else {
                tr.lines
                    .push("No active SPS for film_grain_characteristics.".to_owned());
                return Err(AVERROR_INVALIDDATA);
            };

        let film_grain_bit_depth = [
            film_grain_bit_depth_luma_minus8 + 8,
            film_grain_bit_depth_chroma_minus8 + 8,
            film_grain_bit_depth_chroma_minus8 + 8,
        ];

        let _blending_mode_id = tr.u(2, "blending_mode_id", &[], 0, 1)?;
        let _log2_scale_factor = tr.ub(4, "log2_scale_factor", &[])?;
        let mut comp_model_present_flag = [0u8; 3];
        for c in 0..3 {
            comp_model_present_flag[c] =
                tr.ub(1, "comp_model_present_flag[c]", &subs(&[c as i32]))? as u8;
        }
        for c in 0..3 {
            if comp_model_present_flag[c] != 0 {
                let num_intensity_intervals_minus1 =
                    tr.ub(8, "num_intensity_intervals_minus1[c]", &subs(&[c as i32]))?;
                let num_model_values_minus1 =
                    tr.ub(3, "num_model_values_minus1[c]", &subs(&[c as i32]))?;
                for i in 0..=num_intensity_intervals_minus1 {
                    let _ = tr.ub(
                        8,
                        "intensity_interval_lower_bound[c][i]",
                        &subs(&[c as i32, i as i32]),
                    )?;
                    let _ = tr.ub(
                        8,
                        "intensity_interval_upper_bound[c][i]",
                        &subs(&[c as i32, i as i32]),
                    )?;
                    for j in 0..=num_model_values_minus1 {
                        let depth = film_grain_bit_depth[c as usize];
                        let _ = tr.se(
                            "comp_model_value[c][i][j]",
                            &subs(&[c as i32, i as i32, j as i32]),
                            0i64.wrapping_sub(i64::from(film_grain_model_id) * (1 << (depth - 1)))
                                as i32,
                            ((1i64 << depth)
                                - 1
                                - i64::from(film_grain_model_id) * (1 << (depth - 1)))
                                as i32,
                        )?;
                    }
                }
            }
        }
        let _ = tr.ue(
            "film_grain_characteristics_repetition_period",
            &[],
            0,
            16384,
        )?;
    }
    Ok(())
}

fn sei_frame_packing_arrangement(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Frame Packing Arrangement");
    let _frame_packing_arrangement_id =
        tr.ue("frame_packing_arrangement_id", &[], 0, max_uint_bits(31))?;
    let cancel_flag = tr.flag("frame_packing_arrangement_cancel_flag")?;
    if cancel_flag == 0 {
        let _frame_packing_arrangement_type =
            tr.u(7, "frame_packing_arrangement_type", &[], 0, 7)?;
        let quincunx_sampling_flag = tr.flag("quincunx_sampling_flag")?;
        let _content_interpretation_type = tr.u(6, "content_interpretation_type", &[], 0, 2)?;
        let _spatial_flipping_flag = tr.flag("spatial_flipping_flag")?;
        let _frame0_flipped_flag = tr.flag("frame0_flipped_flag")?;
        let _field_views_flag = tr.flag("field_views_flag")?;
        let _current_frame_is_frame0_flag = tr.flag("current_frame_is_frame0_flag")?;
        let _frame0_self_contained_flag = tr.flag("frame0_self_contained_flag")?;
        let _frame1_self_contained_flag = tr.flag("frame1_self_contained_flag")?;
        if quincunx_sampling_flag == 0 && _frame_packing_arrangement_type != 5 {
            let _ = tr.ub(4, "frame0_grid_position_x", &[])?;
            let _ = tr.ub(4, "frame0_grid_position_y", &[])?;
            let _ = tr.ub(4, "frame1_grid_position_x", &[])?;
            let _ = tr.ub(4, "frame1_grid_position_y", &[])?;
        }
        tr.fixed(8, "frame_packing_arrangement_reserved_byte", 0)?;
        let _ = tr.ue("frame_packing_arrangement_repetition_period", &[], 0, 16384)?;
    }
    let _frame_packing_arrangement_extension_flag =
        tr.flag("frame_packing_arrangement_extension_flag")?;
    Ok(())
}

fn sei_display_orientation(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Display Orientation");
    let display_orientation_cancel_flag = tr.flag("display_orientation_cancel_flag")?;
    if display_orientation_cancel_flag == 0 {
        let _hor_flip = tr.flag("hor_flip")?;
        let _ver_flip = tr.flag("ver_flip")?;
        let _anticlockwise_rotation = tr.ub(16, "anticlockwise_rotation", &[])?;
        let _display_orientation_repetition_period =
            tr.ue("display_orientation_repetition_period", &[], 0, 16384)?;
        let _display_orientation_extension_flag = tr.flag("display_orientation_extension_flag")?;
    }
    Ok(())
}

fn sei_filler_payload(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("Filler Payload");
    for _ in 0..payload_size {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    Ok(())
}

fn sei_user_data_registered(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("User Data Registered ITU-T T.35");
    let itu_t_t35_country_code = tr.u(8, "itu_t_t35_country_code", &[], 0, 0xff)?;
    let i = if itu_t_t35_country_code != 0xff {
        1
    } else {
        let _itu_t_t35_country_code_extension_byte =
            tr.u(8, "itu_t_t35_country_code_extension_byte", &[], 0, 0xff)?;
        2
    };
    if payload_size < i {
        tr.lines
            .push("Invalid SEI user data registered payload.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    }
    let data_length = payload_size - i;
    for j in 0..data_length {
        let _ = tr.u(
            8,
            "itu_t_t35_payload_byte[]",
            &subs(&[(i + j) as i32]),
            0,
            0xff,
        )?;
    }
    Ok(())
}

fn sei_user_data_unregistered(tr: &mut Tr, payload_size: u32) -> Result<(), i32> {
    tr.header("User Data Unregistered");
    if payload_size < 16 {
        tr.lines
            .push("Invalid SEI user data unregistered payload.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    }
    let data_length = payload_size - 16;
    for i in 0..16 {
        let _ = tr.u(8, "uuid_iso_iec_11578[i]", &subs(&[i]), 0, 0xff)?;
    }
    for i in 0..data_length {
        let _ = tr.u(8, "user_data_payload_byte[i]", &subs(&[i as i32]), 0, 0xff)?;
    }
    Ok(())
}

fn sei_decoded_picture_hash(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Decoded Picture Hash");
    let hash_type = tr.u(8, "dph_sei_hash_type", &[], 0, 2)?;
    let single_component_flag = tr.flag("dph_sei_single_component_flag")?;
    let _reserved = tr.ub(7, "dph_sei_reserved_zero_7bits", &[])?;
    for c_idx in 0..(if single_component_flag != 0 { 1 } else { 3 }) {
        if hash_type == 0 {
            for i in 0..16 {
                let _ = tr.ub(
                    8,
                    "dph_sei_picture_md5[c_idx][i]",
                    &subs(&[c_idx as i32, i as i32]),
                )?;
            }
        } else if hash_type == 1 {
            let _ = tr.u(
                16,
                "dph_sei_picture_crc[c_idx]",
                &subs(&[c_idx as i32]),
                0,
                0xffff,
            )?;
        } else if hash_type == 2 {
            let _ = tr.u(
                32,
                "dph_sei_picture_checksum[c_idx]",
                &subs(&[c_idx as i32]),
                0,
                0xffff_ffff,
            )?;
        }
    }
    Ok(())
}

fn sei_mastering_display_colour_volume(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Mastering Display Colour Volume");
    for c in 0..3 {
        let _ = tr.ub(16, "display_primaries_x[c]", &subs(&[c as i32]))?;
        let _ = tr.ub(16, "display_primaries_y[c]", &subs(&[c as i32]))?;
    }
    let _white_point_x = tr.ub(16, "white_point_x", &[])?;
    let _white_point_y = tr.ub(16, "white_point_y", &[])?;
    let _max_display_mastering_luminance = tr.ub(32, "max_display_mastering_luminance", &[])?;
    let _min_display_mastering_luminance = tr.ub(32, "min_display_mastering_luminance", &[])?;
    Ok(())
}

fn sei_content_light_level_info(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Content Light Level Information");
    let _max_content_light_level = tr.ub(16, "max_content_light_level", &[])?;
    let _max_pic_average_light_level = tr.ub(16, "max_pic_average_light_level", &[])?;
    Ok(())
}

fn sei_alternative_transfer_characteristics(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Alternative Transfer Characteristics");
    let _preferred_transfer_characteristics =
        tr.ub(8, "preferred_transfer_characteristics", &[])?;
    Ok(())
}

fn sei_ambient_viewing_environment(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Ambient Viewing Environment");
    let _ambient_illuminance = tr.u(32, "ambient_illuminance", &[], 1, max_uint_bits(32))?;
    let _ambient_light_x = tr.u(16, "ambient_light_x", &[], 0, 50_000)?;
    let _ambient_light_y = tr.u(16, "ambient_light_y", &[], 0, 50_000)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// H.264 slice header
// ---------------------------------------------------------------------------

fn h264_ref_pic_list_modification(
    tr: &mut Tr,
    slice_type: u32,
    field_pic_flag: u8,
    sps: &H264RawSps,
) -> Result<(), i32> {
    if slice_type % 5 != 2 && slice_type % 5 != 4 {
        let flag = tr.flag("ref_pic_list_modification_flag_l0")?;
        if flag != 0 {
            for _ in 0..H264_MAX_RPLM_COUNT {
                let mopn = tr.ue("modification_of_pic_nums_idc", &[], 0, 3)?;
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    let _ = tr.ue(
                        "abs_diff_pic_num_minus1",
                        &[],
                        0,
                        (1 + u32::from(field_pic_flag))
                            * (1 << (sps.log2_max_frame_num_minus4 + 4)),
                    )?;
                } else if mopn == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }

    if slice_type % 5 == 1 {
        let flag = tr.flag("ref_pic_list_modification_flag_l1")?;
        if flag != 0 {
            for _ in 0..H264_MAX_RPLM_COUNT {
                let mopn = tr.ue("modification_of_pic_nums_idc", &[], 0, 3)?;
                if mopn == 3 {
                    break;
                }
                if mopn == 0 || mopn == 1 {
                    let _ = tr.ue(
                        "abs_diff_pic_num_minus1",
                        &[],
                        0,
                        (1 + u32::from(field_pic_flag))
                            * (1 << (sps.log2_max_frame_num_minus4 + 4)),
                    )?;
                } else if mopn == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn h264_pred_weight_table(
    tr: &mut Tr,
    hdr: &mut H264SliceHeader,
    sps: &H264RawSps,
) -> Result<(), i32> {
    let _luma_log2_weight_denom = tr.ue("luma_log2_weight_denom", &[], 0, 7)?;
    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;
    if chroma {
        let _chroma_log2_weight_denom = tr.ue("chroma_log2_weight_denom", &[], 0, 7)?;
    }

    for i in 0..=hdr.num_ref_idx_l0_active_minus1 as usize {
        let luma_weight_l0_flag = tr.ub(1, "luma_weight_l0_flag[i]", &subs(&[i as i32]))?;
        if luma_weight_l0_flag != 0 {
            let _ = tr.se("luma_weight_l0[i]", &subs(&[i as i32]), -128, 127)?;
            let _ = tr.se("luma_offset_l0[i]", &subs(&[i as i32]), -128, 127)?;
        }
        if chroma {
            let chroma_weight_l0_flag = tr.ub(1, "chroma_weight_l0_flag[i]", &subs(&[i as i32]))?;
            if chroma_weight_l0_flag != 0 {
                for j in 0..2 {
                    let _ = tr.se("chroma_weight_l0[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                    let _ = tr.se("chroma_offset_l0[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                }
            }
        }
    }

    if hdr.slice_type % 5 == 1 {
        for i in 0..=hdr.num_ref_idx_l1_active_minus1 as usize {
            let luma_weight_l1_flag = tr.ub(1, "luma_weight_l1_flag[i]", &subs(&[i as i32]))?;
            if luma_weight_l1_flag != 0 {
                let _ = tr.se("luma_weight_l1[i]", &subs(&[i as i32]), -128, 127)?;
                let _ = tr.se("luma_offset_l1[i]", &subs(&[i as i32]), -128, 127)?;
            }
            if chroma {
                let chroma_weight_l1_flag =
                    tr.ub(1, "chroma_weight_l1_flag[i]", &subs(&[i as i32]))?;
                if chroma_weight_l1_flag != 0 {
                    for j in 0..2 {
                        let _ =
                            tr.se("chroma_weight_l1[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                        let _ =
                            tr.se("chroma_offset_l1[i][j]", &subs(&[i as i32, j]), -128, 127)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn h264_dec_ref_pic_marking(tr: &mut Tr, sps: &H264RawSps, idr_pic_flag: bool) -> Result<(), i32> {
    if idr_pic_flag {
        let _no_output_of_prior_pics_flag = tr.flag("no_output_of_prior_pics_flag")?;
        let _long_term_reference_flag = tr.flag("long_term_reference_flag")?;
    } else {
        let adaptive = tr.flag("adaptive_ref_pic_marking_mode_flag")?;
        if adaptive != 0 {
            let mut broke = false;
            for _ in 0..H264_MAX_MMCO_COUNT {
                let mmco = tr.ue("memory_management_control_operation", &[], 0, 6)?;
                if mmco == 0 {
                    broke = true;
                    break;
                }
                if mmco == 1 || mmco == 3 {
                    let _ = tr.ue("difference_of_pic_nums_minus1", &[], 0, i32::MAX as u32)?;
                }
                if mmco == 2 {
                    let _ = tr.ue(
                        "long_term_pic_num",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 3 || mmco == 6 {
                    let _ = tr.ue(
                        "long_term_frame_idx",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames).wrapping_sub(1),
                    )?;
                }
                if mmco == 4 {
                    let _ = tr.ue(
                        "max_long_term_frame_idx_plus1",
                        &[],
                        0,
                        u32::from(sps.max_num_ref_frames),
                    )?;
                }
            }
            if !broke {
                tr.lines
                    .push("Too many memory management control operations.".to_owned());
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    Ok(())
}

fn h264_slice_header(tr: &mut Tr, st: &mut H264State) -> Result<(), i32> {
    let mut hdr = H264SliceHeader::default();

    tr.header("Slice Header");

    h264_nal_unit_header(
        tr,
        &mut hdr.nal_unit_header,
        (1 << crate::h264_cbs::H264_NAL_SLICE)
            | (1 << crate::h264_cbs::H264_NAL_IDR_SLICE)
            | (1 << crate::h264_cbs::H264_NAL_AUXILIARY_SLICE),
    )?;

    let idr_pic_flag =
        if hdr.nal_unit_header.nal_unit_type == crate::h264_cbs::H264_NAL_AUXILIARY_SLICE as u8 {
            if st.last_slice_nal_unit_type == 0 {
                tr.lines.push(
                "Auxiliary slice is not decodable without the main picture in the same access unit."
                    .to_owned(),
            );
                return Err(AVERROR_INVALIDDATA);
            }
            st.last_slice_nal_unit_type == crate::h264_cbs::H264_NAL_IDR_SLICE as u8
        } else {
            hdr.nal_unit_header.nal_unit_type == crate::h264_cbs::H264_NAL_IDR_SLICE as u8
        };

    hdr.first_mb_in_slice = tr.ue("first_mb_in_slice", &[], 0, H264_MAX_MB_PIC_SIZE - 1)?;
    hdr.slice_type = tr.ue("slice_type", &[], 0, 9)?;

    let slice_type_i = hdr.slice_type % 5 == 2;
    let slice_type_p = hdr.slice_type % 5 == 0;
    let slice_type_b = hdr.slice_type % 5 == 1;
    let slice_type_si = hdr.slice_type % 5 == 4;
    let slice_type_sp = hdr.slice_type % 5 == 3;

    if idr_pic_flag && !(slice_type_i || slice_type_si) {
        tr.lines.push(format!(
            "Invalid slice type {} for IDR picture.",
            hdr.slice_type
        ));
        return Err(AVERROR_INVALIDDATA);
    }

    hdr.pic_parameter_set_id = tr.ue("pic_parameter_set_id", &[], 0, 255)?;

    let Some(pps) = st.pps[hdr.pic_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "PPS id {} not available.",
            hdr.pic_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_pps = Some(hdr.pic_parameter_set_id as usize);

    let Some(sps) = st.sps[pps.seq_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "SPS id {} not available.",
            pps.seq_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(pps.seq_parameter_set_id as usize);

    if sps.separate_colour_plane_flag != 0 {
        let _colour_plane_id = tr.u(2, "colour_plane_id", &[], 0, 2)?;
    }

    hdr.frame_num = tr.ub(
        i32::from(sps.log2_max_frame_num_minus4) + 4,
        "frame_num",
        &[],
    )?;

    if sps.frame_mbs_only_flag == 0 {
        hdr.field_pic_flag = tr.flag("field_pic_flag")?;
        if hdr.field_pic_flag != 0 {
            hdr.bottom_field_flag = tr.flag("bottom_field_flag")?;
        }
    }

    if idr_pic_flag {
        let _idr_pic_id = tr.ue("idr_pic_id", &[], 0, 65535)?;
    }

    if sps.pic_order_cnt_type == 0 {
        let _pic_order_cnt_lsb = tr.ub(
            i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
            "pic_order_cnt_lsb",
            &[],
        )?;
        if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
            let _ = tr.se("delta_pic_order_cnt_bottom", &[], i32::MIN + 1, i32::MAX)?;
        }
    } else if sps.pic_order_cnt_type == 1 {
        if sps.delta_pic_order_always_zero_flag == 0 {
            let _ = tr.se(
                "delta_pic_order_cnt[0]",
                &subs(&[0]),
                i32::MIN + 1,
                i32::MAX,
            )?;
            if pps.bottom_field_pic_order_in_frame_present_flag != 0 && hdr.field_pic_flag == 0 {
                let _ = tr.se(
                    "delta_pic_order_cnt[1]",
                    &subs(&[1]),
                    i32::MIN + 1,
                    i32::MAX,
                )?;
            }
        }
    }

    let redundant_pic_cnt = if pps.redundant_pic_cnt_present_flag != 0 {
        tr.ue("redundant_pic_cnt", &[], 0, 127)?
    } else {
        0
    };

    if hdr.nal_unit_header.nal_unit_type != crate::h264_cbs::H264_NAL_AUXILIARY_SLICE as u8
        && redundant_pic_cnt == 0
    {
        st.last_slice_nal_unit_type = hdr.nal_unit_header.nal_unit_type;
    }

    if slice_type_b {
        let _direct_spatial_mv_pred_flag = tr.flag("direct_spatial_mv_pred_flag")?;
    }

    if slice_type_p || slice_type_sp || slice_type_b {
        let override_flag = tr.flag("num_ref_idx_active_override_flag")?;
        if override_flag != 0 {
            hdr.num_ref_idx_l0_active_minus1 = tr.ue("num_ref_idx_l0_active_minus1", &[], 0, 31)?;
            if slice_type_b {
                hdr.num_ref_idx_l1_active_minus1 =
                    tr.ue("num_ref_idx_l1_active_minus1", &[], 0, 31)?;
            }
        } else {
            hdr.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
            hdr.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
        }
    }

    if hdr.nal_unit_header.nal_unit_type == 20 || hdr.nal_unit_header.nal_unit_type == 21 {
        tr.lines.push("MVC / 3DAVC not supported.".to_owned());
        return Err(AVERROR_PATCHWELCOME);
    }
    h264_ref_pic_list_modification(tr, hdr.slice_type, hdr.field_pic_flag, &sps)?;

    if (pps.weighted_pred_flag != 0 && (slice_type_p || slice_type_sp))
        || (pps.weighted_bipred_idc == 1 && slice_type_b)
    {
        h264_pred_weight_table(tr, &mut hdr, &sps)?;
    }

    if hdr.nal_unit_header.nal_ref_idc != 0 {
        h264_dec_ref_pic_marking(tr, &sps, idr_pic_flag)?;
    }

    if pps.entropy_coding_mode_flag != 0 && !slice_type_i && !slice_type_si {
        let _cabac_init_idc = tr.ue("cabac_init_idc", &[], 0, 2)?;
    }

    let _slice_qp_delta = tr.se(
        "slice_qp_delta",
        &[],
        -51 - 6 * i32::from(sps.bit_depth_luma_minus8),
        51 + 6 * i32::from(sps.bit_depth_luma_minus8),
    )?;
    if slice_type_sp || slice_type_si {
        if slice_type_sp {
            let _sp_for_switch_flag = tr.flag("sp_for_switch_flag")?;
        }
        let _slice_qs_delta = tr.se("slice_qs_delta", &[], -51, 51)?;
    }

    if pps.deblocking_filter_control_present_flag != 0 {
        hdr.disable_deblocking_filter_idc = tr.ue("disable_deblocking_filter_idc", &[], 0, 2)?;
        if hdr.disable_deblocking_filter_idc != 1 {
            let _slice_alpha_c0_offset_div2 = tr.se("slice_alpha_c0_offset_div2", &[], -6, 6)?;
            let _slice_beta_offset_div2 = tr.se("slice_beta_offset_div2", &[], -6, 6)?;
        }
    }

    if pps.num_slice_groups_minus1 > 0
        && pps.slice_group_map_type >= 3
        && pps.slice_group_map_type <= 5
    {
        let pic_size = (u32::from(sps.pic_width_in_mbs_minus1) + 1)
            * (u32::from(sps.pic_height_in_map_units_minus1) + 1);
        let max = (pic_size + pps.slice_group_change_rate_minus1)
            / (pps.slice_group_change_rate_minus1 + 1);
        let bits = crate::av_ceil_log2((max + 1) as i32);
        let _slice_group_change_cycle = tr.u(bits, "slice_group_change_cycle", &[], 0, max)?;
    }

    if pps.entropy_coding_mode_flag != 0 {
        while tr.byte_alignment() != 0 {
            tr.fixed(1, "cabac_alignment_one_bit", 1)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// H.264 unit / fragment dispatch
// ---------------------------------------------------------------------------

impl H264State {
    /// `cbs_h264_read_nal_unit`: decompose one unit, returning the trace
    /// lines produced so far and the C return value.
    fn read_unit(
        &mut self,
        index: usize,
        unit: &crate::filter_units::NalUnit,
    ) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = match unit.type_ {
            crate::h264_cbs::H264_NAL_SPS => h264_sps(&mut tr, self),
            H264_NAL_SPS_EXT => h264_sps_extension(&mut tr),
            H264_NAL_PPS => h264_pps(&mut tr, self),
            crate::h264_cbs::H264_NAL_SLICE
            | crate::h264_cbs::H264_NAL_IDR_SLICE
            | crate::h264_cbs::H264_NAL_AUXILIARY_SLICE => {
                let r = h264_slice_header(&mut tr, self);
                if r.is_ok() && !tr.more_rbsp_data() {
                    Err(AVERROR_INVALIDDATA)
                } else {
                    r
                }
            }
            crate::h264_cbs::H264_NAL_AUD => h264_aud(&mut tr),
            crate::h264_cbs::H264_NAL_SEI => h264_sei(&mut tr, self),
            crate::h264_cbs::H264_NAL_FILLER_DATA => h264_filler(&mut tr),
            H264_NAL_END_SEQUENCE => h264_end_of_sequence(&mut tr),
            H264_NAL_END_STREAM => h264_end_of_stream(&mut tr),
            _ => {
                tr.lines.push(format!(
                    "Decomposition unimplemented for unit {index} (type {}).",
                    unit.type_
                ));
                Ok(())
            }
        };
        (result, tr.lines)
    }
}

// ---------------------------------------------------------------------------
// The bitstream filter
// ---------------------------------------------------------------------------

/// `av_strlcat` into the 256-byte `tmp` buffer of the C filter.
fn append_limited(dst: &mut String, src: &str) {
    let room = 255usize.saturating_sub(dst.len());
    if room == 0 {
        return;
    }
    let take = src.len().min(room);
    dst.push_str(&src[..take]);
}

/// `"Packet: %d bytes%s.\n"` with the flags/timestamps suffix of C.
fn packet_log_line(pkt: &AVPacket) -> String {
    let mut tmp = String::new();
    if pkt.flags & 1 != 0 {
        // AV_PKT_FLAG_KEY
        append_limited(&mut tmp, ", key frame");
    }
    if pkt.flags & 2 != 0 {
        // AV_PKT_FLAG_CORRUPT
        append_limited(&mut tmp, ", corrupt");
    }
    if pkt.pts != AV_NOPTS_VALUE {
        append_limited(&mut tmp, &format!(", pts {}", pkt.pts));
    } else {
        append_limited(&mut tmp, ", no pts");
    }
    if pkt.dts != AV_NOPTS_VALUE {
        append_limited(&mut tmp, &format!(", dts {}", pkt.dts));
    } else {
        append_limited(&mut tmp, ", no dts");
    }
    if pkt.duration > 0 {
        append_limited(&mut tmp, &format!(", duration {}", pkt.duration));
    }
    format!("Packet: {} bytes{}.", pkt.size(), tmp)
}

/// `trace_headers` bitstream filter (`libavcodec/bsf/trace_headers.c`).
#[derive(Clone, Debug, Default)]
pub struct TraceHeadersBsf {
    codec_id: i32,
    lines: Vec<String>,
    h264: H264State,
    h265: H265State,
    mpeg2: Mpeg2State,
    av1: crate::av1_trace::Av1TraceState,
}

impl TraceHeadersBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Collected log lines: no av_log prefix, no trailing newline.
    #[must_use]
    pub fn log_lines(&self) -> &[String] {
        &self.lines
    }

    /// Takes the collected log lines.
    pub fn take_log_lines(&mut self) -> Vec<String> {
        std::mem::take(&mut self.lines)
    }

    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content`.
    fn h264_read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        self.h264.sei_count = 0;
        if data.is_empty() {
            return Ok(());
        }
        let units = if header && data[0] != 0 {
            // AVCC header.
            self.h264.mp4 = true;
            let mut nal_length_size = 0usize;
            let units = split_avcc_extradata(data, &mut nal_length_size)?;
            self.h264.nal_length_size = nal_length_size;
            units
        } else {
            // Annex B, or later MP4 with already-known parameters.
            h2645_packet_split(data, self.h264.nal_length_size, self.h264.mp4)?
        };

        // ff_h2645_packet_split logs every parsed NAL header at debug level.
        for u in &units {
            self.lines.push(format!(
                "nal_unit_type: {}({}), nal_ref_idc: {}",
                u.type_,
                h264_nal_type_name(u.type_ as i32),
                u.ref_idc
            ));
        }

        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.h264.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                // cbs.c: "Failed to read unit %d (type %u): %s."
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` for HEVC (`header = 1`) / `ff_cbs_read_packet`.
    fn h265_read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let units = if header && data[0] != 0 {
            // HVCC header.
            crate::h265_cbs::split_hvcc_extradata(
                data,
                &mut self.h265.mp4,
                &mut self.h265.nal_length_size,
            )?
        } else {
            crate::h265_cbs::hevc_packet_split(data, self.h265.nal_length_size, self.h265.mp4)?
        };

        // ff_h2645_packet_split logs every parsed NAL header at debug level.
        for u in &units {
            self.lines.push(format!(
                "nal_unit_type: {}({}), nuh_layer_id: {}, temporal_id: {}",
                u.type_,
                hevc_nal_type_name(u.type_ as i32),
                u.layer_id,
                u.temporal_id_plus1 - 1
            ));
        }

        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.h265.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` for MPEG-2 (`header` is ignored by the splitter)
    /// / `ff_cbs_read_packet`.
    fn mpeg2_read_fragment(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let units = mpeg2_split_fragment(data)?;
        for (i, u) in units.iter().enumerate() {
            let (result, mut lines) = self.mpeg2.read_unit(i, u);
            self.lines.append(&mut lines);
            if let Err(err) = result {
                self.lines.push(format!(
                    "Failed to read unit {i} (type {}): {}.",
                    u.type_,
                    rustmpeg_util::error::av_err2str(err)
                ));
                return Err(err);
            }
        }
        Ok(())
    }

    /// `ff_cbs_read_extradata` (`header = 1`) / `ff_cbs_read_packet`.
    fn read_fragment(&mut self, data: &[u8], header: bool) -> Result<(), i32> {
        match self.codec_id {
            AV_CODEC_ID_H264 => self.h264_read_fragment(data, header),
            AV_CODEC_ID_HEVC => self.h265_read_fragment(data, header),
            AV_CODEC_ID_MPEG2VIDEO => self.mpeg2_read_fragment(data),
            AV_CODEC_ID_AV1 => self.av1.read_fragment(data, header, &mut self.lines),
            // VVC is accepted but its units are not traced (see the module
            // documentation).
            AV_CODEC_ID_VVC => Ok(()),
            _ => Err(averror(22)),
        }
    }
}

impl BitstreamFilter for TraceHeadersBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.codec_id = par.codec_id;
        match par.codec_id {
            AV_CODEC_ID_H264
            | AV_CODEC_ID_HEVC
            | AV_CODEC_ID_VVC
            | AV_CODEC_ID_MPEG2VIDEO
            | AV_CODEC_ID_AV1 => {}
            _ => return Err(averror(22)),
        }

        if !par.extradata.is_empty() {
            self.lines.push("Extradata".to_owned());
            self.read_fragment(&par.extradata, true)?;
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.lines.push(packet_log_line(packet));

        if crate::get_side_data(packet, crate::AV_PKT_DATA_NEW_EXTRADATA).is_some() {
            self.lines.push("Side data:".to_owned());
            let side = crate::get_side_data(packet, crate::AV_PKT_DATA_NEW_EXTRADATA)
                .unwrap_or_default()
                .to_vec();
            self.read_fragment(&side, true)?;
            self.lines.push("Payload:".to_owned());
        }

        self.read_fragment(packet.data(), false)?;

        // The C filter returns the packet reference unchanged.
        Ok(Some(packet.clone()))
    }

    fn name(&self) -> &'static str {
        "trace_headers"
    }
}

// HEVC (cbs_h265_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

const HEVC_NAL_VPS: u32 = 32;
const HEVC_NAL_SPS: u32 = 33;
const HEVC_NAL_PPS: u32 = 34;
const HEVC_NAL_AUD: u32 = 35;
const HEVC_NAL_FD_NUT: u32 = 38;

const HEVC_MAX_LAYERS: usize = 63;
const HEVC_MAX_SUB_LAYERS: usize = 7;
const HEVC_MAX_LAYER_SETS: usize = 1024;
const HEVC_MAX_DPB_SIZE: usize = 16;
const HEVC_MAX_REFS: usize = HEVC_MAX_DPB_SIZE;
const HEVC_MAX_SHORT_TERM_REF_PIC_SETS: usize = 64;
const HEVC_MAX_LONG_TERM_REF_PICS: usize = 32;
const HEVC_MAX_VPS_COUNT: usize = 16;
const HEVC_MAX_SPS_COUNT: usize = 16;

/// `hevc_nal_type_name` (`libavcodec/h2645_parse.c`).
fn hevc_nal_type_name(nal_type: i32) -> &'static str {
    const NAMES: [&str; 64] = [
        "TRAIL_N",
        "TRAIL_R",
        "TSA_N",
        "TSA_R",
        "STSA_N",
        "STSA_R",
        "RADL_N",
        "RADL_R",
        "RASL_N",
        "RASL_R",
        "RSV_VCL_N10",
        "RSV_VCL_R11",
        "RSV_VCL_N12",
        "RSV_VLC_R13",
        "RSV_VCL_N14",
        "RSV_VCL_R15",
        "BLA_W_LP",
        "BLA_W_RADL",
        "BLA_N_LP",
        "IDR_W_RADL",
        "IDR_N_LP",
        "CRA_NUT",
        "RSV_IRAP_VCL22",
        "RSV_IRAP_VCL23",
        "RSV_VCL24",
        "RSV_VCL25",
        "RSV_VCL26",
        "RSV_VCL27",
        "RSV_VCL28",
        "RSV_VCL29",
        "RSV_VCL30",
        "RSV_VCL31",
        "VPS",
        "SPS",
        "PPS",
        "AUD",
        "EOS_NUT",
        "EOB_NUT",
        "FD_NUT",
        "SEI_PREFIX",
        "SEI_SUFFIX",
        "RSV_NVCL41",
        "RSV_NVCL42",
        "RSV_NVCL43",
        "RSV_NVCL44",
        "RSV_NVCL45",
        "RSV_NVCL46",
        "RSV_NVCL47",
        "UNSPEC48",
        "UNSPEC49",
        "UNSPEC50",
        "UNSPEC51",
        "UNSPEC52",
        "UNSPEC53",
        "UNSPEC54",
        "UNSPEC55",
        "UNSPEC56",
        "UNSPEC57",
        "UNSPEC58",
        "UNSPEC59",
        "UNSPEC60",
        "UNSPEC61",
        "UNSPEC62",
        "UNSPEC63",
    ];
    NAMES[nal_type.clamp(0, 63) as usize]
}

fn h265_nal_unit_header(
    tr: &mut Tr,
    header: &mut crate::h265_cbs::H265RawNalUnitHeader,
    expected_nal_unit_type: i32,
) -> Result<(), i32> {
    tr.fixed(1, "forbidden_zero_bit", 0)?;
    if expected_nal_unit_type >= 0 {
        let v = expected_nal_unit_type as u32;
        header.nal_unit_type = tr.u(6, "nal_unit_type", &[], v, v)? as u8;
    } else {
        header.nal_unit_type = tr.ub(6, "nal_unit_type", &[])? as u8;
    }
    header.nuh_layer_id = tr.u(6, "nuh_layer_id", &[], 0, 62)? as u8;
    header.nuh_temporal_id_plus1 = tr.u(3, "nuh_temporal_id_plus1", &[], 1, 7)? as u8;
    Ok(())
}

fn h265_rbsp_trailing_bits(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "rbsp_stop_one_bit", 1)?;
    while tr.byte_alignment() != 0 {
        tr.fixed(1, "rbsp_alignment_zero_bit", 0)?;
    }
    Ok(())
}

/// `extension_data()`: the C read side counts the remaining bits, rewinds and
/// traces every bit as `extension_data`.
fn h265_extension_data(tr: &mut Tr) -> Result<(), i32> {
    let start = tr.gb.clone_ctx();
    let mut k = 0usize;
    while tr.more_rbsp_data() {
        tr.gb.skip_bits(1);
        k += 1;
    }
    tr.gb = start;
    for _ in 0..k {
        let _ = tr.ub(1, "extension_data", &[])?;
    }
    Ok(())
}

fn profile_compatible(p: &crate::h265_cbs::H265RawProfileTierLevel, x: usize) -> bool {
    p.general_profile_idc as usize == x || p.general_profile_compatibility_flag[x] != 0
}

fn sub_layer_profile_compatible(
    p: &crate::h265_cbs::H265RawProfileTierLevel,
    i: usize,
    x: usize,
) -> bool {
    p.sub_layer_profile_idc[i] as usize == x || p.sub_layer_profile_compatibility_flag[i][x] != 0
}

fn h265_profile_tier_level(
    tr: &mut Tr,
    p: &mut crate::h265_cbs::H265RawProfileTierLevel,
    profile_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if profile_present_flag {
        p.general_profile_space = tr.u(2, "general_profile_space", &[], 0, 0)? as u8;
        p.general_tier_flag = tr.flag("general_tier_flag")?;
        p.general_profile_idc = tr.ub(5, "general_profile_idc", &[])? as u8;

        for j in 0..32 {
            p.general_profile_compatibility_flag[j] = tr.ub(
                1,
                "general_profile_compatibility_flag[j]",
                &subs(&[j as i32]),
            )? as u8;
        }

        p.general_progressive_source_flag = tr.flag("general_progressive_source_flag")?;
        p.general_interlaced_source_flag = tr.flag("general_interlaced_source_flag")?;
        p.general_non_packed_constraint_flag = tr.flag("general_non_packed_constraint_flag")?;
        p.general_frame_only_constraint_flag = tr.flag("general_frame_only_constraint_flag")?;

        if profile_compatible(p, 4)
            || profile_compatible(p, 5)
            || profile_compatible(p, 6)
            || profile_compatible(p, 7)
            || profile_compatible(p, 8)
            || profile_compatible(p, 9)
            || profile_compatible(p, 10)
            || profile_compatible(p, 11)
        {
            p.general_max_12bit_constraint_flag = tr.flag("general_max_12bit_constraint_flag")?;
            p.general_max_10bit_constraint_flag = tr.flag("general_max_10bit_constraint_flag")?;
            p.general_max_8bit_constraint_flag = tr.flag("general_max_8bit_constraint_flag")?;
            p.general_max_422chroma_constraint_flag =
                tr.flag("general_max_422chroma_constraint_flag")?;
            p.general_max_420chroma_constraint_flag =
                tr.flag("general_max_420chroma_constraint_flag")?;
            p.general_max_monochrome_constraint_flag =
                tr.flag("general_max_monochrome_constraint_flag")?;
            p.general_intra_constraint_flag = tr.flag("general_intra_constraint_flag")?;
            p.general_one_picture_only_constraint_flag =
                tr.flag("general_one_picture_only_constraint_flag")?;
            p.general_lower_bit_rate_constraint_flag =
                tr.flag("general_lower_bit_rate_constraint_flag")?;

            if profile_compatible(p, 5)
                || profile_compatible(p, 9)
                || profile_compatible(p, 10)
                || profile_compatible(p, 11)
            {
                p.general_max_14bit_constraint_flag =
                    tr.flag("general_max_14bit_constraint_flag")?;
                tr.fixed(24, "general_reserved_zero_33bits", 0)?;
                tr.fixed(9, "general_reserved_zero_33bits", 0)?;
            } else {
                tr.fixed(24, "general_reserved_zero_34bits", 0)?;
                tr.fixed(10, "general_reserved_zero_34bits", 0)?;
            }
        } else if profile_compatible(p, 2) {
            tr.fixed(7, "general_reserved_zero_7bits", 0)?;
            p.general_one_picture_only_constraint_flag =
                tr.flag("general_one_picture_only_constraint_flag")?;
            tr.fixed(24, "general_reserved_zero_35bits", 0)?;
            tr.fixed(11, "general_reserved_zero_35bits", 0)?;
        } else {
            tr.fixed(24, "general_reserved_zero_43bits", 0)?;
            tr.fixed(19, "general_reserved_zero_43bits", 0)?;
        }

        if profile_compatible(p, 1)
            || profile_compatible(p, 2)
            || profile_compatible(p, 3)
            || profile_compatible(p, 4)
            || profile_compatible(p, 5)
            || profile_compatible(p, 9)
            || profile_compatible(p, 11)
        {
            p.general_inbld_flag = tr.flag("general_inbld_flag")?;
        } else {
            tr.fixed(1, "general_reserved_zero_bit", 0)?;
        }
    }

    p.general_level_idc = tr.ub(8, "general_level_idc", &[])? as u8;

    for i in 0..max_num_sub_layers_minus1 as usize {
        p.sub_layer_profile_present_flag[i] =
            tr.ub(1, "sub_layer_profile_present_flag[i]", &subs(&[i as i32]))? as u8;
        p.sub_layer_level_present_flag[i] =
            tr.ub(1, "sub_layer_level_present_flag[i]", &subs(&[i as i32]))? as u8;
    }

    if max_num_sub_layers_minus1 > 0 {
        for _ in max_num_sub_layers_minus1..8 {
            tr.fixed(2, "reserved_zero_2bits", 0)?;
        }
    }

    for i in 0..max_num_sub_layers_minus1 as usize {
        if p.sub_layer_profile_present_flag[i] != 0 {
            p.sub_layer_profile_space[i] =
                tr.u(2, "sub_layer_profile_space[i]", &subs(&[i as i32]), 0, 0)? as u8;
            p.sub_layer_tier_flag[i] =
                tr.ub(1, "sub_layer_tier_flag[i]", &subs(&[i as i32]))? as u8;
            p.sub_layer_profile_idc[i] =
                tr.ub(5, "sub_layer_profile_idc[i]", &subs(&[i as i32]))? as u8;

            for j in 0..32 {
                p.sub_layer_profile_compatibility_flag[i][j] = tr.ub(
                    1,
                    "sub_layer_profile_compatibility_flag[i][j]",
                    &subs(&[i as i32, j as i32]),
                )? as u8;
            }

            p.sub_layer_progressive_source_flag[i] = tr.ub(
                1,
                "sub_layer_progressive_source_flag[i]",
                &subs(&[i as i32]),
            )? as u8;
            p.sub_layer_interlaced_source_flag[i] =
                tr.ub(1, "sub_layer_interlaced_source_flag[i]", &subs(&[i as i32]))? as u8;
            p.sub_layer_non_packed_constraint_flag[i] = tr.ub(
                1,
                "sub_layer_non_packed_constraint_flag[i]",
                &subs(&[i as i32]),
            )? as u8;
            p.sub_layer_frame_only_constraint_flag[i] = tr.ub(
                1,
                "sub_layer_frame_only_constraint_flag[i]",
                &subs(&[i as i32]),
            )? as u8;

            if sub_layer_profile_compatible(p, i, 4)
                || sub_layer_profile_compatible(p, i, 5)
                || sub_layer_profile_compatible(p, i, 6)
                || sub_layer_profile_compatible(p, i, 7)
                || sub_layer_profile_compatible(p, i, 8)
                || sub_layer_profile_compatible(p, i, 9)
                || sub_layer_profile_compatible(p, i, 10)
                || sub_layer_profile_compatible(p, i, 11)
            {
                p.sub_layer_max_12bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_12bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_10bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_10bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_8bit_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_8bit_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_422chroma_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_422chroma_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_420chroma_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_420chroma_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_max_monochrome_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_max_monochrome_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_intra_constraint_flag[i] =
                    tr.ub(1, "sub_layer_intra_constraint_flag[i]", &subs(&[i as i32]))? as u8;
                p.sub_layer_one_picture_only_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_one_picture_only_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                p.sub_layer_lower_bit_rate_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_lower_bit_rate_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;

                if sub_layer_profile_compatible(p, i, 5)
                    || sub_layer_profile_compatible(p, i, 9)
                    || sub_layer_profile_compatible(p, i, 10)
                    || sub_layer_profile_compatible(p, i, 11)
                {
                    p.sub_layer_max_14bit_constraint_flag[i] = tr.ub(
                        1,
                        "sub_layer_max_14bit_constraint_flag[i]",
                        &subs(&[i as i32]),
                    )? as u8;
                    tr.fixed(24, "sub_layer_reserved_zero_33bits", 0)?;
                    tr.fixed(9, "sub_layer_reserved_zero_33bits", 0)?;
                } else {
                    tr.fixed(24, "sub_layer_reserved_zero_34bits", 0)?;
                    tr.fixed(10, "sub_layer_reserved_zero_34bits", 0)?;
                }
            } else if sub_layer_profile_compatible(p, i, 2) {
                tr.fixed(7, "sub_layer_reserved_zero_7bits", 0)?;
                p.sub_layer_one_picture_only_constraint_flag[i] = tr.ub(
                    1,
                    "sub_layer_one_picture_only_constraint_flag[i]",
                    &subs(&[i as i32]),
                )? as u8;
                tr.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                tr.fixed(11, "sub_layer_reserved_zero_43bits", 0)?;
            } else {
                tr.fixed(24, "sub_layer_reserved_zero_43bits", 0)?;
                tr.fixed(19, "sub_layer_reserved_zero_43bits", 0)?;
            }

            if sub_layer_profile_compatible(p, i, 1)
                || sub_layer_profile_compatible(p, i, 2)
                || sub_layer_profile_compatible(p, i, 3)
                || sub_layer_profile_compatible(p, i, 4)
                || sub_layer_profile_compatible(p, i, 5)
                || sub_layer_profile_compatible(p, i, 9)
                || sub_layer_profile_compatible(p, i, 11)
            {
                p.sub_layer_inbld_flag[i] =
                    tr.ub(1, "sub_layer_inbld_flag[i]", &subs(&[i as i32]))? as u8;
            } else {
                tr.fixed(1, "sub_layer_reserved_zero_bit", 0)?;
            }
        }
        if p.sub_layer_level_present_flag[i] != 0 {
            p.sub_layer_level_idc[i] =
                tr.ub(8, "sub_layer_level_idc[i]", &subs(&[i as i32]))? as u8;
        }
    }

    Ok(())
}

fn h265_sub_layer_hrd_parameters(
    tr: &mut Tr,
    hrd: &mut crate::h265_cbs::H265RawHrdParameters,
    nal: bool,
    sub_layer_id: usize,
) -> Result<(), i32> {
    let cpb_cnt_minus1 = hrd.cpb_cnt_minus1[sub_layer_id];
    for i in 0..=cpb_cnt_minus1 as usize {
        let _ = tr.ue(
            "bit_rate_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        let _ = tr.ue(
            "cpb_size_value_minus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
        if hrd.sub_pic_hrd_params_present_flag != 0 {
            let _ = tr.ue(
                "cpb_size_du_value_minus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
            let _ = tr.ue(
                "bit_rate_du_value_minus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
        }
        let cbr = tr.ub(1, "cbr_flag[i]", &subs(&[i as i32]))? as u8;
        if nal {
            hrd.nal_sub_layer_hrd_parameters[sub_layer_id].cbr_flag[i] = cbr;
        } else {
            hrd.vcl_sub_layer_hrd_parameters[sub_layer_id].cbr_flag[i] = cbr;
        }
    }
    Ok(())
}

fn h265_hrd_parameters(
    tr: &mut Tr,
    hrd: &mut crate::h265_cbs::H265RawHrdParameters,
    common_inf_present_flag: bool,
    max_num_sub_layers_minus1: u8,
) -> Result<(), i32> {
    if common_inf_present_flag {
        hrd.nal_hrd_parameters_present_flag = tr.flag("nal_hrd_parameters_present_flag")?;
        hrd.vcl_hrd_parameters_present_flag = tr.flag("vcl_hrd_parameters_present_flag")?;

        if hrd.nal_hrd_parameters_present_flag != 0 || hrd.vcl_hrd_parameters_present_flag != 0 {
            hrd.sub_pic_hrd_params_present_flag = tr.flag("sub_pic_hrd_params_present_flag")?;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.tick_divisor_minus2 = tr.ub(8, "tick_divisor_minus2", &[])? as u8;
                hrd.du_cpb_removal_delay_increment_length_minus1 =
                    tr.ub(5, "du_cpb_removal_delay_increment_length_minus1", &[])? as u8;
                hrd.sub_pic_cpb_params_in_pic_timing_sei_flag =
                    tr.flag("sub_pic_cpb_params_in_pic_timing_sei_flag")?;
                hrd.dpb_output_delay_du_length_minus1 =
                    tr.ub(5, "dpb_output_delay_du_length_minus1", &[])? as u8;
            }

            hrd.bit_rate_scale = tr.ub(4, "bit_rate_scale", &[])? as u8;
            hrd.cpb_size_scale = tr.ub(4, "cpb_size_scale", &[])? as u8;
            if hrd.sub_pic_hrd_params_present_flag != 0 {
                hrd.cpb_size_du_scale = tr.ub(4, "cpb_size_du_scale", &[])? as u8;
            }

            hrd.initial_cpb_removal_delay_length_minus1 =
                tr.ub(5, "initial_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.au_cpb_removal_delay_length_minus1 =
                tr.ub(5, "au_cpb_removal_delay_length_minus1", &[])? as u8;
            hrd.dpb_output_delay_length_minus1 =
                tr.ub(5, "dpb_output_delay_length_minus1", &[])? as u8;
        }
    }

    for i in 0..=max_num_sub_layers_minus1 as usize {
        hrd.fixed_pic_rate_general_flag[i] =
            tr.ub(1, "fixed_pic_rate_general_flag[i]", &subs(&[i as i32]))? as u8;

        if hrd.fixed_pic_rate_general_flag[i] == 0 {
            hrd.fixed_pic_rate_within_cvs_flag[i] =
                tr.ub(1, "fixed_pic_rate_within_cvs_flag[i]", &subs(&[i as i32]))? as u8;
        } else {
            hrd.fixed_pic_rate_within_cvs_flag[i] = 1;
        }

        if hrd.fixed_pic_rate_within_cvs_flag[i] != 0 {
            hrd.elemental_duration_in_tc_minus1[i] = tr.ue(
                "elemental_duration_in_tc_minus1[i]",
                &subs(&[i as i32]),
                0,
                2047,
            )? as u16;
            hrd.low_delay_hrd_flag[i] = 0;
        } else {
            hrd.low_delay_hrd_flag[i] =
                tr.ub(1, "low_delay_hrd_flag[i]", &subs(&[i as i32]))? as u8;
        }

        if hrd.low_delay_hrd_flag[i] == 0 {
            hrd.cpb_cnt_minus1[i] = tr.ue("cpb_cnt_minus1[i]", &subs(&[i as i32]), 0, 31)? as u8;
        } else {
            hrd.cpb_cnt_minus1[i] = 0;
        }

        if hrd.nal_hrd_parameters_present_flag != 0 {
            h265_sub_layer_hrd_parameters(tr, hrd, false, i)?;
        }
        if hrd.vcl_hrd_parameters_present_flag != 0 {
            h265_sub_layer_hrd_parameters(tr, hrd, true, i)?;
        }
    }

    Ok(())
}

fn h265_vui_parameters(
    tr: &mut Tr,
    vui: &mut crate::h265_cbs::H265RawVui,
    sps_max_sub_layers_minus1: u8,
) -> Result<(), i32> {
    vui.aspect_ratio_info_present_flag = tr.flag("aspect_ratio_info_present_flag")?;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = tr.ub(8, "aspect_ratio_idc", &[])? as u8;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = tr.ub(16, "sar_width", &[])? as u16;
            vui.sar_height = tr.ub(16, "sar_height", &[])? as u16;
        }
    }

    vui.overscan_info_present_flag = tr.flag("overscan_info_present_flag")?;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = tr.flag("overscan_appropriate_flag")?;
    }

    vui.video_signal_type_present_flag = tr.flag("video_signal_type_present_flag")?;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = tr.ub(3, "video_format", &[])? as u8;
        vui.video_full_range_flag = tr.flag("video_full_range_flag")?;
        vui.colour_description_present_flag = tr.flag("colour_description_present_flag")?;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = tr.ub(8, "colour_primaries", &[])? as u8;
            vui.transfer_characteristics = tr.ub(8, "transfer_characteristics", &[])? as u8;
            vui.matrix_coefficients = tr.ub(8, "matrix_coefficients", &[])? as u8;
        }
    }

    vui.chroma_loc_info_present_flag = tr.flag("chroma_loc_info_present_flag")?;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field =
            tr.ue("chroma_sample_loc_type_top_field", &[], 0, 5)? as u8;
        vui.chroma_sample_loc_type_bottom_field =
            tr.ue("chroma_sample_loc_type_bottom_field", &[], 0, 5)? as u8;
    }

    vui.neutral_chroma_indication_flag = tr.flag("neutral_chroma_indication_flag")?;
    vui.field_seq_flag = tr.flag("field_seq_flag")?;
    vui.frame_field_info_present_flag = tr.flag("frame_field_info_present_flag")?;

    vui.default_display_window_flag = tr.flag("default_display_window_flag")?;
    if vui.default_display_window_flag != 0 {
        let _ = tr.ue("def_disp_win_left_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_right_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_top_offset", &[], 0, 16384)?;
        let _ = tr.ue("def_disp_win_bottom_offset", &[], 0, 16384)?;
    }

    vui.vui_timing_info_present_flag = tr.flag("vui_timing_info_present_flag")?;
    if vui.vui_timing_info_present_flag != 0 {
        let _ = tr.u(32, "vui_num_units_in_tick", &[], 1, u32::MAX)?;
        let _ = tr.u(32, "vui_time_scale", &[], 1, u32::MAX)?;
        vui.vui_poc_proportional_to_timing_flag = tr.flag("vui_poc_proportional_to_timing_flag")?;
        if vui.vui_poc_proportional_to_timing_flag != 0 {
            let _ = tr.ue("vui_num_ticks_poc_diff_one_minus1", &[], 0, u32::MAX - 1)?;
        }

        vui.vui_hrd_parameters_present_flag = tr.flag("vui_hrd_parameters_present_flag")?;
        if vui.vui_hrd_parameters_present_flag != 0 {
            h265_hrd_parameters(tr, &mut vui.hrd_parameters, true, sps_max_sub_layers_minus1)?;
        }
    }

    vui.bitstream_restriction_flag = tr.flag("bitstream_restriction_flag")?;
    if vui.bitstream_restriction_flag != 0 {
        vui.tiles_fixed_structure_flag = tr.flag("tiles_fixed_structure_flag")?;
        vui.motion_vectors_over_pic_boundaries_flag =
            tr.flag("motion_vectors_over_pic_boundaries_flag")?;
        vui.restricted_ref_pic_lists_flag = tr.flag("restricted_ref_pic_lists_flag")?;
        let _ = tr.ue("min_spatial_segmentation_idc", &[], 0, 4095)?;
        let _ = tr.ue("max_bytes_per_pic_denom", &[], 0, 16)?;
        let _ = tr.ue("max_bits_per_min_cu_denom", &[], 0, 16)?;
        let _ = tr.ue("log2_max_mv_length_horizontal", &[], 0, 16)?;
        let _ = tr.ue("log2_max_mv_length_vertical", &[], 0, 16)?;
    }

    Ok(())
}

/// Delta-step form of one short-term reference picture set
/// (mirrors `H265RawSTRefPicSet`, as reconstructed by `st_ref_pic_set()`).
#[derive(Clone, Debug, Default)]
struct StRps {
    num_negative_pics: u8,
    num_positive_pics: u8,
    delta_poc_s0_minus1: [u16; HEVC_MAX_REFS],
    delta_poc_s1_minus1: [u16; HEVC_MAX_REFS],
    used_by_curr_pic_s0_flag: [u8; HEVC_MAX_REFS],
    used_by_curr_pic_s1_flag: [u8; HEVC_MAX_REFS],
}

fn h265_st_ref_pic_set(
    tr: &mut Tr,
    sets: &mut [StRps],
    st_rps_idx: usize,
    num_short_term_ref_pic_sets: usize,
) -> Result<(), i32> {
    let mut cur = StRps::default();

    let inter_ref_pic_set_prediction_flag = if st_rps_idx != 0 {
        tr.flag("inter_ref_pic_set_prediction_flag")?
    } else {
        0
    };

    if inter_ref_pic_set_prediction_flag != 0 {
        let delta_idx_minus1 = if st_rps_idx == num_short_term_ref_pic_sets {
            tr.ue("delta_idx_minus1", &[], 0, (st_rps_idx - 1) as u32)?
        } else {
            0
        };

        let ref_rps_idx = st_rps_idx - (delta_idx_minus1 as usize + 1);
        let ref_set = sets[ref_rps_idx].clone();
        let num_delta_pocs =
            ref_set.num_negative_pics as usize + ref_set.num_positive_pics as usize;

        let delta_rps_sign = tr.flag("delta_rps_sign")?;
        let abs_delta_rps_minus1 = tr.ue("abs_delta_rps_minus1", &[], 0, i16::MAX as u32)?;
        let delta_rps = (1 - 2 * i32::from(delta_rps_sign)) * (abs_delta_rps_minus1 as i32 + 1);

        let mut used_by_curr_pic_flag = [0u8; 64];
        let mut use_delta_flag = [0u8; 64];
        let mut num_ref_pics = 0;
        for j in 0..=num_delta_pocs {
            used_by_curr_pic_flag[j] =
                tr.ub(1, "used_by_curr_pic_flag[j]", &subs(&[j as i32]))? as u8;
            if used_by_curr_pic_flag[j] == 0 {
                use_delta_flag[j] = tr.ub(1, "use_delta_flag[j]", &subs(&[j as i32]))? as u8;
            } else {
                use_delta_flag[j] = 1;
            }
            if use_delta_flag[j] != 0 {
                num_ref_pics += 1;
            }
        }
        if num_ref_pics >= HEVC_MAX_DPB_SIZE {
            tr.lines.push(format!(
                "Invalid stream: short-term ref pic set {st_rps_idx} contains too many pictures."
            ));
            return Err(AVERROR_INVALIDDATA);
        }

        let mut ref_delta_poc_s0 = [0i32; HEVC_MAX_REFS];
        let mut ref_delta_poc_s1 = [0i32; HEVC_MAX_REFS];
        let mut d_poc = 0i32;
        for i in 0..ref_set.num_negative_pics as usize {
            d_poc -= i32::from(ref_set.delta_poc_s0_minus1[i]) + 1;
            ref_delta_poc_s0[i] = d_poc;
        }
        d_poc = 0;
        for i in 0..ref_set.num_positive_pics as usize {
            d_poc += i32::from(ref_set.delta_poc_s1_minus1[i]) + 1;
            ref_delta_poc_s1[i] = d_poc;
        }

        let mut delta_poc_s0 = [0i32; 64];
        let mut delta_poc_s1 = [0i32; 64];
        let mut used_by_curr_pic_s0 = [0u8; 64];
        let mut used_by_curr_pic_s1 = [0u8; 64];

        let mut i = 0usize;
        for j in (0..ref_set.num_positive_pics as usize).rev() {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s0[i] = d_poc;
                used_by_curr_pic_s0[i] = used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                i += 1;
            }
        }
        if delta_rps < 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s0[i] = delta_rps;
            used_by_curr_pic_s0[i] = used_by_curr_pic_flag[num_delta_pocs];
            i += 1;
        }
        for j in 0..ref_set.num_negative_pics as usize {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc < 0 && use_delta_flag[j] != 0 {
                delta_poc_s0[i] = d_poc;
                used_by_curr_pic_s0[i] = used_by_curr_pic_flag[j];
                i += 1;
            }
        }

        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_negative_pics = i as u8;
        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] =
                (-(delta_poc_s0[i] - (if i == 0 { 0 } else { delta_poc_s0[i - 1] })) - 1) as u16;
            cur.used_by_curr_pic_s0_flag[i] = used_by_curr_pic_s0[i];
        }

        i = 0;
        for j in (0..ref_set.num_negative_pics as usize).rev() {
            d_poc = ref_delta_poc_s0[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[j] != 0 {
                delta_poc_s1[i] = d_poc;
                used_by_curr_pic_s1[i] = used_by_curr_pic_flag[j];
                i += 1;
            }
        }
        if delta_rps > 0 && use_delta_flag[num_delta_pocs] != 0 {
            delta_poc_s1[i] = delta_rps;
            used_by_curr_pic_s1[i] = used_by_curr_pic_flag[num_delta_pocs];
            i += 1;
        }
        for j in 0..ref_set.num_positive_pics as usize {
            d_poc = ref_delta_poc_s1[j] + delta_rps;
            if d_poc > 0 && use_delta_flag[ref_set.num_negative_pics as usize + j] != 0 {
                delta_poc_s1[i] = d_poc;
                used_by_curr_pic_s1[i] = used_by_curr_pic_flag[ref_set.num_negative_pics as usize + j];
                i += 1;
            }
        }

        if i > HEVC_MAX_REFS {
            return Err(AVERROR_INVALIDDATA);
        }
        cur.num_positive_pics = i as u8;
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] =
                (delta_poc_s1[i] - (if i == 0 { 0 } else { delta_poc_s1[i - 1] }) - 1) as u16;
            cur.used_by_curr_pic_s1_flag[i] = used_by_curr_pic_s1[i];
        }
    } else {
        cur.num_negative_pics = tr.ue("num_negative_pics", &[], 0, 15)? as u8;
        cur.num_positive_pics = tr.ue(
            "num_positive_pics",
            &[],
            0,
            15 - u32::from(cur.num_negative_pics),
        )? as u8;

        for i in 0..cur.num_negative_pics as usize {
            cur.delta_poc_s0_minus1[i] = tr.ue(
                "delta_poc_s0_minus1[i]",
                &subs(&[i as i32]),
                0,
                i16::MAX as u32,
            )? as u16;
            cur.used_by_curr_pic_s0_flag[i] =
                tr.ub(1, "used_by_curr_pic_s0_flag[i]", &subs(&[i as i32]))? as u8;
        }
        for i in 0..cur.num_positive_pics as usize {
            cur.delta_poc_s1_minus1[i] = tr.ue(
                "delta_poc_s1_minus1[i]",
                &subs(&[i as i32]),
                0,
                i16::MAX as u32,
            )? as u16;
            cur.used_by_curr_pic_s1_flag[i] =
                tr.ub(1, "used_by_curr_pic_s1_flag[i]", &subs(&[i as i32]))? as u8;
        }
    }

    sets[st_rps_idx] = cur;
    Ok(())
}

fn h265_scaling_list_data(tr: &mut Tr) -> Result<(), i32> {
    for size_id in 0..4i32 {
        let mut matrix_id = 0i32;
        while matrix_id < 6 {
            let pred_mode = tr.ub(
                1,
                "scaling_list_pred_mode_flag[sizeId][matrixId]",
                &subs(&[size_id, matrix_id]),
            )?;
            if pred_mode == 0 {
                let _ = tr.ue(
                    "scaling_list_pred_matrix_id_delta[sizeId][matrixId]",
                    &subs(&[size_id, matrix_id]),
                    0,
                    if size_id == 3 {
                        (matrix_id / 3) as u32
                    } else {
                        matrix_id as u32
                    },
                )?;
            } else {
                let n = 64.min(1i32 << (4 + (size_id << 1)));
                if size_id > 1 {
                    let _ = tr.se(
                        "scaling_list_dc_coef_minus8[sizeId-2][matrixId]",
                        &subs(&[size_id - 2, matrix_id]),
                        -7,
                        247,
                    )?;
                }
                for i in 0..n {
                    let _ = tr.se(
                        "scaling_list_delta_coeff[sizeId][matrixId][i]",
                        &subs(&[size_id, matrix_id, i]),
                        -128,
                        127,
                    )?;
                }
            }
            matrix_id += if size_id == 3 { 3 } else { 1 };
        }
    }
    Ok(())
}

fn h265_sps_range_extension(tr: &mut Tr) -> Result<(), i32> {
    let _ = tr.flag("transform_skip_rotation_enabled_flag")?;
    let _ = tr.flag("transform_skip_context_enabled_flag")?;
    let _ = tr.flag("implicit_rdpcm_enabled_flag")?;
    let _ = tr.flag("explicit_rdpcm_enabled_flag")?;
    let _ = tr.flag("extended_precision_processing_flag")?;
    let _ = tr.flag("intra_smoothing_disabled_flag")?;
    let _ = tr.flag("high_precision_offsets_enabled_flag")?;
    let _ = tr.flag("persistent_rice_adaptation_enabled_flag")?;
    let _ = tr.flag("cabac_bypass_alignment_enabled_flag")?;
    Ok(())
}

fn h265_sps_scc_extension(
    tr: &mut Tr,
    chroma_format_idc: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
) -> Result<u8, i32> {
    let _ = tr.flag("sps_curr_pic_ref_enabled_flag")?;

    let palette_mode_enabled_flag = tr.flag("palette_mode_enabled_flag")?;
    if palette_mode_enabled_flag != 0 {
        let _ = tr.ue("palette_max_size", &[], 0, 64)?;
        let _ = tr.ue("delta_palette_max_predictor_size", &[], 0, 128)?;

        let sps_palette_predictor_initializer_present_flag =
            tr.flag("sps_palette_predictor_initializer_present_flag")?;
        if sps_palette_predictor_initializer_present_flag != 0 {
            let sps_num_palette_predictor_initializer_minus1 =
                tr.ue("sps_num_palette_predictor_initializer_minus1", &[], 0, 127)?;
            for comp in 0..(if chroma_format_idc != 0 { 3 } else { 1 }) {
                let bit_depth = if comp == 0 {
                    i32::from(bit_depth_luma_minus8) + 8
                } else {
                    i32::from(bit_depth_chroma_minus8) + 8
                };
                for i in 0..=sps_num_palette_predictor_initializer_minus1 {
                    let _ = tr.ub(
                        bit_depth,
                        "sps_palette_predictor_initializers[comp][i]",
                        &subs(&[comp, i as i32]),
                    )?;
                }
            }
        }
    }

    let motion_vector_resolution_control_idc =
        tr.u(2, "motion_vector_resolution_control_idc", &[], 0, 2)? as u8;
    let _ = tr.flag("intra_boundary_filtering_disable_flag")?;
    Ok(motion_vector_resolution_control_idc)
}

fn h265_sps_multilayer_extension(tr: &mut Tr) -> Result<(), i32> {
    let _ = tr.flag("inter_view_mv_vert_constraint_flag")?;
    Ok(())
}

fn h265_sps(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut s = crate::h265_cbs::H265RawSps::default();

    tr.header("Sequence Parameter Set");

    h265_nal_unit_header(tr, &mut s.nal_unit_header, HEVC_NAL_SPS as i32)?;

    s.sps_video_parameter_set_id = tr.ub(4, "sps_video_parameter_set_id", &[])? as u8;
    let Some(vps) = st.vps[s.sps_video_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "VPS id {} not available.",
            s.sps_video_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_vps = Some(s.sps_video_parameter_set_id as usize);

    if s.nal_unit_header.nuh_layer_id == 0 {
        s.sps_max_sub_layers_minus1 = tr.u(
            3,
            "sps_max_sub_layers_minus1",
            &[],
            0,
            u32::from(vps.vps_max_sub_layers_minus1),
        )? as u8;
    } else {
        s.sps_ext_or_max_sub_layers_minus1 = tr.u(
            3,
            "sps_ext_or_max_sub_layers_minus1",
            &[],
            0,
            HEVC_MAX_SUB_LAYERS as u32,
        )? as u8;
        s.sps_max_sub_layers_minus1 =
            if s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS {
                vps.vps_max_sub_layers_minus1
            } else {
                s.sps_ext_or_max_sub_layers_minus1
            };
    }
    let multi_layer_ext_sps_flag = s.nal_unit_header.nuh_layer_id != 0
        && s.sps_ext_or_max_sub_layers_minus1 as usize == HEVC_MAX_SUB_LAYERS;
    if !multi_layer_ext_sps_flag {
        s.sps_temporal_id_nesting_flag = tr.flag("sps_temporal_id_nesting_flag")?;

        if vps.vps_temporal_id_nesting_flag != 0 && s.sps_temporal_id_nesting_flag == 0 {
            tr.lines.push(
                "Invalid stream: sps_temporal_id_nesting_flag must be 1 if vps_temporal_id_nesting_flag is 1."
                    .to_owned(),
            );
            return Err(AVERROR_INVALIDDATA);
        }
        if s.sps_max_sub_layers_minus1 == 0 && s.sps_temporal_id_nesting_flag != 1 {
            tr.lines.push(
                "Invalid stream: sps_temporal_id_nesting_flag must be 1 if sps_max_sub_layers_minus1 is 0."
                    .to_owned(),
            );
            return Err(AVERROR_INVALIDDATA);
        }

        h265_profile_tier_level(
            tr,
            &mut s.profile_tier_level,
            true,
            s.sps_max_sub_layers_minus1,
        )?;
    }

    s.sps_seq_parameter_set_id = tr.ue("sps_seq_parameter_set_id", &[], 0, 15)? as u8;

    if multi_layer_ext_sps_flag {
        s.update_rep_format_flag = tr.flag("update_rep_format_flag")?;
        if s.update_rep_format_flag != 0 {
            s.sps_rep_format_idx = tr.ub(8, "sps_rep_format_idx", &[])? as u8;
        }
    } else {
        s.chroma_format_idc = tr.ue("chroma_format_idc", &[], 0, 3)? as u8;
        if s.chroma_format_idc == 3 {
            s.separate_colour_plane_flag = tr.flag("separate_colour_plane_flag")?;
        }

        s.pic_width_in_luma_samples =
            tr.ue("pic_width_in_luma_samples", &[], 1, HEVC_MAX_WIDTH)? as u16;
        s.pic_height_in_luma_samples =
            tr.ue("pic_height_in_luma_samples", &[], 1, HEVC_MAX_HEIGHT)? as u16;

        s.conformance_window_flag = tr.flag("conformance_window_flag")?;
        if s.conformance_window_flag != 0 {
            let width = u32::from(s.pic_width_in_luma_samples);
            let height = u32::from(s.pic_height_in_luma_samples);
            s.conf_win_left_offset = tr.ue("conf_win_left_offset", &[], 0, width)? as u16;
            s.conf_win_right_offset = tr.ue("conf_win_right_offset", &[], 0, width)? as u16;
            s.conf_win_top_offset = tr.ue("conf_win_top_offset", &[], 0, height)? as u16;
            s.conf_win_bottom_offset = tr.ue("conf_win_bottom_offset", &[], 0, height)? as u16;
        }

        s.bit_depth_luma_minus8 = tr.ue("bit_depth_luma_minus8", &[], 0, 8)? as u8;
        s.bit_depth_chroma_minus8 = tr.ue("bit_depth_chroma_minus8", &[], 0, 8)? as u8;
    }

    s.log2_max_pic_order_cnt_lsb_minus4 =
        tr.ue("log2_max_pic_order_cnt_lsb_minus4", &[], 0, 12)? as u8;

    if !multi_layer_ext_sps_flag {
        s.sps_sub_layer_ordering_info_present_flag =
            tr.flag("sps_sub_layer_ordering_info_present_flag")?;
        let start = if s.sps_sub_layer_ordering_info_present_flag != 0 {
            0
        } else {
            s.sps_max_sub_layers_minus1 as usize
        };
        for i in start..=s.sps_max_sub_layers_minus1 as usize {
            s.sps_max_dec_pic_buffering_minus1[i] = tr.ue(
                "sps_max_dec_pic_buffering_minus1[i]",
                &subs(&[i as i32]),
                0,
                HEVC_MAX_DPB_SIZE as u32 - 1,
            )? as u8;
            s.sps_max_num_reorder_pics[i] = tr.ue(
                "sps_max_num_reorder_pics[i]",
                &subs(&[i as i32]),
                0,
                u32::from(s.sps_max_dec_pic_buffering_minus1[i]),
            )? as u8;
            s.sps_max_latency_increase_plus1[i] = tr.ue(
                "sps_max_latency_increase_plus1[i]",
                &subs(&[i as i32]),
                0,
                u32::MAX - 1,
            )?;
        }
    }

    s.log2_min_luma_coding_block_size_minus3 =
        tr.ue("log2_min_luma_coding_block_size_minus3", &[], 0, 3)? as u8;
    let min_cb_log2_size_y = i32::from(s.log2_min_luma_coding_block_size_minus3) + 3;

    s.log2_diff_max_min_luma_coding_block_size =
        tr.ue("log2_diff_max_min_luma_coding_block_size", &[], 0, 3)? as u8;
    let ctb_log2_size_y =
        min_cb_log2_size_y + i32::from(s.log2_diff_max_min_luma_coding_block_size);

    let min_cb_size_y = 1i32 << min_cb_log2_size_y;
    if i32::from(s.pic_width_in_luma_samples) % min_cb_size_y != 0
        || i32::from(s.pic_height_in_luma_samples) % min_cb_size_y != 0
    {
        tr.lines.push(format!(
            "Invalid dimensions: {}x{} not divisible by MinCbSizeY = {}.",
            s.pic_width_in_luma_samples, s.pic_height_in_luma_samples, min_cb_size_y
        ));
        return Err(AVERROR_INVALIDDATA);
    }

    s.log2_min_luma_transform_block_size_minus2 = tr.ue(
        "log2_min_luma_transform_block_size_minus2",
        &[],
        0,
        (min_cb_log2_size_y - 3) as u32,
    )? as u8;
    let min_tb_log2_size_y = i32::from(s.log2_min_luma_transform_block_size_minus2) + 2;

    s.log2_diff_max_min_luma_transform_block_size = tr.ue(
        "log2_diff_max_min_luma_transform_block_size",
        &[],
        0,
        (ctb_log2_size_y.min(5) - min_tb_log2_size_y) as u32,
    )? as u8;

    s.max_transform_hierarchy_depth_inter = tr.ue(
        "max_transform_hierarchy_depth_inter",
        &[],
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )? as u8;
    s.max_transform_hierarchy_depth_intra = tr.ue(
        "max_transform_hierarchy_depth_intra",
        &[],
        0,
        (ctb_log2_size_y - min_tb_log2_size_y) as u32,
    )? as u8;

    s.scaling_list_enabled_flag = tr.flag("scaling_list_enabled_flag")?;
    if s.scaling_list_enabled_flag != 0 {
        if multi_layer_ext_sps_flag {
            s.sps_infer_scaling_list_flag = tr.flag("sps_infer_scaling_list_flag")?;
        }
        if s.sps_infer_scaling_list_flag != 0 {
            s.sps_scaling_list_ref_layer_id = tr.ub(6, "sps_scaling_list_ref_layer_id", &[])? as u8;
        } else {
            s.sps_scaling_list_data_present_flag = tr.flag("sps_scaling_list_data_present_flag")?;
            if s.sps_scaling_list_data_present_flag != 0 {
                h265_scaling_list_data(tr)?;
            }
        }
    }

    s.amp_enabled_flag = tr.flag("amp_enabled_flag")?;
    s.sample_adaptive_offset_enabled_flag = tr.flag("sample_adaptive_offset_enabled_flag")?;

    s.pcm_enabled_flag = tr.flag("pcm_enabled_flag")?;
    if s.pcm_enabled_flag != 0 {
        s.pcm_sample_bit_depth_luma_minus1 = tr.u(
            4,
            "pcm_sample_bit_depth_luma_minus1",
            &[],
            0,
            u32::from(s.bit_depth_luma_minus8) + 8 - 1,
        )? as u8;
        s.pcm_sample_bit_depth_chroma_minus1 = tr.u(
            4,
            "pcm_sample_bit_depth_chroma_minus1",
            &[],
            0,
            u32::from(s.bit_depth_chroma_minus8) + 8 - 1,
        )? as u8;

        s.log2_min_pcm_luma_coding_block_size_minus3 = tr.ue(
            "log2_min_pcm_luma_coding_block_size_minus3",
            &[],
            (min_cb_log2_size_y.min(5) - 3) as u32,
            (ctb_log2_size_y.min(5) - 3) as u32,
        )? as u8;

        s.log2_diff_max_min_pcm_luma_coding_block_size = tr.ue(
            "log2_diff_max_min_pcm_luma_coding_block_size",
            &[],
            0,
            (ctb_log2_size_y.min(5) - (i32::from(s.log2_min_pcm_luma_coding_block_size_minus3) + 3))
                as u32,
        )? as u8;

        s.pcm_loop_filter_disabled_flag = tr.flag("pcm_loop_filter_disabled_flag")?;
    }

    s.num_short_term_ref_pic_sets = tr.ue(
        "num_short_term_ref_pic_sets",
        &[],
        0,
        HEVC_MAX_SHORT_TERM_REF_PIC_SETS as u32,
    )? as u8;
    let mut sets: Vec<StRps> = vec![StRps::default(); s.num_short_term_ref_pic_sets as usize];
    for i in 0..s.num_short_term_ref_pic_sets as usize {
        h265_st_ref_pic_set(tr, &mut sets, i, s.num_short_term_ref_pic_sets as usize)?;
    }

    s.long_term_ref_pics_present_flag = tr.flag("long_term_ref_pics_present_flag")?;
    if s.long_term_ref_pics_present_flag != 0 {
        s.num_long_term_ref_pics_sps = tr.ue(
            "num_long_term_ref_pics_sps",
            &[],
            0,
            HEVC_MAX_LONG_TERM_REF_PICS as u32,
        )? as u8;
        for i in 0..s.num_long_term_ref_pics_sps as usize {
            s.lt_ref_pic_poc_lsb_sps[i] = tr.ub(
                i32::from(s.log2_max_pic_order_cnt_lsb_minus4) + 4,
                "lt_ref_pic_poc_lsb_sps[i]",
                &subs(&[i as i32]),
            )? as u16;
            s.used_by_curr_pic_lt_sps_flag[i] =
                tr.ub(1, "used_by_curr_pic_lt_sps_flag[i]", &subs(&[i as i32]))? as u8;
        }
    }

    s.sps_temporal_mvp_enabled_flag = tr.flag("sps_temporal_mvp_enabled_flag")?;
    s.strong_intra_smoothing_enabled_flag = tr.flag("strong_intra_smoothing_enabled_flag")?;

    s.vui_parameters_present_flag = tr.flag("vui_parameters_present_flag")?;
    if s.vui_parameters_present_flag != 0 {
        h265_vui_parameters(tr, &mut s.vui, s.sps_max_sub_layers_minus1)?;
    }

    s.sps_extension_present_flag = tr.flag("sps_extension_present_flag")?;
    if s.sps_extension_present_flag != 0 {
        s.sps_range_extension_flag = tr.flag("sps_range_extension_flag")?;
        s.sps_multilayer_extension_flag = tr.flag("sps_multilayer_extension_flag")?;
        s.sps_3d_extension_flag = tr.flag("sps_3d_extension_flag")?;
        s.sps_scc_extension_flag = tr.flag("sps_scc_extension_flag")?;
        s.sps_extension_4bits = tr.ub(4, "sps_extension_4bits", &[])? as u8;
    }

    if s.sps_range_extension_flag != 0 {
        h265_sps_range_extension(tr)?;
    }
    if s.sps_multilayer_extension_flag != 0 {
        h265_sps_multilayer_extension(tr)?;
    }
    if s.sps_3d_extension_flag != 0 {
        return Err(AVERROR_PATCHWELCOME);
    }
    if s.sps_scc_extension_flag != 0 {
        let mv_idc = h265_sps_scc_extension(
            tr,
            s.chroma_format_idc,
            s.bit_depth_luma_minus8,
            s.bit_depth_chroma_minus8,
        )?;
        st.sps_mv_resolution_control_idc[s.sps_seq_parameter_set_id as usize] = mv_idc;
    }
    if s.sps_extension_4bits != 0 {
        h265_extension_data(tr)?;
    }

    h265_rbsp_trailing_bits(tr)?;

    st.sps_st_rps[s.sps_seq_parameter_set_id as usize] = sets;
    st.replace_sps(s.sps_seq_parameter_set_id as usize, Box::new(s));
    Ok(())
}

// ---------------------------------------------------------------------------
// HEVC PPS (cbs_h265_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

const HEVC_MAX_PPS_COUNT: usize = 64;

/// `H265RawPPS` fields used by the trace and by the slice segment header.
#[derive(Clone, Debug, Default)]
struct H265Pps {
    nal_unit_header: crate::h265_cbs::H265RawNalUnitHeader,
    pps_pic_parameter_set_id: u8,
    pps_seq_parameter_set_id: u8,
    dependent_slice_segments_enabled_flag: u8,
    output_flag_present_flag: u8,
    num_extra_slice_header_bits: u8,
    sign_data_hiding_enabled_flag: u8,
    cabac_init_present_flag: u8,
    num_ref_idx_l0_default_active_minus1: u8,
    num_ref_idx_l1_default_active_minus1: u8,
    init_qp_minus26: i8,
    constrained_intra_pred_flag: u8,
    transform_skip_enabled_flag: u8,
    cu_qp_delta_enabled_flag: u8,
    diff_cu_qp_delta_depth: u8,
    pps_cb_qp_offset: i8,
    pps_cr_qp_offset: i8,
    pps_slice_chroma_qp_offsets_present_flag: u8,
    weighted_pred_flag: u8,
    weighted_bipred_flag: u8,
    transquant_bypass_enabled_flag: u8,
    tiles_enabled_flag: u8,
    entropy_coding_sync_enabled_flag: u8,
    num_tile_columns_minus1: u16,
    num_tile_rows_minus1: u16,
    uniform_spacing_flag: u8,
    loop_filter_across_tiles_enabled_flag: u8,
    pps_loop_filter_across_slices_enabled_flag: u8,
    deblocking_filter_control_present_flag: u8,
    deblocking_filter_override_enabled_flag: u8,
    pps_deblocking_filter_disabled_flag: u8,
    pps_beta_offset_div2: i8,
    pps_tc_offset_div2: i8,
    pps_scaling_list_data_present_flag: u8,
    lists_modification_present_flag: u8,
    log2_parallel_merge_level_minus2: u8,
    slice_segment_header_extension_present_flag: u8,
    pps_extension_present_flag: u8,
    pps_range_extension_flag: u8,
    pps_multilayer_extension_flag: u8,
    pps_3d_extension_flag: u8,
    pps_scc_extension_flag: u8,
    pps_extension_4bits: u8,
    // Range extension.
    log2_max_transform_skip_block_size_minus2: u8,
    cross_component_prediction_enabled_flag: u8,
    chroma_qp_offset_list_enabled_flag: u8,
    diff_cu_chroma_qp_offset_depth: u8,
    chroma_qp_offset_list_len_minus1: u8,
    cb_qp_offset_list: [i8; 6],
    cr_qp_offset_list: [i8; 6],
    log2_sao_offset_scale_luma: u8,
    log2_sao_offset_scale_chroma: u8,
    // Screen content coding extension.
    pps_curr_pic_ref_enabled_flag: u8,
    residual_adaptive_colour_transform_enabled_flag: u8,
    pps_slice_act_qp_offsets_present_flag: u8,
    pps_act_y_qp_offset_plus5: i8,
    pps_act_cb_qp_offset_plus5: i8,
    pps_act_cr_qp_offset_plus3: i8,
    pps_palette_predictor_initializer_present_flag: u8,
    pps_num_palette_predictor_initializer: u8,
    monochrome_palette_flag: u8,
    luma_bit_depth_entry_minus8: u8,
    chroma_bit_depth_entry_minus8: u8,
    // Multilayer extension.
    num_cm_ref_layers_minus1: u8,
    cm_octant_depth: u8,
    cm_y_part_num_log2: u8,
    luma_bit_depth_cm_input_minus8: u8,
    chroma_bit_depth_cm_input_minus8: u8,
    luma_bit_depth_cm_output_minus8: u8,
    chroma_bit_depth_cm_output_minus8: u8,
    cm_res_quant_bits: u8,
    cm_delta_flc_bits_minus1: u8,
    split_octant_flag: [u8; 2],
    coded_res_flag: [[[[u8; 4]; 2]; 2]; 12],
    res_coeff_q: [[[[[u8; 3]; 4]; 2]; 2]; 12],
    res_coeff_r: [[[[[u8; 3]; 4]; 2]; 2]; 12],
}

fn h265_pps_range_extension(
    tr: &mut Tr,
    pps: &mut H265Pps,
    sps: &crate::h265_cbs::H265RawSps,
) -> Result<(), i32> {
    if pps.transform_skip_enabled_flag != 0 {
        pps.log2_max_transform_skip_block_size_minus2 =
            tr.ue("log2_max_transform_skip_block_size_minus2", &[], 0, 3)? as u8;
    }
    pps.cross_component_prediction_enabled_flag =
        tr.flag("cross_component_prediction_enabled_flag")?;
    pps.chroma_qp_offset_list_enabled_flag = tr.flag("chroma_qp_offset_list_enabled_flag")?;
    if pps.chroma_qp_offset_list_enabled_flag != 0 {
        pps.diff_cu_chroma_qp_offset_depth = tr.ue(
            "diff_cu_chroma_qp_offset_depth",
            &[],
            0,
            u32::from(sps.log2_diff_max_min_luma_coding_block_size),
        )? as u8;
        pps.chroma_qp_offset_list_len_minus1 =
            tr.ue("chroma_qp_offset_list_len_minus1", &[], 0, 5)? as u8;
        for i in 0..=pps.chroma_qp_offset_list_len_minus1 as usize {
            pps.cb_qp_offset_list[i] = tr.se("cb_qp_offset_list[i]", &subs(&[i as i32]), -12, 12)? as i8;
            pps.cr_qp_offset_list[i] = tr.se("cr_qp_offset_list[i]", &subs(&[i as i32]), -12, 12)? as i8;
        }
    }
    pps.log2_sao_offset_scale_luma = tr.ue(
        "log2_sao_offset_scale_luma",
        &[],
        0,
        (i32::from(sps.bit_depth_luma_minus8) - 2).max(0) as u32,
    )? as u8;
    pps.log2_sao_offset_scale_chroma = tr.ue(
        "log2_sao_offset_scale_chroma",
        &[],
        0,
        (i32::from(sps.bit_depth_chroma_minus8) - 2).max(0) as u32,
    )? as u8;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn h265_colour_mapping_octants(
    tr: &mut Tr,
    pps: &mut H265Pps,
    inp_depth: usize,
    idx_y: usize,
    idx_cb: usize,
    idx_cr: usize,
    inp_length: usize,
) -> Result<(), i32> {
    let part_num_y = 1usize << pps.cm_y_part_num_log2;

    debug_assert!(inp_depth <= 1);
    if inp_depth < pps.cm_octant_depth as usize {
        pps.split_octant_flag[inp_depth] = tr.ub(
            1,
            "split_octant_flag[inp_depth]",
            &subs(&[inp_depth as i32]),
        )? as u8;
    } else {
        pps.split_octant_flag[inp_depth] = 0;
    }

    if pps.split_octant_flag[inp_depth] != 0 {
        for k in 0..2 {
            for m in 0..2 {
                for n in 0..2 {
                    h265_colour_mapping_octants(
                        tr,
                        pps,
                        inp_depth + 1,
                        idx_y + part_num_y * k * inp_length / 2,
                        idx_cb + m * inp_length / 2,
                        idx_cr + n * inp_length / 2,
                        inp_length / 2,
                    )?;
                }
            }
        }
    } else {
        for i in 0..part_num_y {
            let idx_shift_y = idx_y + (i << (pps.cm_octant_depth as usize - inp_depth));
            for j in 0..4 {
                pps.coded_res_flag[idx_shift_y][idx_cb][idx_cr][j] = tr.ub(
                    1,
                    "coded_res_flag[idx_shift_y][idx_cb][idx_cr][j]",
                    &subs(&[
                        idx_shift_y as i32,
                        idx_cb as i32,
                        idx_cr as i32,
                        j as i32,
                    ]),
                )? as u8;
                if pps.coded_res_flag[idx_shift_y][idx_cb][idx_cr][j] != 0 {
                    for c in 0..3 {
                        pps.res_coeff_q[idx_shift_y][idx_cb][idx_cr][j][c] = tr.ue(
                            "res_coeff_q[idx_shift_y][idx_cb][idx_cr][j][c]",
                            &subs(&[
                                idx_shift_y as i32,
                                idx_cb as i32,
                                idx_cr as i32,
                                j as i32,
                                c as i32,
                            ]),
                            0,
                            3,
                        )? as u8;
                        let cm_res_bits = (10
                            + (pps.luma_bit_depth_cm_input_minus8 as i32 + 8)
                            - (pps.luma_bit_depth_cm_output_minus8 as i32 + 8)
                            - pps.cm_res_quant_bits as i32
                            - (pps.cm_delta_flc_bits_minus1 as i32 + 1))
                            .max(0) as usize;
                        if cm_res_bits != 0 {
                            pps.res_coeff_r[idx_shift_y][idx_cb][idx_cr][j][c] = tr.ub(
                                cm_res_bits as i32,
                                "res_coeff_r[idx_shift_y][idx_cb][idx_cr][j][c]",
                                &subs(&[
                                    idx_shift_y as i32,
                                    idx_cb as i32,
                                    idx_cr as i32,
                                    j as i32,
                                    c as i32,
                                ]),
                            )? as u8;
                        } else {
                            pps.res_coeff_r[idx_shift_y][idx_cb][idx_cr][j][c] = 0;
                        }
                        if pps.res_coeff_q[idx_shift_y][idx_cb][idx_cr][j][c] != 0
                            || pps.res_coeff_r[idx_shift_y][idx_cb][idx_cr][j][c] != 0
                        {
                            tr.ub(
                                1,
                                "res_coeff_s[idx_shift_y][idx_cb][idx_cr][j][c]",
                                &subs(&[
                                    idx_shift_y as i32,
                                    idx_cb as i32,
                                    idx_cr as i32,
                                    j as i32,
                                    c as i32,
                                ]),
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn h265_colour_mapping_table(tr: &mut Tr, pps: &mut H265Pps) -> Result<(), i32> {
    pps.num_cm_ref_layers_minus1 = tr.ue("num_cm_ref_layers_minus1", &[], 0, 61)? as u8;
    for i in 0..=pps.num_cm_ref_layers_minus1 as usize {
        tr.ub(6, "cm_ref_layer_id[i]", &subs(&[i as i32]))?;
    }
    pps.cm_octant_depth = tr.u(2, "cm_octant_depth", &[], 0, 1)? as u8;
    pps.cm_y_part_num_log2 =
        tr.u(2, "cm_y_part_num_log2", &[], 0, 3 - u32::from(pps.cm_octant_depth))? as u8;
    pps.luma_bit_depth_cm_input_minus8 = tr.ue("luma_bit_depth_cm_input_minus8", &[], 0, 8)? as u8;
    pps.chroma_bit_depth_cm_input_minus8 =
        tr.ue("chroma_bit_depth_cm_input_minus8", &[], 0, 8)? as u8;
    pps.luma_bit_depth_cm_output_minus8 = tr.ue("luma_bit_depth_cm_output_minus8", &[], 0, 8)? as u8;
    pps.chroma_bit_depth_cm_output_minus8 =
        tr.ue("chroma_bit_depth_cm_output_minus8", &[], 0, 8)? as u8;
    pps.cm_res_quant_bits = tr.ub(2, "cm_res_quant_bits", &[])? as u8;
    pps.cm_delta_flc_bits_minus1 = tr.ub(2, "cm_delta_flc_bits_minus1", &[])? as u8;
    if pps.cm_octant_depth == 1 {
        tr.se("cm_adapt_threshold_u_delta", &[], -32768, 32767)?;
        tr.se("cm_adapt_threshold_v_delta", &[], -32768, 32767)?;
    }
    let octants = 1usize << pps.cm_octant_depth;
    h265_colour_mapping_octants(tr, pps, 0, 0, 0, 0, octants)?;
    Ok(())
}

fn h265_pps_multilayer_extension(
    tr: &mut Tr,
    pps: &mut H265Pps,
    vps: Option<&crate::h265_cbs::H265RawVps>,
) -> Result<(), i32> {
    let _poc_reset_info_present_flag = tr.flag("poc_reset_info_present_flag")?;
    let pps_infer_scaling_list_flag = tr.flag("pps_infer_scaling_list_flag")?;
    if pps_infer_scaling_list_flag != 0 {
        tr.ub(6, "pps_scaling_list_ref_layer_id", &[])?;
    }
    let Some(vps) = vps else {
        tr.lines
            .push("VPS missing for PPS Multilayer Extension.".to_owned());
        return Err(AVERROR_INVALIDDATA);
    };
    let num_ref_loc_offsets =
        tr.ue("num_ref_loc_offsets", &[], 0, u32::from(vps.vps_max_layers_minus1))?;
    for i in 0..num_ref_loc_offsets {
        let ref_loc_offset_layer_id = tr.ub(6, "ref_loc_offset_layer_id[i]", &subs(&[i as i32]))?;
        let offset = ref_loc_offset_layer_id as usize;
        let scaled_ref_layer_offset_present_flag = tr.ub(
            1,
            "scaled_ref_layer_offset_present_flag[i]",
            &subs(&[i as i32]),
        )?;
        if scaled_ref_layer_offset_present_flag != 0 {
            tr.se("scaled_ref_layer_left_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("scaled_ref_layer_top_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("scaled_ref_layer_right_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("scaled_ref_layer_bottom_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
        }
        let ref_region_offset_present_flag =
            tr.ub(1, "ref_region_offset_present_flag[i]", &subs(&[i as i32]))?;
        if ref_region_offset_present_flag != 0 {
            tr.se("ref_region_left_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("ref_region_top_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("ref_region_right_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
            tr.se("ref_region_bottom_offset[offset]", &subs(&[offset as i32]), -16384, 16383)?;
        }
        let resample_phase_set_present_flag =
            tr.ub(1, "resample_phase_set_present_flag[i]", &subs(&[i as i32]))?;
        if resample_phase_set_present_flag != 0 {
            tr.ue("phase_hor_luma[offset]", &subs(&[offset as i32]), 0, 31)?;
            tr.ue("phase_ver_luma[offset]", &subs(&[offset as i32]), 0, 31)?;
            tr.ue("phase_hor_chroma_plus8[offset]", &subs(&[offset as i32]), 0, 63)?;
            tr.ue("phase_ver_chroma_plus8[offset]", &subs(&[offset as i32]), 0, 63)?;
        }
    }
    let colour_mapping_enabled_flag = tr.flag("colour_mapping_enabled_flag")?;
    if colour_mapping_enabled_flag != 0 {
        h265_colour_mapping_table(tr, pps)?;
    }
    Ok(())
}

fn h265_pps_scc_extension(tr: &mut Tr, pps: &mut H265Pps) -> Result<(), i32> {
    pps.pps_curr_pic_ref_enabled_flag = tr.flag("pps_curr_pic_ref_enabled_flag")?;
    pps.residual_adaptive_colour_transform_enabled_flag =
        tr.flag("residual_adaptive_colour_transform_enabled_flag")?;
    if pps.residual_adaptive_colour_transform_enabled_flag != 0 {
        pps.pps_slice_act_qp_offsets_present_flag =
            tr.flag("pps_slice_act_qp_offsets_present_flag")?;
        pps.pps_act_y_qp_offset_plus5 = tr.se("pps_act_y_qp_offset_plus5", &[], -7, 17)? as i8;
        pps.pps_act_cb_qp_offset_plus5 = tr.se("pps_act_cb_qp_offset_plus5", &[], -7, 17)? as i8;
        pps.pps_act_cr_qp_offset_plus3 = tr.se("pps_act_cr_qp_offset_plus3", &[], -9, 15)? as i8;
    } else {
        pps.pps_slice_act_qp_offsets_present_flag = 0;
        pps.pps_act_y_qp_offset_plus5 = 0;
        pps.pps_act_cb_qp_offset_plus5 = 0;
        pps.pps_act_cr_qp_offset_plus3 = 0;
    }
    pps.pps_palette_predictor_initializer_present_flag =
        tr.flag("pps_palette_predictor_initializer_present_flag")?;
    if pps.pps_palette_predictor_initializer_present_flag != 0 {
        pps.pps_num_palette_predictor_initializer =
            tr.ue("pps_num_palette_predictor_initializer", &[], 0, 128)? as u8;
        if pps.pps_num_palette_predictor_initializer > 0 {
            pps.monochrome_palette_flag = tr.flag("monochrome_palette_flag")?;
            pps.luma_bit_depth_entry_minus8 = tr.ue("luma_bit_depth_entry_minus8", &[], 0, 8)? as u8;
            if pps.monochrome_palette_flag == 0 {
                pps.chroma_bit_depth_entry_minus8 =
                    tr.ue("chroma_bit_depth_entry_minus8", &[], 0, 8)? as u8;
            }
            let comps = if pps.monochrome_palette_flag != 0 { 1 } else { 3 };
            for comp in 0..comps {
                let bit_depth = if comp == 0 {
                    pps.luma_bit_depth_entry_minus8 + 8
                } else {
                    pps.chroma_bit_depth_entry_minus8 + 8
                };
                for i in 0..pps.pps_num_palette_predictor_initializer {
                    tr.ub(
                        i32::from(bit_depth),
                        "pps_palette_predictor_initializers[comp][i]",
                        &subs(&[comp as i32, i as i32]),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn h265_pps(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut p = H265Pps::default();

    tr.header("Picture Parameter Set");

    h265_nal_unit_header(tr, &mut p.nal_unit_header, HEVC_NAL_PPS as i32)?;

    p.pps_pic_parameter_set_id = tr.ue("pps_pic_parameter_set_id", &[], 0, 63)? as u8;
    p.pps_seq_parameter_set_id = tr.ue("pps_seq_parameter_set_id", &[], 0, 15)? as u8;
    let Some(sps) = st.sps[p.pps_seq_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "SPS id {} not available.",
            p.pps_seq_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(p.pps_seq_parameter_set_id as usize);

    p.dependent_slice_segments_enabled_flag = tr.flag("dependent_slice_segments_enabled_flag")?;
    p.output_flag_present_flag = tr.flag("output_flag_present_flag")?;
    p.num_extra_slice_header_bits = tr.ub(3, "num_extra_slice_header_bits", &[])? as u8;
    p.sign_data_hiding_enabled_flag = tr.flag("sign_data_hiding_enabled_flag")?;
    p.cabac_init_present_flag = tr.flag("cabac_init_present_flag")?;

    p.num_ref_idx_l0_default_active_minus1 =
        tr.ue("num_ref_idx_l0_default_active_minus1", &[], 0, 14)? as u8;
    p.num_ref_idx_l1_default_active_minus1 =
        tr.ue("num_ref_idx_l1_default_active_minus1", &[], 0, 14)? as u8;

    p.init_qp_minus26 = tr.se(
        "init_qp_minus26",
        &[],
        -(26 + 6 * i32::from(sps.bit_depth_luma_minus8)),
        25,
    )? as i8;

    p.constrained_intra_pred_flag = tr.flag("constrained_intra_pred_flag")?;
    p.transform_skip_enabled_flag = tr.flag("transform_skip_enabled_flag")?;
    p.cu_qp_delta_enabled_flag = tr.flag("cu_qp_delta_enabled_flag")?;
    if p.cu_qp_delta_enabled_flag != 0 {
        p.diff_cu_qp_delta_depth = tr.ue(
            "diff_cu_qp_delta_depth",
            &[],
            0,
            u32::from(sps.log2_diff_max_min_luma_coding_block_size),
        )? as u8;
    } else {
        p.diff_cu_qp_delta_depth = 0;
    }

    p.pps_cb_qp_offset = tr.se("pps_cb_qp_offset", &[], -12, 12)? as i8;
    p.pps_cr_qp_offset = tr.se("pps_cr_qp_offset", &[], -12, 12)? as i8;
    p.pps_slice_chroma_qp_offsets_present_flag =
        tr.flag("pps_slice_chroma_qp_offsets_present_flag")?;

    p.weighted_pred_flag = tr.flag("weighted_pred_flag")?;
    p.weighted_bipred_flag = tr.flag("weighted_bipred_flag")?;

    p.transquant_bypass_enabled_flag = tr.flag("transquant_bypass_enabled_flag")?;
    p.tiles_enabled_flag = tr.flag("tiles_enabled_flag")?;
    p.entropy_coding_sync_enabled_flag = tr.flag("entropy_coding_sync_enabled_flag")?;

    if p.tiles_enabled_flag != 0 {
        p.num_tile_columns_minus1 = tr.ue(
            "num_tile_columns_minus1",
            &[],
            0,
            crate::h265_cbs::HEVC_MAX_TILE_COLUMNS,
        )? as u16;
        p.num_tile_rows_minus1 = tr.ue(
            "num_tile_rows_minus1",
            &[],
            0,
            crate::h265_cbs::HEVC_MAX_TILE_ROWS,
        )? as u16;
        p.uniform_spacing_flag = tr.flag("uniform_spacing_flag")?;
        if p.uniform_spacing_flag == 0 {
            for i in 0..p.num_tile_columns_minus1 as usize {
                tr.ue(
                    "column_width_minus1[i]",
                    &subs(&[i as i32]),
                    0,
                    u32::from(sps.pic_width_in_luma_samples),
                )?;
            }
            for i in 0..p.num_tile_rows_minus1 as usize {
                tr.ue(
                    "row_height_minus1[i]",
                    &subs(&[i as i32]),
                    0,
                    u32::from(sps.pic_height_in_luma_samples),
                )?;
            }
        }
        p.loop_filter_across_tiles_enabled_flag = tr.flag("loop_filter_across_tiles_enabled_flag")?;
    } else {
        p.num_tile_columns_minus1 = 0;
        p.num_tile_rows_minus1 = 0;
    }

    p.pps_loop_filter_across_slices_enabled_flag =
        tr.flag("pps_loop_filter_across_slices_enabled_flag")?;
    p.deblocking_filter_control_present_flag =
        tr.flag("deblocking_filter_control_present_flag")?;
    if p.deblocking_filter_control_present_flag != 0 {
        p.deblocking_filter_override_enabled_flag =
            tr.flag("deblocking_filter_override_enabled_flag")?;
        p.pps_deblocking_filter_disabled_flag = tr.flag("pps_deblocking_filter_disabled_flag")?;
        if p.pps_deblocking_filter_disabled_flag == 0 {
            p.pps_beta_offset_div2 = tr.se("pps_beta_offset_div2", &[], -6, 6)? as i8;
            p.pps_tc_offset_div2 = tr.se("pps_tc_offset_div2", &[], -6, 6)? as i8;
        } else {
            p.pps_beta_offset_div2 = 0;
            p.pps_tc_offset_div2 = 0;
        }
    } else {
        p.deblocking_filter_override_enabled_flag = 0;
        p.pps_deblocking_filter_disabled_flag = 0;
        p.pps_beta_offset_div2 = 0;
        p.pps_tc_offset_div2 = 0;
    }

    p.pps_scaling_list_data_present_flag = tr.flag("pps_scaling_list_data_present_flag")?;
    if p.pps_scaling_list_data_present_flag != 0 {
        h265_scaling_list_data(tr)?;
    }

    p.lists_modification_present_flag = tr.flag("lists_modification_present_flag")?;

    p.log2_parallel_merge_level_minus2 = tr.ue(
        "log2_parallel_merge_level_minus2",
        &[],
        0,
        u32::from(sps.log2_min_luma_coding_block_size_minus3)
            + 3
            + u32::from(sps.log2_diff_max_min_luma_coding_block_size)
            - 2,
    )? as u8;

    p.slice_segment_header_extension_present_flag =
        tr.flag("slice_segment_header_extension_present_flag")?;

    p.pps_extension_present_flag = tr.flag("pps_extension_present_flag")?;
    if p.pps_extension_present_flag != 0 {
        p.pps_range_extension_flag = tr.flag("pps_range_extension_flag")?;
        p.pps_multilayer_extension_flag = tr.flag("pps_multilayer_extension_flag")?;
        p.pps_3d_extension_flag = tr.flag("pps_3d_extension_flag")?;
        p.pps_scc_extension_flag = tr.flag("pps_scc_extension_flag")?;
        p.pps_extension_4bits = tr.ub(4, "pps_extension_4bits", &[])? as u8;
    }
    if p.pps_range_extension_flag != 0 {
        h265_pps_range_extension(tr, &mut p, &sps)?;
    }
    if p.pps_multilayer_extension_flag != 0 {
        let vps = st.active_vps.and_then(|i| st.vps[i].as_deref()).cloned();
        h265_pps_multilayer_extension(tr, &mut p, vps.as_ref())?;
    }
    if p.pps_3d_extension_flag != 0 {
        return Err(AVERROR_PATCHWELCOME);
    }
    if p.pps_scc_extension_flag != 0 {
        h265_pps_scc_extension(tr, &mut p)?;
    }
    if p.pps_extension_4bits != 0 {
        h265_extension_data(tr)?;
    }

    h265_rbsp_trailing_bits(tr)?;

    st.replace_pps(p.pps_pic_parameter_set_id as usize, Box::new(p));
    Ok(())
}

// ---------------------------------------------------------------------------
// HEVC slice segment header (cbs_h265_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

/// `H265RawSliceHeader` fields used by the trace and by later elements.
#[derive(Clone, Debug, Default)]
struct H265SliceHeader {
    nal_unit_header: crate::h265_cbs::H265RawNalUnitHeader,
    first_slice_segment_in_pic_flag: u8,
    slice_pic_parameter_set_id: u8,
    dependent_slice_segment_flag: u8,
    slice_type: u8,
    slice_pic_order_cnt_lsb: u32,
    short_term_ref_pic_set_sps_flag: u8,
    short_term_ref_pic_set_idx: u8,
    num_long_term_sps: u32,
    num_long_term_pics: u32,
    lt_idx_sps: [u8; HEVC_MAX_LONG_TERM_REF_PICS],
    used_by_curr_pic_lt_flag: [u8; HEVC_MAX_REFS],
    slice_temporal_mvp_enabled_flag: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    ref_pic_list_modification_flag_l0: u8,
    ref_pic_list_modification_flag_l1: u8,
    collocated_from_l0_flag: u8,
    num_entry_point_offsets: u32,
    offset_len_minus1: u32,
    slice_segment_header_extension_length: u32,
}

fn h265_ref_pic_lists_modification(
    tr: &mut Tr,
    sh: &mut H265SliceHeader,
    num_pic_total_curr: u32,
) -> Result<(), i32> {
    let entry_size = av_log2(num_pic_total_curr - 1) + 1;

    sh.ref_pic_list_modification_flag_l0 = tr.flag("ref_pic_list_modification_flag_l0")?;
    if sh.ref_pic_list_modification_flag_l0 != 0 {
        for i in 0..=sh.num_ref_idx_l0_active_minus1 as usize {
            tr.u(
                entry_size,
                "list_entry_l0[i]",
                &subs(&[i as i32]),
                0,
                num_pic_total_curr - 1,
            )?;
        }
    }

    if sh.slice_type == crate::h265_cbs::HEVC_SLICE_B {
        sh.ref_pic_list_modification_flag_l1 = tr.flag("ref_pic_list_modification_flag_l1")?;
        if sh.ref_pic_list_modification_flag_l1 != 0 {
            for i in 0..=sh.num_ref_idx_l1_active_minus1 as usize {
                tr.u(
                    entry_size,
                    "list_entry_l1[i]",
                    &subs(&[i as i32]),
                    0,
                    num_pic_total_curr - 1,
                )?;
            }
        }
    }
    Ok(())
}

fn h265_pred_weight_table(
    tr: &mut Tr,
    sh: &mut H265SliceHeader,
    sps: &crate::h265_cbs::H265RawSps,
) -> Result<(), i32> {
    let chroma = sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0;

    let _luma_log2_weight_denom = tr.ue("luma_log2_weight_denom", &[], 0, 7)?;
    if chroma {
        let _delta_chroma_log2_weight_denom =
            tr.se("delta_chroma_log2_weight_denom", &[], -7, 7)?;
    }

    let mut luma_weight_l0_flag = [0u8; HEVC_MAX_REFS];
    for i in 0..=sh.num_ref_idx_l0_active_minus1 as usize {
        luma_weight_l0_flag[i] = tr.ub(1, "luma_weight_l0_flag[i]", &subs(&[i as i32]))? as u8;
    }
    let mut chroma_weight_l0_flag = [0u8; HEVC_MAX_REFS];
    if chroma {
        for i in 0..=sh.num_ref_idx_l0_active_minus1 as usize {
            chroma_weight_l0_flag[i] =
                tr.ub(1, "chroma_weight_l0_flag[i]", &subs(&[i as i32]))? as u8;
        }
    }

    for i in 0..=sh.num_ref_idx_l0_active_minus1 as usize {
        if luma_weight_l0_flag[i] != 0 {
            tr.se("delta_luma_weight_l0[i]", &subs(&[i as i32]), -128, 127)?;
            tr.se(
                "luma_offset_l0[i]",
                &subs(&[i as i32]),
                -(1 << (sps.bit_depth_luma_minus8 + 8 - 1)),
                (1 << (sps.bit_depth_luma_minus8 + 8 - 1)) - 1,
            )?;
        }
        if chroma_weight_l0_flag[i] != 0 {
            for j in 0..2 {
                tr.se(
                    "delta_chroma_weight_l0[i][j]",
                    &subs(&[i as i32, j]),
                    -128,
                    127,
                )?;
                tr.se(
                    "chroma_offset_l0[i][j]",
                    &subs(&[i as i32, j]),
                    -(4 << (sps.bit_depth_chroma_minus8 + 8 - 1)),
                    (4 << (sps.bit_depth_chroma_minus8 + 8 - 1)) - 1,
                )?;
            }
        }
    }

    if sh.slice_type == crate::h265_cbs::HEVC_SLICE_B {
        let mut luma_weight_l1_flag = [0u8; HEVC_MAX_REFS];
        for i in 0..=sh.num_ref_idx_l1_active_minus1 as usize {
            luma_weight_l1_flag[i] =
                tr.ub(1, "luma_weight_l1_flag[i]", &subs(&[i as i32]))? as u8;
        }
        let mut chroma_weight_l1_flag = [0u8; HEVC_MAX_REFS];
        if chroma {
            for i in 0..=sh.num_ref_idx_l1_active_minus1 as usize {
                chroma_weight_l1_flag[i] =
                    tr.ub(1, "chroma_weight_l1_flag[i]", &subs(&[i as i32]))? as u8;
            }
        }
        for i in 0..=sh.num_ref_idx_l1_active_minus1 as usize {
            if luma_weight_l1_flag[i] != 0 {
                tr.se("delta_luma_weight_l1[i]", &subs(&[i as i32]), -128, 127)?;
                tr.se(
                    "luma_offset_l1[i]",
                    &subs(&[i as i32]),
                    -(1 << (sps.bit_depth_luma_minus8 + 8 - 1)),
                    (1 << (sps.bit_depth_luma_minus8 + 8 - 1)) - 1,
                )?;
            }
            if chroma_weight_l1_flag[i] != 0 {
                for j in 0..2 {
                    tr.se(
                        "delta_chroma_weight_l1[i][j]",
                        &subs(&[i as i32, j]),
                        -128,
                        127,
                    )?;
                    tr.se(
                        "chroma_offset_l1[i][j]",
                        &subs(&[i as i32, j]),
                        -(4 << (sps.bit_depth_chroma_minus8 + 8 - 1)),
                        (4 << (sps.bit_depth_chroma_minus8 + 8 - 1)) - 1,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn h265_slice_segment_header(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut sh = H265SliceHeader::default();

    tr.header("Slice Segment Header");

    h265_nal_unit_header(tr, &mut sh.nal_unit_header, -1)?;
    let nal_unit_type = u32::from(sh.nal_unit_header.nal_unit_type);

    sh.first_slice_segment_in_pic_flag = tr.flag("first_slice_segment_in_pic_flag")?;

    if (crate::h265_cbs::HEVC_NAL_BLA_W_LP..=23).contains(&nal_unit_type) {
        let _no_output_of_prior_pics_flag = tr.flag("no_output_of_prior_pics_flag")?;
    }

    sh.slice_pic_parameter_set_id = tr.ue("slice_pic_parameter_set_id", &[], 0, 63)? as u8;

    let Some(pps) = st.pps[sh.slice_pic_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "PPS id {} not available.",
            sh.slice_pic_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_pps = Some(sh.slice_pic_parameter_set_id as usize);

    let Some(sps) = st.sps[pps.pps_seq_parameter_set_id as usize]
        .as_deref()
        .cloned()
    else {
        tr.lines.push(format!(
            "SPS id {} not available.",
            pps.pps_seq_parameter_set_id
        ));
        return Err(AVERROR_INVALIDDATA);
    };
    st.active_sps = Some(pps.pps_seq_parameter_set_id as usize);

    let ctb_log2 = u32::from(sps.log2_min_luma_coding_block_size_minus3)
        + 3
        + u32::from(sps.log2_diff_max_min_luma_coding_block_size);
    let pic_width_in_ctbs_y =
        ((u32::from(sps.pic_width_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
    let pic_height_in_ctbs_y =
        ((u32::from(sps.pic_height_in_luma_samples) + (1 << ctb_log2) - 1) >> ctb_log2).max(1);
    let pic_size_in_ctbs_y = pic_width_in_ctbs_y * pic_height_in_ctbs_y;
    let mut num_pic_total_curr = 0u32;

    if sh.first_slice_segment_in_pic_flag == 0 {
        let address_size = if pic_size_in_ctbs_y > 1 {
            av_log2(pic_size_in_ctbs_y - 1) + 1
        } else {
            1
        };
        if pps.dependent_slice_segments_enabled_flag != 0 {
            sh.dependent_slice_segment_flag = tr.flag("dependent_slice_segment_flag")?;
        } else {
            sh.dependent_slice_segment_flag = 0;
        }
        tr.u(
            address_size,
            "slice_segment_address",
            &[],
            0,
            pic_size_in_ctbs_y - 1,
        )?;
    } else {
        sh.dependent_slice_segment_flag = 0;
    }

    if sh.dependent_slice_segment_flag == 0 {
        let slice_sao_luma_flag;
        let slice_sao_chroma_flag;
        for i in 0..pps.num_extra_slice_header_bits as usize {
            tr.ub(1, "slice_reserved_flag[i]", &subs(&[i as i32]))?;
        }

        sh.slice_type = tr.ue("slice_type", &[], 0, 2)? as u8;

        if pps.output_flag_present_flag != 0 {
            let _pic_output_flag = tr.flag("pic_output_flag")?;
        }

        if sps.separate_colour_plane_flag != 0 {
            tr.u(2, "colour_plane_id", &[], 0, 2)?;
        }

        if nal_unit_type != crate::h265_cbs::HEVC_NAL_IDR_W_RADL
            && nal_unit_type != crate::h265_cbs::HEVC_NAL_IDR_N_LP
        {
            sh.slice_pic_order_cnt_lsb = tr.ub(
                i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
                "slice_pic_order_cnt_lsb",
                &[],
            )?;

            sh.short_term_ref_pic_set_sps_flag = tr.flag("short_term_ref_pic_set_sps_flag")?;

            let num_sets = sps.num_short_term_ref_pic_sets as usize;
            let mut sets = st.sps_st_rps[pps.pps_seq_parameter_set_id as usize].clone();
            sets.resize(HEVC_MAX_SHORT_TERM_REF_PIC_SETS + 1, StRps::default());
            let rps: StRps;
            if sh.short_term_ref_pic_set_sps_flag == 0 {
                h265_st_ref_pic_set(tr, &mut sets, num_sets, num_sets)?;
                rps = sets[num_sets].clone();
            } else if num_sets > 1 {
                let idx_size = av_log2(num_sets as u32 - 1) + 1;
                sh.short_term_ref_pic_set_idx =
                    tr.u(idx_size, "short_term_ref_pic_set_idx", &[], 0, num_sets as u32 - 1)? as u8;
                rps = sets[sh.short_term_ref_pic_set_idx as usize].clone();
            } else {
                sh.short_term_ref_pic_set_idx = 0;
                rps = sets[0].clone();
            }

            let mut dpb_slots_remaining = HEVC_MAX_DPB_SIZE as i32
                - 1
                - i32::from(rps.num_negative_pics)
                - i32::from(rps.num_positive_pics);
            if pps.pps_curr_pic_ref_enabled_flag != 0
                && (sps.sample_adaptive_offset_enabled_flag != 0
                    || pps.pps_deblocking_filter_disabled_flag == 0
                    || pps.deblocking_filter_override_enabled_flag != 0)
            {
                if dpb_slots_remaining == 0 {
                    tr.lines.push(
                        "Invalid stream: short-term ref pic set contains too many pictures \
                         to use with current picture reference enabled."
                            .to_owned(),
                    );
                    return Err(AVERROR_INVALIDDATA);
                }
                dpb_slots_remaining -= 1;
            }

            num_pic_total_curr = 0;
            for i in 0..rps.num_negative_pics as usize {
                if rps.used_by_curr_pic_s0_flag[i] != 0 {
                    num_pic_total_curr += 1;
                }
            }
            for i in 0..rps.num_positive_pics as usize {
                if rps.used_by_curr_pic_s1_flag[i] != 0 {
                    num_pic_total_curr += 1;
                }
            }

            if sps.long_term_ref_pics_present_flag != 0 {
                let mut idx_size = 0;
                if sps.num_long_term_ref_pics_sps > 0 {
                    sh.num_long_term_sps = tr.ue(
                        "num_long_term_sps",
                        &[],
                        0,
                        u32::from(sps.num_long_term_ref_pics_sps)
                            .min(dpb_slots_remaining.max(0) as u32),
                    )?;
                    idx_size = av_log2(u32::from(sps.num_long_term_ref_pics_sps) - 1) + 1;
                    dpb_slots_remaining -= sh.num_long_term_sps as i32;
                } else {
                    sh.num_long_term_sps = 0;
                }
                sh.num_long_term_pics =
                    tr.ue("num_long_term_pics", &[], 0, dpb_slots_remaining.max(0) as u32)?;

                for i in 0..(sh.num_long_term_sps + sh.num_long_term_pics) as usize {
                    if i < sh.num_long_term_sps as usize {
                        if sps.num_long_term_ref_pics_sps > 1 {
                            sh.lt_idx_sps[i] = tr.u(
                                idx_size,
                                "lt_idx_sps[i]",
                                &subs(&[i as i32]),
                                0,
                                u32::from(sps.num_long_term_ref_pics_sps) - 1,
                            )? as u8;
                        }
                        if sps.used_by_curr_pic_lt_sps_flag[sh.lt_idx_sps[i] as usize] != 0 {
                            num_pic_total_curr += 1;
                        }
                    } else {
                        tr.ub(
                            i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4,
                            "poc_lsb_lt[i]",
                            &subs(&[i as i32]),
                        )?;
                        sh.used_by_curr_pic_lt_flag[i] =
                            tr.ub(1, "used_by_curr_pic_lt_flag[i]", &subs(&[i as i32]))? as u8;
                        if sh.used_by_curr_pic_lt_flag[i] != 0 {
                            num_pic_total_curr += 1;
                        }
                    }
                    let delta_poc_msb_present_flag =
                        tr.ub(1, "delta_poc_msb_present_flag[i]", &subs(&[i as i32]))?;
                    if delta_poc_msb_present_flag != 0 {
                        tr.ue(
                            "delta_poc_msb_cycle_lt[i]",
                            &subs(&[i as i32]),
                            0,
                            u32::MAX - 1,
                        )?;
                    }
                }
            }

            if sps.sps_temporal_mvp_enabled_flag != 0 {
                sh.slice_temporal_mvp_enabled_flag = tr.flag("slice_temporal_mvp_enabled_flag")?;
            } else {
                sh.slice_temporal_mvp_enabled_flag = 0;
            }

            if pps.pps_curr_pic_ref_enabled_flag != 0 {
                num_pic_total_curr += 1;
            }
        }

        if sps.sample_adaptive_offset_enabled_flag != 0 {
            slice_sao_luma_flag = tr.flag("slice_sao_luma_flag")?;
            if sps.separate_colour_plane_flag == 0 && sps.chroma_format_idc != 0 {
                slice_sao_chroma_flag = tr.flag("slice_sao_chroma_flag")?;
            } else {
                slice_sao_chroma_flag = 0;
            }
        } else {
            slice_sao_luma_flag = 0;
            slice_sao_chroma_flag = 0;
        }

        if sh.slice_type == crate::h265_cbs::HEVC_SLICE_P
            || sh.slice_type == crate::h265_cbs::HEVC_SLICE_B
        {
            let num_ref_idx_active_override_flag = tr.flag("num_ref_idx_active_override_flag")?;
            if num_ref_idx_active_override_flag != 0 {
                sh.num_ref_idx_l0_active_minus1 =
                    tr.ue("num_ref_idx_l0_active_minus1", &[], 0, 14)? as u8;
                if sh.slice_type == crate::h265_cbs::HEVC_SLICE_B {
                    sh.num_ref_idx_l1_active_minus1 =
                        tr.ue("num_ref_idx_l1_active_minus1", &[], 0, 14)? as u8;
                } else {
                    sh.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
                }
            } else {
                sh.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
                sh.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
            }

            if pps.lists_modification_present_flag != 0 && num_pic_total_curr > 1 {
                h265_ref_pic_lists_modification(tr, &mut sh, num_pic_total_curr)?;
            }

            if sh.slice_type == crate::h265_cbs::HEVC_SLICE_B {
                let _mvd_l1_zero_flag = tr.flag("mvd_l1_zero_flag")?;
            }
            if pps.cabac_init_present_flag != 0 {
                let _cabac_init_flag = tr.flag("cabac_init_flag")?;
            }
            if sh.slice_temporal_mvp_enabled_flag != 0 {
                if sh.slice_type == crate::h265_cbs::HEVC_SLICE_B {
                    sh.collocated_from_l0_flag = tr.flag("collocated_from_l0_flag")?;
                } else {
                    sh.collocated_from_l0_flag = 1;
                }
                if sh.collocated_from_l0_flag != 0 {
                    if sh.num_ref_idx_l0_active_minus1 > 0 {
                        tr.ue("collocated_ref_idx", &[], 0, u32::from(sh.num_ref_idx_l0_active_minus1))?;
                    }
                } else if sh.num_ref_idx_l1_active_minus1 > 0 {
                    tr.ue("collocated_ref_idx", &[], 0, u32::from(sh.num_ref_idx_l1_active_minus1))?;
                }
            }

            if (pps.weighted_pred_flag != 0
                && sh.slice_type == crate::h265_cbs::HEVC_SLICE_P)
                || (pps.weighted_bipred_flag != 0
                    && sh.slice_type == crate::h265_cbs::HEVC_SLICE_B)
            {
                h265_pred_weight_table(tr, &mut sh, &sps)?;
            }

            let _five_minus_max_num_merge_cand = tr.ue("five_minus_max_num_merge_cand", &[], 0, 4)?;
            if st.sps_mv_resolution_control_idc[pps.pps_seq_parameter_set_id as usize] == 2 {
                let _use_integer_mv_flag = tr.flag("use_integer_mv_flag")?;
            }
        }

        let slice_qp_delta_range_min = -6i32 * i32::from(sps.bit_depth_luma_minus8)
            - (i32::from(pps.init_qp_minus26) + 26);
        let slice_qp_delta_range_max = 51 - (i32::from(pps.init_qp_minus26) + 26);
        let _slice_qp_delta = tr.se(
            "slice_qp_delta",
            &[],
            slice_qp_delta_range_min,
            slice_qp_delta_range_max,
        )?;
        if pps.pps_slice_chroma_qp_offsets_present_flag != 0 {
            let _slice_cb_qp_offset = tr.se("slice_cb_qp_offset", &[], -12, 12)?;
            let _slice_cr_qp_offset = tr.se("slice_cr_qp_offset", &[], -12, 12)?;
        }
        if pps.pps_slice_act_qp_offsets_present_flag != 0 {
            let _slice_act_y_qp_offset = tr.se(
                "slice_act_y_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_y_qp_offset_plus5) - 5),
                12 - (i32::from(pps.pps_act_y_qp_offset_plus5) - 5),
            )?;
            let _slice_act_cb_qp_offset = tr.se(
                "slice_act_cb_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_cb_qp_offset_plus5) - 5),
                12 - (i32::from(pps.pps_act_cb_qp_offset_plus5) - 5),
            )?;
            let _slice_act_cr_qp_offset = tr.se(
                "slice_act_cr_qp_offset",
                &[],
                -12 - (i32::from(pps.pps_act_cr_qp_offset_plus3) - 3),
                12 - (i32::from(pps.pps_act_cr_qp_offset_plus3) - 3),
            )?;
        }
        if pps.chroma_qp_offset_list_enabled_flag != 0 {
            let _cu_chroma_qp_offset_enabled_flag = tr.flag("cu_chroma_qp_offset_enabled_flag")?;
        }

        let deblocking_filter_override_flag =
            if pps.deblocking_filter_override_enabled_flag != 0 {
                tr.flag("deblocking_filter_override_flag")?
            } else {
                0
            };
        let slice_deblocking_filter_disabled_flag;
        if deblocking_filter_override_flag != 0 {
            slice_deblocking_filter_disabled_flag =
                tr.flag("slice_deblocking_filter_disabled_flag")?;
            if slice_deblocking_filter_disabled_flag == 0 {
                let _slice_beta_offset_div2 = tr.se("slice_beta_offset_div2", &[], -6, 6)?;
                let _slice_tc_offset_div2 = tr.se("slice_tc_offset_div2", &[], -6, 6)?;
            }
        } else {
            slice_deblocking_filter_disabled_flag = pps.pps_deblocking_filter_disabled_flag;
        }
        let sao_flags = slice_sao_luma_flag | slice_sao_chroma_flag;
        if pps.pps_loop_filter_across_slices_enabled_flag != 0
            && (sao_flags != 0 || slice_deblocking_filter_disabled_flag == 0)
        {
            let _slice_loop_filter_across_slices_enabled_flag =
                tr.flag("slice_loop_filter_across_slices_enabled_flag")?;
        }
    }

    if pps.tiles_enabled_flag != 0 || pps.entropy_coding_sync_enabled_flag != 0 {
        let num_entry_point_offsets_limit = if pps.tiles_enabled_flag == 0
            && pps.entropy_coding_sync_enabled_flag != 0
        {
            pic_height_in_ctbs_y - 1
        } else if pps.tiles_enabled_flag != 0 && pps.entropy_coding_sync_enabled_flag == 0 {
            (u32::from(pps.num_tile_columns_minus1) + 1) * (u32::from(pps.num_tile_rows_minus1) + 1)
        } else {
            (u32::from(pps.num_tile_columns_minus1) + 1) * pic_height_in_ctbs_y - 1
        };
        sh.num_entry_point_offsets =
            tr.ue("num_entry_point_offsets", &[], 0, num_entry_point_offsets_limit)?;

        if sh.num_entry_point_offsets > 0 {
            sh.offset_len_minus1 = tr.ue("offset_len_minus1", &[], 0, 31)?;
            for i in 0..sh.num_entry_point_offsets as usize {
                tr.ub(
                    sh.offset_len_minus1 as i32 + 1,
                    "entry_point_offset_minus1[i]",
                    &subs(&[i as i32]),
                )?;
            }
        }
    }

    if pps.slice_segment_header_extension_present_flag != 0 {
        sh.slice_segment_header_extension_length =
            tr.ue("slice_segment_header_extension_length", &[], 0, 256)?;
        for i in 0..sh.slice_segment_header_extension_length as usize {
            tr.u(
                8,
                "slice_segment_header_extension_data_byte[i]",
                &subs(&[i as i32]),
                0x00,
                0xff,
            )?;
        }
    }

    tr.fixed(1, "alignment_bit_equal_to_one", 1)?;
    while tr.byte_alignment() != 0 {
        tr.fixed(1, "alignment_bit_equal_to_zero", 0)?;
    }

    Ok(())
}

fn h265_vps(tr: &mut Tr, st: &mut H265State) -> Result<(), i32> {
    let mut v = crate::h265_cbs::H265RawVps::default();

    tr.header("Video Parameter Set");

    h265_nal_unit_header(tr, &mut v.nal_unit_header, HEVC_NAL_VPS as i32)?;

    v.vps_video_parameter_set_id = tr.ub(4, "vps_video_parameter_set_id", &[])? as u8;

    v.vps_base_layer_internal_flag = tr.flag("vps_base_layer_internal_flag")?;
    v.vps_base_layer_available_flag = tr.flag("vps_base_layer_available_flag")?;
    v.vps_max_layers_minus1 = tr.u(
        6,
        "vps_max_layers_minus1",
        &[],
        0,
        HEVC_MAX_LAYERS as u32 - 1,
    )? as u8;
    v.vps_max_sub_layers_minus1 = tr.u(
        3,
        "vps_max_sub_layers_minus1",
        &[],
        0,
        HEVC_MAX_SUB_LAYERS as u32 - 1,
    )? as u8;
    v.vps_temporal_id_nesting_flag = tr.flag("vps_temporal_id_nesting_flag")?;

    if v.vps_max_sub_layers_minus1 == 0 && v.vps_temporal_id_nesting_flag != 1 {
        tr.lines.push(
            "Invalid stream: vps_temporal_id_nesting_flag must be 1 if vps_max_sub_layers_minus1 is 0."
                .to_owned(),
        );
        return Err(AVERROR_INVALIDDATA);
    }

    tr.fixed(16, "vps_reserved_0xffff_16bits", 0xffff)?;

    h265_profile_tier_level(
        tr,
        &mut v.profile_tier_level,
        true,
        v.vps_max_sub_layers_minus1,
    )?;

    v.vps_sub_layer_ordering_info_present_flag =
        tr.flag("vps_sub_layer_ordering_info_present_flag")?;
    let start = if v.vps_sub_layer_ordering_info_present_flag != 0 {
        0
    } else {
        v.vps_max_sub_layers_minus1 as usize
    };
    for i in start..=v.vps_max_sub_layers_minus1 as usize {
        v.vps_max_dec_pic_buffering_minus1[i] = tr.ue(
            "vps_max_dec_pic_buffering_minus1[i]",
            &subs(&[i as i32]),
            0,
            HEVC_MAX_DPB_SIZE as u32 - 1,
        )? as u8;
        v.vps_max_num_reorder_pics[i] = tr.ue(
            "vps_max_num_reorder_pics[i]",
            &subs(&[i as i32]),
            0,
            u32::from(v.vps_max_dec_pic_buffering_minus1[i]),
        )? as u8;
        v.vps_max_latency_increase_plus1[i] = tr.ue(
            "vps_max_latency_increase_plus1[i]",
            &subs(&[i as i32]),
            0,
            u32::MAX - 1,
        )?;
    }

    v.vps_max_layer_id = tr.u(6, "vps_max_layer_id", &[], 0, HEVC_MAX_LAYERS as u32 - 1)? as u8;
    v.vps_num_layer_sets_minus1 = tr.ue(
        "vps_num_layer_sets_minus1",
        &[],
        0,
        HEVC_MAX_LAYER_SETS as u32 - 1,
    )? as u16;
    v.layer_id_included_flag =
        vec![vec![0u8; v.vps_max_layer_id as usize + 1]; v.vps_num_layer_sets_minus1 as usize + 1];
    for i in 1..=v.vps_num_layer_sets_minus1 as usize {
        for j in 0..=v.vps_max_layer_id as usize {
            v.layer_id_included_flag[i][j] = tr.ub(
                1,
                "layer_id_included_flag[i][j]",
                &subs(&[i as i32, j as i32]),
            )? as u8;
        }
    }

    v.vps_timing_info_present_flag = tr.flag("vps_timing_info_present_flag")?;
    if v.vps_timing_info_present_flag != 0 {
        v.vps_num_units_in_tick = tr.u(32, "vps_num_units_in_tick", &[], 1, u32::MAX)?;
        v.vps_time_scale = tr.u(32, "vps_time_scale", &[], 1, u32::MAX)?;
        v.vps_poc_proportional_to_timing_flag = tr.flag("vps_poc_proportional_to_timing_flag")?;
        if v.vps_poc_proportional_to_timing_flag != 0 {
            v.vps_num_ticks_poc_diff_one_minus1 =
                tr.ue("vps_num_ticks_poc_diff_one_minus1", &[], 0, u32::MAX - 1)?;
        }
        v.vps_num_hrd_parameters = tr.ue(
            "vps_num_hrd_parameters",
            &[],
            0,
            u32::from(v.vps_num_layer_sets_minus1) + 1,
        )? as u16;
        v.hrd_layer_set_idx = vec![0u16; v.vps_num_hrd_parameters as usize];
        v.cprms_present_flag = vec![0u8; v.vps_num_hrd_parameters as usize];
        v.hrd_parameters = vec![
            crate::h265_cbs::H265RawHrdParameters::default();
            v.vps_num_hrd_parameters as usize
        ];
        for i in 0..v.vps_num_hrd_parameters as usize {
            let min = if v.vps_base_layer_internal_flag != 0 {
                0
            } else {
                1
            };
            v.hrd_layer_set_idx[i] = tr.ue(
                "hrd_layer_set_idx[i]",
                &subs(&[i as i32]),
                min,
                u32::from(v.vps_num_layer_sets_minus1),
            )? as u16;
            if i > 0 {
                v.cprms_present_flag[i] =
                    tr.ub(1, "cprms_present_flag[i]", &subs(&[i as i32]))? as u8;
            } else {
                v.cprms_present_flag[0] = 1;
            }

            let mut hrd = std::mem::take(&mut v.hrd_parameters[i]);
            h265_hrd_parameters(
                tr,
                &mut hrd,
                v.cprms_present_flag[i] != 0,
                v.vps_max_sub_layers_minus1,
            )?;
            v.hrd_parameters[i] = hrd;
        }
    }

    v.vps_extension_flag = tr.flag("vps_extension_flag")?;
    if v.vps_extension_flag != 0 {
        h265_extension_data(tr)?;
    }

    h265_rbsp_trailing_bits(tr)?;

    st.replace_vps(v.vps_video_parameter_set_id as usize, Box::new(v));
    Ok(())
}

fn h265_aud(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Access Unit Delimiter");
    let mut header = crate::h265_cbs::H265RawNalUnitHeader::default();
    h265_nal_unit_header(tr, &mut header, HEVC_NAL_AUD as i32)?;
    let _pic_type = tr.u(3, "pic_type", &[], 0, 2)?;
    h265_rbsp_trailing_bits(tr)
}

fn h265_filler(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Filler Data");
    let mut header = crate::h265_cbs::H265RawNalUnitHeader::default();
    h265_nal_unit_header(tr, &mut header, HEVC_NAL_FD_NUT as i32)?;
    while tr.show_bits(8) == 0xff {
        tr.fixed(8, "ff_byte", 0xff)?;
    }
    h265_rbsp_trailing_bits(tr)
}

// ---------------------------------------------------------------------------
// HEVC state / unit dispatch
// ---------------------------------------------------------------------------

/// HEVC CBS state shared between units (`CodedBitstreamH265Context`).
#[derive(Clone, Debug)]
struct H265State {
    vps: [Option<Box<crate::h265_cbs::H265RawVps>>; HEVC_MAX_VPS_COUNT],
    sps: [Option<Box<crate::h265_cbs::H265RawSps>>; HEVC_MAX_SPS_COUNT],
    pps: [Option<Box<H265Pps>>; HEVC_MAX_PPS_COUNT],
    active_vps: Option<usize>,
    active_sps: Option<usize>,
    active_pps: Option<usize>,
    /// Parsed short-term reference picture sets of each SPS (kept for the
    /// slice segment header).
    sps_st_rps: [Vec<StRps>; HEVC_MAX_SPS_COUNT],
    /// `motion_vector_resolution_control_idc` of each SPS (SCC extension).
    sps_mv_resolution_control_idc: [u8; HEVC_MAX_SPS_COUNT],
    mp4: bool,
    nal_length_size: usize,
}

impl Default for H265State {
    fn default() -> Self {
        Self {
            vps: std::array::from_fn(|_| None),
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
            active_vps: None,
            active_sps: None,
            active_pps: None,
            sps_st_rps: std::array::from_fn(|_| Vec::new()),
            sps_mv_resolution_control_idc: [0; HEVC_MAX_SPS_COUNT],
            mp4: false,
            nal_length_size: 0,
        }
    }
}

impl H265State {
    fn replace_vps(&mut self, id: usize, vps: Box<crate::h265_cbs::H265RawVps>) {
        if self.active_vps == Some(id) {
            self.active_vps = None;
        }
        self.vps[id] = Some(vps);
    }

    fn replace_sps(&mut self, id: usize, sps: Box<crate::h265_cbs::H265RawSps>) {
        if self.active_sps == Some(id) {
            self.active_sps = None;
        }
        self.sps[id] = Some(sps);
    }

    fn replace_pps(&mut self, id: usize, pps: Box<H265Pps>) {
        if self.active_pps == Some(id) {
            self.active_pps = None;
        }
        self.pps[id] = Some(pps);
    }

    /// `cbs_h265_read_nal_unit` for the unit types this subset decomposes.
    fn read_unit(
        &mut self,
        index: usize,
        unit: &crate::h265_cbs::HevcNalUnit,
    ) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = match unit.type_ {
            HEVC_NAL_VPS => h265_vps(&mut tr, self),
            HEVC_NAL_SPS => h265_sps(&mut tr, self),
            HEVC_NAL_PPS => h265_pps(&mut tr, self),
            HEVC_NAL_AUD => h265_aud(&mut tr),
            HEVC_NAL_FD_NUT => h265_filler(&mut tr),
            t if t <= 31 || (16..=21).contains(&t) => h265_slice_segment_header(&mut tr, self),
            // SEI is not decomposed by this subset (documented limit):
            // nothing is traced for it.
            _ => {
                let _ = index;
                Ok(())
            }
        };
        (result, tr.lines)
    }
}

// ---------------------------------------------------------------------------
// MPEG-2 (cbs_mpeg2_syntax_template.c, READ side)
// ---------------------------------------------------------------------------

const MPEG2_START_PICTURE: u8 = 0x00;
const MPEG2_START_SLICE_MAX: u8 = 0xaf;
const MPEG2_START_USER_DATA: u8 = 0xb2;
const MPEG2_START_SEQUENCE_HEADER: u8 = 0xb3;
const MPEG2_START_EXTENSION: u8 = 0xb5;
const MPEG2_START_SEQUENCE_END: u8 = 0xb7;
const MPEG2_START_GROUP: u8 = 0xb8;

const MPEG2_EXTENSION_SEQUENCE: u32 = 0x1;
const MPEG2_EXTENSION_SEQUENCE_DISPLAY: u32 = 0x2;
const MPEG2_EXTENSION_QUANT_MATRIX: u32 = 0x3;
const MPEG2_EXTENSION_PICTURE_DISPLAY: u32 = 0x7;
const MPEG2_EXTENSION_PICTURE_CODING: u32 = 0x8;

/// `CodedBitstreamMPEG2Context`.
#[derive(Clone, Debug, Default)]
struct Mpeg2State {
    horizontal_size: u16,
    vertical_size: u16,
    scalable: u8,
    scalable_mode: u8,
    progressive_sequence: u8,
    number_of_frame_centre_offsets: u8,
}

/// `ui(width, name)`: simple unsigned read.
fn mpeg2_ui(tr: &mut Tr, width: i32, name: &str) -> Result<u32, i32> {
    tr.u(width, name, &[], 0, u32::MAX)
}

/// `uir(width, name)`.
fn mpeg2_uir(tr: &mut Tr, width: i32, name: &str) -> Result<u32, i32> {
    tr.u(width, name, &[], 1, max_uint_bits(width))
}

/// `uis(width, name, subs, ...)`.
fn mpeg2_uis(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<u32, i32> {
    tr.u(width, name, subs, 0, max_uint_bits(width))
}

/// `uirs(width, name, subs, ...)`.
fn mpeg2_uirs(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<u32, i32> {
    tr.u(width, name, subs, 1, max_uint_bits(width))
}

/// `sis(width, name, subs, ...)`.
fn mpeg2_sis(tr: &mut Tr, width: i32, name: &str, subs: &[i32]) -> Result<i32, i32> {
    tr.i(
        width,
        name,
        subs,
        -(1i32 << (width - 1)),
        (1i32 << (width - 1)) - 1,
    )
}

fn mpeg2_marker_bit(tr: &mut Tr) -> Result<(), i32> {
    tr.fixed(1, "marker_bit", 1)
}

fn mpeg2_sequence_header(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Sequence Header");

    let _ = mpeg2_ui(tr, 8, "sequence_header_code")?;

    let horizontal_size_value = mpeg2_uir(tr, 12, "horizontal_size_value")? as u16;
    let vertical_size_value = mpeg2_uir(tr, 12, "vertical_size_value")? as u16;

    st.horizontal_size = horizontal_size_value;
    st.vertical_size = vertical_size_value;

    let _ = mpeg2_uir(tr, 4, "aspect_ratio_information")?;
    let _ = mpeg2_uir(tr, 4, "frame_rate_code")?;
    let _ = mpeg2_ui(tr, 18, "bit_rate_value")?;

    mpeg2_marker_bit(tr)?;

    let _ = mpeg2_ui(tr, 10, "vbv_buffer_size_value")?;
    let _ = mpeg2_ui(tr, 1, "constrained_parameters_flag")?;

    let load_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_intra_quantiser_matrix")?;
    if load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_non_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_non_intra_quantiser_matrix")?;
    if load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    Ok(())
}

fn mpeg2_user_data(tr: &mut Tr) -> Result<(), i32> {
    tr.header("User Data");

    let _ = mpeg2_ui(tr, 8, "user_data_start_code")?;

    let k = tr.bits_left();
    debug_assert!(k % 8 == 0);
    let user_data_length = k / 8;

    for k in 0..user_data_length {
        let _ = mpeg2_uis(tr, 8, "user_data[k]", &subs(&[k]))?;
    }

    Ok(())
}

fn mpeg2_sequence_extension(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Sequence Extension");

    let _ = mpeg2_ui(tr, 8, "profile_and_level_indication")?;
    let progressive_sequence = mpeg2_ui(tr, 1, "progressive_sequence")?;
    let _ = mpeg2_ui(tr, 2, "chroma_format")?;
    let horizontal_size_extension = mpeg2_ui(tr, 2, "horizontal_size_extension")?;
    let vertical_size_extension = mpeg2_ui(tr, 2, "vertical_size_extension")?;

    st.horizontal_size = (st.horizontal_size & 0xfff) | ((horizontal_size_extension as u16) << 12);
    st.vertical_size = (st.vertical_size & 0xfff) | ((vertical_size_extension as u16) << 12);
    st.progressive_sequence = progressive_sequence as u8;

    let _ = mpeg2_ui(tr, 12, "bit_rate_extension")?;
    mpeg2_marker_bit(tr)?;
    let _ = mpeg2_ui(tr, 8, "vbv_buffer_size_extension")?;
    let _ = mpeg2_ui(tr, 1, "low_delay")?;
    let _ = mpeg2_ui(tr, 2, "frame_rate_extension_n")?;
    let _ = mpeg2_ui(tr, 5, "frame_rate_extension_d")?;

    Ok(())
}

fn mpeg2_sequence_display_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence Display Extension");

    let _ = mpeg2_ui(tr, 3, "video_format")?;

    let colour_description = mpeg2_ui(tr, 1, "colour_description")?;
    if colour_description != 0 {
        // READ_AND_PATCH: a zero value is patched to 2 with a warning.
        let colour_primaries = mpeg2_ui(tr, 8, "colour_primaries")?;
        if colour_primaries == 0 {
            tr.lines.push(
                "colour_primaries in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
        let transfer_characteristics = mpeg2_ui(tr, 8, "transfer_characteristics")?;
        if transfer_characteristics == 0 {
            tr.lines.push(
                "transfer_characteristics in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
        let matrix_coefficients = mpeg2_ui(tr, 8, "matrix_coefficients")?;
        if matrix_coefficients == 0 {
            tr.lines.push(
                "matrix_coefficients in a sequence display extension had the invalid value 0. Setting it to 2 (meaning unknown) instead."
                    .to_owned(),
            );
        }
    }

    let _ = mpeg2_ui(tr, 14, "display_horizontal_size")?;
    mpeg2_marker_bit(tr)?;
    let _ = mpeg2_ui(tr, 14, "display_vertical_size")?;

    Ok(())
}

fn mpeg2_group_of_pictures_header(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Group of Pictures Header");

    let _ = mpeg2_ui(tr, 8, "group_start_code")?;

    let _ = mpeg2_ui(tr, 25, "time_code")?;
    let _ = mpeg2_ui(tr, 1, "closed_gop")?;
    let _ = mpeg2_ui(tr, 1, "broken_link")?;

    Ok(())
}

fn mpeg2_extra_information(tr: &mut Tr, element_name: &str, marker_name: &str) -> Result<(), i32> {
    // C: for (k = 0; nextbits(1, 1, bit); k++) skip_bits(rw, 1 + 8);
    let start = tr.gb.clone_ctx();
    let mut k = 0usize;
    while tr.bits_left() >= 1 && tr.show_bits(1) == 1 {
        tr.gb.skip_bits(1 + 8);
        k += 1;
    }
    tr.gb = start;

    for k in 0..k {
        tr.fixed(1, marker_name, 1)?;
        let _ = tr.u(8, element_name, &subs(&[k as i32]), 0, 255)?;
    }

    tr.fixed(1, marker_name, 0)?;

    Ok(())
}

fn mpeg2_picture_header(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Picture Header");

    let _ = mpeg2_ui(tr, 8, "picture_start_code")?;

    let _ = mpeg2_ui(tr, 10, "temporal_reference")?;
    let picture_coding_type = mpeg2_uir(tr, 3, "picture_coding_type")?;
    let _ = mpeg2_ui(tr, 16, "vbv_delay")?;

    if picture_coding_type == 2 || picture_coding_type == 3 {
        let _ = mpeg2_ui(tr, 1, "full_pel_forward_vector")?;
        let _ = mpeg2_ui(tr, 3, "forward_f_code")?;
    }

    if picture_coding_type == 3 {
        let _ = mpeg2_ui(tr, 1, "full_pel_backward_vector")?;
        let _ = mpeg2_ui(tr, 3, "backward_f_code")?;
    }

    mpeg2_extra_information(tr, "extra_information_picture[k]", "extra_bit_picture")?;

    Ok(())
}

fn mpeg2_picture_coding_extension(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Picture Coding Extension");

    for i in 0..2 {
        for j in 0..2 {
            let _ = mpeg2_uirs(tr, 4, "f_code[i][j]", &subs(&[i, j]))?;
        }
    }

    let _ = mpeg2_ui(tr, 2, "intra_dc_precision")?;
    let picture_structure = mpeg2_ui(tr, 2, "picture_structure")?;
    let top_field_first = mpeg2_ui(tr, 1, "top_field_first")?;
    let _ = mpeg2_ui(tr, 1, "frame_pred_frame_dct")?;
    let _ = mpeg2_ui(tr, 1, "concealment_motion_vectors")?;
    let _ = mpeg2_ui(tr, 1, "q_scale_type")?;
    let _ = mpeg2_ui(tr, 1, "intra_vlc_format")?;
    let _ = mpeg2_ui(tr, 1, "alternate_scan")?;
    let repeat_first_field = mpeg2_ui(tr, 1, "repeat_first_field")?;
    let _ = mpeg2_ui(tr, 1, "chroma_420_type")?;
    let _ = mpeg2_ui(tr, 1, "progressive_frame")?;

    if st.progressive_sequence != 0 {
        if repeat_first_field != 0 {
            st.number_of_frame_centre_offsets = if top_field_first != 0 { 3 } else { 2 };
        } else {
            st.number_of_frame_centre_offsets = 1;
        }
    } else if picture_structure == 1 || picture_structure == 2 {
        // Top field or bottom field.
        st.number_of_frame_centre_offsets = 1;
    } else {
        st.number_of_frame_centre_offsets = if repeat_first_field != 0 { 3 } else { 2 };
    }

    let composite_display_flag = mpeg2_ui(tr, 1, "composite_display_flag")?;
    if composite_display_flag != 0 {
        let _ = mpeg2_ui(tr, 1, "v_axis")?;
        let _ = mpeg2_ui(tr, 3, "field_sequence")?;
        let _ = mpeg2_ui(tr, 1, "sub_carrier")?;
        let _ = mpeg2_ui(tr, 7, "burst_amplitude")?;
        let _ = mpeg2_ui(tr, 8, "sub_carrier_phase")?;
    }

    Ok(())
}

fn mpeg2_quant_matrix_extension(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Quant Matrix Extension");

    let load_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_intra_quantiser_matrix")?;
    if load_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_non_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_non_intra_quantiser_matrix")?;
    if load_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_chroma_intra_quantiser_matrix = mpeg2_ui(tr, 1, "load_chroma_intra_quantiser_matrix")?;
    if load_chroma_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    let load_chroma_non_intra_quantiser_matrix =
        mpeg2_ui(tr, 1, "load_chroma_non_intra_quantiser_matrix")?;
    if load_chroma_non_intra_quantiser_matrix != 0 {
        for i in 0..64 {
            let _ = mpeg2_uirs(tr, 8, "chroma_non_intra_quantiser_matrix[i]", &subs(&[i]))?;
        }
    }

    Ok(())
}

fn mpeg2_picture_display_extension(tr: &mut Tr, st: &Mpeg2State) -> Result<(), i32> {
    tr.header("Picture Display Extension");

    for i in 0..st.number_of_frame_centre_offsets as usize {
        let _ = mpeg2_sis(
            tr,
            16,
            "frame_centre_horizontal_offset[i]",
            &subs(&[i as i32]),
        )?;
        mpeg2_marker_bit(tr)?;
        let _ = mpeg2_sis(
            tr,
            16,
            "frame_centre_vertical_offset[i]",
            &subs(&[i as i32]),
        )?;
        mpeg2_marker_bit(tr)?;
    }

    Ok(())
}

fn mpeg2_extension_data(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Extension Data");

    let _ = mpeg2_ui(tr, 8, "extension_start_code")?;
    let extension_start_code_identifier = mpeg2_ui(tr, 4, "extension_start_code_identifier")?;

    match extension_start_code_identifier {
        MPEG2_EXTENSION_SEQUENCE => mpeg2_sequence_extension(tr, st),
        MPEG2_EXTENSION_SEQUENCE_DISPLAY => mpeg2_sequence_display_extension(tr),
        MPEG2_EXTENSION_QUANT_MATRIX => mpeg2_quant_matrix_extension(tr),
        MPEG2_EXTENSION_PICTURE_DISPLAY => mpeg2_picture_display_extension(tr, st),
        MPEG2_EXTENSION_PICTURE_CODING => mpeg2_picture_coding_extension(tr, st),
        id => {
            tr.lines.push(format!("Extension ID {id} not supported."));
            Err(AVERROR_PATCHWELCOME)
        }
    }
}

fn mpeg2_slice_header(tr: &mut Tr, st: &mut Mpeg2State) -> Result<(), i32> {
    tr.header("Slice Header");

    let _ = mpeg2_ui(tr, 8, "slice_vertical_position")?;

    if st.vertical_size > 2800 {
        let _ = mpeg2_ui(tr, 3, "slice_vertical_position_extension")?;
    }
    if st.scalable != 0 && st.scalable_mode == 0 {
        let _ = mpeg2_ui(tr, 7, "priority_breakpoint")?;
    }

    let _ = mpeg2_uir(tr, 5, "quantiser_scale_code")?;

    // nextbits(1, 1, current->slice_extension_flag)
    let slice_extension_flag = if tr.bits_left() >= 1 {
        tr.show_bits(1)
    } else {
        0
    };
    if slice_extension_flag == 1 {
        let _ = mpeg2_ui(tr, 1, "slice_extension_flag")?;
        let _ = mpeg2_ui(tr, 1, "intra_slice")?;
        let _ = mpeg2_ui(tr, 1, "slice_picture_id_enable")?;
        let _ = mpeg2_ui(tr, 6, "slice_picture_id")?;
    }

    mpeg2_extra_information(tr, "extra_information_slice[k]", "extra_bit_slice")?;

    Ok(())
}

fn mpeg2_sequence_end(tr: &mut Tr) -> Result<(), i32> {
    tr.header("Sequence End");
    let _ = mpeg2_ui(tr, 8, "sequence_end_code")?;
    Ok(())
}

impl Mpeg2State {
    /// `cbs_mpeg2_read_unit`.
    fn read_unit(&mut self, index: usize, unit: &Mpeg2UnitOurs) -> (Result<(), i32>, Vec<String>) {
        let mut tr = Tr::new(&unit.data);
        let result = if (0x01..=MPEG2_START_SLICE_MAX).contains(&unit.type_) {
            let r = mpeg2_slice_header(&mut tr, self);
            if r.is_ok() && tr.bits_left() == 0 {
                Err(AVERROR_INVALIDDATA)
            } else {
                r
            }
        } else {
            match unit.type_ {
                MPEG2_START_PICTURE => mpeg2_picture_header(&mut tr),
                MPEG2_START_USER_DATA => mpeg2_user_data(&mut tr),
                MPEG2_START_SEQUENCE_HEADER => mpeg2_sequence_header(&mut tr, self),
                MPEG2_START_EXTENSION => mpeg2_extension_data(&mut tr, self),
                MPEG2_START_GROUP => mpeg2_group_of_pictures_header(&mut tr),
                MPEG2_START_SEQUENCE_END => mpeg2_sequence_end(&mut tr),
                _ => {
                    tr.lines.push(format!(
                        "Decomposition unimplemented for unit {index} (type {}).",
                        unit.type_
                    ));
                    Ok(())
                }
            }
        };
        (result, tr.lines)
    }
}

/// One unit of the MPEG-2 fragment (start-code identifier + payload).
#[derive(Clone, Debug)]
struct Mpeg2UnitOurs {
    type_: u8,
    data: Vec<u8>,
}

/// `cbs_mpeg2_split_fragment`: splits a packet into start-code units.
fn mpeg2_split_fragment(data: &[u8]) -> Result<Vec<Mpeg2UnitOurs>, i32> {
    let end = data.len();
    let mut start_code: u32 = u32::MAX;
    let mut start = crate::extract_extradata::avpriv_find_start_code(data, 0, end, &mut start_code);
    if start_code >> 8 != 0x000001 {
        // No start code found.
        return Err(AVERROR_INVALIDDATA);
    }
    let mut units = Vec::new();
    loop {
        let unit_type = (start_code & 0xff) as u8;
        start_code = u32::MAX;
        let ident_pos = start.saturating_sub(1);
        let unit_end =
            crate::extract_extradata::avpriv_find_start_code(data, start, end, &mut start_code);
        let unit_size = if start_code >> 8 == 0x000001 {
            // Unit runs from the identifier to the beginning of the next
            // start code (including any padding zeroes).
            (unit_end - 4).saturating_sub(ident_pos)
        } else {
            unit_end.saturating_sub(ident_pos)
        };
        let unit_data = data[ident_pos.min(end)..(ident_pos + unit_size).min(end)].to_vec();
        units.push(Mpeg2UnitOurs {
            type_: unit_type,
            data: unit_data,
        });
        start = unit_end;
        if start_code >> 8 != 0x000001 {
            break;
        }
    }
    Ok(units)
}

#[cfg(test)]
mod tests {
    use rustmpeg_codec_core::codec_par::AVCodecParameters;

    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
        let mut hi: Option<u8> = None;
        for c in s.chars() {
            let v = match c {
                '0'..='9' => c as u8 - b'0',
                'a'..='f' => c as u8 - b'a' + 10,
                'A'..='F' => c as u8 - b'A' + 10,
                _ => continue,
            };
            match hi {
                None => hi = Some(v),
                Some(h) => {
                    out.push((h << 4) | v);
                    hi = None;
                }
            }
        }
        out
    }

    fn assert_lines(ours: &[String], expected: &[&str], what: &str) {
        assert_eq!(ours.len(), expected.len(), "{what}: line count");
        for (i, (a, b)) in expected.iter().zip(ours.iter()).enumerate() {
            assert_eq!(a, b, "{what}: line {i}");
        }
    }

    /// Oracle: `ffmpeg -loglevel trace -f h264 -i small.h264 -c copy
    /// -bsf:v trace_headers -f null -` for an H.264 (baseline) stream with
    /// AUD+SPS+PPS+SEI (user data unregistered)+filler+IDR.  The av_log
    /// prefix is removed and the packet timestamps/flags are the ones the
    /// CLI supplied to the bitstream filter.
    #[test]
    fn h264_trace_matches_oracle() {
        let extradata = hex(concat!(
            "000000016742c00ad91ec044000003000400000300c83c489920000000000168cb83cb2000"
        ));
        let packet_data = hex(concat!(
            "000000010910000000016742c00ad91ec044000003000400000300c83c4899200000000168cb83cb2000000001060512",
            "000102030405060708090a0b0c0d0e0f686980000000010cffff80000000016588840c7ec1d0241b3f0082a618af2342",
            "c8596bcec1bd1bbc7be0e256cc786af367573ac4527ede187cf9077ee0e0a2039a443d1d3a2e6d1cf447965378402209",
            "4400a2ae463285e291107de4a1deb40450cb8aeff9dcbc002f19e6a4a937d5a632c974122a6f55c8552d21e547f5b629",
            "e6a49ac15a"
        ));
        let expected: Vec<&str> = r#"Extradata
nal_unit_type: 7(SPS), nal_ref_idc: 3
nal_unit_type: 8(PPS), nal_ref_idc: 3
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00111 = 7
8           profile_idc                                          01000010 = 66
16          constraint_set0_flag                                        1 = 1
17          constraint_set1_flag                                        1 = 1
18          constraint_set2_flag                                        0 = 0
19          constraint_set3_flag                                        0 = 0
20          constraint_set4_flag                                        0 = 0
21          constraint_set5_flag                                        0 = 0
22          reserved_zero_2bits                                        00 = 0
24          level_idc                                            00001010 = 10
32          seq_parameter_set_id                                        1 = 0
33          log2_max_frame_num_minus4                                   1 = 0
34          pic_order_cnt_type                                        011 = 2
37          max_num_ref_frames                                      00100 = 3
42          gaps_in_frame_num_allowed_flag                              0 = 0
43          pic_width_in_mbs_minus1                                     1 = 0
44          pic_height_in_map_units_minus1                              1 = 0
45          frame_mbs_only_flag                                         1 = 1
46          direct_8x8_inference_flag                                   1 = 1
47          frame_cropping_flag                                         0 = 0
48          vui_parameters_present_flag                                 1 = 1
49          aspect_ratio_info_present_flag                              1 = 1
50          aspect_ratio_idc                                     00000001 = 1
58          overscan_info_present_flag                                  0 = 0
59          video_signal_type_present_flag                              0 = 0
60          chroma_loc_info_present_flag                                0 = 0
61          timing_info_present_flag                                    1 = 1
62          num_units_in_tick            00000000000000000000000000000001 = 1
94          time_scale                   00000000000000000000000000110010 = 50
126         fixed_frame_rate_flag                                       0 = 0
127         nal_hrd_parameters_present_flag                             0 = 0
128         vcl_hrd_parameters_present_flag                             0 = 0
129         pic_struct_present_flag                                     0 = 0
130         bitstream_restriction_flag                                  1 = 1
131         motion_vectors_over_pic_boundaries_flag                     1 = 1
132         max_bytes_per_pic_denom                                     1 = 0
133         max_bits_per_mb_denom                                       1 = 0
134         log2_max_mv_length_horizontal                         0001001 = 8
141         log2_max_mv_length_vertical                           0001001 = 8
148         max_num_reorder_frames                                      1 = 0
149         max_dec_frame_buffering                                 00100 = 3
154         rbsp_stop_one_bit                                           1 = 1
155         rbsp_alignment_zero_bit                                     0 = 0
156         rbsp_alignment_zero_bit                                     0 = 0
157         rbsp_alignment_zero_bit                                     0 = 0
158         rbsp_alignment_zero_bit                                     0 = 0
159         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           01000 = 8
8           pic_parameter_set_id                                        1 = 0
9           seq_parameter_set_id                                        1 = 0
10          entropy_coding_mode_flag                                    0 = 0
11          bottom_field_pic_order_in_frame_present_flag                0 = 0
12          num_slice_groups_minus1                                     1 = 0
13          num_ref_idx_l0_default_active_minus1                      011 = 2
16          num_ref_idx_l1_default_active_minus1                        1 = 0
17          weighted_pred_flag                                          0 = 0
18          weighted_bipred_idc                                        00 = 0
20          pic_init_qp_minus26                                     00111 = -3
25          pic_init_qs_minus26                                         1 = 0
26          chroma_qp_index_offset                                  00101 = -2
31          deblocking_filter_control_present_flag                      1 = 1
32          constrained_intra_pred_flag                                 0 = 0
33          redundant_pic_cnt_present_flag                              0 = 0
34          rbsp_stop_one_bit                                           1 = 1
35          rbsp_alignment_zero_bit                                     0 = 0
36          rbsp_alignment_zero_bit                                     0 = 0
37          rbsp_alignment_zero_bit                                     0 = 0
38          rbsp_alignment_zero_bit                                     0 = 0
39          rbsp_alignment_zero_bit                                     0 = 0
Packet: 197 bytes, key frame, no pts, dts 0, duration 48000.
nal_unit_type: 9(AUD), nal_ref_idc: 0
nal_unit_type: 7(SPS), nal_ref_idc: 3
nal_unit_type: 8(PPS), nal_ref_idc: 3
nal_unit_type: 6(SEI), nal_ref_idc: 0
nal_unit_type: 12(Filler data), nal_ref_idc: 0
nal_unit_type: 5(IDR), nal_ref_idc: 3
Access Unit Delimiter
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           01001 = 9
8           primary_pic_type                                          000 = 0
11          rbsp_stop_one_bit                                           1 = 1
12          rbsp_alignment_zero_bit                                     0 = 0
13          rbsp_alignment_zero_bit                                     0 = 0
14          rbsp_alignment_zero_bit                                     0 = 0
15          rbsp_alignment_zero_bit                                     0 = 0
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00111 = 7
8           profile_idc                                          01000010 = 66
16          constraint_set0_flag                                        1 = 1
17          constraint_set1_flag                                        1 = 1
18          constraint_set2_flag                                        0 = 0
19          constraint_set3_flag                                        0 = 0
20          constraint_set4_flag                                        0 = 0
21          constraint_set5_flag                                        0 = 0
22          reserved_zero_2bits                                        00 = 0
24          level_idc                                            00001010 = 10
32          seq_parameter_set_id                                        1 = 0
33          log2_max_frame_num_minus4                                   1 = 0
34          pic_order_cnt_type                                        011 = 2
37          max_num_ref_frames                                      00100 = 3
42          gaps_in_frame_num_allowed_flag                              0 = 0
43          pic_width_in_mbs_minus1                                     1 = 0
44          pic_height_in_map_units_minus1                              1 = 0
45          frame_mbs_only_flag                                         1 = 1
46          direct_8x8_inference_flag                                   1 = 1
47          frame_cropping_flag                                         0 = 0
48          vui_parameters_present_flag                                 1 = 1
49          aspect_ratio_info_present_flag                              1 = 1
50          aspect_ratio_idc                                     00000001 = 1
58          overscan_info_present_flag                                  0 = 0
59          video_signal_type_present_flag                              0 = 0
60          chroma_loc_info_present_flag                                0 = 0
61          timing_info_present_flag                                    1 = 1
62          num_units_in_tick            00000000000000000000000000000001 = 1
94          time_scale                   00000000000000000000000000110010 = 50
126         fixed_frame_rate_flag                                       0 = 0
127         nal_hrd_parameters_present_flag                             0 = 0
128         vcl_hrd_parameters_present_flag                             0 = 0
129         pic_struct_present_flag                                     0 = 0
130         bitstream_restriction_flag                                  1 = 1
131         motion_vectors_over_pic_boundaries_flag                     1 = 1
132         max_bytes_per_pic_denom                                     1 = 0
133         max_bits_per_mb_denom                                       1 = 0
134         log2_max_mv_length_horizontal                         0001001 = 8
141         log2_max_mv_length_vertical                           0001001 = 8
148         max_num_reorder_frames                                      1 = 0
149         max_dec_frame_buffering                                 00100 = 3
154         rbsp_stop_one_bit                                           1 = 1
155         rbsp_alignment_zero_bit                                     0 = 0
156         rbsp_alignment_zero_bit                                     0 = 0
157         rbsp_alignment_zero_bit                                     0 = 0
158         rbsp_alignment_zero_bit                                     0 = 0
159         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           01000 = 8
8           pic_parameter_set_id                                        1 = 0
9           seq_parameter_set_id                                        1 = 0
10          entropy_coding_mode_flag                                    0 = 0
11          bottom_field_pic_order_in_frame_present_flag                0 = 0
12          num_slice_groups_minus1                                     1 = 0
13          num_ref_idx_l0_default_active_minus1                      011 = 2
16          num_ref_idx_l1_default_active_minus1                        1 = 0
17          weighted_pred_flag                                          0 = 0
18          weighted_bipred_idc                                        00 = 0
20          pic_init_qp_minus26                                     00111 = -3
25          pic_init_qs_minus26                                         1 = 0
26          chroma_qp_index_offset                                  00101 = -2
31          deblocking_filter_control_present_flag                      1 = 1
32          constrained_intra_pred_flag                                 0 = 0
33          redundant_pic_cnt_present_flag                              0 = 0
34          rbsp_stop_one_bit                                           1 = 1
35          rbsp_alignment_zero_bit                                     0 = 0
36          rbsp_alignment_zero_bit                                     0 = 0
37          rbsp_alignment_zero_bit                                     0 = 0
38          rbsp_alignment_zero_bit                                     0 = 0
39          rbsp_alignment_zero_bit                                     0 = 0
Supplemental Enhancement Information
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           00110 = 6
8           last_payload_type_byte                               00000101 = 5
16          last_payload_size_byte                               00010010 = 18
User Data Unregistered
24          uuid_iso_iec_11578[0]                                00000000 = 0
32          uuid_iso_iec_11578[1]                                00000001 = 1
40          uuid_iso_iec_11578[2]                                00000010 = 2
48          uuid_iso_iec_11578[3]                                00000011 = 3
56          uuid_iso_iec_11578[4]                                00000100 = 4
64          uuid_iso_iec_11578[5]                                00000101 = 5
72          uuid_iso_iec_11578[6]                                00000110 = 6
80          uuid_iso_iec_11578[7]                                00000111 = 7
88          uuid_iso_iec_11578[8]                                00001000 = 8
96          uuid_iso_iec_11578[9]                                00001001 = 9
104         uuid_iso_iec_11578[10]                               00001010 = 10
112         uuid_iso_iec_11578[11]                               00001011 = 11
120         uuid_iso_iec_11578[12]                               00001100 = 12
128         uuid_iso_iec_11578[13]                               00001101 = 13
136         uuid_iso_iec_11578[14]                               00001110 = 14
144         uuid_iso_iec_11578[15]                               00001111 = 15
152         user_data_payload_byte[0]                            01101000 = 104
160         user_data_payload_byte[1]                            01101001 = 105
168         rbsp_stop_one_bit                                           1 = 1
169         rbsp_alignment_zero_bit                                     0 = 0
170         rbsp_alignment_zero_bit                                     0 = 0
171         rbsp_alignment_zero_bit                                     0 = 0
172         rbsp_alignment_zero_bit                                     0 = 0
173         rbsp_alignment_zero_bit                                     0 = 0
174         rbsp_alignment_zero_bit                                     0 = 0
175         rbsp_alignment_zero_bit                                     0 = 0
Filler Data
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                00 = 0
3           nal_unit_type                                           01100 = 12
8           ff_byte                                              11111111 = 255
16          ff_byte                                              11111111 = 255
24          rbsp_stop_one_bit                                           1 = 1
25          rbsp_alignment_zero_bit                                     0 = 0
26          rbsp_alignment_zero_bit                                     0 = 0
27          rbsp_alignment_zero_bit                                     0 = 0
28          rbsp_alignment_zero_bit                                     0 = 0
29          rbsp_alignment_zero_bit                                     0 = 0
30          rbsp_alignment_zero_bit                                     0 = 0
31          rbsp_alignment_zero_bit                                     0 = 0
Slice Header
0           forbidden_zero_bit                                          0 = 0
1           nal_ref_idc                                                11 = 3
3           nal_unit_type                                           00101 = 5
8           first_mb_in_slice                                           1 = 0
9           slice_type                                            0001000 = 7
16          pic_parameter_set_id                                        1 = 0
17          frame_num                                                0000 = 0
21          idr_pic_id                                                  1 = 0
22          no_output_of_prior_pics_flag                                0 = 0
23          long_term_reference_flag                                    0 = 0
24          slice_qp_delta                                      000011000 = 12
33          disable_deblocking_filter_idc                               1 = 0
34          slice_alpha_c0_offset_div2                                  1 = 0
35          slice_beta_offset_div2                                      1 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_H264,
            extradata,
            ..Default::default()
        };

        let mut pkt = AVPacket::new(&packet_data);
        pkt.flags = 1; // AV_PKT_FLAG_KEY
        pkt.dts = 0;
        pkt.duration = 48000;

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data(), "passthrough must be byte-identical");
        assert_eq!(out.dts, pkt.dts);

        assert_lines(bsf.log_lines(), &expected, "h264");
    }

    /// Oracle: `ffmpeg -loglevel trace -f hevc -i b_h265.h265 -c copy
    /// -bsf:v trace_headers -f null -`, split into the extradata trace
    /// (VPS+SPS) and the AUD+filler trace of the packet (the packet's PPS,
    /// SEI and IDR slice are outside the traced HEVC subset).
    #[test]
    fn h265_parameter_sets_and_aud_filler_match_oracle() {
        let extradata = hex(concat!(
            "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003",
            "001ea04208596566b932bc05a02000000300200000030321"
        ));
        let packet_data = hex(concat!("00000001460110000000014c01ff80"));
        let expected_extra: Vec<&str> = r#"Extradata
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00001 = 1
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       1 = 1
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00001 = 1
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       1 = 1
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                         00000100001 = 32
135         pic_height_in_luma_samples                        00000100001 = 32
146         conformance_window_flag                                     0 = 0
147         bit_depth_luma_minus8                                       1 = 0
148         bit_depth_chroma_minus8                                     1 = 0
149         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
154         sps_sub_layer_ordering_info_present_flag                    1 = 1
155         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
160         sps_max_num_reorder_pics[0]                               011 = 2
163         sps_max_latency_increase_plus1[0]                       00110 = 5
168         log2_min_luma_coding_block_size_minus3                      1 = 0
169         log2_diff_max_min_luma_coding_block_size                  011 = 2
172         log2_min_luma_transform_block_size_minus2                   1 = 0
173         log2_diff_max_min_luma_transform_block_size             00100 = 3
178         max_transform_hierarchy_depth_inter                         1 = 0
179         max_transform_hierarchy_depth_intra                         1 = 0
180         scaling_list_enabled_flag                                   0 = 0
181         amp_enabled_flag                                            0 = 0
182         sample_adaptive_offset_enabled_flag                         1 = 1
183         pcm_enabled_flag                                            0 = 0
184         num_short_term_ref_pic_sets                                 1 = 0
185         long_term_ref_pics_present_flag                             0 = 0
186         sps_temporal_mvp_enabled_flag                               1 = 1
187         strong_intra_smoothing_enabled_flag                         1 = 1
188         vui_parameters_present_flag                                 1 = 1
189         aspect_ratio_info_present_flag                              1 = 1
190         aspect_ratio_idc                                     00000001 = 1
198         overscan_info_present_flag                                  0 = 0
199         video_signal_type_present_flag                              1 = 1
200         video_format                                              101 = 5
203         video_full_range_flag                                       0 = 0
204         colour_description_present_flag                             0 = 0
205         chroma_loc_info_present_flag                                0 = 0
206         neutral_chroma_indication_flag                              0 = 0
207         field_seq_flag                                              0 = 0
208         frame_field_info_present_flag                               0 = 0
209         default_display_window_flag                                 0 = 0
210         vui_timing_info_present_flag                                1 = 1
211         vui_num_units_in_tick        00000000000000000000000000000001 = 1
243         vui_time_scale               00000000000000000000000000011001 = 25
275         vui_poc_proportional_to_timing_flag                         0 = 0
276         vui_hrd_parameters_present_flag                             0 = 0
277         bitstream_restriction_flag                                  0 = 0
278         sps_extension_present_flag                                  0 = 0
279         rbsp_stop_one_bit                                           1 = 1"#
            .lines()
            .collect();
        let expected_pkt: Vec<&str> = r#"Access Unit Delimiter
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100011 = 35
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pic_type                                                  000 = 0
19          rbsp_stop_one_bit                                           1 = 1
20          rbsp_alignment_zero_bit                                     0 = 0
21          rbsp_alignment_zero_bit                                     0 = 0
22          rbsp_alignment_zero_bit                                     0 = 0
23          rbsp_alignment_zero_bit                                     0 = 0
Filler Data
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100110 = 38
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          ff_byte                                              11111111 = 255
24          rbsp_stop_one_bit                                           1 = 1
25          rbsp_alignment_zero_bit                                     0 = 0
26          rbsp_alignment_zero_bit                                     0 = 0
27          rbsp_alignment_zero_bit                                     0 = 0
28          rbsp_alignment_zero_bit                                     0 = 0
29          rbsp_alignment_zero_bit                                     0 = 0
30          rbsp_alignment_zero_bit                                     0 = 0
31          rbsp_alignment_zero_bit                                     0 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_HEVC,
            extradata,
            ..Default::default()
        };

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        assert_lines(bsf.log_lines(), &expected_extra, "h265 extradata");

        let pkt = AVPacket::new(&packet_data);
        let out = bsf.filter(&pkt).unwrap().unwrap();
        assert_eq!(out.data(), pkt.data(), "passthrough must be byte-identical");

        // Skip the packet header line and the NAL split lines.
        let start = bsf
            .log_lines()
            .iter()
            .position(|l| l == "Access Unit Delimiter")
            .unwrap();
        let ours = &bsf.log_lines()[start..];
        assert_lines(ours, &expected_pkt, "h265 packet");
    }

    /// Oracle: `ffmpeg -loglevel trace -f mpegvideo -i small.m2v -c copy
    /// -bsf:v trace_headers -f null -` for a 32x32 two-frame MPEG-2 stream
    /// (sequence header/extension extradata; picture headers, picture
    /// coding extensions, slice headers and slice data in the packets).
    /// The av_log prefix is removed and the packet timestamps/flags are the
    /// ones the CLI supplied to the bitstream filter.
    #[test]
    fn mpeg2_trace_matches_oracle() {
        let extradata = hex(concat!("000001b302002013ffffe018000001b5148a00010000"));
        let packet0 = hex(concat!(
            "000001b302002013ffffe018000001b5148a00010000000001b80008004000000100000ffff8000001b58ffff3418000",
            "00010113f0c081f3e081fa601a00202803202882c984300bd218430d0c01312f7494181bd08280760551b92d042e90c2",
            "f14700dd2525057084f45d20400320400290044018940214006600d802e00bc06c016129201a80980a009d28e9c58de8",
            "e4328b250d1881b90dbb1d7d20103f4800c402f002d040fbe040fcd26806658d0034007bc01c00c031090de184201300",
            "3e2180c40744c40620343434944b2572193715d05240a93434bc840d6be50080076089fe2090010099ff77d48207d980",
            "16803100c801f16026010006203100d0985206b00c09a590b969728bc92d21894253f74f65b319500330060050017160",
            "8005e00f4040580ec300a8013803b006e1800d700dd203601890801b009901802021249998ae184cfcb0dd93bf0325a5",
            "2e76d7f5904002f0023004600f520274806600cc01e8067c840160180039013815018e289606468c40152cbd86b676cb",
            "6c3ab8103e8010010402f006402002800d4030260150108036018240c00c40a8424b00d0340764a413000fc959001413",
            "4b2ba0a21e462b17d0185b25250db482001d8227f88240040267fddf0b006400600170207ea802a004200b001e944b01",
            "3003f01d0600e89ac80c496512f10c610c980370c2686200a908b184d0285f2920609a520bd9f5f950207e0802400684",
            "c028020018930030010014219300740512826814210610921242263e4f0c42097bf2d3d92ebef4002d006201a802c007",
            "00800664c00c921842400188084011806000d7e260672c03501d006859403b018144d0de8e1bc00f8346f2171a05b165",
            "ecaf000000010213f50005e00f004e00d0103ef8103f140a00843006c1a5802d21809d081a516e0500332181501080e8",
            "b70c4a700a4074430c2c67e3503462764efaf9082001d8227f88240040267fddeac103ecc10015c01190c0624c018860",
            "1500785e2d21a1a80cc4302b83520636e330d01d62b2523764397903feb600200400410072008c0405a00400270079c0",
            "2a250de59340aece1bbfdb0c01d27ef99793b7cfaeb040fbe04003f004001980240d0076031040fd40280196495f1292",
            "0180686a3270c46470d4137237fd0a7d9cca0011003d00c8103f2b0013005c00dc0765001500c4009804201780ecb211",
            "372404e590d200dc84343030b25203300e98a42525253d3835becdf7bf62080076089fe2090010099ff77c10008001e8",
            "080017005c00a401e80661a016009803001d2004e031268c2cb0300500a060150d26964a0c4161a918523f1852129ecd",
            "b7f7d18100130103efc01b13004c054060007800f43434a0c423e0c261092fcbc9240217fc3f6257755700188207d400",
            "17002600cf24343001f80c4a218d250680e8844c19c9591fa80760540a179896cb41fb9978e081faa081f8a005a01980",
            "8406000e801f82001700c401a130343084184c0139340330c2c0c9480c0c00a5042c4c42467c539ecb67b5040fbe0070",
            "01786006800485802801313401080c000b006200cc033480c406189418054300334a00a725b8d00ab061340b21291a03",
            "748dc8c11e"
        ));
        let packet1 = hex(concat!(
            "000001000057fffb80000001b5811ff34180000001011298003f273af39ea0ff01a3c5be279ea65b0ea03a47388fd84b",
            "3adac007f00b7702076ca60bf01d222806ab3d4ba9801f8fc2f19829fac63403f00e4c51cee49b001fc01d0e671cc7f1",
            "47b6803de033e2dc0fbc01eb1982c14bff93a0000001021298780761d8791d80f5800fe28a2be4eea5390076c78f35d6",
            "cb86ac29b93c4999671aa1d3a8598204ac9c2cd6b6c3d6e47034ee2bb632a66003f8036023c8c7e445969747db0123ce",
            "577c2d996142da650b5ba839c9ec24c03c94cc03d0827be339ce71a454487e3b9ab0172879824950"
        ));
        let expected: Vec<&str> = r#"Extradata
Sequence Header
0           sequence_header_code                                 10110011 = 179
8           horizontal_size_value                            000000100000 = 32
20          vertical_size_value                              000000100000 = 32
32          aspect_ratio_information                                 0001 = 1
36          frame_rate_code                                          0011 = 3
40          bit_rate_value                             111111111111111111 = 262143
58          marker_bit                                                  1 = 1
59          vbv_buffer_size_value                              0000000011 = 3
69          constrained_parameters_flag                                 0 = 0
70          load_intra_quantiser_matrix                                 0 = 0
71          load_non_intra_quantiser_matrix                             0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          0001 = 1
Sequence Extension
12          profile_and_level_indication                         01001000 = 72
20          progressive_sequence                                        1 = 1
21          chroma_format                                              01 = 1
23          horizontal_size_extension                                  00 = 0
25          vertical_size_extension                                    00 = 0
27          bit_rate_extension                               000000000000 = 0
39          marker_bit                                                  1 = 1
40          vbv_buffer_size_extension                            00000000 = 0
48          low_delay                                                   0 = 0
49          frame_rate_extension_n                                     00 = 0
51          frame_rate_extension_d                                  00000 = 0
Packet: 1157 bytes, key frame, no pts, dts 0, duration 48000.
Sequence Header
0           sequence_header_code                                 10110011 = 179
8           horizontal_size_value                            000000100000 = 32
20          vertical_size_value                              000000100000 = 32
32          aspect_ratio_information                                 0001 = 1
36          frame_rate_code                                          0011 = 3
40          bit_rate_value                             111111111111111111 = 262143
58          marker_bit                                                  1 = 1
59          vbv_buffer_size_value                              0000000011 = 3
69          constrained_parameters_flag                                 0 = 0
70          load_intra_quantiser_matrix                                 0 = 0
71          load_non_intra_quantiser_matrix                             0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          0001 = 1
Sequence Extension
12          profile_and_level_indication                         01001000 = 72
20          progressive_sequence                                        1 = 1
21          chroma_format                                              01 = 1
23          horizontal_size_extension                                  00 = 0
25          vertical_size_extension                                    00 = 0
27          bit_rate_extension                               000000000000 = 0
39          marker_bit                                                  1 = 1
40          vbv_buffer_size_extension                            00000000 = 0
48          low_delay                                                   0 = 0
49          frame_rate_extension_n                                     00 = 0
51          frame_rate_extension_d                                  00000 = 0
Group of Pictures Header
0           group_start_code                                     10111000 = 184
8           time_code                           0000000000001000000000000 = 4096
33          closed_gop                                                  1 = 1
34          broken_link                                                 0 = 0
Picture Header
0           picture_start_code                                   00000000 = 0
8           temporal_reference                                 0000000000 = 0
18          picture_coding_type                                       001 = 1
21          vbv_delay                                    1111111111111111 = 65535
37          extra_bit_picture                                           0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          1000 = 8
Picture Coding Extension
12          f_code[0][0]                                             1111 = 15
16          f_code[0][1]                                             1111 = 15
20          f_code[1][0]                                             1111 = 15
24          f_code[1][1]                                             1111 = 15
28          intra_dc_precision                                         00 = 0
30          picture_structure                                          11 = 3
32          top_field_first                                             0 = 0
33          frame_pred_frame_dct                                        1 = 1
34          concealment_motion_vectors                                  0 = 0
35          q_scale_type                                                0 = 0
36          intra_vlc_format                                            0 = 0
37          alternate_scan                                              0 = 0
38          repeat_first_field                                          0 = 0
39          chroma_420_type                                             1 = 1
40          progressive_frame                                           1 = 1
41          composite_display_flag                                      0 = 0
Slice Header
0           slice_vertical_position                              00000001 = 1
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Slice Header
0           slice_vertical_position                              00000010 = 2
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Packet: 232 bytes, no pts, dts 48000, duration 48000.
Picture Header
0           picture_start_code                                   00000000 = 0
8           temporal_reference                                 0000000001 = 1
18          picture_coding_type                                       010 = 2
21          vbv_delay                                    1111111111111111 = 65535
37          full_pel_forward_vector                                     0 = 0
38          forward_f_code                                            111 = 7
41          extra_bit_picture                                           0 = 0
Extension Data
0           extension_start_code                                 10110101 = 181
8           extension_start_code_identifier                          1000 = 8
Picture Coding Extension
12          f_code[0][0]                                             0001 = 1
16          f_code[0][1]                                             0001 = 1
20          f_code[1][0]                                             1111 = 15
24          f_code[1][1]                                             1111 = 15
28          intra_dc_precision                                         00 = 0
30          picture_structure                                          11 = 3
32          top_field_first                                             0 = 0
33          frame_pred_frame_dct                                        1 = 1
34          concealment_motion_vectors                                  0 = 0
35          q_scale_type                                                0 = 0
36          intra_vlc_format                                            0 = 0
37          alternate_scan                                              0 = 0
38          repeat_first_field                                          0 = 0
39          chroma_420_type                                             1 = 1
40          progressive_frame                                           1 = 1
41          composite_display_flag                                      0 = 0
Slice Header
0           slice_vertical_position                              00000001 = 1
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0
Slice Header
0           slice_vertical_position                              00000010 = 2
8           quantiser_scale_code                                    00010 = 2
13          extra_bit_slice                                             0 = 0"#
            .lines()
            .collect();

        let par = AVCodecParameters {
            codec_id: AV_CODEC_ID_MPEG2VIDEO,
            extradata,
            ..Default::default()
        };

        let mut pkt0 = AVPacket::new(&packet0);
        pkt0.flags = 1; // AV_PKT_FLAG_KEY
        pkt0.dts = 0;
        pkt0.duration = 48000;
        let mut pkt1 = AVPacket::new(&packet1);
        pkt1.dts = 48000;
        pkt1.duration = 48000;

        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        let out0 = bsf.filter(&pkt0).unwrap().unwrap();
        assert_eq!(
            out0.data(),
            pkt0.data(),
            "passthrough must be byte-identical"
        );
        let out1 = bsf.filter(&pkt1).unwrap().unwrap();
        assert_eq!(
            out1.data(),
            pkt1.data(),
            "passthrough must be byte-identical"
        );

        assert_lines(bsf.log_lines(), &expected, "mpeg2");
    }

    /// Runs one embedded oracle case: feeds the packets through the filter
    /// and compares the collected log lines with the C output (av_log prefix
    /// stripped).
    fn run_trace_case(
        codec_id: i32,
        extradata: &str,
        packets: &[(i64, i64, i64, i32, &str)],
        expected: &str,
        what: &str,
    ) {
        let par = AVCodecParameters {
            codec_id,
            extradata: hex(extradata),
            ..Default::default()
        };
        let mut bsf = TraceHeadersBsf::new();
        bsf.init(&par).unwrap();
        for (pts, dts, duration, flags, data) in packets {
            let mut pkt = AVPacket::new(&hex(data));
            pkt.pts = *pts;
            pkt.dts = *dts;
            pkt.duration = *duration;
            pkt.flags = *flags;
            let out = bsf.filter(&pkt).unwrap().unwrap();
            assert_eq!(
                out.data(),
                pkt.data(),
                "{what}: passthrough must be byte-identical"
            );
        }
        let expected: Vec<&str> = expected.lines().collect();
        assert_lines(bsf.log_lines(), &expected, what);
    }
    /// Oracle: `ffmpeg -loglevel trace -f ivf -i av1.ivf -c copy -bsf:v trace_headers -f null -` (sequence header extradata; temporal delimiter, sequence header, frame header and tile group per packet).
    #[test]
    fn av1_trace_matches_oracle() {
        run_trace_case(
            AV_CODEC_ID_AV1,
            "0a0a000000032dffcdaf9004",
            &[
            (0, 0, 1, 1, "12000a0a000000032dffcdaf900432fc03140028d060820268a420aebad97899443bfec1cf0ca055c9a38be09a69e264f7ba6c1e3157bfe81fb88ca7505f07ad83a06dd8e63b54fb5948c9d8f2c5144d2318a697f14e5af1c3a185798ccf9e38de2499e37058a1df948611c91eefb4934f17cbe20769b68ed3e20d637d7c1e814ea24c2fead4ddb5eb44e52f9e84d30e284b51ed3f7baa896dc9778fd70041979f2ccccc253fbb44f9523c245c3600387a420cbad9226b86b94f8f97fbf6cd99307ddc3be66e86196617e817f1a65ae04980128afae6a78728b660cda285aaad01ac4120984f9f2698b68a6bc68380694e1958f978d4f0d4ac23bf21412f741bfef397847e41f98c371031ea7a031990e3ef96fd3222795f5d494ebc146011cf41e7ccb1e12bb83532b2b3ca0ff60073b5523ce43428182c83f4fa3f60e6d38cf00d47d158c440bf60aed2090751b11cceb6eafc2ed914af47954d8053e5e3cac8e27fb91c870539029abaedf3306f15a4789aea9719d8dff95a62a96a95b0e097164af981a87f9edac5ef908527cff9a6c1ef53cd6b56cb9254e14d87436510348893598124b01c6b5c21e977e47f49a5d2c45105785e98d8bfcbd003ff26ebf8c87912c112c02d5f5e67bfd70e4427776d9058e784274edbbdcf06a28a40743eb162cebc8ea042673ebe4e4d9da5eb5201497d2497d9aae6ed44aceb691c505f2bfff9915957912b3d6faab2"),
            (1, 1, 1, 0, "120032bc013201e04000000353600820268a2eba8000dd394d0b469c2213c0ac53d3b1c546db91735e8a9f2b53c3c37028966fd77b29ef83de28ea2e1b16eb338f03830be3f30af80a93249ba3c84a0ec6f821401075317d5142a6cac7a4ac4f6288845a15084b2b028f4bf2f00cf4c8649aae2d7aec1a41ef876c11a05df63200b6ce19bf6568d376982ff48c66881ecd328f17620e187eb5d1384230fb579e81ad8413fd9576bf54769f05427f8fd9697c640b09582093b75d606fe8a600bc60"),
            (2, 2, 1, 0, "120032e2013202e08200000354000822248a2eb28000d8ac3ecd4d573cab2e937920dda3baf1afb96a2f3829cd5d88b8a6e15222743a143e34af5188aebc50da75995403bf2507d7bda4e603dcaad2d4e236a8a80564c8cb00c1eb7410d758afc46e70808e32315d374032c7fab289da32aebc10daef4b69552e5b32a20f35f3b74f9dcfe0fcd289e4d4185119ceb84f587dbffbad6f60eb24fcdd50d47c746a62c138c61d3af78ddf3c82197c1a6b99159f20e605f9f729f48c6416d5a8191324980a6826e45c6589399592942b2b6442d3965764d3e264b7f4003eac104c03375745e7769229")
            ],
            r"Extradata
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0101 = 5
53          max_frame_width_minus_1                               1011111 = 95
60          max_frame_height_minus_1                               111111 = 63
66          frame_id_numbers_present_flag                               0 = 0
67          use_128x128_superblock                                      0 = 0
68          enable_filter_intra                                         1 = 1
69          enable_intra_edge_filter                                    1 = 1
70          enable_interintra_compound                                  0 = 0
71          enable_masked_compound                                      1 = 1
72          enable_warped_motion                                        1 = 1
73          enable_dual_filter                                          0 = 0
74          enable_order_hint                                           1 = 1
75          enable_jnt_comp                                             0 = 0
76          enable_ref_frame_mvs                                        1 = 1
77          seq_choose_screen_content_tools                             1 = 1
78          seq_choose_integer_mv                                       1 = 1
79          order_hint_bits_minus_1                                   110 = 6
82          enable_superres                                             0 = 0
83          enable_cdef                                                 1 = 1
84          enable_restoration                                          0 = 0
85          high_bitdepth                                               0 = 0
86          mono_chrome                                                 0 = 0
87          color_description_present_flag                              0 = 0
88          color_range                                                 0 = 0
89          chroma_sample_position                                     00 = 0
91          separate_uv_delta_q                                         0 = 0
92          film_grain_params_present                                   0 = 0
93          trailing_one_bit                                            1 = 1
94          trailing_zero_bit                                           0 = 0
95          trailing_zero_bit                                           0 = 0
Packet: 525 bytes, key frame, pts 0, dts 0, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0101 = 5
53          max_frame_width_minus_1                               1011111 = 95
60          max_frame_height_minus_1                               111111 = 63
66          frame_id_numbers_present_flag                               0 = 0
67          use_128x128_superblock                                      0 = 0
68          enable_filter_intra                                         1 = 1
69          enable_intra_edge_filter                                    1 = 1
70          enable_interintra_compound                                  0 = 0
71          enable_masked_compound                                      1 = 1
72          enable_warped_motion                                        1 = 1
73          enable_dual_filter                                          0 = 0
74          enable_order_hint                                           1 = 1
75          enable_jnt_comp                                             0 = 0
76          enable_ref_frame_mvs                                        1 = 1
77          seq_choose_screen_content_tools                             1 = 1
78          seq_choose_integer_mv                                       1 = 1
79          order_hint_bits_minus_1                                   110 = 6
82          enable_superres                                             0 = 0
83          enable_cdef                                                 1 = 1
84          enable_restoration                                          0 = 0
85          high_bitdepth                                               0 = 0
86          mono_chrome                                                 0 = 0
87          color_description_present_flag                              0 = 0
88          color_range                                                 0 = 0
89          chroma_sample_position                                     00 = 0
91          separate_uv_delta_q                                         0 = 0
92          film_grain_params_present                                   0 = 0
93          trailing_one_bit                                            1 = 1
94          trailing_zero_bit                                           0 = 0
95          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1111110000000011 = 508
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 00 = 0
27          show_frame                                                  1 = 1
28          disable_cdf_update                                          0 = 0
29          allow_screen_content_tools                                  1 = 1
30          force_integer_mv                                            0 = 0
31          frame_size_override_flag                                    0 = 0
32          order_hint                                            0000000 = 0
39          render_and_frame_size_different                             0 = 0
40          allow_intrabc                                               0 = 0
41          disable_frame_end_update_cdf                                0 = 0
42          uniform_tile_spacing_flag                                   1 = 1
43          tile_cols_log2                                              0 = 0
44          tile_rows_log2                                                = 0
44          base_q_idx                                           10001101 = 141
52          delta_q_y_dc.delta_coded                                    0 = 0
53          delta_q_u_dc.delta_coded                                    0 = 0
54          delta_q_u_ac.delta_coded                                    0 = 0
55          using_qmatrix                                               0 = 0
56          segmentation_enabled                                        0 = 0
57          delta_q_present                                             1 = 1
58          delta_q_res                                                10 = 2
60          delta_lf_present                                            0 = 0
61          loop_filter_level[0]                                   000100 = 4
67          loop_filter_level[1]                                   000100 = 4
73          loop_filter_level[2]                                   000001 = 1
79          loop_filter_level[3]                                   001101 = 13
85          loop_filter_sharpness                                     000 = 0
88          loop_filter_delta_enabled                                   1 = 1
89          loop_filter_delta_update                                    0 = 0
90          cdef_damping_minus_3                                       10 = 2
92          cdef_bits                                                  01 = 1
94          cdef_y_pri_strength[0]                                   0000 = 0
98          cdef_y_sec_strength[0]                                     10 = 2
100         cdef_uv_pri_strength[0]                                  0000 = 0
104         cdef_uv_sec_strength[0]                                    10 = 2
106         cdef_y_pri_strength[1]                                   1011 = 11
110         cdef_y_sec_strength[1]                                     10 = 2
112         cdef_uv_pri_strength[1]                                  1011 = 11
116         cdef_uv_sec_strength[1]                                    10 = 2
118         tx_mode                                                     1 = 2
119         reduced_tx_set                                              0 = 0
Frame 0:  size 96x64  upscaled 96  render 96x64  subsample 2x2  bitdepth 8  tiles 1x1.
Tile Group
Packet: 193 bytes, pts 1, dts 1, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1011110000000001 = 188
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  1 = 1
28          error_resilient_mode                                        0 = 0
29          disable_cdf_update                                          0 = 0
30          allow_screen_content_tools                                  1 = 1
31          force_integer_mv                                            0 = 0
32          frame_size_override_flag                                    0 = 0
33          order_hint                                            0000001 = 1
40          primary_ref_frame                                         111 = 7
43          refresh_frame_flags                                  00000010 = 2
51          frame_refs_short_signaling                                  0 = 0
52          ref_frame_idx[0]                                          000 = 0
55          ref_frame_idx[1]                                          000 = 0
58          ref_frame_idx[2]                                          000 = 0
61          ref_frame_idx[3]                                          000 = 0
64          ref_frame_idx[4]                                          000 = 0
67          ref_frame_idx[5]                                          000 = 0
70          ref_frame_idx[6]                                          000 = 0
73          render_and_frame_size_different                             0 = 0
74          allow_high_precision_mv                                     0 = 0
75          is_filter_switchable                                        0 = 0
76          interpolation_filter                                       00 = 0
78          is_motion_mode_switchable                                   1 = 1
79          use_ref_frame_mvs                                           1 = 1
80          disable_frame_end_update_cdf                                0 = 0
81          uniform_tile_spacing_flag                                   1 = 1
82          tile_cols_log2                                              0 = 0
83          tile_rows_log2                                                = 0
83          base_q_idx                                           10011011 = 155
91          delta_q_y_dc.delta_coded                                    0 = 0
92          delta_q_u_dc.delta_coded                                    0 = 0
93          delta_q_u_ac.delta_coded                                    0 = 0
94          using_qmatrix                                               0 = 0
95          segmentation_enabled                                        0 = 0
96          delta_q_present                                             0 = 0
97          loop_filter_level[0]                                   000100 = 4
103         loop_filter_level[1]                                   000100 = 4
109         loop_filter_level[2]                                   000001 = 1
115         loop_filter_level[3]                                   001101 = 13
121         loop_filter_sharpness                                     000 = 0
124         loop_filter_delta_enabled                                   1 = 1
125         loop_filter_delta_update                                    0 = 0
126         cdef_damping_minus_3                                       10 = 2
128         cdef_bits                                                  00 = 0
130         cdef_y_pri_strength[0]                                   1011 = 11
134         cdef_y_sec_strength[0]                                     10 = 2
136         cdef_uv_pri_strength[0]                                  1011 = 11
140         cdef_uv_sec_strength[0]                                    10 = 2
142         tx_mode                                                     1 = 2
143         reference_select                                            0 = 0
144         allow_warped_motion                                         1 = 1
145         reduced_tx_set                                              0 = 0
146         is_global[1]                                                0 = 0
147         is_global[2]                                                0 = 0
148         is_global[3]                                                0 = 0
149         is_global[4]                                                0 = 0
150         is_global[5]                                                0 = 0
151         is_global[6]                                                0 = 0
152         is_global[7]                                                0 = 0
Frame 1:  size 96x64  upscaled 96  render 96x64  subsample 2x2  bitdepth 8  tiles 1x1.
153         zero_bit                                                    0 = 0
154         zero_bit                                                    0 = 0
155         zero_bit                                                    0 = 0
156         zero_bit                                                    0 = 0
157         zero_bit                                                    0 = 0
158         zero_bit                                                    0 = 0
159         zero_bit                                                    0 = 0
Tile Group
Packet: 231 bytes, pts 2, dts 2, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1110001000000001 = 226
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  1 = 1
28          error_resilient_mode                                        0 = 0
29          disable_cdf_update                                          0 = 0
30          allow_screen_content_tools                                  1 = 1
31          force_integer_mv                                            0 = 0
32          frame_size_override_flag                                    0 = 0
33          order_hint                                            0000010 = 2
40          primary_ref_frame                                         111 = 7
43          refresh_frame_flags                                  00000100 = 4
51          frame_refs_short_signaling                                  0 = 0
52          ref_frame_idx[0]                                          001 = 1
55          ref_frame_idx[1]                                          000 = 0
58          ref_frame_idx[2]                                          000 = 0
61          ref_frame_idx[3]                                          000 = 0
64          ref_frame_idx[4]                                          000 = 0
67          ref_frame_idx[5]                                          000 = 0
70          ref_frame_idx[6]                                          000 = 0
73          render_and_frame_size_different                             0 = 0
74          allow_high_precision_mv                                     0 = 0
75          is_filter_switchable                                        0 = 0
76          interpolation_filter                                       00 = 0
78          is_motion_mode_switchable                                   1 = 1
79          use_ref_frame_mvs                                           1 = 1
80          disable_frame_end_update_cdf                                0 = 0
81          uniform_tile_spacing_flag                                   1 = 1
82          tile_cols_log2                                              0 = 0
83          tile_rows_log2                                                = 0
83          base_q_idx                                           10100000 = 160
91          delta_q_y_dc.delta_coded                                    0 = 0
92          delta_q_u_dc.delta_coded                                    0 = 0
93          delta_q_u_ac.delta_coded                                    0 = 0
94          using_qmatrix                                               0 = 0
95          segmentation_enabled                                        0 = 0
96          delta_q_present                                             0 = 0
97          loop_filter_level[0]                                   000100 = 4
103         loop_filter_level[1]                                   000100 = 4
109         loop_filter_level[2]                                   010001 = 17
115         loop_filter_level[3]                                   001001 = 9
121         loop_filter_sharpness                                     000 = 0
124         loop_filter_delta_enabled                                   1 = 1
125         loop_filter_delta_update                                    0 = 0
126         cdef_damping_minus_3                                       10 = 2
128         cdef_bits                                                  00 = 0
130         cdef_y_pri_strength[0]                                   1011 = 11
134         cdef_y_sec_strength[0]                                     10 = 2
136         cdef_uv_pri_strength[0]                                  1011 = 11
140         cdef_uv_sec_strength[0]                                    00 = 0
142         tx_mode                                                     1 = 2
143         reference_select                                            0 = 0
144         allow_warped_motion                                         1 = 1
145         reduced_tx_set                                              0 = 0
146         is_global[1]                                                0 = 0
147         is_global[2]                                                0 = 0
148         is_global[3]                                                0 = 0
149         is_global[4]                                                0 = 0
150         is_global[5]                                                0 = 0
151         is_global[6]                                                0 = 0
152         is_global[7]                                                0 = 0
Frame 2:  size 96x64  upscaled 96  render 96x64  subsample 2x2  bitdepth 8  tiles 1x1.
153         zero_bit                                                    0 = 0
154         zero_bit                                                    0 = 0
155         zero_bit                                                    0 = 0
156         zero_bit                                                    0 = 0
157         zero_bit                                                    0 = 0
158         zero_bit                                                    0 = 0
159         zero_bit                                                    0 = 0
Tile Group",
            "av1",
        );
    }
    /// Oracle: `ffmpeg -loglevel trace -f ivf -i av1b.ivf -c copy -bsf:v trace_headers -f null -` for a 128x96 stream encoded with 2x2 tiles and film grain.
    #[test]
    fn av1_tiles_film_grain_trace_matches_oracle() {
        run_trace_case(
            AV_CODEC_ID_AV1,
            "0a0a0000000337fbe6d7c806",
            &[
            (0, 0, 1, 1, "12000a0a0000000337fbe6d7c806328e0914003ab283030c9304a15975d6c2bf8400066208640a680c2a0e2210e014a418661c64202c23ea27ac2cae102000288038b078d0b510d3410d5151a12200038c070a084c0a0d0d8c0f4e112e15361d01008d01010069c8ab009ba501009f010100b92cc500b50f4f0100a3010100c33ecf00c11a391ef8012e5c01b2006c01db27a02e05ddf28e8fa786a2e088c4224c1ca85480aa469d859cb06d1a54fafdaeff4d8cb7c01654fb8c6ca94c52acf867ad8bca33f88da1debbb88661f2b6966cd79befcd561fb8c381477cd22fa87cb640d53c87b2d1d9b1e7bbe0708419b8eca7ff527cdbc733dd8db6b6ab1d142bf2fcfb24247636b26d7a359d7619bb2f417bff5b4f6d1a7c565d4cd52d2c9b07582f9526e8f5874447529f7a96d7df63e928793756bd4db7b8c6fd0a5c47e98f55582509c8016679c8f6f134af64417d6f44847759f439cc4db9b466bc4ee1439ef74f3375a65dbc2542c0d706c08e32e97d85681f209c21c46b716b6270c2c32e7ed521c0c4ff3b149d215976978f2038de2e4ba0a81c29214f61b960f18b4a9adff2bfc048605d191a653d4c35a4b5508a39dfdccfa01632e7b0d781af4ed273858d5471808a7b67ecc8bc817ecf60be1007b29721cb4da9028223e45bc7c6fe6004969b3cee3733d7a358adad0bb84b1758b85707cdf7f6c5a4166ce101dbc4156d557f6f35341da849f2e7beed12c14df2b8becbb3d77fa4b2fe0631c5fcb47c58806051201dc35a723643840baccaf19b45965dad3c8e50fc11fb4a41ce3f14542028653083bf170fd7b4b5fba482dd726882d42e0f8764dffeedefbe2a0b814ff0d406e8b6a2eef71d895eb909dbb917f900d1661a01b35ca74a48a19b7cecc392ddda46a870b135c7206f0dad62ff1be591afd1e6ec1a0512530b9ed32612ddaa602a8e44dce3bc19f042e33e62fea8c375e445d3a670a990f44f4479fd22d4e6a6ee4b2b1cd46d71de6e9526216488ae21175858106d4449ed2db3b015bf7f73a7f4394b789061211b7c2950731c7851a063d27dd8acabfc65541506e88d7c41286344cd0563f1579ec6d0dc29c528178a652d7a26ccf8c4ef863090c81001e0d8abbe5ac6b6ed77baea21be5123db93389eaa57c163503c26cc5efb3611809dc1c32074969f2cfc92920c99a6a1b8ea3cbc6de9ebafe529c4648b8b2b4976babd540e42b39c167fd3cf1b116317c561898d4b12bd2e1a283cf0b57f41f5ae2d7fc9a230202763c85db6e9ede5239093142b9ad5d7e9dbe62b363a2c4829b6f1cf144f8f15dc960f513ad0f5ea2bf226fecf7151158c2a42d58648412ba91ee19dbf880f058900e96873647cca4a046e0da4f1b93d76e31e2ed3d771722400c78ea6e690692f092fcda4ba9c23cee382de104483ac693134b283bdbd1eceafb37298c47eeba6b62613073921ae542e12354b35c075c1d164f53c488e73c2f61f983231d91370f27140dc8527d4e7afa3f3f658f66050aa8ec4f0058bd12dcf194b3f1550855c959a833a96b3156440e5f773b8c9c35041779fd7790fa65246576ce0e463186386aa1965953fea9001472fb5a06f9ad89ea4dd359a9c7942d8a5cfb326b9bcd270f44422c76287efc123429e07e3b260dd0bda546e"),
            (1, 1, 1, 0, "120032b0062101f020000011b8b703071c5304b75c101400002c01dda06e7d5205b4080ff16c62c53564b9c0e14c8a8aefe199e2166154be6def587fb474ea4aa0e12c9ec874334d270b5b4eb6b0497c64c2a42caf1e355beb17d868653b994f02e629f0e4bb6e0353f9bdb8450035dc05622873a1090420ab5433123b7f89f373fa80ac6653dae1c7103ffd89c6d9350ed7e6d774ac3250d1310bb336254117ecdf121f3d0bfff10973cba932d1129b7acb811f6be753c1b07a84e016ab8c8a3f8f12389367602fdde475e2484783901f163cd3a19a038bb1363cea9056ce1426a2bbb75407f68a386d44ae5fcb60e554ad3ee09d49d5b7042ca8c6ea7cdf7ff82cc889b795ca0400ebc934529000a71fdf964986596025f425712408dfd7c3305c8a28b5cefede2468afdede703ce354c460a1ce4c1e3338b1727709771f2b8371486be2080fc01e01dd6de57ace93ab976024b1b70112280300e8808a5aa84ded981c4148c52e7fbcacfc49315e11e1df6acf20ab4283622803971a773c07b804524f5a417f558e68172406faba068570695e8f3b1415bd77d990456c412df1afb00b78fafaea4691c15521dbd7344bfcaf97c5fff54b27e5147d1e21ae07642b21101d1acb6c9484f102aea0ffcc9f680a991463167dc9cd981a430dc25346682fc80b4d8fa9a22af6a18af47d54a69543e85df62c9b3c23e0d016b98dcd1379820dbde5ae3b8af186fa528bf02a4e67a4123c5d8208f4708f90d7a85c74398b1e647ec9b688d77431eccc906f6a2eeb4793eb3622b8f88532171407f50b6af4ffd22e634bec9d8f4fe2bf6f6fd51f16d8e4a93320ba014654666cf86d8d3070a8f50cf55ad7a02300f19b8b7698e60e84abf6fb7ad45116d68aa1fc3a10d9d59ce0006ace1371617d2cfa57a4f16e602e01172cc83bee65ea9d4061fc5798aa53f72ac02a77a4618238d0572284a710bfecfede190530ecd0b5c74cf49ef96391402949f752852a930c9ec83620171b7f0ea89bdb39f59c7451f13724697258bcfb09ebfe30c89ab7cb61b207c7f30890f56e4ba9330d97d4ff96ceb89f9e061ccd06c37844ddb1ebd1ee4fe16c9092df66a033fc6a34f716ac7563bcea27e199255a600af43459d6ff1a0e2129d02363aef632fc033201e08000202374740071cd404975de01bde4f08000cc410c814d018541c4421c0294830cc38c8405847d44f58595c20400051007160f1a16a21a6821aa2a342440007180e141098141a1b181e9c225c2a6c3a02011a020200d3915601374a02013e02020172598a016a1e9e020146020201867d9e018234723df0025cb8036400043d97ca97cbe83067fe8127f489afa0c1a7c8c89717a514163a26e3ece9edb05830d8203dec9e4bf0c89feb8d2be3bfd6e356be768a670789d39414dae338d6c6c7e4ce680bedd6f8a2bfcd47e48f21fcf1a2b2d97627a681a4c1338be11feb821b5afb2ea10a338103f37442b5a7459518bd4f704d71357ff8958da59129ca3c5a81247d31ac63ab12b752b525060700b2beb079df9eb20f074ddff9507643ecfc031fc756e7d33f471cd52fadc2f41dcfdc9bc7c03ddf3ab61c0c81e27df7ff0c44f5d9a732a806cf628429ac9414997650142d042c4c344c9b0a5d8001d5845e4e2261c06e2a70a989c2591abe0f646c9443456351ccf48968dabb56af1193258836c2a0aee258ba2ed53ebab9c5b60ee25fa177181b00aa098737b4b6912982a763ff03c9213119307fefc7e368386f6e17e6c8346bc4f3adf89d052997f08f0288b936792b99f2b2ad79d1c5c4ca28def5e03e98cc561581e21962c75b44a1c2d706f6ff9c6393cafeea831ef9d58a742b31d0218edfa30"),
            (2, 2, 1, 0, "120032e603320201040000a374780071c9304815de01cb19f08000cc410c814d018541c4421c0294830cc38c8405847d44f58595c20400051007160f1a16a21a6821aa2a342440007180e141098141a1b181e9c225c2a6c3a02011a020200d3915601374a02013e02020172598a016a1e9e020146020201867d9e018234723df0025cb803640004fda30a1a8513492e5bffa88294415a99bc0bb2c80f7230a5a74e48e92a9c17257673f924212e875f108f087d9134c6fb30ccd682fbb2da2483578e6b6816470669a18de0b3eaeb39a054375a5db2cb4f8a3dd528cab873cf1440908287f05b7c009684103691cd43118761c78ac443c37266c69cde310dae53487aa6dbf8bb1c524df7ca703ee7230b6531a5e3d1a148100976104f09f9b25e7e730d7041fa7481d0956c3c46bdb7bd1583efff47a719e37b4529b716851f56d2267b3210aede827101703ebb37785bb00c78a1a3cf6234ca23a90a84f87724405b8301d0d4d4d0337a8e920507fbf9fcea17039f2bf2369593b436203d8977070eb8e28e46ad3a876808f6ad1a11814e189b2a4ad6b5e964e54ea7629a787ff40bfddbaae2a34b8a5b216b18f1708d5facfb61a2583e46eb4cfb69771e67c20ca820351cd352f554e0ad9c8e5d61dc4506c70bbe4b4f4d9c3131fbb9d80b32be1b4ceb1e8ad35395850"),
            (3, 3, 1, 0, "1200328d01320300068000a370780071cd3048000403b09de10001988219029a030a83888438052906198719080b08fa89eb0b2b8408000a200e2c1e342d4434d043545468488000e301c282130283436303d3844b854d874040234040401a722ac026e9404027c040402e4b31402d43d3c04028c0404030cfb3c030468e47be004b97006c800001928001928001a580a580")
            ],
            r"Extradata
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0110 = 6
53          max_frame_width_minus_1                               1111111 = 127
60          max_frame_height_minus_1                              1011111 = 95
67          frame_id_numbers_present_flag                               0 = 0
68          use_128x128_superblock                                      0 = 0
69          enable_filter_intra                                         1 = 1
70          enable_intra_edge_filter                                    1 = 1
71          enable_interintra_compound                                  0 = 0
72          enable_masked_compound                                      1 = 1
73          enable_warped_motion                                        1 = 1
74          enable_dual_filter                                          0 = 0
75          enable_order_hint                                           1 = 1
76          enable_jnt_comp                                             0 = 0
77          enable_ref_frame_mvs                                        1 = 1
78          seq_choose_screen_content_tools                             1 = 1
79          seq_choose_integer_mv                                       1 = 1
80          order_hint_bits_minus_1                                   110 = 6
83          enable_superres                                             0 = 0
84          enable_cdef                                                 1 = 1
85          enable_restoration                                          0 = 0
86          high_bitdepth                                               0 = 0
87          mono_chrome                                                 0 = 0
88          color_description_present_flag                              0 = 0
89          color_range                                                 0 = 0
90          chroma_sample_position                                     00 = 0
92          separate_uv_delta_q                                         0 = 0
93          film_grain_params_present                                   1 = 1
94          trailing_one_bit                                            1 = 1
95          trailing_zero_bit                                           0 = 0
Packet: 1183 bytes, key frame, pts 0, dts 0, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0110 = 6
53          max_frame_width_minus_1                               1111111 = 127
60          max_frame_height_minus_1                              1011111 = 95
67          frame_id_numbers_present_flag                               0 = 0
68          use_128x128_superblock                                      0 = 0
69          enable_filter_intra                                         1 = 1
70          enable_intra_edge_filter                                    1 = 1
71          enable_interintra_compound                                  0 = 0
72          enable_masked_compound                                      1 = 1
73          enable_warped_motion                                        1 = 1
74          enable_dual_filter                                          0 = 0
75          enable_order_hint                                           1 = 1
76          enable_jnt_comp                                             0 = 0
77          enable_ref_frame_mvs                                        1 = 1
78          seq_choose_screen_content_tools                             1 = 1
79          seq_choose_integer_mv                                       1 = 1
80          order_hint_bits_minus_1                                   110 = 6
83          enable_superres                                             0 = 0
84          enable_cdef                                                 1 = 1
85          enable_restoration                                          0 = 0
86          high_bitdepth                                               0 = 0
87          mono_chrome                                                 0 = 0
88          color_description_present_flag                              0 = 0
89          color_range                                                 0 = 0
90          chroma_sample_position                                     00 = 0
92          separate_uv_delta_q                                         0 = 0
93          film_grain_params_present                                   1 = 1
94          trailing_one_bit                                            1 = 1
95          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1000111000001001 = 1166
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 00 = 0
27          show_frame                                                  1 = 1
28          disable_cdf_update                                          0 = 0
29          allow_screen_content_tools                                  1 = 1
30          force_integer_mv                                            0 = 0
31          frame_size_override_flag                                    0 = 0
32          order_hint                                            0000000 = 0
39          render_and_frame_size_different                             0 = 0
40          allow_intrabc                                               0 = 0
41          disable_frame_end_update_cdf                                0 = 0
42          uniform_tile_spacing_flag                                   1 = 1
43          tile_cols_log2                                              1 = 1
44          tile_rows_log2                                              1 = 1
45          context_update_tile_id                                     01 = 1
47          tile_size_bytes_minus1                                     01 = 1
49          base_q_idx                                           01100101 = 101
57          delta_q_y_dc.delta_coded                                    0 = 0
58          delta_q_u_dc.delta_coded                                    0 = 0
59          delta_q_u_ac.delta_coded                                    0 = 0
60          using_qmatrix                                               0 = 0
61          segmentation_enabled                                        0 = 0
62          delta_q_present                                             1 = 1
63          delta_q_res                                                10 = 2
65          delta_lf_present                                            0 = 0
66          loop_filter_level[0]                                   000011 = 3
72          loop_filter_level[1]                                   000011 = 3
78          loop_filter_level[2]                                   001001 = 9
84          loop_filter_level[3]                                   001100 = 12
90          loop_filter_sharpness                                     000 = 0
93          loop_filter_delta_enabled                                   1 = 1
94          loop_filter_delta_update                                    0 = 0
95          cdef_damping_minus_3                                       01 = 1
97          cdef_bits                                                  01 = 1
99          cdef_y_pri_strength[0]                                   0000 = 0
103         cdef_y_sec_strength[0]                                     10 = 2
105         cdef_uv_pri_strength[0]                                  1011 = 11
109         cdef_uv_sec_strength[0]                                    00 = 0
111         cdef_y_pri_strength[1]                                   1011 = 11
115         cdef_y_sec_strength[1]                                     10 = 2
117         cdef_uv_pri_strength[1]                                  1011 = 11
121         cdef_uv_sec_strength[1]                                    10 = 2
123         tx_mode                                                     1 = 2
124         reduced_tx_set                                              0 = 0
125         apply_grain                                                 1 = 1
126         grain_seed                                   1011000010101111 = 45231
142         num_y_points                                             1110 = 14
146         point_y_value[0]                                     00010000 = 16
154         point_y_scaling[0]                                   00000000 = 0
162         point_y_value[1]                                     00011001 = 25
170         point_y_scaling[1]                                   10001000 = 136
178         point_y_value[2]                                     00100001 = 33
186         point_y_scaling[2]                                   10010000 = 144
194         point_y_value[3]                                     00101001 = 41
202         point_y_scaling[3]                                   10100000 = 160
210         point_y_value[4]                                     00110000 = 48
218         point_y_scaling[4]                                   10101000 = 168
226         point_y_value[5]                                     00111000 = 56
234         point_y_scaling[5]                                   10001000 = 136
242         point_y_value[6]                                     01000011 = 67
250         point_y_scaling[6]                                   10000000 = 128
258         point_y_value[7]                                     01010010 = 82
266         point_y_scaling[7]                                   10010000 = 144
274         point_y_value[8]                                     01100001 = 97
282         point_y_scaling[8]                                   10011000 = 152
290         point_y_value[9]                                     01110001 = 113
298         point_y_scaling[9]                                   10010000 = 144
306         point_y_value[10]                                    10000000 = 128
314         point_y_scaling[10]                                  10110000 = 176
322         point_y_value[11]                                    10001111 = 143
330         point_y_scaling[11]                                  10101000 = 168
338         point_y_value[12]                                    10011110 = 158
346         point_y_scaling[12]                                  10110000 = 176
354         point_y_value[13]                                    10110010 = 178
362         point_y_scaling[13]                                  10111000 = 184
370         chroma_scaling_from_luma                                    0 = 0
371         num_cb_points                                            1000 = 8
375         point_cb_value[0]                                    00010000 = 16
383         point_cb_scaling[0]                                  00000000 = 0
391         point_cb_value[1]                                    00010100 = 20
399         point_cb_scaling[1]                                  01000000 = 64
407         point_cb_value[2]                                    00011100 = 28
415         point_cb_scaling[2]                                  01011000 = 88
423         point_cb_value[3]                                    00111100 = 60
431         point_cb_scaling[3]                                  01101000 = 104
439         point_cb_value[4]                                    01011010 = 90
447         point_cb_scaling[4]                                  10001000 = 136
455         point_cb_value[5]                                    01101001 = 105
463         point_cb_scaling[5]                                  10100000 = 160
471         point_cb_value[6]                                    10000110 = 134
479         point_cb_scaling[6]                                  10101000 = 168
487         point_cb_value[7]                                    10101000 = 168
495         point_cb_scaling[7]                                  11010000 = 208
503         num_cr_points                                            1001 = 9
507         point_cr_value[0]                                    00010000 = 16
515         point_cr_scaling[0]                                  00000000 = 0
523         point_cr_value[1]                                    00011100 = 28
531         point_cr_scaling[1]                                  01100000 = 96
539         point_cr_value[2]                                    00111000 = 56
547         point_cr_scaling[2]                                  01010000 = 80
555         point_cr_value[3]                                    01000010 = 66
563         point_cr_scaling[3]                                  01100000 = 96
571         point_cr_value[4]                                    01010000 = 80
579         point_cr_scaling[4]                                  01101000 = 104
587         point_cr_value[5]                                    01101100 = 108
595         point_cr_scaling[5]                                  01100000 = 96
603         point_cr_value[6]                                    01111010 = 122
611         point_cr_scaling[6]                                  01110000 = 112
619         point_cr_value[7]                                    10001001 = 137
627         point_cr_scaling[7]                                  01110000 = 112
635         point_cr_value[8]                                    10101001 = 169
643         point_cr_scaling[8]                                  10110000 = 176
651         grain_scaling_minus_8                                      11 = 3
653         ar_coeff_lag                                               10 = 2
655         ar_coeffs_y_plus_128[0]                              10000000 = 128
663         ar_coeffs_y_plus_128[1]                              10000000 = 128
671         ar_coeffs_y_plus_128[2]                              01000110 = 70
679         ar_coeffs_y_plus_128[3]                              10000000 = 128
687         ar_coeffs_y_plus_128[4]                              10000000 = 128
695         ar_coeffs_y_plus_128[5]                              10000000 = 128
703         ar_coeffs_y_plus_128[6]                              00110100 = 52
711         ar_coeffs_y_plus_128[7]                              11100100 = 228
719         ar_coeffs_y_plus_128[8]                              01010101 = 85
727         ar_coeffs_y_plus_128[9]                              10000000 = 128
735         ar_coeffs_y_plus_128[10]                             01001101 = 77
743         ar_coeffs_y_plus_128[11]                             11010010 = 210
751         ar_coeffs_cb_plus_128[0]                             10000000 = 128
759         ar_coeffs_cb_plus_128[1]                             10000000 = 128
767         ar_coeffs_cb_plus_128[2]                             01001111 = 79
775         ar_coeffs_cb_plus_128[3]                             10000000 = 128
783         ar_coeffs_cb_plus_128[4]                             10000000 = 128
791         ar_coeffs_cb_plus_128[5]                             10000000 = 128
799         ar_coeffs_cb_plus_128[6]                             01011100 = 92
807         ar_coeffs_cb_plus_128[7]                             10010110 = 150
815         ar_coeffs_cb_plus_128[8]                             01100010 = 98
823         ar_coeffs_cb_plus_128[9]                             10000000 = 128
831         ar_coeffs_cb_plus_128[10]                            01011010 = 90
839         ar_coeffs_cb_plus_128[11]                            10000111 = 135
847         ar_coeffs_cb_plus_128[12]                            10100111 = 167
855         ar_coeffs_cr_plus_128[0]                             10000000 = 128
863         ar_coeffs_cr_plus_128[1]                             10000000 = 128
871         ar_coeffs_cr_plus_128[2]                             01010001 = 81
879         ar_coeffs_cr_plus_128[3]                             10000000 = 128
887         ar_coeffs_cr_plus_128[4]                             10000000 = 128
895         ar_coeffs_cr_plus_128[5]                             10000000 = 128
903         ar_coeffs_cr_plus_128[6]                             01100001 = 97
911         ar_coeffs_cr_plus_128[7]                             10011111 = 159
919         ar_coeffs_cr_plus_128[8]                             01100111 = 103
927         ar_coeffs_cr_plus_128[9]                             10000000 = 128
935         ar_coeffs_cr_plus_128[10]                            01100000 = 96
943         ar_coeffs_cr_plus_128[11]                            10001101 = 141
951         ar_coeffs_cr_plus_128[12]                            00011100 = 28
959         ar_coeff_shift_minus_6                                     10 = 2
961         grain_scale_shift                                          00 = 0
963         cb_mult                                              11110111 = 247
971         cb_luma_mult                                         11000000 = 192
979         cb_offset                                           000010010 = 18
988         cr_mult                                              11100101 = 229
996         cr_luma_mult                                         11000000 = 192
1004        cr_offset                                           000110110 = 54
1013        overlap_flag                                                0 = 0
1014        clip_to_restricted_range                                    1 = 1
Frame 0:  size 128x96  upscaled 128  render 128x96  subsample 2x2  bitdepth 8  tiles 2x2.
1015        zero_bit                                                    0 = 0
Tile Group
1016        tile_start_and_end_present_flag                             0 = 0
1017        zero_bit                                                    0 = 0
1018        zero_bit                                                    0 = 0
1019        zero_bit                                                    0 = 0
1020        zero_bit                                                    0 = 0
1021        zero_bit                                                    0 = 0
1022        zero_bit                                                    0 = 0
1023        zero_bit                                                    0 = 0
Packet: 1332 bytes, pts 1, dts 1, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1011000000000110 = 816
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  0 = 0
28          showable_frame                                              0 = 0
29          error_resilient_mode                                        0 = 0
30          disable_cdf_update                                          0 = 0
31          allow_screen_content_tools                                  1 = 1
32          force_integer_mv                                            0 = 0
33          frame_size_override_flag                                    0 = 0
34          order_hint                                            0000011 = 3
41          primary_ref_frame                                         111 = 7
44          refresh_frame_flags                                  00000010 = 2
52          frame_refs_short_signaling                                  0 = 0
53          ref_frame_idx[0]                                          000 = 0
56          ref_frame_idx[1]                                          000 = 0
59          ref_frame_idx[2]                                          000 = 0
62          ref_frame_idx[3]                                          000 = 0
65          ref_frame_idx[4]                                          000 = 0
68          ref_frame_idx[5]                                          000 = 0
71          ref_frame_idx[6]                                          000 = 0
74          render_and_frame_size_different                             0 = 0
75          allow_high_precision_mv                                     1 = 1
76          is_filter_switchable                                        0 = 0
77          interpolation_filter                                       00 = 0
79          is_motion_mode_switchable                                   1 = 1
80          use_ref_frame_mvs                                           1 = 1
81          disable_frame_end_update_cdf                                0 = 0
82          uniform_tile_spacing_flag                                   1 = 1
83          tile_cols_log2                                              1 = 1
84          tile_rows_log2                                              1 = 1
85          context_update_tile_id                                     00 = 0
87          tile_size_bytes_minus1                                     01 = 1
89          base_q_idx                                           01101110 = 110
97          delta_q_y_dc.delta_coded                                    0 = 0
98          delta_q_u_dc.delta_coded                                    0 = 0
99          delta_q_u_ac.delta_coded                                    0 = 0
100         using_qmatrix                                               0 = 0
101         segmentation_enabled                                        0 = 0
102         delta_q_present                                             1 = 1
103         delta_q_res                                                10 = 2
105         delta_lf_present                                            0 = 0
106         loop_filter_level[0]                                   000111 = 7
112         loop_filter_level[1]                                   000111 = 7
118         loop_filter_level[2]                                   000101 = 5
124         loop_filter_level[3]                                   001100 = 12
130         loop_filter_sharpness                                     000 = 0
133         loop_filter_delta_enabled                                   1 = 1
134         loop_filter_delta_update                                    0 = 0
135         cdef_damping_minus_3                                       01 = 1
137         cdef_bits                                                  01 = 1
139         cdef_y_pri_strength[0]                                   1011 = 11
143         cdef_y_sec_strength[0]                                     10 = 2
145         cdef_uv_pri_strength[0]                                  1011 = 11
149         cdef_uv_sec_strength[0]                                    10 = 2
151         cdef_y_pri_strength[1]                                   0000 = 0
155         cdef_y_sec_strength[1]                                     10 = 2
157         cdef_uv_pri_strength[1]                                  0000 = 0
161         cdef_uv_sec_strength[1]                                    00 = 0
163         tx_mode                                                     1 = 2
164         reference_select                                            0 = 0
165         allow_warped_motion                                         1 = 1
166         reduced_tx_set                                              0 = 0
167         is_global[1]                                                0 = 0
168         is_global[2]                                                0 = 0
169         is_global[3]                                                0 = 0
170         is_global[4]                                                0 = 0
171         is_global[5]                                                0 = 0
172         is_global[6]                                                0 = 0
173         is_global[7]                                                0 = 0
Frame 3:  size 128x96  upscaled 128  render 128x96  subsample 2x2  bitdepth 8  tiles 2x2.
174         zero_bit                                                    0 = 0
175         zero_bit                                                    0 = 0
Tile Group
176         tile_start_and_end_present_flag                             0 = 0
177         zero_bit                                                    0 = 0
178         zero_bit                                                    0 = 0
179         zero_bit                                                    0 = 0
180         zero_bit                                                    0 = 0
181         zero_bit                                                    0 = 0
182         zero_bit                                                    0 = 0
183         zero_bit                                                    0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1111110000000011 = 508
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  1 = 1
28          error_resilient_mode                                        0 = 0
29          disable_cdf_update                                          0 = 0
30          allow_screen_content_tools                                  1 = 1
31          force_integer_mv                                            0 = 0
32          frame_size_override_flag                                    0 = 0
33          order_hint                                            0000001 = 1
40          primary_ref_frame                                         111 = 7
43          refresh_frame_flags                                  00000100 = 4
51          frame_refs_short_signaling                                  0 = 0
52          ref_frame_idx[0]                                          000 = 0
55          ref_frame_idx[1]                                          000 = 0
58          ref_frame_idx[2]                                          000 = 0
61          ref_frame_idx[3]                                          000 = 0
64          ref_frame_idx[4]                                          001 = 1
67          ref_frame_idx[5]                                          000 = 0
70          ref_frame_idx[6]                                          000 = 0
73          render_and_frame_size_different                             0 = 0
74          allow_high_precision_mv                                     1 = 1
75          is_filter_switchable                                        0 = 0
76          interpolation_filter                                       00 = 0
78          is_motion_mode_switchable                                   1 = 1
79          use_ref_frame_mvs                                           1 = 1
80          disable_frame_end_update_cdf                                0 = 0
81          uniform_tile_spacing_flag                                   1 = 1
82          tile_cols_log2                                              1 = 1
83          tile_rows_log2                                              1 = 1
84          context_update_tile_id                                     01 = 1
86          tile_size_bytes_minus1                                     00 = 0
88          base_q_idx                                           01110100 = 116
96          delta_q_y_dc.delta_coded                                    0 = 0
97          delta_q_u_dc.delta_coded                                    0 = 0
98          delta_q_u_ac.delta_coded                                    0 = 0
99          using_qmatrix                                               0 = 0
100         segmentation_enabled                                        0 = 0
101         delta_q_present                                             0 = 0
102         loop_filter_level[0]                                   000111 = 7
108         loop_filter_level[1]                                   000111 = 7
114         loop_filter_level[2]                                   001101 = 13
120         loop_filter_level[3]                                   010000 = 16
126         loop_filter_sharpness                                     000 = 0
129         loop_filter_delta_enabled                                   1 = 1
130         loop_filter_delta_update                                    0 = 0
131         cdef_damping_minus_3                                       01 = 1
133         cdef_bits                                                  00 = 0
135         cdef_y_pri_strength[0]                                   1011 = 11
139         cdef_y_sec_strength[0]                                     10 = 2
141         cdef_uv_pri_strength[0]                                  1011 = 11
145         cdef_uv_sec_strength[0]                                    10 = 2
147         tx_mode                                                     1 = 2
148         reference_select                                            1 = 1
149         skip_mode_present                                           1 = 1
150         allow_warped_motion                                         1 = 1
151         reduced_tx_set                                              0 = 0
152         is_global[1]                                                0 = 0
153         is_global[2]                                                0 = 0
154         is_global[3]                                                0 = 0
155         is_global[4]                                                0 = 0
156         is_global[5]                                                0 = 0
157         is_global[6]                                                0 = 0
158         is_global[7]                                                0 = 0
159         apply_grain                                                 1 = 1
160         grain_seed                                   1011110111100100 = 48612
176         update_grain                                                1 = 1
177         num_y_points                                             1110 = 14
181         point_y_value[0]                                     00010000 = 16
189         point_y_scaling[0]                                   00000000 = 0
197         point_y_value[1]                                     00011001 = 25
205         point_y_scaling[1]                                   10001000 = 136
213         point_y_value[2]                                     00100001 = 33
221         point_y_scaling[2]                                   10010000 = 144
229         point_y_value[3]                                     00101001 = 41
237         point_y_scaling[3]                                   10100000 = 160
245         point_y_value[4]                                     00110000 = 48
253         point_y_scaling[4]                                   10101000 = 168
261         point_y_value[5]                                     00111000 = 56
269         point_y_scaling[5]                                   10001000 = 136
277         point_y_value[6]                                     01000011 = 67
285         point_y_scaling[6]                                   10000000 = 128
293         point_y_value[7]                                     01010010 = 82
301         point_y_scaling[7]                                   10010000 = 144
309         point_y_value[8]                                     01100001 = 97
317         point_y_scaling[8]                                   10011000 = 152
325         point_y_value[9]                                     01110001 = 113
333         point_y_scaling[9]                                   10010000 = 144
341         point_y_value[10]                                    10000000 = 128
349         point_y_scaling[10]                                  10110000 = 176
357         point_y_value[11]                                    10001111 = 143
365         point_y_scaling[11]                                  10101000 = 168
373         point_y_value[12]                                    10011110 = 158
381         point_y_scaling[12]                                  10110000 = 176
389         point_y_value[13]                                    10110010 = 178
397         point_y_scaling[13]                                  10111000 = 184
405         chroma_scaling_from_luma                                    0 = 0
406         num_cb_points                                            1000 = 8
410         point_cb_value[0]                                    00010000 = 16
418         point_cb_scaling[0]                                  00000000 = 0
426         point_cb_value[1]                                    00010100 = 20
434         point_cb_scaling[1]                                  01000000 = 64
442         point_cb_value[2]                                    00011100 = 28
450         point_cb_scaling[2]                                  01011000 = 88
458         point_cb_value[3]                                    00111100 = 60
466         point_cb_scaling[3]                                  01101000 = 104
474         point_cb_value[4]                                    01011010 = 90
482         point_cb_scaling[4]                                  10001000 = 136
490         point_cb_value[5]                                    01101001 = 105
498         point_cb_scaling[5]                                  10100000 = 160
506         point_cb_value[6]                                    10000110 = 134
514         point_cb_scaling[6]                                  10101000 = 168
522         point_cb_value[7]                                    10101000 = 168
530         point_cb_scaling[7]                                  11010000 = 208
538         num_cr_points                                            1001 = 9
542         point_cr_value[0]                                    00010000 = 16
550         point_cr_scaling[0]                                  00000000 = 0
558         point_cr_value[1]                                    00011100 = 28
566         point_cr_scaling[1]                                  01100000 = 96
574         point_cr_value[2]                                    00111000 = 56
582         point_cr_scaling[2]                                  01010000 = 80
590         point_cr_value[3]                                    01000010 = 66
598         point_cr_scaling[3]                                  01100000 = 96
606         point_cr_value[4]                                    01010000 = 80
614         point_cr_scaling[4]                                  01101000 = 104
622         point_cr_value[5]                                    01101100 = 108
630         point_cr_scaling[5]                                  01100000 = 96
638         point_cr_value[6]                                    01111010 = 122
646         point_cr_scaling[6]                                  01110000 = 112
654         point_cr_value[7]                                    10001001 = 137
662         point_cr_scaling[7]                                  01110000 = 112
670         point_cr_value[8]                                    10101001 = 169
678         point_cr_scaling[8]                                  10110000 = 176
686         grain_scaling_minus_8                                      11 = 3
688         ar_coeff_lag                                               10 = 2
690         ar_coeffs_y_plus_128[0]                              10000000 = 128
698         ar_coeffs_y_plus_128[1]                              10000000 = 128
706         ar_coeffs_y_plus_128[2]                              01000110 = 70
714         ar_coeffs_y_plus_128[3]                              10000000 = 128
722         ar_coeffs_y_plus_128[4]                              10000000 = 128
730         ar_coeffs_y_plus_128[5]                              10000000 = 128
738         ar_coeffs_y_plus_128[6]                              00110100 = 52
746         ar_coeffs_y_plus_128[7]                              11100100 = 228
754         ar_coeffs_y_plus_128[8]                              01010101 = 85
762         ar_coeffs_y_plus_128[9]                              10000000 = 128
770         ar_coeffs_y_plus_128[10]                             01001101 = 77
778         ar_coeffs_y_plus_128[11]                             11010010 = 210
786         ar_coeffs_cb_plus_128[0]                             10000000 = 128
794         ar_coeffs_cb_plus_128[1]                             10000000 = 128
802         ar_coeffs_cb_plus_128[2]                             01001111 = 79
810         ar_coeffs_cb_plus_128[3]                             10000000 = 128
818         ar_coeffs_cb_plus_128[4]                             10000000 = 128
826         ar_coeffs_cb_plus_128[5]                             10000000 = 128
834         ar_coeffs_cb_plus_128[6]                             01011100 = 92
842         ar_coeffs_cb_plus_128[7]                             10010110 = 150
850         ar_coeffs_cb_plus_128[8]                             01100010 = 98
858         ar_coeffs_cb_plus_128[9]                             10000000 = 128
866         ar_coeffs_cb_plus_128[10]                            01011010 = 90
874         ar_coeffs_cb_plus_128[11]                            10000111 = 135
882         ar_coeffs_cb_plus_128[12]                            10100111 = 167
890         ar_coeffs_cr_plus_128[0]                             10000000 = 128
898         ar_coeffs_cr_plus_128[1]                             10000000 = 128
906         ar_coeffs_cr_plus_128[2]                             01010001 = 81
914         ar_coeffs_cr_plus_128[3]                             10000000 = 128
922         ar_coeffs_cr_plus_128[4]                             10000000 = 128
930         ar_coeffs_cr_plus_128[5]                             10000000 = 128
938         ar_coeffs_cr_plus_128[6]                             01100001 = 97
946         ar_coeffs_cr_plus_128[7]                             10011111 = 159
954         ar_coeffs_cr_plus_128[8]                             01100111 = 103
962         ar_coeffs_cr_plus_128[9]                             10000000 = 128
970         ar_coeffs_cr_plus_128[10]                            01100000 = 96
978         ar_coeffs_cr_plus_128[11]                            10001101 = 141
986         ar_coeffs_cr_plus_128[12]                            00011100 = 28
994         ar_coeff_shift_minus_6                                     10 = 2
996         grain_scale_shift                                          00 = 0
998         cb_mult                                              11110111 = 247
1006        cb_luma_mult                                         11000000 = 192
1014        cb_offset                                           000010010 = 18
1023        cr_mult                                              11100101 = 229
1031        cr_luma_mult                                         11000000 = 192
1039        cr_offset                                           000110110 = 54
1048        overlap_flag                                                0 = 0
1049        clip_to_restricted_range                                    1 = 1
Frame 1:  size 128x96  upscaled 128  render 128x96  subsample 2x2  bitdepth 8  tiles 2x2.
1050        zero_bit                                                    0 = 0
1051        zero_bit                                                    0 = 0
1052        zero_bit                                                    0 = 0
1053        zero_bit                                                    0 = 0
1054        zero_bit                                                    0 = 0
1055        zero_bit                                                    0 = 0
Tile Group
1056        tile_start_and_end_present_flag                             0 = 0
1057        zero_bit                                                    0 = 0
1058        zero_bit                                                    0 = 0
1059        zero_bit                                                    0 = 0
1060        zero_bit                                                    0 = 0
1061        zero_bit                                                    0 = 0
1062        zero_bit                                                    0 = 0
1063        zero_bit                                                    0 = 0
Packet: 491 bytes, pts 2, dts 2, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1110011000000011 = 486
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  1 = 1
28          error_resilient_mode                                        0 = 0
29          disable_cdf_update                                          0 = 0
30          allow_screen_content_tools                                  1 = 1
31          force_integer_mv                                            0 = 0
32          frame_size_override_flag                                    0 = 0
33          order_hint                                            0000010 = 2
40          primary_ref_frame                                         000 = 0
43          refresh_frame_flags                                  00001000 = 8
51          frame_refs_short_signaling                                  0 = 0
52          ref_frame_idx[0]                                          010 = 2
55          ref_frame_idx[1]                                          000 = 0
58          ref_frame_idx[2]                                          000 = 0
61          ref_frame_idx[3]                                          000 = 0
64          ref_frame_idx[4]                                          000 = 0
67          ref_frame_idx[5]                                          000 = 0
70          ref_frame_idx[6]                                          001 = 1
73          render_and_frame_size_different                             0 = 0
74          allow_high_precision_mv                                     1 = 1
75          is_filter_switchable                                        0 = 0
76          interpolation_filter                                       00 = 0
78          is_motion_mode_switchable                                   1 = 1
79          use_ref_frame_mvs                                           1 = 1
80          disable_frame_end_update_cdf                                0 = 0
81          uniform_tile_spacing_flag                                   1 = 1
82          tile_cols_log2                                              1 = 1
83          tile_rows_log2                                              1 = 1
84          context_update_tile_id                                     01 = 1
86          tile_size_bytes_minus1                                     00 = 0
88          base_q_idx                                           01111000 = 120
96          delta_q_y_dc.delta_coded                                    0 = 0
97          delta_q_u_dc.delta_coded                                    0 = 0
98          delta_q_u_ac.delta_coded                                    0 = 0
99          using_qmatrix                                               0 = 0
100         segmentation_enabled                                        0 = 0
101         delta_q_present                                             0 = 0
102         loop_filter_level[0]                                   000111 = 7
108         loop_filter_level[1]                                   000111 = 7
114         loop_filter_level[2]                                   001001 = 9
120         loop_filter_level[3]                                   001100 = 12
126         loop_filter_sharpness                                     000 = 0
129         loop_filter_delta_enabled                                   1 = 1
130         loop_filter_delta_update                                    0 = 0
131         cdef_damping_minus_3                                       01 = 1
133         cdef_bits                                                  00 = 0
135         cdef_y_pri_strength[0]                                   0000 = 0
139         cdef_y_sec_strength[0]                                     10 = 2
141         cdef_uv_pri_strength[0]                                  1011 = 11
145         cdef_uv_sec_strength[0]                                    10 = 2
147         tx_mode                                                     1 = 2
148         reference_select                                            1 = 1
149         skip_mode_present                                           1 = 1
150         allow_warped_motion                                         1 = 1
151         reduced_tx_set                                              0 = 0
152         is_global[1]                                                0 = 0
153         is_global[2]                                                0 = 0
154         is_global[3]                                                0 = 0
155         is_global[4]                                                0 = 0
156         is_global[5]                                                0 = 0
157         is_global[6]                                                0 = 0
158         is_global[7]                                                0 = 0
159         apply_grain                                                 1 = 1
160         grain_seed                                   1100101100011001 = 51993
176         update_grain                                                1 = 1
177         num_y_points                                             1110 = 14
181         point_y_value[0]                                     00010000 = 16
189         point_y_scaling[0]                                   00000000 = 0
197         point_y_value[1]                                     00011001 = 25
205         point_y_scaling[1]                                   10001000 = 136
213         point_y_value[2]                                     00100001 = 33
221         point_y_scaling[2]                                   10010000 = 144
229         point_y_value[3]                                     00101001 = 41
237         point_y_scaling[3]                                   10100000 = 160
245         point_y_value[4]                                     00110000 = 48
253         point_y_scaling[4]                                   10101000 = 168
261         point_y_value[5]                                     00111000 = 56
269         point_y_scaling[5]                                   10001000 = 136
277         point_y_value[6]                                     01000011 = 67
285         point_y_scaling[6]                                   10000000 = 128
293         point_y_value[7]                                     01010010 = 82
301         point_y_scaling[7]                                   10010000 = 144
309         point_y_value[8]                                     01100001 = 97
317         point_y_scaling[8]                                   10011000 = 152
325         point_y_value[9]                                     01110001 = 113
333         point_y_scaling[9]                                   10010000 = 144
341         point_y_value[10]                                    10000000 = 128
349         point_y_scaling[10]                                  10110000 = 176
357         point_y_value[11]                                    10001111 = 143
365         point_y_scaling[11]                                  10101000 = 168
373         point_y_value[12]                                    10011110 = 158
381         point_y_scaling[12]                                  10110000 = 176
389         point_y_value[13]                                    10110010 = 178
397         point_y_scaling[13]                                  10111000 = 184
405         chroma_scaling_from_luma                                    0 = 0
406         num_cb_points                                            1000 = 8
410         point_cb_value[0]                                    00010000 = 16
418         point_cb_scaling[0]                                  00000000 = 0
426         point_cb_value[1]                                    00010100 = 20
434         point_cb_scaling[1]                                  01000000 = 64
442         point_cb_value[2]                                    00011100 = 28
450         point_cb_scaling[2]                                  01011000 = 88
458         point_cb_value[3]                                    00111100 = 60
466         point_cb_scaling[3]                                  01101000 = 104
474         point_cb_value[4]                                    01011010 = 90
482         point_cb_scaling[4]                                  10001000 = 136
490         point_cb_value[5]                                    01101001 = 105
498         point_cb_scaling[5]                                  10100000 = 160
506         point_cb_value[6]                                    10000110 = 134
514         point_cb_scaling[6]                                  10101000 = 168
522         point_cb_value[7]                                    10101000 = 168
530         point_cb_scaling[7]                                  11010000 = 208
538         num_cr_points                                            1001 = 9
542         point_cr_value[0]                                    00010000 = 16
550         point_cr_scaling[0]                                  00000000 = 0
558         point_cr_value[1]                                    00011100 = 28
566         point_cr_scaling[1]                                  01100000 = 96
574         point_cr_value[2]                                    00111000 = 56
582         point_cr_scaling[2]                                  01010000 = 80
590         point_cr_value[3]                                    01000010 = 66
598         point_cr_scaling[3]                                  01100000 = 96
606         point_cr_value[4]                                    01010000 = 80
614         point_cr_scaling[4]                                  01101000 = 104
622         point_cr_value[5]                                    01101100 = 108
630         point_cr_scaling[5]                                  01100000 = 96
638         point_cr_value[6]                                    01111010 = 122
646         point_cr_scaling[6]                                  01110000 = 112
654         point_cr_value[7]                                    10001001 = 137
662         point_cr_scaling[7]                                  01110000 = 112
670         point_cr_value[8]                                    10101001 = 169
678         point_cr_scaling[8]                                  10110000 = 176
686         grain_scaling_minus_8                                      11 = 3
688         ar_coeff_lag                                               10 = 2
690         ar_coeffs_y_plus_128[0]                              10000000 = 128
698         ar_coeffs_y_plus_128[1]                              10000000 = 128
706         ar_coeffs_y_plus_128[2]                              01000110 = 70
714         ar_coeffs_y_plus_128[3]                              10000000 = 128
722         ar_coeffs_y_plus_128[4]                              10000000 = 128
730         ar_coeffs_y_plus_128[5]                              10000000 = 128
738         ar_coeffs_y_plus_128[6]                              00110100 = 52
746         ar_coeffs_y_plus_128[7]                              11100100 = 228
754         ar_coeffs_y_plus_128[8]                              01010101 = 85
762         ar_coeffs_y_plus_128[9]                              10000000 = 128
770         ar_coeffs_y_plus_128[10]                             01001101 = 77
778         ar_coeffs_y_plus_128[11]                             11010010 = 210
786         ar_coeffs_cb_plus_128[0]                             10000000 = 128
794         ar_coeffs_cb_plus_128[1]                             10000000 = 128
802         ar_coeffs_cb_plus_128[2]                             01001111 = 79
810         ar_coeffs_cb_plus_128[3]                             10000000 = 128
818         ar_coeffs_cb_plus_128[4]                             10000000 = 128
826         ar_coeffs_cb_plus_128[5]                             10000000 = 128
834         ar_coeffs_cb_plus_128[6]                             01011100 = 92
842         ar_coeffs_cb_plus_128[7]                             10010110 = 150
850         ar_coeffs_cb_plus_128[8]                             01100010 = 98
858         ar_coeffs_cb_plus_128[9]                             10000000 = 128
866         ar_coeffs_cb_plus_128[10]                            01011010 = 90
874         ar_coeffs_cb_plus_128[11]                            10000111 = 135
882         ar_coeffs_cb_plus_128[12]                            10100111 = 167
890         ar_coeffs_cr_plus_128[0]                             10000000 = 128
898         ar_coeffs_cr_plus_128[1]                             10000000 = 128
906         ar_coeffs_cr_plus_128[2]                             01010001 = 81
914         ar_coeffs_cr_plus_128[3]                             10000000 = 128
922         ar_coeffs_cr_plus_128[4]                             10000000 = 128
930         ar_coeffs_cr_plus_128[5]                             10000000 = 128
938         ar_coeffs_cr_plus_128[6]                             01100001 = 97
946         ar_coeffs_cr_plus_128[7]                             10011111 = 159
954         ar_coeffs_cr_plus_128[8]                             01100111 = 103
962         ar_coeffs_cr_plus_128[9]                             10000000 = 128
970         ar_coeffs_cr_plus_128[10]                            01100000 = 96
978         ar_coeffs_cr_plus_128[11]                            10001101 = 141
986         ar_coeffs_cr_plus_128[12]                            00011100 = 28
994         ar_coeff_shift_minus_6                                     10 = 2
996         grain_scale_shift                                          00 = 0
998         cb_mult                                              11110111 = 247
1006        cb_luma_mult                                         11000000 = 192
1014        cb_offset                                           000010010 = 18
1023        cr_mult                                              11100101 = 229
1031        cr_luma_mult                                         11000000 = 192
1039        cr_offset                                           000110110 = 54
1048        overlap_flag                                                0 = 0
1049        clip_to_restricted_range                                    1 = 1
Frame 2:  size 128x96  upscaled 128  render 128x96  subsample 2x2  bitdepth 8  tiles 2x2.
1050        zero_bit                                                    0 = 0
1051        zero_bit                                                    0 = 0
1052        zero_bit                                                    0 = 0
1053        zero_bit                                                    0 = 0
1054        zero_bit                                                    0 = 0
1055        zero_bit                                                    0 = 0
Tile Group
1056        tile_start_and_end_present_flag                             0 = 0
1057        zero_bit                                                    0 = 0
1058        zero_bit                                                    0 = 0
1059        zero_bit                                                    0 = 0
1060        zero_bit                                                    0 = 0
1061        zero_bit                                                    0 = 0
1062        zero_bit                                                    0 = 0
1063        zero_bit                                                    0 = 0
Packet: 146 bytes, pts 3, dts 3, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1000110100000001 = 141
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 01 = 1
27          show_frame                                                  1 = 1
28          error_resilient_mode                                        0 = 0
29          disable_cdf_update                                          0 = 0
30          allow_screen_content_tools                                  1 = 1
31          force_integer_mv                                            0 = 0
32          frame_size_override_flag                                    0 = 0
33          order_hint                                            0000011 = 3
40          primary_ref_frame                                         000 = 0
43          refresh_frame_flags                                  00000000 = 0
51          frame_refs_short_signaling                                  0 = 0
52          ref_frame_idx[0]                                          011 = 3
55          ref_frame_idx[1]                                          010 = 2
58          ref_frame_idx[2]                                          000 = 0
61          ref_frame_idx[3]                                          000 = 0
64          ref_frame_idx[4]                                          000 = 0
67          ref_frame_idx[5]                                          000 = 0
70          ref_frame_idx[6]                                          001 = 1
73          render_and_frame_size_different                             0 = 0
74          allow_high_precision_mv                                     1 = 1
75          is_filter_switchable                                        0 = 0
76          interpolation_filter                                       00 = 0
78          is_motion_mode_switchable                                   1 = 1
79          use_ref_frame_mvs                                           1 = 1
80          disable_frame_end_update_cdf                                0 = 0
81          uniform_tile_spacing_flag                                   1 = 1
82          tile_cols_log2                                              1 = 1
83          tile_rows_log2                                              1 = 1
84          context_update_tile_id                                     00 = 0
86          tile_size_bytes_minus1                                     00 = 0
88          base_q_idx                                           01111000 = 120
96          delta_q_y_dc.delta_coded                                    0 = 0
97          delta_q_u_dc.delta_coded                                    0 = 0
98          delta_q_u_ac.delta_coded                                    0 = 0
99          using_qmatrix                                               0 = 0
100         segmentation_enabled                                        0 = 0
101         delta_q_present                                             0 = 0
102         loop_filter_level[0]                                   000111 = 7
108         loop_filter_level[1]                                   000111 = 7
114         loop_filter_level[2]                                   001101 = 13
120         loop_filter_level[3]                                   001100 = 12
126         loop_filter_sharpness                                     000 = 0
129         loop_filter_delta_enabled                                   1 = 1
130         loop_filter_delta_update                                    0 = 0
131         cdef_damping_minus_3                                       01 = 1
133         cdef_bits                                                  00 = 0
135         cdef_y_pri_strength[0]                                   0000 = 0
139         cdef_y_sec_strength[0]                                     00 = 0
141         cdef_uv_pri_strength[0]                                  0000 = 0
145         cdef_uv_sec_strength[0]                                    00 = 0
147         tx_mode                                                     0 = 1
148         reference_select                                            0 = 0
149         allow_warped_motion                                         1 = 1
150         reduced_tx_set                                              0 = 0
151         is_global[1]                                                0 = 0
152         is_global[2]                                                0 = 0
153         is_global[3]                                                0 = 0
154         is_global[4]                                                0 = 0
155         is_global[5]                                                0 = 0
156         is_global[6]                                                0 = 0
157         is_global[7]                                                0 = 0
158         apply_grain                                                 1 = 1
159         grain_seed                                   1101100001001110 = 55374
175         update_grain                                                1 = 1
176         num_y_points                                             1110 = 14
180         point_y_value[0]                                     00010000 = 16
188         point_y_scaling[0]                                   00000000 = 0
196         point_y_value[1]                                     00011001 = 25
204         point_y_scaling[1]                                   10001000 = 136
212         point_y_value[2]                                     00100001 = 33
220         point_y_scaling[2]                                   10010000 = 144
228         point_y_value[3]                                     00101001 = 41
236         point_y_scaling[3]                                   10100000 = 160
244         point_y_value[4]                                     00110000 = 48
252         point_y_scaling[4]                                   10101000 = 168
260         point_y_value[5]                                     00111000 = 56
268         point_y_scaling[5]                                   10001000 = 136
276         point_y_value[6]                                     01000011 = 67
284         point_y_scaling[6]                                   10000000 = 128
292         point_y_value[7]                                     01010010 = 82
300         point_y_scaling[7]                                   10010000 = 144
308         point_y_value[8]                                     01100001 = 97
316         point_y_scaling[8]                                   10011000 = 152
324         point_y_value[9]                                     01110001 = 113
332         point_y_scaling[9]                                   10010000 = 144
340         point_y_value[10]                                    10000000 = 128
348         point_y_scaling[10]                                  10110000 = 176
356         point_y_value[11]                                    10001111 = 143
364         point_y_scaling[11]                                  10101000 = 168
372         point_y_value[12]                                    10011110 = 158
380         point_y_scaling[12]                                  10110000 = 176
388         point_y_value[13]                                    10110010 = 178
396         point_y_scaling[13]                                  10111000 = 184
404         chroma_scaling_from_luma                                    0 = 0
405         num_cb_points                                            1000 = 8
409         point_cb_value[0]                                    00010000 = 16
417         point_cb_scaling[0]                                  00000000 = 0
425         point_cb_value[1]                                    00010100 = 20
433         point_cb_scaling[1]                                  01000000 = 64
441         point_cb_value[2]                                    00011100 = 28
449         point_cb_scaling[2]                                  01011000 = 88
457         point_cb_value[3]                                    00111100 = 60
465         point_cb_scaling[3]                                  01101000 = 104
473         point_cb_value[4]                                    01011010 = 90
481         point_cb_scaling[4]                                  10001000 = 136
489         point_cb_value[5]                                    01101001 = 105
497         point_cb_scaling[5]                                  10100000 = 160
505         point_cb_value[6]                                    10000110 = 134
513         point_cb_scaling[6]                                  10101000 = 168
521         point_cb_value[7]                                    10101000 = 168
529         point_cb_scaling[7]                                  11010000 = 208
537         num_cr_points                                            1001 = 9
541         point_cr_value[0]                                    00010000 = 16
549         point_cr_scaling[0]                                  00000000 = 0
557         point_cr_value[1]                                    00011100 = 28
565         point_cr_scaling[1]                                  01100000 = 96
573         point_cr_value[2]                                    00111000 = 56
581         point_cr_scaling[2]                                  01010000 = 80
589         point_cr_value[3]                                    01000010 = 66
597         point_cr_scaling[3]                                  01100000 = 96
605         point_cr_value[4]                                    01010000 = 80
613         point_cr_scaling[4]                                  01101000 = 104
621         point_cr_value[5]                                    01101100 = 108
629         point_cr_scaling[5]                                  01100000 = 96
637         point_cr_value[6]                                    01111010 = 122
645         point_cr_scaling[6]                                  01110000 = 112
653         point_cr_value[7]                                    10001001 = 137
661         point_cr_scaling[7]                                  01110000 = 112
669         point_cr_value[8]                                    10101001 = 169
677         point_cr_scaling[8]                                  10110000 = 176
685         grain_scaling_minus_8                                      11 = 3
687         ar_coeff_lag                                               10 = 2
689         ar_coeffs_y_plus_128[0]                              10000000 = 128
697         ar_coeffs_y_plus_128[1]                              10000000 = 128
705         ar_coeffs_y_plus_128[2]                              01000110 = 70
713         ar_coeffs_y_plus_128[3]                              10000000 = 128
721         ar_coeffs_y_plus_128[4]                              10000000 = 128
729         ar_coeffs_y_plus_128[5]                              10000000 = 128
737         ar_coeffs_y_plus_128[6]                              00110100 = 52
745         ar_coeffs_y_plus_128[7]                              11100100 = 228
753         ar_coeffs_y_plus_128[8]                              01010101 = 85
761         ar_coeffs_y_plus_128[9]                              10000000 = 128
769         ar_coeffs_y_plus_128[10]                             01001101 = 77
777         ar_coeffs_y_plus_128[11]                             11010010 = 210
785         ar_coeffs_cb_plus_128[0]                             10000000 = 128
793         ar_coeffs_cb_plus_128[1]                             10000000 = 128
801         ar_coeffs_cb_plus_128[2]                             01001111 = 79
809         ar_coeffs_cb_plus_128[3]                             10000000 = 128
817         ar_coeffs_cb_plus_128[4]                             10000000 = 128
825         ar_coeffs_cb_plus_128[5]                             10000000 = 128
833         ar_coeffs_cb_plus_128[6]                             01011100 = 92
841         ar_coeffs_cb_plus_128[7]                             10010110 = 150
849         ar_coeffs_cb_plus_128[8]                             01100010 = 98
857         ar_coeffs_cb_plus_128[9]                             10000000 = 128
865         ar_coeffs_cb_plus_128[10]                            01011010 = 90
873         ar_coeffs_cb_plus_128[11]                            10000111 = 135
881         ar_coeffs_cb_plus_128[12]                            10100111 = 167
889         ar_coeffs_cr_plus_128[0]                             10000000 = 128
897         ar_coeffs_cr_plus_128[1]                             10000000 = 128
905         ar_coeffs_cr_plus_128[2]                             01010001 = 81
913         ar_coeffs_cr_plus_128[3]                             10000000 = 128
921         ar_coeffs_cr_plus_128[4]                             10000000 = 128
929         ar_coeffs_cr_plus_128[5]                             10000000 = 128
937         ar_coeffs_cr_plus_128[6]                             01100001 = 97
945         ar_coeffs_cr_plus_128[7]                             10011111 = 159
953         ar_coeffs_cr_plus_128[8]                             01100111 = 103
961         ar_coeffs_cr_plus_128[9]                             10000000 = 128
969         ar_coeffs_cr_plus_128[10]                            01100000 = 96
977         ar_coeffs_cr_plus_128[11]                            10001101 = 141
985         ar_coeffs_cr_plus_128[12]                            00011100 = 28
993         ar_coeff_shift_minus_6                                     10 = 2
995         grain_scale_shift                                          00 = 0
997         cb_mult                                              11110111 = 247
1005        cb_luma_mult                                         11000000 = 192
1013        cb_offset                                           000010010 = 18
1022        cr_mult                                              11100101 = 229
1030        cr_luma_mult                                         11000000 = 192
1038        cr_offset                                           000110110 = 54
1047        overlap_flag                                                0 = 0
1048        clip_to_restricted_range                                    1 = 1
Frame 3:  size 128x96  upscaled 128  render 128x96  subsample 2x2  bitdepth 8  tiles 2x2.
1049        zero_bit                                                    0 = 0
1050        zero_bit                                                    0 = 0
1051        zero_bit                                                    0 = 0
1052        zero_bit                                                    0 = 0
1053        zero_bit                                                    0 = 0
1054        zero_bit                                                    0 = 0
1055        zero_bit                                                    0 = 0
Tile Group
1056        tile_start_and_end_present_flag                             0 = 0
1057        zero_bit                                                    0 = 0
1058        zero_bit                                                    0 = 0
1059        zero_bit                                                    0 = 0
1060        zero_bit                                                    0 = 0
1061        zero_bit                                                    0 = 0
1062        zero_bit                                                    0 = 0
1063        zero_bit                                                    0 = 0",
            "av1b",
        );
    }
    /// Oracle: `ffmpeg -loglevel trace -f ivf -i av1meta.ivf -c copy -bsf:v trace_headers -f null -`; the packet carries HDR CLL/MDCV, ITU-T T.35, timecode, unknown metadata and padding OBUs spliced into the first frame.
    #[test]
    fn av1_metadata_padding_trace_matches_oracle() {
        run_trace_case(
            AV_CODEC_ID_AV1,
            "0a0a000000032dffcdaf90042a060103e80190802a1a0284d03e8033c286c41d4c0bb83d134042009896800000000180",
            &[
            (0, 0, 1, 1, "12000a0a000000032dffcdaf90042a060103e80190802a1a0284d03e8033c286c41d4c0bb83d1340420098968000000001802a0704b5003c1122802a0605140a3d43012a0463dead807a03aabb8032fc03140028d060820268a420aebad97899443bfec1cf0ca055c9a38be09a69e264f7ba6c1e3157bfe81fb88ca7505f07ad83a06dd8e63b54fb5948c9d8f2c5144d2318a697f14e5af1c3a185798ccf9e38de2499e37058a1df948611c91eefb4934f17cbe20769b68ed3e20d637d7c1e814ea24c2fead4ddb5eb44e52f9e84d30e284b51ed3f7baa896dc9778fd70041979f2ccccc253fbb44f9523c245c3600387a420cbad9226b86b94f8f97fbf6cd99307ddc3be66e86196617e817f1a65ae04980128afae6a78728b660cda285aaad01ac4120984f9f2698b68a6bc68380694e1958f978d4f0d4ac23bf21412f741bfef397847e41f98c371031ea7a031990e3ef96fd3222795f5d494ebc146011cf41e7ccb1e12bb83532b2b3ca0ff60073b5523ce43428182c83f4fa3f60e6d38cf00d47d158c440bf60aed2090751b11cceb6eafc2ed914af47954d8053e5e3cac8e27fb91c870539029abaedf3306f15a4789aea9719d8dff95a62a96a95b0e097164af981a87f9edac5ef908527cff9a6c1ef53cd6b56cb9254e14d87436510348893598124b01c6b5c21e977e47f49a5d2c45105785e98d8bfcbd003ff26ebf8c87912c112c02d5f5e67bfd70e4427776d9058e784274edbbdcf06a28a40743eb162cebc8ea042673ebe4e4d9da5eb5201497d2497d9aae6ed44aceb691c505f2bfff9915957912b3d6faab2")
            ],
            r"Extradata
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0101 = 5
53          max_frame_width_minus_1                               1011111 = 95
60          max_frame_height_minus_1                               111111 = 63
66          frame_id_numbers_present_flag                               0 = 0
67          use_128x128_superblock                                      0 = 0
68          enable_filter_intra                                         1 = 1
69          enable_intra_edge_filter                                    1 = 1
70          enable_interintra_compound                                  0 = 0
71          enable_masked_compound                                      1 = 1
72          enable_warped_motion                                        1 = 1
73          enable_dual_filter                                          0 = 0
74          enable_order_hint                                           1 = 1
75          enable_jnt_comp                                             0 = 0
76          enable_ref_frame_mvs                                        1 = 1
77          seq_choose_screen_content_tools                             1 = 1
78          seq_choose_integer_mv                                       1 = 1
79          order_hint_bits_minus_1                                   110 = 6
82          enable_superres                                             0 = 0
83          enable_cdef                                                 1 = 1
84          enable_restoration                                          0 = 0
85          high_bitdepth                                               0 = 0
86          mono_chrome                                                 0 = 0
87          color_description_present_flag                              0 = 0
88          color_range                                                 0 = 0
89          chroma_sample_position                                     00 = 0
91          separate_uv_delta_q                                         0 = 0
92          film_grain_params_present                                   0 = 0
93          trailing_one_bit                                            1 = 1
94          trailing_zero_bit                                           0 = 0
95          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000110 = 6
16          metadata_type                                        00000001 = 1
HDR CLL Metadata
24          max_cll                                      0000001111101000 = 1000
40          max_fall                                     0000000110010000 = 400
56          trailing_one_bit                                            1 = 1
57          trailing_zero_bit                                           0 = 0
58          trailing_zero_bit                                           0 = 0
59          trailing_zero_bit                                           0 = 0
60          trailing_zero_bit                                           0 = 0
61          trailing_zero_bit                                           0 = 0
62          trailing_zero_bit                                           0 = 0
63          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00011010 = 26
16          metadata_type                                        00000010 = 2
HDR MDCV Metadata
24          primary_chromaticity_x[0]                    1000010011010000 = 34000
40          primary_chromaticity_y[0]                    0011111010000000 = 16000
56          primary_chromaticity_x[1]                    0011001111000010 = 13250
72          primary_chromaticity_y[1]                    1000011011000100 = 34500
88          primary_chromaticity_x[2]                    0001110101001100 = 7500
104         primary_chromaticity_y[2]                    0000101110111000 = 3000
120         white_point_chromaticity_x                   0011110100010011 = 15635
136         white_point_chromaticity_y                   0100000001000010 = 16450
152         luminance_max                00000000100110001001011010000000 = 10000000
184         luminance_min                00000000000000000000000000000001 = 1
216         trailing_one_bit                                            1 = 1
217         trailing_zero_bit                                           0 = 0
218         trailing_zero_bit                                           0 = 0
219         trailing_zero_bit                                           0 = 0
220         trailing_zero_bit                                           0 = 0
221         trailing_zero_bit                                           0 = 0
222         trailing_zero_bit                                           0 = 0
223         trailing_zero_bit                                           0 = 0
Packet: 589 bytes, key frame, pts 0, dts 0, duration 1.
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0010 = 2
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000000 = 0
Temporal Delimiter
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0001 = 1
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00001010 = 10
Sequence Header
16          seq_profile                                               000 = 0
19          still_picture                                               0 = 0
20          reduced_still_picture_header                                0 = 0
21          timing_info_present_flag                                    0 = 0
22          initial_display_delay_present_flag                          0 = 0
23          operating_points_cnt_minus_1                            00000 = 0
28          operating_point_idc[0]                           000000000000 = 0
40          seq_level_idx[0]                                        00000 = 0
45          frame_width_bits_minus_1                                 0110 = 6
49          frame_height_bits_minus_1                                0101 = 5
53          max_frame_width_minus_1                               1011111 = 95
60          max_frame_height_minus_1                               111111 = 63
66          frame_id_numbers_present_flag                               0 = 0
67          use_128x128_superblock                                      0 = 0
68          enable_filter_intra                                         1 = 1
69          enable_intra_edge_filter                                    1 = 1
70          enable_interintra_compound                                  0 = 0
71          enable_masked_compound                                      1 = 1
72          enable_warped_motion                                        1 = 1
73          enable_dual_filter                                          0 = 0
74          enable_order_hint                                           1 = 1
75          enable_jnt_comp                                             0 = 0
76          enable_ref_frame_mvs                                        1 = 1
77          seq_choose_screen_content_tools                             1 = 1
78          seq_choose_integer_mv                                       1 = 1
79          order_hint_bits_minus_1                                   110 = 6
82          enable_superres                                             0 = 0
83          enable_cdef                                                 1 = 1
84          enable_restoration                                          0 = 0
85          high_bitdepth                                               0 = 0
86          mono_chrome                                                 0 = 0
87          color_description_present_flag                              0 = 0
88          color_range                                                 0 = 0
89          chroma_sample_position                                     00 = 0
91          separate_uv_delta_q                                         0 = 0
92          film_grain_params_present                                   0 = 0
93          trailing_one_bit                                            1 = 1
94          trailing_zero_bit                                           0 = 0
95          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000110 = 6
16          metadata_type                                        00000001 = 1
HDR CLL Metadata
24          max_cll                                      0000001111101000 = 1000
40          max_fall                                     0000000110010000 = 400
56          trailing_one_bit                                            1 = 1
57          trailing_zero_bit                                           0 = 0
58          trailing_zero_bit                                           0 = 0
59          trailing_zero_bit                                           0 = 0
60          trailing_zero_bit                                           0 = 0
61          trailing_zero_bit                                           0 = 0
62          trailing_zero_bit                                           0 = 0
63          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00011010 = 26
16          metadata_type                                        00000010 = 2
HDR MDCV Metadata
24          primary_chromaticity_x[0]                    1000010011010000 = 34000
40          primary_chromaticity_y[0]                    0011111010000000 = 16000
56          primary_chromaticity_x[1]                    0011001111000010 = 13250
72          primary_chromaticity_y[1]                    1000011011000100 = 34500
88          primary_chromaticity_x[2]                    0001110101001100 = 7500
104         primary_chromaticity_y[2]                    0000101110111000 = 3000
120         white_point_chromaticity_x                   0011110100010011 = 15635
136         white_point_chromaticity_y                   0100000001000010 = 16450
152         luminance_max                00000000100110001001011010000000 = 10000000
184         luminance_min                00000000000000000000000000000001 = 1
216         trailing_one_bit                                            1 = 1
217         trailing_zero_bit                                           0 = 0
218         trailing_zero_bit                                           0 = 0
219         trailing_zero_bit                                           0 = 0
220         trailing_zero_bit                                           0 = 0
221         trailing_zero_bit                                           0 = 0
222         trailing_zero_bit                                           0 = 0
223         trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000111 = 7
16          metadata_type                                        00000100 = 4
ITU-T T.35 Metadata
24          itu_t_t35_country_code                               10110101 = 181
32          itu_t_t35_payload_bytes[0]                           00000000 = 0
40          itu_t_t35_payload_bytes[1]                           00111100 = 60
48          itu_t_t35_payload_bytes[2]                           00010001 = 17
56          itu_t_t35_payload_bytes[3]                           00100010 = 34
64          trailing_one_bit                                            1 = 1
65          trailing_zero_bit                                           0 = 0
66          trailing_zero_bit                                           0 = 0
67          trailing_zero_bit                                           0 = 0
68          trailing_zero_bit                                           0 = 0
69          trailing_zero_bit                                           0 = 0
70          trailing_zero_bit                                           0 = 0
71          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000110 = 6
16          metadata_type                                        00000101 = 5
Timecode Metadata
24          counting_type                                           00010 = 2
29          full_timestamp_flag                                         1 = 1
30          discontinuity_flag                                          0 = 0
31          cnt_dropped_flag                                            0 = 0
32          n_frames                                            000010100 = 20
41          seconds_value                                          011110 = 30
47          minutes_value                                          101000 = 40
53          hours_value                                             01100 = 12
58          time_offset_length                                      00000 = 0
63          trailing_one_bit                                            1 = 1
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0101 = 5
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000100 = 4
16          metadata_type                                        01100011 = 99
Unknown Metadata
24          payload[0]                                           11011110 = 222
32          payload[1]                                           10101101 = 173
40          trailing_one_bit                                            1 = 1
41          trailing_zero_bit                                           0 = 0
42          trailing_zero_bit                                           0 = 0
43          trailing_zero_bit                                           0 = 0
44          trailing_zero_bit                                           0 = 0
45          trailing_zero_bit                                           0 = 0
46          trailing_zero_bit                                           0 = 0
47          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 1111 = 15
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                             00000011 = 3
Padding
16          obu_padding_byte[0]                                  10101010 = 170
24          obu_padding_byte[1]                                  10111011 = 187
32          trailing_one_bit                                            1 = 1
33          trailing_zero_bit                                           0 = 0
34          trailing_zero_bit                                           0 = 0
35          trailing_zero_bit                                           0 = 0
36          trailing_zero_bit                                           0 = 0
37          trailing_zero_bit                                           0 = 0
38          trailing_zero_bit                                           0 = 0
39          trailing_zero_bit                                           0 = 0
OBU header
0           obu_forbidden_bit                                           0 = 0
1           obu_type                                                 0110 = 6
5           obu_extension_flag                                          0 = 0
6           obu_has_size_field                                          1 = 1
7           obu_reserved_1bit                                           0 = 0
8           obu_size                                     1111110000000011 = 508
Frame Header
24          show_existing_frame                                         0 = 0
25          frame_type                                                 00 = 0
27          show_frame                                                  1 = 1
28          disable_cdf_update                                          0 = 0
29          allow_screen_content_tools                                  1 = 1
30          force_integer_mv                                            0 = 0
31          frame_size_override_flag                                    0 = 0
32          order_hint                                            0000000 = 0
39          render_and_frame_size_different                             0 = 0
40          allow_intrabc                                               0 = 0
41          disable_frame_end_update_cdf                                0 = 0
42          uniform_tile_spacing_flag                                   1 = 1
43          tile_cols_log2                                              0 = 0
44          tile_rows_log2                                                = 0
44          base_q_idx                                           10001101 = 141
52          delta_q_y_dc.delta_coded                                    0 = 0
53          delta_q_u_dc.delta_coded                                    0 = 0
54          delta_q_u_ac.delta_coded                                    0 = 0
55          using_qmatrix                                               0 = 0
56          segmentation_enabled                                        0 = 0
57          delta_q_present                                             1 = 1
58          delta_q_res                                                10 = 2
60          delta_lf_present                                            0 = 0
61          loop_filter_level[0]                                   000100 = 4
67          loop_filter_level[1]                                   000100 = 4
73          loop_filter_level[2]                                   000001 = 1
79          loop_filter_level[3]                                   001101 = 13
85          loop_filter_sharpness                                     000 = 0
88          loop_filter_delta_enabled                                   1 = 1
89          loop_filter_delta_update                                    0 = 0
90          cdef_damping_minus_3                                       10 = 2
92          cdef_bits                                                  01 = 1
94          cdef_y_pri_strength[0]                                   0000 = 0
98          cdef_y_sec_strength[0]                                     10 = 2
100         cdef_uv_pri_strength[0]                                  0000 = 0
104         cdef_uv_sec_strength[0]                                    10 = 2
106         cdef_y_pri_strength[1]                                   1011 = 11
110         cdef_y_sec_strength[1]                                     10 = 2
112         cdef_uv_pri_strength[1]                                  1011 = 11
116         cdef_uv_sec_strength[1]                                    10 = 2
118         tx_mode                                                     1 = 2
119         reduced_tx_set                                              0 = 0
Frame 0:  size 96x64  upscaled 96  render 96x64  subsample 2x2  bitdepth 8  tiles 1x1.
Tile Group",
            "av1meta",
        );
    }
    /// Oracle: `ffmpeg -loglevel trace -f hevc -i hevc_nosei.h265 -c copy -bsf:v trace_headers -f null -` (SEI removed); VPS/SPS/PPS extradata and PPS/slice segment headers of every packet.
    #[test]
    fn h265_pps_slice_trace_matches_oracle() {
        run_trace_case(
            AV_CODEC_ID_HEVC,
            "0000000140010c01ffff01600000030090000003000003001e959809000000000142010101600000030090000003000003001ea030810596566924caf01680800000030080000003028400000000014401c172b42240",
            &[
            (-9223372036854775808, -96000, 240000, 1, "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003001ea030810596566924caf016808000000300800000030284000000014401c172b422400000012801af26a7e6234c7e47cc2bc59cc59a1cabc2fbaf80509485f8182c7664768f1f3a97fffc8e0a395293ed134053f38f5ebdcde9b4f8b909f0d54de2504f3cbffaaadd06e200123813824d5814e995f0d76293f48f769717d2ea17734c8017d3f8e24d7ffb41dc3def9b2764a7c355e99b21b744c7ab8e7a70030d1bc4182dda4e2a07ad4ddd36e5a9fcdb3c4851dcc392ccf3bdb068915238bd69fb413fdf09e1f65cab05278a6a06907efa4e86d0cb17911bf5861964a664cebfaaad5d5d94c89e9f6081a46d4adb383a2956e396152137c19ad897d8cf19911b737cd113b18b74e95872e34a0f709921c9dc52c97293f3278c6b153938805910e6d0d8647fea428a5ed5a1062e6c1ed959a740b12e00cd7ffc483cc49c6788f3ac933c96cc05c67815d0f1862380c50a983f011e550cc782c352277ca86b54415e5de58cf4482bc7eca8263ed2f09695684bc74e8f56ef067a7ee4bdffb50533bd5a0771662d9df21e3ef472caf3b5dbf91f4876e2d865c82d73e930cd0844785322a644e166ca1d7d1a654cce741b6177d55788d2e348bea544e6fd676c6c4192cf9c80bd1a73f28be1c1e2aa104a320facc2983c152e3c29e9f33d89d738ec6ce493c20c214d4fd3569c71ba24b4e78574e47d4d94145b2eff77146a18e09d45cee2710b1d9799431c14098d6e5cb2bcc299588b63bd2eb5a78c6b704fbe4d7fe0b3d72e6efae2705dc0c24de08a2629e73c0163afc9f6d0d0e0cc957b46bcc0a1193a9544e4b6a5ad94b0864e3921379d1a401b07bee6621d3722288dca7125b2c06014382c597f0bb1adbc26f03942b1a56ef2ceee122d968197f3aec45a2c423f1f4b8cdec342fa8b53771d7d50dbd69ce8b9cb94433fb467f77cf341b88fca2991dfb650ddbef6b65e3ec479fb9f427888b583b816bc2a164308ef2ede085608ef03c649a7b109bd3f074bfa0986f3e41bb77b45e124ccaa01a8d363322b590d951a946d984d8957cd39f5cb51345166a6b70d0ded38d77ee58d2369f6f83e20d246d44e3fd37ad43ca26b82514c190f4e1173f6424949e8fc4d5e443d75b33fedc911735c1eae5846b5bc76e1ccccaef5d0a25e21526ec77288842cf6934f5652bf42f87900828b88ed55fffc2c516303aa9ed29efb62b09262bb76c9fbe2ad4750d396ae6fa258f32a6f368d3f294cd47c67343401d1c19f2af820f938e64a3af4ec8ef8f81436331413906d0d7d17d9955d9c3602dd59ec0b6a1cf56a8dd90afc8d62045247288f2f796ae45d02b0a299ad640aa45eb45f9b3d3d6184026933e7299567d27b2cce3e4b4c0a013ebb2e6ac167b020e82300db72f0ec3f377db5c7bc7160a092e157c8392fc4a3dd5f3317af3ffcfefd77b9b0ce889226382a7aa831ac87f05b92e8a1ec5e5a944f0b41519ef301f5c8b627038159e9a5f51de7050000352e175c77f79a2b819056df38ac4bd9c6f501b9627522304e8ea83ad81c6a7ec920815bdd07290adba8734ca3847757887642eb264950b6f80d607c72cbb5f1d10ace6d37ca5262bcf82ddcd52ac4ab27388716a3f4d2b81352477a4315f204f4cc9f408e598f457d03e19f1e7fcbfb1da82703a953e9b9a63bfcfabd138e027ce67bdd9d32932be280a989fee7ffed005d744e1f3ec4257243f66ebf124261b312a9f487ad5302d70c44ab2ba9f5b30030d6f1ed85386f9022b49705c05edc47d0f38a35db914ed37437137fa3a0717dcb6c094885a096478a9dbad4d8dbd1426032ab169669c3a5b915167ff52e374e84e5e7d6ad97be6514e19f1bdf3e"),
            (-9223372036854775808, 144000, 240000, 0, "000000010201d011578446444e3727f9db1ea999fa8e5a17dffff4779783038813e9e21a41134d886c0088f669ee12dc3d9cf67c624820b61082711d91b78e797919ad1b934ab68fff31d75f4311676120a383f6fa35dab025248f87ee6a7a49ce267f476c982a570de90a92fdef5ded3f30885e872c484b5f8c4551873c845b1022ef1ef189d8436896db543426c2f3a2aef43a045fcccb26d64b54f3f4d2fe7d7d2966b5ad8ea77c7974b61573d487c5e93ed0b9c32928ae7602029356632943cb88421a2ff76afe2d3033dc7b32444aab31a61c025e57464d96349f60143a541bc5006268f23988d9f189d9b947214fc0ca1f9233a2e34cb92638d7308161fb704377a13bd0894463d4f29a073dcc815c83a5650057fedfc5c2fd3746fee9b3bb0ebeed145eb1109facc613862c5342f385d28b6871aed884415a438ba60d1d76b49e456f6fdbb0ffd9eab12e2c00345b98cc38863e01fddabc0939575e5356995ff7f0e77d273459599b600790005b7d66bbde136b295615aece933c90c8440b87b7f060427c0a486ce3a1e53afa3bb636d0a639226f81473b0576a3674bde1fadd74c2d3b8926cd4e031f1fccac0c6f305a692953ca935f079808c904c121843f60796b78af074912e8c413561cb34bd37111989c642f8cfcf736c5a7dce0b9e1329e2aeccf413db334320c2915cec935cb17f003854490ea131fd25a736e8ab2e15d8ccc29c0fe838ff60627151f952a2c98f971f3008406322b5e2d9349b179761ef242e252e4027bff5a86ea604c368ef148744e64e5ad0847d604633f20f1e486ae"),
            (-9223372036854775808, 384000, 240000, 0, "000000010001e024bf8623fe9b4a873b77fc73b763978f175d74c91108ff68a0c11457bc2f4b1fb7cf88376454e08db8b40d409ce076d917db9252a75cba2d33d7c72fc98706670f8a109d6ba98a7f89edb6d370c3efa3632a27c93f5da8a9af16472ed1579838a90327c50cf941b6412671e182bfc07b174784a055731725db7aac2c4de8236ca7ba43cefc741cd4d66b85866bfd0e591663b5a7350bfa97302ee4d7dfb3dc3807231a9afd3cd723c33a5c275e8a0ba03f08b43327de6f88d641875c081e0eeb4cfd42351cb6afb7f5261e75b55876c50afcc1b8982670831e5d8684ddc9f90ea5e11a")
            ],
            r"Extradata
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 34(PPS), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00001 = 1
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       1 = 1
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00001 = 1
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       1 = 1
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                       0000001100001 = 96
137         pic_height_in_luma_samples                      0000001000001 = 64
150         conformance_window_flag                                     0 = 0
151         bit_depth_luma_minus8                                       1 = 0
152         bit_depth_chroma_minus8                                     1 = 0
153         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
158         sps_sub_layer_ordering_info_present_flag                    1 = 1
159         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
164         sps_max_num_reorder_pics[0]                               011 = 2
167         sps_max_latency_increase_plus1[0]                       00110 = 5
172         log2_min_luma_coding_block_size_minus3                      1 = 0
173         log2_diff_max_min_luma_coding_block_size                00100 = 3
178         log2_min_luma_transform_block_size_minus2                   1 = 0
179         log2_diff_max_min_luma_transform_block_size             00100 = 3
184         max_transform_hierarchy_depth_inter                         1 = 0
185         max_transform_hierarchy_depth_intra                         1 = 0
186         scaling_list_enabled_flag                                   0 = 0
187         amp_enabled_flag                                            0 = 0
188         sample_adaptive_offset_enabled_flag                         1 = 1
189         pcm_enabled_flag                                            0 = 0
190         num_short_term_ref_pic_sets                                 1 = 0
191         long_term_ref_pics_present_flag                             0 = 0
192         sps_temporal_mvp_enabled_flag                               1 = 1
193         strong_intra_smoothing_enabled_flag                         1 = 1
194         vui_parameters_present_flag                                 1 = 1
195         aspect_ratio_info_present_flag                              1 = 1
196         aspect_ratio_idc                                     00000001 = 1
204         overscan_info_present_flag                                  0 = 0
205         video_signal_type_present_flag                              1 = 1
206         video_format                                              101 = 5
209         video_full_range_flag                                       0 = 0
210         colour_description_present_flag                             0 = 0
211         chroma_loc_info_present_flag                                0 = 0
212         neutral_chroma_indication_flag                              0 = 0
213         field_seq_flag                                              0 = 0
214         frame_field_info_present_flag                               0 = 0
215         default_display_window_flag                                 0 = 0
216         vui_timing_info_present_flag                                1 = 1
217         vui_num_units_in_tick        00000000000000000000000000000001 = 1
249         vui_time_scale               00000000000000000000000000000101 = 5
281         vui_poc_proportional_to_timing_flag                         0 = 0
282         vui_hrd_parameters_present_flag                             0 = 0
283         bitstream_restriction_flag                                  0 = 0
284         sps_extension_present_flag                                  0 = 0
285         rbsp_stop_one_bit                                           1 = 1
286         rbsp_alignment_zero_bit                                     0 = 0
287         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100010 = 34
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pps_pic_parameter_set_id                                    1 = 0
17          pps_seq_parameter_set_id                                    1 = 0
18          dependent_slice_segments_enabled_flag                       0 = 0
19          output_flag_present_flag                                    0 = 0
20          num_extra_slice_header_bits                               000 = 0
23          sign_data_hiding_enabled_flag                               1 = 1
24          cabac_init_present_flag                                     0 = 0
25          num_ref_idx_l0_default_active_minus1                        1 = 0
26          num_ref_idx_l1_default_active_minus1                        1 = 0
27          init_qp_minus26                                             1 = 0
28          constrained_intra_pred_flag                                 0 = 0
29          transform_skip_enabled_flag                                 0 = 0
30          cu_qp_delta_enabled_flag                                    1 = 1
31          diff_cu_qp_delta_depth                                    010 = 1
34          pps_cb_qp_offset                                            1 = 0
35          pps_cr_qp_offset                                            1 = 0
36          pps_slice_chroma_qp_offsets_present_flag                    0 = 0
37          weighted_pred_flag                                          1 = 1
38          weighted_bipred_flag                                        0 = 0
39          transquant_bypass_enabled_flag                              0 = 0
40          tiles_enabled_flag                                          0 = 0
41          entropy_coding_sync_enabled_flag                            0 = 0
42          pps_loop_filter_across_slices_enabled_flag                  1 = 1
43          deblocking_filter_control_present_flag                      0 = 0
44          pps_scaling_list_data_present_flag                          0 = 0
45          lists_modification_present_flag                             0 = 0
46          log2_parallel_merge_level_minus2                            1 = 0
47          slice_segment_header_extension_present_flag                 0 = 0
48          pps_extension_present_flag                                  0 = 0
49          rbsp_stop_one_bit                                           1 = 1
50          rbsp_alignment_zero_bit                                     0 = 0
51          rbsp_alignment_zero_bit                                     0 = 0
52          rbsp_alignment_zero_bit                                     0 = 0
53          rbsp_alignment_zero_bit                                     0 = 0
54          rbsp_alignment_zero_bit                                     0 = 0
55          rbsp_alignment_zero_bit                                     0 = 0
Packet: 1368 bytes, key frame, no pts, dts -96000, duration 240000.
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 34(PPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 20(IDR_N_LP), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00001 = 1
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       1 = 1
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00001 = 1
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       1 = 1
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                       0000001100001 = 96
137         pic_height_in_luma_samples                      0000001000001 = 64
150         conformance_window_flag                                     0 = 0
151         bit_depth_luma_minus8                                       1 = 0
152         bit_depth_chroma_minus8                                     1 = 0
153         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
158         sps_sub_layer_ordering_info_present_flag                    1 = 1
159         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
164         sps_max_num_reorder_pics[0]                               011 = 2
167         sps_max_latency_increase_plus1[0]                       00110 = 5
172         log2_min_luma_coding_block_size_minus3                      1 = 0
173         log2_diff_max_min_luma_coding_block_size                00100 = 3
178         log2_min_luma_transform_block_size_minus2                   1 = 0
179         log2_diff_max_min_luma_transform_block_size             00100 = 3
184         max_transform_hierarchy_depth_inter                         1 = 0
185         max_transform_hierarchy_depth_intra                         1 = 0
186         scaling_list_enabled_flag                                   0 = 0
187         amp_enabled_flag                                            0 = 0
188         sample_adaptive_offset_enabled_flag                         1 = 1
189         pcm_enabled_flag                                            0 = 0
190         num_short_term_ref_pic_sets                                 1 = 0
191         long_term_ref_pics_present_flag                             0 = 0
192         sps_temporal_mvp_enabled_flag                               1 = 1
193         strong_intra_smoothing_enabled_flag                         1 = 1
194         vui_parameters_present_flag                                 1 = 1
195         aspect_ratio_info_present_flag                              1 = 1
196         aspect_ratio_idc                                     00000001 = 1
204         overscan_info_present_flag                                  0 = 0
205         video_signal_type_present_flag                              1 = 1
206         video_format                                              101 = 5
209         video_full_range_flag                                       0 = 0
210         colour_description_present_flag                             0 = 0
211         chroma_loc_info_present_flag                                0 = 0
212         neutral_chroma_indication_flag                              0 = 0
213         field_seq_flag                                              0 = 0
214         frame_field_info_present_flag                               0 = 0
215         default_display_window_flag                                 0 = 0
216         vui_timing_info_present_flag                                1 = 1
217         vui_num_units_in_tick        00000000000000000000000000000001 = 1
249         vui_time_scale               00000000000000000000000000000101 = 5
281         vui_poc_proportional_to_timing_flag                         0 = 0
282         vui_hrd_parameters_present_flag                             0 = 0
283         bitstream_restriction_flag                                  0 = 0
284         sps_extension_present_flag                                  0 = 0
285         rbsp_stop_one_bit                                           1 = 1
286         rbsp_alignment_zero_bit                                     0 = 0
287         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100010 = 34
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pps_pic_parameter_set_id                                    1 = 0
17          pps_seq_parameter_set_id                                    1 = 0
18          dependent_slice_segments_enabled_flag                       0 = 0
19          output_flag_present_flag                                    0 = 0
20          num_extra_slice_header_bits                               000 = 0
23          sign_data_hiding_enabled_flag                               1 = 1
24          cabac_init_present_flag                                     0 = 0
25          num_ref_idx_l0_default_active_minus1                        1 = 0
26          num_ref_idx_l1_default_active_minus1                        1 = 0
27          init_qp_minus26                                             1 = 0
28          constrained_intra_pred_flag                                 0 = 0
29          transform_skip_enabled_flag                                 0 = 0
30          cu_qp_delta_enabled_flag                                    1 = 1
31          diff_cu_qp_delta_depth                                    010 = 1
34          pps_cb_qp_offset                                            1 = 0
35          pps_cr_qp_offset                                            1 = 0
36          pps_slice_chroma_qp_offsets_present_flag                    0 = 0
37          weighted_pred_flag                                          1 = 1
38          weighted_bipred_flag                                        0 = 0
39          transquant_bypass_enabled_flag                              0 = 0
40          tiles_enabled_flag                                          0 = 0
41          entropy_coding_sync_enabled_flag                            0 = 0
42          pps_loop_filter_across_slices_enabled_flag                  1 = 1
43          deblocking_filter_control_present_flag                      0 = 0
44          pps_scaling_list_data_present_flag                          0 = 0
45          lists_modification_present_flag                             0 = 0
46          log2_parallel_merge_level_minus2                            1 = 0
47          slice_segment_header_extension_present_flag                 0 = 0
48          pps_extension_present_flag                                  0 = 0
49          rbsp_stop_one_bit                                           1 = 1
50          rbsp_alignment_zero_bit                                     0 = 0
51          rbsp_alignment_zero_bit                                     0 = 0
52          rbsp_alignment_zero_bit                                     0 = 0
53          rbsp_alignment_zero_bit                                     0 = 0
54          rbsp_alignment_zero_bit                                     0 = 0
55          rbsp_alignment_zero_bit                                     0 = 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          010100 = 20
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          no_output_of_prior_pics_flag                                0 = 0
18          slice_pic_parameter_set_id                                  1 = 0
19          slice_type                                                011 = 2
22          slice_sao_luma_flag                                         1 = 1
23          slice_sao_chroma_flag                                       1 = 1
24          slice_qp_delta                                          00100 = 2
29          slice_loop_filter_across_slices_enabled_flag                1 = 1
30          alignment_bit_equal_to_one                                  1 = 1
31          alignment_bit_equal_to_zero                                 0 = 0
Packet: 582 bytes, no pts, dts 144000, duration 240000.
nal_unit_type: 1(TRAIL_R), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000001 = 1
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                010 = 1
21          slice_pic_order_cnt_lsb                              00000010 = 2
29          short_term_ref_pic_set_sps_flag                             0 = 0
30          num_negative_pics                                         010 = 1
33          num_positive_pics                                           1 = 0
34          delta_poc_s0_minus1[0]                                    010 = 1
37          used_by_curr_pic_s0_flag[0]                                 1 = 1
38          slice_temporal_mvp_enabled_flag                             1 = 1
39          slice_sao_luma_flag                                         1 = 1
40          slice_sao_chroma_flag                                       1 = 1
41          num_ref_idx_active_override_flag                            0 = 0
42          luma_log2_weight_denom                                0001000 = 7
49          delta_chroma_log2_weight_denom                              1 = 0
50          luma_weight_l0_flag[0]                                      0 = 0
51          chroma_weight_l0_flag[0]                                    0 = 0
52          five_minus_max_num_merge_cand                             011 = 2
55          slice_qp_delta                                          00100 = 2
60          slice_loop_filter_across_slices_enabled_flag                0 = 0
61          alignment_bit_equal_to_one                                  1 = 1
62          alignment_bit_equal_to_zero                                 0 = 0
63          alignment_bit_equal_to_zero                                 0 = 0
Packet: 234 bytes, no pts, dts 384000, duration 240000.
nal_unit_type: 0(TRAIL_N), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000000 = 0
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                  1 = 0
19          slice_pic_order_cnt_lsb                              00000001 = 1
27          short_term_ref_pic_set_sps_flag                             0 = 0
28          num_negative_pics                                         010 = 1
31          num_positive_pics                                         010 = 1
34          delta_poc_s0_minus1[0]                                      1 = 0
35          used_by_curr_pic_s0_flag[0]                                 1 = 1
36          delta_poc_s1_minus1[0]                                      1 = 0
37          used_by_curr_pic_s1_flag[0]                                 1 = 1
38          slice_temporal_mvp_enabled_flag                             1 = 1
39          slice_sao_luma_flag                                         1 = 1
40          slice_sao_chroma_flag                                       1 = 1
41          num_ref_idx_active_override_flag                            0 = 0
42          mvd_l1_zero_flag                                            0 = 0
43          collocated_from_l0_flag                                     0 = 0
44          five_minus_max_num_merge_cand                             011 = 2
47          slice_qp_delta                                        0001000 = 4
54          slice_loop_filter_across_slices_enabled_flag                1 = 1
55          alignment_bit_equal_to_one                                  1 = 1",
            "h265",
        );
    }
    /// Oracle: `ffmpeg -loglevel trace -f hevc -i hevc2_nosei.h265 -c copy -bsf:v trace_headers -f null -` for a 10-bit stream with 2x2 tiles, WPP and weighted prediction (SEI removed).
    #[test]
    fn h265_pps_slice_ext_trace_matches_oracle() {
        run_trace_case(
            AV_CODEC_ID_HEVC,
            "0000000140010c01ffff02200000030090000003000003001e959809000000000142010102200000030090000003000003001ea0102061365959a4932bc05a020000030002000003000a1000000000014401c172b6312240",
            &[
            (-9223372036854775808, -96000, 240000, 1, "0000000140010c01ffff02200000030090000003000003001e9598090000000142010102200000030090000003000003001ea0102061365959a4932bc05a020000030002000003000a10000000014401c172b63122400000012801af26b781377a7d10b2e47caea22c83ef0ea2e3a8c9156cb334050a0c2094a6fa39e776483490cbbc4e7491aadf2bda12510b9a97402ff6feda163a053029df7cf17b33301d61a27ad5094c5b1f40c748146d085e2e6d40383abd016810bac72be770c99580d03b8650ffe096466b43fd8f11d7b528ba49a7a71c87ab25cf396e060530aa0e6a593b39bae3774c2e54b4d4a8d4344e38b26fadd4b0602cb00c52fad606ee0f5c753ee7af8a6f8e01d774421ffd5f6e101014aaf5e6bfafbff980bc3a05b065c5d09a03e2e4ffb0b7b662bcc6ee5e24552127ec3f9dca57c49496e1558c8e0334a7741bdc2d28687f23989174a5e4ba65d1fd652ce54bb4f256e1cdb01ca96c09a481c2724308b4df7efffa9c915ad750a36bc5a62da2193e7cbcd892e1bbc326d5dae6edb1d72c0d941158c6c6ba644def140ba23bcf08963c60e7c0b04c1b467e365cf5be5b89289725b5af7e4130a36c03d878a067519eff03a1b8c0aa52167f2c39d19c19820d8e3ebba6a3a4a5d9547171bc607c731830dd76aedb82b5b32bb5b5446fbd786c2cf99cc89f11e8fead1ba269b398db2dc0fd06c7b4ea4aca7f3eab9748d7d455a9c6e59fdd1e91fa5f24bb2f0b8a79a9920c93fd1ad6d050562400e9195f1e8782b5539e205bad63abea6ba17d20ec79839eea5fa86d3c2f0098ee37af1bde4190d950771b2733a704e6db21f081c943c89b22e66e97b83531aea8212891efeebb651c77dc52eb3a4e2178d8e74ac18d5aea3e50009006c4600853bb2525624963c630c18c2fd5b964116710ea99b328b10900738783a986d98a2ad4439623402216b400b5a411fb0264f7eb63adb5e57970da502a8894b0115f4e52aa0584ca1599afafcb1c2a596837027a4085a71f79c8bb37ff2a0a7c2cbac624f2fa9dd2418d8917238f43408139c807077c77a8bd60a8a3cddbac4b32d9fe4cefee056019dc229cdf001de9f32a1825b7b6194108960573a3646f3018138632fb561dd805405ae8bfc090ac89281b33a4aa32840236b01d4fb03bfc9f80e9017b2bccd3f9ffe21f0720e44aa5e6dc82e9fb2d0f346cc59feb75eb958b3c5514dde589570eca56bc9191d12359de4604ee4c6007086ff269373431933a0e09084ba487d87cf1025fa2f7b1b9bea207a78f1397b11a86c25f26fe342c07c9f1a115b0262422ba71811c4d45064ed47de08fc87c8c40f2f0c129f45d24d11ed876f1a8bb3f90560d44f2274cfb88f1340e4ec8010d5a339ff1dea40c38618560e8a7a9ca74f013c38b40ec9e0679a928030bcaa24ca27f40df11fbc3bd7e304809ea49a78340e129c830de19b78ab5bbabe90ae00dc981fc0684d70bdef9d0f4034fddca9cc402e4e8230560d33043b35d299f44d8e4d277a22fb5a31e221b360e914d46d59b8aaed0e39729ef72828377a9d5f9bec8ae50fd7f816c81e36565e667f8f588426bf019d81d5203ab5bedb7d765a1cd8a313623488203af79595e08bc4b31bbc349cabc2b872319d5bf33dd2843e3d9a8510d76375beb8c662c9622a76ae0772f34703dffc8ed5c72e6149287f30ac21c005a8950b145a600811c2846bf58640931a9aced0958a2a4e1474fc87599425256737e8626b9bf944179787a66fd426f33c573f2b8734d591bcbf92bc0253c16769f323bb6cc996c80c45793d3acfeab3d426166bffde35455d326897a4013c8f516abcd3078a451f1e7356fb08fd3534d979c46f833a334ba0b5d13842e2ac52301d63536378dc65ebf0950802ab5a80f5c1a8df7f37532b5f619e4417ba49228599e9cfda73486554b9f0c142ed7fc2c7b9b8c0dbb6b658e8bf66d0988c70ed6f6be2a91c61430648a1ae589849a15108979c9bd646083c86fc9faeee59870070f4d28fde7fed3eba9ab49498d13ee19febfffa3a5db058f86c94809a75f55d7e2011c37e05ce709991adbcf4cb378c77d3d9181dfc7f7ec7347b02724280eaf6a938005b034bb2093a0fc35007e8d643df858dffda9fc48ad7c5c97a5b2cd9e64dff9f932d5977ddf2c1d495b218f4d7a3fab001a632fffed51983d988c723d649a6c84b77d779b5c9da2d863a3529bea9c22fd81a9d69c559f6a52665e213319ea23cd1045388866c02beae906d6781599bbc8b26fd234106ce3a26ed85e819db8b679252ecbe8966d34db13b9c581f8e81ad27f80b70c7f6a61ea1dae49a2802ab651dfaa51161d53d76e50a2d90807bb6ad31818b123be5f246179d852830f94b5af4f8ce63660f87c6e92d1b0fe5b642f9e21a62a91baff4e18f4cdfa67276ee742949852ce8173aa86432c2e1a0013cbc819ee48c3a96a5acdb71a17a2d4b7fd1a7fd1625fed72327d6b0829908a2fbaeb2e9be49f2b81d39dfe83b18547cf15b658ad0cdda55b583b064a164e654243accf3c7a325b21be3c696bbdbd0269479426ac29c26446c350033d77c68b40b5784b60fb052949e3a85da631f8e63656090e3c35939ad8b0a243b646eaf5f2bd50dd434db2a2a5744fca3cc9c44646669c716a8c87e7f17c3be4694281889f4f4a465e5ae14592d6a579d7475f64c3fea80c03f96b4b19c6880e3ff3759b9a714b9480879dd3f6c934ed57ccbf0bfc02f90c96e78ce17c376e7dc7b3f73c7a9ca3f00ee1bde996febdf753b37edc87a50581ad8ad4b9f0700c1065761c6e2e3475d89d13cbf2222b32193a28e780b12cbe3e6c5b7bf2238c856cdcccf424f8dfe213c6d7912c7f3484b65e7b908f806227a54f63ce46e274c5ed926a83779df1321c3eb76860e07e9fa9f1f204b1e3e94a4d05eb30ff48bb2fcf9fdbf1263f4039b297b2473d806fbbc53ed36f001c08f62db57e525a20bf996f2c187b998c80024d5680"),
            (-9223372036854775808, 144000, 240000, 0, "000000010201d0294be11191167fffffffffab0f8e3f7ea35044da9fffcfebd52f8d925d7b1fec171f232a7247f0da40a339571856e19bbd2a99ec3be4e95fb9bc307871a0e23b60fb7efb3762bf2fe45616d23fd6e38656023fe55b02cc60e40885fe2cfe20d7afdde298e053bcc3efa806aa92f378fe2321010eb9cdab6d514ed00f944d914f0c2c810bf16648f47e1a50c83ff90eed72cc8ffe702bf3039a8c334a7390c404edbc24d33f4605d926d6e5a8faf889c83d1fe7f76c16a37a4fc574541fb4795145bf747ffb89709b737f48b3635c5f7ba61c51e819ac0d1e05adb70d327501c28a12645fbd3dba194041c7ffdff3551c38189a25737e712a1a0bd048987916b52e8931a9ed18a267440a35f4695a97271e5b6b7e40d28f2778c296ca6dc7c17be824bba1b1a70e6c1c0f170acb7bfd5adb74a3c7c18073c41907e589326f8704987719838e5eb0e9c783b4cdadabdba9fa4d78b93d8eaf729fc7bafaa91604155b37d659e57d71d37f1fc2a274704ba4963bf14254ee3823fabdff0f2cd3b687f11e6314079c5a15a35f6640badbb347f80987ec8d70871e72bb4050ef5597648702724d1c0b5b93fde6ecb0c600287471685463faf53ced38ac5c0ba114d0fdd826e4f7c581350b5fd9573d09981bd661cf0d4acef81adcc6a179f811a6a8b105780fc18ed9b5765875abea57f1f59362b6717556638fbed95504876a752c2dd3bfa8edeaf3bf1803472707480c819d3f1a621292c4a0c87a8f99bda6cb65d31641df8005dcf33266f9c880f7587261c4a9fefa9c5d6ab20e6ebee8f1ff104fd7c17fc4e91413065caef236058bfaec8a1516feeafd35e38c14539672501de02e62f650eb76bda4124120c99d703fbd31f4bb221c0baf6f37103e82ccd4f80d72c38234f616eec4492a9ad773c7dfb2f02d7c59573df7a6494c592fb5ac254adbe2bece0a4da63b70e18c16a029125b352197862bd18318cf435e3bb1d6c64cd8f8798d4b73e32df2a74ab5a88d377fb13f7fb3db441c87bf3686252393db9a58b86fb2be28a2b53b985d848fdda8480b40c7d3bc3e35de4a334dde38c02fc79fee9e1574bc31abe15844adafdf7d143a40a2e4ee80972c11a5eb56178634c1dd3c9821f4f75a6a54e2b5996cb83fd19fac6bbe08a15b8ffddcd0b17d0d7a7032d4cfd2ab5ce40325aad71bf536b2f503fd0271599d1c4b60e7e726f6ee94af8a6002409299fc03960c34d8d6b61c49540614b705d6d553ae44be5c2747c655e7318f4ae49f13058d8a5f3ea1389288f7a3bde561d6929c6f4f2cf4ebfff976ca4b350b6105a63a605d9252b50dd7213839814e68861a276b43cb9e713357c1799ef9d35feeb2135556639d8b1643216e8f30c75ae35bbb0f96893978d9ce58099baf5250924670439569678a8e3cc0952ccb6fc80bf0b2daf3b7e3851627d9ea028e37730a074395b8f50cfa6a89af3c5e2d45875561a3e4cf21e9d45832222e0ca1c25e0247ac05587fe13c7b08e571bbca394ece82a406ce30c9ecc0d1ad66f82d9d80d43d21c7ca17273cdb488cd651029c6d8470489ced3d8a7c0b3a53dccab65071d56a7ee6b1898a03b4d4155ca83150c790acd3603b309719ab490875aa9b165bab8123247af00809234ad5eea2d91c3adb7a72db45aad8b24ec53b7debfce5f65dddf5d5bb73d5e3494d0e802d63b37b4aa5a0e07a4c64bcc2f4eb6469d7db557f037fee7af309df5c1c07144709e8cbdab5d0db1671875e5ffeb6dc000f4a81178f42135fd0c10af09a09423bf381b62b00b378711d996c8b7bdc26f77778decd90049a0288d5083c44e58034e881274a3849c0d65c477a358b16ea1d9951e92e9c03a6c8499af182522701ce5269b444d23bd02a9c0c7032f415f2beab33bfa20ce7ad728a10f4fb05a0760b1a7ad6aeb927463a3f5375f0d966777f1901ee9153649f07baca968f125c4391bcc0"),
            (-9223372036854775808, 384000, 240000, 0, "000000010201e0649d78110664fef9ce4dcf0f73acca6141de05862d1b159ee58a1767fd58e3c5356ed2dbe40bd2a931274d13358a23d1045247a97ba3cbdd2d8286ebc891790e5c0ee3bfa1351ac7a7c930dcfae83f44a9f0b034a8abf7dea1bbc0f53db8137f5b47c205c3951f78bc1f6068616d672e63c6400d1fa0d2784a26bb193e6c38ff123bf4040d4a6e8bfe4e8cf344b0ded2489e53f7e3a8d6eb4d5883ebb85010dae17d6be13412c98804520d3abc51725030b39181da6b050eb433a92b434ea4f133f84395324bef7455cebafff272d6aa837915816d46533380fbda1ba97339148e2b745f4ca39db2e16907deb506706094adb7c065b08a6a25c30b9e6fff25f7f67573c0378b60dbfdc11b56a1f93e808b3c57912338ef8f08257e243a74ec981f2821a30a8fdbac89e381ca300be8de04daf04a3e77e6ed708e027e91e59b7570b3ed19c230c3ef9e4293aa2cdd58c90a633857e115c401645b25e57a8724878d500912f33c395d0facb6ef9ed3fd9101a529ac16a6848bf7a9908d681ac88a616e8a940a0885f4c67357eba432c386a8c339ddf81593cf7dae19bbc07a07c7ff4e25c347b334fef8e8a741c41dc5bdc1cb405081bcb73359568523af01c82416e60e31517185a83ca8d68e0f2d1d232636791ba1f94fe599e0c7f383170ec7f832b60e0d52272cc56048c5bdbe0c9ff9ebb210888088adfbcf35e19dbf0a9e536eb0c9ad42244f4e0790dabb0125a5c182455b4a8a5795e538be2c403958feea4143ad04a023b73cde12c9ad06297785e137ce09b71bc38ff343c36bea91dc44b217eea6273c26d6fe7f505e75b3c194ae503f3476ad58abe16941568a3f1255c89876e4b2eb61aff83d9db8c710e0b53bcf782c6a57fcce4f0c24db4591b5a8b82bda343b0688765d0d0c36202bd3843513a244045154c96c8b1103aa612c1e329478c229a786fd39f22bbcb6309861711a5b7a0e89f499d7fa3e611dd556f4061360a07f8cd1e7a23b4d1d586dea93ea92480e3faf7f38e179779ea383aefe38655a2ef96c36789b449a1e0f785360477d6122348f8eea661480dd9dcfbdcf85175ca72b396de315969c815a4757b04c1e44918b6a85d790d389c59c3034641b2eb963a8fc345c4835ab084841331b4ce16563ffe884b8aa50e66b318ba05ee48e70c59588a1f020e26d80"),
            (-9223372036854775808, 624000, 240000, 0, "000000010001e024f55fa22180c460fee04950e7d7c95e231b5cec1f697788a4028830547d902c36e2f9ec972b96a85e341f965ef0a025e56184f8ef71f8333754c3efb513103019d59bfd9911e6c59a4993f95294678edd42aaaba8b99548e50305f54f36623701f4f919e171f79532b1c58a10fb4d6e996adf370fd74f2a5ece336452f617424417d7baf6ee15763e4a2b78c3aa05f2d89a3284c1a7f52328c3f8dd62d625803cac04d47922768703fe5638cbccf5d3860282dc6f2b0990c9a63c98871a1f9605253ef768352e3102e1838d398753c1e9f376e61eddcbcaa1eb2acc10cf6fc23e88892589138cb4ea427fff214b6c3880747bb8412fb70e3ec85bddd674381e47863b46c207a15063537af98c632e1680d4f6f38558f1a2a67ab2b7ca5850b71d574430e6db2318e02287864b6938be4806ee957bfa2e8a45afe11565347d12cc67a6eb2b2d10dffdeda1983e440244df9fe291f0a36b27ababb4a68a4dd89ced18aced6eeae317f2d178e3ce747e89e259c44eb889671505e547049005f447df1d499bd303f55062a62e58554531082407f397fef3bcad35bc50841b2f067ef1e07df73d1c2c60de43e8bc459efaef4f7bebf2c3af05e2282d1a6a7f847e7aabc0617cb370aff231ebe5aaabbf2415df2db91a0125fae06a873689b24574e49244ef4d3c8956ca7929a8be6271d46f5c5f3168f4e85f34ec06358ecaa78069abc8b54c5eb2d65741433934c5241e54d594293a950515a847a61a2aa7a187e23f9062c2b7"),
            (-9223372036854775808, 864000, 240000, 0, "000000010001e044d75fa22180c420fef024a874ea2a6efaf391baf332200c9f883f26bcbf32138d1063af2f7c065c525d36920dc00c931d8beed23f0b96740db55b60798425bd90fc8d856838fbc5cdee9717818bfb598ebc7e4f0790183404f9451078ce73ff08bff85d92f4372f1ca73d62e9f773cd99c724715a915dfbe3f914a9789b7f6b69cb1ac39e8d6201c8106e5d039b74f1f4d4ed6fe0c77200774f27bcf6fecca396bbbc7217eb0395dc87c9b8bfc95f24bb85929d0dc0b58fb08050c6c6eb9ad00e714b12a595735b53f26ff0d219c9cd8c1697d162766e93ed4c89d02f3d8ca3ac804e83dff6ca9a6f33f29930aa4e8a8ccc263cd9065f8d41c07fb1116cde1ed2d992d61aab325b1718b2d9804b2833d0350118930e80414e96fa629294a060c15c19408bc340660030e7045a6c3ef1a39c2a241786345a715946b75953c7a7c285e6d17699105feadcaf162f3a7f3085822e6899d39f8aaba172a0e6fedc5b4dacbaac89754cd2cf4dc408891d8e558d2586df631623d3f7ada9261a0a4855c8baabd02a3ef49467cef70719522af55d951507041fe4d3cf11d304b7dc5eb9fe9ead1f5937469d698c8a24a2eb0fd7c3cbab002e7b37ff11d8a4f6e5ac121f32fdacc27ae02ff938bc15db62fefcefc717735c244f756c0f4eca737fd34b86b29475cf18bd0d5902e0de4c97f5b73808b29e390e95293aa7d585ef632a7a1b762c0c0cbd395479f005a1c26698ffe23b9eab102657b1de730dfdf014d678813456b23c453ca72bad435080"),
            (-9223372036854775808, 1104000, 240000, 0, "000000010001e086b7fd410c0623fc9be4e306735697fe18974e6adf134770092e1bb5db8bab8849f186f9c4180009653c2744b1d508a12779a0cf4dd8581834a6276a1f829aef7330a1206fc50bcc44a0b2b4ad5e5cd5e09174a7f4c5384eef10570839b7faabfe6a77a6cf64a75ff5ab00f0ff7c6015c09def9281d42e68827ce55f38388951fb6c5a368b966813525def9825a3bb95ea5b49abad72e17216499235ba19ef3914ef70f2157e810df241709fd83f9ccd1018dd102cc7fe20e3df6aaba90ccbd4ec019d8380028919429ba32d787b821ce44d40c406426edf11f42f898f8e0a8d55e7373ea3ba1b26fe815e70c18698453d57d2d0da8056fc87dc73c979a7a004609316882f68ee957fc690b8ae0487b3d7fa1067b937652c2ed8c8dab1d68806a15c370bd8a11807eadd86f51aafb177afc865ef4852490ac4627da0a128ba6352609db8de0e8333f8317c778a029738815b3fca3a3f3a14d63606f5ded03415ad9e7fa484f7076d2cce0c88e0ee6bad6d600bf6d091a126b354eff37f7ca1793cb3fc2cde0ec7d6c2b6ed60efd1242214ec9ac56e8ea09ffefe02448e07f2699d672cbf5cb3277496dbea8a76e1f5fedf04d1af37da38a58b9a697f41b4943a6cb5859a50210b0bf2f656ac85bef97204663432d683c9cb4d2f5861e340b71499161a6a40")
            ],
            r"Extradata
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 34(PPS), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00010 = 2
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       0 = 0
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00010 = 2
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       0 = 0
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                     000000010000001 = 128
139         pic_height_in_luma_samples                      0000001100001 = 96
152         conformance_window_flag                                     0 = 0
153         bit_depth_luma_minus8                                     011 = 2
156         bit_depth_chroma_minus8                                   011 = 2
159         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
164         sps_sub_layer_ordering_info_present_flag                    1 = 1
165         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
170         sps_max_num_reorder_pics[0]                               011 = 2
173         sps_max_latency_increase_plus1[0]                       00110 = 5
178         log2_min_luma_coding_block_size_minus3                      1 = 0
179         log2_diff_max_min_luma_coding_block_size                00100 = 3
184         log2_min_luma_transform_block_size_minus2                   1 = 0
185         log2_diff_max_min_luma_transform_block_size             00100 = 3
190         max_transform_hierarchy_depth_inter                         1 = 0
191         max_transform_hierarchy_depth_intra                         1 = 0
192         scaling_list_enabled_flag                                   0 = 0
193         amp_enabled_flag                                            0 = 0
194         sample_adaptive_offset_enabled_flag                         1 = 1
195         pcm_enabled_flag                                            0 = 0
196         num_short_term_ref_pic_sets                                 1 = 0
197         long_term_ref_pics_present_flag                             0 = 0
198         sps_temporal_mvp_enabled_flag                               1 = 1
199         strong_intra_smoothing_enabled_flag                         1 = 1
200         vui_parameters_present_flag                                 1 = 1
201         aspect_ratio_info_present_flag                              1 = 1
202         aspect_ratio_idc                                     00000001 = 1
210         overscan_info_present_flag                                  0 = 0
211         video_signal_type_present_flag                              1 = 1
212         video_format                                              101 = 5
215         video_full_range_flag                                       0 = 0
216         colour_description_present_flag                             0 = 0
217         chroma_loc_info_present_flag                                0 = 0
218         neutral_chroma_indication_flag                              0 = 0
219         field_seq_flag                                              0 = 0
220         frame_field_info_present_flag                               0 = 0
221         default_display_window_flag                                 0 = 0
222         vui_timing_info_present_flag                                1 = 1
223         vui_num_units_in_tick        00000000000000000000000000000001 = 1
255         vui_time_scale               00000000000000000000000000000101 = 5
287         vui_poc_proportional_to_timing_flag                         0 = 0
288         vui_hrd_parameters_present_flag                             0 = 0
289         bitstream_restriction_flag                                  0 = 0
290         sps_extension_present_flag                                  0 = 0
291         rbsp_stop_one_bit                                           1 = 1
292         rbsp_alignment_zero_bit                                     0 = 0
293         rbsp_alignment_zero_bit                                     0 = 0
294         rbsp_alignment_zero_bit                                     0 = 0
295         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100010 = 34
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pps_pic_parameter_set_id                                    1 = 0
17          pps_seq_parameter_set_id                                    1 = 0
18          dependent_slice_segments_enabled_flag                       0 = 0
19          output_flag_present_flag                                    0 = 0
20          num_extra_slice_header_bits                               000 = 0
23          sign_data_hiding_enabled_flag                               1 = 1
24          cabac_init_present_flag                                     0 = 0
25          num_ref_idx_l0_default_active_minus1                        1 = 0
26          num_ref_idx_l1_default_active_minus1                        1 = 0
27          init_qp_minus26                                             1 = 0
28          constrained_intra_pred_flag                                 0 = 0
29          transform_skip_enabled_flag                                 0 = 0
30          cu_qp_delta_enabled_flag                                    1 = 1
31          diff_cu_qp_delta_depth                                    010 = 1
34          pps_cb_qp_offset                                            1 = 0
35          pps_cr_qp_offset                                            1 = 0
36          pps_slice_chroma_qp_offsets_present_flag                    0 = 0
37          weighted_pred_flag                                          1 = 1
38          weighted_bipred_flag                                        1 = 1
39          transquant_bypass_enabled_flag                              0 = 0
40          tiles_enabled_flag                                          0 = 0
41          entropy_coding_sync_enabled_flag                            0 = 0
42          pps_loop_filter_across_slices_enabled_flag                  1 = 1
43          deblocking_filter_control_present_flag                      1 = 1
44          deblocking_filter_override_enabled_flag                     0 = 0
45          pps_deblocking_filter_disabled_flag                         0 = 0
46          pps_beta_offset_div2                                      010 = 1
49          pps_tc_offset_div2                                        010 = 1
52          pps_scaling_list_data_present_flag                          0 = 0
53          lists_modification_present_flag                             0 = 0
54          log2_parallel_merge_level_minus2                            1 = 0
55          slice_segment_header_extension_present_flag                 0 = 0
56          pps_extension_present_flag                                  0 = 0
57          rbsp_stop_one_bit                                           1 = 1
58          rbsp_alignment_zero_bit                                     0 = 0
59          rbsp_alignment_zero_bit                                     0 = 0
60          rbsp_alignment_zero_bit                                     0 = 0
61          rbsp_alignment_zero_bit                                     0 = 0
62          rbsp_alignment_zero_bit                                     0 = 0
63          rbsp_alignment_zero_bit                                     0 = 0
Packet: 2130 bytes, key frame, no pts, dts -96000, duration 240000.
nal_unit_type: 32(VPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 33(SPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 34(PPS), nuh_layer_id: 0, temporal_id: 0
nal_unit_type: 20(IDR_N_LP), nuh_layer_id: 0, temporal_id: 0
Video Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100000 = 32
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          vps_video_parameter_set_id                               0000 = 0
20          vps_base_layer_internal_flag                                1 = 1
21          vps_base_layer_available_flag                               1 = 1
22          vps_max_layers_minus1                                  000000 = 0
28          vps_max_sub_layers_minus1                                 000 = 0
31          vps_temporal_id_nesting_flag                                1 = 1
32          vps_reserved_0xffff_16bits                   1111111111111111 = 65535
48          general_profile_space                                      00 = 0
50          general_tier_flag                                           0 = 0
51          general_profile_idc                                     00010 = 2
56          general_profile_compatibility_flag[0]                       0 = 0
57          general_profile_compatibility_flag[1]                       0 = 0
58          general_profile_compatibility_flag[2]                       1 = 1
59          general_profile_compatibility_flag[3]                       0 = 0
60          general_profile_compatibility_flag[4]                       0 = 0
61          general_profile_compatibility_flag[5]                       0 = 0
62          general_profile_compatibility_flag[6]                       0 = 0
63          general_profile_compatibility_flag[7]                       0 = 0
64          general_profile_compatibility_flag[8]                       0 = 0
65          general_profile_compatibility_flag[9]                       0 = 0
66          general_profile_compatibility_flag[10]                      0 = 0
67          general_profile_compatibility_flag[11]                      0 = 0
68          general_profile_compatibility_flag[12]                      0 = 0
69          general_profile_compatibility_flag[13]                      0 = 0
70          general_profile_compatibility_flag[14]                      0 = 0
71          general_profile_compatibility_flag[15]                      0 = 0
72          general_profile_compatibility_flag[16]                      0 = 0
73          general_profile_compatibility_flag[17]                      0 = 0
74          general_profile_compatibility_flag[18]                      0 = 0
75          general_profile_compatibility_flag[19]                      0 = 0
76          general_profile_compatibility_flag[20]                      0 = 0
77          general_profile_compatibility_flag[21]                      0 = 0
78          general_profile_compatibility_flag[22]                      0 = 0
79          general_profile_compatibility_flag[23]                      0 = 0
80          general_profile_compatibility_flag[24]                      0 = 0
81          general_profile_compatibility_flag[25]                      0 = 0
82          general_profile_compatibility_flag[26]                      0 = 0
83          general_profile_compatibility_flag[27]                      0 = 0
84          general_profile_compatibility_flag[28]                      0 = 0
85          general_profile_compatibility_flag[29]                      0 = 0
86          general_profile_compatibility_flag[30]                      0 = 0
87          general_profile_compatibility_flag[31]                      0 = 0
88          general_progressive_source_flag                             1 = 1
89          general_interlaced_source_flag                              0 = 0
90          general_non_packed_constraint_flag                          0 = 0
91          general_frame_only_constraint_flag                          1 = 1
92          general_reserved_zero_7bits                           0000000 = 0
99          general_one_picture_only_constraint_flag                    0 = 0
100         general_reserved_zero_35bits         000000000000000000000000 = 0
124         general_reserved_zero_35bits                      00000000000 = 0
135         general_inbld_flag                                          0 = 0
136         general_level_idc                                    00011110 = 30
144         vps_sub_layer_ordering_info_present_flag                    1 = 1
145         vps_max_dec_pic_buffering_minus1[0]                     00101 = 4
150         vps_max_num_reorder_pics[0]                               011 = 2
153         vps_max_latency_increase_plus1[0]                       00110 = 5
158         vps_max_layer_id                                       000000 = 0
164         vps_num_layer_sets_minus1                                   1 = 0
165         vps_timing_info_present_flag                                0 = 0
166         vps_extension_flag                                          0 = 0
167         rbsp_stop_one_bit                                           1 = 1
Sequence Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100001 = 33
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          sps_video_parameter_set_id                               0000 = 0
20          sps_max_sub_layers_minus1                                 000 = 0
23          sps_temporal_id_nesting_flag                                1 = 1
24          general_profile_space                                      00 = 0
26          general_tier_flag                                           0 = 0
27          general_profile_idc                                     00010 = 2
32          general_profile_compatibility_flag[0]                       0 = 0
33          general_profile_compatibility_flag[1]                       0 = 0
34          general_profile_compatibility_flag[2]                       1 = 1
35          general_profile_compatibility_flag[3]                       0 = 0
36          general_profile_compatibility_flag[4]                       0 = 0
37          general_profile_compatibility_flag[5]                       0 = 0
38          general_profile_compatibility_flag[6]                       0 = 0
39          general_profile_compatibility_flag[7]                       0 = 0
40          general_profile_compatibility_flag[8]                       0 = 0
41          general_profile_compatibility_flag[9]                       0 = 0
42          general_profile_compatibility_flag[10]                      0 = 0
43          general_profile_compatibility_flag[11]                      0 = 0
44          general_profile_compatibility_flag[12]                      0 = 0
45          general_profile_compatibility_flag[13]                      0 = 0
46          general_profile_compatibility_flag[14]                      0 = 0
47          general_profile_compatibility_flag[15]                      0 = 0
48          general_profile_compatibility_flag[16]                      0 = 0
49          general_profile_compatibility_flag[17]                      0 = 0
50          general_profile_compatibility_flag[18]                      0 = 0
51          general_profile_compatibility_flag[19]                      0 = 0
52          general_profile_compatibility_flag[20]                      0 = 0
53          general_profile_compatibility_flag[21]                      0 = 0
54          general_profile_compatibility_flag[22]                      0 = 0
55          general_profile_compatibility_flag[23]                      0 = 0
56          general_profile_compatibility_flag[24]                      0 = 0
57          general_profile_compatibility_flag[25]                      0 = 0
58          general_profile_compatibility_flag[26]                      0 = 0
59          general_profile_compatibility_flag[27]                      0 = 0
60          general_profile_compatibility_flag[28]                      0 = 0
61          general_profile_compatibility_flag[29]                      0 = 0
62          general_profile_compatibility_flag[30]                      0 = 0
63          general_profile_compatibility_flag[31]                      0 = 0
64          general_progressive_source_flag                             1 = 1
65          general_interlaced_source_flag                              0 = 0
66          general_non_packed_constraint_flag                          0 = 0
67          general_frame_only_constraint_flag                          1 = 1
68          general_reserved_zero_7bits                           0000000 = 0
75          general_one_picture_only_constraint_flag                    0 = 0
76          general_reserved_zero_35bits         000000000000000000000000 = 0
100         general_reserved_zero_35bits                      00000000000 = 0
111         general_inbld_flag                                          0 = 0
112         general_level_idc                                    00011110 = 30
120         sps_seq_parameter_set_id                                    1 = 0
121         chroma_format_idc                                         010 = 1
124         pic_width_in_luma_samples                     000000010000001 = 128
139         pic_height_in_luma_samples                      0000001100001 = 96
152         conformance_window_flag                                     0 = 0
153         bit_depth_luma_minus8                                     011 = 2
156         bit_depth_chroma_minus8                                   011 = 2
159         log2_max_pic_order_cnt_lsb_minus4                       00101 = 4
164         sps_sub_layer_ordering_info_present_flag                    1 = 1
165         sps_max_dec_pic_buffering_minus1[0]                     00101 = 4
170         sps_max_num_reorder_pics[0]                               011 = 2
173         sps_max_latency_increase_plus1[0]                       00110 = 5
178         log2_min_luma_coding_block_size_minus3                      1 = 0
179         log2_diff_max_min_luma_coding_block_size                00100 = 3
184         log2_min_luma_transform_block_size_minus2                   1 = 0
185         log2_diff_max_min_luma_transform_block_size             00100 = 3
190         max_transform_hierarchy_depth_inter                         1 = 0
191         max_transform_hierarchy_depth_intra                         1 = 0
192         scaling_list_enabled_flag                                   0 = 0
193         amp_enabled_flag                                            0 = 0
194         sample_adaptive_offset_enabled_flag                         1 = 1
195         pcm_enabled_flag                                            0 = 0
196         num_short_term_ref_pic_sets                                 1 = 0
197         long_term_ref_pics_present_flag                             0 = 0
198         sps_temporal_mvp_enabled_flag                               1 = 1
199         strong_intra_smoothing_enabled_flag                         1 = 1
200         vui_parameters_present_flag                                 1 = 1
201         aspect_ratio_info_present_flag                              1 = 1
202         aspect_ratio_idc                                     00000001 = 1
210         overscan_info_present_flag                                  0 = 0
211         video_signal_type_present_flag                              1 = 1
212         video_format                                              101 = 5
215         video_full_range_flag                                       0 = 0
216         colour_description_present_flag                             0 = 0
217         chroma_loc_info_present_flag                                0 = 0
218         neutral_chroma_indication_flag                              0 = 0
219         field_seq_flag                                              0 = 0
220         frame_field_info_present_flag                               0 = 0
221         default_display_window_flag                                 0 = 0
222         vui_timing_info_present_flag                                1 = 1
223         vui_num_units_in_tick        00000000000000000000000000000001 = 1
255         vui_time_scale               00000000000000000000000000000101 = 5
287         vui_poc_proportional_to_timing_flag                         0 = 0
288         vui_hrd_parameters_present_flag                             0 = 0
289         bitstream_restriction_flag                                  0 = 0
290         sps_extension_present_flag                                  0 = 0
291         rbsp_stop_one_bit                                           1 = 1
292         rbsp_alignment_zero_bit                                     0 = 0
293         rbsp_alignment_zero_bit                                     0 = 0
294         rbsp_alignment_zero_bit                                     0 = 0
295         rbsp_alignment_zero_bit                                     0 = 0
Picture Parameter Set
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          100010 = 34
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          pps_pic_parameter_set_id                                    1 = 0
17          pps_seq_parameter_set_id                                    1 = 0
18          dependent_slice_segments_enabled_flag                       0 = 0
19          output_flag_present_flag                                    0 = 0
20          num_extra_slice_header_bits                               000 = 0
23          sign_data_hiding_enabled_flag                               1 = 1
24          cabac_init_present_flag                                     0 = 0
25          num_ref_idx_l0_default_active_minus1                        1 = 0
26          num_ref_idx_l1_default_active_minus1                        1 = 0
27          init_qp_minus26                                             1 = 0
28          constrained_intra_pred_flag                                 0 = 0
29          transform_skip_enabled_flag                                 0 = 0
30          cu_qp_delta_enabled_flag                                    1 = 1
31          diff_cu_qp_delta_depth                                    010 = 1
34          pps_cb_qp_offset                                            1 = 0
35          pps_cr_qp_offset                                            1 = 0
36          pps_slice_chroma_qp_offsets_present_flag                    0 = 0
37          weighted_pred_flag                                          1 = 1
38          weighted_bipred_flag                                        1 = 1
39          transquant_bypass_enabled_flag                              0 = 0
40          tiles_enabled_flag                                          0 = 0
41          entropy_coding_sync_enabled_flag                            0 = 0
42          pps_loop_filter_across_slices_enabled_flag                  1 = 1
43          deblocking_filter_control_present_flag                      1 = 1
44          deblocking_filter_override_enabled_flag                     0 = 0
45          pps_deblocking_filter_disabled_flag                         0 = 0
46          pps_beta_offset_div2                                      010 = 1
49          pps_tc_offset_div2                                        010 = 1
52          pps_scaling_list_data_present_flag                          0 = 0
53          lists_modification_present_flag                             0 = 0
54          log2_parallel_merge_level_minus2                            1 = 0
55          slice_segment_header_extension_present_flag                 0 = 0
56          pps_extension_present_flag                                  0 = 0
57          rbsp_stop_one_bit                                           1 = 1
58          rbsp_alignment_zero_bit                                     0 = 0
59          rbsp_alignment_zero_bit                                     0 = 0
60          rbsp_alignment_zero_bit                                     0 = 0
61          rbsp_alignment_zero_bit                                     0 = 0
62          rbsp_alignment_zero_bit                                     0 = 0
63          rbsp_alignment_zero_bit                                     0 = 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          010100 = 20
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          no_output_of_prior_pics_flag                                0 = 0
18          slice_pic_parameter_set_id                                  1 = 0
19          slice_type                                                011 = 2
22          slice_sao_luma_flag                                         1 = 1
23          slice_sao_chroma_flag                                       1 = 1
24          slice_qp_delta                                          00100 = 2
29          slice_loop_filter_across_slices_enabled_flag                1 = 1
30          alignment_bit_equal_to_one                                  1 = 1
31          alignment_bit_equal_to_zero                                 0 = 0
Packet: 1403 bytes, no pts, dts 144000, duration 240000.
nal_unit_type: 1(TRAIL_R), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000001 = 1
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                010 = 1
21          slice_pic_order_cnt_lsb                              00000101 = 5
29          short_term_ref_pic_set_sps_flag                             0 = 0
30          num_negative_pics                                         010 = 1
33          num_positive_pics                                           1 = 0
34          delta_poc_s0_minus1[0]                                  00101 = 4
39          used_by_curr_pic_s0_flag[0]                                 1 = 1
40          slice_temporal_mvp_enabled_flag                             1 = 1
41          slice_sao_luma_flag                                         1 = 1
42          slice_sao_chroma_flag                                       1 = 1
43          num_ref_idx_active_override_flag                            0 = 0
44          luma_log2_weight_denom                                0001000 = 7
51          delta_chroma_log2_weight_denom                              1 = 0
52          luma_weight_l0_flag[0]                                      0 = 0
53          chroma_weight_l0_flag[0]                                    0 = 0
54          five_minus_max_num_merge_cand                             011 = 2
57          slice_qp_delta                                          00100 = 2
62          slice_loop_filter_across_slices_enabled_flag                0 = 0
63          alignment_bit_equal_to_one                                  1 = 1
Packet: 852 bytes, no pts, dts 384000, duration 240000.
nal_unit_type: 1(TRAIL_R), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000001 = 1
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                  1 = 0
19          slice_pic_order_cnt_lsb                              00000011 = 3
27          short_term_ref_pic_set_sps_flag                             0 = 0
28          num_negative_pics                                         010 = 1
31          num_positive_pics                                         010 = 1
34          delta_poc_s0_minus1[0]                                    011 = 2
37          used_by_curr_pic_s0_flag[0]                                 1 = 1
38          delta_poc_s1_minus1[0]                                    010 = 1
41          used_by_curr_pic_s1_flag[0]                                 1 = 1
42          slice_temporal_mvp_enabled_flag                             1 = 1
43          slice_sao_luma_flag                                         1 = 1
44          slice_sao_chroma_flag                                       1 = 1
45          num_ref_idx_active_override_flag                            0 = 0
46          mvd_l1_zero_flag                                            0 = 0
47          collocated_from_l0_flag                                     0 = 0
48          luma_log2_weight_denom                                0001000 = 7
55          delta_chroma_log2_weight_denom                              1 = 0
56          luma_weight_l0_flag[0]                                      0 = 0
57          chroma_weight_l0_flag[0]                                    0 = 0
58          luma_weight_l1_flag[0]                                      0 = 0
59          chroma_weight_l1_flag[0]                                    0 = 0
60          five_minus_max_num_merge_cand                             011 = 2
63          slice_qp_delta                                          00110 = 3
68          slice_loop_filter_across_slices_enabled_flag                0 = 0
69          alignment_bit_equal_to_one                                  1 = 1
70          alignment_bit_equal_to_zero                                 0 = 0
71          alignment_bit_equal_to_zero                                 0 = 0
Packet: 556 bytes, no pts, dts 624000, duration 240000.
nal_unit_type: 0(TRAIL_N), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000000 = 0
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                  1 = 0
19          slice_pic_order_cnt_lsb                              00000001 = 1
27          short_term_ref_pic_set_sps_flag                             0 = 0
28          num_negative_pics                                         010 = 1
31          num_positive_pics                                         011 = 2
34          delta_poc_s0_minus1[0]                                      1 = 0
35          used_by_curr_pic_s0_flag[0]                                 1 = 1
36          delta_poc_s1_minus1[0]                                    010 = 1
39          used_by_curr_pic_s1_flag[0]                                 1 = 1
40          delta_poc_s1_minus1[1]                                    010 = 1
43          used_by_curr_pic_s1_flag[1]                                 1 = 1
44          slice_temporal_mvp_enabled_flag                             1 = 1
45          slice_sao_luma_flag                                         1 = 1
46          slice_sao_chroma_flag                                       1 = 1
47          num_ref_idx_active_override_flag                            1 = 1
48          num_ref_idx_l0_active_minus1                                1 = 0
49          num_ref_idx_l1_active_minus1                              010 = 1
52          mvd_l1_zero_flag                                            0 = 0
53          collocated_from_l0_flag                                     0 = 0
54          collocated_ref_idx                                          1 = 0
55          luma_log2_weight_denom                                0001000 = 7
62          delta_chroma_log2_weight_denom                            011 = -1
65          luma_weight_l0_flag[0]                                      0 = 0
66          chroma_weight_l0_flag[0]                                    0 = 0
67          luma_weight_l1_flag[0]                                      0 = 0
68          luma_weight_l1_flag[1]                                      0 = 0
69          chroma_weight_l1_flag[0]                                    0 = 0
70          chroma_weight_l1_flag[1]                                    0 = 0
71          five_minus_max_num_merge_cand                             011 = 2
74          slice_qp_delta                                        0001000 = 4
81          slice_loop_filter_across_slices_enabled_flag                1 = 1
82          alignment_bit_equal_to_one                                  1 = 1
83          alignment_bit_equal_to_zero                                 0 = 0
84          alignment_bit_equal_to_zero                                 0 = 0
85          alignment_bit_equal_to_zero                                 0 = 0
86          alignment_bit_equal_to_zero                                 0 = 0
87          alignment_bit_equal_to_zero                                 0 = 0
Packet: 563 bytes, no pts, dts 864000, duration 240000.
nal_unit_type: 0(TRAIL_N), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000000 = 0
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                  1 = 0
19          slice_pic_order_cnt_lsb                              00000010 = 2
27          short_term_ref_pic_set_sps_flag                             0 = 0
28          num_negative_pics                                         010 = 1
31          num_positive_pics                                         011 = 2
34          delta_poc_s0_minus1[0]                                    010 = 1
37          used_by_curr_pic_s0_flag[0]                                 1 = 1
38          delta_poc_s1_minus1[0]                                      1 = 0
39          used_by_curr_pic_s1_flag[0]                                 1 = 1
40          delta_poc_s1_minus1[1]                                    010 = 1
43          used_by_curr_pic_s1_flag[1]                                 1 = 1
44          slice_temporal_mvp_enabled_flag                             1 = 1
45          slice_sao_luma_flag                                         1 = 1
46          slice_sao_chroma_flag                                       1 = 1
47          num_ref_idx_active_override_flag                            1 = 1
48          num_ref_idx_l0_active_minus1                                1 = 0
49          num_ref_idx_l1_active_minus1                              010 = 1
52          mvd_l1_zero_flag                                            0 = 0
53          collocated_from_l0_flag                                     0 = 0
54          collocated_ref_idx                                          1 = 0
55          luma_log2_weight_denom                                0001000 = 7
62          delta_chroma_log2_weight_denom                            011 = -1
65          luma_weight_l0_flag[0]                                      0 = 0
66          chroma_weight_l0_flag[0]                                    0 = 0
67          luma_weight_l1_flag[0]                                      0 = 0
68          luma_weight_l1_flag[1]                                      0 = 0
69          chroma_weight_l1_flag[0]                                    0 = 0
70          chroma_weight_l1_flag[1]                                    0 = 0
71          five_minus_max_num_merge_cand                             011 = 2
74          slice_qp_delta                                        0001000 = 4
81          slice_loop_filter_across_slices_enabled_flag                0 = 0
82          alignment_bit_equal_to_one                                  1 = 1
83          alignment_bit_equal_to_zero                                 0 = 0
84          alignment_bit_equal_to_zero                                 0 = 0
85          alignment_bit_equal_to_zero                                 0 = 0
86          alignment_bit_equal_to_zero                                 0 = 0
87          alignment_bit_equal_to_zero                                 0 = 0
Packet: 492 bytes, no pts, dts 1104000, duration 240000.
nal_unit_type: 0(TRAIL_N), nuh_layer_id: 0, temporal_id: 0
Slice Segment Header
0           forbidden_zero_bit                                          0 = 0
1           nal_unit_type                                          000000 = 0
7           nuh_layer_id                                           000000 = 0
13          nuh_temporal_id_plus1                                     001 = 1
16          first_slice_segment_in_pic_flag                             1 = 1
17          slice_pic_parameter_set_id                                  1 = 0
18          slice_type                                                  1 = 0
19          slice_pic_order_cnt_lsb                              00000100 = 4
27          short_term_ref_pic_set_sps_flag                             0 = 0
28          num_negative_pics                                         011 = 2
31          num_positive_pics                                         010 = 1
34          delta_poc_s0_minus1[0]                                      1 = 0
35          used_by_curr_pic_s0_flag[0]                                 1 = 1
36          delta_poc_s0_minus1[1]                                    011 = 2
39          used_by_curr_pic_s0_flag[1]                                 1 = 1
40          delta_poc_s1_minus1[0]                                      1 = 0
41          used_by_curr_pic_s1_flag[0]                                 1 = 1
42          slice_temporal_mvp_enabled_flag                             1 = 1
43          slice_sao_luma_flag                                         1 = 1
44          slice_sao_chroma_flag                                       1 = 1
45          num_ref_idx_active_override_flag                            1 = 1
46          num_ref_idx_l0_active_minus1                              010 = 1
49          num_ref_idx_l1_active_minus1                                1 = 0
50          mvd_l1_zero_flag                                            0 = 0
51          collocated_from_l0_flag                                     0 = 0
52          luma_log2_weight_denom                                0001000 = 7
59          delta_chroma_log2_weight_denom                            011 = -1
62          luma_weight_l0_flag[0]                                      0 = 0
63          luma_weight_l0_flag[1]                                      0 = 0
64          chroma_weight_l0_flag[0]                                    0 = 0
65          chroma_weight_l0_flag[1]                                    0 = 0
66          luma_weight_l1_flag[0]                                      0 = 0
67          chroma_weight_l1_flag[0]                                    0 = 0
68          five_minus_max_num_merge_cand                             011 = 2
71          slice_qp_delta                                        0001000 = 4
78          slice_loop_filter_across_slices_enabled_flag                1 = 1
79          alignment_bit_equal_to_one                                  1 = 1",
            "h265_2",
        );
    }
}
