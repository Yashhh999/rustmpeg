//! AV1 Annex B / low overhead OBU demuxers - port of `libavformat/av1dec.c`
//! (`ff_av1_demuxer` "av1" and `ff_obu_demuxer` "obu"), FFmpeg release/9.1.
//!
//! # Scope
//!
//! The C demuxer is a thin wrapper around the `av1_frame_merge` bitstream
//! filter (`libavcodec/bsf/av1_frame_merge.c`): every packet it reads is one
//! OBU, and the filter merges the OBUs of a temporal unit into a single
//! output packet.  This crate cannot depend on `rustmpeg-bsf` (the workspace
//! dependency graph would gain an edge the lockfile does not have), so the
//! port is self-contained:
//!
//! * [`Av1Demuxer`] / [`ObuDemuxer`] - the two demuxers, a literal port
//!   of the C `AV1DemuxContext` + `annexb_read_packet` / `obu_read_packet`.
//! * `Av1Bsf` - the `AVBSFContext` send/receive machinery of
//!   `libavcodec/bsf.c` plus the `av1_frame_merge` filter state machine.
//! * `Av1Cbs` - the `CodedBitstreamContext` AV1 read path
//!   (`libavcodec/cbs_av1.c` + `cbs_av1_syntax_template.c`) that the filter
//!   uses to split packets into OBUs, validate them and re-emit them.
//!
//! # Rust model
//!
//! * `AVIOContext *pb` is `&mut dyn AvioRead`.  C's sticky `eof_reached` /
//!   `error` flags live in the demuxer context (`eof` / `error` fields) and
//!   are cleared by a successful `avio_seek`, exactly like `aviobuf.c`.
//! * `s->io_repositioned` is always false: the local `AVFormatContext`
//!   models no generic-seek state and neither demuxer defines `read_seek`,
//!   so that branch is unreachable (same convention as the MVR ports).
//! * `FFStream.need_parsing = AVSTREAM_PARSE_HEADERS` is not modelled:
//!   `AVStream` has no such field and it is only consumed by demux.c's
//!   parser layer, never by the demuxer itself.
//! * `ffio_ensure_seekback(pb, MAX_OBU_HEADER_SIZE)` always returns 0 for
//!   the 10-byte request (the only failure is `buf_size > INT_MAX -
//!   max_buffer_size`), so it is not reproduced.
//! * `av_packet_make_refcounted()` is a no-op: `AVPacket` buffers are
//!   always refcounted here.
//! * The CBS write side (`cbs_av1_write_obu`) re-serialises every OBU of
//!   the temporal unit.  This port keeps the raw payloads and only re-emits
//!   the OBU header (always with a size field), which is byte-identical to
//!   the C round trip for valid streams - the same simplification the
//!   `rustmpeg-bsf` crate's oracle-tested `av1_frame_merge` uses.
//!
//! # Documented limits
//!
//! * `AVERROR(ENOMEM)` allocation failures are not modellable (`Vec`
//!   aborts on OOM); the corresponding error paths disappear.
//! * The CBS `operating_point` option is not exposed (default -1), so the
//!   `operating_point_idc` OBU-drop path (`AVERROR(EAGAIN)` from
//!   `cbs_av1_read_unit`) never triggers, exactly as with the default
//!   options upstream.
//! * `av_log` diagnostics are dropped (no logging in this crate).
//! * `AVFMT_GENERIC_INDEX | AVFMT_NO_BYTE_SEEK | AVFMT_NOTIMESTAMPS` are
//!   format-level flags consumed by libavformat core, not by the demuxer;
//!   they are documented here but not exposed by the `InputFormat` trait.
//! * The probe functions take the probe buffer directly; C's
//!   `AVPROBE_PADDING_SIZE` zero padding past `buf_size` is modelled by
//!   zero-filling reads past the slice end (the checked `GetBitContext`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::struct_field_names,
    clippy::unnecessary_cast,
    dead_code,
    unused_variables,
    unused_assignments,
    unused_mut
)]

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_format_core::avformat::avpriv_set_pts_info;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_format_core::av1::parse_obu_header;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA, averror};
use rustmpeg_util::{AV_NOPTS_VALUE, AVPacket, AVRational};

use crate::pcm::av_get_packet;

// ---------------------------------------------------------------------------
// libavcodec/av1.h + av1_parse.h + libavcodec/defs.h + libavformat/avformat.h
// ---------------------------------------------------------------------------

/// `AV1_OBU_SEQUENCE_HEADER`.
const AV1_OBU_SEQUENCE_HEADER: i32 = 1;
/// `AV1_OBU_TEMPORAL_DELIMITER`.
const AV1_OBU_TEMPORAL_DELIMITER: i32 = 2;
/// `AV1_OBU_FRAME_HEADER`.
const AV1_OBU_FRAME_HEADER: i32 = 3;
/// `AV1_OBU_TILE_GROUP`.
const AV1_OBU_TILE_GROUP: i32 = 4;
/// `AV1_OBU_METADATA`.
const AV1_OBU_METADATA: i32 = 5;
/// `AV1_OBU_FRAME`.
const AV1_OBU_FRAME: i32 = 6;
/// `AV1_OBU_REDUNDANT_FRAME_HEADER`.
const AV1_OBU_REDUNDANT_FRAME_HEADER: i32 = 7;
/// `AV1_OBU_TILE_LIST`.
const AV1_OBU_TILE_LIST: i32 = 8;
/// `AV1_OBU_PADDING`.
const AV1_OBU_PADDING: i32 = 15;

/// `MAX_OBU_HEADER_SIZE` = 2 + 8 (av1_parse.h).
const MAX_OBU_HEADER_SIZE: usize = 10;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `MAX_TU_OBUS` (bsf/av1_frame_merge.c).
const MAX_TU_OBUS: usize = 1 << 16;
/// `MAX_FRAGMENT_OBUS` (cbs_av1.c).
const MAX_FRAGMENT_OBUS: usize = 1 << 16;

// ---------------------------------------------------------------------------
// libavcodec/cbs_av1.h constants
// ---------------------------------------------------------------------------

const AV1_MAX_OPERATING_POINTS: usize = 32;
const AV1_MAX_TILE_WIDTH: usize = 4096;
const AV1_MAX_TILE_AREA: usize = 4096 * 2304;
const AV1_MAX_TILE_ROWS: usize = 64;
const AV1_MAX_TILE_COLS: usize = 64;
const AV1_NUM_REF_FRAMES: usize = 8;
const AV1_REFS_PER_FRAME: usize = 7;
const AV1_TOTAL_REFS_PER_FRAME: usize = 8;
const AV1_PRIMARY_REF_NONE: usize = 7;
const AV1_MAX_SEGMENTS: usize = 8;
const AV1_SEG_LVL_MAX: usize = 8;
const AV1_SUPERRES_NUM: i32 = 8;
const AV1_SUPERRES_DENOM_MIN: i32 = 9;
const AV1_INTERPOLATION_FILTER_SWITCHABLE: u8 = 4;
const AV1_WARP_MODEL_IDENTITY: u8 = 0;
const AV1_WARP_MODEL_TRANSLATION: u8 = 1;
const AV1_WARP_MODEL_ROTZOOM: u8 = 2;
const AV1_WARP_MODEL_AFFINE: u8 = 3;
const AV1_SELECT_SCREEN_CONTENT_TOOLS: u8 = 2;
const AV1_SELECT_INTEGER_MV: u8 = 2;
const AV1_CSP_UNKNOWN: u8 = 0;
const AV1_CSP_COLOCATED: u8 = 2;
const AV1_ONLY_4X4: u8 = 0;
const AV1_TX_MODE_LARGEST: u8 = 1;
const AV1_TX_MODE_SELECT: u8 = 2;
const AV1_RESTORE_NONE: u8 = 0;
const AV1_FRAME_KEY: u8 = 0;
const AV1_FRAME_INTER: u8 = 1;
const AV1_FRAME_INTRA_ONLY: u8 = 2;
const AV1_FRAME_SWITCH: u8 = 3;
const AV1_REF_FRAME_NONE: i32 = -1;
const AV1_REF_FRAME_INTRA: usize = 0;
const AV1_REF_FRAME_LAST: usize = 1;
const AV1_REF_FRAME_LAST2: usize = 2;
const AV1_REF_FRAME_LAST3: usize = 3;
const AV1_REF_FRAME_GOLDEN: usize = 4;
const AV1_REF_FRAME_BWDREF: usize = 5;
const AV1_REF_FRAME_ALTREF2: usize = 6;
const AV1_REF_FRAME_ALTREF: usize = 7;
const AV1_SEG_LVL_ALT_Q: usize = 0;
const AV1_METADATA_TYPE_HDR_CLL: u64 = 1;
const AV1_METADATA_TYPE_HDR_MDCV: u64 = 2;
const AV1_METADATA_TYPE_SCALABILITY: u64 = 3;
const AV1_METADATA_TYPE_ITUT_T35: u64 = 4;
const AV1_METADATA_TYPE_TIMECODE: u64 = 5;
/// `AV1_SCALABILITY_SS` (cbs_av1.h).
const AV1_SCALABILITY_SS: u8 = 14;

// ===========================================================================
// libavcodec/cbs_av1.h data structures (read side)
// ===========================================================================

/// `AV1RawColorConfig`.
#[derive(Clone, Default, Debug)]
struct ColorConfig {
    high_bitdepth: u8,
    twelve_bit: u8,
    mono_chrome: u8,
    color_description_present_flag: u8,
    color_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    color_range: u8,
    subsampling_x: u8,
    subsampling_y: u8,
    chroma_sample_position: u8,
    separate_uv_delta_q: u8,
}

/// `AV1RawTimingInfo`.
#[derive(Clone, Default, Debug)]
struct TimingInfo {
    num_units_in_display_tick: u32,
    time_scale: u32,
    equal_picture_interval: u8,
    num_ticks_per_picture_minus_1: u32,
}

/// `AV1RawDecoderModelInfo`.
#[derive(Clone, Default, Debug)]
struct DecoderModelInfo {
    buffer_delay_length_minus_1: u8,
    num_units_in_decoding_tick: u32,
    buffer_removal_time_length_minus_1: u8,
    frame_presentation_time_length_minus_1: u8,
}

/// `AV1RawSequenceHeader`.
#[derive(Clone, Default, Debug)]
struct SequenceHeader {
    seq_profile: u8,
    still_picture: u8,
    reduced_still_picture_header: u8,
    timing_info_present_flag: u8,
    decoder_model_info_present_flag: u8,
    initial_display_delay_present_flag: u8,
    operating_points_cnt_minus_1: u8,
    timing_info: TimingInfo,
    decoder_model_info: DecoderModelInfo,
    operating_point_idc: [u16; AV1_MAX_OPERATING_POINTS],
    seq_level_idx: [u8; AV1_MAX_OPERATING_POINTS],
    seq_tier: [u8; AV1_MAX_OPERATING_POINTS],
    decoder_model_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    decoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    encoder_buffer_delay: [u32; AV1_MAX_OPERATING_POINTS],
    low_delay_mode_flag: [u8; AV1_MAX_OPERATING_POINTS],
    initial_display_delay_present_for_this_op: [u8; AV1_MAX_OPERATING_POINTS],
    initial_display_delay_minus_1: [u8; AV1_MAX_OPERATING_POINTS],
    frame_width_bits_minus_1: u8,
    frame_height_bits_minus_1: u8,
    max_frame_width_minus_1: u16,
    max_frame_height_minus_1: u16,
    frame_id_numbers_present_flag: u8,
    delta_frame_id_length_minus_2: u8,
    additional_frame_id_length_minus_1: u8,
    use_128x128_superblock: u8,
    enable_filter_intra: u8,
    enable_intra_edge_filter: u8,
    enable_interintra_compound: u8,
    enable_masked_compound: u8,
    enable_warped_motion: u8,
    enable_dual_filter: u8,
    enable_order_hint: u8,
    enable_jnt_comp: u8,
    enable_ref_frame_mvs: u8,
    seq_choose_screen_content_tools: u8,
    seq_force_screen_content_tools: u8,
    seq_choose_integer_mv: u8,
    seq_force_integer_mv: u8,
    order_hint_bits_minus_1: u8,
    enable_superres: u8,
    enable_cdef: u8,
    enable_restoration: u8,
    color_config: ColorConfig,
    film_grain_params_present: u8,
}

impl SequenceHeader {
    fn order_hint_bits(&self) -> u8 {
        if self.enable_order_hint != 0 {
            self.order_hint_bits_minus_1 + 1
        } else {
            0
        }
    }
}

/// `AV1RawFilmGrainParams`.
#[derive(Clone, Default, Debug)]
struct FilmGrainParams {
    apply_grain: u8,
    grain_seed: u16,
    update_grain: u8,
    film_grain_params_ref_idx: u8,
    num_y_points: u8,
    point_y_value: [u8; 14],
    point_y_scaling: [u8; 14],
    chroma_scaling_from_luma: u8,
    num_cb_points: u8,
    point_cb_value: [u8; 10],
    point_cb_scaling: [u8; 10],
    num_cr_points: u8,
    point_cr_value: [u8; 10],
    point_cr_scaling: [u8; 10],
    grain_scaling_minus_8: u8,
    ar_coeff_lag: u8,
    ar_coeffs_y_plus_128: [u8; 24],
    ar_coeffs_cb_plus_128: [u8; 25],
    ar_coeffs_cr_plus_128: [u8; 25],
    ar_coeff_shift_minus_6: u8,
    grain_scale_shift: u8,
    cb_mult: u8,
    cb_luma_mult: u8,
    cb_offset: u16,
    cr_mult: u8,
    cr_luma_mult: u8,
    cr_offset: u16,
    overlap_flag: u8,
    clip_to_restricted_range: u8,
}

/// `TileSb` (cbs_av1.h): `uint8_t tile_start_col_sb[AV1_MAX_TILE_COLS]` etc.
#[derive(Clone, Copy, Debug)]
struct TileSb([u8; AV1_MAX_TILE_COLS]);

impl Default for TileSb {
    fn default() -> Self {
        TileSb([0; AV1_MAX_TILE_COLS])
    }
}

impl std::ops::Index<usize> for TileSb {
    type Output = u8;
    #[inline]
    fn index(&self, i: usize) -> &u8 {
        &self.0[i]
    }
}

impl std::ops::IndexMut<usize> for TileSb {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut u8 {
        &mut self.0[i]
    }
}

/// `AV1RawFrameHeader`.
#[derive(Clone, Default, Debug)]
struct FrameHeader {
    show_existing_frame: u8,
    frame_to_show_map_idx: u8,
    frame_presentation_time: u32,
    display_frame_id: u32,
    frame_type: u8,
    show_frame: u8,
    showable_frame: u8,
    error_resilient_mode: u8,
    disable_cdf_update: u8,
    allow_screen_content_tools: u8,
    force_integer_mv: u8,
    current_frame_id: u32,
    frame_size_override_flag: u8,
    order_hint: u8,
    buffer_removal_time_present_flag: u8,
    buffer_removal_time: [u32; AV1_MAX_OPERATING_POINTS],
    primary_ref_frame: u8,
    frame_width_minus_1: u16,
    frame_height_minus_1: u16,
    use_superres: u8,
    coded_denom: u8,
    render_and_frame_size_different: u8,
    render_width_minus_1: u16,
    render_height_minus_1: u16,
    found_ref: [u8; AV1_REFS_PER_FRAME],
    refresh_frame_flags: u8,
    allow_intrabc: u8,
    ref_order_hint: [u8; AV1_NUM_REF_FRAMES],
    frame_refs_short_signaling: u8,
    last_frame_idx: u8,
    golden_frame_idx: u8,
    ref_frame_idx: [i8; AV1_REFS_PER_FRAME],
    delta_frame_id_minus1: [u32; AV1_REFS_PER_FRAME],
    allow_high_precision_mv: u8,
    is_filter_switchable: u8,
    interpolation_filter: u8,
    is_motion_mode_switchable: u8,
    use_ref_frame_mvs: u8,
    disable_frame_end_update_cdf: u8,
    uniform_tile_spacing_flag: u8,
    tile_cols_log2: u8,
    tile_rows_log2: u8,
    tile_start_col_sb: TileSb,
    tile_start_row_sb: TileSb,
    width_in_sbs_minus_1: TileSb,
    height_in_sbs_minus_1: TileSb,
    context_update_tile_id: u16,
    tile_size_bytes_minus1: u8,
    tile_cols: u16,
    tile_rows: u16,
    base_q_idx: u8,
    delta_q_y_dc: i8,
    diff_uv_delta: u8,
    delta_q_u_dc: i8,
    delta_q_u_ac: i8,
    delta_q_v_dc: i8,
    delta_q_v_ac: i8,
    using_qmatrix: u8,
    qm_y: u8,
    qm_u: u8,
    qm_v: u8,
    segmentation_enabled: u8,
    segmentation_update_map: u8,
    segmentation_temporal_update: u8,
    segmentation_update_data: u8,
    feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    delta_q_present: u8,
    delta_q_res: u8,
    delta_lf_present: u8,
    delta_lf_res: u8,
    delta_lf_multi: u8,
    loop_filter_level: [u8; 4],
    loop_filter_sharpness: u8,
    loop_filter_delta_enabled: u8,
    loop_filter_delta_update: u8,
    update_ref_delta: [u8; AV1_TOTAL_REFS_PER_FRAME],
    loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    update_mode_delta: [u8; 2],
    loop_filter_mode_deltas: [i8; 2],
    cdef_damping_minus_3: u8,
    cdef_bits: u8,
    cdef_y_pri_strength: [u8; 8],
    cdef_y_sec_strength: [u8; 8],
    cdef_uv_pri_strength: [u8; 8],
    cdef_uv_sec_strength: [u8; 8],
    lr_type: [u8; 3],
    lr_unit_shift: u8,
    lr_uv_shift: u8,
    tx_mode: u8,
    reference_select: u8,
    skip_mode_present: u8,
    allow_warped_motion: u8,
    reduced_tx_set: u8,
    is_global: [u8; AV1_TOTAL_REFS_PER_FRAME],
    is_rot_zoom: [u8; AV1_TOTAL_REFS_PER_FRAME],
    is_translation: [u8; AV1_TOTAL_REFS_PER_FRAME],
    gm_params: [[u32; 6]; AV1_TOTAL_REFS_PER_FRAME],
    film_grain: FilmGrainParams,
}

/// `AV1ReferenceFrameState` (cbs_av1.h).
#[derive(Clone, Default)]
struct ReferenceFrameState {
    valid: bool,
    frame_id: u32,
    upscaled_width: i32,
    frame_width: i32,
    frame_height: i32,
    render_width: i32,
    render_height: i32,
    frame_type: u8,
    subsampling_x: u8,
    subsampling_y: u8,
    bit_depth: u8,
    order_hint: u8,
    saved_order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    loop_filter_mode_deltas: [i8; 2],
    feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

/// `CodedBitstreamAV1Context` (cbs_av1.h): parsing state shared across OBUs.
#[derive(Clone, Default)]
struct CbsAv1Context {
    seen_frame_header: bool,
    temporal_id: u8,
    spatial_id: u8,
    operating_point_idc: u16,
    bit_depth: u8,
    order_hint: u8,
    frame_width: i32,
    frame_height: i32,
    upscaled_width: i32,
    render_width: i32,
    render_height: i32,
    num_planes: u8,
    coded_lossless: bool,
    all_lossless: bool,
    tile_cols: u16,
    tile_rows: u16,
    tile_num: u16,
    order_hints: [u8; AV1_TOTAL_REFS_PER_FRAME],
    ref_frame_sign_bias: [u8; AV1_TOTAL_REFS_PER_FRAME],
    refs: [ReferenceFrameState; AV1_NUM_REF_FRAMES],
    operating_point: i32,
    loop_filter_ref_deltas: [i8; AV1_TOTAL_REFS_PER_FRAME],
    loop_filter_mode_deltas: [i8; 2],
    feature_enabled: [[u8; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
    feature_value: [[i16; AV1_SEG_LVL_MAX]; AV1_MAX_SEGMENTS],
}

// ===========================================================================
// libavcodec/cbs_av1.c bit reader helpers (read side)
// ===========================================================================

#[inline]
fn need(gb: &GetBitContext, n: i32) -> Result<(), i32> {
    if gb.bits_left() < n {
        Err(AVERROR_INVALIDDATA)
    } else {
        Ok(())
    }
}

#[inline]
fn read_unsigned(gb: &mut GetBitContext, n: i32) -> Result<u32, i32> {
    need(gb, n)?;
    Ok(gb.get_bits(n))
}

#[inline]
fn read_signed(gb: &mut GetBitContext, n: i32) -> Result<i32, i32> {
    need(gb, n)?;
    Ok(gb.get_sbits(n))
}

/// `av_log2` for 32-bit integers (floor log2).  `av_log2(0)` is undefined in
/// C; callers here never pass 0.
#[inline]
fn av_log2(v: u32) -> u32 {
    debug_assert!(v > 0);
    31 - v.leading_zeros()
}

#[inline]
fn clip_u32(v: i32, lo: i32, hi: i32) -> i32 {
    v.max(lo).min(hi)
}

/// `cbs_av1_read_uvlc`.
fn read_uvlc(gb: &mut GetBitContext) -> Result<u32, i32> {
    let mut zeroes = 0u32;
    while zeroes < 32 {
        need(gb, 1)?;
        if gb.get_bits1() != 0 {
            break;
        }
        zeroes += 1;
    }
    if zeroes >= 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    need(gb, zeroes as i32)?;
    let bits_value = gb.get_bits_long(zeroes as i32);
    Ok(bits_value + (1u32 << zeroes) - 1)
}

/// `cbs_av1_read_ns`.
fn read_ns(gb: &mut GetBitContext, n: u32) -> Result<u32, i32> {
    debug_assert!(n > 0);
    let w = av_log2(n) + 1;
    let m = (1u32 << w) - n;
    need(gb, w as i32)?;
    let v = if w > 1 { gb.get_bits(w as i32 - 1) } else { 0 };
    if v < m {
        Ok(v)
    } else {
        let extra_bit = gb.get_bits1();
        Ok((v << 1) - m + extra_bit)
    }
}

/// `cbs_av1_read_increment`.
fn read_increment(gb: &mut GetBitContext, range_min: u32, range_max: u32) -> Result<u32, i32> {
    debug_assert!(range_min <= range_max && range_max - range_min < 32);
    let mut value = range_min;
    while value < range_max {
        need(gb, 1)?;
        if gb.get_bits1() != 0 {
            value += 1;
        } else {
            break;
        }
    }
    Ok(value)
}

/// `cbs_av1_read_subexp`.
fn read_subexp(gb: &mut GetBitContext, range_max: u32) -> Result<u32, i32> {
    debug_assert!(range_max > 0);
    let max_len = av_log2(range_max - 1) - 3;
    let len = read_increment(gb, 0, max_len)?;
    let (range_bits, range_offset) = if len != 0 {
        (2 + len, 1u32 << (2 + len))
    } else {
        (3, 0)
    };
    let mut value = if len < max_len {
        read_unsigned(gb, range_bits as i32)?
    } else {
        read_ns(gb, range_max - range_offset)?
    };
    value += range_offset;
    Ok(value)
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

#[inline]
fn read_range(gb: &mut GetBitContext, n: i32, min: u32, max: u32) -> Result<u32, i32> {
    let v = read_unsigned(gb, n)?;
    if v < min || v > max {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(v)
}

/// `delta_q(name)` macro.
fn read_delta_q(gb: &mut GetBitContext) -> Result<i8, i32> {
    let delta_coded = gb.get_bits1();
    if delta_coded != 0 {
        Ok(read_signed(gb, 7)? as i8)
    } else {
        Ok(0)
    }
}

// ===========================================================================
// libavcodec/cbs_av1_syntax_template.c (read side)
// ===========================================================================

impl CbsAv1Context {
    /// `color_config`.
    fn read_color_config(
        &mut self,
        gb: &mut GetBitContext,
        cc: &mut ColorConfig,
        seq_profile: u8,
    ) -> Result<(), i32> {
        cc.high_bitdepth = gb.get_bits1() as u8;
        if seq_profile == 2 && cc.high_bitdepth != 0 {
            cc.twelve_bit = gb.get_bits1() as u8;
            self.bit_depth = if cc.twelve_bit != 0 { 12 } else { 10 };
        } else {
            self.bit_depth = if cc.high_bitdepth != 0 { 10 } else { 8 };
        }

        if seq_profile == 1 {
            cc.mono_chrome = 0;
        } else {
            cc.mono_chrome = gb.get_bits1() as u8;
        }
        self.num_planes = if cc.mono_chrome != 0 { 1 } else { 3 };

        cc.color_description_present_flag = gb.get_bits1() as u8;
        if cc.color_description_present_flag != 0 {
            cc.color_primaries = gb.get_bits(8) as u8;
            cc.transfer_characteristics = gb.get_bits(8) as u8;
            cc.matrix_coefficients = gb.get_bits(8) as u8;
        } else {
            cc.color_primaries = 2; // AVCOL_PRI_UNSPECIFIED
            cc.transfer_characteristics = 2; // AVCOL_TRC_UNSPECIFIED
            cc.matrix_coefficients = 2; // AVCOL_SPC_UNSPECIFIED
        }

        if cc.mono_chrome != 0 {
            cc.color_range = gb.get_bits1() as u8;
            cc.subsampling_x = 1;
            cc.subsampling_y = 1;
            cc.chroma_sample_position = AV1_CSP_UNKNOWN;
            cc.separate_uv_delta_q = 0;
        } else if cc.color_primaries == 1
            && cc.transfer_characteristics == 13
            && cc.matrix_coefficients == 0
        {
            // BT.709 / sRGB / identity
            cc.color_range = 1;
            cc.subsampling_x = 0;
            cc.subsampling_y = 0;
            cc.separate_uv_delta_q = gb.get_bits1() as u8;
        } else {
            cc.color_range = gb.get_bits1() as u8;
            if seq_profile == 0 {
                cc.subsampling_x = 1;
                cc.subsampling_y = 1;
            } else if seq_profile == 1 {
                cc.subsampling_x = 0;
                cc.subsampling_y = 0;
            } else if self.bit_depth == 12 {
                cc.subsampling_x = gb.get_bits1() as u8;
                if cc.subsampling_x != 0 {
                    cc.subsampling_y = gb.get_bits1() as u8;
                } else {
                    cc.subsampling_y = 0;
                }
            } else {
                cc.subsampling_x = 1;
                cc.subsampling_y = 0;
            }
            if cc.subsampling_x != 0 && cc.subsampling_y != 0 {
                cc.chroma_sample_position = read_range(
                    gb,
                    2,
                    AV1_CSP_UNKNOWN as u32,
                    AV1_CSP_COLOCATED as u32,
                )? as u8;
            }
            cc.separate_uv_delta_q = gb.get_bits1() as u8;
        }
        Ok(())
    }

    /// `sequence_header_obu`.
    fn read_sequence_header(&mut self, gb: &mut GetBitContext, seq: &mut SequenceHeader) -> Result<(), i32> {
        self.seen_frame_header = false;
        seq.seq_profile = read_range(gb, 3, 0, 2)? as u8;
        seq.still_picture = gb.get_bits1() as u8;
        seq.reduced_still_picture_header = gb.get_bits1() as u8;

        if seq.reduced_still_picture_header != 0 {
            seq.timing_info_present_flag = 0;
            seq.decoder_model_info_present_flag = 0;
            seq.initial_display_delay_present_flag = 0;
            seq.operating_points_cnt_minus_1 = 0;
            seq.operating_point_idc[0] = 0;
            seq.seq_level_idx[0] = gb.get_bits(5) as u8;
            seq.seq_tier[0] = 0;
            seq.decoder_model_present_for_this_op[0] = 0;
            seq.initial_display_delay_present_for_this_op[0] = 0;
        } else {
            seq.timing_info_present_flag = gb.get_bits1() as u8;
            if seq.timing_info_present_flag != 0 {
                seq.timing_info.num_units_in_display_tick = read_range(gb, 32, 1, u32::MAX)?;
                seq.timing_info.time_scale = read_range(gb, 32, 1, u32::MAX)?;
                seq.timing_info.equal_picture_interval = gb.get_bits1() as u8;
                if seq.timing_info.equal_picture_interval != 0 {
                    seq.timing_info.num_ticks_per_picture_minus_1 = read_uvlc(gb)?;
                }
                seq.decoder_model_info_present_flag = gb.get_bits1() as u8;
                if seq.decoder_model_info_present_flag != 0 {
                    seq.decoder_model_info.buffer_delay_length_minus_1 = gb.get_bits(5) as u8;
                    seq.decoder_model_info.num_units_in_decoding_tick =
                        read_range(gb, 32, 1, u32::MAX)?;
                    seq.decoder_model_info.buffer_removal_time_length_minus_1 =
                        gb.get_bits(5) as u8;
                    seq.decoder_model_info.frame_presentation_time_length_minus_1 =
                        gb.get_bits(5) as u8;
                }
            } else {
                seq.decoder_model_info_present_flag = 0;
            }
            seq.initial_display_delay_present_flag = gb.get_bits1() as u8;
            seq.operating_points_cnt_minus_1 = gb.get_bits(5) as u8;
            for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                seq.operating_point_idc[i] = gb.get_bits(12) as u16;
                seq.seq_level_idx[i] = gb.get_bits(5) as u8;
                if seq.seq_level_idx[i] > 7 {
                    seq.seq_tier[i] = gb.get_bits1() as u8;
                } else {
                    seq.seq_tier[i] = 0;
                }
                if seq.decoder_model_info_present_flag != 0 {
                    seq.decoder_model_present_for_this_op[i] = gb.get_bits1() as u8;
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let n = seq.decoder_model_info.buffer_delay_length_minus_1 as i32 + 1;
                        seq.decoder_buffer_delay[i] = read_unsigned(gb, n)?;
                        seq.encoder_buffer_delay[i] = read_unsigned(gb, n)?;
                        seq.low_delay_mode_flag[i] = gb.get_bits1() as u8;
                    }
                } else {
                    seq.decoder_model_present_for_this_op[i] = 0;
                }
                if seq.initial_display_delay_present_flag != 0 {
                    seq.initial_display_delay_present_for_this_op[i] = gb.get_bits1() as u8;
                    if seq.initial_display_delay_present_for_this_op[i] != 0 {
                        seq.initial_display_delay_minus_1[i] = gb.get_bits(4) as u8;
                    }
                }
            }
        }

        seq.frame_width_bits_minus_1 = gb.get_bits(4) as u8;
        seq.frame_height_bits_minus_1 = gb.get_bits(4) as u8;

        seq.max_frame_width_minus_1 = gb.get_bits(seq.frame_width_bits_minus_1 as i32 + 1) as u16;
        seq.max_frame_height_minus_1 =
            gb.get_bits(seq.frame_height_bits_minus_1 as i32 + 1) as u16;

        if seq.reduced_still_picture_header != 0 {
            seq.frame_id_numbers_present_flag = 0;
        } else {
            seq.frame_id_numbers_present_flag = gb.get_bits1() as u8;
        }
        if seq.frame_id_numbers_present_flag != 0 {
            seq.delta_frame_id_length_minus_2 = gb.get_bits(4) as u8;
            seq.additional_frame_id_length_minus_1 = gb.get_bits(3) as u8;
        }

        seq.use_128x128_superblock = gb.get_bits1() as u8;
        seq.enable_filter_intra = gb.get_bits1() as u8;
        seq.enable_intra_edge_filter = gb.get_bits1() as u8;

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
            seq.enable_interintra_compound = gb.get_bits1() as u8;
            seq.enable_masked_compound = gb.get_bits1() as u8;
            seq.enable_warped_motion = gb.get_bits1() as u8;
            seq.enable_dual_filter = gb.get_bits1() as u8;
            seq.enable_order_hint = gb.get_bits1() as u8;
            if seq.enable_order_hint != 0 {
                seq.enable_jnt_comp = gb.get_bits1() as u8;
                seq.enable_ref_frame_mvs = gb.get_bits1() as u8;
            } else {
                seq.enable_jnt_comp = 0;
                seq.enable_ref_frame_mvs = 0;
            }
            seq.seq_choose_screen_content_tools = gb.get_bits1() as u8;
            if seq.seq_choose_screen_content_tools != 0 {
                seq.seq_force_screen_content_tools = AV1_SELECT_SCREEN_CONTENT_TOOLS;
            } else {
                seq.seq_force_screen_content_tools = gb.get_bits1() as u8;
            }
            if seq.seq_force_screen_content_tools > 0 {
                seq.seq_choose_integer_mv = gb.get_bits1() as u8;
                if seq.seq_choose_integer_mv != 0 {
                    seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
                } else {
                    seq.seq_force_integer_mv = gb.get_bits1() as u8;
                }
            } else {
                seq.seq_force_integer_mv = AV1_SELECT_INTEGER_MV;
            }
            if seq.enable_order_hint != 0 {
                seq.order_hint_bits_minus_1 = gb.get_bits(3) as u8;
            }
        }

        seq.enable_superres = gb.get_bits1() as u8;
        seq.enable_cdef = gb.get_bits1() as u8;
        seq.enable_restoration = gb.get_bits1() as u8;

        let mut cc = ColorConfig::default();
        self.read_color_config(gb, &mut cc, seq.seq_profile)?;
        seq.color_config = cc;

        seq.film_grain_params_present = gb.get_bits1() as u8;
        Ok(())
    }

    /// `set_frame_refs`.
    fn set_frame_refs(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let ref_frame_list = [
            AV1_REF_FRAME_LAST2,
            AV1_REF_FRAME_LAST3,
            AV1_REF_FRAME_BWDREF,
            AV1_REF_FRAME_ALTREF2,
            AV1_REF_FRAME_ALTREF,
        ];
        let mut ref_frame_idx = [AV1_REF_FRAME_NONE; AV1_REFS_PER_FRAME];
        ref_frame_idx[AV1_REF_FRAME_LAST - AV1_REF_FRAME_LAST] = fh.last_frame_idx as i32;
        ref_frame_idx[AV1_REF_FRAME_GOLDEN - AV1_REF_FRAME_LAST] = fh.golden_frame_idx as i32;

        let mut used_frame = [0u8; AV1_NUM_REF_FRAMES];
        used_frame[fh.last_frame_idx as usize] = 1;
        used_frame[fh.golden_frame_idx as usize] = 1;

        let cur_frame_hint = 1i32 << seq.order_hint_bits_minus_1;
        let mut shifted_order_hints = [0i32; AV1_NUM_REF_FRAMES];
        for i in 0..AV1_NUM_REF_FRAMES {
            shifted_order_hints[i] = cur_frame_hint
                + get_relative_dist(seq, self.refs[i].order_hint as u32, self.order_hint as u32);
        }

        let mut latest_order_hint = shifted_order_hints[fh.last_frame_idx as usize];
        let mut earliest_order_hint = shifted_order_hints[fh.golden_frame_idx as usize];

        let mut rf: i32 = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0 && hint >= cur_frame_hint && (rf < 0 || hint >= latest_order_hint)
            {
                rf = i as i32;
                latest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_ALTREF - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0
                && hint >= cur_frame_hint
                && (rf < 0 || hint < earliest_order_hint)
            {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_BWDREF - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if used_frame[i] == 0
                && hint >= cur_frame_hint
                && (rf < 0 || hint < earliest_order_hint)
            {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        if rf >= 0 {
            ref_frame_idx[AV1_REF_FRAME_ALTREF2 - AV1_REF_FRAME_LAST] = rf;
            used_frame[rf as usize] = 1;
        }

        for i in 0..AV1_REFS_PER_FRAME - 2 {
            let ref_frame = ref_frame_list[i];
            if ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] < 0 {
                rf = AV1_REF_FRAME_NONE;
                for j in 0..AV1_NUM_REF_FRAMES {
                    let hint = shifted_order_hints[j];
                    if used_frame[j] == 0
                        && hint < cur_frame_hint
                        && (rf < 0 || hint >= latest_order_hint)
                    {
                        rf = j as i32;
                        latest_order_hint = hint;
                    }
                }
                if rf >= 0 {
                    ref_frame_idx[ref_frame - AV1_REF_FRAME_LAST] = rf;
                    used_frame[rf as usize] = 1;
                }
            }
        }

        rf = AV1_REF_FRAME_NONE;
        for i in 0..AV1_NUM_REF_FRAMES {
            let hint = shifted_order_hints[i];
            if rf < 0 || hint < earliest_order_hint {
                rf = i as i32;
                earliest_order_hint = hint;
            }
        }
        for i in 0..AV1_REFS_PER_FRAME {
            if ref_frame_idx[i] < 0 {
                ref_frame_idx[i] = rf;
            }
            fh.ref_frame_idx[i] = ref_frame_idx[i] as i8;
        }
        let _ = gb;
        Ok(())
    }

    /// `superres_params`.
    fn superres_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if seq.enable_superres != 0 {
            fh.use_superres = gb.get_bits1() as u8;
        } else {
            fh.use_superres = 0;
        }
        let denom = if fh.use_superres != 0 {
            fh.coded_denom = gb.get_bits(3) as u8;
            fh.coded_denom as i32 + AV1_SUPERRES_DENOM_MIN
        } else {
            AV1_SUPERRES_NUM
        };
        self.upscaled_width = self.frame_width;
        self.frame_width = (self.upscaled_width * AV1_SUPERRES_NUM + denom / 2) / denom;
        Ok(())
    }

    /// `frame_size`.
    fn frame_size(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if fh.frame_size_override_flag != 0 {
            fh.frame_width_minus_1 = gb.get_bits(seq.frame_width_bits_minus_1 as i32 + 1) as u16;
            fh.frame_height_minus_1 =
                gb.get_bits(seq.frame_height_bits_minus_1 as i32 + 1) as u16;
        } else {
            fh.frame_width_minus_1 = seq.max_frame_width_minus_1;
            fh.frame_height_minus_1 = seq.max_frame_height_minus_1;
        }
        self.frame_width = fh.frame_width_minus_1 as i32 + 1;
        self.frame_height = fh.frame_height_minus_1 as i32 + 1;
        self.superres_params(gb, seq, fh)
    }

    /// `render_size`.
    fn render_size(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
        fh.render_and_frame_size_different = gb.get_bits1() as u8;
        if fh.render_and_frame_size_different != 0 {
            fh.render_width_minus_1 = gb.get_bits(16) as u16;
            fh.render_height_minus_1 = gb.get_bits(16) as u16;
        } else {
            fh.render_width_minus_1 = fh.frame_width_minus_1;
            fh.render_height_minus_1 = fh.frame_height_minus_1;
        }
        self.render_width = fh.render_width_minus_1 as i32 + 1;
        self.render_height = fh.render_height_minus_1 as i32 + 1;
        Ok(())
    }

    /// `frame_size_with_refs`.
    fn frame_size_with_refs(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let mut i = 0;
        while i < AV1_REFS_PER_FRAME {
            fh.found_ref[i] = gb.get_bits1() as u8;
            if fh.found_ref[i] != 0 {
                let r = &self.refs[fh.ref_frame_idx[i] as usize];
                if !r.valid {
                    return Err(AVERROR_INVALIDDATA);
                }
                fh.frame_width_minus_1 = r.upscaled_width as u16 - 1;
                fh.frame_height_minus_1 = r.frame_height as u16 - 1;
                fh.render_width_minus_1 = r.render_width as u16 - 1;
                fh.render_height_minus_1 = r.render_height as u16 - 1;
                self.upscaled_width = r.upscaled_width;
                self.frame_width = self.upscaled_width;
                self.frame_height = r.frame_height;
                self.render_width = r.render_width;
                self.render_height = r.render_height;
                break;
            }
            i += 1;
        }
        if i >= AV1_REFS_PER_FRAME {
            self.frame_size(gb, seq, fh)?;
            self.render_size(gb, fh)?;
        } else {
            self.superres_params(gb, seq, fh)?;
        }
        Ok(())
    }

    /// `interpolation_filter`.
    fn interpolation_filter(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        fh.is_filter_switchable = gb.get_bits1() as u8;
        if fh.is_filter_switchable != 0 {
            fh.interpolation_filter = AV1_INTERPOLATION_FILTER_SWITCHABLE;
        } else {
            fh.interpolation_filter = gb.get_bits(2) as u8;
        }
    }

    /// `tile_info`.
    fn tile_info(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let mi_cols = 2 * ((self.frame_width + 7) >> 3);
        let mi_rows = 2 * ((self.frame_height + 7) >> 3);

        let (sb_cols, sb_rows, sb_shift) = if seq.use_128x128_superblock != 0 {
            ((mi_cols + 31) >> 5, (mi_rows + 31) >> 5, 5)
        } else {
            ((mi_cols + 15) >> 4, (mi_rows + 15) >> 4, 4)
        };
        let sb_size = sb_shift + 2;

        let max_tile_width_sb = AV1_MAX_TILE_WIDTH as i32 >> sb_size;
        let mut max_tile_area_sb = AV1_MAX_TILE_AREA as i32 >> (2 * sb_size);

        let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols = tile_log2(1, sb_cols.min(AV1_MAX_TILE_COLS as i32));
        let max_log2_tile_rows = tile_log2(1, sb_rows.min(AV1_MAX_TILE_ROWS as i32));
        let min_log2_tiles =
            tile_log2(max_tile_area_sb, sb_rows * sb_cols).max(min_log2_tile_cols);

        fh.uniform_tile_spacing_flag = gb.get_bits1() as u8;

        if fh.uniform_tile_spacing_flag != 0 {
            fh.tile_cols_log2 =
                read_increment(gb, min_log2_tile_cols as u32, max_log2_tile_cols as u32)? as u8;

            let tile_width_sb = (sb_cols + (1 << fh.tile_cols_log2) - 1) >> fh.tile_cols_log2;
            let mut off = 0;
            let mut j = 0;
            while off < sb_cols {
                fh.tile_start_col_sb[j] = off as u8;
                j += 1;
                off += tile_width_sb;
            }
            fh.tile_cols = ((sb_cols + tile_width_sb - 1) / tile_width_sb) as u16;

            let min_log2_tile_rows = (min_log2_tiles - fh.tile_cols_log2 as i32).max(0);
            fh.tile_rows_log2 =
                read_increment(gb, min_log2_tile_rows as u32, max_log2_tile_rows as u32)? as u8;

            let tile_height_sb = (sb_rows + (1 << fh.tile_rows_log2) - 1) >> fh.tile_rows_log2;
            let mut off = 0;
            let mut j = 0;
            while off < sb_rows {
                fh.tile_start_row_sb[j] = off as u8;
                j += 1;
                off += tile_height_sb;
            }
            fh.tile_rows = ((sb_rows + tile_height_sb - 1) / tile_height_sb) as u16;

            let cols = fh.tile_cols as usize;
            let rows = fh.tile_rows as usize;
            for i in 0..cols - 1 {
                fh.width_in_sbs_minus_1[i] = tile_width_sb as u8 - 1;
            }
            fh.width_in_sbs_minus_1[cols - 1] =
                (sb_cols - (cols as i32 - 1) * tile_width_sb - 1) as u8;
            for i in 0..rows - 1 {
                fh.height_in_sbs_minus_1[i] = tile_height_sb as u8 - 1;
            }
            fh.height_in_sbs_minus_1[rows - 1] =
                (sb_rows - (rows as i32 - 1) * tile_height_sb - 1) as u8;
        } else {
            let mut widest_tile_sb = 0;
            let mut start_sb = 0;
            let mut i = 0;
            while start_sb < sb_cols && i < AV1_MAX_TILE_COLS {
                fh.tile_start_col_sb[i] = start_sb as u8;
                let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
                fh.width_in_sbs_minus_1[i] = read_ns(gb, max_width as u32)? as u8;
                let size_sb = fh.width_in_sbs_minus_1[i] as i32 + 1;
                widest_tile_sb = widest_tile_sb.max(size_sb);
                start_sb += size_sb;
                i += 1;
            }
            fh.tile_cols_log2 = tile_log2(1, i as i32) as u8;
            fh.tile_cols = i as u16;

            if min_log2_tiles > 0 {
                max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
            } else {
                max_tile_area_sb = sb_rows * sb_cols;
            }
            let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);

            start_sb = 0;
            i = 0;
            while start_sb < sb_rows && i < AV1_MAX_TILE_ROWS {
                fh.tile_start_row_sb[i] = start_sb as u8;
                let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
                fh.height_in_sbs_minus_1[i] = read_ns(gb, max_height as u32)? as u8;
                let size_sb = fh.height_in_sbs_minus_1[i] as i32 + 1;
                start_sb += size_sb;
                i += 1;
            }
            fh.tile_rows_log2 = tile_log2(1, i as i32) as u8;
            fh.tile_rows = i as u16;
        }

        if fh.tile_cols_log2 > 0 || fh.tile_rows_log2 > 0 {
            fh.context_update_tile_id = gb
                .get_bits(fh.tile_cols_log2 as i32 + fh.tile_rows_log2 as i32) as u16;
            fh.tile_size_bytes_minus1 = gb.get_bits(2) as u8;
        } else {
            fh.context_update_tile_id = 0;
        }

        self.tile_cols = fh.tile_cols;
        self.tile_rows = fh.tile_rows;
        Ok(())
    }

    /// `quantization_params`.
    fn quantization_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        fh.base_q_idx = gb.get_bits(8) as u8;
        fh.delta_q_y_dc = read_delta_q(gb)?;
        if self.num_planes > 1 {
            if seq.color_config.separate_uv_delta_q != 0 {
                fh.diff_uv_delta = gb.get_bits1() as u8;
            } else {
                fh.diff_uv_delta = 0;
            }
            fh.delta_q_u_dc = read_delta_q(gb)?;
            fh.delta_q_u_ac = read_delta_q(gb)?;
            if fh.diff_uv_delta != 0 {
                fh.delta_q_v_dc = read_delta_q(gb)?;
                fh.delta_q_v_ac = read_delta_q(gb)?;
            } else {
                fh.delta_q_v_dc = fh.delta_q_u_dc;
                fh.delta_q_v_ac = fh.delta_q_u_ac;
            }
        } else {
            fh.delta_q_u_dc = 0;
            fh.delta_q_u_ac = 0;
            fh.delta_q_v_dc = 0;
            fh.delta_q_v_ac = 0;
        }

        fh.using_qmatrix = gb.get_bits1() as u8;
        if fh.using_qmatrix != 0 {
            fh.qm_y = gb.get_bits(4) as u8;
            fh.qm_u = gb.get_bits(4) as u8;
            if seq.color_config.separate_uv_delta_q != 0 {
                fh.qm_v = gb.get_bits(4) as u8;
            } else {
                fh.qm_v = fh.qm_u;
            }
        }
        Ok(())
    }

    /// `segmentation_params`.
    fn segmentation_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        const BITS: [u8; AV1_SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
        const SIGN: [u8; AV1_SEG_LVL_MAX] = [1, 1, 1, 1, 1, 0, 0, 0];

        fh.segmentation_enabled = gb.get_bits1() as u8;
        if fh.segmentation_enabled != 0 {
            if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                fh.segmentation_update_map = 1;
                fh.segmentation_temporal_update = 0;
                fh.segmentation_update_data = 1;
            } else {
                fh.segmentation_update_map = gb.get_bits1() as u8;
                if fh.segmentation_update_map != 0 {
                    fh.segmentation_temporal_update = gb.get_bits1() as u8;
                } else {
                    fh.segmentation_temporal_update = 0;
                }
                fh.segmentation_update_data = gb.get_bits1() as u8;
            }

            for i in 0..AV1_MAX_SEGMENTS {
                let (ref_feature_enabled, ref_feature_value) =
                    if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                        ([0u8; AV1_SEG_LVL_MAX], [0i16; AV1_SEG_LVL_MAX])
                    } else {
                        let r =
                            &self.refs[fh.ref_frame_idx[fh.primary_ref_frame as usize] as usize];
                        (r.feature_enabled[i], r.feature_value[i])
                    };
                for j in 0..AV1_SEG_LVL_MAX {
                    if fh.segmentation_update_data != 0 {
                        fh.feature_enabled[i][j] = gb.get_bits1() as u8;
                        if fh.feature_enabled[i][j] != 0 && BITS[j] > 0 {
                            if SIGN[j] != 0 {
                                fh.feature_value[i][j] =
                                    read_signed(gb, 1 + BITS[j] as i32)? as i16;
                            } else {
                                fh.feature_value[i][j] =
                                    read_unsigned(gb, BITS[j] as i32)? as i16;
                            }
                        } else {
                            fh.feature_value[i][j] = 0;
                        }
                    } else {
                        fh.feature_enabled[i][j] = ref_feature_enabled[j];
                        fh.feature_value[i][j] = ref_feature_value[j];
                    }
                }
            }
        } else {
            for i in 0..AV1_MAX_SEGMENTS {
                for j in 0..AV1_SEG_LVL_MAX {
                    fh.feature_enabled[i][j] = 0;
                    fh.feature_value[i][j] = 0;
                }
            }
        }
        Ok(())
    }

    /// `delta_q_params`.
    fn delta_q_params(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.base_q_idx > 0 {
            fh.delta_q_present = gb.get_bits1() as u8;
        } else {
            fh.delta_q_present = 0;
        }
        if fh.delta_q_present != 0 {
            fh.delta_q_res = gb.get_bits(2) as u8;
        }
    }

    /// `delta_lf_params`.
    fn delta_lf_params(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.delta_q_present != 0 {
            if fh.allow_intrabc == 0 {
                fh.delta_lf_present = gb.get_bits1() as u8;
            } else {
                fh.delta_lf_present = 0;
            }
            if fh.delta_lf_present != 0 {
                fh.delta_lf_res = gb.get_bits(2) as u8;
                fh.delta_lf_multi = gb.get_bits1() as u8;
            } else {
                fh.delta_lf_res = 0;
                fh.delta_lf_multi = 0;
            }
        } else {
            fh.delta_lf_present = 0;
            fh.delta_lf_res = 0;
            fh.delta_lf_multi = 0;
        }
    }

    /// `loop_filter_params`.
    fn loop_filter_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        const DEFAULT_REF_DELTAS: [i8; AV1_TOTAL_REFS_PER_FRAME] =
            [1, 0, 0, 0, -1, 0, -1, -1];
        const DEFAULT_MODE_DELTAS: [i8; 2] = [0, 0];

        if self.coded_lossless || fh.allow_intrabc != 0 {
            fh.loop_filter_level[0] = 0;
            fh.loop_filter_level[1] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_INTRA] = 1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST2] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_LAST3] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_BWDREF] = 0;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_GOLDEN] = -1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF] = -1;
            fh.loop_filter_ref_deltas[AV1_REF_FRAME_ALTREF2] = -1;
            fh.loop_filter_mode_deltas[0] = 0;
            fh.loop_filter_mode_deltas[1] = 0;
            return Ok(());
        }

        fh.loop_filter_level[0] = gb.get_bits(6) as u8;
        fh.loop_filter_level[1] = gb.get_bits(6) as u8;
        if self.num_planes > 1 {
            if fh.loop_filter_level[0] != 0 || fh.loop_filter_level[1] != 0 {
                fh.loop_filter_level[2] = gb.get_bits(6) as u8;
                fh.loop_filter_level[3] = gb.get_bits(6) as u8;
            }
        }
        fh.loop_filter_sharpness = gb.get_bits(3) as u8;

        fh.loop_filter_delta_enabled = gb.get_bits1() as u8;
        if fh.loop_filter_delta_enabled != 0 {
            let (ref_ref_deltas, ref_mode_deltas) =
                if fh.primary_ref_frame as usize == AV1_PRIMARY_REF_NONE {
                    (DEFAULT_REF_DELTAS, DEFAULT_MODE_DELTAS)
                } else {
                    let r = &self.refs[fh.ref_frame_idx[fh.primary_ref_frame as usize] as usize];
                    (r.loop_filter_ref_deltas, r.loop_filter_mode_deltas)
                };
            fh.loop_filter_delta_update = gb.get_bits1() as u8;
            for i in 0..AV1_TOTAL_REFS_PER_FRAME {
                if fh.loop_filter_delta_update != 0 {
                    fh.update_ref_delta[i] = gb.get_bits1() as u8;
                } else {
                    fh.update_ref_delta[i] = 0;
                }
                if fh.update_ref_delta[i] != 0 {
                    fh.loop_filter_ref_deltas[i] = read_signed(gb, 7)? as i8;
                } else {
                    fh.loop_filter_ref_deltas[i] = ref_ref_deltas[i];
                }
            }
            for i in 0..2 {
                if fh.loop_filter_delta_update != 0 {
                    fh.update_mode_delta[i] = gb.get_bits1() as u8;
                } else {
                    fh.update_mode_delta[i] = 0;
                }
                if fh.update_mode_delta[i] != 0 {
                    fh.loop_filter_mode_deltas[i] = read_signed(gb, 7)? as i8;
                } else {
                    fh.loop_filter_mode_deltas[i] = ref_mode_deltas[i];
                }
            }
        } else {
            fh.loop_filter_ref_deltas = DEFAULT_REF_DELTAS;
            fh.loop_filter_mode_deltas = DEFAULT_MODE_DELTAS;
        }
        Ok(())
    }

    /// `cdef_params`.
    fn cdef_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if self.coded_lossless || fh.allow_intrabc != 0 || seq.enable_cdef == 0 {
            fh.cdef_damping_minus_3 = 0;
            fh.cdef_bits = 0;
            fh.cdef_y_pri_strength[0] = 0;
            fh.cdef_y_sec_strength[0] = 0;
            fh.cdef_uv_pri_strength[0] = 0;
            fh.cdef_uv_sec_strength[0] = 0;
            return Ok(());
        }
        fh.cdef_damping_minus_3 = gb.get_bits(2) as u8;
        fh.cdef_bits = gb.get_bits(2) as u8;
        for i in 0..(1usize << fh.cdef_bits) {
            fh.cdef_y_pri_strength[i] = gb.get_bits(4) as u8;
            fh.cdef_y_sec_strength[i] = gb.get_bits(2) as u8;
            if fh.cdef_y_sec_strength[i] == 3 {
                fh.cdef_y_sec_strength[i] += 1;
            }
            if self.num_planes > 1 {
                fh.cdef_uv_pri_strength[i] = gb.get_bits(4) as u8;
                fh.cdef_uv_sec_strength[i] = gb.get_bits(2) as u8;
                if fh.cdef_uv_sec_strength[i] == 3 {
                    fh.cdef_uv_sec_strength[i] += 1;
                }
            }
        }
        Ok(())
    }

    /// `lr_params`.
    fn lr_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if self.all_lossless || fh.allow_intrabc != 0 || seq.enable_restoration == 0 {
            return Ok(());
        }
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        for i in 0..self.num_planes as usize {
            fh.lr_type[i] = gb.get_bits(2) as u8;
            if fh.lr_type[i] != AV1_RESTORE_NONE {
                uses_lr = true;
                if i > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if uses_lr {
            if seq.use_128x128_superblock != 0 {
                fh.lr_unit_shift = read_increment(gb, 1, 2)? as u8;
            } else {
                fh.lr_unit_shift = read_increment(gb, 0, 2)? as u8;
            }
            if seq.color_config.subsampling_x != 0
                && seq.color_config.subsampling_y != 0
                && uses_chroma_lr
            {
                fh.lr_uv_shift = gb.get_bits1() as u8;
            } else {
                fh.lr_uv_shift = 0;
            }
        }
        Ok(())
    }

    /// `read_tx_mode`.
    fn read_tx_mode(&mut self, gb: &mut GetBitContext, fh: &mut FrameHeader) -> Result<(), i32> {
        if self.coded_lossless {
            fh.tx_mode = AV1_ONLY_4X4;
        } else {
            fh.tx_mode = read_increment(gb, AV1_TX_MODE_LARGEST as u32, AV1_TX_MODE_SELECT as u32)?
                as u8;
        }
        Ok(())
    }

    /// `frame_reference_mode`.
    fn frame_reference_mode(gb: &mut GetBitContext, fh: &mut FrameHeader) {
        if fh.frame_type == AV1_FRAME_INTRA_ONLY || fh.frame_type == AV1_FRAME_KEY {
            fh.reference_select = 0;
        } else {
            fh.reference_select = gb.get_bits1() as u8;
        }
    }

    /// `skip_mode_params`.
    fn skip_mode_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let skip_mode_allowed;
        if fh.frame_type == AV1_FRAME_KEY
            || fh.frame_type == AV1_FRAME_INTRA_ONLY
            || fh.reference_select == 0
            || seq.enable_order_hint == 0
        {
            skip_mode_allowed = false;
        } else {
            let mut forward_idx: i32 = -1;
            let mut backward_idx: i32 = -1;
            let mut forward_hint = 0u32;
            let mut backward_hint = 0u32;
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint as u32;
                let dist = get_relative_dist(seq, ref_hint, self.order_hint as u32);
                if dist < 0 {
                    if forward_idx < 0 || get_relative_dist(seq, ref_hint, forward_hint) > 0 {
                        forward_idx = i as i32;
                        forward_hint = ref_hint;
                    }
                } else if dist > 0 {
                    if backward_idx < 0 || get_relative_dist(seq, ref_hint, backward_hint) < 0 {
                        backward_idx = i as i32;
                        backward_hint = ref_hint;
                    }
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
                    let ref_hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint as u32;
                    if get_relative_dist(seq, ref_hint, forward_hint) < 0
                        && (second_forward_idx < 0
                            || get_relative_dist(seq, ref_hint, second_forward_hint) > 0)
                    {
                        second_forward_idx = i as i32;
                        second_forward_hint = ref_hint;
                    }
                }
                skip_mode_allowed = second_forward_idx >= 0;
            }
        }
        if skip_mode_allowed {
            fh.skip_mode_present = gb.get_bits1() as u8;
        } else {
            fh.skip_mode_present = 0;
        }
        Ok(())
    }

    /// `global_motion_param`.
    fn global_motion_param(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
        warp_type: u8,
        rf: usize,
        idx: usize,
    ) -> Result<(), i32> {
        let (abs_bits, _prec_bits) = if idx < 2 {
            if warp_type == AV1_WARP_MODEL_TRANSLATION {
                let hp = fh.allow_high_precision_mv == 0;
                (
                    AV1_GM_ABS_TRANS_ONLY_BITS - hp as u32,
                    AV1_GM_TRANS_ONLY_PREC_BITS - hp as u32,
                )
            } else {
                (AV1_GM_ABS_TRANS_BITS, AV1_GM_TRANS_PREC_BITS)
            }
        } else {
            (AV1_GM_ABS_ALPHA_BITS, AV1_GM_ALPHA_PREC_BITS)
        };
        let num_syms = 2 * (1 << abs_bits) + 1;
        fh.gm_params[rf][idx] = read_subexp(gb, num_syms)?;
        Ok(())
    }

    /// `global_motion_params`.
    fn global_motion_params(
        &mut self,
        gb: &mut GetBitContext,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        if fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY {
            return Ok(());
        }
        for rf in AV1_REF_FRAME_LAST..=AV1_REF_FRAME_ALTREF {
            fh.is_global[rf] = gb.get_bits1() as u8;
            let warp_type;
            if fh.is_global[rf] != 0 {
                fh.is_rot_zoom[rf] = gb.get_bits1() as u8;
                if fh.is_rot_zoom[rf] != 0 {
                    warp_type = AV1_WARP_MODEL_ROTZOOM;
                } else {
                    fh.is_translation[rf] = gb.get_bits1() as u8;
                    warp_type = if fh.is_translation[rf] != 0 {
                        AV1_WARP_MODEL_TRANSLATION
                    } else {
                        AV1_WARP_MODEL_AFFINE
                    };
                }
            } else {
                warp_type = AV1_WARP_MODEL_IDENTITY;
            }
            if warp_type >= AV1_WARP_MODEL_ROTZOOM {
                self.global_motion_param(gb, fh, warp_type, rf, 2)?;
                self.global_motion_param(gb, fh, warp_type, rf, 3)?;
                if warp_type == AV1_WARP_MODEL_AFFINE {
                    self.global_motion_param(gb, fh, warp_type, rf, 4)?;
                    self.global_motion_param(gb, fh, warp_type, rf, 5)?;
                }
            }
            if warp_type >= AV1_WARP_MODEL_TRANSLATION {
                self.global_motion_param(gb, fh, warp_type, rf, 0)?;
                self.global_motion_param(gb, fh, warp_type, rf, 1)?;
            }
        }
        Ok(())
    }

    /// `film_grain_params`.
    fn film_grain_params(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fg: &mut FilmGrainParams,
        fh: &FrameHeader,
    ) -> Result<(), i32> {
        if seq.film_grain_params_present == 0 || (fh.show_frame == 0 && fh.showable_frame == 0) {
            return Ok(());
        }
        fg.apply_grain = gb.get_bits1() as u8;
        if fg.apply_grain == 0 {
            return Ok(());
        }
        fg.grain_seed = gb.get_bits(16) as u16;
        if fh.frame_type == AV1_FRAME_INTER {
            fg.update_grain = gb.get_bits1() as u8;
        } else {
            fg.update_grain = 1;
        }
        if fg.update_grain == 0 {
            fg.film_grain_params_ref_idx = gb.get_bits(3) as u8;
            return Ok(());
        }
        fg.num_y_points = read_range(gb, 4, 0, 14)? as u8;
        for i in 0..fg.num_y_points as usize {
            let lo = if i != 0 {
                fg.point_y_value[i - 1] as u32 + 1
            } else {
                0
            };
            let hi = 255 - (fg.num_y_points as u32 - i as u32 - 1);
            fg.point_y_value[i] = read_range(gb, 8, lo, hi)? as u8;
            fg.point_y_scaling[i] = gb.get_bits(8) as u8;
        }
        if seq.color_config.mono_chrome != 0 {
            fg.chroma_scaling_from_luma = 0;
        } else {
            fg.chroma_scaling_from_luma = gb.get_bits1() as u8;
        }
        if seq.color_config.mono_chrome != 0
            || fg.chroma_scaling_from_luma != 0
            || (seq.color_config.subsampling_x != 0
                && seq.color_config.subsampling_y != 0
                && fg.num_y_points == 0)
        {
            fg.num_cb_points = 0;
            fg.num_cr_points = 0;
        } else {
            fg.num_cb_points = read_range(gb, 4, 0, 10)? as u8;
            for i in 0..fg.num_cb_points as usize {
                let lo = if i != 0 {
                    fg.point_cb_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cb_points as u32 - i as u32 - 1);
                fg.point_cb_value[i] = read_range(gb, 8, lo, hi)? as u8;
                fg.point_cb_scaling[i] = gb.get_bits(8) as u8;
            }
            fg.num_cr_points = read_range(gb, 4, 0, 10)? as u8;
            for i in 0..fg.num_cr_points as usize {
                let lo = if i != 0 {
                    fg.point_cr_value[i - 1] as u32 + 1
                } else {
                    0
                };
                let hi = 255 - (fg.num_cr_points as u32 - i as u32 - 1);
                fg.point_cr_value[i] = read_range(gb, 8, lo, hi)? as u8;
                fg.point_cr_scaling[i] = gb.get_bits(8) as u8;
            }
        }
        fg.grain_scaling_minus_8 = gb.get_bits(2) as u8;
        fg.ar_coeff_lag = gb.get_bits(2) as u8;
        let num_pos_luma = 2 * fg.ar_coeff_lag as usize * (fg.ar_coeff_lag as usize + 1);
        let num_pos_chroma;
        if fg.num_y_points != 0 {
            num_pos_chroma = num_pos_luma + 1;
            for i in 0..num_pos_luma {
                fg.ar_coeffs_y_plus_128[i] = gb.get_bits(8) as u8;
            }
        } else {
            num_pos_chroma = num_pos_luma;
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cb_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cb_plus_128[i] = gb.get_bits(8) as u8;
            }
        }
        if fg.chroma_scaling_from_luma != 0 || fg.num_cr_points != 0 {
            for i in 0..num_pos_chroma {
                fg.ar_coeffs_cr_plus_128[i] = gb.get_bits(8) as u8;
            }
        }
        fg.ar_coeff_shift_minus_6 = gb.get_bits(2) as u8;
        fg.grain_scale_shift = gb.get_bits(2) as u8;
        if fg.num_cb_points != 0 {
            fg.cb_mult = gb.get_bits(8) as u8;
            fg.cb_luma_mult = gb.get_bits(8) as u8;
            fg.cb_offset = gb.get_bits(9) as u16;
        }
        if fg.num_cr_points != 0 {
            fg.cr_mult = gb.get_bits(8) as u8;
            fg.cr_luma_mult = gb.get_bits(8) as u8;
            fg.cr_offset = gb.get_bits(9) as u16;
        }
        fg.overlap_flag = gb.get_bits1() as u8;
        fg.clip_to_restricted_range = gb.get_bits1() as u8;
        Ok(())
    }

    /// `uncompressed_header`.
    fn read_uncompressed_header(
        &mut self,
        gb: &mut GetBitContext,
        seq: &SequenceHeader,
        fh: &mut FrameHeader,
    ) -> Result<(), i32> {
        let id_len = seq.additional_frame_id_length_minus_1 as i32
            + seq.delta_frame_id_length_minus_2 as i32
            + 3;
        let all_frames = ((1u32 << AV1_NUM_REF_FRAMES) - 1) as u8;
        let frame_is_intra;
        let mut update_refs_only = false;

        if seq.reduced_still_picture_header != 0 {
            fh.show_existing_frame = 0;
            fh.frame_type = AV1_FRAME_KEY;
            fh.show_frame = 1;
            fh.showable_frame = 0;
            frame_is_intra = true;
        } else {
            fh.show_existing_frame = gb.get_bits1() as u8;
            if fh.show_existing_frame != 0 {
                fh.frame_to_show_map_idx = gb.get_bits(3) as u8;
                let rf = self.refs[fh.frame_to_show_map_idx as usize].clone();
                if !rf.valid {
                    return Err(AVERROR_INVALIDDATA);
                }
                if seq.decoder_model_info_present_flag != 0
                    && seq.timing_info.equal_picture_interval == 0
                {
                    let n = seq
                        .decoder_model_info
                        .frame_presentation_time_length_minus_1 as i32
                        + 1;
                    fh.frame_presentation_time = gb.get_bits(n);
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    fh.display_frame_id = gb.get_bits(id_len);
                }
                fh.frame_type = rf.frame_type;
                if fh.frame_type == AV1_FRAME_KEY {
                    fh.refresh_frame_flags = all_frames;
                    fh.current_frame_id = rf.frame_id;
                    self.upscaled_width = rf.upscaled_width;
                    self.frame_width = rf.frame_width;
                    self.frame_height = rf.frame_height;
                    self.render_width = rf.render_width;
                    self.render_height = rf.render_height;
                    self.bit_depth = rf.bit_depth;
                    self.order_hint = rf.order_hint;
                    self.loop_filter_ref_deltas = rf.loop_filter_ref_deltas;
                    self.loop_filter_mode_deltas = rf.loop_filter_mode_deltas;
                    self.feature_enabled = rf.feature_enabled;
                    self.feature_value = rf.feature_value;
                } else {
                    fh.refresh_frame_flags = 0;
                }
                fh.frame_width_minus_1 = rf.upscaled_width as u16 - 1;
                fh.frame_height_minus_1 = rf.frame_height as u16 - 1;
                fh.render_width_minus_1 = rf.render_width as u16 - 1;
                fh.render_height_minus_1 = rf.render_height as u16 - 1;
                update_refs_only = true;
                frame_is_intra = false;
                // C: `if (!update_refs_only) av_assert0(0);` - dead code,
                // update_refs_only was just set to 1.
            } else {
                fh.frame_type = gb.get_bits(2) as u8;
                frame_is_intra =
                    fh.frame_type == AV1_FRAME_INTRA_ONLY || fh.frame_type == AV1_FRAME_KEY;
                fh.show_frame = gb.get_bits1() as u8;
                if fh.show_frame != 0
                    && seq.decoder_model_info_present_flag != 0
                    && seq.timing_info.equal_picture_interval == 0
                {
                    let n = seq
                        .decoder_model_info
                        .frame_presentation_time_length_minus_1 as i32
                        + 1;
                    fh.frame_presentation_time = gb.get_bits(n);
                }
                if fh.show_frame != 0 {
                    fh.showable_frame = (fh.frame_type != AV1_FRAME_KEY) as u8;
                } else {
                    fh.showable_frame = gb.get_bits1() as u8;
                }
                if fh.frame_type == AV1_FRAME_SWITCH
                    || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0)
                {
                    fh.error_resilient_mode = 1;
                } else {
                    fh.error_resilient_mode = gb.get_bits1() as u8;
                }
            }
        }

        if update_refs_only {
            // show_existing_frame: only the reference update below applies.
            self.update_refs(seq, fh);
            return Ok(());
        }

        if fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0 {
            for i in 0..AV1_NUM_REF_FRAMES {
                self.refs[i].valid = false;
                self.refs[i].order_hint = 0;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                self.order_hints[i + AV1_REF_FRAME_LAST] = 0;
            }
        }

        fh.disable_cdf_update = gb.get_bits1() as u8;

        if seq.seq_force_screen_content_tools == AV1_SELECT_SCREEN_CONTENT_TOOLS {
            fh.allow_screen_content_tools = gb.get_bits1() as u8;
        } else {
            fh.allow_screen_content_tools = seq.seq_force_screen_content_tools;
        }
        if fh.allow_screen_content_tools != 0 {
            if seq.seq_force_integer_mv == AV1_SELECT_INTEGER_MV {
                fh.force_integer_mv = gb.get_bits1() as u8;
            } else {
                fh.force_integer_mv = seq.seq_force_integer_mv;
            }
        } else {
            fh.force_integer_mv = 0;
        }

        if seq.frame_id_numbers_present_flag != 0 {
            fh.current_frame_id = gb.get_bits(id_len);
            let diff_len = seq.delta_frame_id_length_minus_2 as i32 + 2;
            for i in 0..AV1_NUM_REF_FRAMES {
                if fh.current_frame_id > (1u32 << diff_len) {
                    if self.refs[i].frame_id > fh.current_frame_id
                        || self.refs[i].frame_id < (fh.current_frame_id - (1u32 << diff_len))
                    {
                        self.refs[i].valid = false;
                    }
                } else if self.refs[i].frame_id > fh.current_frame_id
                    && self.refs[i].frame_id
                        < ((1u32 << id_len) + fh.current_frame_id - (1u32 << diff_len))
                {
                    self.refs[i].valid = false;
                }
            }
        } else {
            fh.current_frame_id = 0;
        }

        if fh.frame_type == AV1_FRAME_SWITCH {
            fh.frame_size_override_flag = 1;
        } else if seq.reduced_still_picture_header != 0 {
            fh.frame_size_override_flag = 0;
        } else {
            fh.frame_size_override_flag = gb.get_bits1() as u8;
        }

        let order_hint_bits = seq.order_hint_bits();
        if order_hint_bits > 0 {
            fh.order_hint = gb.get_bits(order_hint_bits as i32) as u8;
        } else {
            fh.order_hint = 0;
        }
        self.order_hint = fh.order_hint;

        if frame_is_intra || fh.error_resilient_mode != 0 {
            fh.primary_ref_frame = AV1_PRIMARY_REF_NONE as u8;
        } else {
            fh.primary_ref_frame = gb.get_bits(3) as u8;
        }

        if seq.decoder_model_info_present_flag != 0 {
            fh.buffer_removal_time_present_flag = gb.get_bits1() as u8;
            if fh.buffer_removal_time_present_flag != 0 {
                for i in 0..=seq.operating_points_cnt_minus_1 as usize {
                    if seq.decoder_model_present_for_this_op[i] != 0 {
                        let op_pt_idc = seq.operating_point_idc[i] as u32;
                        let in_temporal_layer = (op_pt_idc >> self.temporal_id) & 1;
                        let in_spatial_layer = (op_pt_idc >> (self.spatial_id + 8)) & 1;
                        if seq.operating_point_idc[i] == 0
                            || (in_temporal_layer != 0 && in_spatial_layer != 0)
                        {
                            let n = seq.decoder_model_info.buffer_removal_time_length_minus_1
                                as i32
                                + 1;
                            fh.buffer_removal_time[i] = gb.get_bits(n);
                        }
                    }
                }
            }
        }

        if fh.frame_type == AV1_FRAME_SWITCH
            || (fh.frame_type == AV1_FRAME_KEY && fh.show_frame != 0)
        {
            fh.refresh_frame_flags = all_frames;
        } else {
            fh.refresh_frame_flags = gb.get_bits(8) as u8;
        }

        if !frame_is_intra || fh.refresh_frame_flags != all_frames {
            if seq.enable_order_hint != 0 {
                for i in 0..AV1_NUM_REF_FRAMES {
                    if fh.error_resilient_mode != 0 {
                        fh.ref_order_hint[i] = gb.get_bits(order_hint_bits as i32) as u8;
                    } else {
                        fh.ref_order_hint[i] = self.refs[i].order_hint;
                    }
                    if fh.ref_order_hint[i] != self.refs[i].order_hint {
                        self.refs[i].valid = false;
                    }
                }
            }
        }

        if fh.frame_type == AV1_FRAME_KEY || fh.frame_type == AV1_FRAME_INTRA_ONLY {
            self.frame_size(gb, seq, fh)?;
            self.render_size(gb, fh)?;
            if fh.allow_screen_content_tools != 0 && self.upscaled_width == self.frame_width {
                fh.allow_intrabc = gb.get_bits1() as u8;
            } else {
                fh.allow_intrabc = 0;
            }
        } else {
            if seq.enable_order_hint == 0 {
                fh.frame_refs_short_signaling = 0;
            } else {
                fh.frame_refs_short_signaling = gb.get_bits1() as u8;
                if fh.frame_refs_short_signaling != 0 {
                    fh.last_frame_idx = gb.get_bits(3) as u8;
                    fh.golden_frame_idx = gb.get_bits(3) as u8;
                    self.set_frame_refs(gb, seq, fh)?;
                }
            }
            for i in 0..AV1_REFS_PER_FRAME {
                if fh.frame_refs_short_signaling == 0 {
                    fh.ref_frame_idx[i] = gb.get_bits(3) as i8;
                }
                if seq.frame_id_numbers_present_flag != 0 {
                    fh.delta_frame_id_minus1[i] =
                        gb.get_bits(seq.delta_frame_id_length_minus_2 as i32 + 2);
                }
            }
            if fh.frame_size_override_flag != 0 && fh.error_resilient_mode == 0 {
                self.frame_size_with_refs(gb, seq, fh)?;
            } else {
                self.frame_size(gb, seq, fh)?;
                self.render_size(gb, fh)?;
            }
            if fh.force_integer_mv != 0 {
                fh.allow_high_precision_mv = 0;
            } else {
                fh.allow_high_precision_mv = gb.get_bits1() as u8;
            }
            Self::interpolation_filter(gb, fh);
            fh.is_motion_mode_switchable = gb.get_bits1() as u8;
            if fh.error_resilient_mode != 0 || seq.enable_ref_frame_mvs == 0 {
                fh.use_ref_frame_mvs = 0;
            } else {
                fh.use_ref_frame_mvs = gb.get_bits1() as u8;
            }
            for i in 0..AV1_REFS_PER_FRAME {
                let ref_frame = AV1_REF_FRAME_LAST + i;
                let hint = self.refs[fh.ref_frame_idx[i] as usize].order_hint;
                self.order_hints[ref_frame] = hint;
                if seq.enable_order_hint == 0 {
                    self.ref_frame_sign_bias[ref_frame] = 0;
                } else {
                    self.ref_frame_sign_bias[ref_frame] =
                        (get_relative_dist(seq, hint as u32, fh.order_hint as u32) > 0) as u8;
                }
            }
            fh.allow_intrabc = 0;
        }

        if seq.reduced_still_picture_header != 0 || fh.disable_cdf_update != 0 {
            fh.disable_frame_end_update_cdf = 1;
        } else {
            fh.disable_frame_end_update_cdf = gb.get_bits1() as u8;
        }

        self.tile_info(gb, seq, fh)?;
        self.quantization_params(gb, seq, fh)?;
        self.segmentation_params(gb, fh)?;
        Self::delta_q_params(gb, fh);
        Self::delta_lf_params(gb, fh);

        self.coded_lossless = true;
        for i in 0..AV1_MAX_SEGMENTS {
            let mut qindex = if fh.feature_enabled[i][AV1_SEG_LVL_ALT_Q] != 0 {
                fh.base_q_idx as i32 + fh.feature_value[i][AV1_SEG_LVL_ALT_Q] as i32
            } else {
                fh.base_q_idx as i32
            };
            qindex = clip_u32(qindex, 0, 255);
            if qindex != 0
                || fh.delta_q_y_dc != 0
                || fh.delta_q_u_ac != 0
                || fh.delta_q_u_dc != 0
                || fh.delta_q_v_ac != 0
                || fh.delta_q_v_dc != 0
            {
                self.coded_lossless = false;
            }
        }
        self.all_lossless = self.coded_lossless && self.frame_width == self.upscaled_width;

        self.loop_filter_params(gb, fh)?;
        self.cdef_params(gb, seq, fh)?;
        self.lr_params(gb, seq, fh)?;
        self.read_tx_mode(gb, fh)?;
        Self::frame_reference_mode(gb, fh);
        self.skip_mode_params(gb, seq, fh)?;

        if frame_is_intra || fh.error_resilient_mode != 0 || seq.enable_warped_motion == 0 {
            fh.allow_warped_motion = 0;
        } else {
            fh.allow_warped_motion = gb.get_bits1() as u8;
        }
        fh.reduced_tx_set = gb.get_bits1() as u8;
        self.global_motion_params(gb, fh)?;

        let mut fg = FilmGrainParams::default();
        self.film_grain_params(gb, seq, &mut fg, fh)?;
        fh.film_grain = fg;

        self.update_refs(seq, fh);
        Ok(())
    }

    /// The `update_refs` label at the end of `uncompressed_header`.
    fn update_refs(&mut self, seq: &SequenceHeader, fh: &FrameHeader) {
        for i in 0..AV1_NUM_REF_FRAMES {
            if fh.refresh_frame_flags & (1 << i) != 0 {
                let mut r = ReferenceFrameState {
                    valid: true,
                    frame_id: fh.current_frame_id,
                    upscaled_width: self.upscaled_width,
                    frame_width: self.frame_width,
                    frame_height: self.frame_height,
                    render_width: self.render_width,
                    render_height: self.render_height,
                    frame_type: fh.frame_type,
                    subsampling_x: seq.color_config.subsampling_x,
                    subsampling_y: seq.color_config.subsampling_y,
                    bit_depth: self.bit_depth,
                    order_hint: self.order_hint,
                    ..Default::default()
                };
                for j in 0..AV1_REFS_PER_FRAME {
                    r.saved_order_hints[j + AV1_REF_FRAME_LAST] =
                        self.order_hints[j + AV1_REF_FRAME_LAST];
                }
                if fh.show_existing_frame != 0 {
                    r.loop_filter_ref_deltas = self.loop_filter_ref_deltas;
                    r.loop_filter_mode_deltas = self.loop_filter_mode_deltas;
                    r.feature_enabled = self.feature_enabled;
                    r.feature_value = self.feature_value;
                } else {
                    r.loop_filter_ref_deltas = fh.loop_filter_ref_deltas;
                    r.loop_filter_mode_deltas = fh.loop_filter_mode_deltas;
                    r.feature_enabled = fh.feature_enabled;
                    r.feature_value = fh.feature_value;
                }
                self.refs[i] = r;
            }
        }
    }
}

// AV1 global motion constants (cbs_av1.h), used by global_motion_param.
const AV1_GM_ABS_ALPHA_BITS: u32 = 12;
const AV1_GM_ALPHA_PREC_BITS: u32 = 15;
const AV1_GM_ABS_TRANS_ONLY_BITS: u32 = 9;
const AV1_GM_TRANS_ONLY_PREC_BITS: u32 = 3;
const AV1_GM_ABS_TRANS_BITS: u32 = 12;
const AV1_GM_TRANS_PREC_BITS: u32 = 6;

// ===========================================================================
// libavcodec/cbs_av1.c: OBU header + fragment split (read side)
// ===========================================================================

/// `AV1RawOBUHeader` (cbs_av1.h).
#[derive(Clone, Copy, Debug, Default)]
struct ObuHeader {
    obu_type: u8,
    obu_extension_flag: u8,
    obu_has_size_field: u8,
    temporal_id: u8,
    spatial_id: u8,
}

/// One unit of a `CodedBitstreamFragment`: the raw OBU bytes plus the
/// offsets of its payload.
#[derive(Debug, Clone)]
struct Av1Unit {
    type_: u8,
    header: ObuHeader,
    /// Whole OBU (header + size field + payload).
    raw: Vec<u8>,
    /// Payload offset inside `raw`.
    payload_start: usize,
    /// Payload size (`obu_size`).
    payload_size: usize,
}

impl Av1Unit {
    fn payload(&self) -> &[u8] {
        &self.raw[self.payload_start..self.payload_start + self.payload_size]
    }
}

/// `cbs_av1_read_leb128` (8-byte maximum, value must fit 32 bits).
fn read_leb128_u64(gb: &mut GetBitContext) -> Result<u64, i32> {
    let mut value: u64 = 0;
    for i in 0..8 {
        if gb.bits_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let byte = gb.get_bits(8);
        value |= u64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    if value > u64::from(u32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(value)
}

/// `av_log2` for a u64 (floor log2, 0 for values < 2).
fn av_log2_u64(v: u64) -> u64 {
    if v < 2 {
        0
    } else {
        63 - u64::from(v.leading_zeros())
    }
}

/// `cbs_av1_write_leb128`.
fn write_leb128(pb: &mut PutBitContext, value: u64, fixed_length: usize) -> Result<(), i32> {
    let mut len = ((av_log2_u64(value) + 7) / 7) as usize;
    if fixed_length > 0 {
        if fixed_length < len {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        len = fixed_length;
    }
    for i in 0..len {
        let mut byte = ((value >> (7 * i)) & 0x7f) as u8;
        if i < len - 1 {
            byte |= 0x80;
        }
        pb.put_bits(8, u64::from(byte));
    }
    Ok(())
}

/// `cbs_av1_read_obu_header`.
fn read_obu_header(gb: &mut GetBitContext) -> Result<ObuHeader, i32> {
    let mut h = ObuHeader::default();
    if gb.get_bits1() != 0 {
        // obu_forbidden_bit must be 0
        return Err(AVERROR_INVALIDDATA);
    }
    h.obu_type = gb.get_bits(4) as u8;
    if h.obu_type > AV1_OBU_PADDING as u8 {
        return Err(AVERROR_INVALIDDATA);
    }
    h.obu_extension_flag = gb.get_bits1() as u8;
    h.obu_has_size_field = gb.get_bits1() as u8;
    if gb.get_bits1() != 0 {
        // obu_reserved_1bit must be 0
        return Err(AVERROR_INVALIDDATA);
    }
    if h.obu_extension_flag != 0 {
        h.temporal_id = gb.get_bits(3) as u8;
        h.spatial_id = gb.get_bits(2) as u8;
        if gb.get_bits(3) != 0 {
            // extension_header_reserved_3bits must be 0
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(h)
}

/// `cbs_av1_write_obu_header`.
fn write_obu_header(pb: &mut PutBitContext, h: &ObuHeader) -> Result<(), i32> {
    if h.obu_type > AV1_OBU_PADDING as u8 {
        return Err(AVERROR_INVALIDDATA);
    }
    pb.put_bits(1, 0); // obu_forbidden_bit
    pb.put_bits(4, u64::from(h.obu_type));
    pb.put_bits(1, u64::from(h.obu_extension_flag));
    pb.put_bits(1, u64::from(h.obu_has_size_field));
    pb.put_bits(1, 0); // obu_reserved_1bit
    if h.obu_extension_flag != 0 {
        pb.put_bits(3, u64::from(h.temporal_id));
        pb.put_bits(2, u64::from(h.spatial_id));
        pb.put_bits(3, 0); // extension_header_reserved_3bits
    } else if h.temporal_id != 0 || h.spatial_id != 0 {
        // infer(temporal_id, 0) / infer(spatial_id, 0) mismatch
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// `cbs_av1_split_fragment`: splits a fragment (packet or extradata) into
/// OBUs.  `header` is set for extradata (allows an AV1CodecConfigurationRecord).
fn split_fragment(data: &[u8], header: bool) -> Result<Vec<Av1Unit>, i32> {
    let mut data = data;
    if header && !data.is_empty() && data[0] & 0x80 != 0 {
        // MP4/Matroska AV1CodecConfigurationRecord
        let config_record_version = data[0] & 0x7f;
        if config_record_version != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() <= 4 {
            if data.len() < 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            return Ok(Vec::new());
        }
        data = &data[4..];
    }

    let mut units = Vec::new();
    let mut size = data.len();
    while size > 0 {
        let mut gb = GetBitContext::init_get_bits(data);
        let oh = read_obu_header(&mut gb)?;
        let obu_size = if oh.obu_has_size_field != 0 {
            if gb.bits_left() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            read_leb128_u64(&mut gb)?
        } else {
            size as u64 - 1 - u64::from(oh.obu_extension_flag)
        };
        let pos = gb.get_bits_count();
        debug_assert!(pos % 8 == 0 && pos as usize / 8 <= size);
        let obu_length = (pos as usize / 8)
            .checked_add(obu_size as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        if size < obu_length {
            return Err(AVERROR_INVALIDDATA);
        }
        if units.len() >= MAX_FRAGMENT_OBUS {
            return Err(AVERROR_INVALIDDATA);
        }
        units.push(Av1Unit {
            type_: oh.obu_type,
            header: oh,
            raw: data[..obu_length].to_vec(),
            payload_start: pos as usize / 8,
            payload_size: obu_size as usize,
        });
        data = &data[obu_length..];
        size -= obu_length;
    }
    Ok(units)
}

// ===========================================================================
// libavcodec/cbs_av1.c: read_unit / write_obu
// ===========================================================================

/// `AV1RawTileGroup` fields used by the read path.
#[derive(Debug, Clone, Copy, Default)]
struct TileGroup {
    tile_start_and_end_present_flag: u8,
    tg_start: u32,
    tg_end: u32,
}

/// One `CodedBitstreamContext` for AV1: the syntax-template context plus the
/// sequence header and the stored frame header (for redundant headers).
#[derive(Default)]
struct Av1Cbs {
    cbs: CbsAv1Context,
    seq: SequenceHeader,
    have_seq: bool,
    /// Bits of the last uncompressed frame header (`priv->frame_header`,
    /// `priv->frame_header_size`).
    stored_header: Vec<u8>,
    stored_header_bits: usize,
    /// Last parsed frame header (the C stores a pointer to the unit content).
    frame: FrameHeader,
    /// Last parsed tile group header.
    last_tile_group: TileGroup,
}

/// Read `n` bits (MSB first) at bit offset `pos` of `data`.
fn bits_at(data: &[u8], pos: usize, n: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..n {
        let bit = pos + i;
        let byte = data.get(bit >> 3).copied().unwrap_or(0);
        v = (v << 1) | u32::from((byte >> (7 - (bit & 7))) & 1);
    }
    v
}

impl Av1Cbs {
    /// `sequence_header_obu` on the read side, keeping the sequence header.
    fn read_sequence_header(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let mut seq = SequenceHeader::default();
        self.cbs.read_sequence_header(gb, &mut seq)?;
        self.seq = seq;
        self.have_seq = true;
        Ok(())
    }

    /// `cbs_av1_get_payload_bytes_left`: size of the payload up to the last
    /// nonzero byte (trailing bits/zeroes excluded), on a copy of the reader.
    fn payload_bytes_left(gb: &GetBitContext<'_>) -> usize {
        let mut tmp = gb.clone_ctx();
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

    /// `read_trailing_bits`: exactly one 1 bit followed by zeros.
    fn read_trailing_bits(gb: &mut GetBitContext<'_>, nb_bits: i64) -> Result<(), i32> {
        debug_assert!(nb_bits > 0);
        if gb.get_bits1() != 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut nb = nb_bits - 1;
        while nb > 0 {
            if gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            nb -= 1;
        }
        Ok(())
    }

    /// `byte_alignment()` read side.
    fn read_byte_alignment(gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        while gb.get_bits_count() % 8 != 0 {
            if gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    /// `frame_header_obu` (the wrapper around `uncompressed_header`).
    fn read_frame_header_obu(
        &mut self,
        gb: &mut GetBitContext<'_>,
        redundant: bool,
    ) -> Result<(), i32> {
        if self.cbs.seen_frame_header {
            if !redundant {
                // "Invalid repeated frame header OBU."
                return Err(AVERROR_INVALIDDATA);
            }
            // Compare the redundant header with the stored one.
            let mut i = 0usize;
            while i < self.stored_header_bits {
                let b = (self.stored_header_bits - i).min(8);
                let val = gb.get_bits(b as i32);
                if val != bits_at(&self.stored_header, i, b) {
                    return Err(AVERROR_INVALIDDATA);
                }
                i += 8;
            }
        } else {
            // A redundant frame header read as a normal one is accepted.
            let start_pos = gb.get_bits_count();
            let mut fh = FrameHeader::default();
            self.cbs.read_uncompressed_header(gb, &self.seq, &mut fh)?;
            self.cbs.tile_num = 0;
            if fh.show_existing_frame != 0 {
                self.cbs.seen_frame_header = false;
            } else {
                self.cbs.seen_frame_header = true;
                let end_pos = gb.get_bits_count();
                self.stored_header_bits = (end_pos - start_pos).max(0) as usize;
                let bytes = self.stored_header_bits.div_ceil(8);
                self.stored_header.clear();
                for i in 0..self.stored_header_bits {
                    let bit = bits_at(gb.buffer(), start_pos as usize + i, 1) as u8;
                    if i % 8 == 0 {
                        self.stored_header.push(0);
                    }
                    let last = self.stored_header.last_mut().unwrap();
                    *last |= bit << (7 - (i % 8));
                }
                debug_assert_eq!(self.stored_header.len(), bytes);
            }
            self.frame = fh;
        }
        Ok(())
    }

    /// `tile_group_obu` read side.
    fn read_tile_group(&mut self, gb: &mut GetBitContext<'_>) -> Result<TileGroup, i32> {
        let mut tg = TileGroup::default();
        let num_tiles = i32::from(self.cbs.tile_cols) * i32::from(self.cbs.tile_rows);
        if num_tiles > 1 {
            tg.tile_start_and_end_present_flag = gb.get_bits1() as u8;
        }
        if num_tiles == 1 || tg.tile_start_and_end_present_flag == 0 {
            tg.tg_start = 0;
            tg.tg_end = (num_tiles - 1) as u32;
        } else {
            let tile_bits = tile_log2(1, i32::from(self.cbs.tile_cols))
                + tile_log2(1, i32::from(self.cbs.tile_rows));
            tg.tg_start = read_range(
                gb,
                tile_bits,
                self.cbs.tile_num as u32,
                (num_tiles - 1) as u32,
            )?;
            tg.tg_end = read_range(gb, tile_bits, tg.tg_start, (num_tiles - 1) as u32)?;
        }
        self.cbs.tile_num = tg.tg_end as u16 + 1;
        Self::read_byte_alignment(gb)?;

        self.last_tile_group = tg;

        // Reset header for next frame.
        if tg.tg_end as i32 == num_tiles - 1 {
            self.cbs.seen_frame_header = false;
        }
        Ok(tg)
    }

    /// `metadata_obu` read side (bit-exact consumption; the values are not
    /// kept because metadata OBUs are carried through raw).
    fn read_metadata(&mut self, gb: &mut GetBitContext<'_>) -> Result<(), i32> {
        let metadata_type = read_leb128_u64(gb)? as u32;
        match metadata_type {
            1 => {
                // HDR CLL
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 16)?;
            }
            2 => {
                // HDR MDCV
                for _ in 0..3 {
                    read_unsigned(gb, 16)?;
                    read_unsigned(gb, 16)?;
                }
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 16)?;
                read_unsigned(gb, 32)?;
                read_unsigned(gb, 32)?;
            }
            3 => {
                // Scalability
                let scalability_mode_idc = read_unsigned(gb, 8)?;
                if scalability_mode_idc == AV1_SCALABILITY_SS as u32 {
                    // AV1_SCALABILITY_SS: scalability_structure()
                    if !self.have_seq {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let spatial_layers_cnt_minus_1 = read_unsigned(gb, 2)?;
                    let dims_present = gb.get_bits1();
                    let desc_present = gb.get_bits1();
                    let tg_present = gb.get_bits1();
                    read_range(gb, 3, 0, 0)?; // reserved
                    if dims_present != 0 {
                        for _ in 0..=spatial_layers_cnt_minus_1 {
                            read_range(
                                gb,
                                16,
                                0,
                                u32::from(self.seq.max_frame_width_minus_1) + 1,
                            )?;
                            read_range(
                                gb,
                                16,
                                0,
                                u32::from(self.seq.max_frame_height_minus_1) + 1,
                            )?;
                        }
                    }
                    if desc_present != 0 {
                        for _ in 0..=spatial_layers_cnt_minus_1 {
                            read_unsigned(gb, 8)?;
                        }
                    }
                    if tg_present != 0 {
                        let temporal_group_size = read_unsigned(gb, 8)?;
                        for _ in 0..temporal_group_size {
                            read_unsigned(gb, 3)?;
                            gb.get_bits1();
                            gb.get_bits1();
                            let ref_cnt = read_unsigned(gb, 3)?;
                            for _ in 0..ref_cnt {
                                read_unsigned(gb, 8)?;
                            }
                        }
                    }
                }
            }
            4 => {
                // ITU-T T.35
                let country_code = read_unsigned(gb, 8)?;
                if country_code == 0xff {
                    read_unsigned(gb, 8)?;
                }
                let payload_size = Self::payload_bytes_left(gb);
                for _ in 0..payload_size {
                    read_range(gb, 8, 0, 0xff)?;
                }
            }
            5 => {
                // Timecode
                read_unsigned(gb, 5)?;
                let full_timestamp_flag = gb.get_bits1();
                gb.get_bits1();
                gb.get_bits1();
                read_unsigned(gb, 9)?;
                if full_timestamp_flag != 0 {
                    read_range(gb, 6, 0, 59)?;
                    read_range(gb, 6, 0, 59)?;
                    read_range(gb, 5, 0, 23)?;
                } else {
                    let seconds_flag = gb.get_bits1();
                    if seconds_flag != 0 {
                        read_range(gb, 6, 0, 59)?;
                        let minutes_flag = gb.get_bits1();
                        if minutes_flag != 0 {
                            read_range(gb, 6, 0, 59)?;
                            let hours_flag = gb.get_bits1();
                            if hours_flag != 0 {
                                read_range(gb, 5, 0, 23)?;
                            }
                        }
                    }
                }
                let time_offset_length = read_unsigned(gb, 5)?;
                if time_offset_length > 0 {
                    read_unsigned(gb, time_offset_length as i32)?;
                }
            }
            _ => {
                let payload_size = Self::payload_bytes_left(gb);
                for _ in 0..payload_size {
                    read_unsigned(gb, 8)?;
                }
            }
        }
        Ok(())
    }

    /// `cbs_av1_ref_tile_data`: the tile data must start before the end of
    /// the unit (the callers guarantee byte alignment).  This is the C
    /// `pos >= 8 * unit->data_size` check.
    fn ref_tile_data(gb: &GetBitContext<'_>, unit: &Av1Unit) -> Result<(), i32> {
        let pos = gb.get_bits_count();
        if pos >= 8 * unit.raw.len() as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        debug_assert_eq!(pos % 8, 0);
        Ok(())
    }

    /// `cbs_av1_read_unit`: parse one OBU, updating the CBS state.  This is
    /// the same sequence of operations as the C read_unit (including the
    /// trailing-bits check); unit content is not stored.
    fn read_unit(&mut self, unit: &Av1Unit) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(&unit.raw);
        let oh = read_obu_header(&mut gb)?;
        let obu_size = if oh.obu_has_size_field != 0 {
            read_leb128_u64(&mut gb)?
        } else {
            if unit.raw.len() < 1 + usize::from(oh.obu_extension_flag) {
                return Err(AVERROR_INVALIDDATA);
            }
            (unit.raw.len() - 1 - usize::from(oh.obu_extension_flag)) as u64
        };
        let start_pos = gb.get_bits_count();

        match oh.obu_type as i32 {
            AV1_OBU_SEQUENCE_HEADER => {
                self.read_sequence_header(&mut gb)?;
            }
            AV1_OBU_TEMPORAL_DELIMITER => {
                self.cbs.seen_frame_header = false;
            }
            AV1_OBU_FRAME_HEADER | AV1_OBU_REDUNDANT_FRAME_HEADER => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_frame_header_obu(
                    &mut gb,
                    oh.obu_type as i32 == AV1_OBU_REDUNDANT_FRAME_HEADER,
                )?;
            }
            AV1_OBU_FRAME => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.read_frame_header_obu(&mut gb, false)?;
                Self::read_byte_alignment(&mut gb)?;
                if !self.cbs.seen_frame_header {
                    return Err(AVERROR_INVALIDDATA);
                }
                Self::ref_tile_data(&gb, unit)?;
                self.read_tile_group(&mut gb)?;
                Self::ref_tile_data(&gb, unit)?;
            }
            AV1_OBU_TILE_GROUP => {
                if !self.have_seq {
                    return Err(AVERROR_INVALIDDATA);
                }
                if !self.cbs.seen_frame_header {
                    return Err(AVERROR_INVALIDDATA);
                }
                Self::ref_tile_data(&gb, unit)?;
                self.read_tile_group(&mut gb)?;
                Self::ref_tile_data(&gb, unit)?;
            }
            AV1_OBU_METADATA => {
                self.read_metadata(&mut gb)?;
            }
            AV1_OBU_PADDING => {
                let payload_size = Self::payload_bytes_left(&gb);
                for _ in 0..payload_size {
                    read_range(&mut gb, 8, 0, 0xff)?;
                }
            }
            _ => {
                // tile_list_obu (CBS_AV1_OBU_TILE_LIST is enabled upstream).
                if oh.obu_type as i32 == AV1_OBU_TILE_LIST {
                    read_unsigned(&mut gb, 8)?; // output_frame_width_in_tiles_minus_1
                    read_unsigned(&mut gb, 8)?; // output_frame_height_in_tiles_minus_1
                    read_unsigned(&mut gb, 16)?; // tile_count_minus_1
                } else {
                    return Err(averror(38)); // AVERROR(ENOSYS)
                }
            }
        }

        let end_pos = gb.get_bits_count();
        debug_assert!(end_pos <= unit.raw.len() as i32 * 8);

        if obu_size > 0
            && oh.obu_type as i32 != AV1_OBU_TILE_GROUP
            && oh.obu_type as i32 != AV1_OBU_TILE_LIST
            && oh.obu_type as i32 != AV1_OBU_FRAME
        {
            let nb_bits = obu_size as i64 * 8 + i64::from(start_pos) - i64::from(end_pos);
            if nb_bits <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            Self::read_trailing_bits(&mut gb, nb_bits)?;
        }

        Ok(())
    }
}

/// `cbs_av1_write_obu` in raw-payload form: the OBU header is re-emitted
/// (always with a size field, like C) followed by the payload.
fn write_unit(unit: &Av1Unit) -> Result<Vec<u8>, i32> {
    let payload = unit.payload();
    let mut pb = PutBitContext::new();
    let mut oh = unit.header;
    oh.obu_has_size_field = 1;
    write_obu_header(&mut pb, &oh)?;
    write_leb128(&mut pb, payload.len() as u64, 0)?;
    pb.flush_put_bits();
    let mut out = pb.output().to_vec();
    out.extend_from_slice(payload);
    Ok(out)
}

/// `ff_cbs_write_packet` in raw-payload form: every OBU of the temporal
/// unit is re-emitted with its header (size field forced) and its payload.
fn write_units(units: &[Av1Unit]) -> Result<Vec<u8>, i32> {
    let mut data = Vec::new();
    for unit in units {
        data.extend_from_slice(&write_unit(unit)?);
    }
    Ok(data)
}

// ===========================================================================
// libavcodec/bsf.c + libavcodec/bsf/av1_frame_merge.c
// ===========================================================================

/// `av_packet_copy_props` + a new payload: build an output packet with new
/// data bytes and all properties of `src` (C's `ff_cbs_write_packet` only
/// replaces `buf`/`data`/`size`, keeping every other field).
fn packet_with_data(src: &AVPacket, data: Vec<u8>) -> AVPacket {
    let mut pkt = AVPacket::new(&data);
    pkt.pts = src.pts;
    pkt.dts = src.dts;
    pkt.pos = src.pos;
    pkt.duration = src.duration;
    pkt.flags = src.flags;
    pkt.stream_index = src.stream_index;
    pkt.time_base = src.time_base;
    pkt.side_data = src.side_data.clone();
    pkt
}

/// `AVBSFContext` + `av1_frame_merge` private state (`bsf.c` +
/// `bsf/av1_frame_merge.c`).
struct Av1Bsf {
    /// `AVBSFContext.par_in` (only `codec_id` is read by `av_bsf_init`).
    par_in: AVCodecParameters,
    /// `FFBSFContext.buffer_pkt`: the input packet buffered by
    /// `av_bsf_send_packet` (None = empty packet).
    buffer_pkt: Option<AVPacket>,
    /// `FFBSFContext.eof`.
    eof: bool,
    /// `AV1FMergeContext.pkt`: property source + output scratch.
    prop_pkt: Option<AVPacket>,
    /// `AV1FMergeContext.frag[2]`.
    frag: [Vec<Av1Unit>; 2],
    /// `AV1FMergeContext.idx`.
    idx: usize,
    /// `AV1FMergeContext.input` CBS context.
    input: Av1Cbs,
}

impl Av1Bsf {
    fn new() -> Self {
        Self {
            par_in: AVCodecParameters::default(),
            buffer_pkt: None,
            eof: false,
            prop_pkt: None,
            frag: [Vec::new(), Vec::new()],
            idx: 0,
            input: Av1Cbs::default(),
        }
    }

    /// `av_bsf_init`: the generic codec_ids check (`av1_frame_merge` only
    /// accepts `AV_CODEC_ID_AV1`); the filter's own init only allocates
    /// packets and CBS contexts (no failure modes besides ENOMEM).
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_AV1 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        self.par_in = par.clone_params();
        Ok(())
    }

    /// `av_bsf_send_packet`.
    fn send_packet(&mut self, pkt: &mut AVPacket) -> Result<(), i32> {
        if pkt.data().is_empty() {
            // AVPACKET_IS_EMPTY(pkt): av_packet_unref(pkt); bsfi->eof = 1.
            *pkt = AVPacket::new(&[]);
            self.eof = true;
            return Ok(());
        }
        if self.eof {
            // "A non-NULL packet sent after an EOF."
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        if self.buffer_pkt.is_some() {
            return Err(AVERROR_EAGAIN);
        }
        // av_packet_make_refcounted() is a no-op: AVPacket is always
        // refcounted here.
        self.buffer_pkt = Some(std::mem::replace(pkt, AVPacket::new(&[])));
        Ok(())
    }

    /// `av_bsf_receive_packet` (= the filter callback).
    fn receive_packet(&mut self, out: &mut AVPacket) -> Result<(), i32> {
        self.filter(out)
    }

    /// `av_bsf_flush`.
    fn flush(&mut self) {
        self.eof = false;
        self.buffer_pkt = None;
        self.flush_filter();
    }

    /// `av1_frame_merge_flush` (also the filter's internal error flush).
    fn flush_filter(&mut self) {
        self.frag[0].clear();
        self.frag[1].clear();
        self.prop_pkt = None;
    }

    /// `if (!buffer_pkt->data || (in->pts != NOPTS && buffer_pkt->pts ==
    /// NOPTS))` buffer the packet, else drop it.
    fn buffer_or_drop(&mut self, in_pkt: &AVPacket) {
        let empty = self
            .prop_pkt
            .as_ref()
            .is_none_or(|p| p.data().is_empty());
        let prop_pts = self.prop_pkt.as_ref().map_or(AV_NOPTS_VALUE, |p| p.pts);
        if empty || (in_pkt.pts != AV_NOPTS_VALUE && prop_pts == AV_NOPTS_VALUE) {
            self.prop_pkt = Some(in_pkt.clone());
        }
    }

    /// The `eof:` label: write the accumulated temporal unit and swap
    /// fragments.
    fn write_tu(&mut self, out: &mut AVPacket, in_pkt: Option<&AVPacket>) -> Result<(), i32> {
        // err = ff_cbs_write_packet(ctx->output, buffer_pkt, tu);
        let units = std::mem::take(&mut self.frag[self.idx ^ 1]);
        let data = match write_units(&units) {
            Ok(d) => d,
            Err(e) => {
                self.flush_filter();
                return Err(e);
            }
        };
        // av_packet_move_ref(out, buffer_pkt): out takes the new payload and
        // the property source's properties.
        let prop = self.prop_pkt.take().unwrap_or_else(|| AVPacket::new(&[]));
        *out = packet_with_data(&prop, data);
        // ctx->idx = !ctx->idx
        self.idx ^= 1;
        // !buffer_pkt->data: buffer_pkt = in.
        self.prop_pkt = in_pkt.cloned();
        // ff_cbs_fragment_reset(&ctx->frag[ctx->idx])
        self.frag[self.idx].clear();
        Ok(())
    }

    /// `av1_frame_merge_filter`.
    fn filter(&mut self, out: &mut AVPacket) -> Result<(), i32> {
        let tu_idx = self.idx ^ 1;

        // err = ff_bsf_get_packet_ref(bsf, in);
        let in_pkt = match self.buffer_pkt.take() {
            Some(p) => p,
            None => {
                if self.eof {
                    // if (err == AVERROR_EOF && tu->nb_units > 0) goto eof;
                    if !self.frag[tu_idx].is_empty() {
                        return self.write_tu(out, None);
                    }
                    return Err(AVERROR_EOF);
                }
                return Err(AVERROR_EAGAIN);
            }
        };

        // err = ff_cbs_read_packet(ctx->input, frag, in);
        let units = match split_fragment(in_pkt.data(), false) {
            Ok(u) => u,
            Err(e) => {
                self.flush_filter();
                return Err(e);
            }
        };
        for unit in &units {
            if let Err(e) = self.input.read_unit(unit) {
                self.flush_filter();
                return Err(e);
            }
        }
        self.frag[self.idx] = units;

        if self.frag[self.idx].is_empty() {
            self.flush_filter();
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frag[self.idx].len() > MAX_TU_OBUS {
            self.flush_filter();
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frag[tu_idx].is_empty()
            && self.frag[self.idx][0].type_ != AV1_OBU_TEMPORAL_DELIMITER as u8
        {
            self.flush_filter();
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 1..self.frag[self.idx].len() {
            if self.frag[self.idx][i].type_ == AV1_OBU_TEMPORAL_DELIMITER as u8 {
                self.flush_filter();
                return Err(AVERROR_INVALIDDATA);
            }
        }

        if !self.frag[tu_idx].is_empty()
            && self.frag[self.idx][0].type_ == AV1_OBU_TEMPORAL_DELIMITER as u8
        {
            // goto eof
            return self.write_tu(out, Some(&in_pkt));
        }

        if self.frag[tu_idx].len() + self.frag[self.idx].len() > MAX_TU_OBUS {
            self.flush_filter();
            return Err(AVERROR_INVALIDDATA);
        }
        let units = std::mem::take(&mut self.frag[self.idx]);
        self.frag[tu_idx].extend(units);

        // Buffer packets with timestamps (there should be at most one per
        // TU) or any packet if buffer_pkt is empty.
        self.buffer_or_drop(&in_pkt);
        // ff_cbs_fragment_reset(&ctx->frag[ctx->idx])
        self.frag[self.idx].clear();

        Err(AVERROR_EAGAIN)
    }
}

// ===========================================================================
// libavformat/av1dec.c
// ===========================================================================

/// `AV1DemuxContext` (libavformat/av1dec.c).  `eof` / `error` model the C
/// `AVIOContext`'s sticky flags (see the module docs).
struct Av1DemuxContext {
    bsf: Av1Bsf,
    temporal_unit_size: u32,
    frame_unit_size: u32,
    pos: i64,
    eof: bool,
    error: i32,
}

impl Default for Av1DemuxContext {
    fn default() -> Self {
        Self {
            bsf: Av1Bsf::new(),
            temporal_unit_size: 0,
            frame_unit_size: 0,
            pos: 0,
            eof: false,
            error: 0,
        }
    }
}

/// `get_score` (libavformat/av1dec.c): returns < 0 if we need more data.
fn get_score(type_: i32, seq: &mut i32) -> i32 {
    match type_ {
        AV1_OBU_SEQUENCE_HEADER => {
            *seq = 1;
            -1
        }
        AV1_OBU_FRAME | AV1_OBU_FRAME_HEADER => {
            if *seq != 0 {
                AVPROBE_SCORE_EXTENSION + 1
            } else {
                0
            }
        }
        AV1_OBU_METADATA | AV1_OBU_PADDING => -1,
        _ => 0,
    }
}

/// `av1_read_header` (libavformat/av1dec.c).
fn av1_read_header(
    c: &mut Av1DemuxContext,
    framerate: AVRational,
    ctx: &mut AVFormatContext,
) -> Result<(), i32> {
    // av_bsf_get_by_name("av1_frame_merge") always succeeds: the filter is
    // built into this module (the AVERROR_BUG path is unreachable).
    let st = ctx.new_stream();
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = AV_CODEC_ID_AV1;
    // sti->need_parsing = AVSTREAM_PARSE_HEADERS is not modelled (see docs).
    st.avg_frame_rate = framerate;
    // taken from rawvideo demuxers
    avpriv_set_pts_info(st, 64, 1, 1_200_000);

    // av_bsf_alloc + avcodec_parameters_copy + av_bsf_init.
    c.bsf = Av1Bsf::new();
    c.bsf.init(&st.codecpar)?;
    Ok(())
}

/// `av1_read_close`: the BSF is dropped with the demuxer (Rust ownership
/// replaces `av_bsf_free`).

/// `avio_feof()`: the sticky `eof_reached` flag.  C's avio_feof clears it
/// and retries fill_buffer once; the local `AvioRead` has no fill_buffer
/// retry and the flag never recovers for the demuxer's IO.
fn avio_feof_e(eof: &bool) -> bool {
    *eof
}

/// `avio_r8()`: one byte, 0 at EOF/error (sets the sticky flags).
fn avio_r8_e(io: &mut dyn AvioRead, eof: &mut bool, error: &mut i32) -> u32 {
    if *eof {
        return 0;
    }
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        // Ok(0) is EOF; Ok(>1) is impossible for a 1-byte buffer.
        Ok(_) => {
            *eof = true;
            0
        }
        Err(e) => {
            *eof = true;
            *error = e;
            0
        }
    }
}

/// `avio_seek()`: on success clears the sticky flags (aviobuf.c).
fn avio_seek_e(
    io: &mut dyn AvioRead,
    eof: &mut bool,
    error: &mut i32,
    offset: i64,
    whence: i32,
) -> i64 {
    match io.avio_seek(offset, whence) {
        Ok(p) => {
            *eof = false;
            *error = 0;
            p
        }
        Err(e) => i64::from(e),
    }
}

/// `leb` (libavformat/av1dec.c) over a probe `AVIOContext`.
fn leb_avio(pb: &mut AVIOContext<()>, len: &mut u32, eof: bool) -> i32 {
    let mut more;
    let mut i = 0;
    *len = 0;
    loop {
        let byte = pb.avio_r8();
        if pb.error != 0 {
            return pb.error;
        }
        if pb.eof_reached {
            return if eof && i == 0 {
                AVERROR_EOF
            } else {
                AVERROR_INVALIDDATA
            };
        }
        more = byte & 0x80;
        let bits = byte & 0x7f;
        if i <= 3 || (i == 4 && bits < (1 << 4)) {
            *len |= (bits as u32) << (i * 7);
        } else if bits != 0 {
            return AVERROR_INVALIDDATA;
        }
        i += 1;
        if i == 8 && more != 0 {
            return AVERROR_INVALIDDATA;
        }
        if more == 0 {
            break;
        }
    }
    i
}

/// `leb` (libavformat/av1dec.c) over the demuxer's `AvioRead` view.
fn leb(
    io: &mut dyn AvioRead,
    eof: &mut bool,
    error: &mut i32,
    len: &mut u32,
    eof_flag: bool,
) -> i32 {
    let mut more;
    let mut i = 0;
    *len = 0;
    loop {
        let byte = avio_r8_e(io, eof, error);
        if *error != 0 {
            return *error;
        }
        if *eof {
            return if eof_flag && i == 0 {
                AVERROR_EOF
            } else {
                AVERROR_INVALIDDATA
            };
        }
        more = byte & 0x80;
        let bits = byte & 0x7f;
        if i <= 3 || (i == 4 && bits < (1 << 4)) {
            *len |= (bits as u32) << (i * 7);
        } else if bits != 0 {
            return AVERROR_INVALIDDATA;
        }
        i += 1;
        if i == 8 && more != 0 {
            return AVERROR_INVALIDDATA;
        }
        if more == 0 {
            break;
        }
    }
    i
}

/// `read_obu` (libavformat/av1dec.c): `parse_obu_header` wrapper.
fn read_obu(buf: &[u8], size: i32, obu_size: &mut i64, type_: &mut i32) -> i32 {
    match parse_obu_header(buf, size) {
        Ok(h) => {
            *obu_size = h.obu_size;
            *type_ = h.type_;
            0
        }
        Err(e) => e,
    }
}

/// `annexb_probe` (libavformat/av1dec.c).
pub fn annexb_probe(data: &[u8]) -> i32 {
    let mut pb = AVIOContext::ffio_init_read_context(data.to_vec(), data.len() as i32);
    let mut obu_size: i64 = 0;
    let mut temporal_unit_size: u32 = 0;
    let mut frame_unit_size: u32 = 0;
    let mut obu_unit_size: u32 = 0;
    let mut seq = 0i32;
    let mut cnt = 0i32;

    let mut ret = leb_avio(&mut pb, &mut temporal_unit_size, true);
    if ret < 0 {
        return 0;
    }
    cnt += ret;
    ret = leb_avio(&mut pb, &mut frame_unit_size, false);
    if ret < 0
        || (i64::from(frame_unit_size) + i64::from(ret)) > i64::from(temporal_unit_size)
    {
        return 0;
    }
    cnt += ret;
    ret = leb_avio(&mut pb, &mut obu_unit_size, false);
    if ret < 0 || (i64::from(obu_unit_size) + i64::from(ret)) >= i64::from(frame_unit_size) {
        return 0;
    }
    cnt += ret;

    frame_unit_size = frame_unit_size.wrapping_sub(obu_unit_size.wrapping_add(ret as u32));

    pb.avio_skip(i64::from(obu_unit_size));
    if pb.eof_reached || pb.error != 0 {
        return 0;
    }

    // Check that the first OBU is a Temporal Delimiter.
    let mut type_ = 0i32;
    let start = cnt as usize;
    if start > data.len() {
        return 0;
    }
    let buf = &data[start..];
    let len = (buf.len() as i32).min(obu_unit_size as i32);
    ret = read_obu(buf, len, &mut obu_size, &mut type_);
    if ret < 0 || type_ != AV1_OBU_TEMPORAL_DELIMITER || obu_size > 0 {
        return 0;
    }
    cnt += obu_unit_size as i32;

    loop {
        ret = leb_avio(&mut pb, &mut obu_unit_size, false);
        if ret < 0
            || (i64::from(obu_unit_size) + i64::from(ret)) > i64::from(frame_unit_size)
        {
            return 0;
        }
        cnt += ret;

        pb.avio_skip(i64::from(obu_unit_size));
        if pb.eof_reached || pb.error != 0 {
            return 0;
        }

        let start = cnt as usize;
        if start > data.len() {
            return 0;
        }
        let buf = &data[start..];
        let len = (buf.len() as i32).min(obu_unit_size as i32);
        ret = read_obu(buf, len, &mut obu_size, &mut type_);
        if ret < 0 {
            return 0;
        }
        cnt += obu_unit_size as i32;

        ret = get_score(type_, &mut seq);
        if ret >= 0 {
            return ret;
        }

        frame_unit_size = frame_unit_size.wrapping_sub(obu_unit_size.wrapping_add(ret as u32));
        if frame_unit_size == 0 {
            break;
        }
    }

    0
}

/// The `end:` block reached at EOF: flush the BSF with an empty packet.
/// `av_bsf_receive_packet` cannot return `AVERROR(EAGAIN)` here (the empty
/// send packet set the EOF flag), so the EAGAIN retry is not modelled.
fn flush_bsf(c: &mut Av1DemuxContext, pos: i64) -> Result<AVPacket, i32> {
    let mut pkt = AVPacket::new(&[]);
    c.bsf.send_packet(&mut pkt)?;
    c.bsf.receive_packet(&mut pkt)?;
    pkt.pos = pos;
    Ok(pkt)
}

/// `annexb_read_packet` (libavformat/av1dec.c).
fn annexb_read_packet(c: &mut Av1DemuxContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
    // s->io_repositioned is always false (see module docs).
    let pos = c.pos;
    let mut pkt = AVPacket::new(&[]);

    'retry: loop {
        if avio_feof_e(&c.eof) {
            if c.temporal_unit_size != 0 || c.frame_unit_size != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            return flush_bsf(c, pos);
        }

        if c.temporal_unit_size == 0 {
            c.pos = io.avio_tell();
            let len = leb(io, &mut c.eof, &mut c.error, &mut c.temporal_unit_size, true);
            if len == AVERROR_EOF {
                return flush_bsf(c, pos);
            } else if len < 0 {
                return Err(len);
            }
        }

        if c.frame_unit_size == 0 {
            let mut frame_unit_size = 0u32;
            let len = leb(io, &mut c.eof, &mut c.error, &mut frame_unit_size, false);
            if len < 0 {
                return Err(len);
            }
            if (i64::from(frame_unit_size) + i64::from(len)) > i64::from(c.temporal_unit_size) {
                return Err(AVERROR_INVALIDDATA);
            }
            c.frame_unit_size = frame_unit_size;
            c.temporal_unit_size = c.temporal_unit_size.wrapping_sub(len as u32);
        }

        let mut obu_unit_size = 0u32;
        let len = leb(io, &mut c.eof, &mut c.error, &mut obu_unit_size, false);
        if len < 0 {
            return Err(len);
        }
        if (i64::from(obu_unit_size) + i64::from(len)) > i64::from(c.frame_unit_size) {
            return Err(AVERROR_INVALIDDATA);
        }

        let p = av_get_packet(io, obu_unit_size as i32)?;
        if p.size() != obu_unit_size as usize {
            return Err(AVERROR_INVALIDDATA);
        }
        pkt = p;

        c.temporal_unit_size = c
            .temporal_unit_size
            .wrapping_sub(obu_unit_size.wrapping_add(len as u32));
        c.frame_unit_size = c
            .frame_unit_size
            .wrapping_sub(obu_unit_size.wrapping_add(len as u32));

        // end:
        c.bsf.send_packet(&mut pkt)?;
        match c.bsf.receive_packet(&mut pkt) {
            Err(e) if e == AVERROR_EAGAIN => continue 'retry,
            Err(e) => return Err(e),
            Ok(()) => {
                pkt.pos = pos;
                return Ok(pkt);
            }
        }
    }
}

/// `get_leb128` (libavcodec/leb.h): up to eight little-endian 7-bit groups,
/// returned as int64.
fn get_leb128_bits(gb: &mut GetBitContext) -> i64 {
    let mut ret: i64 = 0;
    for i in 0..8 {
        let byte = gb.get_bits(8);
        ret |= i64::from(byte & 0x7f) << (i * 7);
        if byte & 0x80 == 0 {
            break;
        }
    }
    ret
}

/// `read_obu_with_size` (libavformat/av1dec.c): the low-overhead OBU
/// header parser.  Unlike `parse_obu_header` it does not check the OBU
/// against the buffer size (the size is not known before the header).
fn read_obu_with_size(buf: &[u8], buf_size: i32, obu_size: &mut i64, type_: &mut i32) -> i32 {
    if buf_size < 0 {
        // init_get_bits8() rejects negative sizes.
        return AVERROR_INVALIDDATA;
    }
    let n = (buf_size as usize).min(MAX_OBU_HEADER_SIZE).min(buf.len());
    let mut gb = GetBitContext::init_get_bits(&buf[..n]);

    if gb.get_bits1() != 0 {
        // obu_forbidden_bit
        return AVERROR_INVALIDDATA;
    }

    *type_ = gb.get_bits(4) as i32;
    let extension_flag = gb.get_bits1();
    if gb.get_bits1() == 0 {
        // has_size_flag
        return AVERROR_INVALIDDATA;
    }
    gb.skip_bits1(); // obu_reserved_1bit

    if extension_flag != 0 {
        gb.get_bits(3); // temporal_id
        gb.get_bits(2); // spatial_id
        gb.skip_bits(3); // extension_header_reserved_3bits
    }

    *obu_size = get_leb128_bits(&mut gb);
    if *obu_size > i64::from(i32::MAX) {
        return AVERROR_INVALIDDATA;
    }

    if gb.bits_left() < 0 {
        return AVERROR_INVALIDDATA;
    }

    let start_pos = gb.get_bits_count() / 8;

    let size = *obu_size + i64::from(start_pos);
    if size > i64::from(i32::MAX) {
        return AVERROR_INVALIDDATA;
    }
    size as i32
}

/// `obu_probe` (libavformat/av1dec.c).
pub fn obu_probe(data: &[u8]) -> i32 {
    let mut obu_size: i64 = 0;
    let mut seq = 0i32;
    let mut type_ = 0i32;

    // Check that the first OBU is a Temporal Delimiter.
    let mut cnt = read_obu_with_size(data, data.len() as i32, &mut obu_size, &mut type_);
    if cnt < 0 || type_ != AV1_OBU_TEMPORAL_DELIMITER || obu_size != 0 {
        return 0;
    }

    loop {
        let remaining = data.len() as i32 - cnt;
        if remaining < 0 {
            return 0;
        }
        let mut ret =
            read_obu_with_size(&data[cnt as usize..], remaining, &mut obu_size, &mut type_);
        if ret < 0 || obu_size <= 0 {
            return 0;
        }
        cnt += ret.min(remaining);

        ret = get_score(type_, &mut seq);
        if ret >= 0 {
            return ret;
        }
    }
}

/// `obu_get_packet` (libavformat/av1dec.c).
fn obu_get_packet(
    io: &mut dyn AvioRead,
    eof: &mut bool,
    error: &mut i32,
    pkt: &mut AVPacket,
) -> Result<(), i32> {
    let mut header = [0u8; MAX_OBU_HEADER_SIZE + AV_INPUT_BUFFER_PADDING_SIZE];
    let mut obu_size: i64 = 0;

    // ffio_ensure_seekback(pb, MAX_OBU_HEADER_SIZE) always returns 0 (docs).
    let size = match io.avio_read(&mut header[..MAX_OBU_HEADER_SIZE]) {
        Ok(0) => return Err(AVERROR_EOF),
        Ok(n) => n as i32,
        Err(e) => return Err(e),
    };
    header[size as usize..size as usize + AV_INPUT_BUFFER_PADDING_SIZE].fill(0);

    let mut type_ = 0i32;
    let len = read_obu_with_size(&header, size, &mut obu_size, &mut type_);
    if len < 0 {
        return Err(len);
    }
    avio_seek_e(io, eof, error, -i64::from(size), 1);

    match av_get_packet(io, len) {
        Ok(p) if p.size() == len as usize => {
            *pkt = p;
            Ok(())
        }
        Ok(_) => Err(AVERROR_INVALIDDATA),
        Err(e) => Err(e),
    }
}

/// `obu_read_packet` (libavformat/av1dec.c).
fn obu_read_packet(c: &mut Av1DemuxContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
    // s->io_repositioned is always false (see module docs).
    loop {
        let mut pkt = AVPacket::new(&[]);
        // In case of AVERROR_EOF we need to flush the BSF.  obu_get_packet
        // returns a blank pkt in this case which can be used to signal that
        // the BSF should be flushed.
        match obu_get_packet(io, &mut c.eof, &mut c.error, &mut pkt) {
            Ok(()) => {}
            Err(e) if e == AVERROR_EOF => {}
            Err(e) => return Err(e),
        }
        c.bsf.send_packet(&mut pkt)?;
        match c.bsf.receive_packet(&mut pkt) {
            Err(e) if e == AVERROR_EAGAIN => continue,
            Err(e) => return Err(e),
            Ok(()) => return Ok(pkt),
        }
    }
}

// ===========================================================================
// Demuxers (ff_av1_demuxer / ff_obu_demuxer)
// ===========================================================================

/// AV1 Annex B demuxer (`ff_av1_demuxer`, format name "av1").
pub struct Av1Demuxer {
    ctx: Av1DemuxContext,
    /// `framerate` AVOption (default "25").
    pub framerate: AVRational,
}

impl Default for Av1Demuxer {
    fn default() -> Self {
        Self {
            ctx: Av1DemuxContext::default(),
            framerate: AVRational::new(25, 1),
        }
    }
}

impl Av1Demuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for Av1Demuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        annexb_probe(data)
    }

    fn name(&self) -> &'static str {
        "av1"
    }

    fn long_name(&self) -> &'static str {
        "AV1 Annex B"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        av1_read_header(&mut self.ctx, self.framerate, ctx)?;
        ctx.format_name = "av1".to_string();
        ctx.format_long_name = "AV1 Annex B".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        annexb_read_packet(&mut self.ctx, io)
    }
}

/// AV1 low overhead OBU demuxer (`ff_obu_demuxer`, format name "obu").
pub struct ObuDemuxer {
    ctx: Av1DemuxContext,
    /// `framerate` AVOption (default "25").
    pub framerate: AVRational,
}

impl Default for ObuDemuxer {
    fn default() -> Self {
        Self {
            ctx: Av1DemuxContext::default(),
            framerate: AVRational::new(25, 1),
        }
    }
}

impl ObuDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for ObuDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        obu_probe(data)
    }

    fn name(&self) -> &'static str {
        "obu"
    }

    fn long_name(&self) -> &'static str {
        "AV1 low overhead OBU"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        av1_read_header(&mut self.ctx, self.framerate, ctx)?;
        ctx.format_name = "obu".to_string();
        ctx.format_long_name = "AV1 low overhead OBU".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        obu_read_packet(&mut self.ctx, io)
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn hex(s: &str) -> Vec<u8> {
        let s = s.trim();
        assert_eq!(s.len() % 2, 0, "odd hex length");
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
            .collect()
    }

    /// One temporal unit: TD + sequence header + one FRAME OBU (16x16,
    /// libaom-av1, generated by ffmpeg 9.1 Gyan build).
    const ONE_OBU: &str = "12000a0c200000019ff9b5f24043400832f8021000c00020861828bae8c4329e23cceb1561c5f3f290802b370af1f7f036648aa8d9ac5bb33906d294949899177d1122286b3d88bee607a2cd425b5dea8c5d705d19984bbcfb6ac76415e430f4fe8fffccdc7308e28c693eee1f987873eed420cc015d0a92c519c507265396b18fcdbe935e2ac6e6e85c87a5a27a382c9188adad2b4b43eeacb49699abb5c1bfff1072c7584b400e1fcb757d94299e099e9a9c6b9a8111fbf88d61abdf57e4e6506817a5b389ef163fb24c52a9fab04839c0c7bd8d8cb4f54447a35be02a6a277f618f10dfaac2d42d607a55f355d1ed7dfac76d332e7fd40ef6e1440729a33636881cdefd91912686539a31ed4f0db3bad7aed5d49201841f259c4f7c8b46633e78db8e03054603695c8160a12fabfbde2da421e1b8314075b2353646afc7d7b18ec29222aebec1e1027b54af62f26f97b991b8810c4ebcae1a56a6e44d1dd6f38eb18cb9d09fe589a1cf6e92a163aeda10b390afcb88b78602830e59450a85834ad336f98db64af5b420";
    /// The same stream framed as AV1 Annex B (temporal_unit_size /
    /// frame_unit_size / obu_unit_size leb128, one frame unit per TU).
    const ONE_AV1: &str = "91038f030212000e0a0c200000019ff9b5f240434008fb0232f8021000c00020861828bae8c4329e23cceb1561c5f3f290802b370af1f7f036648aa8d9ac5bb33906d294949899177d1122286b3d88bee607a2cd425b5dea8c5d705d19984bbcfb6ac76415e430f4fe8fffccdc7308e28c693eee1f987873eed420cc015d0a92c519c507265396b18fcdbe935e2ac6e6e85c87a5a27a382c9188adad2b4b43eeacb49699abb5c1bfff1072c7584b400e1fcb757d94299e099e9a9c6b9a8111fbf88d61abdf57e4e6506817a5b389ef163fb24c52a9fab04839c0c7bd8d8cb4f54447a35be02a6a277f618f10dfaac2d42d607a55f355d1ed7dfac76d332e7fd40ef6e1440729a33636881cdefd91912686539a31ed4f0db3bad7aed5d49201841f259c4f7c8b46633e78db8e03054603695c8160a12fabfbde2da421e1b8314075b2353646afc7d7b18ec29222aebec1e1027b54af62f26f97b991b8810c4ebcae1a56a6e44d1dd6f38eb18cb9d09fe589a1cf6e92a163aeda10b390afcb88b78602830e59450a85834ad336f98db64af5b420";
    /// Two temporal units: TD + SEQ + FRAME, then TD + FRAME.
    const TWO_OBU: &str = "12000a0c200000019ff9b5f240434008329f031000bc8082031824bae8c45032cd9366141ab61266ad4f959cdd29c6eef800178c3e8dee36827352608d3ab51141be76f9357f289fad9c96fe1ccac874eb59db0980881eee6000ab169f9d5bf30d7b9108e7dae2f6be6350f8a307c8a456bfff95ff0dae7f3a07dd3918d5228ba626ddaa1349e6eb36974ce6f307fdfb5857509953d1859923554438fcdb3184d021f6721fee765f18d47cdf42be214c4c389a96fadcd625234d0bdc3496dfc745480401e3a4b44155b933b7dd51d38d4917bb8dcc50b5ebef5e438b038c0f23ba3d68290007113c4c2e8ad4b2b3c2950bc8fb678b91319c514692a6b6611aa95a0677282297abd389ee33a9a2029019c756a17a47faf133360e7b9a35c865120a8743738bfb3018e23c887b9f0d388be8885cd33220b0b11ba196d5813f06651237c4fe231df3fe16657bac2cb05464eeaabeb6ac841b2de52ea64a99cb93ffb276a4cd1c45fdd2973808a7c06df331819017acc58b9dc2509cb6f242b20074b0d0e88ef49315d5b4fa529a3a9c0f9194432d1b073c10b3bf9872572bd9d12e35d555c429de65a0e1380cdee3ccccbb6f60120032643003c080000006c00061831828bae200c979a67b7611a0736010e7b8d6dc46b1d3a047206f652e897235fa64d52a53bef614fbe6c20a4739a9e77c6a6a01da95e097766368928e335ef94a17b1393a045479678e7d62f7d6435c86265fe8d00c222cb22b";
    const TWO_AV1: &str = "b803b6030212000e0a0c200000019ff9b5f240434008a203329f031000bc8082031824bae8c45032cd9366141ab61266ad4f959cdd29c6eef800178c3e8dee36827352608d3ab51141be76f9357f289fad9c96fe1ccac874eb59db0980881eee6000ab169f9d5bf30d7b9108e7dae2f6be6350f8a307c8a456bfff95ff0dae7f3a07dd3918d5228ba626ddaa1349e6eb36974ce6f307fdfb5857509953d1859923554438fcdb3184d021f6721fee765f18d47cdf42be214c4c389a96fadcd625234d0bdc3496dfc745480401e3a4b44155b933b7dd51d38d4917bb8dcc50b5ebef5e438b038c0f23ba3d68290007113c4c2e8ad4b2b3c2950bc8fb678b91319c514692a6b6611aa95a0677282297abd389ee33a9a2029019c756a17a47faf133360e7b9a35c865120a8743738bfb3018e23c887b9f0d388be8885cd33220b0b11ba196d5813f06651237c4fe231df3fe16657bac2cb05464eeaabeb6ac841b2de52ea64a99cb93ffb276a4cd1c45fdd2973808a7c06df331819017acc58b9dc2509cb6f242b20074b0d0e88ef49315d5b4fa529a3a9c0f9194432d1b073c10b3bf9872572bd9d12e35d555c429de65a0e1380cdee3ccccbb6f606b6a0212006632643003c080000006c00061831828bae200c979a67b7611a0736010e7b8d6dc46b1d3a047206f652e897235fa64d52a53bef614fbe6c20a4739a9e77c6a6a01da95e097766368928e335ef94a17b1393a045479678e7d62f7d6435c86265fe8d00c222cb22b";

    #[test]
    fn get_score_logic() {
        let mut seq = 0;
        assert_eq!(get_score(AV1_OBU_SEQUENCE_HEADER, &mut seq), -1);
        assert_eq!(seq, 1);
        assert_eq!(get_score(AV1_OBU_FRAME, &mut seq), AVPROBE_SCORE_EXTENSION + 1);
        assert_eq!(get_score(AV1_OBU_FRAME_HEADER, &mut seq), AVPROBE_SCORE_EXTENSION + 1);
        let mut seq0 = 0;
        assert_eq!(get_score(AV1_OBU_FRAME, &mut seq0), 0);
        assert_eq!(get_score(AV1_OBU_METADATA, &mut seq0), -1);
        assert_eq!(get_score(AV1_OBU_PADDING, &mut seq0), -1);
        assert_eq!(get_score(AV1_OBU_TILE_GROUP, &mut seq0), 0);
        assert_eq!(get_score(AV1_OBU_TEMPORAL_DELIMITER, &mut seq0), 0);
    }

    #[test]
    fn leb_probe_roundtrip() {
        // 0x00, 0x7f, 0x80 0x01, 0xff 0x7f (multi-byte)
        let mut pb = AVIOContext::ffio_init_read_context(
            vec![0x00, 0x7f, 0x80, 0x01, 0xff, 0x7f, 0x00],
            7,
        );
        let mut v = 0u32;
        assert_eq!(leb_avio(&mut pb, &mut v, true), 1);
        assert_eq!(v, 0);
        assert_eq!(leb_avio(&mut pb, &mut v, false), 1);
        assert_eq!(v, 0x7f);
        assert_eq!(leb_avio(&mut pb, &mut v, false), 2);
        assert_eq!(v, 0x80);
        assert_eq!(leb_avio(&mut pb, &mut v, false), 2);
        assert_eq!(v, 0x3fff);
        // EOF at the start with eof=1 is AVERROR_EOF.
        let mut pb2 = AVIOContext::ffio_init_read_context(vec![], 0);
        assert_eq!(leb_avio(&mut pb2, &mut v, true), AVERROR_EOF);
        // ... and AVERROR_INVALIDDATA with eof=0.
        let mut pb3 = AVIOContext::ffio_init_read_context(vec![], 0);
        assert_eq!(leb_avio(&mut pb3, &mut v, false), AVERROR_INVALIDDATA);
    }

    #[test]
    fn leb_eof_and_overlong() {
        let mut eof = false;
        let mut error = 0;
        let mut v = 0u32;
        let mut io = MemoryIo::from_slice(&[]);
        assert_eq!(
            leb(&mut io, &mut eof, &mut error, &mut v, true),
            AVERROR_EOF
        );
        assert!(eof);
        // Overlong leb128 (8 continuation bytes) is invalid.
        let mut eof = false;
        let mut error = 0;
        let mut v = 0u32;
        let mut io = MemoryIo::from_slice(&[0x80u8; 8]);
        assert_eq!(
            leb(&mut io, &mut eof, &mut error, &mut v, false),
            AVERROR_INVALIDDATA
        );
        // A 5th byte with bits >= 16 is invalid.
        let mut eof = false;
        let mut error = 0;
        let mut v = 0u32;
        let mut io = MemoryIo::from_slice(&[0x80, 0x80, 0x80, 0x80, 0x10]);
        assert_eq!(
            leb(&mut io, &mut eof, &mut error, &mut v, false),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn read_obu_headers() {
        // TD OBU: 0x12 0x00
        let mut obu_size = 0i64;
        let mut type_ = 0i32;
        assert_eq!(read_obu(&[0x12, 0x00], 2, &mut obu_size, &mut type_), 0);
        assert_eq!(type_, AV1_OBU_TEMPORAL_DELIMITER);
        assert_eq!(obu_size, 0);
        // Forbidden bit set.
        assert_eq!(
            read_obu(&[0x92, 0x00], 2, &mut obu_size, &mut type_),
            AVERROR_INVALIDDATA
        );
        // Truncated payload.
        assert_eq!(
            read_obu(&[0x0a, 0x0c, 0x20], 3, &mut obu_size, &mut type_),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn read_obu_with_size_headers() {
        let mut obu_size = 0i64;
        let mut type_ = 0i32;
        assert_eq!(
            read_obu_with_size(&[0x12, 0x00], 2, &mut obu_size, &mut type_),
            2
        );
        assert_eq!(type_, AV1_OBU_TEMPORAL_DELIMITER);
        assert_eq!(obu_size, 0);
        // has_size_flag == 0 is rejected.
        assert_eq!(
            read_obu_with_size(&[0x10, 0x00], 2, &mut obu_size, &mut type_),
            AVERROR_INVALIDDATA
        );
        // Extension flag with temporal/spatial ids: TD + extension byte +
        // size leb = 3 bytes.
        let mut obu_size = 0i64;
        let mut type_ = 0i32;
        assert_eq!(
            read_obu_with_size(&[0x16, 0x00, 0x00], 3, &mut obu_size, &mut type_),
            3
        );
        assert_eq!(type_, AV1_OBU_TEMPORAL_DELIMITER);
        assert_eq!(obu_size, 0);
        // Negative buffer size.
        assert_eq!(
            read_obu_with_size(&[0x12, 0x00], -1, &mut obu_size, &mut type_),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn probe_crafted() {
        // Annex B: TU=17, FU=16, TD(2), SEQ(7), FRAME(4).
        let annexb = hex("1110021200070a0518000000800432020000");
        assert_eq!(annexb_probe(&annexb), AVPROBE_SCORE_EXTENSION + 1);
        // Low overhead OBU: TD, SEQ, FRAME.
        let obu = hex("12000a05180000008032020000");
        assert_eq!(obu_probe(&obu), AVPROBE_SCORE_EXTENSION + 1);
        // Not a TD first.
        assert_eq!(annexb_probe(&hex("1110020a000000000000000000000000")), 0);
        assert_eq!(obu_probe(&hex("0a05180000008032020000")), 0);
        // Empty.
        assert_eq!(annexb_probe(&[]), 0);
        assert_eq!(obu_probe(&[]), 0);
    }

    /// Drive a demuxer to EOF, returning the packets (data, pos, stream_index).
    fn demux_all<D: InputFormat>(mut demux: D, data: &[u8]) -> (Vec<(Vec<u8>, i64, i32)>, AVFormatContext) {
        let mut ctx = AVFormatContext::new("test");
        let mut io = MemoryIo::from_slice(data);
        let probe = demux.probe(data);
        assert_eq!(probe, AVPROBE_SCORE_EXTENSION + 1, "probe");
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut out = Vec::new();
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(pkt) => out.push((pkt.data().to_vec(), pkt.pos, pkt.stream_index)),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "terminal error");
                    break;
                }
            }
        }
        (out, ctx)
    }

    #[test]
    fn demux_one_obu() {
        let data = hex(ONE_OBU);
        let (pkts, ctx) = demux_all(ObuDemuxer::new(), &data);
        assert_eq!(ctx.format_name, "obu");
        assert_eq!(ctx.format_long_name, "AV1 low overhead OBU");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AV1);
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(pkts.len(), 1);
        // The merged temporal unit is byte-identical to the input OBU stream.
        assert_eq!(pkts[0].0, data);
        assert_eq!(pkts[0].1, 0);
        assert_eq!(pkts[0].2, 0);
    }

    #[test]
    fn demux_one_av1() {
        let data = hex(ONE_AV1);
        let (pkts, ctx) = demux_all(Av1Demuxer::new(), &data);
        assert_eq!(ctx.format_name, "av1");
        assert_eq!(ctx.format_long_name, "AV1 Annex B");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_AV1);
        assert_eq!(st.time_base, AVRational::new(1, 1_200_000));
        assert_eq!(st.avg_frame_rate, AVRational::new(25, 1));
        assert_eq!(pkts.len(), 1);
        assert_eq!(pkts[0].0, hex(ONE_OBU));
        assert_eq!(pkts[0].1, 0);
        assert_eq!(pkts[0].2, 0);
    }

    #[test]
    fn demux_two_obu() {
        let data = hex(TWO_OBU);
        let (pkts, _ctx) = demux_all(ObuDemuxer::new(), &data);
        assert_eq!(pkts.len(), 2, "two temporal units");
        assert_eq!(pkts[0].0.len(), 434);
        assert_eq!(pkts[0].1, 0);
        assert_eq!(pkts[1].0.len(), 104);
        assert_eq!(pkts[1].1, 434);
        // The second unit is TD + FRAME.
        assert_eq!(&pkts[1].0[..2], &[0x12, 0x00]);
    }

    #[test]
    fn demux_two_av1() {
        let data = hex(TWO_AV1);
        let (pkts, _ctx) = demux_all(Av1Demuxer::new(), &data);
        assert_eq!(pkts.len(), 2, "two temporal units");
        assert_eq!(pkts[0].0.len(), 434);
        assert_eq!(pkts[0].1, 0);
        assert_eq!(pkts[1].0.len(), 104);
        assert_eq!(pkts[1].1, 442);
        // The second unit is the second TU of the OBU stream (TD + FRAME).
        assert_eq!(pkts[1].0, hex(TWO_OBU).iter().copied().skip(434).collect::<Vec<u8>>());
    }

    #[test]
    fn bsf_frame_merge_basic() {
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let data = hex(ONE_OBU);
        // Feed the three OBUs as separate packets (as the demuxer does).
        let mut pos = 0usize;
        let mut outs = Vec::new();
        while pos < data.len() {
            let len = obu_len(&data[pos..]);
            let mut pkt = AVPacket::new(&data[pos..pos + len]);
            bsf.send_packet(&mut pkt).unwrap();
            let mut out = AVPacket::new(&[]);
            match bsf.receive_packet(&mut out) {
                Ok(()) => outs.push(out.data().to_vec()),
                Err(e) if e == AVERROR_EAGAIN => {}
                Err(e) => panic!("bsf error {e}"),
            }
            pos += len;
        }
        // Flush.
        let mut pkt = AVPacket::new(&[]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        bsf.receive_packet(&mut out).unwrap();
        outs.push(out.data().to_vec());
        assert_eq!(outs.len(), 1);
        assert_eq!(outs[0], data);
    }

    #[test]
    fn bsf_frame_merge_errors() {
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        // A FRAME OBU without a leading TD is rejected.
        let mut pkt = AVPacket::new(&[0x32, 0x02, 0x00, 0x00]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert_eq!(
            bsf.receive_packet(&mut out),
            Err(AVERROR_INVALIDDATA)
        );
        // TD in the middle of a packet is rejected.
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let mut pkt = AVPacket::new(&[0x12, 0x00, 0x12, 0x00]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert_eq!(
            bsf.receive_packet(&mut out),
            Err(AVERROR_INVALIDDATA)
        );
        // Wrong codec id.
        let mut bsf = Av1Bsf::new();
        assert_eq!(
            bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 0)),
            Err(averror(22))
        );
    }

    #[test]
    fn bsf_frame_merge_two_units() {
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let data = hex(TWO_OBU);
        let mut pos = 0usize;
        let mut outs = Vec::new();
        while pos < data.len() {
            let len = obu_len(&data[pos..]);
            let mut pkt = AVPacket::new(&data[pos..pos + len]);
            bsf.send_packet(&mut pkt).unwrap();
            let mut out = AVPacket::new(&[]);
            match bsf.receive_packet(&mut out) {
                Ok(()) => outs.push(out.data().to_vec()),
                Err(e) if e == AVERROR_EAGAIN => {}
                Err(e) => panic!("bsf error {e}"),
            }
            pos += len;
        }
        let mut pkt = AVPacket::new(&[]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        bsf.receive_packet(&mut out).unwrap();
        outs.push(out.data().to_vec());
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].len(), 434);
        assert_eq!(outs[1].len(), 104);
        assert_eq!(outs[0], data[..434]);
        assert_eq!(outs[1], data[434..]);
    }

    #[test]
    fn bsf_frame_merge_property_passthrough() {
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let data = hex(ONE_OBU);
        let mut pos = 0usize;
        let mut first = true;
        let mut out_pts = None;
        while pos < data.len() {
            let len = obu_len(&data[pos..]);
            let mut pkt = AVPacket::new(&data[pos..pos + len]);
            if first {
                pkt.pts = 1234;
                first = false;
            }
            bsf.send_packet(&mut pkt).unwrap();
            let mut out = AVPacket::new(&[]);
            match bsf.receive_packet(&mut out) {
                Ok(()) => {
                    out_pts = Some(out.pts);
                }
                Err(e) if e == AVERROR_EAGAIN => {}
                Err(e) => panic!("bsf error {e}"),
            }
            pos += len;
        }
        // The temporal unit completes at flush: the output packet takes its
        // properties from the first packet of the unit (the TD, pts = 1234).
        let mut pkt = AVPacket::new(&[]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        bsf.receive_packet(&mut out).unwrap();
        out_pts = Some(out.pts);
        assert_eq!(out_pts, Some(1234));
    }

    #[test]
    fn bsf_frame_merge_flush_partial() {
        // Feed only TD + SEQ (no FRAME), then flush: the BSF emits the
        // partial temporal unit.
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let data = hex(ONE_OBU);
        let mut pkt = AVPacket::new(&data[..2]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert!(matches!(
            bsf.receive_packet(&mut out),
            Err(e) if e == AVERROR_EAGAIN
        ));
        let seq_len = obu_len(&data[2..]);
        let mut pkt = AVPacket::new(&data[2..2 + seq_len]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert!(matches!(
            bsf.receive_packet(&mut out),
            Err(e) if e == AVERROR_EAGAIN
        ));
        // Flush.
        let mut pkt = AVPacket::new(&[]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        bsf.receive_packet(&mut out).unwrap();
        assert_eq!(out.data(), &data[..2 + seq_len]);
    }

    #[test]
    fn bsf_frame_merge_no_sequence_header() {
        // TD followed by a FRAME OBU without a sequence header: the CBS
        // read path rejects it.
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let mut pkt = AVPacket::new(&[0x12, 0x00]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert!(matches!(
            bsf.receive_packet(&mut out),
            Err(e) if e == AVERROR_EAGAIN
        ));
        let mut pkt = AVPacket::new(&[0x32, 0x02, 0x00, 0x00]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert_eq!(
            bsf.receive_packet(&mut out),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn bsf_frame_merge_bad_obu_header() {
        // obu_forbidden_bit set: split_fragment rejects the packet.
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let mut pkt = AVPacket::new(&[0x92, 0x00]);
        bsf.send_packet(&mut pkt).unwrap();
        let mut out = AVPacket::new(&[]);
        assert_eq!(
            bsf.receive_packet(&mut out),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn bsf_send_after_eof_is_einval() {
        let mut bsf = Av1Bsf::new();
        bsf.init(&AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1))
            .unwrap();
        let mut pkt = AVPacket::new(&[]);
        bsf.send_packet(&mut pkt).unwrap(); // sets eof
        let mut pkt = AVPacket::new(&[0x12, 0x00]);
        assert_eq!(bsf.send_packet(&mut pkt), Err(averror(22)));
    }

    /// Length of the OBU at `buf` (header + size field + payload).
    fn obu_len(buf: &[u8]) -> usize {
        let hdr = buf[0];
        let ext = (hdr >> 2) & 1;
        let has_size = (hdr >> 1) & 1;
        let mut q = 1 + ext as usize;
        let size;
        if has_size != 0 {
            let mut v = 0usize;
            let mut shift = 0;
            loop {
                let b = buf[q];
                q += 1;
                v |= ((b & 0x7f) as usize) << shift;
                shift += 7;
                if b & 0x80 == 0 {
                    break;
                }
            }
            size = v;
        } else {
            size = buf.len() - q;
        }
        q + size
    }
}
