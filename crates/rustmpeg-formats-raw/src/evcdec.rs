//! Raw EVC (Essential Video Coding) Annex-B video demuxer — literal port of
//! `libavformat/evcdec.c` (`ff_evc_demuxer`), FFmpeg release/9.1.
//!
//! The demuxer reads 4-byte-length-prefixed NAL units and drives the
//! `evc_frame_merge` bitstream filter (`libavcodec/bsf/evc_frame_merge.c`)
//! to merge NAL units into access units. The BSF parses SPS/PPS/slice
//! headers (`libavcodec/evc_ps.c`, `libavcodec/evc_parse.c`) to detect
//! access-unit boundaries (picture-order-count derivation included), so all
//! of those are ported here too, verbatim.
//!
//! # Rust model
//!
//! * `EVCDemuxContext` is [`EvcDemuxer`]; the `AVBSFContext` +
//!   `EVCFMergeContext` pair collapses into [`EvcFrameMerge`] (the BSF is
//!   private to the demuxer, exactly as upstream allocates it in
//!   `evc_read_header`).
//! * `AVPacket` ownership follows the crate's `Arc<AVBuffer>` model;
//!   `av_packet_move_ref`/`av_packet_ref`/`av_packet_unref`/
//!   `av_packet_make_refcounted` are modelled by the helpers in the
//!   AVPacket section.
//! * `GetBitContext` is [`rustmpeg_bitstream::GetBitContext`] (checked mode,
//!   the upstream default: `CONFIG_SAFE_BITSTREAM_READER=1`). The BSF
//!   parses one NAL per input packet, so the bit reader's slice is exactly
//!   the NAL; overreads past its end read the zeroed
//!   `AV_INPUT_BUFFER_PADDING_SIZE` tail of the C packet buffer, which the
//!   checked reader reproduces by zero-filling.
//! * The C `AVIOContext.eof_reached` flag lives in
//!   [`EvcDemuxer::eof_reached`] (the local `AvioRead` trait has no such
//!   field). [`c_avio_feof`] / [`c_avio_read`] reproduce `avio_feof`'s
//!   clear-and-refill semantics and `avio_read`'s negative `AVERROR_EOF`
//!   return for a seekable file.
//!
//! # Documented skips
//!
//! * `av_log()` diagnostics (no log context; no effect on the output).
//! * `av_mallocz`/`av_fast_realloc`/`av_buffer_realloc` failure paths
//!   (`AVERROR(ENOMEM)`/`AVERROR_INVALIDDATA`): Rust `Vec`/`Box` abort on
//!   OOM instead.
//! * `ffio_ensure_seekback()`: a no-op for the seekable inputs modelled
//!   here (C returns 0 immediately when `s->seekable` is set).
//! * `av_bsf_init`'s codec-id check: the demuxer always feeds
//!   `AV_CODEC_ID_EVC`, which `evc_frame_merge` supports, so it always
//!   passes; `avcodec_parameters_copy` into `par_in`/`par_out` is likewise
//!   not observable.
//! * `av_assert0(sps && pps)` in `end_of_access_unit_found`: provably
//!   unreachable (the slice-header parser already validated both), modelled
//!   with `expect`.
//! * `sti->need_parsing = AVSTREAM_PARSE_HEADERS`: the generic demux.c
//!   parser machinery is outside this crate's scope (the EVC parser passes
//!   packet data through unchanged; only metadata side effects).
//!
//! # Traps
//!
//! * `evc_read_packet` returns the BSF's `av_bsf_receive_packet` result
//!   verbatim: `0` with the merged AU, `AVERROR_EOF`, or a parser error.
//!   A file that ends exactly at a NAL boundary with a *partial* AU still
//!   buffered returns `AVERROR_EOF` (via `avio_read`), not the AU: the AU is
//!   only flushed on a *subsequent* call through `avio_feof`'s `goto end`.
//! * `get_ue_golomb()`'s `AVERROR_INVALIDDATA` sentinel is converted to
//!   `u32`/`u8` *before* range checks (C assigns the `int` result to
//!   `unsigned`/`uint8_t` fields first) — see [`ue_golomb_u32`] /
//!   [`ue_golomb_u8`].
//! * `ff_evc_derive_poc` uses `double` arithmetic for `PocOffset`
//!   (`(int)(SubGopLength * ((2.0 * DocOffset + 1) / (1 << tid) - 2))`).
//! * `EVC_NALU_LENGTH_PREFIX_SIZE`-byte NAL length prefixes are big-endian.
//! * The demuxer never sets packet timestamps: `pts`/`dts` stay
//!   `AV_NOPTS_VALUE`, `pos` is the file offset of the AU's first NAL.
//! * `AVPACKET_IS_EMPTY(pkt)` is `!pkt->data && !pkt->side_data_elems`
//!   (packet_internal.h) — it does *not* look at `size`.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::too_many_arguments,
    clippy::items_after_statements,
    clippy::unnecessary_cast,
    clippy::redundant_field_names,
    clippy::struct_field_names,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc
)]

use rustmpeg_bitstream::{
    GetBitContext, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_EVC, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_format_core::evc::{
    evc_get_nalu_type, evc_read_nal_unit_length, EVC_APS_NUT, EVC_FD_NUT, EVC_IDR_NUT,
    EVC_MAX_NUM_REF_PICS, EVC_MAX_NUM_RPLS, EVC_MAX_PPS_COUNT, EVC_MAX_SPS_COUNT,
    EVC_MAX_TILE_COLUMNS, EVC_MAX_TILE_ROWS, EVC_NALU_LENGTH_PREFIX_SIZE, EVC_NOIDR_NUT,
    EVC_PPS_NUT, EVC_SEI_NUT, EVC_SLICE_TYPE_B, EVC_SLICE_TYPE_P, EVC_SPS_NUT, EVC_UNSPEC_NUT62,
};
use rustmpeg_util::char::av_log2;
use rustmpeg_util::error::averror;
use rustmpeg_util::{
    av_reduce, AVBuffer, AVERROR_BUG, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVPacket,
    AVRational,
};

use crate::pcm::av_get_packet;

/// `RAW_PACKET_SIZE` (libavformat/evcdec.c) — declared upstream but unused by
/// the EVC demuxer; kept for source fidelity.
#[allow(dead_code)]
const RAW_PACKET_SIZE: i32 = 1024;
/// `AVPROBE_SCORE_EXTENSION` (avformat.h).
const AVPROBE_SCORE_EXTENSION: i32 = 50;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h).
const AV_INPUT_BUFFER_PADDING_SIZE: i32 = 64;
/// `EVC_MAX_QP_TABLE_SIZE` (libavcodec/evc_ps.h).
const EVC_MAX_QP_TABLE_SIZE: usize = 58;
/// `NUM_CPB` (libavcodec/evc_ps.h).
const NUM_CPB: usize = 32;
/// `EXTENDED_SAR` (libavcodec/evc_ps.c).
const EXTENDED_SAR: u32 = 255;

/// `EINVAL` (errno.h).
const EINVAL: i32 = 22;
/// `ERANGE` (errno.h).
const ERANGE: i32 = 34;
/// `EAGAIN` (errno.h).
const EAGAIN: i32 = 11;

// ---------------------------------------------------------------------------
// libavcodec/evc_ps.h — parameter-set structures
// ---------------------------------------------------------------------------

/// `RefPicListStruct` (libavcodec/evc_ps.h).
#[derive(Debug, Clone, Default)]
struct RefPicListStruct {
    ref_pic_num: u32,
    ref_pics: [u32; EVC_MAX_NUM_REF_PICS as usize],
}

/// `ChromaQpTable` (libavcodec/evc_ps.h).
#[derive(Debug, Clone)]
struct ChromaQpTable {
    chroma_qp_table_present_flag: u8,
    same_qp_table_for_chroma: u8,
    global_offset_flag: u8,
    num_points_in_qp_table_minus1: [u8; 2],
    delta_qp_in_val_minus1: [[u8; EVC_MAX_QP_TABLE_SIZE]; 2],
    delta_qp_out_val: [[i32; EVC_MAX_QP_TABLE_SIZE]; 2],
}

impl Default for ChromaQpTable {
    fn default() -> Self {
        Self {
            chroma_qp_table_present_flag: 0,
            same_qp_table_for_chroma: 0,
            global_offset_flag: 0,
            num_points_in_qp_table_minus1: [0; 2],
            delta_qp_in_val_minus1: std::array::from_fn(|_| [0; EVC_MAX_QP_TABLE_SIZE]),
            delta_qp_out_val: std::array::from_fn(|_| [0; EVC_MAX_QP_TABLE_SIZE]),
        }
    }
}

/// `HRDParameters` (libavcodec/evc_ps.h).
#[derive(Debug, Clone, Default)]
struct HRDParameters {
    cpb_cnt_minus1: u8,
    bit_rate_scale: u8,
    cpb_size_scale: u8,
    bit_rate_value_minus1: [u32; NUM_CPB],
    cpb_size_value_minus1: [u32; NUM_CPB],
    cbr_flag: [u8; NUM_CPB],
    initial_cpb_removal_delay_length_minus1: u8,
    cpb_removal_delay_length_minus1: u8,
    dpb_output_delay_length_minus1: u8,
    time_offset_length: u8,
}

/// `VUIParameters` (libavcodec/evc_ps.h).
#[derive(Debug, Clone, Default)]
struct VUIParameters {
    aspect_ratio_info_present_flag: u8,
    aspect_ratio_idc: u8,
    sar_width: u16,
    sar_height: u16,
    overscan_info_present_flag: u8,
    overscan_appropriate_flag: u8,
    video_signal_type_present_flag: u8,
    video_format: u8,
    video_full_range_flag: u8,
    colour_description_present_flag: u8,
    colour_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    chroma_loc_info_present_flag: u8,
    chroma_sample_loc_type_top_field: u8,
    chroma_sample_loc_type_bottom_field: u8,
    neutral_chroma_indication_flag: u8,
    field_seq_flag: u8,
    timing_info_present_flag: u8,
    num_units_in_tick: u32,
    time_scale: u32,
    fixed_pic_rate_flag: u8,
    nal_hrd_parameters_present_flag: u8,
    vcl_hrd_parameters_present_flag: u8,
    low_delay_hrd_flag: u8,
    pic_struct_present_flag: u8,
    bitstream_restriction_flag: u8,
    motion_vectors_over_pic_boundaries_flag: u8,
    max_bytes_per_pic_denom: u8,
    max_bits_per_mb_denom: u8,
    log2_max_mv_length_horizontal: u8,
    log2_max_mv_length_vertical: u8,
    num_reorder_pics: u32,
    max_dec_pic_buffering: u32,
    hrd_parameters: HRDParameters,
}

/// `EVCParserSPS` (libavcodec/evc_ps.h).
#[derive(Debug, Clone)]
#[allow(dead_code)] // toolset_idc_h/l are skipped, never read
struct EVCParserSPS {
    sps_seq_parameter_set_id: u8,
    profile_idc: u8,
    level_idc: u8,
    toolset_idc_h: u32,
    toolset_idc_l: u32,
    chroma_format_idc: u8,
    pic_width_in_luma_samples: u32,
    pic_height_in_luma_samples: u32,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    sps_btt_flag: u8,
    log2_ctu_size_minus2: u32,
    log2_min_cb_size_minus2: u32,
    log2_diff_ctu_max_14_cb_size: u32,
    log2_diff_ctu_max_tt_cb_size: u32,
    log2_diff_min_cb_min_tt_cb_size_minus2: u32,
    sps_suco_flag: u8,
    log2_diff_ctu_size_max_suco_cb_size: u32,
    log2_diff_max_suco_min_suco_cb_size: u32,
    sps_admvp_flag: u8,
    sps_affine_flag: u8,
    sps_amvr_flag: u8,
    sps_dmvr_flag: u8,
    sps_mmvd_flag: u8,
    sps_hmvp_flag: u8,
    sps_eipd_flag: u8,
    sps_ibc_flag: u8,
    log2_max_ibc_cand_size_minus2: u32,
    sps_cm_init_flag: u8,
    sps_adcc_flag: u8,
    sps_iqt_flag: u8,
    sps_ats_flag: u8,
    sps_addb_flag: u8,
    sps_alf_flag: u8,
    sps_htdf_flag: u8,
    sps_rpl_flag: u8,
    sps_pocs_flag: u8,
    sps_dquant_flag: u8,
    sps_dra_flag: u8,
    log2_max_pic_order_cnt_lsb_minus4: u32,
    log2_sub_gop_length: u32,
    log2_ref_pic_gap_length: u32,
    max_num_tid0_ref_pics: u8,
    sps_max_dec_pic_buffering_minus1: u32,
    long_term_ref_pic_flag: u8,
    rpl1_same_as_rpl0_flag: u8,
    num_ref_pic_list_in_sps: [u8; 2],
    rpls: [[RefPicListStruct; EVC_MAX_NUM_RPLS as usize]; 2],
    picture_cropping_flag: u8,
    picture_crop_left_offset: u32,
    picture_crop_right_offset: u32,
    picture_crop_top_offset: u32,
    picture_crop_bottom_offset: u32,
    chroma_qp_table_struct: ChromaQpTable,
    vui_parameters_present_flag: u8,
    vui_parameters: VUIParameters,
}

impl Default for EVCParserSPS {
    fn default() -> Self {
        Self {
            sps_seq_parameter_set_id: 0,
            profile_idc: 0,
            level_idc: 0,
            toolset_idc_h: 0,
            toolset_idc_l: 0,
            chroma_format_idc: 0,
            pic_width_in_luma_samples: 0,
            pic_height_in_luma_samples: 0,
            bit_depth_luma_minus8: 0,
            bit_depth_chroma_minus8: 0,
            sps_btt_flag: 0,
            log2_ctu_size_minus2: 0,
            log2_min_cb_size_minus2: 0,
            log2_diff_ctu_max_14_cb_size: 0,
            log2_diff_ctu_max_tt_cb_size: 0,
            log2_diff_min_cb_min_tt_cb_size_minus2: 0,
            sps_suco_flag: 0,
            log2_diff_ctu_size_max_suco_cb_size: 0,
            log2_diff_max_suco_min_suco_cb_size: 0,
            sps_admvp_flag: 0,
            sps_affine_flag: 0,
            sps_amvr_flag: 0,
            sps_dmvr_flag: 0,
            sps_mmvd_flag: 0,
            sps_hmvp_flag: 0,
            sps_eipd_flag: 0,
            sps_ibc_flag: 0,
            log2_max_ibc_cand_size_minus2: 0,
            sps_cm_init_flag: 0,
            sps_adcc_flag: 0,
            sps_iqt_flag: 0,
            sps_ats_flag: 0,
            sps_addb_flag: 0,
            sps_alf_flag: 0,
            sps_htdf_flag: 0,
            sps_rpl_flag: 0,
            sps_pocs_flag: 0,
            sps_dquant_flag: 0,
            sps_dra_flag: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            log2_sub_gop_length: 0,
            log2_ref_pic_gap_length: 0,
            max_num_tid0_ref_pics: 0,
            sps_max_dec_pic_buffering_minus1: 0,
            long_term_ref_pic_flag: 0,
            rpl1_same_as_rpl0_flag: 0,
            num_ref_pic_list_in_sps: [0; 2],
            rpls: std::array::from_fn(|_| {
                std::array::from_fn(|_| RefPicListStruct::default())
            }),
            picture_cropping_flag: 0,
            picture_crop_left_offset: 0,
            picture_crop_right_offset: 0,
            picture_crop_top_offset: 0,
            picture_crop_bottom_offset: 0,
            chroma_qp_table_struct: ChromaQpTable::default(),
            vui_parameters_present_flag: 0,
            vui_parameters: VUIParameters::default(),
        }
    }
}

/// `EVCParserPPS` (libavcodec/evc_ps.h).
#[derive(Debug, Clone, Default)]
struct EVCParserPPS {
    pps_pic_parameter_set_id: u8,
    pps_seq_parameter_set_id: u8,
    num_ref_idx_default_active_minus1: [u8; 2],
    additional_lt_poc_lsb_len: u8,
    rpl1_idx_present_flag: u8,
    single_tile_in_pic_flag: u8,
    num_tile_columns_minus1: u32,
    num_tile_rows_minus1: u32,
    uniform_tile_spacing_flag: u8,
    tile_column_width_minus1: [u32; EVC_MAX_TILE_COLUMNS as usize],
    tile_row_height_minus1: [u32; EVC_MAX_TILE_ROWS as usize],
    loop_filter_across_tiles_enabled_flag: u8,
    tile_offset_len_minus1: u32,
    tile_id_len_minus1: u8,
    explicit_tile_id_flag: u8,
    tile_id_val: [[u32; EVC_MAX_TILE_COLUMNS as usize]; EVC_MAX_TILE_ROWS as usize],
    pic_dra_enabled_flag: u8,
    pic_dra_aps_id: u8,
    arbitrary_slice_present_flag: u8,
    constrained_intra_pred_flag: u8,
    cu_qp_delta_enabled_flag: u8,
    log2_cu_qp_delta_area_minus6: u32,
}

/// `EVCParamSets` (libavcodec/evc_ps.h). The C pointers are owned `Box`es;
/// `av_freep` + reassign maps to `Option` replacement.
#[derive(Debug, Clone)]
struct EVCParamSets {
    sps: [Option<Box<EVCParserSPS>>; EVC_MAX_SPS_COUNT as usize],
    pps: [Option<Box<EVCParserPPS>>; EVC_MAX_PPS_COUNT as usize],
}

impl Default for EVCParamSets {
    fn default() -> Self {
        Self {
            sps: std::array::from_fn(|_| None),
            pps: std::array::from_fn(|_| None),
        }
    }
}

// ---------------------------------------------------------------------------
// libavcodec/evc_parse.h — slice-header / POC structures
// ---------------------------------------------------------------------------

/// `EVCParserSliceHeader` (libavcodec/evc_parse.h).
#[derive(Debug, Clone)]
struct EVCParserSliceHeader {
    slice_pic_parameter_set_id: u8,
    single_tile_in_slice_flag: u8,
    first_tile_id: u8,
    arbitrary_slice_flag: u8,
    last_tile_id: u8,
    num_remaining_tiles_in_slice_minus1: u32,
    delta_tile_id_minus1: [u16; EVC_MAX_TILE_ROWS as usize * EVC_MAX_TILE_COLUMNS as usize],
    slice_type: u8,
    no_output_of_prior_pics_flag: u8,
    mmvd_group_enable_flag: u8,
    slice_alf_enabled_flag: u8,
    slice_alf_luma_aps_id: u8,
    slice_alf_map_flag: u8,
    slice_alf_chroma_idc: u8,
    slice_alf_chroma_aps_id: u8,
    slice_alf_chroma_map_flag: u8,
    slice_alf_chroma2_aps_id: u8,
    slice_alf_chroma2_map_flag: u8,
    slice_pic_order_cnt_lsb: u16,
}

impl Default for EVCParserSliceHeader {
    fn default() -> Self {
        Self {
            slice_pic_parameter_set_id: 0,
            single_tile_in_slice_flag: 0,
            first_tile_id: 0,
            arbitrary_slice_flag: 0,
            last_tile_id: 0,
            num_remaining_tiles_in_slice_minus1: 0,
            delta_tile_id_minus1: [0; EVC_MAX_TILE_ROWS as usize * EVC_MAX_TILE_COLUMNS as usize],
            slice_type: 0,
            no_output_of_prior_pics_flag: 0,
            mmvd_group_enable_flag: 0,
            slice_alf_enabled_flag: 0,
            slice_alf_luma_aps_id: 0,
            slice_alf_map_flag: 0,
            slice_alf_chroma_idc: 0,
            slice_alf_chroma_aps_id: 0,
            slice_alf_chroma_map_flag: 0,
            slice_alf_chroma2_aps_id: 0,
            slice_alf_chroma2_map_flag: 0,
            slice_pic_order_cnt_lsb: 0,
        }
    }
}

/// `EVCParserPoc` (libavcodec/evc_parse.h).
#[derive(Debug, Clone, Default)]
#[allow(non_snake_case)] // C field names kept verbatim
struct EVCParserPoc {
    /// picture order count of the current picture
    PicOrderCntVal: i32,
    /// the picture order count of the previous Tid0 picture
    prevPicOrderCntVal: i32,
    /// the decoding order count of the previous picture
    DocOffset: i32,
}

// ---------------------------------------------------------------------------
// Exp-Golomb helpers with C's integer-conversion semantics
// ---------------------------------------------------------------------------

/// C `unsigned x = get_ue_golomb(gb);` — the `int` result (including the
/// `AVERROR_INVALIDDATA` sentinel) is converted to `u32` like C, *before*
/// any range check.
#[inline]
fn ue_golomb_u32(gb: &mut GetBitContext) -> u32 {
    get_ue_golomb(gb).unwrap_or_else(|e| e) as u32
}

/// C `uint8_t f = get_ue_golomb(gb);` — the `int` result (including the
/// `AVERROR_INVALIDDATA` sentinel) is truncated to `u8` like C, *before*
/// any range check.
#[inline]
fn ue_golomb_u8(gb: &mut GetBitContext) -> u8 {
    get_ue_golomb(gb).unwrap_or_else(|e| e) as u8
}

/// C `get_se_golomb_long(gb)` (libavcodec/golomb.h):
/// `unsigned buf = get_ue_golomb_long(gb); int sign = (buf & 1) - 1;
/// return ((buf >> 1) ^ sign) + 1;`
///
/// Kept in `u32` so the logical shift matches C for `buf >= 2^31` (the
/// `rustmpeg-bitstream` convenience wrapper casts to `i32` first, which
/// would arithmetic-shift instead).
#[inline]
fn get_se_golomb_long_c(gb: &mut GetBitContext) -> i32 {
    let buf = get_ue_golomb_long(gb);
    let sign = (buf & 1).wrapping_sub(1);
    ((buf >> 1) ^ sign).wrapping_add(1) as i32
}

// ---------------------------------------------------------------------------
// libavcodec/evc_ps.c
// ---------------------------------------------------------------------------

/// `static int ref_pic_list_struct(const EVCParserSPS *sps, GetBitContext *gb,
///                                 RefPicListStruct *rpl)` (libavcodec/evc_ps.c).
///
/// Only `sps->sps_max_dec_pic_buffering_minus1` is read; it is passed by
/// value so the caller can mutably borrow `sps->rpls` (the C `const`
/// pointer aliases the same struct).
fn ref_pic_list_struct(
    sps_max_dec_pic_buffering_minus1: u32,
    gb: &mut GetBitContext,
    rpl: &mut RefPicListStruct,
) -> i32 {
    let mut delta_poc_st: u32;
    let mut strp_entry_sign_flag: u32 = 0;
    rpl.ref_pic_num = get_ue_golomb_long(gb);

    if rpl.ref_pic_num > sps_max_dec_pic_buffering_minus1 {
        return AVERROR_INVALIDDATA;
    }

    if rpl.ref_pic_num > 0 {
        delta_poc_st = get_ue_golomb_long(gb);

        rpl.ref_pics[0] = delta_poc_st;
        if rpl.ref_pics[0] != 0 {
            strp_entry_sign_flag = gb.get_bits(1);

            rpl.ref_pics[0] =
                rpl.ref_pics[0].wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1));
        }
    }

    let mut i: usize = 1;
    while i < rpl.ref_pic_num as usize {
        delta_poc_st = get_ue_golomb_long(gb);
        if delta_poc_st != 0 {
            strp_entry_sign_flag = gb.get_bits(1);
        }
        rpl.ref_pics[i] = rpl.ref_pics[i - 1]
            .wrapping_add(delta_poc_st.wrapping_mul(1u32.wrapping_sub(strp_entry_sign_flag << 1)));
        i += 1;
    }

    0
}

/// `static int hrd_parameters(GetBitContext *gb, HRDParameters *hrd)`
/// (libavcodec/evc_ps.c).
fn hrd_parameters(gb: &mut GetBitContext, hrd: &mut HRDParameters) -> i32 {
    hrd.cpb_cnt_minus1 = get_ue_golomb_31(gb) as u8;
    if hrd.cpb_cnt_minus1 as usize >= hrd.cpb_size_value_minus1.len() {
        return AVERROR_INVALIDDATA;
    }

    hrd.bit_rate_scale = gb.get_bits(4) as u8;
    hrd.cpb_size_scale = gb.get_bits(4) as u8;
    let mut sched_sel_idx: usize = 0;
    while sched_sel_idx <= hrd.cpb_cnt_minus1 as usize {
        hrd.bit_rate_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cpb_size_value_minus1[sched_sel_idx] = get_ue_golomb_long(gb);
        hrd.cbr_flag[sched_sel_idx] = gb.get_bits(1) as u8;
        sched_sel_idx += 1;
    }
    hrd.initial_cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.cpb_removal_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.dpb_output_delay_length_minus1 = gb.get_bits(5) as u8;
    hrd.time_offset_length = gb.get_bits(5) as u8;

    0
}

/// `static int vui_parameters(GetBitContext *gb, VUIParameters *vui)`
/// (libavcodec/evc_ps.c).
fn vui_parameters(gb: &mut GetBitContext, vui: &mut VUIParameters) -> i32 {
    vui.aspect_ratio_info_present_flag = gb.get_bits(1) as u8;
    if vui.aspect_ratio_info_present_flag != 0 {
        vui.aspect_ratio_idc = gb.get_bits(8) as u8;
        if u32::from(vui.aspect_ratio_idc) == EXTENDED_SAR {
            vui.sar_width = gb.get_bits(16) as u16;
            vui.sar_height = gb.get_bits(16) as u16;
        }
    }
    vui.overscan_info_present_flag = gb.get_bits(1) as u8;
    if vui.overscan_info_present_flag != 0 {
        vui.overscan_appropriate_flag = gb.get_bits(1) as u8;
    }
    vui.video_signal_type_present_flag = gb.get_bits(1) as u8;
    if vui.video_signal_type_present_flag != 0 {
        vui.video_format = gb.get_bits(3) as u8;
        vui.video_full_range_flag = gb.get_bits(1) as u8;
        vui.colour_description_present_flag = gb.get_bits(1) as u8;
        if vui.colour_description_present_flag != 0 {
            vui.colour_primaries = gb.get_bits(8) as u8;
            vui.transfer_characteristics = gb.get_bits(8) as u8;
            vui.matrix_coefficients = gb.get_bits(8) as u8;
        }
    }
    vui.chroma_loc_info_present_flag = gb.get_bits(1) as u8;
    if vui.chroma_loc_info_present_flag != 0 {
        vui.chroma_sample_loc_type_top_field = get_ue_golomb_31(gb) as u8;
        vui.chroma_sample_loc_type_bottom_field = get_ue_golomb_31(gb) as u8;
    }
    vui.neutral_chroma_indication_flag = gb.get_bits(1) as u8;

    vui.field_seq_flag = gb.get_bits(1) as u8;

    vui.timing_info_present_flag = gb.get_bits(1) as u8;
    if vui.timing_info_present_flag != 0 {
        vui.num_units_in_tick = gb.get_bits_long(32);
        vui.time_scale = gb.get_bits_long(32);
        vui.fixed_pic_rate_flag = gb.get_bits(1) as u8;
    }
    vui.nal_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.nal_hrd_parameters_present_flag != 0 {
        let ret = hrd_parameters(gb, &mut vui.hrd_parameters);
        if ret < 0 {
            return ret;
        }
    }

    vui.vcl_hrd_parameters_present_flag = gb.get_bits(1) as u8;
    if vui.vcl_hrd_parameters_present_flag != 0 {
        let ret = hrd_parameters(gb, &mut vui.hrd_parameters);
        if ret < 0 {
            return ret;
        }
    }
    if vui.nal_hrd_parameters_present_flag != 0 || vui.vcl_hrd_parameters_present_flag != 0 {
        vui.low_delay_hrd_flag = gb.get_bits(1) as u8;
    }
    vui.pic_struct_present_flag = gb.get_bits(1) as u8;
    vui.bitstream_restriction_flag = gb.get_bits(1) as u8;
    if vui.bitstream_restriction_flag != 0 {
        vui.motion_vectors_over_pic_boundaries_flag = gb.get_bits(1) as u8;
        vui.max_bytes_per_pic_denom = get_ue_golomb_31(gb) as u8;
        vui.max_bits_per_mb_denom = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_horizontal = get_ue_golomb_31(gb) as u8;
        vui.log2_max_mv_length_vertical = get_ue_golomb_31(gb) as u8;
        vui.num_reorder_pics = get_ue_golomb_long(gb);
        vui.max_dec_pic_buffering = get_ue_golomb_long(gb);
    }

    0
}

/// `int ff_evc_parse_sps(GetBitContext *gb, EVCParamSets *ps)`
/// (libavcodec/evc_ps.c).
fn ff_evc_parse_sps(gb: &mut GetBitContext, ps: &mut EVCParamSets) -> i32 {
    let sps_seq_parameter_set_id = ue_golomb_u32(gb);
    if sps_seq_parameter_set_id >= EVC_MAX_SPS_COUNT {
        return AVERROR_INVALIDDATA;
    }

    // av_mallocz(sizeof(*sps))
    let mut sps = Box::new(EVCParserSPS::default());

    sps.sps_seq_parameter_set_id = sps_seq_parameter_set_id as u8;

    // the Baseline profile is indicated by profile_idc equal to 0
    // the Main profile is indicated by profile_idc equal to 1
    sps.profile_idc = gb.get_bits(8) as u8;

    sps.level_idc = gb.get_bits(8) as u8;

    gb.skip_bits_long(32); /* skip toolset_idc_h */
    gb.skip_bits_long(32); /* skip toolset_idc_l */

    // 0 - monochrome
    // 1 - 4:2:0
    // 2 - 4:2:2
    // 3 - 4:4:4
    sps.chroma_format_idc = get_ue_golomb_31(gb) as u8;
    if sps.chroma_format_idc > 3 {
        return AVERROR_INVALIDDATA; // goto fail
    }

    sps.pic_width_in_luma_samples = get_ue_golomb_long(gb);
    sps.pic_height_in_luma_samples = get_ue_golomb_long(gb);

    sps.bit_depth_luma_minus8 = get_ue_golomb_31(gb) as u8;
    sps.bit_depth_chroma_minus8 = get_ue_golomb_31(gb) as u8;

    sps.sps_btt_flag = gb.get_bits1() as u8;
    if sps.sps_btt_flag != 0 {
        sps.log2_ctu_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_min_cb_size_minus2 = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_14_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_ctu_max_tt_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_min_cb_min_tt_cb_size_minus2 = get_ue_golomb_long(gb);
    }

    sps.sps_suco_flag = gb.get_bits1() as u8;
    if sps.sps_suco_flag != 0 {
        sps.log2_diff_ctu_size_max_suco_cb_size = get_ue_golomb_long(gb);
        sps.log2_diff_max_suco_min_suco_cb_size = get_ue_golomb_long(gb);
    }

    sps.sps_admvp_flag = gb.get_bits1() as u8;
    if sps.sps_admvp_flag != 0 {
        sps.sps_affine_flag = gb.get_bits1() as u8;
        sps.sps_amvr_flag = gb.get_bits1() as u8;
        sps.sps_dmvr_flag = gb.get_bits1() as u8;
        sps.sps_mmvd_flag = gb.get_bits1() as u8;
        sps.sps_hmvp_flag = gb.get_bits1() as u8;
    }

    sps.sps_eipd_flag = gb.get_bits1() as u8;
    if sps.sps_eipd_flag != 0 {
        sps.sps_ibc_flag = gb.get_bits1() as u8;
        if sps.sps_ibc_flag != 0 {
            sps.log2_max_ibc_cand_size_minus2 = get_ue_golomb(gb).unwrap_or_else(|e| e) as u32;
        }
    }

    sps.sps_cm_init_flag = gb.get_bits1() as u8;
    if sps.sps_cm_init_flag != 0 {
        sps.sps_adcc_flag = gb.get_bits1() as u8;
    }

    sps.sps_iqt_flag = gb.get_bits1() as u8;
    if sps.sps_iqt_flag != 0 {
        sps.sps_ats_flag = gb.get_bits1() as u8;
    }

    sps.sps_addb_flag = gb.get_bits1() as u8;
    sps.sps_alf_flag = gb.get_bits1() as u8;
    sps.sps_htdf_flag = gb.get_bits1() as u8;
    sps.sps_rpl_flag = gb.get_bits1() as u8;
    sps.sps_pocs_flag = gb.get_bits1() as u8;
    sps.sps_dquant_flag = gb.get_bits1() as u8;
    sps.sps_dra_flag = gb.get_bits1() as u8;

    if sps.sps_pocs_flag != 0 {
        sps.log2_max_pic_order_cnt_lsb_minus4 = ue_golomb_u32(gb);
        if sps.log2_max_pic_order_cnt_lsb_minus4 > 12 {
            return AVERROR_INVALIDDATA; // goto fail
        }
    }

    if sps.sps_pocs_flag == 0 || sps.sps_rpl_flag == 0 {
        sps.log2_sub_gop_length = ue_golomb_u32(gb);
        if sps.log2_sub_gop_length > 5 {
            return AVERROR_INVALIDDATA; // goto fail
        }
        if sps.log2_sub_gop_length == 0 {
            sps.log2_ref_pic_gap_length = ue_golomb_u32(gb);
        }
    }

    if sps.sps_rpl_flag == 0 {
        sps.max_num_tid0_ref_pics = get_ue_golomb_31(gb) as u8;
    } else {
        sps.sps_max_dec_pic_buffering_minus1 = get_ue_golomb_long(gb);
        if sps.sps_max_dec_pic_buffering_minus1 > 16 - 1 {
            return AVERROR_INVALIDDATA; // goto fail
        }
        sps.long_term_ref_pic_flag = gb.get_bits1() as u8;
        sps.rpl1_same_as_rpl0_flag = gb.get_bits1() as u8;
        sps.num_ref_pic_list_in_sps[0] = ue_golomb_u8(gb);

        if sps.num_ref_pic_list_in_sps[0] >= EVC_MAX_NUM_RPLS as u8 {
            return AVERROR_INVALIDDATA; // goto fail
        }

        let mut i: usize = 0;
        while i < sps.num_ref_pic_list_in_sps[0] as usize {
            let ret = ref_pic_list_struct(
                sps.sps_max_dec_pic_buffering_minus1,
                gb,
                &mut sps.rpls[0][i],
            );
            if ret < 0 {
                return ret; // goto fail
            }
            i += 1;
        }

        if sps.rpl1_same_as_rpl0_flag == 0 {
            sps.num_ref_pic_list_in_sps[1] = ue_golomb_u8(gb);
            if sps.num_ref_pic_list_in_sps[1] >= EVC_MAX_NUM_RPLS as u8 {
                return AVERROR_INVALIDDATA; // goto fail
            }
            let mut i: usize = 0;
            while i < sps.num_ref_pic_list_in_sps[1] as usize {
                let ret = ref_pic_list_struct(
                    sps.sps_max_dec_pic_buffering_minus1,
                    gb,
                    &mut sps.rpls[1][i],
                );
                if ret < 0 {
                    return ret; // goto fail
                }
                i += 1;
            }
        }
    }

    sps.picture_cropping_flag = gb.get_bits1() as u8;

    if sps.picture_cropping_flag != 0 {
        sps.picture_crop_left_offset = get_ue_golomb_long(gb);
        sps.picture_crop_right_offset = get_ue_golomb_long(gb);
        sps.picture_crop_top_offset = get_ue_golomb_long(gb);
        sps.picture_crop_bottom_offset = get_ue_golomb_long(gb);
    }

    if sps.chroma_format_idc != 0 {
        sps.chroma_qp_table_struct.chroma_qp_table_present_flag = gb.get_bits1() as u8;

        if sps.chroma_qp_table_struct.chroma_qp_table_present_flag != 0 {
            sps.chroma_qp_table_struct.same_qp_table_for_chroma = gb.get_bits1() as u8;
            sps.chroma_qp_table_struct.global_offset_flag = gb.get_bits1() as u8;
            let n = if sps.chroma_qp_table_struct.same_qp_table_for_chroma != 0 {
                1
            } else {
                2
            };
            let mut i: usize = 0;
            while i < n {
                sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] = ue_golomb_u8(gb);
                if sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i]
                    >= EVC_MAX_QP_TABLE_SIZE as u8
                {
                    return AVERROR_INVALIDDATA; // goto fail
                }
                let mut j: usize = 0;
                while j <= sps.chroma_qp_table_struct.num_points_in_qp_table_minus1[i] as usize {
                    sps.chroma_qp_table_struct.delta_qp_in_val_minus1[i][j] = gb.get_bits(6) as u8;
                    sps.chroma_qp_table_struct.delta_qp_out_val[i][j] = get_se_golomb_long_c(gb);
                    j += 1;
                }
                i += 1;
            }
        }
    }

    sps.vui_parameters_present_flag = gb.get_bits1() as u8;
    if sps.vui_parameters_present_flag != 0 {
        let ret = vui_parameters(gb, &mut sps.vui_parameters);
        if ret < 0 {
            return ret; // goto fail
        }
    }

    // @note
    // If necessary, add the missing fields to the EVCParserSPS structure
    // and then extend parser implementation

    // av_freep(&ps->sps[id]); ps->sps[id] = sps;
    ps.sps[sps_seq_parameter_set_id as usize] = Some(sps);

    0
}

/// `int ff_evc_parse_pps(GetBitContext *gb, EVCParamSets *ps)`
/// (libavcodec/evc_ps.c).
fn ff_evc_parse_pps(gb: &mut GetBitContext, ps: &mut EVCParamSets) -> i32 {
    let pps_pic_parameter_set_id = ue_golomb_u32(gb);
    if pps_pic_parameter_set_id >= EVC_MAX_PPS_COUNT {
        return AVERROR_INVALIDDATA;
    }

    // av_mallocz(sizeof(*pps))
    let mut pps = Box::new(EVCParserPPS::default());

    pps.pps_pic_parameter_set_id = pps_pic_parameter_set_id as u8;

    pps.pps_seq_parameter_set_id = ue_golomb_u8(gb);
    if pps.pps_seq_parameter_set_id >= EVC_MAX_SPS_COUNT as u8 {
        return AVERROR_INVALIDDATA; // goto fail
    }

    pps.num_ref_idx_default_active_minus1[0] = ue_golomb_u8(gb);
    pps.num_ref_idx_default_active_minus1[1] = ue_golomb_u8(gb);
    pps.additional_lt_poc_lsb_len = ue_golomb_u8(gb);
    pps.rpl1_idx_present_flag = gb.get_bits1() as u8;
    pps.single_tile_in_pic_flag = gb.get_bits1() as u8;

    if pps.single_tile_in_pic_flag == 0 {
        pps.num_tile_columns_minus1 = ue_golomb_u32(gb);
        pps.num_tile_rows_minus1 = ue_golomb_u32(gb);
        if pps.num_tile_columns_minus1 >= EVC_MAX_TILE_COLUMNS
            || pps.num_tile_rows_minus1 >= EVC_MAX_TILE_ROWS
        {
            return AVERROR_INVALIDDATA; // goto fail
        }
        pps.uniform_tile_spacing_flag = gb.get_bits1() as u8;

        if pps.uniform_tile_spacing_flag == 0 {
            let mut i: usize = 0;
            while i < pps.num_tile_columns_minus1 as usize {
                pps.tile_column_width_minus1[i] = ue_golomb_u32(gb);
                i += 1;
            }
            let mut i: usize = 0;
            while i < pps.num_tile_rows_minus1 as usize {
                pps.tile_row_height_minus1[i] = ue_golomb_u32(gb);
                i += 1;
            }
        }
        pps.loop_filter_across_tiles_enabled_flag = gb.get_bits1() as u8;
        pps.tile_offset_len_minus1 = ue_golomb_u32(gb);
    }

    pps.tile_id_len_minus1 = ue_golomb_u8(gb);
    if pps.tile_id_len_minus1 > 15 {
        return AVERROR_INVALIDDATA; // goto fail
    }
    pps.explicit_tile_id_flag = gb.get_bits1() as u8;

    if pps.explicit_tile_id_flag != 0 {
        let mut i: usize = 0;
        while i <= pps.num_tile_rows_minus1 as usize {
            let mut j: usize = 0;
            while j <= pps.num_tile_columns_minus1 as usize {
                pps.tile_id_val[i][j] = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1);
                j += 1;
            }
            i += 1;
        }
    }

    pps.pic_dra_enabled_flag = 0;
    pps.pic_dra_enabled_flag = gb.get_bits1() as u8;

    if pps.pic_dra_enabled_flag != 0 {
        pps.pic_dra_aps_id = gb.get_bits(5) as u8;
    }

    pps.arbitrary_slice_present_flag = gb.get_bits1() as u8;
    pps.constrained_intra_pred_flag = gb.get_bits1() as u8;
    pps.cu_qp_delta_enabled_flag = gb.get_bits1() as u8;

    if pps.cu_qp_delta_enabled_flag != 0 {
        pps.log2_cu_qp_delta_area_minus6 = ue_golomb_u32(gb);
    }

    // av_freep(&ps->pps[id]); ps->pps[id] = pps;
    ps.pps[pps_pic_parameter_set_id as usize] = Some(pps);

    0
}

/// `void ff_evc_ps_free(EVCParamSets *ps)` (libavcodec/evc_ps.c).
fn ff_evc_ps_free(ps: &mut EVCParamSets) {
    for sps in &mut ps.sps {
        *sps = None;
    }
    for pps in &mut ps.pps {
        *pps = None;
    }
}

// ---------------------------------------------------------------------------
// libavcodec/evc_parse.c
// ---------------------------------------------------------------------------

/// `int ff_evc_parse_slice_header(GetBitContext *gb, EVCParserSliceHeader *sh,
///                                const EVCParamSets *ps, enum EVCNALUnitType nalu_type)`
/// (libavcodec/evc_parse.c).
fn ff_evc_parse_slice_header(
    gb: &mut GetBitContext,
    sh: &mut EVCParserSliceHeader,
    ps: &EVCParamSets,
    nalu_type: i32,
) -> i32 {
    let slice_pic_parameter_set_id = get_ue_golomb_31(gb);
    if slice_pic_parameter_set_id >= EVC_MAX_PPS_COUNT as i32 {
        return AVERROR_INVALIDDATA;
    }

    let pps = match &ps.pps[slice_pic_parameter_set_id as usize] {
        Some(p) => p,
        None => return AVERROR_INVALIDDATA,
    };
    let sps = match &ps.sps[pps.pps_seq_parameter_set_id as usize] {
        Some(s) => s,
        None => return AVERROR_INVALIDDATA,
    };

    // memset(sh, 0, sizeof(*sh))
    *sh = EVCParserSliceHeader::default();
    sh.slice_pic_parameter_set_id = slice_pic_parameter_set_id as u8;

    if pps.single_tile_in_pic_flag == 0 {
        sh.single_tile_in_slice_flag = gb.get_bits1() as u8;
        sh.first_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
    } else {
        sh.single_tile_in_slice_flag = 1;
    }

    if sh.single_tile_in_slice_flag == 0 {
        if pps.arbitrary_slice_present_flag != 0 {
            sh.arbitrary_slice_flag = gb.get_bits1() as u8;
        }

        if sh.arbitrary_slice_flag == 0 {
            sh.last_tile_id = gb.get_bits(pps.tile_id_len_minus1 as i32 + 1) as u8;
        } else {
            let num_remaining_tiles_in_slice_minus1 = get_ue_golomb_long(gb);
            if num_remaining_tiles_in_slice_minus1
                > (EVC_MAX_TILE_ROWS * EVC_MAX_TILE_COLUMNS - 2) as u32
            {
                return AVERROR_INVALIDDATA;
            }

            let num_tiles_in_slice = num_remaining_tiles_in_slice_minus1 as i32 + 2;
            sh.num_remaining_tiles_in_slice_minus1 = num_remaining_tiles_in_slice_minus1;
            let mut i: usize = 0;
            while i < (num_tiles_in_slice - 1) as usize {
                sh.delta_tile_id_minus1[i] = get_ue_golomb_long(gb) as u16;
                i += 1;
            }
        }
    }

    sh.slice_type = get_ue_golomb_31(gb) as u8;

    if nalu_type == EVC_IDR_NUT {
        sh.no_output_of_prior_pics_flag = gb.get_bits1() as u8;
    }

    if sps.sps_mmvd_flag != 0
        && (sh.slice_type == EVC_SLICE_TYPE_B as u8 || sh.slice_type == EVC_SLICE_TYPE_P as u8)
    {
        sh.mmvd_group_enable_flag = gb.get_bits1() as u8;
    } else {
        sh.mmvd_group_enable_flag = 0;
    }

    if sps.sps_alf_flag != 0 {
        let chroma_array_type: i32 = i32::from(sps.chroma_format_idc);

        sh.slice_alf_enabled_flag = gb.get_bits1() as u8;

        if sh.slice_alf_enabled_flag != 0 {
            sh.slice_alf_luma_aps_id = gb.get_bits(5) as u8;
            sh.slice_alf_map_flag = gb.get_bits1() as u8;
            sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;

            if (chroma_array_type == 1 || chroma_array_type == 2) && sh.slice_alf_chroma_idc > 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
            }
        }
        if chroma_array_type == 3 {
            let slice_chroma_alf_enabled_flag: i32;
            let slice_chroma2_alf_enabled_flag: i32;

            if sh.slice_alf_chroma_idc == 1 {
                // @see ISO_IEC_23094-1 (7.4.5)
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 0;
            } else if sh.slice_alf_chroma_idc == 2 {
                slice_chroma_alf_enabled_flag = 0;
                slice_chroma2_alf_enabled_flag = 1;
            } else if sh.slice_alf_chroma_idc == 3 {
                slice_chroma_alf_enabled_flag = 1;
                slice_chroma2_alf_enabled_flag = 1;
            } else {
                slice_chroma_alf_enabled_flag = 0;
                slice_chroma2_alf_enabled_flag = 0;
            }

            if sh.slice_alf_enabled_flag == 0 {
                sh.slice_alf_chroma_idc = gb.get_bits(2) as u8;
            }

            if slice_chroma_alf_enabled_flag != 0 {
                sh.slice_alf_chroma_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma_map_flag = gb.get_bits1() as u8;
            }

            if slice_chroma2_alf_enabled_flag != 0 {
                sh.slice_alf_chroma2_aps_id = gb.get_bits(5) as u8;
                sh.slice_alf_chroma2_map_flag = gb.get_bits1() as u8;
            }
        }
    }

    if nalu_type != EVC_IDR_NUT {
        if sps.sps_pocs_flag != 0 {
            sh.slice_pic_order_cnt_lsb =
                gb.get_bits(sps.log2_max_pic_order_cnt_lsb_minus4 as i32 + 4) as u16;
        }
    }

    // @note
    // If necessary, add the missing fields to the EVCParserSliceHeader structure
    // and then extend parser implementation

    0
}

/// `int ff_evc_derive_poc(const EVCParamSets *ps, const EVCParserSliceHeader *sh,
///                         EVCParserPoc *poc, enum EVCNALUnitType nalu_type, int tid)`
/// (libavcodec/evc_parse.c).
fn ff_evc_derive_poc(
    ps: &EVCParamSets,
    sh: &EVCParserSliceHeader,
    poc: &mut EVCParserPoc,
    nalu_type: i32,
    tid: i32,
) -> i32 {
    let pps = match &ps.pps[sh.slice_pic_parameter_set_id as usize] {
        Some(p) => p,
        None => return AVERROR_INVALIDDATA,
    };
    let sps = match &ps.sps[pps.pps_seq_parameter_set_id as usize] {
        Some(s) => s,
        None => return AVERROR_INVALIDDATA,
    };

    if sps.sps_pocs_flag != 0 {
        let pic_order_cnt_msb: i32;
        poc.prevPicOrderCntVal = poc.PicOrderCntVal;

        if nalu_type == EVC_IDR_NUT {
            pic_order_cnt_msb = 0;
        } else {
            let max_pic_order_cnt_lsb: i32 = 1 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
            let prev_pic_order_cnt_lsb: i32 =
                poc.PicOrderCntVal & (max_pic_order_cnt_lsb - 1);
            let prev_pic_order_cnt_msb: i32 = poc.PicOrderCntVal - prev_pic_order_cnt_lsb;

            let slice_lsb: i32 = i32::from(sh.slice_pic_order_cnt_lsb);
            if slice_lsb < prev_pic_order_cnt_lsb
                && (prev_pic_order_cnt_lsb - slice_lsb) >= (max_pic_order_cnt_lsb / 2)
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb + max_pic_order_cnt_lsb;
            } else if slice_lsb > prev_pic_order_cnt_lsb
                && (slice_lsb - prev_pic_order_cnt_lsb) > (max_pic_order_cnt_lsb / 2)
            {
                pic_order_cnt_msb = prev_pic_order_cnt_msb - max_pic_order_cnt_lsb;
            } else {
                pic_order_cnt_msb = prev_pic_order_cnt_msb;
            }
        }
        poc.PicOrderCntVal = pic_order_cnt_msb + i32::from(sh.slice_pic_order_cnt_lsb);
    } else {
        if nalu_type == EVC_IDR_NUT {
            poc.PicOrderCntVal = 0;
            poc.DocOffset = -1;
        } else {
            let sub_gop_length: i32 = 1 << sps.log2_sub_gop_length;

            if tid > if sub_gop_length > 1 {
                1 + av_log2((sub_gop_length - 1) as u32)
            } else {
                0
            } {
                return AVERROR_INVALIDDATA;
            }

            if tid == 0 {
                poc.PicOrderCntVal = poc.prevPicOrderCntVal + sub_gop_length;
                poc.DocOffset = 0;
                poc.prevPicOrderCntVal = poc.PicOrderCntVal;
            } else {
                let poc_offset: i32;
                let prev_doc_offset: i32 = poc.DocOffset;

                poc.DocOffset = (prev_doc_offset + 1) % sub_gop_length;
                let mut expected_temporal_id;
                if poc.DocOffset == 0 {
                    poc.prevPicOrderCntVal += sub_gop_length;
                    expected_temporal_id = 0;
                } else {
                    expected_temporal_id = 1 + av_log2(poc.DocOffset as u32);
                }

                while tid != expected_temporal_id {
                    poc.DocOffset = (poc.DocOffset + 1) % sub_gop_length;
                    expected_temporal_id = if poc.DocOffset == 0 {
                        0
                    } else {
                        1 + av_log2(poc.DocOffset as u32)
                    };
                }
                poc_offset = (i32::from(sub_gop_length) as f64
                    * ((2.0 * f64::from(poc.DocOffset) + 1.0) / (1i32 << tid) as f64 - 2.0))
                    as i32;
                poc.PicOrderCntVal = poc.prevPicOrderCntVal + poc_offset;
            }
        }
    }

    0
}

// ---------------------------------------------------------------------------
// AVPacket ownership helpers (libavcodec/packet.c subset)
// ---------------------------------------------------------------------------

/// C `get_packet_defaults()`: a zeroed packet with `pts`/`dts` =
/// `AV_NOPTS_VALUE`, `pos` = -1, `time_base` = {0, 1}.
fn packet_defaults() -> AVPacket {
    let mut pkt = AVPacket::default();
    pkt.pts = AV_NOPTS_VALUE;
    pkt.dts = AV_NOPTS_VALUE;
    pkt.pos = -1;
    pkt.time_base = AVRational::new(0, 1);
    pkt
}

/// C `av_packet_unref()`.
fn av_packet_unref(pkt: &mut AVPacket) {
    *pkt = packet_defaults();
}

/// C `av_packet_move_ref(dst, src)`.
fn av_packet_move_ref(dst: &mut AVPacket, src: &mut AVPacket) {
    *dst = std::mem::replace(src, packet_defaults());
}

/// C `av_packet_ref(dst, src)` (the deep side-data copy of
/// `av_packet_copy_props` is a `Vec` clone; `opaque_ref` is not modelled;
/// the `AVERROR(ENOMEM)` failure path is not representable).
fn av_packet_ref(dst: &mut AVPacket, src: &AVPacket) -> i32 {
    let mut d = AVPacket {
        buf: src.buf.clone(),
        offset: src.offset,
        pts: src.pts,
        dts: src.dts,
        duration: src.duration,
        stream_index: src.stream_index,
        flags: src.flags,
        pos: src.pos,
        time_base: src.time_base,
        side_data: src.side_data.clone(),
    };
    if d.buf.is_none() && !src.data().is_empty() {
        // C: packet_alloc + memcpy when src has no buffer
        d.buf = Some(AVBuffer::from_bytes(src.data()));
        d.offset = 0;
    }
    *dst = d;
    0
}

/// C `av_packet_make_refcounted()`.
fn av_packet_make_refcounted(pkt: &mut AVPacket) -> i32 {
    if pkt.buf.is_some() {
        return 0;
    }
    let data = pkt.data().to_vec();
    pkt.buf = Some(AVBuffer::from_bytes(&data));
    pkt.offset = 0;
    0
}

/// C `AVPACKET_IS_EMPTY(pkt)` (packet_internal.h):
/// `!(pkt)->data && !(pkt)->side_data_elems` — `data == NULL` iff `buf` is
/// `None` in the Rust model.
#[inline]
fn avpacket_is_empty(pkt: &AVPacket) -> bool {
    pkt.buf.is_none() && pkt.side_data.is_empty()
}

// ---------------------------------------------------------------------------
// libavcodec/bsf/evc_frame_merge.c
// ---------------------------------------------------------------------------

/// `static int end_of_access_unit_found(const EVCParamSets *ps,
///                                     const EVCParserSliceHeader *sh,
///                                     const EVCParserPoc *poc,
///                                     enum EVCNALUnitType nalu_type)`
/// (libavcodec/bsf/evc_frame_merge.c).
fn end_of_access_unit_found(
    ps: &EVCParamSets,
    sh: &EVCParserSliceHeader,
    poc: &EVCParserPoc,
    nalu_type: i32,
) -> i32 {
    let pps = ps.pps[sh.slice_pic_parameter_set_id as usize]
        .as_ref()
        .expect("av_assert0(sps && pps)");
    let sps = ps.sps[pps.pps_seq_parameter_set_id as usize]
        .as_ref()
        .expect("av_assert0(sps && pps)");

    if sps.profile_idc == 0 {
        // BASELINE profile
        if nalu_type == EVC_NOIDR_NUT || nalu_type == EVC_IDR_NUT {
            return 1;
        }
    } else {
        // MAIN profile
        if nalu_type == EVC_NOIDR_NUT {
            if poc.PicOrderCntVal != poc.prevPicOrderCntVal {
                return 1;
            }
        } else if nalu_type == EVC_IDR_NUT {
            return 1;
        }
    }
    0
}

/// `static int parse_nal_unit(AVBSFContext *bsf, const uint8_t *buf,
///                             int buf_size)` (libavcodec/bsf/evc_frame_merge.c).
///
/// `buf` is exactly the NAL unit (`buf_size` bytes); overreads read the
/// zeroed packet padding like C.
fn parse_nal_unit(
    ps: &mut EVCParamSets,
    poc: &mut EVCParserPoc,
    buf: &[u8],
    buf_size: i32,
) -> i32 {
    // err = init_get_bits8(&gb, buf, buf_size);
    let byte_size = if buf_size > i32::MAX / 8 || buf_size < 0 {
        -1
    } else {
        buf_size
    };
    let bit_size = byte_size.wrapping_mul(8);
    if bit_size >= i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE * 8 || bit_size < 0 {
        return AVERROR_INVALIDDATA;
    }
    let mut gb = GetBitContext::init_get_bits(buf);

    // @see ISO_IEC_23094-1_2020, 7.4.2.2 NAL unit header semantic
    // (Table 4 - NAL unit type codes and NAL unit type classes)
    // @see enum EVCNALUnitType in evc.h
    if gb.get_bits1() != 0 {
        // forbidden_zero_bit
        return AVERROR_INVALIDDATA;
    }

    let nalu_type = gb.get_bits(6) as i32 - 1;
    if nalu_type < EVC_NOIDR_NUT || nalu_type > EVC_UNSPEC_NUT62 {
        return AVERROR_INVALIDDATA;
    }

    let tid = gb.get_bits(3) as i32;
    gb.skip_bits(5); // nuh_reserved_zero_5bits
    gb.skip_bits1(); // nuh_extension_flag

    match nalu_type {
        EVC_SPS_NUT => {
            let err = ff_evc_parse_sps(&mut gb, ps);
            if err < 0 {
                return err;
            }
        }
        EVC_PPS_NUT => {
            let err = ff_evc_parse_pps(&mut gb, ps);
            if err < 0 {
                return err;
            }
        }
        EVC_IDR_NUT | EVC_NOIDR_NUT => {
            // Coded slice of a IDR or non-IDR picture
            let mut sh = EVCParserSliceHeader::default();
            let err = ff_evc_parse_slice_header(&mut gb, &mut sh, ps, nalu_type);
            if err < 0 {
                return err;
            }

            // POC (picture order count of the current picture) derivation
            // @see ISO/IEC_23094-1:2020(E) 8.3.1 Decoding process for picture order count
            let err = ff_evc_derive_poc(ps, &sh, poc, nalu_type, tid);
            if err < 0 {
                return err;
            }

            return end_of_access_unit_found(ps, &sh, poc, nalu_type);
        }
        EVC_SEI_NUT | EVC_APS_NUT | EVC_FD_NUT => {}
        _ => {}
    }

    0
}

/// `EVCFMergeContext` + `FFBSFContext` (libavcodec/bsf/evc_frame_merge.c +
/// libavcodec/bsf.c) collapsed into one struct.
#[derive(Debug)]
struct EvcFrameMerge {
    // FFBSFContext (AVBSFContext internal)
    eof: bool,
    bsf_buffer_pkt: AVPacket,
    // EVCFMergeContext (priv_data)
    in_pkt: AVPacket,
    /// `buffer_pkt`: holds the output packet properties between AUs.
    out_pkt: AVPacket,
    ps: EVCParamSets,
    poc: EVCParserPoc,
    /// `au_buffer.data` + `au_buffer.data_size` (the capacity is not
    /// observable; `av_fast_realloc` preserves the contents like `Vec`).
    au_buffer: Vec<u8>,
}

impl EvcFrameMerge {
    /// `evc_frame_merge_init` (+ `av_bsf_alloc`/`av_bsf_init`: the codec-id
    /// check always passes for `AV_CODEC_ID_EVC`).
    fn new() -> Self {
        Self {
            eof: false,
            bsf_buffer_pkt: packet_defaults(),
            in_pkt: packet_defaults(),
            out_pkt: packet_defaults(),
            ps: EVCParamSets::default(),
            poc: EVCParserPoc::default(),
            au_buffer: Vec::new(),
        }
    }

    /// `evc_frame_merge_flush` (not reached by the demuxer, which never
    /// calls `av_bsf_flush`; ported for completeness).
    #[allow(dead_code)]
    fn flush(&mut self) {
        ff_evc_ps_free(&mut self.ps);
        av_packet_unref(&mut self.in_pkt);
        av_packet_unref(&mut self.out_pkt);
        self.au_buffer.clear();
    }

    /// `evc_frame_merge_close` (reached through `av_bsf_free` in
    /// `evc_read_close`).
    #[allow(dead_code)]
    fn close(&mut self) {
        ff_evc_ps_free(&mut self.ps);
        self.au_buffer.clear();
    }

    /// C `av_bsf_send_packet(ctx, pkt)`.
    fn send_packet(&mut self, pkt: &mut AVPacket) -> i32 {
        if avpacket_is_empty(pkt) {
            av_packet_unref(pkt);
            self.eof = true;
            return 0;
        }

        if self.eof {
            // av_log(ctx, AV_LOG_ERROR, "A non-NULL packet sent after an EOF.\n");
            return averror(EINVAL);
        }

        if !avpacket_is_empty(&self.bsf_buffer_pkt) {
            return averror(EAGAIN);
        }

        let ret = av_packet_make_refcounted(pkt);
        if ret < 0 {
            return ret;
        }
        av_packet_move_ref(&mut self.bsf_buffer_pkt, pkt);

        0
    }

    /// C `ff_bsf_get_packet_ref(ctx, in)` (libavcodec/bsf.c) — the filter
    /// always drains into `EVCFMergeContext.in`, so the destination is
    /// `self.in_pkt` (C passes the pointer explicitly; the local borrow
    /// checker requires the method form).
    fn get_packet_ref(&mut self) -> i32 {
        if self.eof {
            return AVERROR_EOF;
        }

        if avpacket_is_empty(&self.bsf_buffer_pkt) {
            return averror(EAGAIN);
        }

        av_packet_move_ref(&mut self.in_pkt, &mut self.bsf_buffer_pkt);

        0
    }

    /// C `evc_frame_merge_filter(bsf, out)` (= `av_bsf_receive_packet`).
    fn receive_packet(&mut self, out: &mut AVPacket) -> i32 {
        let mut au_end_found = false;
        let mut err: i32 = 0;

        while !au_end_found {
            if self.in_pkt.size() == 0 {
                av_packet_unref(&mut self.in_pkt);
                err = self.get_packet_ref();
                if err < 0 {
                    if err == AVERROR_EOF && !self.au_buffer.is_empty() {
                        // C breaks the loop and falls into the success path,
                        // which resets err to 0 at the end.
                        err = 0;
                        break;
                    }
                    return err;
                }
                /* Buffer packets with timestamps (there should be at most one per AU)
                 * or any packet if buffer_pkt is empty. The latter is needed to
                 * passthrough positions in case there are no timestamps like with
                 * the raw EVC demuxer. */
                if self.out_pkt.buf.is_none()
                    || (self.in_pkt.pts != AV_NOPTS_VALUE && self.out_pkt.pts == AV_NOPTS_VALUE)
                {
                    err = av_packet_ref(&mut self.out_pkt, &self.in_pkt);
                    if err < 0 {
                        break;
                    }
                }
            }

            // Buffer size is not enough for buffer to store NAL unit 4-bytes prefix (length)
            if self.in_pkt.size() < EVC_NALU_LENGTH_PREFIX_SIZE as usize {
                return AVERROR_INVALIDDATA;
            }

            let nalu_size =
                evc_read_nal_unit_length(self.in_pkt.data(), EVC_NALU_LENGTH_PREFIX_SIZE);
            if nalu_size == 0 || nalu_size > i32::MAX as u32 {
                err = AVERROR_INVALIDDATA;
                break;
            }

            if self.in_pkt.size() < nalu_size as usize + EVC_NALU_LENGTH_PREFIX_SIZE as usize {
                err = AVERROR_INVALIDDATA;
                break;
            }

            err = parse_nal_unit(
                &mut self.ps,
                &mut self.poc,
                &self.in_pkt.data()[EVC_NALU_LENGTH_PREFIX_SIZE as usize..]
                    [..nalu_size as usize],
                nalu_size as i32,
            );
            if err < 0 {
                break;
            }
            au_end_found = err != 0;

            let nalu_size = nalu_size as usize + EVC_NALU_LENGTH_PREFIX_SIZE as usize;

            let data_size = self.au_buffer.len() + nalu_size;
            if data_size as u64 > i32::MAX as u64 - AV_INPUT_BUFFER_PADDING_SIZE as u64 {
                err = averror(ERANGE);
                break;
            }

            // av_fast_realloc + memcpy (Vec::extend_from_slice preserves
            // the contents exactly like the realloc path).
            self.au_buffer
                .extend_from_slice(&self.in_pkt.data()[..nalu_size]);

            // in->data += nalu_size; in->size -= nalu_size;
            self.in_pkt.offset += nalu_size;
        }

        if err < 0 {
            // end:
            av_packet_unref(&mut self.in_pkt);
            av_packet_unref(&mut self.out_pkt);
            self.au_buffer.clear();
            return err;
        }

        // success path
        av_packet_unref(&mut self.in_pkt);
        // data_size = ctx->au_buffer.data_size; ctx->au_buffer.data_size = 0;
        let au_data = std::mem::take(&mut self.au_buffer);
        // drop the data in buffer_pkt, if any, but keep the props
        // (av_buffer_unref(&buffer_pkt->buf))
        self.out_pkt.buf = None;
        self.out_pkt.offset = 0;
        // av_buffer_realloc(&buffer_pkt->buf, data_size + padding) +
        // av_packet_move_ref(out, buffer_pkt): the C packet carries
        // data_size + AV_INPUT_BUFFER_PADDING_SIZE zeroed bytes; the local
        // AVPacket model has no padding, so the buffer holds exactly
        // data_size bytes (overreads are zero-filled by the bit reader).
        let mut moved = std::mem::replace(&mut self.out_pkt, packet_defaults());
        moved.buf = Some(AVBuffer::from_bytes(&au_data));
        // memcpy(out->data, ctx->au_buffer.data, data_size) +
        // memset(out->data + data_size, 0, AV_INPUT_BUFFER_PADDING_SIZE)
        *out = moved;

        0
    }
}

// ---------------------------------------------------------------------------
// C AVIO emulation (libavformat/aviobuf.c subset)
// ---------------------------------------------------------------------------

/// C `avio_feof(s)` (libavformat/aviobuf.c): the sticky `eof_reached` flag
/// with its clear-and-refill semantics. The flag lives in the demuxer
/// because the local `AvioRead` trait has no such field; for a static
/// seekable source the refill re-sets the flag (the C `fill_buffer` calls
/// the protocol read again, which returns `AVERROR_EOF`).
fn c_avio_feof(io: &mut dyn AvioRead, eof_reached: &mut bool) -> bool {
    if *eof_reached {
        *eof_reached = false;
        // fill_buffer(): re-attempt the read. A file protocol returns
        // AVERROR_EOF at EOF, setting the flag again. If data appeared
        // (impossible for a static source), put the probed byte back.
        let pos = io.avio_tell();
        let mut b = [0u8; 1];
        match io.avio_read(&mut b) {
            Ok(0) | Err(_) => *eof_reached = true,
            Ok(_) => {
                let _ = io.avio_seek(pos, 0);
            }
        }
    }
    *eof_reached
}

/// C `avio_read(s, buf, size)` (libavformat/aviobuf.c) for a seekable file:
/// loops until the buffer is full or EOF, returns the byte count, or
/// `AVERROR_EOF` when nothing could be read at EOF (the C return value is
/// negative there, unlike the local `AvioRead::avio_read` which returns
/// `Ok(0)`). Sets `eof_reached` like `fill_buffer` does.
fn c_avio_read(io: &mut dyn AvioRead, eof_reached: &mut bool, buf: &mut [u8]) -> i32 {
    let mut total = 0usize;
    while total < buf.len() {
        match io.avio_read(&mut buf[total..]) {
            Ok(0) => {
                *eof_reached = true;
                break;
            }
            Ok(n) => total += n,
            Err(e) => {
                *eof_reached = true;
                if total == 0 {
                    return e;
                }
                break;
            }
        }
    }
    if total == 0 && !buf.is_empty() {
        return AVERROR_EOF;
    }
    total as i32
}

// ---------------------------------------------------------------------------
// libavformat/evcdec.c
// ---------------------------------------------------------------------------

/// `annexb_probe` (libavformat/evcdec.c).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    let mut got_sps = 0i32;
    let mut got_pps = 0i32;
    let mut got_idr = 0i32;
    let mut got_nonidr = 0i32;
    let mut bytes_to_read = data.len() as i32;
    let mut offset = 0usize;

    while bytes_to_read > EVC_NALU_LENGTH_PREFIX_SIZE {
        let nalu_size = evc_read_nal_unit_length(&data[offset..], EVC_NALU_LENGTH_PREFIX_SIZE);
        if nalu_size == 0 {
            break;
        }

        offset += EVC_NALU_LENGTH_PREFIX_SIZE as usize;
        bytes_to_read -= EVC_NALU_LENGTH_PREFIX_SIZE;

        if (bytes_to_read as u64) < (nalu_size as u64) {
            break;
        }

        let nalu_type = evc_get_nalu_type(&data[offset..], bytes_to_read);

        if nalu_type == EVC_SPS_NUT {
            got_sps += 1;
        } else if nalu_type == EVC_PPS_NUT {
            got_pps += 1;
        } else if nalu_type == EVC_IDR_NUT {
            got_idr += 1;
        } else if nalu_type == EVC_NOIDR_NUT {
            got_nonidr += 1;
        }

        offset += nalu_size as usize;
        bytes_to_read -= nalu_size as i32;
    }

    if got_sps > 0 && got_pps > 0 && (got_idr > 0 || got_nonidr > 3) {
        return AVPROBE_SCORE_EXTENSION + 1; // 1 more than .mpg
    }

    0
}

/// `avpriv_set_pts_info` (libavformat/utils.c) subset used by the demuxer.
fn set_pts_info(num: i32, den: i32) -> AVRational {
    let (n, d, _exact) = av_reduce(i64::from(num), i64::from(den), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        AVRational::new(n, d)
    } else {
        AVRational::new(0, 1)
    }
}

/// Raw EVC video demuxer (`ff_evc_demuxer`, libavformat/evcdec.c).
///
/// The `framerate` field is the `framerate` AVOption (`AV_OPT_TYPE_VIDEO_RATE`,
/// default `"25"`).
#[derive(Debug)]
pub struct EvcDemuxer {
    pub framerate: AVRational,
    /// `EVCDemuxContext.bsf` (`AVBSFContext *`); `None` until
    /// `evc_read_header` allocates it (C would dereference NULL).
    bsf: Option<EvcFrameMerge>,
    /// `AVIOContext.eof_reached` (the flag is shared by all reads of the
    /// context; the local `AvioRead` trait cannot carry it).
    eof_reached: bool,
}

impl Default for EvcDemuxer {
    fn default() -> Self {
        Self {
            framerate: AVRational::new(25, 1),
            bsf: None,
            eof_reached: false,
        }
    }
}

impl EvcDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for EvcDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "evc"
    }

    fn long_name(&self) -> &'static str {
        "EVC Annex B"
    }

    /// `evc_read_header` (libavformat/evcdec.c).
    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        // const AVBitStreamFilter *filter = av_bsf_get_by_name("evc_frame_merge");
        // if (!filter) return AVERROR_BUG;  -- always present upstream.
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.codecpar.codec_id = AV_CODEC_ID_EVC;

        // This causes sending to the parser full frames, not chunks of data
        // The flag PARSER_FLAG_COMPLETE_FRAMES will be set in demux.c
        // sti->need_parsing = AVSTREAM_PARSE_HEADERS;  (demux.c machinery)

        st.avg_frame_rate = self.framerate;

        // taken from rawvideo demuxers
        st.time_base = set_pts_info(1, 1_200_000);
        st.pts_wrap_bits = 64;

        ctx.format_name = "evc".to_string();
        ctx.format_long_name = "EVC Annex B".to_string();

        // av_bsf_alloc(filter, &c->bsf) + avcodec_parameters_copy +
        // av_bsf_init (the codec-id check always passes for EVC).
        self.bsf = Some(EvcFrameMerge::new());
        Ok(())
    }

    /// `evc_read_packet` (libavformat/evcdec.c).
    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let bsf = self.bsf.as_mut().ok_or(AVERROR_BUG)?;
        let mut pkt = packet_defaults();
        let mut au_end_found = false;
        // C's `int ret` is always assigned by av_bsf_send_packet before the
        // final read; the initializer only satisfies definite assignment.
        let mut ret: i32 = 0;

        while !au_end_found {
            let mut buf = [0u8; EVC_NALU_LENGTH_PREFIX_SIZE as usize];

            if !c_avio_feof(io, &mut self.eof_reached) {
                // ret = ffio_ensure_seekback(s->pb, EVC_NALU_LENGTH_PREFIX_SIZE);
                // -- no-op for the seekable inputs modelled here.

                ret = c_avio_read(io, &mut self.eof_reached, &mut buf);
                if ret < 0 {
                    return Err(ret);
                }
                if ret != EVC_NALU_LENGTH_PREFIX_SIZE {
                    return Err(AVERROR_INVALIDDATA);
                }

                let nalu_size = evc_read_nal_unit_length(&buf, EVC_NALU_LENGTH_PREFIX_SIZE);
                if nalu_size == 0 || nalu_size > i32::MAX as u32 {
                    return Err(AVERROR_INVALIDDATA);
                }

                // avio_seek(s->pb, -EVC_NALU_LENGTH_PREFIX_SIZE, SEEK_CUR);
                // (the C return value is ignored; a successful seek clears
                // eof_reached)
                if io.avio_seek(-i64::from(EVC_NALU_LENGTH_PREFIX_SIZE), 1).is_ok() {
                    self.eof_reached = false;
                }

                // ret = av_get_packet(s->pb, pkt, nalu_size + EVC_NALU_LENGTH_PREFIX_SIZE);
                let npkt =
                    av_get_packet(io, nalu_size as i32 + EVC_NALU_LENGTH_PREFIX_SIZE)?;
                if npkt.size() != (nalu_size + EVC_NALU_LENGTH_PREFIX_SIZE as u32) as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                pkt = npkt;
            }
            // end:
            ret = bsf.send_packet(&mut pkt);
            if ret < 0 {
                // av_log(s, AV_LOG_ERROR, "Failed to send packet to evc_frame_merge filter\n");
                return Err(ret);
            }

            ret = bsf.receive_packet(&mut pkt);
            if ret < 0 && ret != averror(EAGAIN) && ret != AVERROR_EOF {
                // av_log(s, AV_LOG_ERROR, "evc_frame_merge filter failed to send output packet\n");
            }

            if ret != averror(EAGAIN) {
                au_end_found = true;
            }
        }

        if ret == 0 {
            Ok(pkt)
        } else {
            Err(ret)
        }
    }

    /// `evc_read_close` (libavformat/evcdec.c): `av_bsf_free(&c->bsf)`.
    fn read_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if let Some(mut bsf) = self.bsf.take() {
            bsf.close();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_rejects_empty() {
        assert_eq!(probe_bytes(&[]), 0);
    }

    #[test]
    fn probe_rejects_random() {
        assert_eq!(probe_bytes(&[0u8; 64]), 0);
    }

    #[test]
    fn defaults() {
        let d = EvcDemuxer::default();
        assert_eq!(d.framerate, AVRational::new(25, 1));
        assert!(d.bsf.is_none());
        assert!(!d.eof_reached);
    }
}
