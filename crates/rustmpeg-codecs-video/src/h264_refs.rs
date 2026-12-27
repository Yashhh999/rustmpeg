//! `libavcodec/h264_refs.c` (FFmpeg release/9.1) — literal safe-Rust port.
//!
//! H.264 / AVC / MPEG-4 part 10 reference picture handling:
//!
//! * [`ff_h264_build_ref_list`] — reference list construction (short/long
//!   term, frame/field/MBAFF, P/B sorting, reordering, mismatch/missing
//!   reference recovery, gray-gap replacement);
//! * [`ff_h264_decode_ref_pic_list_reordering`] — slice-header
//!   `ref_pic_list_modification` parsing;
//! * [`ff_h264_decode_ref_pic_marking`] — slice-header MMCO parsing;
//! * [`ff_h264_execute_ref_pic_marking`] — sliding-window generation and
//!   memory-management control operations (SHORT2UNUSED / SHORT2LONG /
//!   LONG2UNUSED / LONG / SET_MAX_LONG / RESET), DPB overflow recovery,
//!   invalid-gap removal and the unmarked-random-access-point heuristic;
//! * [`ff_h264_remove_all_refs`] — DPB flush;
//! * the file-static helpers (`pic_as_field`, `ref_from_h264pic`,
//!   `split_field_copy`, `build_def_list`, `add_sorted`, `mismatches_ref`,
//!   `h264_initialise_ref_list`, `print_short_term`, `print_long_term`,
//!   `pic_num_extract`, `h264_fill_mbaff_ref_list`, `unreference_pic`,
//!   `find_short`, `remove_short_at_index`, `remove_short`, `remove_long`,
//!   `generate_sliding_window_mmcos`) plus the two `h264_picture.c` helpers
//!   reached from `ff_h264_remove_all_refs` (`ff_h264_unref_picture`,
//!   `ff_h264_ref_picture`).
//!
//! # C → Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `H264Context`, `H264SliceContext`, `H264Picture`, `H264Ref`, `MMCO`, `SPS`, `PPS`, `H264ParamSets`, `H264POCContext`, `H2645NAL` | same-named public structs |
//! | `H264Picture *short_ref[32]` / `*long_ref[32]` / `*delayed_pic[18]` / `*cur_pic_ptr` | `Option<usize>` indices into [`H264Context::pool`] (the `DPB[36]` backing store) |
//! | `H264Ref.parent` (`const H264Picture *`) | `Option<usize>` pool index |
//! | `uint8_t *data[3]` / `int linesize[3]` | `[usize; 3]` address words / `[i32; 3]` (see below) |
//! | `AVFrame *f` | owned [`AVFrame`] (crate type) |
//! | `GetBitContext` | [`rustmpeg_bitstream::GetBitContext`] |
//! | `get_ue_golomb_31` / `get_ue_golomb_long` | [`rustmpeg_bitstream::get_ue_golomb_31`] / [`rustmpeg_bitstream::get_ue_golomb_long`] |
//! | `av_log` | [`rustmpeg_util::log::av_log`] (pre-formatted message) |
//! | `av_assert0` / `assert` | `assert!` / `assert_eq!` (panic = C abort) |
//! | `AVCodecContext.debug` / `.err_recognition` / `.has_b_frames` | `option_int("debug")` / `option_int("err_detect")` / [`AVCodecContext::has_b_frames`] |
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * The crate root is `#![forbid(unsafe_code)]`, so C pointers are modelled
//!   as address-sized `usize` words. `H264Ref.data[i]` holds the plane
//!   address at the time [`ref_from_h264pic`] copied it; it is only ever
//!   copied, compared for identity, or offset by `linesize` (exactly like the
//!   C pointer arithmetic). The values themselves are not dereferenced.
//! * `H264Picture.f` is an owned [`AVFrame`]. Plane addresses are derived as
//!   `buf[i].data_ptr() + data_offset[i]`; `pic_as_field` /
//!   `h264_fill_mbaff_ref_list` adjust the *copied* `H264Ref.data` words
//!   (not the frame), matching C's `pic->data[i] += pic->linesize[i]`.
//! * `buf[0]` identity (the C `buf[0]->buffer` comparison) uses
//!   [`AVBuffer::data_ptr`]. Two *distinct* empty `AVBuffer`s share the
//!   dangling `Vec` pointer and would compare equal; upstream callers always
//!   carry non-empty plane buffers, and the oracle fixtures use non-empty
//!   buffers.
//! * `H264Context::pool` is a Rust-only backing store for the C `DPB[36]`
//!   array; `cur_pic_ptr` / `short_ref` / `long_ref` / `delayed_pic` are
//!   indices into it. C's `H264Context.cur_pic` (a value never touched by
//!   `h264_refs.c`) is omitted.
//! * `H264SliceContext` is generic over the bitstream lifetime (`GetBitContext<'a>`);
//!   C's `H264SliceContext.h264` back-pointer and the MB-level fields not
//!   used by `h264_refs.c` are omitted.
//! * `H264Context.avctx` is the crate's [`AVCodecContext`]; `debug` /
//!   `err_recognition` / `has_b_frames` are read through the option system
//!   (`err_recognition` is the `err_detect` option in this crate's model).
//! * C `int` overflow is UB; FFmpeg is built with wrapping semantics, so the
//!   port uses `wrapping_*` at every site where the C expression can wrap
//!   (`pred`, `pic_id`, `linesize`, `short_pic_num`, frame-num differences).
//! * `short_ref_count < 32` and `ref_count <= 48` are invariants (C relies on
//!   them for `memmove` / `memset` bounds); violating them panics instead of
//!   corrupting memory.
//! * `TRACE` builds (`ff_tlog`) are not modelled.
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

// The port is deliberately literal: C-style index loops, `0 ^ dir` /
// `1 ^ list` identity XORs and late-initialised C locals are kept as-is so
// the control flow matches the C source line for line.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::identity_op)]
#![allow(clippy::needless_late_init)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]

use rustmpeg_bitstream::{get_ue_golomb_31, get_ue_golomb_long, GetBitContext};
use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, AVCodecContext, AV_EF_EXPLODE, FF_DEBUG_MMCO,
};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::frame::{picture_type, AVBuffer, AVFrame};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR};
use rustmpeg_util::opt::OptObject;

// ===========================================================================
// Constants (libavcodec/h264.h, h264dec.h, h264_parse.h, avcodec.h)
// ===========================================================================

/// `PICT_TOP_FIELD` (libavcodec/avcodec.h).
pub const PICT_TOP_FIELD: i32 = 1;
/// `PICT_BOTTOM_FIELD` (libavcodec/avcodec.h).
pub const PICT_BOTTOM_FIELD: i32 = 2;
/// `PICT_FRAME` (libavcodec/avcodec.h).
pub const PICT_FRAME: i32 = 3;
/// `DELAYED_PIC_REF` (libavcodec/h264dec.h).
pub const DELAYED_PIC_REF: i32 = 1 << 2;

/// `H264_MAX_DPB_FRAMES` (libavcodec/h264.h).
pub const H264_MAX_DPB_FRAMES: usize = 16;
/// `H264_MAX_PICTURE_COUNT` (libavcodec/h264dec.h).
pub const H264_MAX_PICTURE_COUNT: usize = 36;
/// `H264_MAX_SPS_COUNT` (libavcodec/h264.h).
pub const H264_MAX_SPS_COUNT: usize = 32;
/// `H264_MAX_PPS_COUNT` (libavcodec/h264.h).
pub const H264_MAX_PPS_COUNT: usize = 256;
/// `H264_MAX_REFS` (libavcodec/h264.h).
pub const H264_MAX_REFS: usize = 2 * H264_MAX_DPB_FRAMES;
/// `H264_MAX_RPLM_COUNT` (libavcodec/h264.h).
pub const H264_MAX_RPLM_COUNT: usize = H264_MAX_REFS + 1;
/// `H264_MAX_MMCO_COUNT` (libavcodec/h264.h).
pub const H264_MAX_MMCO_COUNT: usize = H264_MAX_REFS * 2 + 3;

/// `H264_NAL_IDR_SLICE` (libavcodec/h264.h).
pub const H264_NAL_IDR_SLICE: u8 = 5;

/// `FRAME_RECOVERED_IDR` (libavcodec/h264dec.h).
pub const FRAME_RECOVERED_IDR: i32 = 1 << 0;
/// `FRAME_RECOVERED_SEI` (libavcodec/h264dec.h).
pub const FRAME_RECOVERED_SEI: i32 = 1 << 1;
/// `FRAME_RECOVERED_HEURISTIC` (libavcodec/h264dec.h).
pub const FRAME_RECOVERED_HEURISTIC: i32 = 1 << 2;

// MMCO opcodes (libavcodec/h264_parse.h).
/// `MMCO_END`.
pub const MMCO_END: u32 = 0;
/// `MMCO_SHORT2UNUSED`.
pub const MMCO_SHORT2UNUSED: u32 = 1;
/// `MMCO_LONG2UNUSED`.
pub const MMCO_LONG2UNUSED: u32 = 2;
/// `MMCO_SHORT2LONG`.
pub const MMCO_SHORT2LONG: u32 = 3;
/// `MMCO_SET_MAX_LONG`.
pub const MMCO_SET_MAX_LONG: u32 = 4;
/// `MMCO_RESET`.
pub const MMCO_RESET: u32 = 5;
/// `MMCO_LONG`.
pub const MMCO_LONG: u32 = 6;

// AV_PICTURE_TYPE_* (libavutil/pixfmt.h).
/// `AV_PICTURE_TYPE_I`.
pub const AV_PICTURE_TYPE_I: i32 = picture_type::I;
/// `AV_PICTURE_TYPE_P`.
pub const AV_PICTURE_TYPE_P: i32 = picture_type::P;
/// `AV_PICTURE_TYPE_B`.
pub const AV_PICTURE_TYPE_B: i32 = picture_type::B;

/// `FIELD_PICTURE(h)` (libavcodec/h264dec.h).
#[inline]
fn field_picture(h: &H264Context) -> bool {
    h.picture_structure != PICT_FRAME
}

/// `FRAME_MBAFF(h)` (libavcodec/h264dec.h).
#[inline]
fn frame_mbaff(h: &H264Context) -> bool {
    h.mb_aff_frame != 0
}

/// `av_zero_extend` (libavutil/common.h).
#[inline]
fn av_zero_extend(v: u32, bits: u32) -> u32 {
    debug_assert!(bits < 32, "av_zero_extend: bits");
    v & ((1u32 << bits) - 1)
}

// ===========================================================================
// Types
// ===========================================================================

/// `MMCO` (libavcodec/h264dec.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Mmco {
    /// `MMCOOpcode opcode`.
    pub opcode: u32,
    /// `int short_pic_num` (pic_num without wrapping).
    pub short_pic_num: i32,
    /// `int long_arg` (index, pic_num, or num long refs depending on opcode).
    pub long_arg: i32,
}

/// `SPS` subset used by `h264_refs.c` (libavcodec/h264_ps.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Sps {
    /// `int log2_max_frame_num`.
    pub log2_max_frame_num: i32,
    /// `int ref_frame_count` (num_ref_frames).
    pub ref_frame_count: i32,
}

/// `PPS` subset used by `h264_refs.c` (libavcodec/h264_ps.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Pps {
    /// `unsigned int ref_count[2]` (num_ref_idx_lX_active_minus1 + 1).
    pub ref_count: [u32; 2],
    /// `int cabac` (entropy_coding_mode_flag).
    pub cabac: bool,
}

/// `H264ParamSets` subset (libavcodec/h264_ps.h).
#[derive(Clone, Copy, Debug)]
pub struct H264ParamSets {
    /// `const SPS *sps_list[MAX_SPS_COUNT]`.
    pub sps_list: [Option<Sps>; H264_MAX_SPS_COUNT],
    /// `const PPS *pps_list[MAX_PPS_COUNT]`.
    pub pps_list: [Option<Pps>; H264_MAX_PPS_COUNT],
    /// `const PPS *pps`.
    pub pps: Option<Pps>,
    /// `const SPS *sps`.
    pub sps: Option<Sps>,
}

impl Default for H264ParamSets {
    fn default() -> Self {
        Self {
            sps_list: std::array::from_fn(|_| None),
            pps_list: std::array::from_fn(|_| None),
            pps: None,
            sps: None,
        }
    }
}

/// `H264POCContext` (libavcodec/h264_parse.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct H264PocContext {
    pub poc_lsb: i32,
    pub poc_msb: i32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    pub frame_num: i32,
    pub prev_poc_msb: i32,
    pub prev_poc_lsb: i32,
    pub frame_num_offset: i32,
    pub prev_frame_num_offset: i32,
    pub prev_frame_num: i32,
}

/// `H2645NAL` subset (libavcodec/h2645_parse.h).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct H2645Nal {
    /// `uint8_t type` (Rust renames the C keyword).
    pub typ: u8,
}

/// `H264Picture` (libavcodec/h264dec.h) — the fields `h264_refs.c` observes.
#[derive(Clone, Default, Debug)]
pub struct H264Picture {
    /// `AVFrame *f` (owned; C never leaves it NULL).
    pub f: AVFrame,
    /// `int field_poc[2]` (top/bottom POC).
    pub field_poc: [i32; 2],
    /// `int poc` (frame POC).
    pub poc: i32,
    /// `int frame_num` (raw frame_num from the slice header).
    pub frame_num: i32,
    /// `int mmco_reset`.
    pub mmco_reset: i32,
    /// `int pic_id`.
    pub pic_id: i32,
    /// `int long_ref` (1 = long term, 0 = short term).
    pub long_ref: i32,
    /// `int ref_poc[2][2][32]`.
    pub ref_poc: [[[i32; 32]; 2]; 2],
    /// `int ref_count[2][2]`.
    pub ref_count: [[i32; 2]; 2],
    /// `int mbaff`.
    pub mbaff: i32,
    /// `int field_picture`.
    pub field_picture: i32,
    /// `int reference`.
    pub reference: i32,
    /// `int recovered`.
    pub recovered: i32,
    /// `int invalid_gap`.
    pub invalid_gap: i32,
    /// `int gray`.
    pub gray: i32,
    /// `const PPS *pps`.
    pub pps: Option<Pps>,
    /// `int mb_width`.
    pub mb_width: i32,
    /// `int mb_height`.
    pub mb_height: i32,
    /// `int mb_stride`.
    pub mb_stride: i32,
}

/// `H264Ref` (libavcodec/h264dec.h).
///
/// `data[i]` holds the plane address at copy time (C `uint8_t *data[3]`);
/// see the module docs for the safe-Rust address model.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct H264Ref {
    /// `uint8_t *data[3]` (address words).
    pub data: [usize; 3],
    /// `int linesize[3]`.
    pub linesize: [i32; 3],
    /// `int reference`.
    pub reference: i32,
    /// `int poc`.
    pub poc: i32,
    /// `int pic_id`.
    pub pic_id: i32,
    /// `const H264Picture *parent` (pool index).
    pub parent: Option<usize>,
}

/// `struct { uint8_t op; uint32_t val; }` (H264SliceContext.ref_modifications).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RefModification {
    pub op: u8,
    pub val: u32,
}

/// `H264SliceContext` subset (libavcodec/h264dec.h).
pub struct H264SliceContext<'a> {
    /// `GetBitContext gb`.
    pub gb: GetBitContext<'a>,
    /// `int slice_type_nos`.
    pub slice_type_nos: i32,
    /// `int picture_structure`.
    pub picture_structure: i32,
    /// `unsigned int ref_count[2]`.
    pub ref_count: [u32; 2],
    /// `unsigned int list_count`.
    pub list_count: u32,
    /// `H264Ref ref_list[2][48]`.
    pub ref_list: [[H264Ref; 48]; 2],
    /// `ref_modifications[2][32]`.
    pub ref_modifications: [[RefModification; 32]; 2],
    /// `int nb_ref_modifications[2]`.
    pub nb_ref_modifications: [i32; 2],
    /// `MMCO mmco[H264_MAX_MMCO_COUNT]`.
    pub mmco: [Mmco; H264_MAX_MMCO_COUNT],
    /// `int nb_mmco`.
    pub nb_mmco: i32,
    /// `int explicit_ref_marking`.
    pub explicit_ref_marking: i32,
    /// `int curr_pic_num`.
    pub curr_pic_num: i32,
    /// `int max_pic_num`.
    pub max_pic_num: i32,
}

impl<'a> H264SliceContext<'a> {
    /// Zero-initialised slice context with the given bit reader (C
    /// `memset(sl, 0, sizeof(*sl))` followed by `sl->gb = ...`).
    #[must_use]
    pub fn new(gb: GetBitContext<'a>) -> Self {
        Self {
            gb,
            slice_type_nos: 0,
            picture_structure: 0,
            ref_count: [0; 2],
            list_count: 0,
            ref_list: [[H264Ref::default(); 48]; 2],
            ref_modifications: [[RefModification::default(); 32]; 2],
            nb_ref_modifications: [0; 2],
            mmco: [Mmco::default(); H264_MAX_MMCO_COUNT],
            nb_mmco: 0,
            explicit_ref_marking: 0,
            curr_pic_num: 0,
            max_pic_num: 0,
        }
    }
}

/// `H264Context` subset (libavcodec/h264dec.h).
pub struct H264Context {
    /// `AVCodecContext *avctx` (owned; C never leaves it NULL).
    pub avctx: AVCodecContext,
    /// Rust-only backing store for the C `H264Picture DPB[H264_MAX_PICTURE_COUNT]`.
    pub pool: Vec<H264Picture>,
    /// `H264Picture *cur_pic_ptr` (pool index).
    pub cur_pic_ptr: Option<usize>,
    /// `int picture_structure`.
    pub picture_structure: i32,
    /// `int first_field`.
    pub first_field: i32,
    /// `int mb_aff_frame`.
    pub mb_aff_frame: i32,
    /// `H264ParamSets ps`.
    pub ps: H264ParamSets,
    /// `H264POCContext poc`.
    pub poc: H264PocContext,
    /// `H264Ref default_ref[2]`.
    pub default_ref: [H264Ref; 2],
    /// `H264Picture *short_ref[32]` (pool indices).
    pub short_ref: [Option<usize>; 32],
    /// `int short_ref_count`.
    pub short_ref_count: i32,
    /// `H264Picture *long_ref[32]` (pool indices).
    pub long_ref: [Option<usize>; 32],
    /// `int long_ref_count`.
    pub long_ref_count: i32,
    /// `H264Picture *delayed_pic[H264_MAX_DPB_FRAMES + 2]`.
    pub delayed_pic: [Option<usize>; H264_MAX_DPB_FRAMES + 2],
    /// `int last_pocs[H264_MAX_DPB_FRAMES]`.
    pub last_pocs: [i32; H264_MAX_DPB_FRAMES],
    /// `MMCO mmco[H264_MAX_MMCO_COUNT]`.
    pub mmco: [Mmco; H264_MAX_MMCO_COUNT],
    /// `int nb_mmco`.
    pub nb_mmco: i32,
    /// `int mmco_reset`.
    pub mmco_reset: i32,
    /// `int explicit_ref_marking`.
    pub explicit_ref_marking: i32,
    /// `int has_b_frames`.
    pub has_b_frames: i32,
    /// `int has_recovery_point`.
    pub has_recovery_point: i32,
    /// `int frame_recovered`.
    pub frame_recovered: i32,
    /// `int non_gray`.
    pub non_gray: i32,
    /// `int noref_gray`.
    pub noref_gray: i32,
    /// `H264Picture last_pic_for_ec`.
    pub last_pic_for_ec: H264Picture,
}

impl Default for H264Context {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Context {
    /// `memset(h, 0, sizeof(*h))` with a default `AVCodecContext` (C
    /// `avcodec_alloc_context3(NULL)`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            avctx: avcodec_alloc_context3(None),
            pool: vec![H264Picture::default(); H264_MAX_PICTURE_COUNT],
            cur_pic_ptr: None,
            picture_structure: PICT_FRAME,
            first_field: 0,
            mb_aff_frame: 0,
            ps: H264ParamSets::default(),
            poc: H264PocContext::default(),
            default_ref: [H264Ref::default(); 2],
            short_ref: [None; 32],
            short_ref_count: 0,
            long_ref: [None; 32],
            long_ref_count: 0,
            delayed_pic: [None; H264_MAX_DPB_FRAMES + 2],
            last_pocs: [0; H264_MAX_DPB_FRAMES],
            mmco: [Mmco::default(); H264_MAX_MMCO_COUNT],
            nb_mmco: 0,
            mmco_reset: 0,
            explicit_ref_marking: 0,
            has_b_frames: 0,
            has_recovery_point: 0,
            frame_recovered: 0,
            non_gray: 0,
            noref_gray: 0,
            last_pic_for_ec: H264Picture::default(),
        }
    }
}

// ===========================================================================
// File-static helpers
// ===========================================================================

/// Plane address of `f` plane `i` (`AVFrame.data[i]` in C).
#[inline]
fn frame_data(f: &AVFrame, i: usize) -> usize {
    match &f.buf[i] {
        Some(b) => b.data_ptr() as usize + f.data_offset[i],
        None => 0,
    }
}

/// `pic_as_field` (h264_refs.c).
pub fn pic_as_field(pic: &mut H264Ref, pool: &[H264Picture], parity: i32) {
    for i in 0..pic.data.len() {
        if parity == PICT_BOTTOM_FIELD {
            pic.data[i] = (pic.data[i] as isize + pic.linesize[i] as isize) as usize;
        }
        pic.reference = parity;
        pic.linesize[i] = pic.linesize[i].wrapping_mul(2);
    }
    let parent = pic.parent.expect("pic_as_field: parent");
    pic.poc = pool[parent].field_poc[usize::from(parity == PICT_BOTTOM_FIELD)];
}

/// `ref_from_h264pic` (h264_refs.c).
pub fn ref_from_h264pic(dst: &mut H264Ref, pool: &[H264Picture], src: usize) {
    let s = &pool[src];
    for i in 0..3 {
        dst.data[i] = frame_data(&s.f, i);
        dst.linesize[i] = s.f.linesize[i];
    }
    dst.reference = s.reference;
    dst.poc = s.poc;
    dst.pic_id = s.pic_id;
    dst.parent = Some(src);
}

/// `split_field_copy` (h264_refs.c). Returns 1 when `src` has the parity.
pub fn split_field_copy(
    dest: &mut H264Ref,
    pool: &mut [H264Picture],
    src: usize,
    parity: i32,
    id_add: i32,
) -> usize {
    let match_ = (pool[src].reference & parity) != 0;
    if match_ {
        ref_from_h264pic(dest, pool, src);
        if parity != PICT_FRAME {
            pic_as_field(dest, pool, parity);
            dest.pic_id = dest.pic_id.wrapping_mul(2);
            dest.pic_id = dest.pic_id.wrapping_add(id_add);
        }
    }
    usize::from(match_)
}

/// `build_def_list` (h264_refs.c).
pub fn build_def_list(
    def: &mut [H264Ref],
    pool: &mut [H264Picture],
    in_: &[Option<usize>],
    len: usize,
    is_long: bool,
    sel: i32,
) -> usize {
    let mut i = [0usize; 2];
    let mut index = 0usize;

    while i[0] < len || i[1] < len {
        while i[0] < len
            && !(in_[i[0]].is_some() && (pool[in_[i[0]].unwrap()].reference & sel) != 0)
        {
            i[0] += 1;
        }
        while i[1] < len
            && !(in_[i[1]].is_some()
                && (pool[in_[i[1]].unwrap()].reference & (sel ^ 3)) != 0)
        {
            i[1] += 1;
        }
        if i[0] < len {
            assert!(index < def.len(), "build_def_list: def overflow");
            let p = in_[i[0]].unwrap();
            pool[p].pic_id = if is_long {
                i[0] as i32
            } else {
                pool[p].frame_num
            };
            index += split_field_copy(&mut def[index], pool, p, sel, 1);
            i[0] += 1;
        }
        if i[1] < len {
            assert!(index < def.len(), "build_def_list: def overflow");
            let p = in_[i[1]].unwrap();
            pool[p].pic_id = if is_long {
                i[1] as i32
            } else {
                pool[p].frame_num
            };
            index += split_field_copy(&mut def[index], pool, p, sel ^ 3, 0);
            i[1] += 1;
        }
    }

    index
}

/// `add_sorted` (h264_refs.c).
pub fn add_sorted(
    sorted: &mut [Option<usize>],
    h: &H264Context,
    len: usize,
    mut limit: i32,
    dir: i32,
) -> usize {
    let mut out_i = 0usize;

    loop {
        let mut best_poc = if dir != 0 { i32::MIN } else { i32::MAX };

        for i in 0..len {
            let poc = h.pool[h.short_ref[i].expect("add_sorted: short_ref")].poc;
            if ((poc > limit) ^ (dir != 0)) && ((poc < best_poc) ^ (dir != 0)) {
                best_poc = poc;
                sorted[out_i] = Some(h.short_ref[i].unwrap());
            }
        }
        if best_poc == (if dir != 0 { i32::MIN } else { i32::MAX }) {
            break;
        }
        let p = sorted[out_i].expect("add_sorted: sorted");
        limit = h.pool[p].poc.wrapping_sub(dir);
        out_i += 1;
    }
    out_i
}

/// `mismatches_ref` (h264_refs.c).
pub fn mismatches_ref(h: &H264Context, pic: usize) -> bool {
    let f = &h.pool[pic].f;
    let cur = &h.pool[h.cur_pic_ptr.expect("mismatches_ref: cur_pic_ptr")].f;
    cur.width != f.width || cur.height != f.height || cur.format != f.format
}

/// `h264_initialise_ref_list` (h264_refs.c).
fn h264_initialise_ref_list(h: &mut H264Context, sl: &mut H264SliceContext) {
    let mut len;

    if sl.slice_type_nos == AV_PICTURE_TYPE_B {
        let mut sorted = [None; 32];
        let cur_poc;
        let mut lens = [0i32; 2];

        let cur = h.cur_pic_ptr.expect("h264_initialise_ref_list: cur_pic_ptr");
        if field_picture(h) {
            cur_poc = h.pool[cur].field_poc[usize::from(h.picture_structure == PICT_BOTTOM_FIELD)];
        } else {
            cur_poc = h.pool[cur].poc;
        }

        for list in 0..2usize {
            let n = add_sorted(
                &mut sorted,
                h,
                h.short_ref_count as usize,
                cur_poc,
                1 ^ list as i32,
            );
            let n = n
                + add_sorted(
                    &mut sorted[n..],
                    h,
                    h.short_ref_count as usize,
                    cur_poc,
                    0 ^ list as i32,
                );
            assert!(n <= 32, "h264_initialise_ref_list: sorted overflow");

            len = build_def_list(
                &mut sl.ref_list[list],
                &mut h.pool,
                &sorted[..n],
                n,
                false,
                h.picture_structure,
            );
            len += build_def_list(
                &mut sl.ref_list[list][len..],
                &mut h.pool,
                &h.long_ref,
                16,
                true,
                h.picture_structure,
            );
            assert!(len <= 32, "h264_initialise_ref_list: ref_list overflow");

            for e in &mut sl.ref_list[list][len..32] {
                *e = H264Ref::default();
            }
            lens[list] = len as i32;
        }

        if lens[0] == lens[1] && lens[1] > 1 {
            let mut i = 0usize;
            while i < lens[0] as usize {
                let p0 = sl.ref_list[0][i].parent.expect("h264_initialise_ref_list: parent0");
                let p1 = sl.ref_list[1][i].parent.expect("h264_initialise_ref_list: parent1");
                let b0 = h.pool[p0].f.buf[0].as_ref().map(AVBuffer::data_ptr);
                let b1 = h.pool[p1].f.buf[0].as_ref().map(AVBuffer::data_ptr);
                if b0 != b1 {
                    break;
                }
                i += 1;
            }
            if i == lens[0] as usize {
                sl.ref_list[1].swap(0, 1);
            }
        }
    } else {
        len = build_def_list(
            &mut sl.ref_list[0],
            &mut h.pool,
            &h.short_ref,
            h.short_ref_count as usize,
            false,
            h.picture_structure,
        );
        len += build_def_list(
            &mut sl.ref_list[0][len..],
            &mut h.pool,
            &h.long_ref,
            16,
            true,
            h.picture_structure,
        );
        assert!(len <= 32, "h264_initialise_ref_list: ref_list overflow");

        for e in &mut sl.ref_list[0][len..32] {
            *e = H264Ref::default();
        }
    }
    // #ifdef TRACE ... #endif — not modelled.

    for j in 0..(1 + i32::from(sl.slice_type_nos == AV_PICTURE_TYPE_B)) as usize {
        for i in 0..sl.ref_count[j] as usize {
            if let Some(p) = sl.ref_list[j][i].parent {
                if mismatches_ref(h, p) {
                    av_log(
                        Some(&h.avctx.opts),
                        AV_LOG_ERROR,
                        "Discarding mismatching reference\n",
                    );
                    sl.ref_list[j][i] = H264Ref::default();
                }
            }
        }
    }
    for i in 0..sl.list_count as usize {
        h.default_ref[i] = sl.ref_list[i][0];
    }
}

/// `print_short_term` (h264_refs.c).
fn print_short_term(h: &H264Context) {
    if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
        av_log(
            Some(&h.avctx.opts),
            AV_LOG_DEBUG,
            "short term list:\n",
        );
        for i in 0..h.short_ref_count as usize {
            let pic = h.short_ref[i].expect("print_short_term: short_ref");
            av_log(
                Some(&h.avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "{} fn:{} poc:{} {:p}\n",
                    i,
                    h.pool[pic].frame_num,
                    h.pool[pic].poc,
                    frame_data(&h.pool[pic].f, 0) as *const u8
                ),
            );
        }
    }
}

/// `print_long_term` (h264_refs.c).
fn print_long_term(h: &H264Context) {
    if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
        av_log(
            Some(&h.avctx.opts),
            AV_LOG_DEBUG,
            "long term list:\n",
        );
        for i in 0..16 {
            if let Some(pic) = h.long_ref[i] {
                av_log(
                    Some(&h.avctx.opts),
                    AV_LOG_DEBUG,
                    &format!(
                        "{} fn:{} poc:{} {:p}\n",
                        i,
                        h.pool[pic].frame_num,
                        h.pool[pic].poc,
                        frame_data(&h.pool[pic].f, 0) as *const u8
                    ),
                );
            }
        }
    }
}

/// `pic_num_extract` (h264_refs.c).
pub fn pic_num_extract(h: &H264Context, pic_num: i32, structure: &mut i32) -> i32 {
    *structure = h.picture_structure;
    let mut pic_num = pic_num;
    if field_picture(h) {
        if pic_num & 1 == 0 {
            /* opposite field */
            *structure ^= PICT_FRAME;
        }
        pic_num >>= 1;
    }
    pic_num
}

/// `h264_fill_mbaff_ref_list` (h264_refs.c).
fn h264_fill_mbaff_ref_list(h: &H264Context, sl: &mut H264SliceContext) {
    for list in 0..sl.list_count as usize {
        for i in 0..sl.ref_count[list] as usize {
            let frame = sl.ref_list[list][i];
            let idx = 16 + 2 * i;

            sl.ref_list[list][idx] = frame;

            for j in 0..3 {
                sl.ref_list[list][idx].linesize[j] =
                    sl.ref_list[list][idx].linesize[j].wrapping_shl(1);
            }
            sl.ref_list[list][idx].reference = PICT_TOP_FIELD;
            let parent = sl.ref_list[list][idx]
                .parent
                .expect("h264_fill_mbaff_ref_list: parent");
            sl.ref_list[list][idx].poc = h.pool[parent].field_poc[0];

            sl.ref_list[list][idx + 1] = sl.ref_list[list][idx];

            for j in 0..3 {
                let parent = frame.parent.expect("h264_fill_mbaff_ref_list: frame parent");
                sl.ref_list[list][idx + 1].data[j] = (sl.ref_list[list][idx + 1].data[j]
                    as isize
                    + h.pool[parent].f.linesize[j] as isize)
                    as usize;
            }
            sl.ref_list[list][idx + 1].reference = PICT_BOTTOM_FIELD;
            let parent = sl.ref_list[list][idx + 1]
                .parent
                .expect("h264_fill_mbaff_ref_list: parent");
            sl.ref_list[list][idx + 1].poc = h.pool[parent].field_poc[1];
        }
    }
}

// ===========================================================================
// Public API
// ===========================================================================

/// `ff_h264_build_ref_list` (h264_refs.c).
pub fn ff_h264_build_ref_list(h: &mut H264Context, sl: &mut H264SliceContext) -> i32 {
    print_short_term(h);
    print_long_term(h);

    h264_initialise_ref_list(h, sl);

    for list in 0..sl.list_count as usize {
        let mut pred = sl.curr_pic_num;

        for index in 0..sl.nb_ref_modifications[list] as usize {
            let modification_of_pic_nums_idc = sl.ref_modifications[list][index].op;
            let val = sl.ref_modifications[list][index].val;
            let mut pic_id = 0u32;
            let mut i: i32;
            let mut pic_structure = 0i32;
            let mut ref_idx: Option<usize> = None;

            match modification_of_pic_nums_idc {
                0 | 1 => {
                    let abs_diff_pic_num = val.wrapping_add(1);

                    if abs_diff_pic_num > sl.max_pic_num as u32 {
                        av_log(
                            Some(&h.avctx.opts),
                            AV_LOG_ERROR,
                            "abs_diff_pic_num overflow\n",
                        );
                        return AVERROR_INVALIDDATA;
                    }

                    if modification_of_pic_nums_idc == 0 {
                        pred = pred.wrapping_sub(abs_diff_pic_num as i32);
                    } else {
                        pred = pred.wrapping_add(abs_diff_pic_num as i32);
                    }
                    pred &= sl.max_pic_num - 1;

                    let frame_num = pic_num_extract(h, pred, &mut pic_structure);

                    i = h.short_ref_count - 1;
                    while i >= 0 {
                        let r = h.short_ref[i as usize].expect("ff_h264_build_ref_list: short_ref");
                        assert!(h.pool[r].reference != 0, "ff_h264_build_ref_list: ref->reference");
                        assert_eq!(h.pool[r].long_ref, 0, "ff_h264_build_ref_list: !ref->long_ref");
                        if h.pool[r].frame_num == frame_num
                            && (h.pool[r].reference & pic_structure) != 0
                        {
                            break;
                        }
                        i -= 1;
                    }
                    if i >= 0 {
                        pic_id = pred as u32;
                        ref_idx = h.short_ref[i as usize];
                    }
                }
                2 => {
                    let long_idx;
                    pic_id = val; // long_term_pic_idx

                    long_idx = pic_num_extract(h, pic_id as i32, &mut pic_structure);

                    if (long_idx as u32) > 31 {
                        av_log(
                            Some(&h.avctx.opts),
                            AV_LOG_ERROR,
                            "long_term_pic_idx overflow\n",
                        );
                        return AVERROR_INVALIDDATA;
                    }
                    ref_idx = h.long_ref[long_idx as usize];
                    if let Some(r) = ref_idx {
                        assert!(
                            h.pool[r].reference != 0,
                            "ff_h264_build_ref_list: !(ref && !ref->reference)"
                        );
                        if h.pool[r].reference & pic_structure != 0 {
                            assert!(h.pool[r].long_ref != 0, "ff_h264_build_ref_list: ref->long_ref");
                            i = 0;
                        } else {
                            i = -1;
                        }
                    } else {
                        i = -1;
                    }
                }
                _ => panic!("ff_h264_build_ref_list: av_assert0(0)"),
            }

            if i < 0 || mismatches_ref(h, ref_idx.expect("ff_h264_build_ref_list: ref")) {
                let msg = if i < 0 {
                    "reference picture missing during reorder\n"
                } else {
                    "mismatching reference\n"
                };
                av_log(Some(&h.avctx.opts), AV_LOG_ERROR, msg);
                if h.avctx.option_int("err_detect") & AV_EF_EXPLODE != 0 {
                    return AVERROR_INVALIDDATA;
                }
                sl.ref_list[list][index] = H264Ref::default();
            } else {
                let r = ref_idx.expect("ff_h264_build_ref_list: ref");
                let mut j = index;
                while j + 1 < sl.ref_count[list] as usize {
                    let parent = sl.ref_list[list][j].parent;
                    if parent.is_some()
                        && h.pool[r].long_ref == h.pool[parent.unwrap()].long_ref
                        && (sl.ref_list[list][j].pic_id as u32) == pic_id
                    {
                        break;
                    }
                    j += 1;
                }
                while j > index {
                    sl.ref_list[list][j] = sl.ref_list[list][j - 1];
                    j -= 1;
                }
                ref_from_h264pic(&mut sl.ref_list[list][index], &h.pool, r);
                if field_picture(h) {
                    pic_as_field(&mut sl.ref_list[list][index], &h.pool, pic_structure);
                }
            }
        }
    }
    for list in 0..sl.list_count as usize {
        for index in 0..sl.ref_count[list] as usize {
            let parent = sl.ref_list[list][index].parent;
            if parent.is_none()
                || (!field_picture(h) && (sl.ref_list[list][index].reference & 3) != 3)
            {
                if h.avctx.option_int("err_detect") & AV_EF_EXPLODE != 0 {
                    av_log(
                        Some(&h.avctx.opts),
                        AV_LOG_ERROR,
                        "Missing reference picture\n",
                    );
                    return AVERROR_INVALIDDATA;
                }
                av_log(
                    Some(&h.avctx.opts),
                    AV_LOG_ERROR,
                    &format!(
                        "Missing reference picture, default is {}\n",
                        h.default_ref[list].poc
                    ),
                );

                for p in h.last_pocs.iter_mut() {
                    *p = i32::MIN;
                }
                let d = &h.default_ref[list];
                if d.parent.is_some()
                    && !( !field_picture(h) && (d.reference & 3) != 3 )
                {
                    sl.ref_list[list][index] = *d;
                } else {
                    return -1;
                }
            }
            let parent = sl.ref_list[list][index]
                .parent
                .expect("ff_h264_build_ref_list: parent");
            if h.noref_gray > 0 && h.pool[parent].gray != 0 && h.non_gray != 0 {
                for j in 0..sl.list_count as usize {
                    let list2 = (list + j) & 1;
                    let d = &h.default_ref[list2];
                    if let Some(dp) = d.parent {
                        if h.pool[dp].gray == 0
                            && !( !field_picture(h) && (d.reference & 3) != 3 )
                        {
                            sl.ref_list[list][index] = *d;
                            av_log(
                                Some(&h.avctx.opts),
                                AV_LOG_DEBUG,
                                "replacement of gray gap frame\n",
                            );
                            break;
                        }
                    }
                }
            }
            let buf = h.pool[parent]
                .f
                .buf[0]
                .as_ref()
                .expect("ff_h264_build_ref_list: buf[0]");
            assert!(
                buf.ref_count() > 0,
                "ff_h264_build_ref_list: av_buffer_get_ref_count > 0"
            );
        }
    }

    if frame_mbaff(h) {
        h264_fill_mbaff_ref_list(h, sl);
    }

    0
}

/// `ff_h264_decode_ref_pic_list_reordering` (h264_refs.c).
pub fn ff_h264_decode_ref_pic_list_reordering(
    sl: &mut H264SliceContext,
    logctx: Option<&OptObject>,
) -> i32 {
    sl.nb_ref_modifications[0] = 0;
    sl.nb_ref_modifications[1] = 0;

    for list in 0..sl.list_count as usize {
        if sl.gb.get_bits1() == 0 {
            // ref_pic_list_modification_flag_l[01]
            continue;
        }

        let mut index = 0usize;
        loop {
            let op = get_ue_golomb_31(&mut sl.gb);

            if op == 3 {
                break;
            }

            if index >= sl.ref_count[list] as usize {
                av_log(logctx, AV_LOG_ERROR, "reference count overflow\n");
                return AVERROR_INVALIDDATA;
            } else if op > 2 {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!("illegal modification_of_pic_nums_idc {}\n", op),
                );
                return AVERROR_INVALIDDATA;
            }
            sl.ref_modifications[list][index].val = get_ue_golomb_long(&mut sl.gb);
            sl.ref_modifications[list][index].op = op as u8;
            sl.nb_ref_modifications[list] += 1;
            index += 1;
        }
    }

    0
}

/// `unreference_pic` (h264_refs.c).
///
/// Returns non-zero when `pic` becomes entirely unreferenced (except possibly
/// for display purposes).
pub fn unreference_pic(h: &mut H264Context, idx: usize, refmask: i32) -> bool {
    h.pool[idx].reference &= refmask;
    if h.pool[idx].reference != 0 {
        return false;
    }
    for d in h.delayed_pic.iter().flatten() {
        if *d == idx {
            h.pool[idx].reference = DELAYED_PIC_REF;
            break;
        }
    }
    true
}

/// `find_short` (h264_refs.c). Returns `(picture pool index, short_ref index)`.
pub fn find_short(h: &H264Context, frame_num: i32) -> Option<(usize, usize)> {
    for i in 0..h.short_ref_count as usize {
        let pic = h.short_ref[i].expect("find_short: short_ref");
        if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
            av_log(
                Some(&h.avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "{} {} {:p}\n",
                    i,
                    h.pool[pic].frame_num,
                    pic as *const H264Picture
                ),
            );
        }
        if h.pool[pic].frame_num == frame_num {
            return Some((pic, i));
        }
    }
    None
}

/// `remove_short_at_index` (h264_refs.c).
fn remove_short_at_index(h: &mut H264Context, i: usize) {
    assert!(
        i < h.short_ref_count as usize,
        "remove_short_at_index: i >= 0 && i < short_ref_count"
    );
    h.short_ref[i] = None;
    h.short_ref_count -= 1;
    if h.short_ref_count > 0 {
        // memmove(&h->short_ref[i], &h->short_ref[i + 1],
        //         (h->short_ref_count - i) * sizeof(H264Picture*));
        h.short_ref
            .copy_within(i + 1..=h.short_ref_count as usize, i);
    }
}

/// `remove_short` (h264_refs.c). Returns the removed picture (pool index).
pub fn remove_short(h: &mut H264Context, frame_num: i32, ref_mask: i32) -> Option<usize> {
    if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
        av_log(
            Some(&h.avctx.opts),
            AV_LOG_DEBUG,
            &format!("remove short {} count {}\n", frame_num, h.short_ref_count),
        );
    }

    if let Some((pic, i)) = find_short(h, frame_num) {
        if unreference_pic(h, pic, ref_mask) {
            remove_short_at_index(h, i);
        }
        Some(pic)
    } else {
        None
    }
}

/// `remove_long` (h264_refs.c). Returns the removed picture (pool index).
pub fn remove_long(h: &mut H264Context, i: usize, ref_mask: i32) -> Option<usize> {
    let pic = h.long_ref[i]?;
    if unreference_pic(h, pic, ref_mask) {
        assert_eq!(
            h.pool[pic].long_ref, 1,
            "remove_long: h->long_ref[i]->long_ref == 1"
        );
        h.pool[pic].long_ref = 0;
        h.long_ref[i] = None;
        h.long_ref_count -= 1;
    }
    Some(pic)
}

/// `ff_h264_remove_all_refs` (h264_refs.c).
pub fn ff_h264_remove_all_refs(h: &mut H264Context) {
    for i in 0..16 {
        remove_long(h, i, 0);
    }
    assert_eq!(h.long_ref_count, 0, "ff_h264_remove_all_refs: long_ref_count");

    if h.short_ref_count > 0 && frame_data(&h.last_pic_for_ec.f, 0) == 0 {
        ff_h264_unref_picture(&mut h.last_pic_for_ec);
        let src = h.short_ref[0].expect("ff_h264_remove_all_refs: short_ref[0]");
        ff_h264_ref_picture(&mut h.last_pic_for_ec, &h.pool[src]);
    }

    for i in 0..h.short_ref_count as usize {
        let p = h.short_ref[i].expect("ff_h264_remove_all_refs: short_ref");
        unreference_pic(h, p, 0);
        h.short_ref[i] = None;
    }
    h.short_ref_count = 0;

    h.default_ref = [H264Ref::default(); 2];
}

/// `generate_sliding_window_mmcos` (h264_refs.c).
pub fn generate_sliding_window_mmcos(h: &mut H264Context) {
    let mut nb_mmco = 0;

    if h.short_ref_count > 0
        && h.long_ref_count + h.short_ref_count
            >= h.ps.sps.expect("generate_sliding_window_mmcos: sps").ref_frame_count
        && !(field_picture(h)
            && h.first_field == 0
            && h.pool[h.cur_pic_ptr.expect("generate_sliding_window_mmcos: cur_pic_ptr")]
                .reference
                != 0)
    {
        h.mmco[0] = Mmco {
            opcode: MMCO_SHORT2UNUSED,
            short_pic_num: h.pool
                [h.short_ref[h.short_ref_count as usize - 1]
                    .expect("generate_sliding_window_mmcos: short_ref")]
            .frame_num,
            long_arg: 0,
        };
        nb_mmco = 1;
        if field_picture(h) {
            h.mmco[0].short_pic_num = h.mmco[0].short_pic_num.wrapping_mul(2);
            h.mmco[1] = Mmco {
                opcode: MMCO_SHORT2UNUSED,
                short_pic_num: h.mmco[0].short_pic_num.wrapping_add(1),
                long_arg: 0,
            };
            nb_mmco = 2;
        }
    }

    h.nb_mmco = nb_mmco;
}

/// `ff_h264_execute_ref_pic_marking` (h264_refs.c).
pub fn ff_h264_execute_ref_pic_marking(h: &mut H264Context) -> i32 {
    let sps = match h.ps.sps {
        Some(s) => s,
        None => {
            av_log(Some(&h.avctx.opts), AV_LOG_ERROR, "SPS is unset\n");
            return if h.avctx.option_int("err_detect") & AV_EF_EXPLODE != 0 {
                AVERROR_INVALIDDATA
            } else {
                0
            };
        }
    };
    let mut pps_ref_count = [0i32; 2];
    let mut current_ref_assigned = false;
    let mut err = 0i32;

    if h.explicit_ref_marking == 0 {
        generate_sliding_window_mmcos(h);
    }
    let mmco_count = h.nb_mmco;

    if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 && mmco_count == 0 {
        av_log(Some(&h.avctx.opts), AV_LOG_DEBUG, "no mmco here\n");
    }

    for i in 0..mmco_count as usize {
        if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
            av_log(
                Some(&h.avctx.opts),
                AV_LOG_DEBUG,
                &format!(
                    "mmco:{} {} {}\n",
                    h.mmco[i].opcode, h.mmco[i].short_pic_num, h.mmco[i].long_arg
                ),
            );
        }

        match h.mmco[i].opcode {
            MMCO_SHORT2UNUSED | MMCO_SHORT2LONG => {
                let mut structure = 0i32;
                let frame_num =
                    pic_num_extract(h, h.mmco[i].short_pic_num, &mut structure);
                let found = find_short(h, frame_num);

                if found.is_none() {
                    let la = h.mmco[i].long_arg as usize;
                    if h.mmco[i].opcode != MMCO_SHORT2LONG
                        || h.long_ref[la].is_none()
                        || h.pool[h.long_ref[la].unwrap()].frame_num != frame_num
                    {
                        let level = if h.short_ref_count > 0 {
                            AV_LOG_ERROR
                        } else {
                            AV_LOG_DEBUG
                        };
                        av_log(
                            Some(&h.avctx.opts),
                            level,
                            "mmco: unref short failure\n",
                        );
                        err = AVERROR_INVALIDDATA;
                    }
                    continue;
                }
                let (pic, j) = found.unwrap();
                if h.mmco[i].opcode == MMCO_SHORT2UNUSED {
                    if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
                        av_log(
                            Some(&h.avctx.opts),
                            AV_LOG_DEBUG,
                            &format!(
                                "mmco: unref short {} count {}\n",
                                h.mmco[i].short_pic_num, h.short_ref_count
                            ),
                        );
                    }
                    remove_short(h, frame_num, structure ^ PICT_FRAME);
                } else {
                    let la = h.mmco[i].long_arg as usize;
                    if h.long_ref[la] != Some(pic) {
                        remove_long(h, la, 0);
                    }

                    remove_short_at_index(h, j);
                    h.long_ref[la] = Some(pic);
                    h.pool[pic].long_ref = 1;
                    h.long_ref_count += 1;
                }
            }
            MMCO_LONG2UNUSED => {
                let mut structure = 0i32;
                let j = pic_num_extract(h, h.mmco[i].long_arg, &mut structure) as usize;
                let pic = h.long_ref[j];
                if pic.is_some() {
                    remove_long(h, j, structure ^ PICT_FRAME);
                } else if h.avctx.option_int("debug") & FF_DEBUG_MMCO != 0 {
                    av_log(
                        Some(&h.avctx.opts),
                        AV_LOG_DEBUG,
                        "mmco: unref long failure\n",
                    );
                }
            }
            MMCO_LONG => {
                // Comment below left from previous code as it is an interesting note.
                // /* First field in pair is in short term list or
                //  * at a different long term index.
                //  * This is not allowed; see 7.4.3.3, notes 2 and 3.
                //  * Report the problem and keep the pair where it is,
                //  * and mark this field valid.
                //  */
                let cur = h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr");
                if h.short_ref_count > 0 && h.short_ref[0] == Some(cur) {
                    av_log(
                        Some(&h.avctx.opts),
                        AV_LOG_ERROR,
                        "mmco: cannot assign current picture to short and long at the same time\n",
                    );
                    remove_short_at_index(h, 0);
                }

                /* make sure the current picture is not already assigned as a long ref */
                if h.pool[cur].long_ref != 0 {
                    for j in 0..h.long_ref.len() {
                        if h.long_ref[j] == Some(cur) {
                            if j != h.mmco[i].long_arg as usize {
                                av_log(
                                    Some(&h.avctx.opts),
                                    AV_LOG_ERROR,
                                    "mmco: cannot assign current picture to 2 long term references\n",
                                );
                            }
                            remove_long(h, j, 0);
                        }
                    }
                }

                let la = h.mmco[i].long_arg as usize;
                if h.long_ref[la] != Some(cur) {
                    assert_eq!(
                        h.pool[cur].long_ref, 0,
                        "ff_h264_execute_ref_pic_marking: !h->cur_pic_ptr->long_ref"
                    );
                    remove_long(h, la, 0);

                    h.long_ref[la] = Some(cur);
                    h.pool[cur].long_ref = 1;
                    h.long_ref_count += 1;
                }

                h.pool[cur].reference |= h.picture_structure;
                current_ref_assigned = true;
            }
            MMCO_SET_MAX_LONG => {
                assert!(
                    h.mmco[i].long_arg <= 16,
                    "ff_h264_execute_ref_pic_marking: long_arg <= 16"
                );
                // just remove the long term which index is greater than new max
                for j in h.mmco[i].long_arg as usize..16 {
                    remove_long(h, j, 0);
                }
            }
            MMCO_RESET => {
                while h.short_ref_count > 0 {
                    let f = h.pool
                        [h.short_ref[0].expect("ff_h264_execute_ref_pic_marking: short_ref[0]")]
                    .frame_num;
                    remove_short(h, f, 0);
                }
                for j in 0..16 {
                    remove_long(h, j, 0);
                }
                h.poc.frame_num = 0;
                h.pool[h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr")]
                    .frame_num = 0;
                h.mmco_reset = 1;
                h.pool[h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr")]
                    .mmco_reset = 1;
                for p in h.last_pocs.iter_mut() {
                    *p = i32::MIN;
                }
            }
            _ => panic!("ff_h264_execute_ref_pic_marking: av_assert0(0)"),
        }
    }

    if !current_ref_assigned {
        /* Second field of complementary field pair; the first field of
         * which is already referenced. If short referenced, it
         * should be first entry in short_ref. If not, it must exist
         * in long_ref; trying to put it on the short list here is an
         * error in the encoded bit stream (ref: 7.4.3.3, NOTE 2 and 3).
         */
        let cur = h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr");
        if h.short_ref_count > 0 && h.short_ref[0] == Some(cur) {
            /* Just mark the second field valid */
            h.pool[cur].reference |= h.picture_structure;
        } else if h.pool[cur].long_ref != 0 {
            av_log(
                Some(&h.avctx.opts),
                AV_LOG_ERROR,
                "illegal short term reference assignment for second field in complementary field pair (first field is long term)\n",
            );
            err = AVERROR_INVALIDDATA;
        } else {
            let f = h.pool[cur].frame_num;
            let pic = remove_short(h, f, 0);
            if pic.is_some() {
                av_log(
                    Some(&h.avctx.opts),
                    AV_LOG_ERROR,
                    "illegal short term buffer state detected\n",
                );
                err = AVERROR_INVALIDDATA;
            }

            if h.short_ref_count > 0 {
                // memmove(&h->short_ref[1], &h->short_ref[0],
                //         h->short_ref_count * sizeof(H264Picture*));
                h.short_ref
                    .copy_within(0..h.short_ref_count as usize, 1);
            }

            h.short_ref[0] = Some(cur);
            h.short_ref_count += 1;
            h.pool[cur].reference |= h.picture_structure;
        }
    }

    if h.long_ref_count + h.short_ref_count > sps.ref_frame_count.max(1) {
        /* We have too many reference frames, probably due to corrupted
         * stream. Need to discard one frame. Prevents overrun of the
         * short_ref and long_ref buffers.
         */
        av_log(
            Some(&h.avctx.opts),
            AV_LOG_ERROR,
            &format!(
                "number of reference frames ({}+{}) exceeds max ({}; probably corrupt input), discarding one\n",
                h.long_ref_count, h.short_ref_count, sps.ref_frame_count
            ),
        );
        err = AVERROR_INVALIDDATA;

        if h.long_ref_count > 0 && h.short_ref_count == 0 {
            let mut i = 0usize;
            while i < 16 && h.long_ref[i].is_none() {
                i += 1;
            }
            assert!(i < 16, "ff_h264_execute_ref_pic_marking: long_ref[i]");
            remove_long(h, i, 0);
        } else {
            let pic = h.short_ref[h.short_ref_count as usize - 1]
                .expect("ff_h264_execute_ref_pic_marking: short_ref");
            let f = h.pool[pic].frame_num;
            remove_short(h, f, 0);
        }
    }

    for i in 0..h.short_ref_count as usize {
        let pic = h.short_ref[i].expect("ff_h264_execute_ref_pic_marking: short_ref");
        if h.pool[pic].invalid_gap != 0 {
            let cur_frame_num =
                h.pool[h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr")]
                    .frame_num;
            let d = av_zero_extend(
                cur_frame_num.wrapping_sub(h.pool[pic].frame_num) as u32,
                sps.log2_max_frame_num as u32,
            );
            if d > sps.ref_frame_count as u32 {
                remove_short(h, h.pool[pic].frame_num, 0);
            }
        }
    }

    print_short_term(h);
    print_long_term(h);

    for i in 0..h.ps.pps_list.len() {
        if let Some(pps) = h.ps.pps_list[i] {
            pps_ref_count[0] = pps_ref_count[0].max(pps.ref_count[0] as i32);
            pps_ref_count[1] = pps_ref_count[1].max(pps.ref_count[1] as i32);
        }
    }

    // Detect unmarked random access points
    if err >= 0
        && h.long_ref_count == 0
        && (h.short_ref_count <= 2
            || (pps_ref_count[0] <= 2
                && pps_ref_count[1] <= 1
                && h.avctx.has_b_frames() != 0)
            || (pps_ref_count[0]
                <= 1 + i32::from(h.picture_structure != PICT_FRAME)
                && pps_ref_count[1] <= 1))
        && pps_ref_count[0]
            <= 2 + i32::from(h.picture_structure != PICT_FRAME)
                + 2 * i32::from(h.has_recovery_point == 0)
        && h.pool[h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr")]
            .f
            .pict_type
            == AV_PICTURE_TYPE_I
    {
        h.pool[h.cur_pic_ptr.expect("ff_h264_execute_ref_pic_marking: cur_pic_ptr")]
            .recovered |= FRAME_RECOVERED_HEURISTIC;
        if h.avctx.has_b_frames() == 0 {
            h.frame_recovered |= FRAME_RECOVERED_HEURISTIC;
        }
    }

    if h.avctx.option_int("err_detect") & AV_EF_EXPLODE != 0 {
        err
    } else {
        0
    }
}

/// `ff_h264_decode_ref_pic_marking` (h264_refs.c).
pub fn ff_h264_decode_ref_pic_marking(
    sl: &mut H264SliceContext,
    gb: &mut GetBitContext,
    nal: &H2645Nal,
    logctx: Option<&OptObject>,
) -> i32 {
    let mut nb_mmco = 0usize;

    if nal.typ == H264_NAL_IDR_SLICE {
        // FIXME fields
        gb.skip_bits1(); // broken_link
        if gb.get_bits1() != 0 {
            sl.mmco[0] = Mmco {
                opcode: MMCO_LONG,
                short_pic_num: 0,
                long_arg: 0,
            };
            nb_mmco = 1;
        }
        sl.explicit_ref_marking = 1;
    } else {
        sl.explicit_ref_marking = i32::from(gb.get_bits1() != 0);
        if sl.explicit_ref_marking != 0 {
            let mut i = 0usize;
            while i < sl.mmco.len() {
                let opcode = get_ue_golomb_31(gb);

                sl.mmco[i].opcode = opcode as u32;
                if opcode == MMCO_SHORT2UNUSED as i32 || opcode == MMCO_SHORT2LONG as i32 {
                    sl.mmco[i].short_pic_num = (sl.curr_pic_num
                        .wrapping_sub(get_ue_golomb_long(gb) as i32)
                        .wrapping_sub(1))
                        & (sl.max_pic_num - 1);
                }
                if opcode == MMCO_SHORT2LONG as i32
                    || opcode == MMCO_LONG2UNUSED as i32
                    || opcode == MMCO_LONG as i32
                    || opcode == MMCO_SET_MAX_LONG as i32
                {
                    let long_arg = get_ue_golomb_31(gb);
                    if long_arg >= 32
                        || (long_arg >= 16
                            && !(opcode == MMCO_SET_MAX_LONG as i32 && long_arg == 16)
                            && !(opcode == MMCO_LONG2UNUSED as i32
                                && field_picture_slice(sl)))
                    {
                        av_log(
                            logctx,
                            AV_LOG_ERROR,
                            &format!(
                                "illegal long ref in memory management control operation {}\n",
                                opcode
                            ),
                        );
                        sl.nb_mmco = i as i32;
                        return -1;
                    }
                    sl.mmco[i].long_arg = long_arg;
                }

                if (opcode as u32) > MMCO_LONG {
                    av_log(
                        logctx,
                        AV_LOG_ERROR,
                        &format!(
                            "illegal memory management control operation {}\n",
                            opcode
                        ),
                    );
                    sl.nb_mmco = i as i32;
                    return -1;
                }
                if opcode == MMCO_END as i32 {
                    break;
                }
                i += 1;
            }
            nb_mmco = i;
        }
    }

    sl.nb_mmco = nb_mmco as i32;

    0
}

/// `FIELD_PICTURE(sl)` (libavcodec/h264dec.h) for the slice context.
#[inline]
fn field_picture_slice(sl: &H264SliceContext) -> bool {
    sl.picture_structure != PICT_FRAME
}

// ===========================================================================
// h264_picture.c helpers reached from ff_h264_remove_all_refs
// ===========================================================================

/// `ff_h264_unref_picture` (h264_picture.c) — reduced port.
///
/// C early-returns when `!pic->f || !pic->f->buf[0]`, otherwise unrefs the
/// accessory tables and `memset`s from `offsetof(f_grain) + sizeof(f_grain)`
/// to the end of the struct. The crate's `H264Picture` has no `f_grain` /
/// `tf` / refstruct table fields, so the memset range starts at `field_poc`;
/// `pic->f` itself is intentionally left untouched (C does not unref it
/// here).
pub fn ff_h264_unref_picture(pic: &mut H264Picture) {
    if pic.f.buf[0].is_none() {
        return;
    }
    pic.field_poc = [0; 2];
    pic.poc = 0;
    pic.frame_num = 0;
    pic.mmco_reset = 0;
    pic.pic_id = 0;
    pic.long_ref = 0;
    pic.ref_poc = [[[0; 32]; 2]; 2];
    pic.ref_count = [[0; 2]; 2];
    pic.mbaff = 0;
    pic.field_picture = 0;
    pic.reference = 0;
    pic.recovered = 0;
    pic.invalid_gap = 0;
    pic.gray = 0;
    pic.pps = None;
    pic.mb_width = 0;
    pic.mb_height = 0;
    pic.mb_stride = 0;
}

/// `ff_h264_ref_picture` (h264_picture.c) — reduced port.
///
/// C asserts `!dst->f->buf[0]` and `src->f->buf[0]`, refs the frame buffers
/// (`ff_thread_ref_frame`) and copies the picture parameters
/// (`h264_copy_picture_params`, which notably does **not** copy `pic_id`).
pub fn ff_h264_ref_picture(dst: &mut H264Picture, src: &H264Picture) {
    assert!(dst.f.buf[0].is_none(), "ff_h264_ref_picture: !dst->f->buf[0]");
    assert!(src.f.buf[0].is_some(), "ff_h264_ref_picture: src->f->buf[0]");
    // ff_thread_ref_frame: share the frame buffers (refcount bump).
    dst.f = src.f.clone();
    // h264_copy_picture_params
    dst.field_poc = src.field_poc;
    dst.ref_poc = src.ref_poc;
    dst.ref_count = src.ref_count;
    dst.poc = src.poc;
    dst.frame_num = src.frame_num;
    dst.mmco_reset = src.mmco_reset;
    dst.long_ref = src.long_ref;
    dst.mbaff = src.mbaff;
    dst.field_picture = src.field_picture;
    dst.reference = src.reference;
    dst.recovered = src.recovered;
    dst.gray = src.gray;
    dst.invalid_gap = src.invalid_gap;
    dst.mb_width = src.mb_width;
    dst.mb_height = src.mb_height;
    dst.mb_stride = src.mb_stride;
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::GetBitContext;
    use rustmpeg_util::frame::{picture_type, AVBuffer, AVFrame};

    fn pic(h: &mut H264Context, slot: usize, frame_num: i32, poc: i32, reference: i32) {
        let p = &mut h.pool[slot];
        *p = H264Picture::default();
        let mut f = AVFrame::new();
        f.buf[0] = Some(AVBuffer::from_bytes(&[0u8; 64]));
        f.buf[1] = Some(AVBuffer::from_bytes(&[0u8; 64]));
        f.buf[2] = Some(AVBuffer::from_bytes(&[0u8; 64]));
        f.linesize[0] = 16;
        f.linesize[1] = 8;
        f.linesize[2] = 8;
        f.width = 16;
        f.height = 16;
        f.pict_type = picture_type::I;
        p.f = f;
        p.frame_num = frame_num;
        p.poc = poc;
        p.field_poc = [poc, poc + 1];
        p.reference = reference;
    }

    fn ctx() -> H264Context {
        let mut h = H264Context::new();
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 16,
        });
        h.ps.pps_list[0] = Some(Pps {
            ref_count: [1, 1],
            cabac: false,
        });
        h
    }

    #[test]
    fn pic_num_extract_frame_and_field() {
        let h = ctx();
        let mut structure = -1;
        assert_eq!(pic_num_extract(&h, 5, &mut structure), 5);
        assert_eq!(structure, PICT_FRAME);
        let mut h = h;
        h.picture_structure = PICT_TOP_FIELD;
        assert_eq!(pic_num_extract(&h, 6, &mut structure), 3);
        assert_eq!(structure, PICT_BOTTOM_FIELD);
        assert_eq!(pic_num_extract(&h, 7, &mut structure), 3);
        assert_eq!(structure, PICT_TOP_FIELD);
    }

    #[test]
    fn add_sorted_orders() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 10, PICT_FRAME);
        pic(&mut h, 1, 1, 2, PICT_FRAME);
        pic(&mut h, 2, 2, 6, PICT_FRAME);
        pic(&mut h, 3, 3, 2, PICT_FRAME);
        h.short_ref = [Some(0), Some(1), Some(2), Some(3), None, None, None, None,
                       None, None, None, None, None, None, None, None,
                       None, None, None, None, None, None, None, None,
                       None, None, None, None, None, None, None, None];
        h.short_ref_count = 4;
        let mut sorted = [None; 32];
        let len = add_sorted(&mut sorted, &h, 4, 5, 0);
        let v: Vec<usize> = sorted[..len].iter().flatten().copied().collect();
        assert_eq!(v, [2, 0]);
        let len = add_sorted(&mut sorted, &h, 4, 5, 1);
        let v: Vec<usize> = sorted[..len].iter().flatten().copied().collect();
        assert_eq!(v, [3]);
        let len = add_sorted(&mut sorted, &h, 4, 10, 0);
        let v: Vec<usize> = sorted[..len].iter().flatten().copied().collect();
        assert!(v.is_empty());
    }

    #[test]
    fn build_def_list_frame_field_long() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 0, PICT_FRAME);
        pic(&mut h, 1, 1, 2, PICT_FRAME);
        pic(&mut h, 2, 2, 4, PICT_FRAME);
        h.short_ref = [Some(2), Some(1), Some(0), None, None, None, None, None,
                       None, None, None, None, None, None, None, None,
                       None, None, None, None, None, None, None, None,
                       None, None, None, None, None, None, None, None];
        h.short_ref_count = 3;
        let mut def = [H264Ref::default(); 48];
        let len = build_def_list(&mut def, &mut h.pool, &h.short_ref, 3, false, PICT_FRAME);
        assert_eq!(len, 3);
        assert_eq!(def[0].parent, Some(2));
        assert_eq!(def[0].pic_id, 2);
        assert_eq!(def[1].parent, Some(1));
        assert_eq!(def[2].parent, Some(0));

        let len = build_def_list(&mut def, &mut h.pool, &h.short_ref, 3, false, PICT_TOP_FIELD);
        assert_eq!(len, 6);
        assert_eq!(def[0].pic_id, 5);
        assert_eq!(def[0].reference, PICT_TOP_FIELD);
        assert_eq!(def[1].pic_id, 4);
        assert_eq!(def[1].reference, PICT_BOTTOM_FIELD);
        assert_eq!(def[1].linesize[0], 32);

        let len = build_def_list(&mut def, &mut h.pool, &h.short_ref, 3, true, PICT_FRAME);
        assert_eq!(len, 3);
        assert_eq!(def[0].pic_id, 0);
        assert_eq!(def[2].pic_id, 2);
    }

    #[test]
    fn pic_as_field_bottom() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 0, PICT_FRAME);
        let mut r = H264Ref::default();
        ref_from_h264pic(&mut r, &h.pool, 0);
        pic_as_field(&mut r, &h.pool, PICT_BOTTOM_FIELD);
        assert_eq!(r.reference, PICT_BOTTOM_FIELD);
        assert_eq!(r.linesize[0], 32);
        assert_eq!(r.poc, 1);
        assert_eq!(r.data[0], frame_data(&h.pool[0].f, 0) + 16);
    }

    #[test]
    fn av_zero_extend_bounds() {
        assert_eq!(av_zero_extend(0x1234, 8), 0x34);
        assert_eq!(av_zero_extend(0xffff_ffff, 16), 0xffff);
        assert_eq!(av_zero_extend(5, 4), 5);
    }

    #[test]
    fn decode_ref_pic_list_reordering_ops() {
        // flag=1, (0,0), (1,1), (2,2), end  (20 bits, MSB first)
        let bits: [u8; 4] = [0xE9, 0x36, 0x40, 0x00];
        let gb = GetBitContext::init_get_bits(&bits);
        let mut sl = H264SliceContext::new(gb);
        sl.list_count = 1;
        sl.ref_count = [3, 1];
        assert_eq!(
            ff_h264_decode_ref_pic_list_reordering(&mut sl, None),
            0
        );
        assert_eq!(sl.nb_ref_modifications[0], 3);
        assert_eq!(sl.ref_modifications[0][0].op, 0);
        assert_eq!(sl.ref_modifications[0][0].val, 0);
        assert_eq!(sl.ref_modifications[0][1].op, 1);
        assert_eq!(sl.ref_modifications[0][1].val, 1);
        assert_eq!(sl.ref_modifications[0][2].op, 2);
        assert_eq!(sl.ref_modifications[0][2].val, 2);
    }

    #[test]
    fn decode_ref_pic_marking_idr() {
        // IDR: broken_link=0, long_reference_flag=1
        let bits: [u8; 1] = [0b01000000];
        let mut gb = GetBitContext::init_get_bits(&bits);
        let mut sl = H264SliceContext::new(GetBitContext::init_get_bits(&[]));
        let nal = H2645Nal {
            typ: H264_NAL_IDR_SLICE,
        };
        assert_eq!(ff_h264_decode_ref_pic_marking(&mut sl, &mut gb, &nal, None), 0);
        assert_eq!(sl.nb_mmco, 1);
        assert_eq!(sl.mmco[0].opcode, MMCO_LONG);
        assert_eq!(sl.explicit_ref_marking, 1);
    }

    #[test]
    fn execute_ref_pic_marking_sliding_window() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 0, PICT_FRAME);
        pic(&mut h, 1, 1, 2, PICT_FRAME);
        h.short_ref[0] = Some(1);
        h.short_ref[1] = Some(0);
        h.short_ref_count = 2;
        h.cur_pic_ptr = Some(2);
        pic(&mut h, 2, 2, 4, 0);
        h.ps.sps = Some(Sps {
            log2_max_frame_num: 8,
            ref_frame_count: 2,
        });
        assert_eq!(ff_h264_execute_ref_pic_marking(&mut h), 0);
        assert_eq!(h.short_ref_count, 2);
        assert_eq!(h.short_ref[0], Some(2));
        assert_eq!(h.short_ref[1], Some(1));
    }

    #[test]
    fn remove_all_refs_clears() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 0, PICT_FRAME);
        pic(&mut h, 1, 1, 2, PICT_FRAME);
        h.short_ref[0] = Some(0);
        h.short_ref_count = 1;
        h.long_ref[0] = Some(1);
        h.long_ref_count = 1;
        h.pool[1].long_ref = 1;
        h.delayed_pic[0] = Some(0);
        ff_h264_remove_all_refs(&mut h);
        assert_eq!(h.short_ref_count, 0);
        assert_eq!(h.long_ref_count, 0);
        assert!(h.short_ref.iter().all(|x| x.is_none()));
        assert!(h.long_ref.iter().all(|x| x.is_none()));
        assert_eq!(h.default_ref[0], H264Ref::default());
    }

    #[test]
    fn build_ref_list_p_frame() {
        let mut h = ctx();
        pic(&mut h, 0, 0, 0, PICT_FRAME);
        pic(&mut h, 1, 1, 2, PICT_FRAME);
        pic(&mut h, 2, 2, 4, PICT_FRAME);
        h.short_ref[0] = Some(2);
        h.short_ref[1] = Some(1);
        h.short_ref[2] = Some(0);
        h.short_ref_count = 3;
        h.cur_pic_ptr = Some(3);
        pic(&mut h, 3, 3, 6, 0);
        let mut sl = H264SliceContext::new(GetBitContext::init_get_bits(&[]));
        sl.slice_type_nos = AV_PICTURE_TYPE_P;
        sl.picture_structure = PICT_FRAME;
        sl.list_count = 1;
        sl.ref_count = [3, 1];
        sl.curr_pic_num = 3;
        sl.max_pic_num = 8;
        assert_eq!(ff_h264_build_ref_list(&mut h, &mut sl), 0);
        assert_eq!(sl.ref_list[0][0].parent, Some(2));
        assert_eq!(sl.ref_list[0][1].parent, Some(1));
        assert_eq!(sl.ref_list[0][2].parent, Some(0));
        assert_eq!(h.default_ref[0].parent, Some(2));
    }
}
