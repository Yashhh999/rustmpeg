//! LCEVC decoder wrapper — literal port of `libavcodec/lcevcdec.c`
//! (FFmpeg release/9.1), plus the reachable surface of its dependencies:
//!
//! * `libavcodec/lcevcdec.h` — the `FFLCEVCContext` / `FFLCEVCFrame`
//!   structures and the `FF_LCEVCDEC_*` init states.
//! * `<LCEVC/lcevc_dec.h>` (V-Nova LCEVCdec SDK) — the external decoder
//!   API: `LCEVC_ColorFormat`, `LCEVC_ReturnCode`, `LCEVC_LogLevel`,
//!   `LCEVC_Event`, `LCEVC_ColorRange`, `LCEVC_PictureDesc`,
//!   `LCEVC_PicturePlaneDesc`, `LCEVC_DecodeInformation`,
//!   `LCEVC_PictureHandle`, `LCEVC_DecoderHandle` and the
//!   `LCEVC_DefaultPictureDesc` helper.
//! * `libavcodec/lcevctab.h` — the [`FF_LCEVC_DEPTH_TYPE`] /
//!   [`FF_LCEVC_RESOLUTION_TYPE`] tables (ported in
//!   [`crate::lcevc_parser`], reused here).
//! * `libavcodec/cbs_lcevc.h` — the CBS LCEVC machinery (ported in
//!   [`crate::cbs_lcevc`], reused here for [`ff_lcevc_parse_frame`]).
//!
//! # What this file is
//!
//! `lcevcdec.c` is **not** an LCEVC decoder.  It is the FFmpeg-side
//! *integration wrapper* around the external V-Nova `liblcevc-dec` shared
//! library: the base decoders (H.264/HEVC/MPEG-2/VVC/...) attach the
//! enhancement NALs to frames as `AV_FRAME_DATA_LCEVC` side data, and this
//! module (a) parses the enhancement access unit to learn the enhanced
//! resolution / pixel format ([`ff_lcevc_parse_frame`], used by the generic
//! decode core before buffer allocation) and (b) drives the external decoder
//! picture pipeline ([`ff_lcevc_process`], installed as the frame
//! post-process hook).  Everything else — the picture descriptor plumbing,
//! the passthrough-mode logic, the option table, the log-event bridge — is
//! FFmpeg-side glue around the external library.
//!
//! # Rust model
//!
//! ## The external library boundary
//!
//! Rustmpeg does **not** link `liblcevc-dec`.  The whole liblcevc API used by
//! `lcevcdec.c` is modelled as the [`LcevcDecoderApi`] trait (one method per
//! C function, Rust-idiomatic signatures) and [`LcevcDecoderHandle`] (a
//! `Box<dyn LcevcDecoderApi>` handle, `Deref`/`DerefMut` to the trait so the
//! ported call sites read like the C).  [`lcevc_create_decoder`] is the
//! `LCEVC_CreateDecoder` factory: it returns `None` because no backend is
//! linked, which is exactly the C `LCEVC_CreateDecoder(...) != LCEVC_Success`
//! path — [`lcevc_init`] then logs "Failed to create LCEVC decoder" and
//! returns `AVERROR_EXTERNAL`, and [`ff_lcevc_process`] propagates it.  A
//! build that links the real library (or a test mock) implements the trait
//! and plugs it in through [`LcevcDecoderHandle::new`].
//!
//! The C `void *userData` picture user-data is modelled as
//! `Option<Arc<AVFrame>>`: FFmpeg only ever passes an `AVFrame *`
//! (`av_frame_clone(in)`), and the decoder stores/returns the pointer.  The
//! C `void *logctx` of [`event_callback`] is `Option<&OptObject>` (the
//! `av_log` context type); the C passes the `FFLCEVCContext *` whose first
//! member is the `AVClass *` — not expressible in safe Rust, so the ported
//! callback logs with `None` (house convention).
//!
//! ## CBS
//!
//! [`FFLCEVCContext::cbc`] is the LCEVC CBS private context
//! ([`crate::cbs_lcevc::CodedBitstreamLCEVCContext`]) and [`FFLCEVCContext::frag`]
//! the LCEVC CBS fragment ([`crate::cbs_lcevc::CodedBitstreamFragment`]).
//! The `cbs_lcevc` module is self-contained (it ports `cbs_lcevc.c` +
//! `cbs_lcevc_syntax_template.c` + the reachable `cbs_sei`/`h2645_parse`
//! machinery with its own fragment/unit types) and exposes
//! `CodedBitstreamLCEVCContext::read()` as the exact `ff_cbs_read(ctx, frag,
//! NULL, data, size)` equivalent (fill fragment data, `split_fragment`,
//! `cbs_read_fragment_content`).  The generic `crate::cbs` framework is not
//! wired for LCEVC in this crate; the `decompose_unit_types` list
//! (`LCEVC_IDR_NUT`, `LCEVC_NON_IDR_NUT`) is behaviourally equivalent to the
//! `cbs_lcevc` read path's decompose-every-unit + `AVERROR_ENOSYS` skip
//! (a non-IDR/NON_IDR unit ends with `content == NULL` either way).
//!
//! ## Ownership
//!
//! The C allocates the context with `av_refstruct_alloc_ext(..., lcevc_free)`
//! and shares it by refcount with the frame pool entries
//! (`frame_ctx->lcevc = av_refstruct_ref(...)`).  The Rust model keeps the
//! C allocation: [`ff_lcevc_alloc`] returns `AVRefStruct<FFLCEVCContext>`
//! with `lcevc_free` as the free callback, and [`FFLCEVCFrame::lcevc`] is
//! the refcounted handle.  The C hands out `&mut FFLCEVCContext`
//! unconditionally; the local `AVRefStruct::data_mut()` requires exclusivity,
//! so the ported public functions take `&mut FFLCEVCContext` **explicitly**
//! (the caller obtains it from its own handle).  The frame's `lcevc` handle
//! is kept for struct fidelity and for the future decode-core integration
//! that installs the post-process hook; it is cleared by the pool's reset
//! callback exactly like the C `av_refstruct_unref(&frame->lcevc)`.
//!
//! ## Frame pool
//!
//! [`FFLCEVCContext::frame_pool`] is the C `av_refstruct_pool_alloc_ext`
//! pool of [`FFLCEVCFrame`] with the three ported callbacks
//! ([`lcevc_frame_init_cb`] / [`lcevc_frame_reset_cb`] /
//! [`lcevc_frame_free_entry_cb`]).  `av_frame_alloc()` is infallible in the
//! local model, so the init callback's `AVERROR(ENOMEM)` path is
//! unreachable.
//!
//! # Traps (bit-exactness)
//!
//! * **`map_format` uses the native-endian pixel-format aliases**: the C
//!   `AV_PIX_FMT_YUV420P10` / `AV_PIX_FMT_GRAY10` / ... resolve to the
//!   `*LE` enum values on this little-endian host (same convention as
//!   `lcevc_parser.rs`).
//! * **`lcevc_send_frame` returns 1 (not 0) for the passthrough / no-side-data
//!   / unknown-format cases**, and `ff_lcevc_process` converts a positive
//!   return to 0 (`return ret < 0 ? ret : 0`).  A return of 1 means "base
//!   frame passes through unchanged".  The early `return 1` does **not**
//!   increment `lcevc->last_pts` (the C `end:` label is only reached by the
//!   fall-through and `goto end` paths); every other path increments it.
//! * **`lcevc_init` sets `initialized = FF_LCEVCDEC_FAIL` first** and only
//!   sets `FF_LCEVCDEC_INIT` after `LCEVC_InitializeDecoder` succeeds.  The
//!   `LCEVC_ConfigureDecoderInt(decoder, "log_level", level)` return value
//!   is *ignored* (the C does not check it); the `threads`,
//!   `passthrough_mode`, `allow_dithering` and `highlight_residuals`
//!   configuration failures destroy the decoder and return
//!   `AVERROR_EXTERNAL`.
//! * **`generate_output` copies the base frame's properties into the
//!   enhanced frame context** (`av_frame_copy_props(frame_ctx->frame,
//!   info.baseUserData)`) and then *moves* the enhanced frame into the
//!   output (`av_frame_move_ref(out, frame_ctx->frame)`); the output's
//!   crop/SAR/colour fields are then overwritten from the picture descriptor,
//!   and `out->width/height` are the descriptor's *plus* the crop offsets.
//! * **`out->color_range` is forced to `AVCOL_RANGE_UNSPECIFIED` first**, then
//!   set to JPEG/MPEG only for `LCEVC_ColorRange_Full`/`_Limited`.
//! * **`lcevc_flush_pictures` ignores `LCEVC_GetPictureUserData`'s return
//!   value** and frees the returned base frame; it loops until
//!   `LCEVC_ReceiveDecoderBase` returns `LCEVC_Again`.
//! * **`event_callback` parses the log level with `sscanf(data, "%u ", ...)`
//!   but logs `data + 2`** (a fixed 2-byte offset, not the sscanf end
//!   position).  `level_map[0] == 0` makes level 0 (`LCEVC_LogDisabled`)
//!   rejected by the `!level_map[level]` check.  `size < 3` is rejected
//!   before the sscanf.
//! * **`ff_lcevc_parse_frame` returns 0 when the GLOBAL_CONFIG process block
//!   is absent** (`ff_cbs_lcevc_find_process_block` < 0 is mapped to 0), and
//!   always resets the fragment (`ff_cbs_fragment_reset`) before returning,
//!   including on the `ff_cbs_read` error path.
//! * **`ff_lcevc_alloc`'s leftover-option check is `av_dict_iterate(*options,
//!   NULL)` after `av_opt_set_dict2`** — an unknown option is
//!   `AVERROR_OPTION_NOT_FOUND` (not `AVERROR_OPTION_NOT_FOUND` from the
//!   setter).  `lcevc->loglevel` is set *before* the dict is applied and is
//!   not an option.
//! * **The `pipeline` option is `AV_OPT_TYPE_STRING` with default NULL**;
//!   `av_opt_get` returns an empty string for an unset string option unless
//!   `AV_OPT_ALLOW_NULL` is passed — the port reads it back with
//!   `av_opt_get(..., 0, ...)` and treats the empty-string result as `None`
//!   (the C `lcevc->pipeline` stays NULL).
//! * **`LCEVC_DefaultPictureDesc` defaults**: zero-filled descriptor with
//!   `width`/`height`/`colorFormat` set and the colour primaries / matrix /
//!   transfer characteristics defaulted to their `Unspecified` (2) values,
//!   SAR numerator 0 / denominator 1.  The FFmpeg-side code overwrites every
//!   one of those fields except `hdrStaticInfo` (zero) before the descriptor
//!   is observable, so the exact defaults are not observable through the
//!   FFmpeg integration.
//!
//! # Documented limits / deviations
//!
//! * **No liblcevc-dec backend**: [`lcevc_create_decoder`] returns `None`;
//!   [`lcevc_init`] therefore always fails with `AVERROR_EXTERNAL` and the
//!   data path ([`lcevc_send_frame`] / [`generate_output`] /
//!   [`lcevc_receive_frame`]) is only reachable through a user-supplied
//!   [`LcevcDecoderApi`] implementation (tests / a future FFI backend).
//! * **`ff_lcevc_process` takes the context explicitly**: the C recovers
//!   `frame_ctx` from `frame->private_ref` (`FrameDecodeData::
//!   post_process_opaque`); the local decode core does not model
//!   `FrameDecodeData` (`rustmpeg-codec-core::decode` documents
//!   `ff_attach_decode_data()` as a no-op), so the frame context is a
//!   parameter.  `logctx` (`void *`, unused in C) is
//!   `Option<&mut dyn Any>`.
//! * **`av_log` context**: the C logs with the `FFLCEVCContext *` (an
//!   AVOptions object); the port logs with `None` (house convention, see
//!   `cbs_lcevc.rs`).  Log text is otherwise byte-identical.
//! * **`av_assert0` sites** are `assert!`/`expect` (the C contract is a hard
//!   invariant).  Allocation failure is not modellable (`Vec`/`Box` abort on
//!   OOM); the logical `AVERROR(ENOMEM)` returns are preserved where the C
//!   checks them.
//! * **The C `av_freep(&lcevc->frag)` / `ff_cbs_fragment_free` /
//!   `ff_cbs_close` / `av_refstruct_pool_uninit` / `av_opt_free`** are
//!   automatic Drop of the corresponding Rust fields; `lcevc_free` only
//!   performs the external-library cleanup (flush + destroy) exactly like
//!   the C.
//! * **`LCEVC_DecodeInformation.baseUserData`** is `Option<Arc<AVFrame>>`
//!   (the C `void *`); the C `av_frame_copy_props` NULL-dereference on a
//!   missing user data is modelled as a skip.
//! * **`LCEVC_PicturePlaneDesc.firstSample`** is a raw `*mut u8` (the C
//!   `uint8_t *`), computed from the `AVFrame` plane buffers with safe
//!   `usize` arithmetic; dereferencing it is the external backend's job.
//!
//! # Ported functions
//!
//! * `map_format` / `alloc_base_frame` / `alloc_enhanced_frame`
//! * `lcevc_flush_pictures` / `ff_lcevc_flush`
//! * `lcevc_send_frame` / `generate_output` / `lcevc_receive_frame`
//! * `level_map` / `event_callback`
//! * `lcevc_free` / `lcevc_frame_init_cb` / `lcevc_frame_reset_cb` /
//!   `lcevc_frame_free_entry_cb`
//! * `get_log_level` / `lcevc_init`
//! * `ff_lcevc_process` / `ff_lcevc_parse_frame`
//! * `lcevc_opts` / `lcevcdec_context_class` / `ff_lcevc_alloc`
//! * the liblcevc API surface: `LCEVC_DefaultPictureDesc` and the
//!   `LcevcDecoderApi` trait (the external boundary)

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::unused_self,
    non_camel_case_types
)]

use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_util::error::{averror, AVERROR_EXTERNAL, AVERROR_OPTION_NOT_FOUND};
use rustmpeg_util::frame::frame_color::AVCOL_RANGE_UNSPECIFIED;
use rustmpeg_util::frame::{
    av_frame_clone, av_frame_copy_props, av_frame_get_side_data, av_frame_remove_side_data,
    av_frame_unref, AVFrame,
};
use rustmpeg_util::log::{av_default_item_name, av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_FATAL, AV_LOG_INFO, AV_LOG_QUIET, AV_LOG_TRACE, AV_LOG_WARNING};
use rustmpeg_util::opt::{
    av_dict_iterate, av_opt_get, av_opt_get_int, av_opt_set_defaults, av_opt_set_dict2, class_category,
    AVClass, AVDictionary, AVOption, AVOptionType, OptDefaultValue, OptObject, AV_OPT_FLAG_DECODING_PARAM,
    AV_OPT_FLAG_VIDEO_PARAM,
};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_NV12, AV_PIX_FMT_NV21, AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P10LE,
};
use rustmpeg_util::refstruct::{
    av_refstruct_alloc_ext, av_refstruct_pool_alloc_ext, av_refstruct_unref, AVRefStruct,
    AVRefStructFree, AVRefStructInit, AVRefStructPool, AVRefStructReset,
    AVRefStructFreeEntry,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
use rustmpeg_util::AVERROR_BUG;

use crate::cbs_lcevc::{
    self, CodedBitstreamFragment, CodedBitstreamLCEVCContext, LcevcPayload,
    LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
};
use crate::lcevc_parser::{FF_LCEVC_DEPTH_TYPE, FF_LCEVC_RESOLUTION_TYPE};

/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);

/// `AV_VIDEO_MAX_PLANES` (libavutil/frame.h).
pub const AV_VIDEO_MAX_PLANES: usize = 4;

/// `AV_PIX_FMT_GRAY10LE` (libavutil/pixfmt.h) — not re-exported by
/// `rustmpeg_util::pixfmt`; the number is the stable enum value.
const AV_PIX_FMT_GRAY10LE: i32 = 168;

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.h — init states
// ---------------------------------------------------------------------------

/// `FF_LCEVCDEC_UNINIT` (lcevcdec.h).
pub const FF_LCEVCDEC_UNINIT: i32 = 0;
/// `FF_LCEVCDEC_INIT` (lcevcdec.h).
pub const FF_LCEVCDEC_INIT: i32 = 1;
/// `FF_LCEVCDEC_FAIL` (lcevcdec.h).
pub const FF_LCEVCDEC_FAIL: i32 = 2;

/// `AV_FRAME_DATA_LCEVC` (libavutil/frame.h) — `AVFrameSideDataType` value 28.
pub const AV_FRAME_DATA_LCEVC: i32 = 28;

/// `AVCOL_RANGE_MPEG` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AVCOL_RANGE_JPEG` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_JPEG: i32 = 2;

// AVPixelFormat values not re-exported by `rustmpeg_util::pixfmt` (the numbers
// are the stable FFmpeg enum values; the C `AV_PIX_FMT_*` native aliases are
// little-endian on this platform, like `lcevc_parser.rs`).
const AV_PIX_FMT_YUV420P12: i32 = 123; // AV_PIX_FMT_YUV420P12LE
const AV_PIX_FMT_YUV420P14: i32 = 125; // AV_PIX_FMT_YUV420P14LE
const AV_PIX_FMT_YUV422P12: i32 = 127; // AV_PIX_FMT_YUV422P12LE
const AV_PIX_FMT_YUV422P14: i32 = 129; // AV_PIX_FMT_YUV422P14LE
const AV_PIX_FMT_YUV444P12: i32 = 131; // AV_PIX_FMT_YUV444P12LE
const AV_PIX_FMT_YUV444P14: i32 = 133; // AV_PIX_FMT_YUV444P14LE
const AV_PIX_FMT_GRAY12: i32 = 166; // AV_PIX_FMT_GRAY12LE
const AV_PIX_FMT_GRAY14: i32 = 181; // AV_PIX_FMT_GRAY14LE

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — LCEVC_ColorFormat
// ---------------------------------------------------------------------------

/// `LCEVC_ColorFormat_Unknown` (lcevc_dec.h).
pub const LCEVC_ColorFormat_Unknown: i32 = 0;
/// `LCEVC_I420_8`.
pub const LCEVC_I420_8: i32 = 1001;
/// `LCEVC_I420_10_LE`.
pub const LCEVC_I420_10_LE: i32 = 1002;
/// `LCEVC_I420_12_LE`.
pub const LCEVC_I420_12_LE: i32 = 1003;
/// `LCEVC_I420_14_LE`.
pub const LCEVC_I420_14_LE: i32 = 1004;
/// `LCEVC_I420_16_LE`.
pub const LCEVC_I420_16_LE: i32 = 1005;
/// `LCEVC_I422_8`.
pub const LCEVC_I422_8: i32 = 1201;
/// `LCEVC_I422_10_LE`.
pub const LCEVC_I422_10_LE: i32 = 1202;
/// `LCEVC_I422_12_LE`.
pub const LCEVC_I422_12_LE: i32 = 1203;
/// `LCEVC_I422_14_LE`.
pub const LCEVC_I422_14_LE: i32 = 1204;
/// `LCEVC_I422_16_LE`.
pub const LCEVC_I422_16_LE: i32 = 1205;
/// `LCEVC_I444_8`.
pub const LCEVC_I444_8: i32 = 1401;
/// `LCEVC_I444_10_LE`.
pub const LCEVC_I444_10_LE: i32 = 1402;
/// `LCEVC_I444_12_LE`.
pub const LCEVC_I444_12_LE: i32 = 1403;
/// `LCEVC_I444_14_LE`.
pub const LCEVC_I444_14_LE: i32 = 1404;
/// `LCEVC_I444_16_LE`.
pub const LCEVC_I444_16_LE: i32 = 1405;
/// `LCEVC_NV12_8`.
pub const LCEVC_NV12_8: i32 = 2001;
/// `LCEVC_NV21_8`.
pub const LCEVC_NV21_8: i32 = 2002;
/// `LCEVC_P010_10`.
pub const LCEVC_P010_10: i32 = 2101;
/// `LCEVC_P016_16`.
pub const LCEVC_P016_16: i32 = 2102;
/// `LCEVC_RGB_8`.
pub const LCEVC_RGB_8: i32 = 3001;
/// `LCEVC_BGR_8`.
pub const LCEVC_BGR_8: i32 = 3002;
/// `LCEVC_RGBA_8`.
pub const LCEVC_RGBA_8: i32 = 3003;
/// `LCEVC_BGRA_8`.
pub const LCEVC_BGRA_8: i32 = 3004;
/// `LCEVC_ARGB_8`.
pub const LCEVC_ARGB_8: i32 = 3005;
/// `LCEVC_ABGR_8`.
pub const LCEVC_ABGR_8: i32 = 3006;
/// `LCEVC_RGBA_10_2_LE`.
pub const LCEVC_RGBA_10_2_LE: i32 = 4001;
/// `LCEVC_GRAY_8`.
pub const LCEVC_GRAY_8: i32 = 5001;
/// `LCEVC_GRAY_10_LE`.
pub const LCEVC_GRAY_10_LE: i32 = 5002;
/// `LCEVC_GRAY_12_LE`.
pub const LCEVC_GRAY_12_LE: i32 = 5003;
/// `LCEVC_GRAY_14_LE`.
pub const LCEVC_GRAY_14_LE: i32 = 5004;
/// `LCEVC_GRAY_16_LE`.
pub const LCEVC_GRAY_16_LE: i32 = 5005;

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — LCEVC_ReturnCode
// ---------------------------------------------------------------------------

/// `LCEVC_Success`.
pub const LCEVC_Success: i32 = 0;
/// `LCEVC_Again`.
pub const LCEVC_Again: i32 = -1;
/// `LCEVC_NotFound`.
pub const LCEVC_NotFound: i32 = -2;
/// `LCEVC_Error`.
pub const LCEVC_Error: i32 = -3;
/// `LCEVC_Uninitialized`.
pub const LCEVC_Uninitialized: i32 = -4;
/// `LCEVC_Initialized`.
pub const LCEVC_Initialized: i32 = -5;
/// `LCEVC_InvalidParam`.
pub const LCEVC_InvalidParam: i32 = -6;
/// `LCEVC_NotSupported`.
pub const LCEVC_NotSupported: i32 = -7;
/// `LCEVC_Flushed`.
pub const LCEVC_Flushed: i32 = -8;
/// `LCEVC_Timeout`.
pub const LCEVC_Timeout: i32 = -9;

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — LCEVC_LogLevel
// ---------------------------------------------------------------------------

/// `LCEVC_LogDisabled`.
pub const LCEVC_LogDisabled: i32 = 0;
/// `LCEVC_LogFatal`.
pub const LCEVC_LogFatal: i32 = 1;
/// `LCEVC_LogError`.
pub const LCEVC_LogError: i32 = 2;
/// `LCEVC_LogWarning`.
pub const LCEVC_LogWarning: i32 = 3;
/// `LCEVC_LogInfo`.
pub const LCEVC_LogInfo: i32 = 4;
/// `LCEVC_LogDebug`.
pub const LCEVC_LogDebug: i32 = 5;
/// `LCEVC_LogTrace`.
pub const LCEVC_LogTrace: i32 = 6;
/// `LCEVC_LogLevelCount`.
pub const LCEVC_LogLevelCount: i32 = 7;

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — LCEVC_Event
// ---------------------------------------------------------------------------

/// `LCEVC_Log`.
pub const LCEVC_Log: i32 = 0;
/// `LCEVC_Exit`.
pub const LCEVC_Exit: i32 = 1;
/// `LCEVC_CanSendBase`.
pub const LCEVC_CanSendBase: i32 = 2;
/// `LCEVC_CanSendEnhancement`.
pub const LCEVC_CanSendEnhancement: i32 = 3;
/// `LCEVC_CanSendPicture`.
pub const LCEVC_CanSendPicture: i32 = 4;
/// `LCEVC_CanReceive`.
pub const LCEVC_CanReceive: i32 = 5;
/// `LCEVC_BasePictureDone`.
pub const LCEVC_BasePictureDone: i32 = 6;
/// `LCEVC_OutputPictureDone`.
pub const LCEVC_OutputPictureDone: i32 = 7;
/// `LCEVC_CanSendRender`.
pub const LCEVC_CanSendRender: i32 = 8;
/// `LCEVC_CanReceiveRender`.
pub const LCEVC_CanReceiveRender: i32 = 9;
/// `LCEVC_EventCount`.
pub const LCEVC_EventCount: i32 = 10;

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — LCEVC_ColorRange / ColorPrimaries /
// MatrixCoefficients / TransferCharacteristics / PictureFlag
// ---------------------------------------------------------------------------

/// `LCEVC_ColorRange_Unknown`.
pub const LCEVC_ColorRange_Unknown: i32 = 0;
/// `LCEVC_ColorRange_Full`.
pub const LCEVC_ColorRange_Full: i32 = 1;
/// `LCEVC_ColorRange_Limited`.
pub const LCEVC_ColorRange_Limited: i32 = 2;

/// `LCEVC_ColorPrimaries_Reserved_0`.
pub const LCEVC_ColorPrimaries_Reserved_0: i32 = 0;
/// `LCEVC_ColorPrimaries_BT709`.
pub const LCEVC_ColorPrimaries_BT709: i32 = 1;
/// `LCEVC_ColorPrimaries_Unspecified`.
pub const LCEVC_ColorPrimaries_Unspecified: i32 = 2;

/// `LCEVC_MatrixCoefficients_IDENTITY`.
pub const LCEVC_MatrixCoefficients_IDENTITY: i32 = 0;
/// `LCEVC_MatrixCoefficients_BT709`.
pub const LCEVC_MatrixCoefficients_BT709: i32 = 1;
/// `LCEVC_MatrixCoefficients_Unspecified`.
pub const LCEVC_MatrixCoefficients_Unspecified: i32 = 2;

/// `LCEVC_TransferCharacteristics_Reserved_0`.
pub const LCEVC_TransferCharacteristics_Reserved_0: i32 = 0;
/// `LCEVC_TransferCharacteristics_BT709`.
pub const LCEVC_TransferCharacteristics_BT709: i32 = 1;
/// `LCEVC_TransferCharacteristics_Unspecified`.
pub const LCEVC_TransferCharacteristics_Unspecified: i32 = 2;

/// `LCEVC_PictureFlag_Unknown`.
pub const LCEVC_PictureFlag_Unknown: i32 = 0;
/// `LCEVC_PictureFlag_IDR`.
pub const LCEVC_PictureFlag_IDR: i32 = 1;
/// `LCEVC_PictureFlag_Interlaced`.
pub const LCEVC_PictureFlag_Interlaced: i32 = 2;

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — structures
// ---------------------------------------------------------------------------

/// `LCEVC_HDRStaticInfo` (lcevc_dec.h).  Field order matches the C struct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVC_HDRStaticInfo {
    /// `displayPrimariesX0`.
    pub display_primaries_x0: u16,
    /// `displayPrimariesY0`.
    pub display_primaries_y0: u16,
    /// `displayPrimariesX1`.
    pub display_primaries_x1: u16,
    /// `displayPrimariesY1`.
    pub display_primaries_y1: u16,
    /// `displayPrimariesX2`.
    pub display_primaries_x2: u16,
    /// `displayPrimariesY2`.
    pub display_primaries_y2: u16,
    /// `whitePointX`.
    pub white_point_x: u16,
    /// `whitePointY`.
    pub white_point_y: u16,
    /// `maxDisplayMasteringLuminance`.
    pub max_display_mastering_luminance: u16,
    /// `minDisplayMasteringLuminance`.
    pub min_display_mastering_luminance: u16,
    /// `maxContentLightLevel`.
    pub max_content_light_level: u16,
    /// `maxFrameAverageLightLevel`.
    pub max_frame_average_light_level: u16,
}

/// `LCEVC_PictureDesc` (lcevc_dec.h).  Field order matches the C struct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVC_PictureDesc {
    /// `width`.
    pub width: u32,
    /// `height`.
    pub height: u32,
    /// `colorFormat` (`LCEVC_ColorFormat`).
    pub color_format: i32,
    /// `colorRange` (`LCEVC_ColorRange`).
    pub color_range: i32,
    /// `colorPrimaries` (`LCEVC_ColorPrimaries`).
    pub color_primaries: i32,
    /// `matrixCoefficients` (`LCEVC_MatrixCoefficients`).
    pub matrix_coefficients: i32,
    /// `transferCharacteristics` (`LCEVC_TransferCharacteristics`).
    pub transfer_characteristics: i32,
    /// `hdrStaticInfo`.
    pub hdr_static_info: LCEVC_HDRStaticInfo,
    /// `sampleAspectRatioNum`.
    pub sample_aspect_ratio_num: u32,
    /// `sampleAspectRatioDen`.
    pub sample_aspect_ratio_den: u32,
    /// `cropTop`.
    pub crop_top: u32,
    /// `cropBottom`.
    pub crop_bottom: u32,
    /// `cropLeft`.
    pub crop_left: u32,
    /// `cropRight`.
    pub crop_right: u32,
}

/// `LCEVC_PicturePlaneDesc` (lcevc_dec.h).
///
/// `firstSample` is the C `uint8_t *` — a raw pointer into the `AVFrame`
/// plane buffer (computed with safe `usize` arithmetic; dereferencing it is
/// the external backend's job).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LCEVC_PicturePlaneDesc {
    /// `firstSample`.
    pub first_sample: *mut u8,
    /// `rowByteStride`.
    pub row_byte_stride: u32,
}

/// `LCEVC_DecodeInformation` (lcevc_dec.h).
///
/// `baseUserData` is the C `void *` — modelled as `Option<Arc<AVFrame>>`
/// (FFmpeg only ever passes an `AVFrame *`).
#[derive(Debug, Clone, Default)]
pub struct LCEVC_DecodeInformation {
    /// `timestamp`.
    pub timestamp: u64,
    /// `hasBase`.
    pub has_base: bool,
    /// `hasEnhancement`.
    pub has_enhancement: bool,
    /// `skipped`.
    pub skipped: bool,
    /// `enhanced`.
    pub enhanced: bool,
    /// `baseWidth`.
    pub base_width: u32,
    /// `baseHeight`.
    pub base_height: u32,
    /// `baseBitdepth`.
    pub base_bitdepth: u8,
    /// `baseUserData`.
    pub base_user_data: Option<Arc<AVFrame>>,
}

/// `LCEVC_PictureHandle` (lcevc_dec.h) — opaque `{ uintptr_t hdl }`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LCEVC_PictureHandle(pub u64);

/// `LCEVC_DefaultPictureDesc` (lcevc_dec.h).
///
/// Fills `desc` with the liblcevc defaults: zero-filled, with `width`,
/// `height` and `colorFormat` set, the colour primaries / matrix / transfer
/// characteristics defaulted to their `Unspecified` (2) values and SAR 0/1.
/// Returns `LCEVC_Error` if `pictureDesc` contains incompatible values —
/// unreachable here (the descriptor is freshly zero-filled).
pub fn lcevc_default_picture_desc(
    desc: &mut LCEVC_PictureDesc,
    format: i32,
    width: u32,
    height: u32,
) -> i32 {
    *desc = LCEVC_PictureDesc {
        width,
        height,
        color_format: format,
        color_range: LCEVC_ColorRange_Unknown,
        color_primaries: LCEVC_ColorPrimaries_Unspecified,
        matrix_coefficients: LCEVC_MatrixCoefficients_Unspecified,
        transfer_characteristics: LCEVC_TransferCharacteristics_Unspecified,
        hdr_static_info: LCEVC_HDRStaticInfo::default(),
        sample_aspect_ratio_num: 0,
        sample_aspect_ratio_den: 1,
        crop_top: 0,
        crop_bottom: 0,
        crop_left: 0,
        crop_right: 0,
    };
    LCEVC_Success
}

// ---------------------------------------------------------------------------
// <LCEVC/lcevc_dec.h> — the external decoder boundary
// ---------------------------------------------------------------------------

/// A decoder log/event callback payload (the C `LCEVC_EventCallback`).
///
/// The C callback receives `(dec, event, pic, info, data, size, logctx)`;
/// the FFmpeg-side [`event_callback`] only observes `event`, `data`, `size`
/// and `logctx`, so the trait models the callback as `FnMut(event, data)`
/// (`size == data.len()`).  The C `logctx` is bound by the installer.
pub type LcevcEventCallback = Box<dyn FnMut(i32, &[u8]) + Send>;

/// The liblcevc-dec API surface used by `lcevcdec.c` (lcevc_dec.h).
///
/// One method per C function, with Rust-idiomatic signatures:
/// * `LCEVC_ReturnCode` returns become `i32` (the `LCEVC_*` constants).
/// * Out-parameters become return values (`Result<T, i32>`).
/// * `const uint8_t *data, uint32_t byteSize` becomes `&[u8]`.
/// * `void *userData` becomes `Option<Arc<AVFrame>>`.
/// * `LCEVC_PictureHandle` / `LCEVC_DecoderHandle` become the local
///   newtypes.
/// * `LCEVC_SetDecoderEventCallback` stores the callback in the decoder.
///
/// A real backend forwards each method to the native library; the tests use
/// a mock.
pub trait LcevcDecoderApi: Send + Sync {
    /// `LCEVC_ConfigureDecoderString`.
    fn configure_decoder_string(&mut self, name: &str, val: &str) -> i32;
    /// `LCEVC_ConfigureDecoderInt`.
    fn configure_decoder_int(&mut self, name: &str, val: i32) -> i32;
    /// `LCEVC_ConfigureDecoderBool`.
    fn configure_decoder_bool(&mut self, name: &str, val: bool) -> i32;
    /// `LCEVC_ConfigureDecoderIntArray`.
    fn configure_decoder_int_array(&mut self, name: &str, arr: &[i32]) -> i32;
    /// `LCEVC_SetDecoderEventCallback`.
    fn set_decoder_event_callback(&mut self, callback: Option<LcevcEventCallback>);
    /// `LCEVC_InitializeDecoder`.
    fn initialize_decoder(&mut self) -> i32;
    /// `LCEVC_FlushDecoder`.
    fn flush_decoder(&mut self) -> i32;
    /// `LCEVC_SynchronizeDecoder`.
    fn synchronize_decoder(&mut self, drop_pending: bool) -> i32;
    /// `LCEVC_SendDecoderEnhancementData`.
    fn send_decoder_enhancement_data(&mut self, timestamp: u64, data: &[u8]) -> i32;
    /// `LCEVC_AllocPictureExternal` (the `pictureBufferDesc == NULL` form).
    fn alloc_picture_external(
        &mut self,
        desc: &LCEVC_PictureDesc,
        planes: &[LCEVC_PicturePlaneDesc],
    ) -> Result<LCEVC_PictureHandle, i32>;
    /// `LCEVC_SetPictureUserData`.
    fn set_picture_user_data(
        &mut self,
        picture: LCEVC_PictureHandle,
        user_data: Option<Arc<AVFrame>>,
    ) -> i32;
    /// `LCEVC_SendDecoderBase`.
    fn send_decoder_base(
        &mut self,
        timestamp: u64,
        picture: LCEVC_PictureHandle,
        timeout_us: u32,
        user_data: Option<Arc<AVFrame>>,
    ) -> i32;
    /// `LCEVC_PeekDecoderPictureDesc`.
    fn peek_decoder_picture_desc(&mut self, timestamp: u64) -> Result<LCEVC_PictureDesc, i32>;
    /// `LCEVC_SendDecoderPicture`.
    fn send_decoder_picture(&mut self, picture: LCEVC_PictureHandle) -> i32;
    /// `LCEVC_ReceiveDecoderPicture`.
    fn receive_decoder_picture(
        &mut self,
    ) -> Result<(LCEVC_PictureHandle, LCEVC_DecodeInformation), i32>;
    /// `LCEVC_ReceiveDecoderBase`.
    fn receive_decoder_base(&mut self) -> Result<LCEVC_PictureHandle, i32>;
    /// `LCEVC_GetPictureUserData`.
    fn get_picture_user_data(&mut self, picture: LCEVC_PictureHandle) -> Option<Arc<AVFrame>>;
    /// `LCEVC_GetPictureDesc`.
    fn get_picture_desc(&mut self, picture: LCEVC_PictureHandle) -> Result<LCEVC_PictureDesc, i32>;
    /// `LCEVC_FreePicture`.
    fn free_picture(&mut self, picture: LCEVC_PictureHandle) -> i32;
    /// `LCEVC_SkipDecoder`.
    fn skip_decoder(&mut self, timestamp: u64) -> i32;
}

/// `LCEVC_DecoderHandle` (lcevc_dec.h) — opaque decoder instance.
///
/// Rustmpeg does not link liblcevc-dec; the handle wraps the
/// [`LcevcDecoderApi`] backend (see [`lcevc_create_decoder`]).
pub struct LcevcDecoderHandle {
    api: Box<dyn LcevcDecoderApi>,
}

impl LcevcDecoderHandle {
    /// Wraps a backend implementation.
    #[must_use]
    pub fn new(api: Box<dyn LcevcDecoderApi>) -> Self {
        Self { api }
    }
}

impl std::ops::Deref for LcevcDecoderHandle {
    type Target = dyn LcevcDecoderApi;
    fn deref(&self) -> &Self::Target {
        &*self.api
    }
}

impl std::ops::DerefMut for LcevcDecoderHandle {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut *self.api
    }
}

/// The `LCEVC_CreateDecoder` factory override (backend injection / tests).
///
/// `None` (the default) means "no liblcevc-dec backend linked" — see
/// [`lcevc_create_decoder`].  A build with the external library (or a test
/// mock) installs a factory here; the factory is consulted once per
/// [`lcevc_init`].
static DECODER_FACTORY: OnceLock<
    Mutex<Option<Box<dyn Fn() -> Option<LcevcDecoderHandle> + Send + Sync>>>,
> = OnceLock::new();

/// Installs the `LCEVC_CreateDecoder` factory override (or `None` to restore
/// the "no backend" default).
pub fn lcevc_set_decoder_factory(
    factory: Option<Box<dyn Fn() -> Option<LcevcDecoderHandle> + Send + Sync>>,
) {
    *DECODER_FACTORY
        .get_or_init(|| Mutex::new(None))
        .lock()
        .expect("decoder factory lock") = factory;
}

/// `LCEVC_CreateDecoder` (lcevc_dec.h).
///
/// Returns `None` because Rustmpeg does not link liblcevc-dec (unless a
/// factory was installed with [`lcevc_set_decoder_factory`]).  The C code
/// treats any non-`LCEVC_Success` return as `AVERROR_EXTERNAL`; `None` is
/// that path.  A build with the external library (or a test) returns
/// `Some(LcevcDecoderHandle::new(backend))`.
pub fn lcevc_create_decoder() -> Option<LcevcDecoderHandle> {
    let guard = DECODER_FACTORY
        .get_or_init(|| Mutex::new(None))
        .lock()
        .expect("decoder factory lock");
    match guard.as_ref() {
        Some(f) => f(),
        None => None,
    }
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.h — FFLCEVCContext / FFLCEVCFrame
// ---------------------------------------------------------------------------

/// `FFLCEVCContext` (lcevcdec.h).  Field order matches the C struct.
///
/// The C `const AVClass *class` is `Option<&'static AVClass>`; the C
/// `LCEVC_DecoderHandle decoder` is `Option<LcevcDecoderHandle>` (None until
/// [`lcevc_init`] creates it); the C `CodedBitstreamContext *cbc` /
/// `CodedBitstreamFragment *frag` are the self-contained
/// [`crate::cbs_lcevc`] types (see the module docs).
pub struct FFLCEVCContext {
    /// `const AVClass *class`.
    pub class: Option<&'static AVClass>,
    /// `LCEVC_DecoderHandle decoder`.
    pub decoder: Option<LcevcDecoderHandle>,
    /// `struct CodedBitstreamContext *cbc`.
    pub cbc: Option<Box<CodedBitstreamLCEVCContext>>,
    /// `struct CodedBitstreamFragment *frag`.
    pub frag: CodedBitstreamFragment,
    /// `struct AVRefStructPool *frame_pool`.
    pub frame_pool: Option<AVRefStructPool<FFLCEVCFrame>>,
    /// `int64_t last_pts`.
    pub last_pts: i64,
    /// `int loglevel`.
    pub loglevel: i32,
    /// `int threads`.
    pub threads: i32,
    /// `int passthrough_mode`.
    pub passthrough_mode: i32,
    /// `int allow_dithering`.
    pub allow_dithering: i32,
    /// `int highlight_residuals`.
    pub highlight_residuals: i32,
    /// `uint8_t *pipeline`.
    pub pipeline: Option<String>,
    /// `int initialized`.
    pub initialized: i32,
}

impl std::fmt::Debug for FFLCEVCContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FFLCEVCContext")
            .field("has_class", &self.class.is_some())
            .field("has_decoder", &self.decoder.is_some())
            .field("has_cbc", &self.cbc.is_some())
            .field("has_frame_pool", &self.frame_pool.is_some())
            .field("last_pts", &self.last_pts)
            .field("loglevel", &self.loglevel)
            .field("threads", &self.threads)
            .field("passthrough_mode", &self.passthrough_mode)
            .field("allow_dithering", &self.allow_dithering)
            .field("highlight_residuals", &self.highlight_residuals)
            .field("pipeline", &self.pipeline)
            .field("initialized", &self.initialized)
            .finish()
    }
}

/// `FFLCEVCFrame` (lcevcdec.h).
///
/// `lcevc` is the C `FFLCEVCContext *` refstruct reference; the ported
/// public functions take the context explicitly (see the module docs), so
/// this handle is kept for struct fidelity and for the future decode-core
/// integration.
pub struct FFLCEVCFrame {
    /// `FFLCEVCContext *lcevc`.
    pub lcevc: Option<AVRefStruct<FFLCEVCContext>>,
    /// `struct AVFrame *frame`.
    pub frame: Option<AVFrame>,
}

impl std::fmt::Debug for FFLCEVCFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FFLCEVCFrame")
            .field("has_lcevc", &self.lcevc.is_some())
            .field("has_frame", &self.frame.is_some())
            .finish()
    }
}

impl Default for FFLCEVCFrame {
    fn default() -> Self {
        Self {
            lcevc: None,
            frame: None,
        }
    }
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — map_format
// ---------------------------------------------------------------------------

/// `map_format()` (lcevcdec.c).
///
/// Maps an `AVPixelFormat` to the `LCEVC_ColorFormat` enum.  The C
/// `AV_PIX_FMT_YUV420P10` / `AV_PIX_FMT_GRAY10` / ... native aliases
/// resolve to the `*LE` enum values on this little-endian host.
pub fn map_format(format: i32) -> i32 {
    match format {
        AV_PIX_FMT_YUV420P => LCEVC_I420_8,
        AV_PIX_FMT_YUV420P10LE => LCEVC_I420_10_LE,
        AV_PIX_FMT_YUV420P12 => LCEVC_I420_12_LE,
        AV_PIX_FMT_YUV420P14 => LCEVC_I420_14_LE,
        AV_PIX_FMT_YUV422P => LCEVC_I422_8,
        AV_PIX_FMT_YUV422P10LE => LCEVC_I422_10_LE,
        AV_PIX_FMT_YUV422P12 => LCEVC_I422_12_LE,
        AV_PIX_FMT_YUV422P14 => LCEVC_I422_14_LE,
        AV_PIX_FMT_YUV444P => LCEVC_I444_8,
        AV_PIX_FMT_YUV444P10LE => LCEVC_I444_10_LE,
        AV_PIX_FMT_YUV444P12 => LCEVC_I444_12_LE,
        AV_PIX_FMT_YUV444P14 => LCEVC_I444_14_LE,
        AV_PIX_FMT_NV12 => LCEVC_NV12_8,
        AV_PIX_FMT_NV21 => LCEVC_NV21_8,
        AV_PIX_FMT_GRAY8 => LCEVC_GRAY_8,
        AV_PIX_FMT_GRAY10LE => LCEVC_GRAY_10_LE,
        AV_PIX_FMT_GRAY12 => LCEVC_GRAY_12_LE,
        AV_PIX_FMT_GRAY14 => LCEVC_GRAY_14_LE,
        _ => LCEVC_ColorFormat_Unknown,
    }
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — plane descriptors
// ---------------------------------------------------------------------------

/// `frame->data[i]` for plane `i` (the C pointer), or NULL when the plane is
/// absent.  Mirrors `AVFrame::plane_exists` / `AVFrame::plane` (the
/// single-allocation video layout falls back to `buf[0]`).
fn plane_first_sample(frame: &AVFrame, i: usize) -> *mut u8 {
    if !frame.plane_exists(i) {
        return std::ptr::null_mut();
    }
    frame.plane(i).as_ptr() as *mut u8
}

/// `alloc_base_frame()` (lcevcdec.c).
pub fn alloc_base_frame(
    lcevc: &mut FFLCEVCContext,
    frame: &AVFrame,
    desc: &mut LCEVC_PictureDesc,
    picture: &mut LCEVC_PictureHandle,
) -> i32 {
    let fmt = map_format(frame.format);
    let mut planes = [LCEVC_PicturePlaneDesc::default(); AV_VIDEO_MAX_PLANES];
    // C: int width = frame->width - frame->crop_left - frame->crop_right;
    //    (the crop fields are size_t; the C subtraction is int arithmetic
    //    after the implicit conversions — reproduce with wrapping i32 math)
    let width = frame
        .width
        .wrapping_sub(frame.crop_left as i32)
        .wrapping_sub(frame.crop_right as i32);
    let height = frame
        .height
        .wrapping_sub(frame.crop_top as i32)
        .wrapping_sub(frame.crop_bottom as i32);

    let res = lcevc_default_picture_desc(desc, fmt, width as u32, height as u32);
    if res != LCEVC_Success {
        return AVERROR_EXTERNAL;
    }

    desc.crop_top = frame.crop_top as u32;
    desc.crop_bottom = frame.crop_bottom as u32;
    desc.crop_left = frame.crop_left as u32;
    desc.crop_right = frame.crop_right as u32;
    desc.sample_aspect_ratio_num = frame.sample_aspect_ratio.num as u32;
    desc.sample_aspect_ratio_den = frame.sample_aspect_ratio.den as u32;
    desc.color_range = LCEVC_ColorRange_Unknown;
    if frame.color_range == AVCOL_RANGE_JPEG {
        desc.color_range = LCEVC_ColorRange_Full;
    } else if frame.color_range == AVCOL_RANGE_MPEG {
        desc.color_range = LCEVC_ColorRange_Limited;
    }
    desc.color_primaries = frame.color_primaries;
    desc.matrix_coefficients = frame.colorspace;
    desc.transfer_characteristics = frame.color_trc;

    for i in 0..AV_VIDEO_MAX_PLANES {
        planes[i].first_sample = plane_first_sample(frame, i);
        planes[i].row_byte_stride = frame.linesize[i] as u32;
    }

    /* Allocate LCEVC Picture */
    let res = {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        decoder.alloc_picture_external(desc, &planes)
    };
    match res {
        Ok(p) => {
            *picture = p;
            0
        }
        Err(_) => AVERROR_EXTERNAL,
    }
}

/// `alloc_enhanced_frame()` (lcevcdec.c).
pub fn alloc_enhanced_frame(
    lcevc: &mut FFLCEVCContext,
    frame_ctx: &FFLCEVCFrame,
    picture: &mut LCEVC_PictureHandle,
) -> i32 {
    let frame = frame_ctx.frame.as_ref().expect("frame_ctx->frame");
    let mut desc = LCEVC_PictureDesc::default();
    let mut planes = [LCEVC_PicturePlaneDesc::default(); 4];
    let fmt = map_format(frame.format);

    let res = lcevc_default_picture_desc(
        &mut desc,
        fmt,
        frame.width as u32,
        frame.height as u32,
    );
    if res != LCEVC_Success {
        return AVERROR_EXTERNAL;
    }

    /* Set plane description */
    for i in 0..4 {
        planes[i].first_sample = plane_first_sample(frame, i);
        planes[i].row_byte_stride = frame.linesize[i] as u32;
    }

    /* Allocate LCEVC Picture */
    let res = {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        decoder.alloc_picture_external(&desc, &planes)
    };
    match res {
        Ok(p) => {
            *picture = p;
            0
        }
        Err(_) => AVERROR_EXTERNAL,
    }
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — flush
// ---------------------------------------------------------------------------

/// `lcevc_flush_pictures()` (lcevcdec.c).
pub fn lcevc_flush_pictures(lcevc: &mut FFLCEVCContext) -> i32 {
    loop {
        let picture = {
            let decoder = lcevc.decoder.as_mut().expect("decoder");
            match decoder.receive_decoder_base() {
                Ok(p) => p,
                Err(LCEVC_Again) => break,
                Err(_) => return AVERROR_EXTERNAL,
            }
        };
        // C: LCEVC_GetPictureUserData(...); av_frame_free(&base);
        // (the return value is ignored; dropping the Arc is av_frame_free)
        {
            let decoder = lcevc.decoder.as_mut().expect("decoder");
            let _base = decoder.get_picture_user_data(picture);
        }
        let res = {
            let decoder = lcevc.decoder.as_mut().expect("decoder");
            decoder.free_picture(picture)
        };
        if res != LCEVC_Success {
            return AVERROR_EXTERNAL;
        }
    }
    0
}

/// `ff_lcevc_flush()` (lcevcdec.c).
pub fn ff_lcevc_flush(lcevc: &mut FFLCEVCContext) {
    if lcevc.initialized != FF_LCEVCDEC_INIT {
        return;
    }

    // C: if (LCEVC_FlushDecoder(...) != LCEVC_Success ||
    //        LCEVC_SynchronizeDecoder(...) != LCEVC_Success ||
    //        lcevc_flush_pictures(lcevc) < 0)
    //    av_log(...); — the || short-circuits.
    let mut failed = false;
    {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        if decoder.flush_decoder() != LCEVC_Success {
            failed = true;
        } else if decoder.synchronize_decoder(false) != LCEVC_Success {
            failed = true;
        }
    }
    if !failed && lcevc_flush_pictures(lcevc) < 0 {
        failed = true;
    }
    if failed {
        av_log(None, AV_LOG_ERROR, "Failed to flush LCEVC decoder\n");
    }
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — send / receive
// ---------------------------------------------------------------------------

/// `lcevc_send_frame()` (lcevcdec.c).
///
/// Returns 1 for the passthrough / no-side-data / unknown-format cases, 0 on
/// success, negative on error.
pub fn lcevc_send_frame(
    lcevc: &mut FFLCEVCContext,
    frame_ctx: &FFLCEVCFrame,
    input: &AVFrame,
) -> i32 {
    let fmt = map_format(input.format);
    let sd = av_frame_get_side_data(input, AV_FRAME_DATA_LCEVC);

    if sd.is_none() || fmt == LCEVC_ColorFormat_Unknown || lcevc.passthrough_mode == 1 {
        return 1;
    }
    let sd = sd.expect("side data");

    let mut ret;
    {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        let res = decoder.send_decoder_enhancement_data(lcevc.last_pts as u64, sd.data());
        if res != LCEVC_Success {
            ret = AVERROR_EXTERNAL;
            // goto end
            lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
            return ret;
        }
    }

    let mut base_desc = LCEVC_PictureDesc::default();
    let mut picture = LCEVC_PictureHandle::default();
    ret = alloc_base_frame(lcevc, input, &mut base_desc, &mut picture);
    if ret < 0 {
        lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
        return ret;
    }

    let opaque = match av_frame_clone(input) {
        Some(f) => Arc::new(f),
        None => {
            {
                let decoder = lcevc.decoder.as_mut().expect("decoder");
                decoder.free_picture(picture);
            }
            ret = AVERROR_ENOMEM;
            lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
            return ret;
        }
    };

    {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        let res = decoder.set_picture_user_data(picture, Some(opaque.clone()));
        if res != LCEVC_Success {
            decoder.free_picture(picture);
            drop(opaque);
            ret = AVERROR_EXTERNAL;
            lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
            return ret;
        }
    }

    {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        // C: LCEVC_SendDecoderBase(..., -1, opaque) — timeoutUs = (uint32_t)-1
        let res = decoder.send_decoder_base(
            lcevc.last_pts as u64,
            picture,
            u32::MAX,
            Some(opaque.clone()),
        );
        if res != LCEVC_Success {
            decoder.free_picture(picture);
            drop(opaque);
            ret = AVERROR_EXTERNAL;
            lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
            return ret;
        }
    }

    // C: memset(&picture, 0, sizeof(picture));
    picture = LCEVC_PictureHandle::default();
    ret = alloc_enhanced_frame(lcevc, frame_ctx, &mut picture);
    if ret < 0 {
        lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
        return ret;
    }

    {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        let res = decoder.send_decoder_picture(picture);
        if res != LCEVC_Success {
            decoder.free_picture(picture);
            ret = AVERROR_EXTERNAL;
            lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
            return ret;
        }
    }

    ret = 0;
    // end:
    lcevc.last_pts = lcevc.last_pts.wrapping_add(1);
    ret
}

/// `generate_output()` (lcevcdec.c).
pub fn generate_output(
    lcevc: &mut FFLCEVCContext,
    frame_ctx: &mut FFLCEVCFrame,
    out: &mut AVFrame,
) -> i32 {
    let (picture, info) = {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        // C: do { res = LCEVC_ReceiveDecoderPicture(...); } while (res == LCEVC_Again);
        loop {
            match decoder.receive_decoder_picture() {
                Ok(v) => break v,
                Err(LCEVC_Again) => continue,
                Err(_) => return AVERROR_EXTERNAL,
            }
        }
    };

    let desc = {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        match decoder.get_picture_desc(picture) {
            Ok(d) => d,
            Err(_) => {
                decoder.free_picture(picture);
                return AVERROR_EXTERNAL;
            }
        }
    };

    av_frame_unref(out);
    // C: av_frame_copy_props(frame_ctx->frame, (AVFrame *)info.baseUserData);
    if let Some(base) = &info.base_user_data {
        let frame = frame_ctx.frame.as_mut().expect("frame_ctx->frame");
        let _ = av_frame_copy_props(frame, base);
    }
    // C: av_frame_move_ref(out, frame_ctx->frame);
    *out = frame_ctx.frame.take().expect("frame_ctx->frame");

    out.crop_top = desc.crop_top as usize;
    out.crop_bottom = desc.crop_bottom as usize;
    out.crop_left = desc.crop_left as usize;
    out.crop_right = desc.crop_right as usize;
    out.sample_aspect_ratio.num = desc.sample_aspect_ratio_num as i32;
    out.sample_aspect_ratio.den = desc.sample_aspect_ratio_den as i32;
    out.width = desc.width as i32 + out.crop_left as i32 + out.crop_right as i32;
    out.height = desc.height as i32 + out.crop_top as i32 + out.crop_bottom as i32;
    out.color_range = AVCOL_RANGE_UNSPECIFIED;
    if desc.color_range == LCEVC_ColorRange_Full {
        out.color_range = AVCOL_RANGE_JPEG;
    } else if desc.color_range == LCEVC_ColorRange_Limited {
        out.color_range = AVCOL_RANGE_MPEG;
    }
    out.color_primaries = desc.color_primaries;
    out.colorspace = desc.matrix_coefficients;
    out.color_trc = desc.transfer_characteristics;

    av_log(
        None,
        AV_LOG_DEBUG,
        &format!(
            "out PTS {}, {}x{}, {}/{}//{}/{}, SAR {}:{}, color_range {}, color_primaries {}, colorspace {}, color_trc {}, hasEnhancement {}, enhanced {}\n",
            out.pts,
            out.width,
            out.height,
            out.crop_top,
            out.crop_bottom,
            out.crop_left,
            out.crop_right,
            out.sample_aspect_ratio.num,
            out.sample_aspect_ratio.den,
            out.color_range,
            out.color_primaries,
            out.colorspace,
            out.color_trc,
            info.has_enhancement as i32,
            info.enhanced as i32
        ),
    );

    let res = {
        let decoder = lcevc.decoder.as_mut().expect("decoder");
        decoder.free_picture(picture)
    };
    if res != LCEVC_Success {
        return AVERROR_EXTERNAL;
    }

    0
}

/// `lcevc_receive_frame()` (lcevcdec.c).
pub fn lcevc_receive_frame(
    lcevc: &mut FFLCEVCContext,
    frame_ctx: &mut FFLCEVCFrame,
    out: &mut AVFrame,
) -> i32 {
    let ret = generate_output(lcevc, frame_ctx, out);
    if ret < 0 {
        return ret;
    }
    lcevc_flush_pictures(lcevc)
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — log bridge
// ---------------------------------------------------------------------------

/// `level_map` (lcevcdec.c): `static const uint8_t level_map[LCEVC_LogLevelCount]`.
pub const LEVEL_MAP: [u8; LCEVC_LogLevelCount as usize] = [
    0, // LCEVC_LogDisabled
    AV_LOG_FATAL as u8,   // LCEVC_LogFatal
    AV_LOG_ERROR as u8,   // LCEVC_LogError
    AV_LOG_WARNING as u8, // LCEVC_LogWarning
    AV_LOG_INFO as u8,    // LCEVC_LogInfo
    AV_LOG_DEBUG as u8,   // LCEVC_LogDebug
    AV_LOG_TRACE as u8,   // LCEVC_LogTrace
];

/// `sscanf(data, "%u ", &level)` — the C `%u` conversion: skip leading
/// whitespace, optional sign, decimal digits.  Returns `None` when no
/// conversion could be performed (C return 0 or EOF).
fn sscanf_uint(data: &[u8]) -> Option<u32> {
    let mut i = 0;
    while i < data.len() && (data[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut negative = false;
    if i < data.len() && (data[i] == b'+' || data[i] == b'-') {
        negative = data[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut value: u32 = 0;
    while i < data.len() && data[i].is_ascii_digit() {
        value = value
            .wrapping_mul(10)
            .wrapping_add(u32::from(data[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    Some(if negative { value.wrapping_neg() } else { value })
}

/// The C string view of a byte slice (up to the first NUL).
fn cstr(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(n) => &data[..n],
        None => data,
    }
}

/// `event_callback()` (lcevcdec.c).
///
/// The C `logctx` is the `FFLCEVCContext *` (an AVOptions object); the port
/// logs with the given `Option<&OptObject>` (the C passes the context, which
/// is not expressible as an `OptObject` in safe Rust).
pub fn event_callback(
    _dec: Option<&LcevcDecoderHandle>,
    event: i32,
    _pic: LCEVC_PictureHandle,
    _info: Option<&LCEVC_DecodeInformation>,
    data: &[u8],
    size: u32,
    logctx: Option<&OptObject>,
) {
    if event != LCEVC_Log {
        return;
    }
    if size < 3 {
        return;
    }
    // C: int ret = sscanf(data, "%u ", &level);
    let Some(level) = sscanf_uint(cstr(data)) else {
        return;
    };
    if level >= LCEVC_LogLevelCount as u32 || LEVEL_MAP[level as usize] == 0 {
        return;
    }
    // C: av_log(logctx, level_map[level], "%s\n", data + 2);
    let msg = cstr(&data[2..]);
    let msg = String::from_utf8_lossy(msg);
    av_log(
        logctx,
        i32::from(LEVEL_MAP[level as usize]),
        &format!("{msg}\n"),
    );
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — free / frame pool / init
// ---------------------------------------------------------------------------

/// `lcevc_free()` (lcevcdec.c) — the `av_refstruct_alloc_ext` free callback.
///
/// The C then frees `frag` / `cbc` / `frame_pool` and `av_opt_free`s the
/// options; the Rust fields are dropped automatically after this returns.
fn lcevc_free(_unused: Option<&mut (dyn Any + Send + Sync)>, mut lcevc: FFLCEVCContext) {
    if lcevc.initialized == FF_LCEVCDEC_INIT {
        {
            let decoder = lcevc.decoder.as_mut().expect("decoder");
            decoder.flush_decoder();
        }
        let _ = lcevc_flush_pictures(&mut lcevc);
        // LCEVC_DestroyDecoder(lcevc->decoder)
        lcevc.decoder = None;
    }
    // C: if (lcevc->frag) ff_cbs_fragment_free(lcevc->frag); av_freep(&lcevc->frag);
    // C: ff_cbs_close(&lcevc->cbc);
    // C: av_refstruct_pool_uninit(&lcevc->frame_pool);
    // C: av_opt_free(lcevc);
    // C: memset(lcevc, 0, sizeof(*lcevc));
    // — all automatic Drop of the Rust fields.
}

/// `lcevc_frame_init_cb()` (lcevcdec.c).
fn lcevc_frame_init_cb(
    _unused: Option<&mut (dyn Any + Send + Sync)>,
    frame: &mut FFLCEVCFrame,
) -> i32 {
    // C: frame->frame = av_frame_alloc(); if (!frame->frame) return AVERROR(ENOMEM);
    // av_frame_alloc is infallible in the local model.
    frame.frame = Some(AVFrame::new());
    0
}

/// `lcevc_frame_reset_cb()` (lcevcdec.c).
fn lcevc_frame_reset_cb(
    _unused: Option<&mut (dyn Any + Send + Sync)>,
    frame: &mut FFLCEVCFrame,
) {
    if let Some(f) = frame.frame.as_mut() {
        av_frame_unref(f);
    }
    av_refstruct_unref(&mut frame.lcevc);
}

/// `lcevc_frame_free_entry_cb()` (lcevcdec.c).
fn lcevc_frame_free_entry_cb(
    _unused: Option<&mut (dyn Any + Send + Sync)>,
    mut frame: FFLCEVCFrame,
) {
    // C: av_frame_free(&frame->frame);
    frame.frame = None;
}

/// `get_log_level()` (lcevcdec.c).
pub fn get_log_level(level: i32) -> i32 {
    if level <= AV_LOG_QUIET {
        return LCEVC_LogDisabled;
    }
    if level <= AV_LOG_FATAL {
        return LCEVC_LogFatal;
    }
    if level <= AV_LOG_ERROR {
        return LCEVC_LogError;
    }
    if level <= AV_LOG_WARNING {
        return LCEVC_LogWarning;
    }
    if level <= AV_LOG_INFO {
        return LCEVC_LogInfo;
    }
    if level <= AV_LOG_DEBUG {
        return LCEVC_LogDebug;
    }
    LCEVC_LogTrace
}

/// `lcevc_init()` (lcevcdec.c).
pub fn lcevc_init(lcevc: &mut FFLCEVCContext) -> i32 {
    let event: i32 = LCEVC_Log;

    lcevc.initialized = FF_LCEVCDEC_FAIL;

    let Some(mut decoder) = lcevc_create_decoder() else {
        av_log(None, AV_LOG_ERROR, "Failed to create LCEVC decoder\n");
        return AVERROR_EXTERNAL;
    };

    if let Some(pipeline) = &lcevc.pipeline {
        let res = decoder.configure_decoder_string("pipeline", pipeline);
        if res != LCEVC_Success {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Failed to set pipeline to \"{pipeline}\"\n"),
            );
            // LCEVC_DestroyDecoder(lcevc->decoder)
            drop(decoder);
            return AVERROR_EXTERNAL;
        }
    }

    let level = get_log_level(lcevc.loglevel);

    // C: LCEVC_ConfigureDecoderInt(lcevc->decoder, "log_level", level);
    // (return value ignored)
    let _ = decoder.configure_decoder_int("log_level", level);
    let res = decoder.configure_decoder_int("threads", lcevc.threads);
    if res != LCEVC_Success {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Failed to set threads to {}\n", lcevc.threads),
        );
        drop(decoder);
        return AVERROR_EXTERNAL;
    }
    let res = decoder.configure_decoder_int("passthrough_mode", lcevc.passthrough_mode);
    if res != LCEVC_Success {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to set passthrough_mode to {}\n",
                lcevc.passthrough_mode
            ),
        );
        drop(decoder);
        return AVERROR_EXTERNAL;
    }
    let res = decoder.configure_decoder_bool("allow_dithering", lcevc.allow_dithering != 0);
    if res != LCEVC_Success {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Failed to set allow_dithering to {}\n", lcevc.allow_dithering),
        );
        drop(decoder);
        return AVERROR_EXTERNAL;
    }
    let res = decoder.configure_decoder_bool(
        "highlight_residuals",
        lcevc.highlight_residuals != 0,
    );
    if res != LCEVC_Success {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Failed to set highlight_residuals to {}\n",
                lcevc.highlight_residuals
            ),
        );
        drop(decoder);
        return AVERROR_EXTERNAL;
    }
    // C: LCEVC_ConfigureDecoderIntArray(lcevc->decoder, "events", 1, &event);
    // C: LCEVC_SetDecoderEventCallback(lcevc->decoder, event_callback, lcevc);
    // (return values ignored)
    let _ = decoder.configure_decoder_int_array("events", &[event]);
    let cb: LcevcEventCallback = Box::new(|ev, data| {
        event_callback(
            None,
            ev,
            LCEVC_PictureHandle::default(),
            None,
            data,
            data.len() as u32,
            None,
        );
    });
    decoder.set_decoder_event_callback(Some(cb));

    if decoder.initialize_decoder() != LCEVC_Success {
        av_log(None, AV_LOG_ERROR, "Failed to initialize LCEVC decoder\n");
        drop(decoder);
        return AVERROR_EXTERNAL;
    }

    lcevc.decoder = Some(decoder);
    lcevc.initialized = FF_LCEVCDEC_INIT;

    0
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — public entry points
// ---------------------------------------------------------------------------

/// `ff_lcevc_process()` (lcevcdec.c).
///
/// The C recovers `frame_ctx` from `frame->private_ref`
/// (`FrameDecodeData::post_process_opaque`); the local decode core does not
/// model `FrameDecodeData`, so the frame context is a parameter.  `logctx`
/// (`void *`, unused in C) is `Option<&mut dyn Any>`.
pub fn ff_lcevc_process(
    logctx: Option<&mut dyn Any>,
    lcevc: &mut FFLCEVCContext,
    frame_ctx: &mut FFLCEVCFrame,
    frame: &mut AVFrame,
) -> i32 {
    let _ = logctx;
    let mut ret;

    if lcevc.initialized == FF_LCEVCDEC_UNINIT {
        ret = lcevc_init(lcevc);
        if ret < 0 {
            return ret;
        }
    } else if lcevc.initialized == FF_LCEVCDEC_FAIL {
        return 0;
    }

    assert!(frame_ctx.frame.is_some(), "frame_ctx->frame");

    ret = lcevc_send_frame(lcevc, frame_ctx, frame);
    if ret != 0 {
        return if ret < 0 { ret } else { 0 };
    }

    ret = lcevc_receive_frame(lcevc, frame_ctx, frame);
    if ret < 0 {
        return ret;
    }

    av_frame_remove_side_data(frame, AV_FRAME_DATA_LCEVC);

    0
}

/// `ff_lcevc_parse_frame()` (lcevcdec.c).
///
/// Parses the `AV_FRAME_DATA_LCEVC` side data of `frame` and writes the
/// enhanced pixel format / base pixel format / width / height.  Returns 0 on
/// success (including a missing GLOBAL_CONFIG process block) or a negative
/// AVERROR.
pub fn ff_lcevc_parse_frame(
    lcevc: &mut FFLCEVCContext,
    frame: &AVFrame,
    format: &mut i32,
    base_format: &mut i32,
    width: &mut i32,
    height: &mut i32,
) -> i32 {
    let sd = av_frame_get_side_data(frame, AV_FRAME_DATA_LCEVC).expect("side data");

    // C: ret = ff_cbs_read(lcevc->cbc, lcevc->frag, NULL, sd->data, sd->size);
    let ret = {
        let (cbc, frag) = (&mut lcevc.cbc, &mut lcevc.frag);
        let cbc = cbc.as_mut().expect("cbc");
        cbc.read(frag, sd.data(), false).map_or_else(|e| e, |_| 0)
    };
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Failed to parse Access Unit.\n");
        // goto end
        ff_cbs_fragment_reset_lcevc(&mut lcevc.frag);
        return ret;
    }

    // C: ret = ff_cbs_lcevc_find_process_block(lcevc->cbc, lcevc->frag,
    //                                           LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG, NULL, &block);
    let mut iter = None;
    let found = cbs_lcevc::ff_cbs_lcevc_find_process_block(
        &lcevc.frag,
        LCEVC_PAYLOAD_TYPE_GLOBAL_CONFIG,
        &mut iter,
    );
    let ret = match found {
        Ok((i, j)) => {
            // C: gc = block->payload;
            let gc = {
                let unit = &lcevc.frag.units[i];
                let nal = unit.content.as_ref().expect("unit content");
                let block = &nal.process_block_list.blocks[j];
                match &block.payload {
                    LcevcPayload::GlobalConfig(gc) => *gc,
                    _ => {
                        ff_cbs_fragment_reset_lcevc(&mut lcevc.frag);
                        return AVERROR_BUG;
                    }
                }
            };

            *format = FF_LCEVC_DEPTH_TYPE[gc.enhancement_depth_type as usize]
                [gc.chroma_sampling_type as usize];
            *base_format = FF_LCEVC_DEPTH_TYPE[gc.base_depth_type as usize]
                [gc.chroma_sampling_type as usize];
            if gc.resolution_type < 63 {
                *width = i32::from(FF_LCEVC_RESOLUTION_TYPE[gc.resolution_type as usize].width);
                *height = i32::from(FF_LCEVC_RESOLUTION_TYPE[gc.resolution_type as usize].height);
            } else {
                *width = i32::from(gc.custom_resolution_width);
                *height = i32::from(gc.custom_resolution_height);
            }

            0
        }
        // C: if (ret < 0) { ret = 0; goto end; }
        Err(_) => 0,
    };

    // end:
    ff_cbs_fragment_reset_lcevc(&mut lcevc.frag);

    ret
}

/// `ff_cbs_fragment_reset()` (cbs.c) for the LCEVC fragment type.
///
/// The C keeps the units array (only `nb_units` is reset); the Rust
/// `cbs_lcevc` read path iterates the whole `units` Vec, so the Vec is
/// cleared to keep `units.len() == nb_units` (the stale entries would
/// otherwise be re-decomposed on the next read).
fn ff_cbs_fragment_reset_lcevc(frag: &mut CodedBitstreamFragment) {
    for unit in frag.units.iter_mut() {
        unit.content = None;
        unit.data.clear();
        unit.data_size = 0;
        unit.data_bit_padding = 0;
    }
    frag.units.clear();
    frag.nb_units = 0;
    frag.data.clear();
    frag.data_size = 0;
    frag.data_bit_padding = 0;
}

// ---------------------------------------------------------------------------
// libavcodec/lcevcdec.c — options / AVClass / alloc
// ---------------------------------------------------------------------------

/// `lcevc_opts[]` (lcevcdec.c).
///
/// The C `OFFSET(x)` macro is `offsetof(FFLCEVCContext, x)`; the Rust
/// `OptObject` storage is a flat byte buffer addressed by the same offsets,
/// so the offsets below are the canonical layout of the option fields (they
/// only need to be unique and consistent within the class).
fn lcevc_opts() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM;
    vec![
        AVOption::new(
            "passthrough_mode",
            "Set passthrough mode",
            0,
            AVOptionType::INT,
            OptDefaultValue::Int(0),
        )
        .range(-1.0, 2.0)
        .unit("passthrough_mode")
        .flags_bits(flags),
        AVOption::constant("disable", "", "passthrough_mode", -1),
        AVOption::constant("allow", "", "passthrough_mode", 0),
        AVOption::constant("force", "", "passthrough_mode", 1),
        AVOption::constant("scale", "", "passthrough_mode", 2),
        AVOption::new(
            "allow_dithering",
            "Allow dithering",
            4,
            AVOptionType::BOOL,
            OptDefaultValue::Int(1),
        )
        .range(0.0, 1.0)
        .flags_bits(flags),
        AVOption::new(
            "highlight_residuals",
            "Highlight residuals",
            8,
            AVOptionType::BOOL,
            OptDefaultValue::Int(0),
        )
        .range(0.0, 1.0)
        .flags_bits(flags),
        AVOption::new(
            "threads",
            "Thread count",
            12,
            AVOptionType::INT,
            OptDefaultValue::Int(1),
        )
        .range(0.0, i32::MAX as f64)
        .flags_bits(flags),
        AVOption::new(
            "pipeline",
            "Decoding pipeline",
            16,
            AVOptionType::STRING,
            OptDefaultValue::Str(None),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    ]
}

/// `lcevcdec_context_class` (lcevcdec.c).
fn lcevcdec_context_class_arc() -> &'static Arc<AVClass> {
    static C: OnceLock<Arc<AVClass>> = OnceLock::new();
    C.get_or_init(|| {
        Arc::new(AVClass {
            class_name: "liblcevc_dec",
            item_name: Some(default_item_name),
            option: lcevc_opts(),
            version: LIBAVUTIL_VERSION_INT,
            log_level_offset_offset: 0,
            parent_log_context_offset: 0,
            category: class_category::DECODER,
            query_ranges: None,
            child_class_iterate: None,
            state_flags_offset: 0,
        })
    })
}

/// `av_default_item_name` adapted to `AVClass.item_name`'s `String` return.
fn default_item_name(obj: &OptObject) -> String {
    av_default_item_name(obj).to_string()
}

/// `lcevcdec_context_class` (lcevcdec.c) — the static `AVClass`.
#[must_use]
pub fn lcevcdec_context_class() -> &'static AVClass {
    lcevcdec_context_class_arc()
}

/// `ff_lcevc_alloc()` (lcevcdec.c).
///
/// The C returns the context through `FFLCEVCContext **plcevc`; the Rust
/// model returns it by value (refcounted, with `lcevc_free` as the free
/// callback).  `options` is the C `AVDictionary **` (the applied entries are
/// removed by `av_opt_set_dict2`, exactly like the C).
pub fn ff_lcevc_alloc(
    options: &mut Option<AVDictionary>,
    loglevel: i32,
) -> Result<AVRefStruct<FFLCEVCContext>, i32> {
    let class = lcevcdec_context_class_arc();

    // C: lcevc = av_refstruct_alloc_ext(sizeof(*lcevc), 0, NULL, lcevc_free);
    // C: lcevc->class = &lcevcdec_context_class;
    // C: av_opt_set_defaults(lcevc);
    // C: lcevc->loglevel = loglevel;
    // C: ret = av_opt_set_dict2(lcevc, options, 0);
    //
    // The Rust model runs the real AVOption defaults machinery over an
    // OptObject of the same class and reads the fields back (the C writes
    // them directly into the struct via the option offsets).
    let mut obj = OptObject::new(Arc::clone(class));
    av_opt_set_defaults(&mut obj);

    let mut lcevc = FFLCEVCContext {
        class: Some(class.as_ref()),
        decoder: None,
        cbc: None,
        frag: CodedBitstreamFragment::default(),
        frame_pool: None,
        last_pts: 0,
        loglevel,
        threads: 0,
        passthrough_mode: 0,
        allow_dithering: 0,
        highlight_residuals: 0,
        pipeline: None,
        initialized: FF_LCEVCDEC_UNINIT,
    };

    let ret = av_opt_set_dict2(&mut obj, options, 0);
    if ret < 0 {
        return Err(ret);
    }

    // C: if (t = av_dict_iterate(*options, NULL)) { ... }
    if let Some(t) = av_dict_iterate(options.as_ref(), None) {
        av_log(
            None,
            AV_LOG_FATAL,
            &format!("liblcevc-dec option {} not found.\n", t.key),
        );
        return Err(AVERROR_OPTION_NOT_FOUND);
    }

    lcevc.passthrough_mode = av_opt_get_int(&obj, "passthrough_mode", 0).unwrap_or(0) as i32;
    lcevc.allow_dithering = av_opt_get_int(&obj, "allow_dithering", 0).unwrap_or(0) as i32;
    lcevc.highlight_residuals =
        av_opt_get_int(&obj, "highlight_residuals", 0).unwrap_or(0) as i32;
    lcevc.threads = av_opt_get_int(&obj, "threads", 0).unwrap_or(0) as i32;
    {
        let mut pipeline: Option<String> = None;
        if av_opt_get(&obj, "pipeline", 0, &mut pipeline) >= 0 {
            // C: lcevc->pipeline stays NULL when the option is unset;
            // av_opt_get returns an empty string for an unset string option.
            lcevc.pipeline = pipeline.filter(|s| !s.is_empty());
        }
    }

    // C: lcevc->frag = av_mallocz(sizeof(*lcevc->frag)); (infallible)
    // C: ret = ff_cbs_init(&lcevc->cbc, AV_CODEC_ID_LCEVC, lcevc);
    // C: lcevc->cbc->decompose_unit_types = decompose_unit_types;
    // C: lcevc->cbc->nb_decompose_unit_types = FF_ARRAY_ELEMS(...);
    //
    // The cbs_lcevc read path decomposes every unit (the IDR/NON_IDR
    // decompose list is behaviourally equivalent; see the module docs).
    lcevc.cbc = Some(Box::new(CodedBitstreamLCEVCContext::new()));

    // C: lcevc->frame_pool = av_refstruct_pool_alloc_ext(sizeof(FFLCEVCFrame),
    //                                                    0, NULL, init, reset, free_entry, NULL);
    let frame_pool: AVRefStructPool<FFLCEVCFrame> = {
        let init_cb: AVRefStructInit<FFLCEVCFrame> = Box::new(lcevc_frame_init_cb);
        let reset_cb: AVRefStructReset<FFLCEVCFrame> = Box::new(lcevc_frame_reset_cb);
        let free_entry_cb: AVRefStructFreeEntry<FFLCEVCFrame> = Box::new(lcevc_frame_free_entry_cb);
        av_refstruct_pool_alloc_ext(0, None, Some(init_cb), Some(reset_cb), Some(free_entry_cb), None)
            .ok_or(AVERROR_ENOMEM)?
    };
    lcevc.frame_pool = Some(frame_pool);

    // C: *plcevc = lcevc; return 0;
    let free_cb: AVRefStructFree<FFLCEVCContext> = Box::new(lcevc_free);
    av_refstruct_alloc_ext(lcevc, 0, None, Some(free_cb)).ok_or(AVERROR_ENOMEM)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::opt::AVDictionary;
    use rustmpeg_util::AVFrameSideData;

    fn hex_bytes(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn map_format_all() {
        assert_eq!(map_format(AV_PIX_FMT_YUV420P), LCEVC_I420_8);
        assert_eq!(map_format(AV_PIX_FMT_YUV420P10LE), LCEVC_I420_10_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV420P12), LCEVC_I420_12_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV420P14), LCEVC_I420_14_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV422P), LCEVC_I422_8);
        assert_eq!(map_format(AV_PIX_FMT_YUV422P10LE), LCEVC_I422_10_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV422P12), LCEVC_I422_12_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV422P14), LCEVC_I422_14_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV444P), LCEVC_I444_8);
        assert_eq!(map_format(AV_PIX_FMT_YUV444P10LE), LCEVC_I444_10_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV444P12), LCEVC_I444_12_LE);
        assert_eq!(map_format(AV_PIX_FMT_YUV444P14), LCEVC_I444_14_LE);
        assert_eq!(map_format(AV_PIX_FMT_NV12), LCEVC_NV12_8);
        assert_eq!(map_format(AV_PIX_FMT_NV21), LCEVC_NV21_8);
        assert_eq!(map_format(AV_PIX_FMT_GRAY8), LCEVC_GRAY_8);
        assert_eq!(map_format(AV_PIX_FMT_GRAY10LE), LCEVC_GRAY_10_LE);
        assert_eq!(map_format(AV_PIX_FMT_GRAY12), LCEVC_GRAY_12_LE);
        assert_eq!(map_format(AV_PIX_FMT_GRAY14), LCEVC_GRAY_14_LE);
        assert_eq!(map_format(-1), LCEVC_ColorFormat_Unknown);
        assert_eq!(map_format(1), LCEVC_ColorFormat_Unknown);
        assert_eq!(map_format(i32::MAX), LCEVC_ColorFormat_Unknown);
    }

    #[test]
    fn get_log_level_boundaries() {
        assert_eq!(get_log_level(i32::MIN), LCEVC_LogDisabled);
        assert_eq!(get_log_level(AV_LOG_QUIET), LCEVC_LogDisabled);
        assert_eq!(get_log_level(AV_LOG_QUIET + 1), LCEVC_LogFatal);
        assert_eq!(get_log_level(AV_LOG_FATAL), LCEVC_LogFatal);
        assert_eq!(get_log_level(AV_LOG_FATAL + 1), LCEVC_LogError);
        assert_eq!(get_log_level(AV_LOG_ERROR), LCEVC_LogError);
        assert_eq!(get_log_level(AV_LOG_ERROR + 1), LCEVC_LogWarning);
        assert_eq!(get_log_level(AV_LOG_WARNING), LCEVC_LogWarning);
        assert_eq!(get_log_level(AV_LOG_WARNING + 1), LCEVC_LogInfo);
        assert_eq!(get_log_level(AV_LOG_INFO), LCEVC_LogInfo);
        assert_eq!(get_log_level(AV_LOG_INFO + 1), LCEVC_LogDebug);
        assert_eq!(get_log_level(AV_LOG_DEBUG), LCEVC_LogDebug);
        assert_eq!(get_log_level(AV_LOG_DEBUG + 1), LCEVC_LogTrace);
        assert_eq!(get_log_level(i32::MAX), LCEVC_LogTrace);
    }

    #[test]
    fn level_map_values() {
        assert_eq!(LEVEL_MAP.len(), 7);
        assert_eq!(LEVEL_MAP[0], 0);
        assert_eq!(i32::from(LEVEL_MAP[1]), AV_LOG_FATAL);
        assert_eq!(i32::from(LEVEL_MAP[2]), AV_LOG_ERROR);
        assert_eq!(i32::from(LEVEL_MAP[3]), AV_LOG_WARNING);
        assert_eq!(i32::from(LEVEL_MAP[4]), AV_LOG_INFO);
        assert_eq!(i32::from(LEVEL_MAP[5]), AV_LOG_DEBUG);
        assert_eq!(i32::from(LEVEL_MAP[6]), AV_LOG_TRACE);
    }

    #[test]
    fn sscanf_uint_cases() {
        assert_eq!(sscanf_uint(b"5 hello"), Some(5));
        assert_eq!(sscanf_uint(b"  12 x"), Some(12));
        assert_eq!(sscanf_uint(b"+7"), Some(7));
        assert_eq!(sscanf_uint(b"-1"), Some(u32::MAX));
        assert_eq!(sscanf_uint(b"abc"), None);
        assert_eq!(sscanf_uint(b""), None);
        assert_eq!(sscanf_uint(b"   "), None);
        assert_eq!(sscanf_uint(b"4294967295"), Some(u32::MAX));
        assert_eq!(sscanf_uint(b"4294967296"), Some(0)); // wraps like C %u
    }

    #[test]
    fn lcevc_default_picture_desc_fields() {
        let mut desc = LCEVC_PictureDesc {
            width: 999,
            height: 999,
            ..Default::default()
        };
        assert_eq!(
            lcevc_default_picture_desc(&mut desc, LCEVC_I420_8, 1920, 1080),
            LCEVC_Success
        );
        assert_eq!(desc.width, 1920);
        assert_eq!(desc.height, 1080);
        assert_eq!(desc.color_format, LCEVC_I420_8);
        assert_eq!(desc.color_range, LCEVC_ColorRange_Unknown);
        assert_eq!(desc.color_primaries, LCEVC_ColorPrimaries_Unspecified);
        assert_eq!(
            desc.matrix_coefficients,
            LCEVC_MatrixCoefficients_Unspecified
        );
        assert_eq!(
            desc.transfer_characteristics,
            LCEVC_TransferCharacteristics_Unspecified
        );
        assert_eq!(desc.hdr_static_info, LCEVC_HDRStaticInfo::default());
        assert_eq!(desc.sample_aspect_ratio_num, 0);
        assert_eq!(desc.sample_aspect_ratio_den, 1);
        assert_eq!(desc.crop_top, 0);
    }

    #[test]
    fn options_table() {
        let class = lcevcdec_context_class();
        assert_eq!(class.class_name, "liblcevc_dec");
        assert_eq!(class.category, class_category::DECODER);
        assert_eq!(class.version, LIBAVUTIL_VERSION_INT);
        let names: Vec<&str> = class.option.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "passthrough_mode",
                "disable",
                "allow",
                "force",
                "scale",
                "allow_dithering",
                "highlight_residuals",
                "threads",
                "pipeline"
            ]
        );
        let pp = &class.option[0];
        assert_eq!(pp.type_, AVOptionType::INT);
        assert_eq!(pp.default_val, OptDefaultValue::Int(0));
        assert_eq!(pp.min, -1.0);
        assert_eq!(pp.max, 2.0);
        assert_eq!(pp.unit.as_deref(), Some("passthrough_mode"));
        assert_eq!(
            pp.flags,
            AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
        );
        assert_eq!(class.option[1].type_, AVOptionType::CONST);
        assert_eq!(class.option[1].default_val, OptDefaultValue::Int(-1));
        assert_eq!(class.option[5].default_val, OptDefaultValue::Int(1));
        assert_eq!(class.option[6].default_val, OptDefaultValue::Int(0));
        assert_eq!(class.option[7].default_val, OptDefaultValue::Int(1));
        assert_eq!(class.option[7].max, i32::MAX as f64);
        assert_eq!(class.option[8].type_, AVOptionType::STRING);
        assert_eq!(class.option[8].default_val, OptDefaultValue::Str(None));
    }

    #[test]
    fn alloc_defaults_and_options() {
        let mut options: Option<AVDictionary> = None;
        let ctx = ff_lcevc_alloc(&mut options, AV_LOG_DEBUG).expect("alloc");
        let ctx = ctx.data();
        assert_eq!(ctx.initialized, FF_LCEVCDEC_UNINIT);
        assert_eq!(ctx.loglevel, AV_LOG_DEBUG);
        assert_eq!(ctx.passthrough_mode, 0);
        assert_eq!(ctx.allow_dithering, 1);
        assert_eq!(ctx.highlight_residuals, 0);
        assert_eq!(ctx.threads, 1);
        assert!(ctx.pipeline.is_none());
        assert!(ctx.decoder.is_none());
        assert!(ctx.cbc.is_some());
        assert!(ctx.frame_pool.is_some());
        assert!(ctx.class.is_some());
        assert_eq!(ctx.frag.nb_units, 0);
    }

    #[test]
    fn alloc_with_dict() {
        let mut options: Option<AVDictionary> = None;
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(
                &mut options,
                Some("passthrough_mode"),
                Some("force"),
                0
            ),
            0
        );
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(&mut options, Some("threads"), Some("4"), 0),
            0
        );
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(
                &mut options,
                Some("allow_dithering"),
                Some("0"),
                0
            ),
            0
        );
        let ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data();
        assert_eq!(ctx.passthrough_mode, 1);
        assert_eq!(ctx.threads, 4);
        assert_eq!(ctx.allow_dithering, 0);
        // applied entries are removed from the dictionary
        assert!(options.is_none());
    }

    #[test]
    fn alloc_unknown_option() {
        let mut options: Option<AVDictionary> = None;
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(&mut options, Some("bogus"), Some("1"), 0),
            0
        );
        let ret = ff_lcevc_alloc(&mut options, 0);
        assert_eq!(ret.err(), Some(AVERROR_OPTION_NOT_FOUND));
        // the unknown entry is left in the dictionary
        assert!(options.is_some());
    }

    #[test]
    fn alloc_bad_option_value() {
        let mut options: Option<AVDictionary> = None;
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(&mut options, Some("threads"), Some("-1"), 0),
            0
        );
        let ret = ff_lcevc_alloc(&mut options, 0);
        assert!(ret.is_err(), "out-of-range value must be rejected");
    }

    #[test]
    fn pipeline_option_roundtrip() {
        let mut options: Option<AVDictionary> = None;
        assert_eq!(
            rustmpeg_util::opt::av_dict_set(&mut options, Some("pipeline"), Some("cpu"), 0),
            0
        );
        let ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        assert_eq!(ctx.data().pipeline.as_deref(), Some("cpu"));
    }

    #[test]
    fn event_callback_log_events() {
        // A recording av_log is not available; the callback must not panic
        // and must reject the malformed cases.
        event_callback(
            None,
            LCEVC_Log,
            LCEVC_PictureHandle::default(),
            None,
            b"5 hello\0",
            8,
            None,
        );
        // size < 3
        event_callback(None, LCEVC_Log, LCEVC_PictureHandle::default(), None, b"5", 1, None);
        // non-numeric
        event_callback(
            None,
            LCEVC_Log,
            LCEVC_PictureHandle::default(),
            None,
            b"abc\0",
            4,
            None,
        );
        // level 0 (disabled) and level >= count
        event_callback(
            None,
            LCEVC_Log,
            LCEVC_PictureHandle::default(),
            None,
            b"0 zero\0",
            6,
            None,
        );
        event_callback(
            None,
            LCEVC_Log,
            LCEVC_PictureHandle::default(),
            None,
            b"7 too high\0",
            10,
            None,
        );
        // non-log event
        event_callback(
            None,
            LCEVC_Exit,
            LCEVC_PictureHandle::default(),
            None,
            b"5 hello\0",
            8,
            None,
        );
    }

    #[test]
    fn frame_pool_recycles() {
        let mut options: Option<AVDictionary> = None;
        let ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let pool = ctx.data().frame_pool.as_ref().expect("pool");
        let mut a = pool.get().expect("get");
        {
            let a = a.data_mut().expect("exclusive");
            assert!(a.frame.is_some());
            assert!(a.lcevc.is_none());
        }
        // Return it (reset_cb runs), then get it back.
        drop(a);
        let mut b = pool.get().expect("get");
        {
            let b = b.data_mut().expect("exclusive");
            assert!(b.frame.is_some());
        }
    }

    #[test]
    fn lcevc_init_without_backend_fails() {
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        // lcevc_init is private; drive it through ff_lcevc_process.
        let mut frame_ctx = FFLCEVCFrame::default();
        let mut frame = AVFrame::new();
        let ret = ff_lcevc_process(None, ctx, &mut frame_ctx, &mut frame);
        assert_eq!(ret, AVERROR_EXTERNAL);
        assert_eq!(ctx.initialized, FF_LCEVCDEC_FAIL);
        // Second call: FAIL short-circuits to 0.
        let ret = ff_lcevc_process(None, ctx, &mut frame_ctx, &mut frame);
        assert_eq!(ret, 0);
    }

    #[test]
    fn parse_frame_no_side_data_panics_like_c() {
        // C: av_frame_get_side_data(...) is dereferenced without a NULL check
        // in ff_lcevc_parse_frame.  The Rust model uses expect() (the same
        // hard invariant).
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        let frame = AVFrame::new();
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ff_lcevc_parse_frame(ctx, &frame, &mut format, &mut base_format, &mut width, &mut height)
        }));
        assert!(r.is_err(), "missing side data must panic (C NULL deref)");
    }

    #[test]
    fn parse_frame_empty_side_data() {
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        let mut frame = AVFrame::new();
        frame.side_data.push(AVFrameSideData {
            type_: AV_FRAME_DATA_LCEVC,
            buf: rustmpeg_util::AVBuffer::from_bytes(&[]),
            metadata: None,
        });
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        let ret = ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        );
        // ff_cbs_read on empty data: split_fragment returns 0 (data_size == 0),
        // no units, find_process_block -> ENOENT -> ret 0.
        assert_eq!(ret, 0);
        assert_eq!(format, -1);
        assert_eq!(base_format, -1);
    }

    #[test]
    fn parse_frame_global_config_table() {
        // 1920x1080 (resolution_type 26), 4:2:0 (chroma 1), 8-bit (depth 0).
        // Same access unit as the lcevc_parser oracle fixture `global_420_8`.
        let au = hex_bytes("000001780041344080");
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        let mut frame = AVFrame::new();
        frame.side_data.push(AVFrameSideData {
            type_: AV_FRAME_DATA_LCEVC,
            buf: rustmpeg_util::AVBuffer::from_bytes(&au),
            metadata: None,
        });
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        let ret = ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        );
        assert_eq!(ret, 0);
        assert_eq!(format, AV_PIX_FMT_YUV420P);
        assert_eq!(base_format, AV_PIX_FMT_YUV420P);
        assert_eq!(width, 1920);
        assert_eq!(height, 1080);
    }

    #[test]
    fn parse_frame_custom_dimensions() {
        let au = hex_bytes("0000017800e1087e40000004d2023780");
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        let mut frame = AVFrame::new();
        frame.side_data.push(AVFrameSideData {
            type_: AV_FRAME_DATA_LCEVC,
            buf: rustmpeg_util::AVBuffer::from_bytes(&au),
            metadata: None,
        });
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        let ret = ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        );
        assert_eq!(ret, 0);
        assert_eq!(width, 1234);
        assert_eq!(height, 567);
    }

    #[test]
    fn parse_frame_garbage() {
        let au = hex_bytes("0000017800ff");
        let mut options: Option<AVDictionary> = None;
        let mut ctx = ff_lcevc_alloc(&mut options, 0).expect("alloc");
        let ctx = ctx.data_mut().expect("exclusive");
        let mut frame = AVFrame::new();
        frame.side_data.push(AVFrameSideData {
            type_: AV_FRAME_DATA_LCEVC,
            buf: rustmpeg_util::AVBuffer::from_bytes(&au),
            metadata: None,
        });
        let mut format = -1;
        let mut base_format = -1;
        let mut width = 0;
        let mut height = 0;
        // Must not panic; the return is whatever the CBS parse produces.
        let _ = ff_lcevc_parse_frame(
            ctx,
            &frame,
            &mut format,
            &mut base_format,
            &mut width,
            &mut height,
        );
    }
}
