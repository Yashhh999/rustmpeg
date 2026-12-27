//! `libavcodec/cbs_bsf.c` — generic Coded Bitstream (CBS) bitstream-filter
//! layer (`FFmpeg` release/9.1), plus the subset of `cbs.c` (libavcodec)
//! that the generic layer calls.
//!
//! # Scope
//!
//! `cbs_bsf.c` itself is thin generic glue: it reads a packet (or the
//! `AV_PKT_DATA_NEW_EXTRADATA` side data, or the codec-par extradata) into a
//! [`CodedBitstreamFragment`], calls the codec-specific `update_fragment`
//! hook, and serialises the fragment back.  The C file relies on the generic
//! CBS framework in `cbs.c` (`ff_cbs_init`, `ff_cbs_read_*`, `ff_cbs_write_*`,
//! `ff_cbs_fragment_*`, `ff_cbs_trace_*`); that framework is ported here as
//! well because `cbs.rs` is a separate module and the two files are
//! inseparable in practice.  The ported subset is:
//!
//! * `ff_cbs_init` / `ff_cbs_flush` / `ff_cbs_close`
//! * `ff_cbs_read_extradata` / `ff_cbs_read_packet` /
//!   `ff_cbs_read_packet_side_data` / `ff_cbs_read`
//! * `ff_cbs_write_fragment_data` / `ff_cbs_write_extradata` /
//!   `ff_cbs_write_packet`
//! * `ff_cbs_fragment_reset` / `ff_cbs_fragment_free`
//! * `ff_cbs_trace_header` / `ff_cbs_trace_read_log` / `ff_cbs_trace_write_log`
//! * `ff_cbs_all_codec_ids`
//!
//! The codec-specific hooks are the [`CodedBitstreamType`] trait (the C
//! `CodedBitstreamType` vtable) and the [`CbsBsfType`] trait (the C
//! `CBSBSFType` struct).  Codec modules register their
//! [`CodedBitstreamType`] with [`ff_cbs_register_type`]; [`ff_cbs_init`]
//! then finds it by `AVCodecID`.
//!
//! # Rust mapping
//!
//! * C `uint8_t *data` + `size_t data_size` + `AVBufferRef *data_ref` become
//!   `data_ref: Option<AVBuffer>` + `data_offset: usize` + `data_size: usize`
//!   (a view into the refcounted buffer).  [`CodedBitstreamFragment::data`]
//!   and [`CodedBitstreamUnit::data`] return the view.
//! * C `void *content` / `void *content_ref` become
//!   `Option<Box<dyn Any + Send + Sync>>`; codec code downcasts.
//! * C `void *log_ctx` becomes `Option<&'static str>` (the filter name).
//! * C `trace_context` is dropped: the trace callbacks receive
//!   `&mut CodedBitstreamContext` directly.
//! * C `PutBitContext` is the growable [`PutBitContext`] of
//!   `rustmpeg-bitstream`; the fixed-buffer `AVERROR(ENOSPC)` retry loop of
//!   `cbs_write_unit_data` is therefore unreachable (the writer grows).
//! * `AVPacket.data`/`size` are derived from `buf`/`offset` locally, so
//!   `ff_cbs_write_packet` sets `pkt.buf` (a clone of the fragment buffer)
//!   and `pkt.offset = 0`; the other packet fields are untouched, exactly
//!   like C.
//!
//! # Documented limits
//!
//! * The `ff_cbs_all_codec_ids` table assumes every `CONFIG_CBS_*` is 1 (the
//!   Gyan 9.1-full oracle build).  A build with some CBS codecs disabled must
//!   filter the table.
//! * `ff_cbs_bsf_generic_init` checks `!par_in.extradata.is_empty()`; C
//!   checks the pointer, so a non-NULL zero-length extradata is treated as
//!   absent locally (the local `AVCodecParameters` has no separate pointer).
//! * `cbs_read_fragment_content` uses `assert!` for the C `av_assert0`
//!   invariants (unit data present); a violation panics instead of aborting.
//! * `ff_cbs_read_packet_side_data` with no side data reads an empty
//!   fragment (C passes NULL/0; the local slice is empty).
//! * `ff_cbs_insert_unit_content`, `ff_cbs_append_unit_data`,
//!   `ff_cbs_delete_unit`, `ff_cbs_alloc_unit_content`,
//!   `ff_cbs_make_unit_refcounted`, `ff_cbs_make_unit_writable` and
//!   `ff_cbs_discard_units` are not ported: `cbs_bsf.c` never calls them.
//! * `ff_cbs_read_extradata_from_codec` is not ported (no `AVCodecContext`
//!   extradata access is needed by `cbs_bsf.c`).
//! * `ff_cbs_read_unsigned` / `ff_cbs_write_unsigned` / ... bit-level helpers
//!   are not ported (codec-specific modules own them).
//! * The `BSF_ELEMENT_OPTIONS_*` `AVOption` table macros are not ported
//!   (codec-specific BSFs own their option tables); the `BSF_ELEMENT_*`
//!   enum values are.
//!
//! # Traps
//!
//! * `ff_cbs_bsf_generic_filter` unrefs the output packet on every error
//!   path after `ff_bsf_get_packet_ref` succeeded, and resets the fragment
//!   *after* the error is recorded (C's `fail:` label).
//! * `cbs_bsf_update_side_data` returns early on `update_fragment` /
//!   `write_fragment_data` errors *without* resetting the fragment (C only
//!   resets on success); the caller's `fail:` label resets it.
//! * `ff_cbs_bsf_generic_init` resets the fragment on every path after the
//!   contexts are created, including the extradata error paths.
//! * `ff_cbs_write_fragment_data` skips units whose `content` is NULL
//!   (bitstream-only units) and rewrites only decomposed units.
//! * `ff_cbs_write_packet` leaves `pkt.side_data` untouched (C only replaces
//!   `buf`/`data`/`size`).
//! * `av_packet_new_side_data` replaces an existing `AV_PKT_DATA_NEW_EXTRADATA`
//!   entry in place (the local `av_packet_add_side_data` semantics).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc
)]

use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_util::AVPacket;
use rustmpeg_util::error::{av_err2str, averror};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::{AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE, av_log};
use rustmpeg_util::opt::AVClass;

use rustmpeg_codec_core::bsf::{AVBSFContext, ff_bsf_get_packet_ref};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_APV, AV_CODEC_ID_AV1, AV_CODEC_ID_H264, AV_CODEC_ID_H265, AV_CODEC_ID_H266,
    AV_CODEC_ID_LCEVC, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE,
    AV_CODEC_ID_VP8, AV_CODEC_ID_VP9,
};
use rustmpeg_codec_core::codec_par::{AV_INPUT_BUFFER_PADDING_SIZE, AVCodecParameters};
use rustmpeg_codec_core::packet::{
    av_packet_get_side_data, av_packet_new_side_data, av_packet_unref,
};

/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)`.
const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(EAGAIN)`.
const AVERROR_EAGAIN: i32 = averror(11);

// ---------------------------------------------------------------------------
// Coded bitstream data model (libavcodec/cbs.h)
// ---------------------------------------------------------------------------

/// `CodedBitstreamUnitType` (`uint32_t`).
pub type CodedBitstreamUnitType = u32;

/// `CodedBitstreamUnit` (`cbs.h`).
///
/// `data_ref`/`data_offset`/`data_size` model C's `uint8_t *data` +
/// `size_t data_size` + `AVBufferRef *data_ref`: the unit data is the
/// `data_size` bytes at `data_offset` inside `data_ref`.
#[derive(Default)]
pub struct CodedBitstreamUnit {
    /// Codec-specific type of this unit.
    pub type_: CodedBitstreamUnitType,
    /// Reference to the buffer containing the unit data.
    pub data_ref: Option<AVBuffer>,
    /// Offset of the unit data inside `data_ref`.
    pub data_offset: usize,
    /// Number of bytes in the bitstream (including padding bits in the last
    /// byte).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte.
    pub data_bit_padding: usize,
    /// Decomposed form of the unit (codec-specific).
    pub content: Option<Box<dyn Any + Send + Sync>>,
    /// Reference-counted backing of `content`, when the content is
    /// reference counted.
    pub content_ref: Option<Box<dyn Any + Send + Sync>>,
}

impl std::fmt::Debug for CodedBitstreamUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamUnit")
            .field("type_", &self.type_)
            .field("data_offset", &self.data_offset)
            .field("data_size", &self.data_size)
            .field("data_bit_padding", &self.data_bit_padding)
            .field("has_content", &self.content.is_some())
            .finish_non_exhaustive()
    }
}

impl CodedBitstreamUnit {
    /// The unit data view (`unit->data`, `unit->data_size`).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        let off = self.data_offset;
        let size = self.data_size;
        match &self.data_ref {
            Some(buf) => {
                let buf = buf.as_slice();
                let end = off.saturating_add(size).min(buf.len());
                let start = off.min(end);
                &buf[start..end]
            }
            None => &[],
        }
    }

    /// Mutable view of the unit data (`unit->data`).
    pub fn data_mut(&mut self) -> &mut [u8] {
        let off = self.data_offset;
        let size = self.data_size;
        match &mut self.data_ref {
            Some(buf) => {
                let buf = buf.as_mut_slice();
                let end = off.saturating_add(size).min(buf.len());
                let start = off.min(end);
                &mut buf[start..end]
            }
            None => &mut [],
        }
    }
}

/// `CodedBitstreamFragment` (`cbs.h`).
#[derive(Default)]
pub struct CodedBitstreamFragment {
    /// Reference to the buffer containing the fragment data.
    pub data_ref: Option<AVBuffer>,
    /// Offset of the fragment data inside `data_ref`.
    pub data_offset: usize,
    /// Number of bytes in the bitstream.
    pub data_size: usize,
    /// Number of bits to ignore in the final byte.
    pub data_bit_padding: usize,
    /// Number of units in this fragment.
    pub nb_units: i32,
    /// Number of allocated units (`units.len()`).
    pub nb_units_allocated: i32,
    /// The units array (only the first `nb_units` are valid).
    pub units: Vec<CodedBitstreamUnit>,
}

impl std::fmt::Debug for CodedBitstreamFragment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamFragment")
            .field("data_offset", &self.data_offset)
            .field("data_size", &self.data_size)
            .field("data_bit_padding", &self.data_bit_padding)
            .field("nb_units", &self.nb_units)
            .field("nb_units_allocated", &self.nb_units_allocated)
            .finish_non_exhaustive()
    }
}

impl CodedBitstreamFragment {
    /// The fragment data view (`frag->data`, `frag->data_size`).
    #[must_use]
    pub fn data(&self) -> &[u8] {
        let off = self.data_offset;
        let size = self.data_size;
        match &self.data_ref {
            Some(buf) => {
                let buf = buf.as_slice();
                let end = off.saturating_add(size).min(buf.len());
                let start = off.min(end);
                &buf[start..end]
            }
            None => &[],
        }
    }

    /// Mutable view of the fragment data (`frag->data`).
    pub fn data_mut(&mut self) -> &mut [u8] {
        let off = self.data_offset;
        let size = self.data_size;
        match &mut self.data_ref {
            Some(buf) => {
                let buf = buf.as_mut_slice();
                let end = off.saturating_add(size).min(buf.len());
                let start = off.min(end);
                &mut buf[start..end]
            }
            None => &mut [],
        }
    }
}

/// `CodedBitstreamContext` (`cbs.h`).
pub struct CodedBitstreamContext {
    /// Logging context passed to all `av_log()` calls (C: `void *log_ctx`).
    pub log_ctx: Option<&'static str>,
    /// Internal codec-specific hooks.
    pub codec: Option<&'static dyn CodedBitstreamType>,
    /// Internal codec-specific data.
    pub priv_data: Option<Box<dyn Any + Send + Sync>>,
    /// Unit types which should be decomposed when reading (`None` = all).
    pub decompose_unit_types: Option<Vec<CodedBitstreamUnitType>>,
    /// Length of `decompose_unit_types`.
    pub nb_decompose_unit_types: i32,
    /// Enable trace output during read/write operations.
    pub trace_enable: bool,
    /// Log level for default trace output.
    pub trace_level: i32,
    /// Callback for read tracing.
    pub trace_read_callback: Option<CbsTraceReadCallback>,
    /// Callback for write tracing.
    pub trace_write_callback: Option<CbsTraceWriteCallback>,
    /// Write buffer (C: intermediate buffer when writing units).
    pub write_buffer: Vec<u8>,
    /// Size of the write buffer.
    pub write_buffer_size: usize,
}

impl std::fmt::Debug for CodedBitstreamContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamContext")
            .field("log_ctx", &self.log_ctx)
            .field("has_codec", &self.codec.is_some())
            .field("has_priv_data", &self.priv_data.is_some())
            .field("trace_enable", &self.trace_enable)
            .field("trace_level", &self.trace_level)
            .field("write_buffer_size", &self.write_buffer_size)
            .finish_non_exhaustive()
    }
}

/// `CBSTraceReadCallback` (`cbs.h`).
///
/// The C callback receives the trace context as a `void *`; here the
/// context is passed directly.
pub type CbsTraceReadCallback =
    fn(&mut CodedBitstreamContext, &GetBitContext<'_>, i32, &str, Option<&[i32]>, i64);

/// `CBSTraceWriteCallback` (`cbs.h`).
pub type CbsTraceWriteCallback =
    fn(&mut CodedBitstreamContext, &mut PutBitContext, i32, &str, Option<&[i32]>, i64);

/// `CodedBitstreamType` (`cbs_internal.h`) — the codec-specific vtable.
///
/// The C hooks are static function pointers; here they are `&self` methods so
/// the trait is dyn-compatible (the codec object itself carries no state —
/// codec state lives in `CodedBitstreamContext::priv_data`).
pub trait CodedBitstreamType: Send + Sync {
    /// `CodedBitstreamType.codec_id`.
    fn codec_id(&self) -> i32;

    /// Split `frag->data` into coded bitstream units, creating `frag->units`.
    /// `header` is set when the fragment came from a header block.
    fn split_fragment(
        &self,
        ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        header: bool,
    ) -> i32;

    /// Read `unit->data` and decompose it into `unit->content`.
    fn read_unit(&self, ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32;

    /// Write the bitstream of `unit->content` into `pbc`.
    fn write_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32;

    /// Read the data from all of `frag->units` and assemble it into a
    /// bitstream for the whole fragment.
    fn assemble_fragment(
        &self,
        ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32;

    /// Reset the codec internal state.
    fn flush(&self, _ctx: &mut CodedBitstreamContext) {}

    /// Free the codec internal state.
    fn close(&self, _ctx: &mut CodedBitstreamContext) {}

    /// Allocate the codec private data (`CodedBitstreamType.priv_data_size`).
    fn new_priv_data(&self) -> Option<Box<dyn Any + Send + Sync>> {
        None
    }
}

/// `CBSBSFType` (`cbs_bsf.h`) — the codec-specific BSF hooks.
///
/// C stores this as a static struct and keeps the filter state in the BSF
/// private context; here the trait object *is* the state (the concrete BSF
/// owns it), which is the safe-Rust equivalent of casting `bsf->priv_data`.
pub trait CbsBsfType: Send {
    /// `CBSBSFType.codec_id`.
    fn codec_id(&self) -> i32;
    /// Name of a frame fragment in this codec (e.g. "access unit").
    fn fragment_name(&self) -> &'static str;
    /// Name of a unit for this BSF, for error messages (e.g. "NAL unit").
    fn unit_name(&self) -> &'static str;
    /// Update the content of a fragment.  `pkt` is `None` when an extradata
    /// header fragment is being updated.
    fn update_fragment(
        &mut self,
        bsf: &mut AVBSFContext,
        pkt: Option<&mut AVPacket>,
        frag: &mut CodedBitstreamFragment,
    ) -> i32;
}

/// `CBSBSFContext` (`cbs_bsf.h`).
///
/// C embeds this as the first member of the BSF private context; the Rust
/// caller owns it separately and passes it alongside the [`AVBSFContext`].
pub struct CBSBSFContext {
    /// `CBSBSFContext.class` (unused by `cbs_bsf.c`).
    pub class: Option<AVClass>,
    /// The codec-specific type/state.
    pub type_: Option<Box<dyn CbsBsfType>>,
    /// Input CBS context.
    pub input: Option<Box<CodedBitstreamContext>>,
    /// Output CBS context.
    pub output: Option<Box<CodedBitstreamContext>>,
    /// The shared fragment.
    pub fragment: CodedBitstreamFragment,
}

impl CBSBSFContext {
    /// A zeroed `CBSBSFContext` (C `av_mallocz`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            class: None,
            type_: None,
            input: None,
            output: None,
            fragment: CodedBitstreamFragment::default(),
        }
    }
}

impl Default for CBSBSFContext {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for CBSBSFContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CBSBSFContext")
            .field("has_type", &self.type_.is_some())
            .field("input", &self.input)
            .field("output", &self.output)
            .field("fragment", &self.fragment)
            .finish_non_exhaustive()
    }
}

/// `ff_cbs_all_codec_ids` (`cbs_bsf.c`).
///
/// Terminated by `AV_CODEC_ID_NONE`.  Assumes every `CONFIG_CBS_*` is 1 (see
/// the module docs).
pub const FF_CBS_ALL_CODEC_IDS: &[i32] = &[
    AV_CODEC_ID_APV,
    AV_CODEC_ID_AV1,
    AV_CODEC_ID_H264,
    AV_CODEC_ID_H265,
    AV_CODEC_ID_H266,
    AV_CODEC_ID_LCEVC,
    AV_CODEC_ID_MJPEG,
    AV_CODEC_ID_MPEG2VIDEO,
    AV_CODEC_ID_VP8,
    AV_CODEC_ID_VP9,
    AV_CODEC_ID_NONE,
];

/// Options for element manipulation (`cbs_bsf.h` anonymous enum).
pub const BSF_ELEMENT_PASS: i32 = 0;
/// Insert this element, replacing any existing instances of it.
pub const BSF_ELEMENT_INSERT: i32 = 1;
/// Remove this element if it appears in the stream.
pub const BSF_ELEMENT_REMOVE: i32 = 2;
/// Extract this element to side data.
pub const BSF_ELEMENT_EXTRACT: i32 = 3;

// ---------------------------------------------------------------------------
// cbs.c — context lifecycle
// ---------------------------------------------------------------------------

static CBS_TYPE_TABLE: OnceLock<Mutex<Vec<&'static dyn CodedBitstreamType>>> = OnceLock::new();

/// Register a [`CodedBitstreamType`] in the global table (`cbs_type_table[]`
/// in C, which is built from the `CONFIG_CBS_*` codec modules).
pub fn ff_cbs_register_type(type_: &'static dyn CodedBitstreamType) {
    let table = CBS_TYPE_TABLE.get_or_init(|| Mutex::new(Vec::new()));
    table
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(type_);
}

/// `ff_cbs_init()` (`cbs.c`).
///
/// Finds the codec type by `codec_id` and allocates a zeroed context.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when no codec type is registered for `codec_id`.
pub fn ff_cbs_init(
    codec_id: i32,
    log_ctx: Option<&'static str>,
) -> Result<Box<CodedBitstreamContext>, i32> {
    let table = CBS_TYPE_TABLE.get_or_init(|| Mutex::new(Vec::new()));
    let type_ = {
        let guard = table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.iter().copied().find(|t| t.codec_id() == codec_id)
    };
    let Some(type_) = type_ else {
        return Err(AVERROR_EINVAL);
    };
    Ok(Box::new(CodedBitstreamContext {
        log_ctx,
        codec: Some(type_),
        priv_data: type_.new_priv_data(),
        decompose_unit_types: None,
        nb_decompose_unit_types: 0,
        trace_enable: false,
        trace_level: AV_LOG_TRACE,
        trace_read_callback: None,
        trace_write_callback: None,
        write_buffer: Vec::new(),
        write_buffer_size: 1024 * 1024,
    }))
}

/// `ff_cbs_flush()` (`cbs.c`).
pub fn ff_cbs_flush(ctx: &mut CodedBitstreamContext) {
    if let Some(codec) = ctx.codec {
        codec.flush(ctx);
    }
}

/// `ff_cbs_close()` (`cbs.c`).
pub fn ff_cbs_close(ctx: &mut Option<Box<CodedBitstreamContext>>) {
    if let Some(mut ctx) = ctx.take() {
        if let Some(codec) = ctx.codec {
            codec.close(&mut ctx);
        }
        // write_buffer / priv_data are dropped here.
    }
}

// ---------------------------------------------------------------------------
// cbs.c — fragment management
// ---------------------------------------------------------------------------

/// `cbs_unit_uninit()` (`cbs.c`).
fn cbs_unit_uninit(unit: &mut CodedBitstreamUnit) {
    unit.content = None;
    unit.content_ref = None;
    unit.data_ref = None;
    unit.data_offset = 0;
    unit.data_size = 0;
    unit.data_bit_padding = 0;
}

/// `ff_cbs_fragment_reset()` (`cbs.c`).
///
/// Frees the units and the fragment data buffer but keeps the units array
/// (C: `frag->units` is not freed).
pub fn ff_cbs_fragment_reset(frag: &mut CodedBitstreamFragment) {
    for unit in frag.units.iter_mut().take(frag.nb_units.max(0) as usize) {
        cbs_unit_uninit(unit);
    }
    frag.nb_units = 0;
    frag.data_ref = None;
    frag.data_offset = 0;
    frag.data_size = 0;
    frag.data_bit_padding = 0;
}

/// `ff_cbs_fragment_free()` (`cbs.c`).
///
/// Frees the units array in addition to [`ff_cbs_fragment_reset`].
pub fn ff_cbs_fragment_free(frag: &mut CodedBitstreamFragment) {
    ff_cbs_fragment_reset(frag);
    frag.units.clear();
    frag.nb_units_allocated = 0;
}

// ---------------------------------------------------------------------------
// cbs.c — reading
// ---------------------------------------------------------------------------

/// `cbs_read_fragment_content()` (`cbs.c`).
fn cbs_read_fragment_content(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    for i in 0..frag.nb_units.max(0) as usize {
        let unit = &mut frag.units[i];

        if let Some(types) = &ctx.decompose_unit_types {
            if !types.contains(&unit.type_) {
                continue;
            }
        }

        unit.content = None;
        unit.content_ref = None;

        // av_assert0(unit->data && unit->data_ref)
        assert!(unit.data_ref.is_some(), "unit data is not set");

        let err = ctx.codec.unwrap().read_unit(ctx, unit);
        if err == AVERROR_ENOSYS {
            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "Decomposition unimplemented for unit {i} (type {}).\n",
                    unit.type_
                ),
            );
        } else if err == AVERROR_EAGAIN {
            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "Skipping decomposition of unit {i} (type {}).\n",
                    unit.type_
                ),
            );
            unit.content = None;
            unit.content_ref = None;
        } else if err < 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to read unit {i} (type {}): {}.\n",
                    unit.type_,
                    av_err2str(err)
                ),
            );
            return err;
        }
    }
    0
}

/// `cbs_fill_fragment_data()` (`cbs.c`).
fn cbs_fill_fragment_data(frag: &mut CodedBitstreamFragment, data: &[u8]) -> i32 {
    // av_assert0(!frag->data && !frag->data_ref)
    assert!(
        frag.data_ref.is_none() && frag.data_size == 0,
        "fragment data already set"
    );

    let mut buf = vec![0u8; data.len() + AV_INPUT_BUFFER_PADDING_SIZE];
    buf[..data.len()].copy_from_slice(data);
    frag.data_ref = Some(AVBuffer::from_arc(Arc::new(buf)));
    frag.data_offset = 0;
    frag.data_size = data.len();
    0
}

/// `cbs_read_data()` (`cbs.c`).
///
/// `data_offset` is the offset of `data` inside `buf` (C encodes it in the
/// `data` pointer; the local model needs it explicitly).
fn cbs_read_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBuffer>,
    data: &[u8],
    data_offset: usize,
    header: bool,
) -> i32 {
    if let Some(buf) = buf {
        frag.data_ref = Some(buf.clone());
        frag.data_offset = data_offset;
        frag.data_size = data.len();
    } else {
        let err = cbs_fill_fragment_data(frag, data);
        if err < 0 {
            return err;
        }
    }

    let err = ctx.codec.unwrap().split_fragment(ctx, frag, header);
    if err < 0 {
        return err;
    }

    cbs_read_fragment_content(ctx, frag)
}

/// `ff_cbs_read_extradata()` (`cbs.c`).
pub fn ff_cbs_read_extradata(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    par: &AVCodecParameters,
) -> i32 {
    cbs_read_data(ctx, frag, None, &par.extradata, 0, true)
}

/// `ff_cbs_read_packet()` (`cbs.c`).
pub fn ff_cbs_read_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    pkt: &AVPacket,
) -> i32 {
    cbs_read_data(ctx, frag, pkt.buf.as_ref(), pkt.data(), pkt.offset, false)
}

/// `ff_cbs_read_packet_side_data()` (`cbs.c`).
pub fn ff_cbs_read_packet_side_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    pkt: &AVPacket,
) -> i32 {
    let side_data = av_packet_get_side_data(
        pkt,
        rustmpeg_codec_core::avcodec::AV_PKT_DATA_NEW_EXTRADATA as i32,
    )
    .unwrap_or(&[]);
    cbs_read_data(ctx, frag, None, side_data, 0, true)
}

/// `ff_cbs_read()` (`cbs.c`).
pub fn ff_cbs_read(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBuffer>,
    data: &[u8],
) -> i32 {
    // C takes the data pointer separately from buf; the local model has no
    // way to express a sub-slice offset here, so data must start at the
    // beginning of buf (offset 0).
    cbs_read_data(ctx, frag, buf, data, 0, false)
}

// ---------------------------------------------------------------------------
// cbs.c — writing
// ---------------------------------------------------------------------------

/// `cbs_alloc_unit_data()` (`cbs.c`).
fn cbs_alloc_unit_data(unit: &mut CodedBitstreamUnit, size: usize) -> i32 {
    // av_assert0(!unit->data && !unit->data_ref)
    assert!(
        unit.data_ref.is_none() && unit.data_size == 0,
        "unit data already set"
    );

    let buf = vec![0u8; size + AV_INPUT_BUFFER_PADDING_SIZE];
    unit.data_ref = Some(AVBuffer::from_arc(Arc::new(buf)));
    unit.data_offset = 0;
    unit.data_size = size;
    0
}

/// `cbs_write_unit_data()` (`cbs.c`).
///
/// C uses a fixed 1 MB write buffer and doubles it on `AVERROR(ENOSPC)`;
/// the Rust [`PutBitContext`] grows, so the retry loop is unreachable and
/// `write_buffer_size` only tracks the high-water mark.
fn cbs_write_unit_data(ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32 {
    let mut pbc = PutBitContext::new();

    let ret = ctx.codec.unwrap().write_unit(ctx, unit, &mut pbc);
    if ret < 0 {
        // C: AVERROR(ENOSPC) -> grow the write buffer and retry.
        return ret;
    }

    let bit_count = pbc.put_bits_count();
    if bit_count % 8 != 0 {
        unit.data_bit_padding = (8 - bit_count % 8) as usize;
    } else {
        unit.data_bit_padding = 0;
    }
    pbc.flush_put_bits();

    let data = pbc.finish();
    ctx.write_buffer_size = ctx.write_buffer_size.max(data.len());

    let err = cbs_alloc_unit_data(unit, data.len());
    if err < 0 {
        return err;
    }
    unit.data_mut().copy_from_slice(&data);
    0
}

/// `ff_cbs_write_fragment_data()` (`cbs.c`).
pub fn ff_cbs_write_fragment_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    for i in 0..frag.nb_units.max(0) as usize {
        let unit = &mut frag.units[i];

        if unit.content.is_none() {
            continue;
        }

        unit.data_ref = None;
        unit.data_offset = 0;
        unit.data_size = 0;

        let err = cbs_write_unit_data(ctx, unit);
        if err < 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Failed to write unit {i} (type {}).\n", unit.type_),
            );
            return err;
        }
        // av_assert0(unit->data && unit->data_ref)
        assert!(unit.data_ref.is_some(), "unit data was not written");
    }

    frag.data_ref = None;
    frag.data_offset = 0;
    frag.data_size = 0;

    let err = ctx.codec.unwrap().assemble_fragment(ctx, frag);
    if err < 0 {
        av_log(None, AV_LOG_ERROR, "Failed to assemble fragment.\n");
        return err;
    }
    // av_assert0(frag->data && frag->data_ref)
    assert!(frag.data_ref.is_some(), "fragment data was not assembled");
    0
}

/// `ff_cbs_write_extradata()` (`cbs.c`).
pub fn ff_cbs_write_extradata(
    ctx: &mut CodedBitstreamContext,
    par: &mut AVCodecParameters,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    let err = ff_cbs_write_fragment_data(ctx, frag);
    if err < 0 {
        return err;
    }

    par.extradata.clear();
    if frag.data_size == 0 {
        return 0;
    }

    // AVCodecParameters.extradata keeps only the logical bytes (the C
    // AV_INPUT_BUFFER_PADDING_SIZE zero tail is not represented).
    par.extradata = frag.data().to_vec();
    0
}

/// `ff_cbs_write_packet()` (`cbs.c`).
pub fn ff_cbs_write_packet(
    ctx: &mut CodedBitstreamContext,
    pkt: &mut AVPacket,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    let err = ff_cbs_write_fragment_data(ctx, frag);
    if err < 0 {
        return err;
    }

    // C: buf = av_buffer_ref(frag->data_ref); av_buffer_unref(&pkt->buf);
    // pkt->buf = buf; pkt->data = frag->data; pkt->size = frag->data_size;
    // The local AVPacket derives data/size from buf/offset, so a C-style
    // padded fragment buffer (data_size + AV_INPUT_BUFFER_PADDING_SIZE) must
    // be trimmed to the logical size.
    let Some(buf) = frag.data_ref.as_ref() else {
        return AVERROR_ENOMEM;
    };
    if buf.len() == frag.data_size {
        pkt.buf = Some(buf.clone());
    } else {
        pkt.buf = Some(AVBuffer::from_bytes(frag.data()));
    }
    pkt.offset = 0;
    0
}

// ---------------------------------------------------------------------------
// cbs.c — trace helpers
// ---------------------------------------------------------------------------

/// `ff_cbs_trace_header()` (`cbs.c`).
pub fn ff_cbs_trace_header(ctx: &mut CodedBitstreamContext, name: &str) {
    if !ctx.trace_enable {
        return;
    }
    av_log(None, ctx.trace_level, &format!("{name}\n"));
}

/// `ff_cbs_trace_read_log()` (`cbs.c`).
///
/// Formats one traced syntax element.  `subscripts[0]` is the number of
/// subscript values (C: `subs = subscripts ? subscripts[0] : 0`).
pub fn ff_cbs_trace_read_log(
    ctx: &mut CodedBitstreamContext,
    gbc: &GetBitContext<'_>,
    length: i32,
    str: &str,
    subscripts: Option<&[i32]>,
    value: i64,
) {
    // av_assert0(value >= INT_MIN && value <= UINT32_MAX)
    assert!(
        value >= i64::from(i32::MIN) && value <= i64::from(u32::MAX),
        "trace value out of range"
    );

    let position = gbc.get_bits_count();

    // av_assert0(length < 256)
    assert!(length < 256, "trace length too large");
    let mut bits = String::with_capacity(length.max(0) as usize + 1);
    let mut gbc = gbc.clone_ctx();
    for _ in 0..length.max(0) {
        bits.push(if gbc.get_bits1() != 0 { '1' } else { '0' });
    }

    let subs = subscripts.map_or(0, |s| s[0]);
    let mut name = String::new();
    let mut n = 0;
    let bytes = str.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if n < subs {
                n += 1;
                // snprintf(name + j, ..., "[%d", subscripts[n])
                name.push('[');
                let idx = subscripts
                    .and_then(|s| s.get(n as usize))
                    .copied()
                    .unwrap_or(0);
                name.push_str(&idx.to_string());
                i += 1;
                while i < bytes.len() && bytes[i] != b']' {
                    i += 1;
                }
                // av_assert0(str[i] == ']')
                assert!(
                    i < bytes.len() && bytes[i] == b']',
                    "unterminated subscript"
                );
            } else {
                while i < bytes.len() && bytes[i] != b']' {
                    name.push(bytes[i] as char);
                    i += 1;
                }
                // av_assert0(str[i] == ']')
                assert!(
                    i < bytes.len() && bytes[i] == b']',
                    "unterminated subscript"
                );
            }
        } else {
            name.push(bytes[i] as char);
            i += 1;
        }
    }
    // av_assert0(n == subs)
    assert!(n == subs, "subscript count mismatch");

    let name_len = name.len();
    let bits_len = length.max(0) as usize;
    let pad = if name_len + bits_len > 60 {
        bits_len + 2
    } else {
        61 - name_len
    };

    // av_log(ctx->log_ctx, ctx->trace_level, "%-10d  %s%*s = %"PRId64"\n", ...)
    let msg = format!("{position:<10}  {name}{bits:>pad$} = {value}\n");
    av_log(None, ctx.trace_level, &msg);
}

/// `ff_cbs_trace_write_log()` (`cbs.c`).
///
/// Flushes a copy of the write context, re-reads the written bits and
/// forwards to [`ff_cbs_trace_read_log`].
pub fn ff_cbs_trace_write_log(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    length: i32,
    str: &str,
    subscripts: Option<&[i32]>,
    value: i64,
) {
    // C shallow-copies the PutBitContext and flushes the copy; the Rust
    // writer owns its buffer, so clone it (the flush then writes the
    // pending bytes into the clone).
    let mut flush = pbc.clone();
    if length > 0 {
        flush.flush_put_bits();
    }

    let position = pbc.put_bits_count();
    // av_assert0(position >= length)
    assert!(position >= length, "trace position underflow");

    let mut gbc = GetBitContext::init_get_bits(flush.output());
    gbc.skip_bits_long(position - length);

    ff_cbs_trace_read_log(ctx, &gbc, length, str, subscripts, value);
}

// ---------------------------------------------------------------------------
// cbs_bsf.c — generic CBS bitstream filter
// ---------------------------------------------------------------------------

/// `cbs_bsf_update_side_data()` (`cbs_bsf.c`, static).
fn cbs_bsf_update_side_data(
    bsf: &mut AVBSFContext,
    ctx: &mut CBSBSFContext,
    pkt: &mut AVPacket,
) -> i32 {
    if av_packet_get_side_data(
        pkt,
        rustmpeg_codec_core::avcodec::AV_PKT_DATA_NEW_EXTRADATA as i32,
    )
    .is_none()
    {
        return 0;
    }

    let err = ff_cbs_read_packet_side_data(ctx.input.as_mut().unwrap(), &mut ctx.fragment, pkt);
    if err < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Failed to read extradata from packet side data.\n",
        );
        return err;
    }

    let err = ctx
        .type_
        .as_mut()
        .unwrap()
        .update_fragment(bsf, None, &mut ctx.fragment);
    if err < 0 {
        return err;
    }

    let err = ff_cbs_write_fragment_data(ctx.output.as_mut().unwrap(), &mut ctx.fragment);
    if err < 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Failed to write extradata into packet side data.\n",
        );
        return err;
    }

    let data_size = ctx.fragment.data_size;
    let side_data = av_packet_new_side_data(
        pkt,
        rustmpeg_codec_core::avcodec::AV_PKT_DATA_NEW_EXTRADATA as i32,
        data_size,
    );
    let Some(side_data) = side_data else {
        return AVERROR_ENOMEM;
    };
    side_data.copy_from_slice(ctx.fragment.data());

    ff_cbs_fragment_reset(&mut ctx.fragment);
    0
}

/// `ff_cbs_bsf_generic_filter()` (`cbs_bsf.c`).
///
/// C derives `ctx` from `bsf->priv_data`; Rust passes the private context
/// explicitly because `AVBSFContext::priv_data` is a trait object.
pub fn ff_cbs_bsf_generic_filter(
    bsf: &mut AVBSFContext,
    ctx: &mut CBSBSFContext,
    pkt: &mut AVPacket,
) -> i32 {
    let mut err = ff_bsf_get_packet_ref(bsf, pkt);
    if err < 0 {
        return err;
    }

    err = cbs_bsf_update_side_data(bsf, ctx, pkt);
    if err < 0 {
        // goto fail
    } else {
        err = ff_cbs_read_packet(ctx.input.as_mut().unwrap(), &mut ctx.fragment, pkt);
        if err < 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Failed to read {} from packet.\n",
                    ctx.type_.as_ref().unwrap().fragment_name()
                ),
            );
        } else if ctx.fragment.nb_units == 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "No {} found in packet.\n",
                    ctx.type_.as_ref().unwrap().unit_name()
                ),
            );
            err = rustmpeg_util::error::AVERROR_INVALIDDATA;
        } else {
            err = ctx
                .type_
                .as_mut()
                .unwrap()
                .update_fragment(bsf, Some(pkt), &mut ctx.fragment);
            if err >= 0 {
                err = ff_cbs_write_packet(ctx.output.as_mut().unwrap(), pkt, &mut ctx.fragment);
                if err < 0 {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!(
                            "Failed to write {} into packet.\n",
                            ctx.type_.as_ref().unwrap().fragment_name()
                        ),
                    );
                }
            }
        }
    }

    // fail:
    ff_cbs_fragment_reset(&mut ctx.fragment);
    if err < 0 {
        av_packet_unref(pkt);
    }
    err
}

/// `ff_cbs_bsf_generic_init()` (`cbs_bsf.c`).
///
/// C derives `ctx` from `bsf->priv_data`; Rust passes it explicitly.
///
/// # Errors
///
/// Propagates `ff_cbs_init`, `ff_cbs_read_extradata`, `update_fragment` and
/// `ff_cbs_write_extradata` errors (the fragment is reset on every path).
pub fn ff_cbs_bsf_generic_init(
    bsf: &mut AVBSFContext,
    ctx: &mut CBSBSFContext,
    type_: Box<dyn CbsBsfType>,
) -> i32 {
    ctx.type_ = Some(type_);

    let input = match ff_cbs_init(ctx.type_.as_ref().unwrap().codec_id(), None) {
        Ok(input) => input,
        Err(err) => return err,
    };
    let mut output = match ff_cbs_init(ctx.type_.as_ref().unwrap().codec_id(), None) {
        Ok(output) => output,
        // C returns here without closing `input`; dropping the Box frees it.
        Err(err) => return err,
    };

    output.trace_enable = true;
    output.trace_level = AV_LOG_TRACE;
    output.trace_write_callback = Some(ff_cbs_trace_write_log);

    ctx.input = Some(input);
    ctx.output = Some(output);

    if !bsf.par_in.extradata.is_empty() {
        let type_ = ctx.type_.as_mut().unwrap();
        let CBSBSFContext {
            input,
            output,
            fragment,
            ..
        } = ctx;
        let input = input.as_mut().unwrap();
        let output = output.as_mut().unwrap();

        let mut err = ff_cbs_read_extradata(input, fragment, &bsf.par_in);
        if err < 0 {
            av_log(None, AV_LOG_ERROR, "Failed to read extradata.\n");
        } else {
            err = type_.update_fragment(bsf, None, fragment);
            if err < 0 {
                // goto fail
            } else {
                err = ff_cbs_write_extradata(output, &mut bsf.par_out, fragment);
                if err < 0 {
                    av_log(None, AV_LOG_ERROR, "Failed to write extradata.\n");
                }
            }
        }

        // fail:
        ff_cbs_fragment_reset(fragment);
        return err;
    }

    0
}

/// `ff_cbs_bsf_generic_close()` (`cbs_bsf.c`).
pub fn ff_cbs_bsf_generic_close(ctx: &mut CBSBSFContext) {
    ff_cbs_fragment_free(&mut ctx.fragment);
    ff_cbs_close(&mut ctx.input);
    ff_cbs_close(&mut ctx.output);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_data_view_respects_offset() {
        let buf = AVBuffer::from_bytes(&[1, 2, 3, 4, 5]);
        let unit = CodedBitstreamUnit {
            type_: 7,
            data_ref: Some(buf),
            data_offset: 2,
            data_size: 2,
            data_bit_padding: 0,
            content: None,
            content_ref: None,
        };
        assert_eq!(unit.data(), &[3, 4]);
    }

    #[test]
    fn fragment_reset_keeps_units_allocation() {
        let mut frag = CodedBitstreamFragment::default();
        frag.units.push(CodedBitstreamUnit::default());
        frag.units.push(CodedBitstreamUnit::default());
        frag.nb_units = 2;
        frag.nb_units_allocated = 2;
        frag.data_ref = Some(AVBuffer::from_bytes(&[9]));
        frag.data_size = 1;

        ff_cbs_fragment_reset(&mut frag);
        assert_eq!(frag.nb_units, 0);
        assert_eq!(frag.data_size, 0);
        assert!(frag.data_ref.is_none());
        assert_eq!(frag.nb_units_allocated, 2);
        assert_eq!(frag.units.len(), 2);

        ff_cbs_fragment_free(&mut frag);
        assert_eq!(frag.nb_units_allocated, 0);
        assert!(frag.units.is_empty());
    }

    #[test]
    fn init_unknown_codec_is_einval() {
        let err = ff_cbs_init(0x7fff_ffff, None).unwrap_err();
        assert_eq!(err, AVERROR_EINVAL);
    }

    #[test]
    fn all_codec_ids_terminated_by_none() {
        assert_eq!(FF_CBS_ALL_CODEC_IDS.len(), 11);
        assert_eq!(*FF_CBS_ALL_CODEC_IDS.last().unwrap(), AV_CODEC_ID_NONE);
        assert_eq!(FF_CBS_ALL_CODEC_IDS[2], AV_CODEC_ID_H264);
        assert_eq!(FF_CBS_ALL_CODEC_IDS[9], AV_CODEC_ID_VP9);
    }

    #[test]
    fn bsf_element_values() {
        assert_eq!(BSF_ELEMENT_PASS, 0);
        assert_eq!(BSF_ELEMENT_INSERT, 1);
        assert_eq!(BSF_ELEMENT_REMOVE, 2);
        assert_eq!(BSF_ELEMENT_EXTRACT, 3);
    }

    #[test]
    fn trace_write_log_roundtrip() {
        // Write 3 bits (101) then trace them: the read log must see "101".
        let mut ctx = CodedBitstreamContext {
            log_ctx: None,
            codec: None,
            priv_data: None,
            decompose_unit_types: None,
            nb_decompose_unit_types: 0,
            trace_enable: true,
            trace_level: AV_LOG_TRACE,
            trace_read_callback: None,
            trace_write_callback: None,
            write_buffer: Vec::new(),
            write_buffer_size: 1024 * 1024,
        };
        let mut pbc = PutBitContext::new();
        pbc.put_bits(3, 0b101);
        // Must not panic (the log goes to stderr).
        ff_cbs_trace_write_log(&mut ctx, &mut pbc, 3, "bits", None, 5);
    }
}
