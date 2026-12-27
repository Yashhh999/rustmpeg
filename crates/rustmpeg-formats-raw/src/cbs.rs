//! `libavformat/cbs.c` — the libavformat Coded Bitstream (CBS) framework
//! (FFmpeg release/9.1), ported literally.
//!
//! # What this file is
//!
//! `libavformat/cbs.c` is a two-line wrapper:
//!
//! ```c
//! #include "cbs.h"           /* libavformat/cbs.h */
//! #include "libavcodec/cbs.c"
//! ```
//!
//! `libavformat/cbs.h` configures the included `libavcodec/cbs.c`:
//!
//! * `CBS_PREFIX lavf_cbs` — every `CBS_FUNC(name)` expands to
//!   `ff_lavf_cbs_ ## name`, so the C symbols are `ff_lavf_cbs_init`,
//!   `ff_lavf_cbs_read_packet`, … (the Rust names below keep that prefix).
//! * `CBS_WRITE 0` and `CBS_TRACE 0` — the upstream libavformat build
//!   compiles the read path only and the trace helpers are empty stubs.
//!   This module has no preprocessor, so it ports the *complete*
//!   `libavcodec/cbs.c` (read, write and trace) and documents the lavf
//!   configuration where it differs; the crate's codec modules
//!   (`cbs_av1`, `cbs_apv`) need the write path for muxing anyway.
//! * `CBS_APV CONFIG_CBS_APV_LAVF`, `CBS_AV1 CONFIG_CBS_AV1_LAVF`, all
//!   other `CBS_*` 0 — the C `cbs_type_table[]` holds at most the APV and
//!   AV1 types.  Rust models the table as a process-global registry
//!   ([`ff_lavf_cbs_register_type`]); the codec modules register their
//!   [`CodedBitstreamType`] once and [`ff_lavf_cbs_init`] scans it by
//!   `AVCodecID`, exactly like the C loop over `cbs_type_table[]`.
//!
//! # Ported functions (C name → Rust name, `CBS_FUNC(name)` = `ff_lavf_cbs_name`)
//!
//! * `CBS_FUNC(init)` / `CBS_FUNC(flush)` / `CBS_FUNC(close)`
//! * `CBS_FUNC(fragment_reset)` / `CBS_FUNC(fragment_free)`
//! * `cbs_read_fragment_content` / `cbs_fill_fragment_data` / `cbs_read_data`
//! * `CBS_FUNC(read_extradata)` / `CBS_FUNC(read_extradata_from_codec)` /
//!   `CBS_FUNC(read_packet)` / `CBS_FUNC(read_packet_side_data)` /
//!   `CBS_FUNC(read)`
//! * `cbs_alloc_unit_data` / `cbs_write_unit_data` /
//!   `CBS_FUNC(write_fragment_data)` / `CBS_FUNC(write_extradata)` /
//!   `CBS_FUNC(write_packet)`
//! * `CBS_FUNC(trace_header)` / `CBS_FUNC(trace_read_log)` /
//!   `CBS_FUNC(trace_write_log)`
//! * `cbs_read_unsigned` / `CBS_FUNC(read_unsigned)` /
//!   `CBS_FUNC(read_simple_unsigned)` / `CBS_FUNC(read_signed)`
//! * `CBS_FUNC(write_unsigned)` / `CBS_FUNC(write_simple_unsigned)` /
//!   `CBS_FUNC(write_signed)`
//! * `cbs_insert_unit` / `CBS_FUNC(insert_unit_content)` /
//!   `cbs_insert_unit_data` / `CBS_FUNC(append_unit_data)` /
//!   `CBS_FUNC(delete_unit)`
//! * `cbs_default_free_unit_content` / `cbs_find_unit_type_desc` /
//!   `cbs_alloc_content` / `CBS_FUNC(alloc_unit_content)` /
//!   `cbs_clone_noncomplex_unit_content` / `cbs_clone_unit_content` /
//!   `CBS_FUNC(make_unit_refcounted)` / `CBS_FUNC(make_unit_writable)`
//! * `CBS_FUNC(discard_units)`
//! * `MAX_UINT_BITS` / `MAX_INT_BITS` / `MIN_INT_BITS` (cbs_internal.h)
//!
//! # Rust mapping
//!
//! * C `uint8_t *data` + `size_t data_size` + `AVBufferRef *data_ref` become
//!   `data_ref: Option<AVBuffer>` + `data_offset: usize` + `data_size: usize`:
//!   the unit/fragment data is the `data_size` bytes at `data_offset` inside
//!   `data_ref` (a view).  [`CodedBitstreamFragment::data`] and
//!   [`CodedBitstreamUnit::data`] return the view.  `AVBuffer` is the crate's
//!   `Arc<Vec<u8>>` pool (`rustmpeg_util::frame`), so `ff_lavf_cbs_write_packet`
//!   shares the fragment buffer with the packet zero-copy, exactly like C.
//! * C `void *content` / `void *content_ref` become
//!   `content: Option<CbsContent>` (non-refcounted) and
//!   `content_ref: Option<CbsContentRef>` (refcounted, an
//!   `AVRefStruct<Box<dyn Any + Send + Sync>>`).  At most one is `Some` for
//!   a decomposed unit; [`CodedBitstreamUnit::content_as`] /
//!   [`CodedBitstreamUnit::content_as_mut`] read either.  C's separate
//!   non-owning `content` pointer is not expressible in safe Rust, so the
//!   refcounted case lives only in `content_ref`.
//! * C `void *log_ctx` becomes `Option<&'static str>` (the component name);
//!   `av_log` calls pass `None` as the `AVClass` context (the crate's log
//!   prefix is not modelled), matching `rustmpeg-codecs-video::cbs`.
//! * C `trace_context` is dropped: the trace callbacks receive
//!   `&mut CodedBitstreamContext` directly.  When `trace_enable` is set and
//!   no callback is installed, the built-in [`ff_lavf_cbs_trace_read_log`] /
//!   [`ff_lavf_cbs_trace_write_log`] logging runs (C requires the user to
//!   install `cbs_trace_read_log` / `cbs_trace_write_log` as the callback;
//!   the Rust built-in path is the safe equivalent).
//! * C `PutBitContext` is the growable [`PutBitContext`] of
//!   `rustmpeg-bitstream`; the fixed-buffer `AVERROR(ENOSPC)` retry loop of
//!   `cbs_write_unit_data` is kept for fidelity but only triggers when a
//!   codec's `write_unit` returns `AVERROR(ENOSPC)` itself.
//! * C `void *priv_data` is `Option<Box<dyn Any + Send + Sync>>`; codec
//!   modules cast it with [`CodedBitstreamContext::priv_data_as`] /
//!   [`CodedBitstreamContext::priv_data_as_mut`].
//!
//! # Documented limits (forced by safe Rust / the crate type model)
//!
//! * `AV_INPUT_BUFFER_PADDING_SIZE` zero tails are materialised on the
//!   `cbs_fill_fragment_data` / `cbs_alloc_unit_data` allocations (like C)
//!   but the logical view is always `data_size` bytes; the checked bit
//!   readers zero-fill past the end regardless.
//! * `ff_lavf_cbs_read_packet` shares the packet buffer with the fragment
//!   (zero-copy) when the packet data is a sub-view of `pkt.buf`; the
//!   pointer arithmetic is done with safe `usize` casts.  A `data` slice
//!   that is *not* inside `buf` (a C contract violation) falls back to a
//!   copy.
//! * `ff_lavf_cbs_write_packet` shares `frag.data_ref` with the packet when
//!   the buffer is exactly the logical size; otherwise it copies the logical
//!   bytes (the local `AVPacket` derives `size` from `buf.len() - offset`
//!   and cannot represent `size < buf.len()`).
//! * `ff_lavf_cbs_append_unit_data` takes `data: &[u8]` (a view) rather than
//!   C's owning `uint8_t *data`: when `data_buf` is `Some` and `data` is a
//!   sub-view of it the fragment shares the buffer zero-copy (the C
//!   contract); otherwise the logical bytes are copied into a fresh
//!   `AVBuffer`.  C's ownership transfer of an `av_malloc`'d `data` (the
//!   `data_buf == NULL` case) is therefore a copy in Rust; the caller keeps
//!   ownership of `data`.
//! * The content descriptor's C `type.ref.offsets` machinery (generic
//!   `memcpy` + `AVBufferRef` re-ref at struct offsets) cannot be expressed
//!   without `unsafe`, so each [`CodedBitstreamUnitTypeDescriptor`] carries
//!   a `new_content` constructor and a `clone_content` deep-clone function
//!   supplied by the codec module.  The content type's own `Drop` impl
//!   replaces C's `content_free` / `cbs_default_free_unit_content`.
//! * `av_assert0` aborts are `assert!` (panic) in Rust; the two golomb
//!   writers are not part of this file.
//! * Allocation failure is modelled with the process-wide `av_max_alloc`
//!   limit where the crate does so (`av_refstruct_alloc_ext`); `Vec`
//!   growth otherwise aborts on OOM.
//!
//! # Traps
//!
//! * `cbs_insert_unit` reproduces C's geometric growth exactly:
//!   `nb_units_allocated` goes 0 → 1 → 3 → 7 → 15 … (`2*old + 1`), and the
//!   fresh allocation is `nb_units * 2 + 1` slots (equal at every growth
//!   step).  The Rust `Vec` keeps `len == nb_units`; the allocated count is
//!   tracked separately and observable.
//! * `cbs_read_fragment_content` unrefs `content_ref` *before* `read_unit`
//!   and again on `AVERROR(EAGAIN)`; the C `av_assert0(unit->data &&
//!   unit->data_ref)` is an `assert!`.
//! * `cbs_write_unit_data` computes `data_bit_padding` from
//!   `put_bits_count` *before* `flush_put_bits`, then allocates the unit
//!   buffer of `put_bytes_output` and copies the write buffer in.
//! * `ff_lavf_cbs_make_unit_writable` saves the old `content_ref`, clones,
//!   then unrefs the old one; in Rust overwriting `unit.content_ref` drops
//!   the old `AVRefStruct` (the same single unref).
//! * `ff_lavf_cbs_discard_units` iterates backwards; without
//!   `DISCARD_FLAG_KEEP_NON_VCL` it frees the whole fragment and returns.
//! * `ff_lavf_cbs_trace_read_log`'s `pad` is always positive: the
//!   `name_len + bits_len > 60` branch takes over before `61 - name_len`
//!   could go negative.
//! * `ff_lavf_cbs_trace_write_log` flushes a *clone* of the `PutBitContext`
//!   (C shallow-copies the struct, so flushing the copy writes into the
//!   shared buffer; the Rust writer owns its `Vec`, so the clone is
//!   deep-copied and read back).
//! * `MAX_UINT_BITS(length)` / `MAX_INT_BITS(length)` / `MIN_INT_BITS(length)`
//!   are UB in C for `length` outside 0..=63 / 1..=63; the Rust helpers
//!   saturate instead (documented on each).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::doc_markdown
)]

use std::any::Any;
use std::sync::{Arc, Mutex, OnceLock};

use rustmpeg_bitstream::{GetBitContext, PutBitContext, sign_extend32};
use rustmpeg_codec_core::avcodec::AVCodecContext;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::av_packet_get_side_data;
use rustmpeg_util::codec_par::AV_INPUT_BUFFER_PADDING_SIZE;
use rustmpeg_util::error::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, averror, av_err2str,
};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::log::{AV_LOG_ERROR, AV_LOG_TRACE, AV_LOG_VERBOSE, av_log};
use rustmpeg_util::refstruct::{av_refstruct_alloc_ext, AVRefStruct};
use rustmpeg_util::{AVPacket, AV_PKT_DATA_NEW_EXTRADATA};

/// `AVERROR(ENOMEM)` — POSIX `ENOMEM` is 12.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)` — POSIX `EINVAL` is 22.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOSYS)` — POSIX `ENOSYS` is 38.
pub const AVERROR_ENOSYS: i32 = averror(38);
/// `AVERROR(EAGAIN)` — POSIX `EAGAIN` is 11.
pub const AVERROR_EAGAIN: i32 = averror(11);
/// `AVERROR(ENOSPC)` — POSIX `ENOSPC` is 28.
pub const AVERROR_ENOSPC: i32 = averror(28);

// ---------------------------------------------------------------------------
// cbs.h / cbs_internal.h — types and constants
// ---------------------------------------------------------------------------

/// `CodedBitstreamUnitType` (`uint32_t`).
pub type CodedBitstreamUnitType = u32;

/// `CBS_MAX_LIST_UNIT_TYPES` (cbs_internal.h).
pub const CBS_MAX_LIST_UNIT_TYPES: usize = 3;
/// `CBS_MAX_REF_OFFSETS` (cbs_internal.h).
pub const CBS_MAX_REF_OFFSETS: usize = 2;
/// `CBS_UNIT_TYPE_RANGE` (cbs_internal.h): special `nb_unit_types` value
/// selecting the `range` fields instead of a discrete list.
pub const CBS_UNIT_TYPE_RANGE: i32 = -1;

/// `enum CbsDiscardFlags` (cbs.h).
pub mod discard_flag {
    /// `DISCARD_FLAG_NONE`.
    pub const NONE: i32 = 0;
    /// `DISCARD_FLAG_KEEP_NON_VCL`: keep non-VCL units even if the picture
    /// has been dropped.
    pub const KEEP_NON_VCL: i32 = 0x01;
}

/// `enum CBSContentType` (cbs_internal.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbsContentType {
    /// `CBS_CONTENT_TYPE_INTERNAL_REFS`: content may contain references to
    /// other structures, all managed via buffer reference counting.
    InternalRefs,
    /// `CBS_CONTENT_TYPE_COMPLEX`: content is something more complex; the
    /// descriptor defines special functions to manage it.
    Complex,
}

/// The union `unit_type` of `CodedBitstreamUnitTypeDescriptor` (cbs_internal.h):
/// either a discrete list of up to [`CBS_MAX_LIST_UNIT_TYPES`] types or a
/// inclusive range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbsUnitTypeSpec {
    /// `unit_type.list` (only the first `nb_unit_types` entries are valid).
    List([CodedBitstreamUnitType; CBS_MAX_LIST_UNIT_TYPES]),
    /// `unit_type.range` (used when `nb_unit_types == CBS_UNIT_TYPE_RANGE`).
    Range {
        /// `range.start`.
        start: CodedBitstreamUnitType,
        /// `range.end`.
        end: CodedBitstreamUnitType,
    },
}

/// Content managed by a [`CodedBitstreamUnitTypeDescriptor`]: a type-erased
/// box.  C's `void *content` / `void *content_ref` are merged here (see the
/// module docs); the codec-specific struct is recovered by `downcast`.
pub type CbsContent = Box<dyn Any + Send + Sync>;
/// `void *content_ref`: a reference-counted content box (`AVRefStruct`).
pub type CbsContentRef = AVRefStruct<CbsContent>;

/// `CodedBitstreamUnitTypeDescriptor` (cbs_internal.h).
///
/// The C struct describes one unit type (or range) and how to allocate,
/// free and clone its content.  The C `type.ref.offsets` generic
/// `memcpy` + `AVBufferRef` re-ref machinery is replaced by the
/// `new_content` / `clone_content` function pointers (safe Rust cannot
/// `memcpy` type-erased content); the content type's `Drop` impl replaces
/// `content_free` / `cbs_default_free_unit_content`.
pub struct CodedBitstreamUnitTypeDescriptor {
    /// `nb_unit_types`: number of entries in `unit_type`, or
    /// [`CBS_UNIT_TYPE_RANGE`] to use the range fields.  A zero value
    /// terminates the C array (the Rust slice excludes the sentinel).
    pub nb_unit_types: i32,
    /// `unit_type` union.
    pub unit_type: CbsUnitTypeSpec,
    /// `content_type`.
    pub content_type: CbsContentType,
    /// `content_size` (`sizeof` the content structure; informational — the
    /// Rust constructor allocates the concrete type).
    pub content_size: usize,
    /// `cbs_alloc_content`: construct a zeroed content box.  C uses
    /// `av_refstruct_alloc_ext_c(content_size, 0, …)`; Rust relies on the
    /// content type's `Default` + `Drop`.
    ///
    /// Typical body: `|| -> CbsContent { Box::new(MyContent::default()) }`.
    pub new_content: fn() -> CbsContent,
    /// Deep clone of the content (`cbs_clone_noncomplex_unit_content` for
    /// `InternalRefs`, `content_clone` for `Complex`).  `None` models a
    /// NULL C `content_clone`: `Complex` content then yields
    /// `AVERROR_PATCHWELCOME` from `ff_lavf_cbs_make_unit_refcounted` /
    /// `ff_lavf_cbs_make_unit_writable`; `InternalRefs` content with `None`
    /// is a descriptor bug and yields `AVERROR_ENOSYS`.
    ///
    /// Typical body:
    /// `Some(|src| -> CbsContent { Box::new(src.downcast_ref::<MyContent>().unwrap().clone()) })`.
    pub clone_content: Option<fn(&CbsContent) -> CbsContent>,
}

/// `CodedBitstreamUnit` (cbs.h).
///
/// `data_ref`/`data_offset`/`data_size` model C's `uint8_t *data` +
/// `size_t data_size` + `AVBufferRef *data_ref`: the unit data is the
/// `data_size` bytes at `data_offset` inside `data_ref`.
pub struct CodedBitstreamUnit {
    /// Codec-specific type of this unit (`type`).
    pub type_: CodedBitstreamUnitType,
    /// Reference to the buffer containing the unit data (`data_ref`).
    pub data_ref: Option<AVBuffer>,
    /// Offset of the unit data inside `data_ref` (C: `data - data_ref->data`).
    pub data_offset: usize,
    /// Number of bytes in the bitstream, including padding bits in the last
    /// byte (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Decomposed form (`content`), non-refcounted.  When `content_ref` is
    /// `Some` this is `None` (see the module docs).
    pub content: Option<CbsContent>,
    /// Reference-counted backing of the decomposed form (`content_ref`).
    pub content_ref: Option<CbsContentRef>,
}

impl Default for CodedBitstreamUnit {
    fn default() -> Self {
        Self {
            type_: 0,
            data_ref: None,
            data_offset: 0,
            data_size: 0,
            data_bit_padding: 0,
            content: None,
            content_ref: None,
        }
    }
}

impl std::fmt::Debug for CodedBitstreamUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamUnit")
            .field("type_", &self.type_)
            .field("data_offset", &self.data_offset)
            .field("data_size", &self.data_size)
            .field("data_bit_padding", &self.data_bit_padding)
            .field("has_content", &self.content.is_some())
            .field("has_content_ref", &self.content_ref.is_some())
            .finish()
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

    /// The decomposed content as `T` (either the refcounted or the
    /// non-refcounted form).  C reads `unit->content` and casts.
    #[must_use]
    pub fn content_as<T: Any>(&self) -> Option<&T> {
        if let Some(r) = &self.content_ref {
            r.data().as_ref().downcast_ref::<T>()
        } else {
            self.content.as_ref()?.downcast_ref::<T>()
        }
    }

    /// Mutable decomposed content as `T`.  C writes through `unit->content`.
    #[must_use]
    pub fn content_as_mut<T: Any>(&mut self) -> Option<&mut T> {
        if let Some(r) = &mut self.content_ref {
            r.data_mut().and_then(|b| b.as_mut().downcast_mut::<T>())
        } else {
            self.content.as_mut()?.downcast_mut::<T>()
        }
    }
}

/// `CodedBitstreamFragment` (cbs.h).
pub struct CodedBitstreamFragment {
    /// Reference to the buffer containing the fragment data (`data_ref`).
    pub data_ref: Option<AVBuffer>,
    /// Offset of the fragment data inside `data_ref`.
    pub data_offset: usize,
    /// Number of bytes in the bitstream (`data_size`).
    pub data_size: usize,
    /// Number of bits to ignore in the final byte (`data_bit_padding`).
    pub data_bit_padding: usize,
    /// Number of units in this fragment (`nb_units`).
    pub nb_units: i32,
    /// Number of allocated unit slots (`nb_units_allocated`); always
    /// `>= nb_units`.  Follows C's geometric growth (see the module docs).
    pub nb_units_allocated: i32,
    /// The units array; the first `nb_units` are valid (`units`).  The Rust
    /// `Vec` keeps `len == nb_units`; the C sentinel-free array is mirrored
    /// by the slice length.
    pub units: Vec<CodedBitstreamUnit>,
}

impl Default for CodedBitstreamFragment {
    fn default() -> Self {
        Self {
            data_ref: None,
            data_offset: 0,
            data_size: 0,
            data_bit_padding: 0,
            nb_units: 0,
            nb_units_allocated: 0,
            units: Vec::new(),
        }
    }
}

impl std::fmt::Debug for CodedBitstreamFragment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedBitstreamFragment")
            .field("data_offset", &self.data_offset)
            .field("data_size", &self.data_size)
            .field("data_bit_padding", &self.data_bit_padding)
            .field("nb_units", &self.nb_units)
            .field("nb_units_allocated", &self.nb_units_allocated)
            .finish()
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

/// `CBSTraceReadCallback` (cbs.h).
///
/// C receives the trace context as a `void *`; here the context is passed
/// directly.  The third argument is the element *length* in bits (the C
/// header names it `start_position`, but `cbs.c` passes
/// `end_position - start_position` and `cbs_trace_read_log` uses it as the
/// length).
pub type CbsTraceReadCallback =
    fn(&mut CodedBitstreamContext, &GetBitContext<'_>, i32, &str, Option<&[i32]>, i64);

/// `CBSTraceWriteCallback` (cbs.h).  Same length convention as
/// [`CbsTraceReadCallback`].
pub type CbsTraceWriteCallback =
    fn(&mut CodedBitstreamContext, &mut PutBitContext, i32, &str, Option<&[i32]>, i64);

/// `CodedBitstreamType` (cbs_internal.h) — the codec-specific vtable.
///
/// The C hooks are static function pointers; here they are `&self` methods so
/// the trait is dyn-compatible (the codec object itself carries no state —
/// codec state lives in [`CodedBitstreamContext::priv_data`]).
pub trait CodedBitstreamType: Send + Sync {
    /// `CodedBitstreamType.codec_id`.
    fn codec_id(&self) -> i32;

    /// `priv_data_size` (cbs_internal.h).  0 = no private data.
    fn priv_data_size(&self) -> usize {
        0
    }

    /// `priv_class` (cbs_internal.h).  No release/9.1 CBS type declares
    /// AVOptions, so the Rust port does not model the `AVClass` write /
    /// `av_opt_set_defaults` initialisation; codec state is created by
    /// [`CodedBitstreamType::new_priv_data`] instead.
    fn priv_class(&self) -> Option<&'static rustmpeg_util::opt::AVClass> {
        None
    }

    /// `unit_types` (cbs_internal.h): the descriptor table, terminated in C
    /// by a zero `nb_unit_types` entry.  The Rust slice *excludes* the
    /// sentinel; `None` models the C NULL pointer.
    fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
        None
    }

    /// Split `frag->data` into coded bitstream units, creating `frag->units`.
    /// `header` is set when the fragment came from a header block (e.g. an
    /// AVCC header in H.264).
    fn split_fragment(
        &self,
        ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
        header: bool,
    ) -> i32;

    /// Read `unit->data` and decompose it into `unit->content`.
    fn read_unit(&self, ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32;

    /// Write the bitstream of `unit->content` into `pbc`.  Returning
    /// `AVERROR(ENOSPC)` makes `cbs_write_unit_data` grow the write buffer
    /// and retry (the Rust writer is growable, so this only triggers when
    /// the codec returns it explicitly).
    fn write_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &mut CodedBitstreamUnit,
        pbc: &mut PutBitContext,
    ) -> i32;

    /// `discarded_unit` (cbs_internal.h): return 1 when the unit should be
    /// dropped according to `skip` (an `AV_DISCARD_*` value), 0 otherwise.
    /// The C NULL function pointer is modelled by the default (never drop).
    fn discarded_unit(
        &self,
        ctx: &mut CodedBitstreamContext,
        unit: &CodedBitstreamUnit,
        skip: i32,
    ) -> i32 {
        let _ = (ctx, unit, skip);
        0
    }

    /// Read the data from all of `frag->units` and assemble it into a
    /// bitstream for the whole fragment.
    fn assemble_fragment(
        &self,
        ctx: &mut CodedBitstreamContext,
        frag: &mut CodedBitstreamFragment,
    ) -> i32;

    /// Reset the codec internal state (`flush`).
    fn flush(&self, _ctx: &mut CodedBitstreamContext) {}

    /// Free the codec internal state (`close`).
    fn close(&self, _ctx: &mut CodedBitstreamContext) {}

    /// Allocate the codec private data (`CodedBitstreamType.priv_data_size`).
    /// C zero-allocates `priv_data_size` bytes in `ff_cbs_init`; Rust calls
    /// this constructor instead.
    fn new_priv_data(&self) -> Option<Box<dyn Any + Send + Sync>> {
        None
    }
}

/// `CodedBitstreamContext` (cbs.h).
pub struct CodedBitstreamContext {
    /// Logging context passed to all `av_log()` calls (C: `void *log_ctx`).
    pub log_ctx: Option<&'static str>,
    /// Internal codec-specific hooks (`codec`).
    pub codec: Option<&'static dyn CodedBitstreamType>,
    /// Internal codec-specific data (`priv_data`).
    pub priv_data: Option<Box<dyn Any + Send + Sync>>,
    /// Unit types which should be decomposed when reading (`None` = all).
    pub decompose_unit_types: Option<Vec<CodedBitstreamUnitType>>,
    /// Enable trace output during read/write operations.
    pub trace_enable: bool,
    /// Log level for default trace output (`trace_level`).
    pub trace_level: i32,
    /// Callback for read tracing (`trace_read_callback`).
    pub trace_read_callback: Option<CbsTraceReadCallback>,
    /// Callback for write tracing (`trace_write_callback`).
    pub trace_write_callback: Option<CbsTraceWriteCallback>,
    /// Write buffer (C: intermediate buffer when writing units).  The
    /// growable Rust `PutBitContext` replaces the C `av_reallocp` buffer;
    /// this field is kept for fidelity and is not read.
    pub write_buffer: Vec<u8>,
    /// Size of the write buffer (`write_buffer_size`); the C allocation
    /// policy (1 MB initial, doubling on `ENOSPC`, capped at `INT_MAX / 8`)
    /// is tracked here.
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
            .finish()
    }
}

impl CodedBitstreamContext {
    /// `av_log(ctx->log_ctx, level, msg)` with the crate's log model.
    fn log(&self, level: i32, msg: &str) {
        av_log(None, level, msg);
        let _ = self.log_ctx;
    }

    /// `CBS_TRACE_READ_END`: dispatch one traced read element.
    fn trace_read(
        &mut self,
        start: &GetBitContext<'_>,
        length: i32,
        name: &str,
        subscripts: Option<&[i32]>,
        value: i64,
    ) {
        let cb = self.trace_read_callback;
        if let Some(cb) = cb {
            cb(self, start, length, name, subscripts, value);
        } else {
            ff_lavf_cbs_trace_read_log(self, start, length, name, subscripts, value);
        }
    }

    /// `CBS_TRACE_WRITE_END`: dispatch one traced write element.
    fn trace_write(
        &mut self,
        pbc: &mut PutBitContext,
        length: i32,
        name: &str,
        subscripts: Option<&[i32]>,
        value: i64,
    ) {
        let cb = self.trace_write_callback;
        if let Some(cb) = cb {
            cb(self, pbc, length, name, subscripts, value);
        } else {
            ff_lavf_cbs_trace_write_log(self, pbc, length, name, subscripts, value);
        }
    }

    /// The private data as `T` (codec modules cast `ctx->priv_data`).
    #[must_use]
    pub fn priv_data_as<T: Any>(&self) -> Option<&T> {
        self.priv_data.as_ref()?.downcast_ref::<T>()
    }

    /// Mutable private data as `T`.
    #[must_use]
    pub fn priv_data_as_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.priv_data.as_mut()?.downcast_mut::<T>()
    }
}

// ---------------------------------------------------------------------------
// cbs.c — the type table / context lifecycle
// ---------------------------------------------------------------------------

/// `cbs_type_table[]` (cbs.c): the compile-time table of enabled CBS types.
/// Rust models it as a process-global registry; codec modules register their
/// [`CodedBitstreamType`] once with [`ff_lavf_cbs_register_type`].  The scan
/// order is irrelevant because `codec_id` values are unique (as in C).
static CBS_TYPE_TABLE: OnceLock<Mutex<Vec<&'static dyn CodedBitstreamType>>> = OnceLock::new();

/// Register a [`CodedBitstreamType`] in the global table (`cbs_type_table[]`
/// in C, built from the `CONFIG_CBS_*` codec modules; the libavformat build
/// enables only `CBS_APV_LAVF` and `CBS_AV1_LAVF`).  Idempotent in practice:
/// registering the same type twice is harmless (the lookup takes the first
/// match).
pub fn ff_lavf_cbs_register_type(type_: &'static dyn CodedBitstreamType) {
    let table = CBS_TYPE_TABLE.get_or_init(|| Mutex::new(Vec::new()));
    table
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(type_);
}

/// `CBS_FUNC(init)` (cbs.c): find the codec type by `codec_id` and allocate
/// a zeroed context.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when no codec type is registered for `codec_id`;
/// `AVERROR(ENOMEM)` when the private-data allocation fails.
pub fn ff_lavf_cbs_init(
    codec_id: i32,
    log_ctx: Option<&'static str>,
) -> Result<Box<CodedBitstreamContext>, i32> {
    let table = CBS_TYPE_TABLE.get_or_init(|| Mutex::new(Vec::new()));
    let type_ = {
        let guard = table.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().copied().find(|t| t.codec_id() == codec_id)
    };
    let Some(type_) = type_ else {
        return Err(AVERROR_EINVAL);
    };

    // C: ctx = av_mallocz(sizeof(*ctx)); ctx->log_ctx = log_ctx;
    // ctx->codec = type; (must be before any error)
    let priv_data = if type_.priv_data_size() != 0 {
        // C: av_mallocz(priv_data_size); if (priv_class) { *(AVClass**)priv_data
        // = priv_class; av_opt_set_defaults(priv_data); }
        Some(type_.new_priv_data().ok_or(AVERROR_ENOMEM)?)
    } else {
        None
    };

    Ok(Box::new(CodedBitstreamContext {
        log_ctx,
        codec: Some(type_),
        priv_data,
        decompose_unit_types: None,
        trace_enable: false,
        trace_level: AV_LOG_TRACE,
        trace_read_callback: None,
        trace_write_callback: None,
        write_buffer: Vec::new(),
        write_buffer_size: 0,
    }))
}

/// `CBS_FUNC(flush)` (cbs.c).
pub fn ff_lavf_cbs_flush(ctx: &mut CodedBitstreamContext) {
    if let Some(codec) = ctx.codec {
        codec.flush(ctx);
    }
}

/// `CBS_FUNC(close)` (cbs.c).
pub fn ff_lavf_cbs_close(ctx: &mut Option<Box<CodedBitstreamContext>>) {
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

/// `cbs_unit_uninit()` (cbs.c).
fn cbs_unit_uninit(unit: &mut CodedBitstreamUnit) {
    // av_refstruct_unref(&unit->content_ref); unit->content = NULL;
    unit.content_ref = None;
    unit.content = None;
    // av_buffer_unref(&unit->data_ref);
    unit.data_ref = None;
    unit.data_offset = 0;
    unit.data_size = 0;
    unit.data_bit_padding = 0;
}

/// `CBS_FUNC(fragment_reset)` (cbs.c): free the units and the fragment data
/// buffer but keep the units array (C: `frag->units` is not freed).
pub fn ff_lavf_cbs_fragment_reset(frag: &mut CodedBitstreamFragment) {
    for unit in frag.units.iter_mut().take(frag.nb_units.max(0) as usize) {
        cbs_unit_uninit(unit);
    }
    frag.nb_units = 0;
    frag.data_ref = None;
    frag.data_offset = 0;
    frag.data_size = 0;
    frag.data_bit_padding = 0;
}

/// `CBS_FUNC(fragment_free)` (cbs.c): free the units array in addition to
/// [`ff_lavf_cbs_fragment_reset`].
pub fn ff_lavf_cbs_fragment_free(frag: &mut CodedBitstreamFragment) {
    ff_lavf_cbs_fragment_reset(frag);
    frag.units.clear();
    frag.nb_units_allocated = 0;
}

// ---------------------------------------------------------------------------
// cbs.c — reading
// ---------------------------------------------------------------------------

/// `cbs_read_fragment_content()` (cbs.c).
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

        // av_refstruct_unref(&unit->content_ref); unit->content = NULL;
        unit.content_ref = None;
        unit.content = None;

        // av_assert0(unit->data && unit->data_ref)
        assert!(unit.data_ref.is_some(), "unit data is not set");

        let err = ctx.codec.unwrap().read_unit(ctx, unit);
        if err == AVERROR_ENOSYS {
            ctx.log(
                AV_LOG_VERBOSE,
                &format!(
                    "Decomposition unimplemented for unit {i} (type {}).\n",
                    unit.type_
                ),
            );
        } else if err == AVERROR_EAGAIN {
            ctx.log(
                AV_LOG_VERBOSE,
                &format!(
                    "Skipping decomposition of unit {i} (type {}).\n",
                    unit.type_
                ),
            );
            unit.content_ref = None;
            unit.content = None;
        } else if err < 0 {
            ctx.log(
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

/// `cbs_fill_fragment_data()` (cbs.c).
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

/// `cbs_read_data()` (cbs.c).
///
/// When `buf` is `Some` and `data` is a sub-view of it (the C contract), the
/// fragment shares the buffer zero-copy; otherwise the data is copied.
fn cbs_read_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBuffer>,
    data: &[u8],
    header: bool,
) -> i32 {
    if let Some(buf) = buf {
        // Safe pointer arithmetic: raw-pointer-to-usize casts are safe; the
        // C contract promises data points into buf.
        let base = buf.as_slice().as_ptr() as usize;
        let ptr = data.as_ptr() as usize;
        let off = ptr.wrapping_sub(base);
        if off <= buf.len() && data.len() <= buf.len() - off {
            frag.data_ref = Some(buf.clone());
            frag.data_offset = off;
            frag.data_size = data.len();
        } else {
            let err = cbs_fill_fragment_data(frag, data);
            if err < 0 {
                return err;
            }
        }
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

/// `CBS_FUNC(read_extradata)` (cbs.c).
pub fn ff_lavf_cbs_read_extradata(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    par: &AVCodecParameters,
) -> i32 {
    cbs_read_data(ctx, frag, None, &par.extradata, true)
}

/// `CBS_FUNC(read_extradata_from_codec)` (cbs.c).
///
/// The local `AVCodecContext` keeps `extradata`/`extradata_size`; this port
/// reads the logical `extradata` bytes (the C zero-padded tail is not
/// represented).
pub fn ff_lavf_cbs_read_extradata_from_codec(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    avctx: &AVCodecContext,
) -> i32 {
    cbs_read_data(ctx, frag, None, &avctx.extradata, true)
}

/// `CBS_FUNC(read_packet)` (cbs.c).
pub fn ff_lavf_cbs_read_packet(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    pkt: &AVPacket,
) -> i32 {
    cbs_read_data(ctx, frag, pkt.buf.as_ref(), pkt.data(), false)
}

/// `CBS_FUNC(read_packet_side_data)` (cbs.c).
pub fn ff_lavf_cbs_read_packet_side_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    pkt: &AVPacket,
) -> i32 {
    let side_data = av_packet_get_side_data(pkt, AV_PKT_DATA_NEW_EXTRADATA).unwrap_or(&[]);
    cbs_read_data(ctx, frag, None, side_data, true)
}

/// `CBS_FUNC(read)` (cbs.c).
pub fn ff_lavf_cbs_read(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    buf: Option<&AVBuffer>,
    data: &[u8],
) -> i32 {
    cbs_read_data(ctx, frag, buf, data, false)
}

// ---------------------------------------------------------------------------
// cbs.c — writing
// ---------------------------------------------------------------------------

/// `cbs_alloc_unit_data()` (cbs.c): allocate a new internal data buffer of
/// the given size in the unit (with input padding).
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

/// `cbs_write_unit_data()` (cbs.c).
///
/// C uses a fixed 1 MB write buffer (`av_reallocp`) and doubles it on
/// `AVERROR(ENOSPC)`; the Rust [`PutBitContext`] grows, so the retry loop
/// only triggers when a codec's `write_unit` returns `AVERROR(ENOSPC)`
/// itself.  `write_buffer_size` tracks the C allocation policy.
fn cbs_write_unit_data(ctx: &mut CodedBitstreamContext, unit: &mut CodedBitstreamUnit) -> i32 {
    if ctx.write_buffer_size == 0 {
        // Initial write buffer size is 1 MB.
        ctx.write_buffer_size = 1024 * 1024;
    }

    loop {
        let mut pbc = PutBitContext::with_capacity(ctx.write_buffer_size);

        let ret = ctx.codec.unwrap().write_unit(ctx, unit, &mut pbc);
        if ret < 0 {
            if ret == AVERROR_ENOSPC {
                // Overflow: grow the write buffer and try again.
                if ctx.write_buffer_size == i32::MAX as usize / 8 {
                    return AVERROR_ENOMEM;
                }
                ctx.write_buffer_size =
                    (2 * ctx.write_buffer_size).min(i32::MAX as usize / 8);
                continue;
            }
            // Write failed for some other reason.
            return ret;
        }

        // Overflow but we didn't notice (C av_assert0).  The growable writer
        // can exceed the C buffer size without error; the invariant is kept
        // as a debug check only.
        debug_assert!(pbc.put_bits_count() <= 8 * ctx.write_buffer_size as i32);

        if pbc.put_bits_count() % 8 != 0 {
            unit.data_bit_padding = (8 - pbc.put_bits_count() % 8) as usize;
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
        return 0;
    }
}

/// `CBS_FUNC(write_fragment_data)` (cbs.c).
///
/// # Errors
///
/// The codec's `write_unit` / `assemble_fragment` error, or
/// `AVERROR(ENOMEM)` on allocation failure.
pub fn ff_lavf_cbs_write_fragment_data(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    for i in 0..frag.nb_units.max(0) as usize {
        let unit = &mut frag.units[i];

        if unit.content.is_none() && unit.content_ref.is_none() {
            continue;
        }

        unit.data_ref = None;
        unit.data_offset = 0;
        unit.data_size = 0;

        let err = cbs_write_unit_data(ctx, unit);
        if err < 0 {
            ctx.log(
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
        ctx.log(AV_LOG_ERROR, "Failed to assemble fragment.\n");
        return err;
    }
    // av_assert0(frag->data && frag->data_ref)
    assert!(frag.data_ref.is_some(), "fragment data was not assembled");
    0
}

/// `CBS_FUNC(write_extradata)` (cbs.c).
///
/// # Errors
///
/// The codec's `write_unit` / `assemble_fragment` error, or
/// `AVERROR(ENOMEM)` on allocation failure.
pub fn ff_lavf_cbs_write_extradata(
    ctx: &mut CodedBitstreamContext,
    par: &mut AVCodecParameters,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    let err = ff_lavf_cbs_write_fragment_data(ctx, frag);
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

/// `CBS_FUNC(write_packet)` (cbs.c).
///
/// On success the packet's `buf` is replaced (a clone of the fragment
/// buffer, zero-copy when the buffer is exactly the logical size) and
/// `offset` is reset; the other packet fields are untouched, exactly like C.
///
/// # Errors
///
/// The codec's `write_unit` / `assemble_fragment` error, or
/// `AVERROR(ENOMEM)` when the fragment has no data buffer.
pub fn ff_lavf_cbs_write_packet(
    ctx: &mut CodedBitstreamContext,
    pkt: &mut AVPacket,
    frag: &mut CodedBitstreamFragment,
) -> i32 {
    let err = ff_lavf_cbs_write_fragment_data(ctx, frag);
    if err < 0 {
        return err;
    }

    // C: buf = av_buffer_ref(frag->data_ref); av_buffer_unref(&pkt->buf);
    // pkt->buf = buf; pkt->data = frag->data; pkt->size = frag->data_size;
    // The local AVPacket derives data/size from buf/offset, so a buffer
    // larger than the logical data cannot be shared (size would include the
    // tail); copy the logical bytes in that case.
    let data = frag.data();
    let share = frag.data_offset == 0
        && frag
            .data_ref
            .as_ref()
            .is_some_and(|b| b.len() == data.len());
    if share {
        pkt.buf = frag.data_ref.clone();
    } else {
        pkt.buf = Some(AVBuffer::from_bytes(data));
    }
    pkt.offset = 0;
    0
}

// ---------------------------------------------------------------------------
// cbs.c — trace helpers
// ---------------------------------------------------------------------------

/// `CBS_FUNC(trace_header)` (cbs.c).
pub fn ff_lavf_cbs_trace_header(ctx: &mut CodedBitstreamContext, name: &str) {
    if !ctx.trace_enable {
        return;
    }
    ctx.log(ctx.trace_level, &format!("{name}\n"));
}

/// `CBS_FUNC(trace_read_log)` (cbs.c): format one traced syntax element.
///
/// `subscripts[0]` is the number of subscript values (C:
/// `subs = subscripts ? subscripts[0] : 0`); the remaining entries fill the
/// `[...]` placeholders of `str` in order.
pub fn ff_lavf_cbs_trace_read_log(
    ctx: &mut CodedBitstreamContext,
    gbc: &GetBitContext<'_>,
    length: i32,
    str: &str,
    subscripts: Option<&[i32]>,
    value: i64,
) {
    // av_assert0(value >= INT_MIN && value <= UINT32_MAX)
    assert!(
        value >= i32::MIN as i64 && value <= u32::MAX as i64,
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
                assert!(i < bytes.len() && bytes[i] == b']', "unterminated subscript");
            } else {
                while i < bytes.len() && bytes[i] != b']' {
                    name.push(bytes[i] as char);
                    i += 1;
                }
                // av_assert0(str[i] == ']')
                assert!(i < bytes.len() && bytes[i] == b']', "unterminated subscript");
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
    let msg = format!("{position:<10}  {name}{bits:>width$} = {value}\n", width = pad);
    ctx.log(ctx.trace_level, &msg);
}

/// `CBS_FUNC(trace_write_log)` (cbs.c).
///
/// Flushes a *clone* of the write context (C shallow-copies the struct, so
/// flushing the copy writes into the shared buffer; the Rust writer owns its
/// `Vec`, so the clone is deep-copied and read back), re-reads the written
/// bits and forwards to [`ff_lavf_cbs_trace_read_log`].
pub fn ff_lavf_cbs_trace_write_log(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    length: i32,
    str: &str,
    subscripts: Option<&[i32]>,
    value: i64,
) {
    let mut flush = pbc.clone();
    if length > 0 {
        flush.flush_put_bits();
    }

    let position = pbc.put_bits_count();
    // av_assert0(position >= length)
    assert!(position >= length, "trace position underflow");

    let mut gbc = GetBitContext::init_get_bits(flush.output());
    gbc.skip_bits_long(position - length);

    ff_lavf_cbs_trace_read_log(ctx, &gbc, length, str, subscripts, value);
}

// ---------------------------------------------------------------------------
// cbs.c — bit-level read/write helpers
// ---------------------------------------------------------------------------

/// `MAX_UINT_BITS(length)` (cbs_internal.h): `((uint64_t)1 << length) - 1`.
/// Lengths outside 0..=63 are UB in C; this port returns 0 / `u64::MAX`.
#[inline]
pub fn max_uint_bits(length: i32) -> u64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        u64::MAX
    } else {
        (1u64 << length) - 1
    }
}

/// `MAX_INT_BITS(length)` (cbs_internal.h): `((int64_t)1 << (length-1)) - 1`.
/// Lengths outside 1..=63 are UB in C; this port returns 0 / `i64::MAX`.
#[inline]
pub fn max_int_bits(length: i32) -> i64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        i64::MAX
    } else {
        (1i64 << (length - 1)) - 1
    }
}

/// `MIN_INT_BITS(length)` (cbs_internal.h): `-((int64_t)1 << (length-1))`.
/// Lengths outside 1..=63 are UB in C; this port returns 0 / `i64::MIN`.
#[inline]
pub fn min_int_bits(length: i32) -> i64 {
    if length <= 0 {
        0
    } else if length >= 64 {
        i64::MIN
    } else {
        -(1i64 << (length - 1))
    }
}

/// `av_zero_extend(a, p)` (libavutil/common.h): `a & ((1U << p) - 1)`.
/// C aborts for `p > 31` (assert build) / is UB otherwise; this port masks
/// correctly for `p == 32` too.
#[inline]
fn zero_extend(value: i32, width: i32) -> u32 {
    let v = value as u32;
    if width >= 32 {
        v
    } else {
        v & ((1u32 << width) - 1)
    }
}

/// `cbs_read_unsigned()` (cbs.c, static core of `CBS_FUNC(read_unsigned)`).
fn cbs_read_unsigned(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    // CBS_TRACE_READ_START()
    let trace_start = if ctx.trace_enable { Some(*gbc) } else { None };

    // av_assert0(width > 0 && width <= 32)
    assert!((1..=32).contains(&width), "read_unsigned width out of range");

    if gbc.bits_left() < width {
        ctx.log(
            AV_LOG_ERROR,
            &format!("Invalid value at {name}: bitstream ended.\n"),
        );
        return AVERROR_INVALIDDATA;
    }

    let value = gbc.get_bits_long(width);

    // CBS_TRACE_READ_END()
    if let Some(start) = trace_start {
        let length = gbc.get_bits_count() - start.get_bits_count();
        ctx.trace_read(&start, length, name, subscripts, i64::from(value));
    }

    if value < range_min || value > range_max {
        ctx.log(
            AV_LOG_ERROR,
            &format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}].\n"
            ),
        );
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `CBS_FUNC(read_unsigned)` (cbs.c).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when the bitstream ends before `width` bits or the
/// value is outside `[range_min, range_max]`.
pub fn ff_lavf_cbs_read_unsigned(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    cbs_read_unsigned(
        ctx, gbc, width, name, subscripts, write_to, range_min, range_max,
    )
}

/// `CBS_FUNC(read_simple_unsigned)` (cbs.c): unrestricted range.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when the bitstream ends before `width` bits.
pub fn ff_lavf_cbs_read_simple_unsigned(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    write_to: &mut u32,
) -> i32 {
    cbs_read_unsigned(ctx, gbc, width, name, None, write_to, 0, u32::MAX)
}

/// `CBS_FUNC(read_signed)` (cbs.c).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when the bitstream ends before `width` bits or the
/// value is outside `[range_min, range_max]`.
pub fn ff_lavf_cbs_read_signed(
    ctx: &mut CodedBitstreamContext,
    gbc: &mut GetBitContext<'_>,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    write_to: &mut i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    // CBS_TRACE_READ_START()
    let trace_start = if ctx.trace_enable { Some(*gbc) } else { None };

    // av_assert0(width > 0 && width <= 32)
    assert!((1..=32).contains(&width), "read_signed width out of range");

    if gbc.bits_left() < width {
        ctx.log(
            AV_LOG_ERROR,
            &format!("Invalid value at {name}: bitstream ended.\n"),
        );
        return AVERROR_INVALIDDATA;
    }

    // value = get_sbits_long(gbc, width) = sign_extend(get_bits_long(...), width)
    let value = sign_extend32(gbc.get_bits_long(width), width);

    // CBS_TRACE_READ_END()
    if let Some(start) = trace_start {
        let length = gbc.get_bits_count() - start.get_bits_count();
        ctx.trace_read(&start, length, name, subscripts, i64::from(value));
    }

    if value < range_min || value > range_max {
        ctx.log(
            AV_LOG_ERROR,
            &format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}].\n"
            ),
        );
        return AVERROR_INVALIDDATA;
    }

    *write_to = value;
    0
}

/// `CBS_FUNC(write_unsigned)` (cbs.c).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when `value` is outside `[range_min, range_max]`;
/// `AVERROR(ENOSPC)` when the codec's `write_unit` reports buffer overflow
/// (unreachable with the growable writer unless returned explicitly).
pub fn ff_lavf_cbs_write_unsigned(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    value: u32,
    range_min: u32,
    range_max: u32,
) -> i32 {
    // CBS_TRACE_WRITE_START()
    let trace_start = if ctx.trace_enable {
        Some(pbc.put_bits_count())
    } else {
        None
    };

    // av_assert0(width > 0 && width <= 32)
    assert!((1..=32).contains(&width), "write_unsigned width out of range");

    if value < range_min || value > range_max {
        ctx.log(
            AV_LOG_ERROR,
            &format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}].\n"
            ),
        );
        return AVERROR_INVALIDDATA;
    }

    // C: if (put_bits_left(pbc) < width) return AVERROR(ENOSPC);
    // The Rust PutBitContext is growable and can never be exhausted (house
    // convention, see rustmpeg-bsf::h264_cbs and cbs_bsf).

    pbc.put_bits63(width, u64::from(value));

    // CBS_TRACE_WRITE_END()
    if let Some(start) = trace_start {
        let length = pbc.put_bits_count() - start;
        ctx.trace_write(pbc, length, name, subscripts, i64::from(value));
    }

    0
}

/// `CBS_FUNC(write_simple_unsigned)` (cbs.c): range `[0, MAX_UINT_BITS(width)]`.
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when `value` exceeds `MAX_UINT_BITS(width)`.
pub fn ff_lavf_cbs_write_simple_unsigned(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    value: u32,
) -> i32 {
    ff_lavf_cbs_write_unsigned(
        ctx,
        pbc,
        width,
        name,
        None,
        value,
        0,
        max_uint_bits(width) as u32,
    )
}

/// `CBS_FUNC(write_signed)` (cbs.c).
///
/// # Errors
///
/// `AVERROR_INVALIDDATA` when `value` is outside `[range_min, range_max]`.
pub fn ff_lavf_cbs_write_signed(
    ctx: &mut CodedBitstreamContext,
    pbc: &mut PutBitContext,
    width: i32,
    name: &str,
    subscripts: Option<&[i32]>,
    value: i32,
    range_min: i32,
    range_max: i32,
) -> i32 {
    // CBS_TRACE_WRITE_START()
    let trace_start = if ctx.trace_enable {
        Some(pbc.put_bits_count())
    } else {
        None
    };

    // av_assert0(width > 0 && width <= 32)
    assert!((1..=32).contains(&width), "write_signed width out of range");

    if value < range_min || value > range_max {
        ctx.log(
            AV_LOG_ERROR,
            &format!(
                "{name} out of range: {value}, but must be in [{range_min},{range_max}].\n"
            ),
        );
        return AVERROR_INVALIDDATA;
    }

    // C: if (put_bits_left(pbc) < width) return AVERROR(ENOSPC);
    // (growable writer: unreachable, see ff_lavf_cbs_write_unsigned)

    pbc.put_bits63(width, u64::from(zero_extend(value, width)));

    // CBS_TRACE_WRITE_END()
    if let Some(start) = trace_start {
        let length = pbc.put_bits_count() - start;
        ctx.trace_write(pbc, length, name, subscripts, i64::from(value));
    }

    0
}

// ---------------------------------------------------------------------------
// cbs.c — unit management
// ---------------------------------------------------------------------------

/// `cbs_insert_unit()` (cbs.c, static): make room for a zeroed unit at
/// `position`, reproducing C's geometric growth (`nb_units_allocated` goes
/// 0 → 1 → 3 → 7 → 15 …).
fn cbs_insert_unit(frag: &mut CodedBitstreamFragment, position: i32) -> i32 {
    // av_assert0(position >= 0 && position <= frag->nb_units) is checked by
    // the callers (cbs_insert_unit_data / ff_lavf_cbs_insert_unit_content).

    if frag.nb_units < frag.nb_units_allocated {
        // Reuse an allocated slot: memmove the tail right by one.
        if position < frag.nb_units {
            frag.units.insert(position as usize, CodedBitstreamUnit::default());
        } else {
            frag.units.push(CodedBitstreamUnit::default());
        }
    } else {
        // C: units = av_malloc_array(frag->nb_units*2 + 1, sizeof(*units));
        //    frag->nb_units_allocated = 2*frag->nb_units_allocated + 1;
        let new_alloc = 2 * frag.nb_units_allocated + 1;
        let mut units = Vec::new();
        if units.try_reserve_exact(new_alloc as usize).is_err() {
            return AVERROR_ENOMEM;
        }
        let mut old = std::mem::take(&mut frag.units);
        let tail = old.split_off(position as usize);
        units.extend(old);
        units.push(CodedBitstreamUnit::default());
        units.extend(tail);
        frag.nb_units_allocated = new_alloc;
        frag.units = units;
    }

    // memset(units + position, 0, sizeof(*units)) is the default unit above.
    frag.nb_units += 1;
    0
}

/// `CBS_FUNC(insert_unit_content)` (cbs.c).
///
/// Inserts a unit with decomposed content at `position` (`-1` = append).
/// C takes a separate `content` pointer and optional `content_ref`; Rust
/// takes the content box and an optional refcounted handle.  When
/// `content_ref` is `Some`, C bumps the user's reference (the caller keeps
/// ownership); Rust clones the `AVRefStruct` (refcount bump).  When it is
/// `None`, the content is stored non-refcounted in `unit.content` and the
/// unit owns the box (C: the caller keeps ownership — see the module docs).
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when the units array cannot grow.
pub fn ff_lavf_cbs_insert_unit_content(
    frag: &mut CodedBitstreamFragment,
    position: i32,
    type_: CodedBitstreamUnitType,
    content: CbsContent,
    content_ref: Option<CbsContentRef>,
) -> i32 {
    let position = if position == -1 {
        frag.nb_units
    } else {
        position
    };
    // av_assert0(position >= 0 && position <= frag->nb_units)
    assert!(
        position >= 0 && position <= frag.nb_units,
        "insert position out of range"
    );

    let err = cbs_insert_unit(frag, position);
    if err < 0 {
        return err;
    }

    let unit = &mut frag.units[position as usize];
    unit.type_ = type_;
    if let Some(content_ref) = content_ref {
        // Create our own reference out of the user-supplied one.
        unit.content_ref = Some(content_ref.clone());
        unit.content = None;
        // C sets unit->content = content (the same pointer the ref backs);
        // the Rust box is redundant in this path and dropped.
        drop(content);
    } else {
        unit.content = Some(content);
        unit.content_ref = None;
    }

    0
}

/// `cbs_insert_unit_data()` (cbs.c, static).
///
/// `data` is a view (C: `uint8_t *data` + `data_size`).  When `data_buf` is
/// `Some` and `data` is a sub-view of it, the fragment shares the buffer
/// zero-copy (the C contract); otherwise the logical `data_size` bytes are
/// copied into a fresh `AVBuffer` (C's `av_buffer_create(data, …)` ownership
/// transfer becomes a copy in safe Rust; the caller keeps `data`).
fn cbs_insert_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: CodedBitstreamUnitType,
    data: &[u8],
    data_size: usize,
    data_buf: Option<&AVBuffer>,
    position: i32,
) -> i32 {
    // av_assert0(position >= 0 && position <= frag->nb_units)
    assert!(
        position >= 0 && position <= frag.nb_units,
        "insert position out of range"
    );
    assert!(data_size <= data.len(), "data_size beyond the data view");

    // C: data_ref = data_buf ? av_buffer_ref(data_buf)
    //                        : av_buffer_create(data, data_size, NULL, NULL, 0);
    // Rust: data_buf Some -> share the backing when `data` is a sub-view of
    //       it (pointer arithmetic on the two slices); else copy.
    //       data_buf None -> copy the logical bytes into a fresh buffer.
    let (data_ref, data_offset) = match data_buf {
        Some(buf) => {
            let base = buf.as_slice().as_ptr() as usize;
            let ptr = data.as_ptr() as usize;
            let off = ptr.wrapping_sub(base);
            if off <= buf.len() && data_size <= buf.len() - off {
                (Some(buf.clone()), off)
            } else {
                let mut copy = vec![0u8; data_size + AV_INPUT_BUFFER_PADDING_SIZE];
                copy[..data_size].copy_from_slice(&data[..data_size]);
                (Some(AVBuffer::from_arc(Arc::new(copy))), 0)
            }
        }
        None => {
            let mut copy = vec![0u8; data_size + AV_INPUT_BUFFER_PADDING_SIZE];
            copy[..data_size].copy_from_slice(&data[..data_size]);
            (Some(AVBuffer::from_arc(Arc::new(copy))), 0)
        }
    };

    let err = cbs_insert_unit(frag, position);
    if err < 0 {
        // C: av_buffer_unref(&data_ref); (the create path frees data)
        return err;
    }

    let unit = &mut frag.units[position as usize];
    unit.type_ = type_;
    unit.data_ref = data_ref;
    unit.data_offset = data_offset;
    unit.data_size = data_size;

    0
}

/// `CBS_FUNC(append_unit_data)` (cbs.c).
///
/// Appends a unit with raw bitstream data.  C takes ownership of `data` when
/// `data_buf` is NULL; this port always copies the logical `data_size` bytes
/// and the caller keeps ownership of `data` (see [`cbs_insert_unit_data`]).
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when the units array cannot grow.
pub fn ff_lavf_cbs_append_unit_data(
    frag: &mut CodedBitstreamFragment,
    type_: CodedBitstreamUnitType,
    data: &[u8],
    data_size: usize,
    data_buf: Option<&AVBuffer>,
) -> i32 {
    cbs_insert_unit_data(frag, type_, data, data_size, data_buf, frag.nb_units)
}

/// `CBS_FUNC(delete_unit)` (cbs.c).
///
/// # Panics
///
/// When `position` is outside `0..frag.nb_units` (C `av_assert0`).
pub fn ff_lavf_cbs_delete_unit(frag: &mut CodedBitstreamFragment, position: i32) {
    // av_assert0(0 <= position && position < frag->nb_units
    //            && "Unit to be deleted not in fragment.")
    assert!(
        position >= 0 && position < frag.nb_units,
        "Unit to be deleted not in fragment."
    );

    cbs_unit_uninit(&mut frag.units[position as usize]);

    frag.nb_units -= 1;

    if frag.nb_units > 0 {
        // memmove(units + position, units + position + 1,
        //         (nb_units - position) * sizeof(*units))
        frag.units.remove(position as usize);
    } else {
        // C leaves the zeroed slot allocated; the Rust Vec keeps len ==
        // nb_units, so drop it.
        frag.units.clear();
    }
}

// ---------------------------------------------------------------------------
// cbs.c — content management
// ---------------------------------------------------------------------------

/// `cbs_default_free_unit_content()` (cbs.c, static).
///
/// C unrefs the `AVBufferRef`s embedded at the descriptor's `ref.offsets`.
/// In Rust the content type's own `Drop` impl performs that cleanup, so the
/// refstruct is allocated without a free callback (see
/// [`CodedBitstreamUnitTypeDescriptor`]).
#[allow(dead_code)]
fn cbs_default_free_unit_content() {
    // No-op: see the function docs.
}

/// `cbs_find_unit_type_desc()` (cbs.c, static).
fn cbs_find_unit_type_desc(
    ctx: &CodedBitstreamContext,
    unit: &CodedBitstreamUnit,
) -> Option<&'static CodedBitstreamUnitTypeDescriptor> {
    let types = ctx.codec?.unit_types()?;
    for desc in types {
        // C: if (desc->nb_unit_types == 0) break;  (end-of-list sentinel;
        // the Rust slice excludes it, kept here for fidelity)
        if desc.nb_unit_types == 0 {
            break;
        }
        if desc.nb_unit_types == CBS_UNIT_TYPE_RANGE {
            if let CbsUnitTypeSpec::Range { start, end } = desc.unit_type {
                if unit.type_ >= start && unit.type_ <= end {
                    return Some(desc);
                }
            }
        } else if let CbsUnitTypeSpec::List(list) = desc.unit_type {
            for j in 0..desc.nb_unit_types as usize {
                if list[j] == unit.type_ {
                    return Some(desc);
                }
            }
        }
    }
    None
}

/// `cbs_alloc_content()` (cbs.c, static): allocate a zeroed content box.
fn cbs_alloc_content(desc: &CodedBitstreamUnitTypeDescriptor) -> Option<CbsContentRef> {
    let content = (desc.new_content)();
    // C: av_refstruct_alloc_ext_c(desc->content_size, 0, {.c = desc}, free_cb).
    // Rust: the content type's Drop replaces the free callback.
    av_refstruct_alloc_ext(content, 0, None, None)
}

/// `CBS_FUNC(alloc_unit_content)` (cbs.c).
///
/// # Errors
///
/// `AVERROR(ENOSYS)` when the unit type has no descriptor;
/// `AVERROR(ENOMEM)` on allocation failure.
pub fn ff_lavf_cbs_alloc_unit_content(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> i32 {
    // av_assert0(!unit->content && !unit->content_ref)
    assert!(
        unit.content.is_none() && unit.content_ref.is_none(),
        "unit content already set"
    );

    let Some(desc) = cbs_find_unit_type_desc(ctx, unit) else {
        return AVERROR_ENOSYS;
    };

    let Some(content_ref) = cbs_alloc_content(desc) else {
        return AVERROR_ENOMEM;
    };
    unit.content_ref = Some(content_ref);
    unit.content = None;

    0
}

/// `cbs_clone_noncomplex_unit_content()` (cbs.c, static).
///
/// C `memcpy`s the content and re-refs its internal `AVBufferRef`s at the
/// descriptor offsets; safe Rust cannot `memcpy` type-erased content, so the
/// descriptor's `clone_content` function performs the deep clone.
fn cbs_clone_noncomplex_unit_content(
    src: &CbsContent,
    desc: &CodedBitstreamUnitTypeDescriptor,
) -> Option<CbsContent> {
    let clone = desc.clone_content?;
    Some(clone(src))
}

/// `cbs_clone_unit_content()` (cbs.c, static).
///
/// On success `unit.content_ref` is updated with the new content; the unit
/// is untouched on failure.  The old `content_ref` is dropped (C overwrites
/// it without freeing; the callers unref the saved old reference).
fn cbs_clone_unit_content(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> i32 {
    let Some(desc) = cbs_find_unit_type_desc(ctx, unit) else {
        return AVERROR_ENOSYS;
    };

    let new_content = {
        // av_assert0(unit->content)
        let src: &CbsContent = if let Some(r) = &unit.content_ref {
            r.data()
        } else {
            match &unit.content {
                Some(c) => c,
                None => panic!("unit content is not set"),
            }
        };

        match desc.content_type {
            CbsContentType::InternalRefs => {
                match cbs_clone_noncomplex_unit_content(src, desc) {
                    Some(c) => c,
                    None => return AVERROR_ENOSYS,
                }
            }
            CbsContentType::Complex => {
                // C: if (!desc->type.complex.content_clone) return
                //    AVERROR_PATCHWELCOME;
                match desc.clone_content {
                    Some(clone) => clone(src),
                    None => return AVERROR_PATCHWELCOME,
                }
            }
        }
    };

    // C: unit->content_ref = new_content; unit->content = new_content;
    // (the old content_ref is simply overwritten; the caller unrefs the
    // saved old reference — dropping it here is the same single unref)
    let Some(new_ref) = av_refstruct_alloc_ext(new_content, 0, None, None) else {
        return AVERROR_ENOMEM;
    };
    unit.content_ref = Some(new_ref);
    unit.content = None;
    0
}

/// `CBS_FUNC(make_unit_refcounted)` (cbs.c).
///
/// # Errors
///
/// `AVERROR(ENOSYS)` / `AVERROR_PATCHWELCOME` / `AVERROR(ENOMEM)` as per
/// `cbs_clone_unit_content`.
pub fn ff_lavf_cbs_make_unit_refcounted(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> i32 {
    // av_assert0(unit->content)
    assert!(
        unit.content.is_some() || unit.content_ref.is_some(),
        "unit content is not set"
    );
    if unit.content_ref.is_some() {
        return 0;
    }
    cbs_clone_unit_content(ctx, unit)
}

/// `CBS_FUNC(make_unit_writable)` (cbs.c).
///
/// # Errors
///
/// `AVERROR(ENOSYS)` / `AVERROR_PATCHWELCOME` / `AVERROR(ENOMEM)` as per
/// `cbs_clone_unit_content`.
pub fn ff_lavf_cbs_make_unit_writable(
    ctx: &mut CodedBitstreamContext,
    unit: &mut CodedBitstreamUnit,
) -> i32 {
    // av_assert0(unit->content)
    assert!(
        unit.content.is_some() || unit.content_ref.is_some(),
        "unit content is not set"
    );
    // C: void *ref = unit->content_ref;
    //    if (ref && av_refstruct_exclusive(ref)) return 0;
    if let Some(r) = &unit.content_ref {
        if r.exclusive() {
            return 0;
        }
    }
    // C: err = cbs_clone_unit_content(ctx, unit); if (err < 0) return err;
    //    av_refstruct_unref(&ref);
    // Rust: cbs_clone_unit_content overwrites unit.content_ref, dropping the
    // old AVRefStruct (the same single unref of the saved reference).
    cbs_clone_unit_content(ctx, unit)
}

/// `CBS_FUNC(discard_units)` (cbs.c).
pub fn ff_lavf_cbs_discard_units(
    ctx: &mut CodedBitstreamContext,
    frag: &mut CodedBitstreamFragment,
    skip: i32,
    flags: i32,
) {
    // C: if (!ctx->codec->discarded_unit) return;  -- the trait default
    // (never discard) models the NULL function pointer.
    let Some(codec) = ctx.codec else {
        return;
    };

    for i in (0..frag.nb_units.max(0)).rev() {
        if codec.discarded_unit(ctx, &frag.units[i as usize], skip) != 0 {
            // discard all units
            if flags & discard_flag::KEEP_NON_VCL == 0 {
                ff_lavf_cbs_fragment_free(frag);
                return;
            }

            ff_lavf_cbs_delete_unit(frag, i);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_bitstream::golomb::{
        get_se_golomb, get_ue_golomb, put_se_golomb, put_ue_golomb,
    };
    use rustmpeg_util::log::av_log_set_callback;

    /// Serializes the trace tests: `av_log_set_callback` is process-global,
    /// so concurrent trace tests would swap each other's capture callback.
    static TRACE_LOCK: Mutex<()> = Mutex::new(());

    // -- a mock codec type exercising the generic framework --

    const MOCK_CODEC_ID: i32 = 0x1234;
    const MOCK_CODEC_ID2: i32 = 0x1235;

    /// `[derive(Default)]` content for the mock codec.
    #[derive(Debug, Clone, Default, PartialEq)]
    struct MockContent {
        payload: Vec<u8>,
        marker: u32,
    }

    /// Framing: each unit is `[type: u8][len: u16 BE][payload: len bytes]`.
    fn mock_frame(units: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (t, p) in units {
            out.push(*t);
            let n = p.len() as u16;
            out.extend_from_slice(&n.to_be_bytes());
            out.extend_from_slice(p);
        }
        out
    }

    struct MockType;

    impl CodedBitstreamType for MockType {
        fn codec_id(&self) -> i32 {
            MOCK_CODEC_ID
        }

        fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
            static TYPES: OnceLock<Vec<CodedBitstreamUnitTypeDescriptor>> = OnceLock::new();
            Some(
                TYPES
                    .get_or_init(|| {
                        vec![CodedBitstreamUnitTypeDescriptor {
                            nb_unit_types: CBS_UNIT_TYPE_RANGE,
                            unit_type: CbsUnitTypeSpec::Range { start: 0, end: 255 },
                            content_type: CbsContentType::InternalRefs,
                            content_size: core::mem::size_of::<MockContent>(),
                            new_content: || -> CbsContent {
                                Box::new(MockContent::default())
                            },
                            clone_content: Some(|src| -> CbsContent {
                                Box::new(
                                    src.downcast_ref::<MockContent>()
                                        .expect("MockContent")
                                        .clone(),
                                )
                            }),
                        }]
                    })
                    .as_slice(),
            )
        }

        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            let data = frag.data().to_vec();
            let mut i = 0;
            while i + 3 <= data.len() {
                let type_ = data[i] as u32;
                let len = u16::from_be_bytes([data[i + 1], data[i + 2]]) as usize;
                if i + 3 + len > data.len() {
                    return AVERROR_INVALIDDATA;
                }
                let payload = data[i + 3..i + 3 + len].to_vec();
                let err = ff_lavf_cbs_append_unit_data(frag, type_, &payload, len, None);
                if err < 0 {
                    return err;
                }
                i += 3 + len;
            }
            0
        }

        fn read_unit(
            &self,
            ctx: &mut CodedBitstreamContext,
            unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            let err = ff_lavf_cbs_alloc_unit_content(ctx, unit);
            if err < 0 {
                return err;
            }
            let payload = unit.data().to_vec();
            let marker = unit.type_ as u32;
            let c = unit.content_as_mut::<MockContent>().expect("content");
            c.payload = payload;
            c.marker = marker;
            0
        }

        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            unit: &mut CodedBitstreamUnit,
            pbc: &mut PutBitContext,
        ) -> i32 {
            let c = unit.content_as::<MockContent>().expect("content");
            pbc.put_bytes(&c.payload);
            0
        }

        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            let out = {
                let mut out = Vec::new();
                for u in frag.units.iter().take(frag.nb_units.max(0) as usize) {
                    let d = u.data();
                    out.push(u.type_ as u8);
                    out.extend_from_slice(&(d.len() as u16).to_be_bytes());
                    out.extend_from_slice(d);
                }
                out
            };
            let len = out.len();
            frag.data_ref = Some(AVBuffer::from_arc(Arc::new(out)));
            frag.data_offset = 0;
            frag.data_size = len;
            0
        }
    }

    /// A second mock whose write_unit reports ENOSPC on the first call.
    struct EnospcType;

    impl CodedBitstreamType for EnospcType {
        fn codec_id(&self) -> i32 {
            MOCK_CODEC_ID2
        }

        fn split_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
            _header: bool,
        ) -> i32 {
            0
        }

        fn read_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
        ) -> i32 {
            0
        }

        fn write_unit(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _unit: &mut CodedBitstreamUnit,
            _pbc: &mut PutBitContext,
        ) -> i32 {
            // Always ENOSPC: the retry loop must cap at INT_MAX/8 and give up.
            AVERROR_ENOSPC
        }

        fn assemble_fragment(
            &self,
            _ctx: &mut CodedBitstreamContext,
            _frag: &mut CodedBitstreamFragment,
        ) -> i32 {
            0
        }
    }

    fn register_mocks() {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| {
            static MOCK: MockType = MockType;
            static ENOSPC: EnospcType = EnospcType;
            ff_lavf_cbs_register_type(&MOCK);
            ff_lavf_cbs_register_type(&ENOSPC);
        });
    }

    fn mock_ctx() -> Box<CodedBitstreamContext> {
        register_mocks();
        ff_lavf_cbs_init(MOCK_CODEC_ID, Some("mock")).expect("init")
    }

    // -- lifecycle --

    #[test]
    fn init_unknown_codec_is_einval() {
        register_mocks();
        assert_eq!(
            ff_lavf_cbs_init(0xDEAD_BEEF_u32 as i32, None).unwrap_err(),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn init_flush_close_roundtrip() {
        register_mocks();
        let mut ctx = ff_lavf_cbs_init(MOCK_CODEC_ID, Some("x")).expect("init");
        assert_eq!(ctx.trace_level, AV_LOG_TRACE);
        assert!(!ctx.trace_enable);
        ff_lavf_cbs_flush(&mut ctx);
        let mut slot = Some(ctx);
        ff_lavf_cbs_close(&mut slot);
        assert!(slot.is_none());
        // double close is a no-op
        ff_lavf_cbs_close(&mut slot);
    }

    // -- fragment / unit management --

    #[test]
    fn insert_unit_geometric_growth() {
        let mut frag = CodedBitstreamFragment::default();
        let mut expect_alloc = 0;
        for i in 0..20 {
            let err = ff_lavf_cbs_append_unit_data(&mut frag, i as u32, &[i as u8], 1, None);
            assert_eq!(err, 0);
            if i == 0 || i == 1 || i == 3 || i == 7 || i == 15 {
                expect_alloc = 2 * expect_alloc + 1;
            }
            assert_eq!(frag.nb_units, i + 1);
            assert_eq!(frag.nb_units_allocated, expect_alloc);
            assert_eq!(frag.units.len(), frag.nb_units as usize);
        }
        assert_eq!(expect_alloc, 31);
    }

    #[test]
    fn insert_delete_append_positions() {
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 1, &[0xAA], 1, None), 0);
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 2, &[0xBB], 1, None), 0);
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 3, &[0xCC], 1, None), 0);
        assert_eq!(frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(), [1, 2, 3]);

        // insert in the middle
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 9, &[0x99], 1, None), 0);
        let u = frag.units.remove(3);
        frag.nb_units -= 1;
        let err = ff_lavf_cbs_insert_unit_content(
            &mut frag,
            1,
            7,
            Box::new(MockContent::default()),
            None,
        );
        assert_eq!(err, 0);
        drop(u);
        assert_eq!(frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(), [1, 7, 2, 3]);

        // delete
        ff_lavf_cbs_delete_unit(&mut frag, 1);
        assert_eq!(frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(frag.nb_units, 3);

        // delete down to empty
        ff_lavf_cbs_delete_unit(&mut frag, 0);
        ff_lavf_cbs_delete_unit(&mut frag, 0);
        ff_lavf_cbs_delete_unit(&mut frag, 0);
        assert_eq!(frag.nb_units, 0);
        assert!(frag.units.is_empty());
    }

    #[test]
    fn fragment_reset_keeps_array_free_clears() {
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 1, &[0xAA], 1, None), 0);
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 2, &[0xBB], 1, None), 0);
        ff_lavf_cbs_fragment_reset(&mut frag);
        assert_eq!(frag.nb_units, 0);
        assert_eq!(frag.units.len(), 2); // array kept
        assert!(frag.data_ref.is_none());
        ff_lavf_cbs_fragment_free(&mut frag);
        assert!(frag.units.is_empty());
        assert_eq!(frag.nb_units_allocated, 0);
    }

    #[test]
    fn append_unit_data_ownership_and_views() {
        let mut frag = CodedBitstreamFragment::default();
        let data = [0x01, 0x02, 0x03];
        assert_eq!(ff_lavf_cbs_append_unit_data(&mut frag, 5, &data, 3, None), 0);
        let u = &frag.units[0];
        assert_eq!(u.data(), &[0x01, 0x02, 0x03]);
        assert_eq!(u.data_size, 3);
        assert_eq!(u.data_ref.as_ref().unwrap().ref_count(), 1);
        // data view is a sub-view: offset 1, size 2 (zero-copy share)
        let mut frag2 = CodedBitstreamFragment::default();
        let backing = AVBuffer::from_bytes(&[0xAA, 0xBB, 0xCC, 0xDD]);
        let view = &backing.as_slice()[1..3];
        assert_eq!(
            ff_lavf_cbs_append_unit_data(&mut frag2, 6, view, 2, Some(&backing)),
            0
        );
        let u2 = &frag2.units[0];
        assert_eq!(u2.data_offset, 1);
        assert_eq!(u2.data(), &[0xBB, 0xCC]);
        assert_eq!(u2.data_ref.as_ref().unwrap().ref_count(), 2);
        // a data slice that is NOT inside data_buf falls back to a copy
        let mut frag3 = CodedBitstreamFragment::default();
        let other = [0x11, 0x22];
        assert_eq!(
            ff_lavf_cbs_append_unit_data(&mut frag3, 7, &other, 2, Some(&backing)),
            0
        );
        assert_eq!(frag3.units[0].data_offset, 0);
        assert_eq!(frag3.units[0].data(), &[0x11, 0x22]);
    }

    // -- read path --

    #[test]
    fn read_roundtrip_framed() {
        let units = [(1u8, &[0xDE, 0xAD][..]), (2, &[0xBE, 0xEF, 0x00]), (3, &[])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut frag = CodedBitstreamFragment::default();
        let err = ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame);
        assert_eq!(err, 0);
        assert_eq!(frag.nb_units, 3);
        assert_eq!(frag.data(), frame.as_slice());
        for (i, (t, p)) in units.iter().enumerate() {
            let u = &frag.units[i];
            assert_eq!(u.type_, *t as u32);
            assert_eq!(u.data(), *p);
            let c = u.content_as::<MockContent>().expect("content");
            assert_eq!(c.payload, *p);
            assert_eq!(c.marker, *t as u32);
        }
    }

    #[test]
    fn read_packet_shares_buffer() {
        let units = [(1u8, &[0x11, 0x22][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let pkt = AVPacket::new(&frame);
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read_packet(&mut ctx, &mut frag, &pkt), 0);
        // zero-copy: the fragment shares the packet buffer
        assert_eq!(
            frag.data_ref.as_ref().unwrap().as_slice().as_ptr(),
            pkt.buf.as_ref().unwrap().as_slice().as_ptr()
        );
        assert_eq!(frag.data_offset, 0);
        assert_eq!(frag.data(), frame.as_slice());
    }

    #[test]
    fn read_extradata_and_side_data() {
        let units = [(7u8, &[0x67, 0x64][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();

        let mut par = AVCodecParameters::new(0, 0);
        par.extradata = frame.clone();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read_extradata(&mut ctx, &mut frag, &par), 0);
        assert_eq!(frag.nb_units, 1);
        assert_eq!(frag.units[0].type_, 7);

        let mut pkt = AVPacket::new(&[]);
        pkt.side_data.push((AV_PKT_DATA_NEW_EXTRADATA, frame.clone()));
        let mut frag2 = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read_packet_side_data(&mut ctx, &mut frag2, &pkt), 0);
        assert_eq!(frag2.nb_units, 1);
        assert_eq!(frag2.units[0].data(), &[0x67, 0x64]);
    }

    #[test]
    fn read_extradata_from_codec() {
        let units = [(7u8, &[0x67, 0x64][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut avctx = rustmpeg_codec_core::avcodec::avcodec_alloc_context3(None);
        avctx.extradata = frame.clone();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(
            ff_lavf_cbs_read_extradata_from_codec(&mut ctx, &mut frag, &avctx),
            0
        );
        assert_eq!(frag.nb_units, 1);
        assert_eq!(frag.units[0].data(), &[0x67, 0x64]);
    }

    #[test]
    fn decompose_unit_types_filter() {
        let units = [(1u8, &[0xAA][..]), (2, &[0xBB][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        ctx.decompose_unit_types = Some(vec![2]);
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
        assert_eq!(frag.nb_units, 2);
        assert!(frag.units[0].content_as::<MockContent>().is_none());
        assert!(frag.units[1].content_as::<MockContent>().is_some());
    }

    #[test]
    fn read_unit_enosys_and_eagain() {
        // A codec whose read_unit returns ENOSYS / EAGAIN: the fragment
        // content stays empty but the read succeeds.
        struct SkipType;
        impl CodedBitstreamType for SkipType {
            fn codec_id(&self) -> i32 {
                0x2222
            }
            fn split_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                frag: &mut CodedBitstreamFragment,
                _header: bool,
            ) -> i32 {
                ff_lavf_cbs_append_unit_data(frag, 1, &[0xAA], 1, None)
            }
            fn read_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
            ) -> i32 {
                AVERROR_ENOSYS
            }
            fn write_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
                _pbc: &mut PutBitContext,
            ) -> i32 {
                0
            }
            fn assemble_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                frag: &mut CodedBitstreamFragment,
            ) -> i32 {
                frag.data_ref = Some(AVBuffer::from_bytes(&[0xAA]));
                frag.data_offset = 0;
                frag.data_size = 1;
                0
            }
        }
        static SKIP: SkipType = SkipType;
        register_mocks();
        ff_lavf_cbs_register_type(&SKIP);
        let mut ctx = ff_lavf_cbs_init(0x2222, None).expect("init");
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &[0xAA]), 0);
        assert_eq!(frag.nb_units, 1);
        assert!(frag.units[0].content_as::<MockContent>().is_none());
    }

    // -- write path --

    #[test]
    fn write_roundtrip_framed() {
        let units = [(1u8, &[0xDE, 0xAD][..]), (2, &[0xBE, 0xEF, 0x00]), (3, &[])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame), 0);

        // modify a content field
        {
            let c = frag.units[0].content_as_mut::<MockContent>().unwrap();
            c.payload = vec![0x11, 0x22];
        }
        // make_unit_writable on an exclusive ref is a no-op
        assert_eq!(ff_lavf_cbs_make_unit_writable(&mut ctx, &mut frag.units[0]), 0);

        assert_eq!(ff_lavf_cbs_write_fragment_data(&mut ctx, &mut frag), 0);
        let mut expect = Vec::new();
        expect.push(1u8);
        expect.extend_from_slice(&2u16.to_be_bytes());
        expect.extend_from_slice(&[0x11, 0x22]);
        expect.push(2);
        expect.extend_from_slice(&3u16.to_be_bytes());
        expect.extend_from_slice(&[0xBE, 0xEF, 0x00]);
        expect.push(3);
        expect.extend_from_slice(&0u16.to_be_bytes());
        assert_eq!(frag.data(), expect.as_slice());
    }

    #[test]
    fn write_packet_shares_buffer() {
        let units = [(1u8, &[0xDE, 0xAD][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
        assert_eq!(ff_lavf_cbs_write_fragment_data(&mut ctx, &mut frag), 0);

        let mut pkt = AVPacket::new(&[]);
        pkt.pts = 42;
        assert_eq!(ff_lavf_cbs_write_packet(&mut ctx, &mut pkt, &mut frag), 0);
        assert_eq!(pkt.data(), frag.data());
        assert_eq!(pkt.pts, 42); // other fields untouched
        assert_eq!(
            pkt.buf.as_ref().unwrap().as_slice().as_ptr(),
            frag.data_ref.as_ref().unwrap().as_slice().as_ptr()
        );
    }

    #[test]
    fn write_extradata() {
        let units = [(1u8, &[0xDE][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
        let mut par = AVCodecParameters::new(0, 0);
        par.extradata = vec![0xFF];
        assert_eq!(ff_lavf_cbs_write_extradata(&mut ctx, &mut par, &mut frag), 0);
        assert_eq!(par.extradata, frame);
    }

    #[test]
    fn write_enospc_retry_caps() {
        register_mocks();
        let mut ctx = ff_lavf_cbs_init(MOCK_CODEC_ID2, None).expect("init");
        let mut frag = CodedBitstreamFragment::default();
        // one unit with content so write_unit is called
        frag.units.push(CodedBitstreamUnit {
            type_: 1,
            content: Some(Box::new(MockContent::default())),
            ..Default::default()
        });
        frag.nb_units = 1;
        let err = ff_lavf_cbs_write_fragment_data(&mut ctx, &mut frag);
        assert_eq!(err, AVERROR_ENOMEM);
        assert_eq!(ctx.write_buffer_size, i32::MAX as usize / 8);
    }

    // -- content management --

    #[test]
    fn content_alloc_clone_writable() {
        let units = [(1u8, &[0xAA][..])];
        let frame = mock_frame(&units);
        let mut ctx = mock_ctx();
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &frame), 0);
        let unit = &mut frag.units[0];
        assert!(unit.content_ref.is_some());
        assert!(unit.content.is_none());

        // exclusive -> writable is a no-op (same content pointer)
        let before = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
        assert_eq!(ff_lavf_cbs_make_unit_writable(&mut ctx, unit), 0);
        let after = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
        assert_eq!(before, after);

        // make a second reference -> writable must clone
        let shared = unit.content_ref.as_ref().unwrap().clone();
        assert_eq!(ff_lavf_cbs_make_unit_writable(&mut ctx, unit), 0);
        let after2 = unit.content_ref.as_ref().unwrap().data().as_ref() as *const _;
        assert_ne!(before, after2);
        drop(shared);

        // make_unit_refcounted on a refcounted unit is a no-op
        assert_eq!(ff_lavf_cbs_make_unit_refcounted(&mut ctx, unit), 0);

        // non-refcounted content -> make_unit_refcounted clones it
        let mut unit2 = CodedBitstreamUnit::default();
        unit2.type_ = 1;
        unit2.content = Some(Box::new(MockContent {
            payload: vec![0xBB],
            marker: 7,
        }));
        assert_eq!(ff_lavf_cbs_make_unit_refcounted(&mut ctx, &mut unit2), 0);
        assert!(unit2.content.is_none());
        let c = unit2.content_as::<MockContent>().unwrap();
        assert_eq!(c.payload, &[0xBB]);
        assert_eq!(c.marker, 7);
    }

    #[test]
    fn content_alloc_unknown_type_is_enosys() {
        struct NoTypes;
        impl CodedBitstreamType for NoTypes {
            fn codec_id(&self) -> i32 {
                0x3333
            }
            fn split_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _frag: &mut CodedBitstreamFragment,
                _header: bool,
            ) -> i32 {
                0
            }
            fn read_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
            ) -> i32 {
                0
            }
            fn write_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
                _pbc: &mut PutBitContext,
            ) -> i32 {
                0
            }
            fn assemble_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _frag: &mut CodedBitstreamFragment,
            ) -> i32 {
                0
            }
        }
        static NOTYPES: NoTypes = NoTypes;
        register_mocks();
        ff_lavf_cbs_register_type(&NOTYPES);
        let mut ctx = ff_lavf_cbs_init(0x3333, None).expect("init");
        let mut unit = CodedBitstreamUnit::default();
        unit.type_ = 1;
        assert_eq!(ff_lavf_cbs_alloc_unit_content(&mut ctx, &mut unit), AVERROR_ENOSYS);
    }

    #[test]
    fn complex_content_without_clone_is_patchwelcome() {
        // A descriptor with Complex content and no clone_content.
        struct ComplexType;
        impl CodedBitstreamType for ComplexType {
            fn codec_id(&self) -> i32 {
                0x4444
            }
            fn unit_types(&self) -> Option<&'static [CodedBitstreamUnitTypeDescriptor]> {
                static TYPES: OnceLock<Vec<CodedBitstreamUnitTypeDescriptor>> = OnceLock::new();
                Some(
                    TYPES
                        .get_or_init(|| {
                            vec![CodedBitstreamUnitTypeDescriptor {
                                nb_unit_types: 1,
                                unit_type: CbsUnitTypeSpec::List([1, 0, 0]),
                                content_type: CbsContentType::Complex,
                                content_size: 4,
                                new_content: || -> CbsContent { Box::new(0u32) },
                                clone_content: None,
                            }]
                        })
                        .as_slice(),
                )
            }
            fn split_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _frag: &mut CodedBitstreamFragment,
                _header: bool,
            ) -> i32 {
                0
            }
            fn read_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
            ) -> i32 {
                0
            }
            fn write_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
                _pbc: &mut PutBitContext,
            ) -> i32 {
                0
            }
            fn assemble_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _frag: &mut CodedBitstreamFragment,
            ) -> i32 {
                0
            }
        }
        static COMPLEX: ComplexType = ComplexType;
        register_mocks();
        ff_lavf_cbs_register_type(&COMPLEX);
        let mut ctx = ff_lavf_cbs_init(0x4444, None).expect("init");
        // Non-refcounted content: make_unit_refcounted must clone it, and
        // the Complex descriptor without a clone hook yields PATCHWELCOME.
        let mut unit = CodedBitstreamUnit::default();
        unit.type_ = 1;
        unit.content = Some(Box::new(0u32));
        assert_eq!(
            ff_lavf_cbs_make_unit_refcounted(&mut ctx, &mut unit),
            AVERROR_PATCHWELCOME
        );
    }

    // -- discard --

    #[test]
    fn discard_units() {
        struct DiscardType;
        impl CodedBitstreamType for DiscardType {
            fn codec_id(&self) -> i32 {
                0x5555
            }
            fn split_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                frag: &mut CodedBitstreamFragment,
                _header: bool,
            ) -> i32 {
                for t in [1u32, 2, 3, 4] {
                    assert_eq!(ff_lavf_cbs_append_unit_data(frag, t, &[t as u8], 1, None), 0);
                }
                0
            }
            fn read_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
            ) -> i32 {
                0
            }
            fn write_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _unit: &mut CodedBitstreamUnit,
                _pbc: &mut PutBitContext,
            ) -> i32 {
                0
            }
            fn assemble_fragment(
                &self,
                _ctx: &mut CodedBitstreamContext,
                _frag: &mut CodedBitstreamFragment,
            ) -> i32 {
                0
            }
            fn discarded_unit(
                &self,
                _ctx: &mut CodedBitstreamContext,
                unit: &CodedBitstreamUnit,
                _skip: i32,
            ) -> i32 {
                i32::from(unit.type_ % 2 == 0)
            }
        }
        static DISC: DiscardType = DiscardType;
        register_mocks();
        ff_lavf_cbs_register_type(&DISC);
        let mut ctx = ff_lavf_cbs_init(0x5555, None).expect("init");

        // keep non-VCL: drop even types individually
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &[]), 0);
        ff_lavf_cbs_discard_units(&mut ctx, &mut frag, 0, discard_flag::KEEP_NON_VCL);
        assert_eq!(
            frag.units.iter().map(|u| u.type_).collect::<Vec<_>>(),
            [1, 3]
        );

        // without the flag: drop all
        let mut frag = CodedBitstreamFragment::default();
        assert_eq!(ff_lavf_cbs_read(&mut ctx, &mut frag, None, &[]), 0);
        ff_lavf_cbs_discard_units(&mut ctx, &mut frag, 0, discard_flag::NONE);
        assert_eq!(frag.nb_units, 0);
        assert!(frag.units.is_empty());
    }

    // -- bit-level helpers --

    #[test]
    fn read_unsigned_known_answers() {
        let mut ctx = mock_ctx();
        // 0xA6 = 1010 0110
        let data = [0xA6u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 1, "b0", None, &mut v, 0, 1), 0);
        assert_eq!(v, 1);
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 3, "b3", None, &mut v, 0, 7), 0);
        assert_eq!(v, 0b010);
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 4, "b4", None, &mut v, 0, 15), 0);
        assert_eq!(v, 0b0110);
        assert_eq!(gb.get_bits_count(), 8);

        // 32-bit read
        let data = [0xDE, 0xAD, 0xBE, 0xEF];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(
            ff_lavf_cbs_read_simple_unsigned(&mut ctx, &mut gb, 32, "w", &mut v),
            0
        );
        assert_eq!(v, 0xDEAD_BEEF);
    }

    #[test]
    fn read_unsigned_range_and_eof() {
        let mut ctx = mock_ctx();
        let data = [0xFFu8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        // out of range
        assert_eq!(
            ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 8, "x", None, &mut v, 0, 0xFE),
            AVERROR_INVALIDDATA
        );
        // bitstream ended
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(
            ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 9, "x", None, &mut v, 0, 0x1FF),
            AVERROR_INVALIDDATA
        );
        // range ok
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 8, "x", None, &mut v, 0xFF, 0xFF), 0);
        assert_eq!(v, 0xFF);
    }

    #[test]
    fn read_signed_known_answers() {
        let mut ctx = mock_ctx();
        // 0x80 = 1000 0000 -> -128 as 8-bit signed
        let data = [0x80u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0i32;
        assert_eq!(ff_lavf_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -128, 127), 0);
        assert_eq!(v, -128);
        // 0x7F -> +127
        let data = [0x7Fu8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(ff_lavf_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -128, 127), 0);
        assert_eq!(v, 127);
        // 32-bit: 0xFFFFFFFF -> -1
        let data = [0xFFu8; 4];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(ff_lavf_cbs_read_signed(&mut ctx, &mut gb, 32, "s", None, &mut v, -1, 0), 0);
        assert_eq!(v, -1);
        // range violation
        let data = [0x80u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(
            ff_lavf_cbs_read_signed(&mut ctx, &mut gb, 8, "s", None, &mut v, -127, 127),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn write_unsigned_roundtrip_all_widths() {
        let mut ctx = mock_ctx();
        let mut seed = 0x1234_5678u32;
        for width in 1..=32i32 {
            let mask = max_uint_bits(width) as u32;
            for _ in 0..8 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = seed & mask;
                let mut pb = PutBitContext::new();
                assert_eq!(
                    ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, width, "w", value),
                    0
                );
                pb.flush_put_bits();
                let bytes = pb.output().to_vec();
                let mut gb = GetBitContext::init_get_bits(&bytes);
                let mut back = 0u32;
                assert_eq!(
                    ff_lavf_cbs_read_simple_unsigned(&mut ctx, &mut gb, width, "w", &mut back),
                    0
                );
                assert_eq!(back, value, "width {width}");
            }
        }
    }

    #[test]
    fn write_unsigned_range_check() {
        let mut ctx = mock_ctx();
        let mut pb = PutBitContext::new();
        assert_eq!(
            ff_lavf_cbs_write_unsigned(&mut ctx, &mut pb, 4, "w", None, 0x10, 0, 0xF),
            AVERROR_INVALIDDATA
        );
        assert_eq!(
            ff_lavf_cbs_write_signed(&mut ctx, &mut pb, 4, "s", None, 8, -8, 7),
            AVERROR_INVALIDDATA
        );
        // signed roundtrip: -8..=7 in 4 bits
        for value in -8i32..=7 {
            let mut pb = PutBitContext::new();
            assert_eq!(
                ff_lavf_cbs_write_signed(&mut ctx, &mut pb, 4, "s", None, value, -8, 7),
                0
            );
            pb.flush_put_bits();
            let bytes = pb.output().to_vec();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            let mut back = 0i32;
            assert_eq!(ff_lavf_cbs_read_signed(&mut ctx, &mut gb, 4, "s", None, &mut back, -8, 7), 0);
            assert_eq!(back, value);
        }
    }

    #[test]
    fn write_unsigned_known_bytes() {
        let mut ctx = mock_ctx();
        let mut pb = PutBitContext::new();
        // 3 bits 101, 5 bits 01101, 32 bits 0xCAFEBABE, 3 bits 101
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 3, "a", 0b101), 0);
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 5, "b", 0b01101), 0);
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 32, "c", 0xCAFE_BABE), 0);
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 3, "d", 0b101), 0);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xA0 | 0x0D, 0xCA, 0xFE, 0xBA, 0xBE, 0xA0]);
        // 0xA0|0x0D = 1010 1101 : 101 01101 ; then CA FE BA BE ; then 101 00000
    }

    #[test]
    fn max_bits_helpers() {
        assert_eq!(max_uint_bits(0), 0);
        assert_eq!(max_uint_bits(1), 1);
        assert_eq!(max_uint_bits(8), 0xFF);
        assert_eq!(max_uint_bits(32), 0xFFFF_FFFF);
        assert_eq!(max_uint_bits(64), u64::MAX);
        assert_eq!(max_int_bits(8), 127);
        assert_eq!(min_int_bits(8), -128);
        assert_eq!(max_int_bits(32), 0x7FFF_FFFF);
        assert_eq!(min_int_bits(32), -0x8000_0000);
    }

    // -- trace --

    #[test]
    fn trace_read_log_format() {
        // Capture av_log output.
        static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
            CAPTURE.lock().unwrap().push(msg.to_string());
        }
        let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        av_log_set_callback(Some(capture));

        let mut ctx = mock_ctx();
        ctx.trace_enable = true;
        ctx.trace_level = AV_LOG_TRACE;

        // 0xA6 = 1010 0110: bits 1, 010, 0110
        let data = [0xA6u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        assert_eq!(
            ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 1, "forbidden_zero_bit", None, &mut v, 0, 1),
            0
        );
        assert_eq!(v, 1);
        assert_eq!(
            ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 3, "nal_ref_idc", None, &mut v, 0, 3),
            0
        );
        assert_eq!(v, 0b010);
        assert_eq!(
            ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 4, "nal_unit_type", None, &mut v, 0, 15),
            0
        );
        assert_eq!(v, 0b0110);

        let lines = CAPTURE.lock().unwrap().clone();
        let trace: Vec<&String> = lines.iter().filter(|l| l.contains(" = ")).collect();
        assert_eq!(
            trace[0],
            "0           forbidden_zero_bit                                          1 = 1\n"
        );
        assert_eq!(
            trace[1],
            "1           nal_ref_idc                                               010 = 2\n"
        );
        assert_eq!(
            trace[2],
            "4           nal_unit_type                                            0110 = 6\n"
        );
    }

    #[test]
    fn trace_read_log_subscripts() {
        static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
            CAPTURE.lock().unwrap().push(msg.to_string());
        }
        let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        av_log_set_callback(Some(capture));

        let mut ctx = mock_ctx();
        ctx.trace_enable = true;
        let data = [0xA5u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        // name with two placeholders, subscripts = [2, 1, 0]
        assert_eq!(
            ff_lavf_cbs_read_unsigned(
                &mut ctx,
                &mut gb,
                8,
                "arr[%d][%d]",
                Some(&[2, 1, 0]),
                &mut v,
                0,
                255,
            ),
            0
        );
        let lines = CAPTURE.lock().unwrap().clone();
        let trace: Vec<&String> = lines.iter().filter(|l| l.contains(" = ")).collect();
        assert!(trace[0].starts_with("0           arr[1][0]"), "{}", trace[0]);
    }

    #[test]
    fn trace_read_log_long_name_uses_bits_pad() {
        // name_len + bits_len > 60 -> pad = bits_len + 2
        static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
            CAPTURE.lock().unwrap().push(msg.to_string());
        }
        let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        av_log_set_callback(Some(capture));

        let mut ctx = mock_ctx();
        ctx.trace_enable = true;
        let long_name = "x".repeat(70);
        let data = [0xFFu8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 8, &long_name, None, &mut v, 0, 255), 0);
        let lines = CAPTURE.lock().unwrap().clone();
        let trace: Vec<&String> = lines.iter().filter(|l| l.contains(" = ")).collect();
        // pad = 8 + 2 = 10 -> two spaces then the 8 bits
        let expected = format!("0           {long_name}  11111111 = 255\n");
        assert_eq!(trace[0], expected.as_str());
    }

    #[test]
    fn trace_write_log_roundtrip() {
        static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
            CAPTURE.lock().unwrap().push(msg.to_string());
        }
        let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        av_log_set_callback(Some(capture));

        let mut ctx = mock_ctx();
        ctx.trace_enable = true;
        let mut pb = PutBitContext::new();
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 4, "nib", 0b1010), 0);
        assert_eq!(ff_lavf_cbs_write_simple_unsigned(&mut ctx, &mut pb, 4, "nib2", 0b0101), 0);
        let lines = CAPTURE.lock().unwrap().clone();
        let trace: Vec<&String> = lines.iter().filter(|l| l.contains(" = ")).collect();
        assert_eq!(
            trace[0],
            "0           nib                                                      1010 = 10\n"
        );
        assert_eq!(
            trace[1],
            "4           nib2                                                     0101 = 5\n"
        );
    }

    #[test]
    fn trace_header_only_when_enabled() {
        static CAPTURE: Mutex<Vec<String>> = Mutex::new(Vec::new());
        fn capture(_avcl: Option<&rustmpeg_util::opt::OptObject>, _level: i32, msg: &str) {
            CAPTURE.lock().unwrap().push(msg.to_string());
        }
        let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        av_log_set_callback(Some(capture));
        let mut ctx = mock_ctx();
        ff_lavf_cbs_trace_header(&mut ctx, "header");
        let lines = CAPTURE.lock().unwrap().clone();
        assert!(!lines.iter().any(|l| l == "header\n"));
        ctx.trace_enable = true;
        ff_lavf_cbs_trace_header(&mut ctx, "header");
        let lines = CAPTURE.lock().unwrap().clone();
        assert!(lines.iter().any(|l| l == "header\n"));
    }

    #[test]
    fn trace_custom_callback_receives_elements() {
        static SEEN: Mutex<Vec<(i32, String, i64)>> = Mutex::new(Vec::new());
        fn cb(
            _ctx: &mut CodedBitstreamContext,
            _gbc: &GetBitContext<'_>,
            length: i32,
            name: &str,
            _subs: Option<&[i32]>,
            value: i64,
        ) {
            SEEN.lock().unwrap().push((length, name.to_string(), value));
        }
        let mut ctx = mock_ctx();
        ctx.trace_enable = true;
        ctx.trace_read_callback = Some(cb);
        let data = [0xA6u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        let mut v = 0u32;
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 1, "a", None, &mut v, 0, 1), 0);
        assert_eq!(ff_lavf_cbs_read_unsigned(&mut ctx, &mut gb, 7, "b", None, &mut v, 0, 127), 0);
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen, [(1, "a".to_string(), 1), (7, "b".to_string(), 0b0100110)]);
    }

    // -- misc --

    #[test]
    fn golomb_helpers_are_external() {
        // The ue/se golomb readers live in the codec modules (cbs_h2645);
        // this just pins the PutBitContext golomb writers used by tests.
        let mut pb = PutBitContext::new();
        put_ue_golomb(&mut pb, 0);
        put_ue_golomb(&mut pb, 1);
        put_se_golomb(&mut pb, -1);
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        assert_eq!(get_ue_golomb(&mut gb).unwrap(), 0);
        assert_eq!(get_ue_golomb(&mut gb).unwrap(), 1);
        assert_eq!(get_se_golomb(&mut gb).unwrap(), -1);
    }
}
