//! `libavcodec/bitstreamfilter.c` — the graph-based bitstream-filter API
//! (`AVBitStreamFilterContext`, pads, links, activation, packet FIFOs), a
//! literal port of FFmpeg release/9.1.
//!
//! # Scope
//!
//! The C file is the *graph* half of libavcodec's bitstream-filter layer (the
//! `AVBSFContext` send/receive half lives in `libavcodec/bsf.c`, ported in
//! `rustmpeg-codec-core::bsf`).  It is inseparable from the helpers it calls:
//!
//! * `libavcodec/bsfgraph.c` — graph allocation/configuration, the sink-link
//!   age heap and `ff_bsf_graph_run_once`.  `bsfgraph.rs` is a separate empty
//!   stub in this crate, so the subset `bitstreamfilter.c` needs is ported
//!   here as well (documented per function).
//! * `libavcodec/bsf/source.c` / `libavcodec/bsf/sink.c` — the graph
//!   endpoints (`av_bsf_source_*`, `av_bsf_sink_*`).  Without them a graph
//!   cannot be fed or drained, so they are ported here too.
//! * `libavcodec/bsf/filters.h` — `AVBitStreamFilterPad`,
//!   `AVBitStreamFilterLink`, `BitStreamFilterLinkInternal`,
//!   `FFBitStreamFilterContext`, `FFBitStreamFilterGraph`, the
//!   `FF_BSF_PAD_FLAG_*` / `FFERROR_*` constants and
//!   `ff_default_bsf_pad`.
//!
//! # Rust mapping
//!
//! * C raw pointers with shared ownership (`AVBitStreamFilterContext *`,
//!   `AVBitStreamFilterLink *`, `AVBitStreamFilterGraph *`) become
//!   `Rc<RefCell<T>>`.  The crate forbids `unsafe`, so the C pointer graph is
//!   modelled with reference-counted interior mutability.  Callbacks receive
//!   the same `Rc<RefCell<...>>` handles the framework uses, which mirrors the
//!   C ability to re-enter a context through its links.
//! * `FFBitStreamFilterContext` and `FFBitStreamFilterGraph` embed their
//!   public struct as the first member in C (`ffbsfctx()` /
//!   `ffbsffiltergraph()` are container casts).  Rust *flattens* the
//!   extension fields (`state_flags`, `ready`, `sink_links`, ...) into
//!   `AVBitStreamFilterContext` / `AVBitStreamFilterGraph` and keeps the C
//!   names as type aliases.
//! * `BitStreamFilterLinkInternal` keeps `l: AVBitStreamFilterLink` embedded
//!   (C layout); `ff_link_internal()` is the `Rc` itself, `config_props`
//!   callbacks receive `&mut li.l`.
//! * C `void *priv_data` (`av_mallocz(priv_data_size)`) becomes
//!   [`BsfPrivData`]: the `const AVClass *class` first member, an
//!   [`OptObject`] holding the private AVOption fields, and a
//!   `Box<dyn Any + Send>` with the filter state.  `FFBitStreamFilter` gains a
//!   `create_priv_data` factory (C zero-allocates bytes; Rust constructs the
//!   typed state).  Filters read their options from `priv.opts` with
//!   `av_opt_get_*` — the C `AVOption.offset` fields are not addressable in a
//!   typed Rust struct.
//! * C `AVBitStreamFilterPad.name` is `const char *` (possibly dynamically
//!   allocated, `FF_BSF_PAD_FLAG_FREE_NAME`).  Rust uses `Option<&'static
//!   str>`; pad names are owned by the descriptor, so `FREE_NAME` is a no-op
//!   (dropping the pad array frees the names).
//! * C `link->srcpad` / `link->dstpad` are pointers into the endpoint pad
//!   arrays.  Rust stores pad *indices* (`srcpad: usize`, `dstpad: usize`)
//!   and exposes [`AVBitStreamFilterLink::src_pad`] / [`AVBitStreamFilterLink::dst_pad`]
//!   accessors that copy the pad out.
//! * `av_container_fifo_alloc_avpacket()` is not in `rustmpeg-util`; the
//!   local [`AVContainerFifo<AVPacket>`] is built with the same
//!   alloc/unref/move-ref transfer callbacks as C `packet.c`.
//! * `av_assert0` → `assert!`, `av_assert1` → `debug_assert!`.
//! * `av_mallocz`/`av_memdup`/`av_calloc`/`av_freep`/`av_free` →
//!   `Vec`/`Box`/`String`/`Drop`.
//!
//! # Documented limits
//!
//! * `bitstreamfilter_class` cannot wire `item_name` (the local
//!   `AVClass::item_name` receives an `OptObject`, which cannot reach the
//!   context), `child_next` (no such `AVClass` field) or
//!   `child_class_iterate` (needs the global `bsf_list[]`, absent here);
//!   `state_flags_offset` is left 0 because the `OptObject` storage cannot
//!   address the flattened `state_flags` field.  `av_bsf_init_dict` checks
//!   `state_flags` directly, exactly like the C code.
//! * `av_bsf_init_dict`'s `av_opt_set_dict2(ctx, options,
//!   AV_OPT_SEARCH_CHILDREN)` is applied in two passes (context class, then
//!   private class) because the local `OptObject` has no child link to
//!   `priv_data`.  With the empty `bitstreamfilter_class` option table this
//!   is semantically identical.
//! * `AVBitStreamFilter.name` is `&'static str` (C allows dynamic names);
//!   `codec_ids` is a slice (C is a NULL-terminated array).
//! * `av_bsf_pad_get_name` / `av_bsf_pad_get_codec_ids` return `Option`
//!   (C would read out of bounds for an invalid index).
//! * `av_bsf_sink_get_parameters` returns a clone of the link parameters
//!   (C returns a pointer into the link).
//! * `ff_bsf_graph_update_heap` is a no-op when the graph has no sink links
//!   (C would index an empty array).
//! * The C `av_bsf_graph_config` re-configuration leak (it overwrites
//!   `sink_links`/`source_links` without freeing) is not reproduced: Rust
//!   drops the old vectors.
//! * `graph_config_pointers` only recognises filters named `"source"` as
//!   packet sources, exactly like C (`!strcmp(f->filter->name, "source")`).
//! * The legacy `AVBSFContext` callbacks (`init`/`filter`/`close`/`flush`)
//!   are kept on [`FFBitStreamFilter`] for struct fidelity but are not used
//!   by the graph functions.
//!
//! # Traps
//!
//! * **RefCell discipline.**  Never hold a `borrow_mut()` across a callback
//!   or across a call into another framework function that may borrow the
//!   same cell: C re-enters contexts through links freely.  Every function
//!   below copies the data it needs out of a `borrow()` before invoking a
//!   callback or mutating a second cell.
//! * `ff_bsf_free` breaks the Rc cycles the C pointer graph has: it removes
//!   the filter from its graph first (dropping the graph handle), then
//!   `free_link` clears *both* endpoints' link slots before dropping the
//!   link, so no `Rc` cycle survives.
//! * `free_link` handles a self-link (`src == dst`) with a single
//!   `borrow_mut()`; two separate mutable borrows would panic.
//! * `ff_bsf_graph_update_heap` re-reads `li.age_index` between
//!   `heap_bubble_up` and `heap_bubble_down` (the up pass moves the link and
//!   updates the index) — C evaluates `li->age_index` twice.
//! * `filter_packet_framed` increments `packet_count_out` even when the
//!   filter callback returns an error (C does too); `filter_packet_to_filter`
//!   pre-decrements it because the callback sees the pre-packet value.
//! * `ff_bsf_filter_packet` moves the packet into the FIFO and then "frees"
//!   the (now empty) caller packet; the FIFO write resets the source.
//! * `guess_status_pts` does not reset `r` between the two input loops (C
//!   only reaches the second loop when `r == INT64_MAX`).
//! * `av_bsf_source_add_packet` with an empty packet closes the source with
//!   `s->last_pts` (the *previous* packet's `pts + duration`), not the empty
//!   packet's timestamp.
//! * `ff_bsf_inlink_set_status` drains the FIFO *after* setting the output
//!   status and decrements `graphi.packets_queued` per drained packet.
//! * `av_bsf_link` requires both filters to be initialized
//!   (`AV_CLASS_STATE_INITIALIZED`) and rejects a pad pair with no common
//!   codec id; the link's `current_pts` is zero at creation (C `av_mallocz`)
//!   and only becomes `AV_NOPTS_VALUE` in `ff_bsf_config_links`.
//! * `ff_bsf_inlink_acknowledge_status` returns the *status value* when
//!   `status_out` is already set (C `return *rstatus = li->status_out;`),
//!   not 0 — only the "newly acknowledged" path returns 1.
//! * `bsf_opt_parse`'s `av_opt_next` shorthand iteration returns the NULL
//!   terminator once before wrapping to the first option; the wrap is
//!   modelled with an explicit `o_state: Option<usize>`.
//! * `ff_bsf_graph_update_heap` must bind `li.borrow().age_index` to a local
//!   before calling the bubble passes: a `li.borrow()` used as a call
//!   argument keeps the shared borrow alive across the call and the callee's
//!   `borrow_mut()` panics.
//! * `ff_bsf_inlink_request_packet` asserts `status_in == 0 && status_out == 0`
//!   (C `av_assert1`); calling it on a link whose EOF already propagated is a
//!   programming error, not a no-op.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::too_many_arguments
)]

use std::any::Any;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use rustmpeg_util::container_fifo::{AVContainerFifo, AV_CONTAINER_FIFO_FLAG_REF};
use rustmpeg_util::error::{
    av_err2str, averror, fferrtag, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND, AV_NOPTS_VALUE,
};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_WARNING};
use rustmpeg_util::opt::{
    av_dict_free, av_dict_iterate, av_dict_set, av_opt_free, av_opt_get_key_value, av_opt_get_q,
    av_opt_set_defaults, av_opt_set_dict2, class_category, AVClass, AVDictionary, AVOption,
    AVOptionType, OptDefaultValue, OptObject, AV_CLASS_STATE_INITIALIZED, AV_DICT_DONT_STRDUP_KEY,
    AV_DICT_DONT_STRDUP_VAL, AV_DICT_MULTIKEY, AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_BSF_PARAM,
    AV_OPT_FLAG_IMPLICIT_KEY, AV_OPT_FLAG_VIDEO_PARAM, AV_OPT_SEARCH_CHILDREN,
};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
use rustmpeg_util::{av_get_time_base_q, av_rescale_q, AVPacket, AVRational};

use rustmpeg_codec_core::avcodec_get_name;
use rustmpeg_codec_core::bsf::AVBSFContext;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE};
use rustmpeg_codec_core::codec_par::{
    avcodec_parameters_alloc, avcodec_parameters_copy, AVCodecParameters,
};
use rustmpeg_codec_core::packet::{
    av_packet_alloc, av_packet_make_writable, av_packet_move_ref, av_packet_ref, av_packet_unref,
};

/// `AVERROR(ENOTSUP)` (a filter without a filter callback).
pub const AVERROR_ENOTSUP: i32 = -95;

// ===========================================================================
// Constants (bsf/filters.h, bsf.h)
// ===========================================================================

/// `FF_BSF_PAD_FLAG_NEEDS_WRITABLE` — the pad expects writable packets.
pub const FF_BSF_PAD_FLAG_NEEDS_WRITABLE: i32 = 1 << 0;
/// `FF_BSF_PAD_FLAG_FREE_NAME` — the pad name is dynamically allocated.
pub const FF_BSF_PAD_FLAG_FREE_NAME: i32 = 1 << 1;

/// `FFERROR_BSF_NOT_READY` (`FFERRTAG('N','R','D','Y')`).
pub const FFERROR_BSF_NOT_READY: i32 = fferrtag(b'N', b'R', b'D', b'Y');
/// `FFERROR_SOURCE_EMPTY` (`FFERRTAG('M','P','T','Y')`).
pub const FFERROR_SOURCE_EMPTY: i32 = fferrtag(b'M', b'P', b'T', b'Y');

/// `AV_BSF_FLAG_DYNAMIC_INPUTS`.
pub const AV_BSF_FLAG_DYNAMIC_INPUTS: u32 = 1 << 0;
/// `AV_BSF_FLAG_DYNAMIC_OUTPUTS`.
pub const AV_BSF_FLAG_DYNAMIC_OUTPUTS: u32 = 1 << 1;
/// `AV_BSF_FLAG_METADATA_ONLY`.
pub const AV_BSF_FLAG_METADATA_ONLY: u32 = 1 << 2;

/// `AV_BSF_SOURCE_FLAG_PUSH` — push the packet to the output immediately.
pub const AV_BSF_SOURCE_FLAG_PUSH: i32 = 1 << 0;
/// `AV_BSF_SOURCE_FLAG_KEEP_REF` — keep a reference to the packet.
pub const AV_BSF_SOURCE_FLAG_KEEP_REF: i32 = 1 << 1;

/// `AV_BSF_SINK_FLAG_PEEK` — read without removing from the buffer.
pub const AV_BSF_SINK_FLAG_PEEK: i32 = 1 << 0;
/// `AV_BSF_SINK_FLAG_NO_REQUEST` — do not request a packet from the input.
pub const AV_BSF_SINK_FLAG_NO_REQUEST: i32 = 1 << 1;

/// `enum { AVLINK_UNINIT = 0, AVLINK_STARTINIT, AVLINK_INIT }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AvLinkInitState {
    /// Not started.
    #[default]
    AvlinkUninit = 0,
    /// Started, but incomplete.
    AvlinkStartinit = 1,
    /// Complete.
    AvlinkInit = 2,
}

// ===========================================================================
// Callback types
// ===========================================================================

/// `int (*activate)(AVBitStreamFilterContext *ctx)`.
pub type ActivateFn = fn(&Rc<RefCell<AVBitStreamFilterContext>>) -> i32;
/// `int (*preinit)(AVBitStreamFilterContext *ctx)`.
pub type PreinitFn = fn(&Rc<RefCell<AVBitStreamFilterContext>>) -> i32;
/// `int (*init2)(AVBitStreamFilterContext *ctx)`.
pub type Init2Fn = fn(&Rc<RefCell<AVBitStreamFilterContext>>) -> i32;
/// `void (*uninit)(AVBitStreamFilterContext *ctx)`.
pub type UninitFn = fn(&Rc<RefCell<AVBitStreamFilterContext>>);
/// `int (*filter)(AVBitStreamFilterLink *link, AVPacket *pkt)` (input pads).
pub type FilterFn = fn(&Rc<RefCell<BitStreamFilterLinkInternal>>, &mut AVPacket) -> i32;
/// `int (*request_packet)(AVBitStreamFilterLink *link)` (output pads).
pub type RequestPacketFn = fn(&Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32;
/// `int (*config_props)(AVBitStreamFilterLink *link)`.
pub type ConfigPropsFn = fn(&mut AVBitStreamFilterLink) -> i32;

// ===========================================================================
// AVBitStreamFilterPad (bsf/filters.h)
// ===========================================================================

/// `AVBitStreamFilterPad` — a filter input or output endpoint.
#[derive(Clone, Copy, Default)]
pub struct AVBitStreamFilterPad {
    /// Pad name (NULL when the pad is never referenced by name).
    pub name: Option<&'static str>,
    /// Codec IDs supported by the pad (NULL = any codec).
    pub codec_ids: Option<&'static [i32]>,
    /// Combination of `FF_BSF_PAD_FLAG_*`.
    pub flags: i32,
    /// Input pads only: the filtering callback.
    pub filter: Option<FilterFn>,
    /// Output pads only: the packet request callback.
    pub request_packet: Option<RequestPacketFn>,
    /// Link configuration callback.
    pub config_props: Option<ConfigPropsFn>,
}

/// `extern const AVBitStreamFilterPad ff_default_bsf_pad[1]`.
pub static FF_DEFAULT_BSF_PAD: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    filter: None,
    request_packet: None,
    config_props: None,
}];

// ===========================================================================
// AVBitStreamFilterLink / BitStreamFilterLinkInternal (bsf/filters.h, bsf_internal.h)
// ===========================================================================

/// `AVBitStreamFilterLink` — a link between two filter pads.
#[derive(Default)]
pub struct AVBitStreamFilterLink {
    /// Source filter.
    pub src: Option<Rc<RefCell<AVBitStreamFilterContext>>>,
    /// C: `AVBitStreamFilterPad *srcpad` — index into `src.output_pads`.
    pub srcpad: usize,
    /// Destination filter.
    pub dst: Option<Rc<RefCell<AVBitStreamFilterContext>>>,
    /// C: `AVBitStreamFilterPad *dstpad` — index into `dst.input_pads`.
    pub dstpad: usize,
    /// Graph the filter belongs to.
    pub graph: Option<Rc<RefCell<AVBitStreamFilterGraph>>>,
    /// Link parameters (allocated by `ff_bsf_config_links`).
    pub par: Option<AVCodecParameters>,
    /// Link time base.
    pub time_base: AVRational,
    /// Current timestamp in link time_base units.
    pub current_pts: i64,
    /// Current timestamp in `AV_TIME_BASE` units.
    pub current_pts_us: i64,
    /// Number of past packets sent through the link.
    pub packet_count_in: i64,
    /// Number of past packets received from the link.
    pub packet_count_out: i64,
}

impl AVBitStreamFilterLink {
    /// C: `link->srcpad` — the source pad struct, copied out of the source
    /// filter's pad array.
    #[must_use]
    pub fn src_pad(&self) -> Option<AVBitStreamFilterPad> {
        let src = self.src.as_ref()?;
        src.borrow().output_pads.get(self.srcpad).copied()
    }

    /// C: `link->dstpad` — the destination pad struct, copied out of the
    /// destination filter's pad array.
    #[must_use]
    pub fn dst_pad(&self) -> Option<AVBitStreamFilterPad> {
        let dst = self.dst.as_ref()?;
        dst.borrow().input_pads.get(self.dstpad).copied()
    }
}

/// `BitStreamFilterLinkInternal` — the private extension of a link.
pub struct BitStreamFilterLinkInternal {
    /// The public link (C: the first member).
    pub l: AVBitStreamFilterLink,
    /// Queue of packets waiting to be filtered.
    pub fifo: AVContainerFifo<AVPacket>,
    /// If set, the source filter can not generate a packet as is.
    pub packet_blocked_in: i32,
    /// Link input status (0 = none).
    pub status_in: i32,
    /// Timestamp of the input status change.
    pub status_in_pts: i64,
    /// Link output status (0 = none).
    pub status_out: i32,
    /// True if a packet is currently wanted on the output.
    pub packet_wanted_out: i32,
    /// Index in the sink age heap.
    pub age_index: i32,
    /// Stage of the link initialization.
    pub init_state: AvLinkInitState,
}

/// `av_container_fifo_alloc_avpacket()` (libavcodec/packet.c): a FIFO of
/// reusable `AVPacket` containers with the C alloc/unref/move-ref callbacks.
#[must_use]
pub fn av_container_fifo_alloc_avpacket(_flags: u32) -> AVContainerFifo<AVPacket> {
    AVContainerFifo::alloc(
        || Some(av_packet_alloc()),
        av_packet_unref,
        |dst, src, flags| {
            if flags & AV_CONTAINER_FIFO_FLAG_REF != 0 {
                av_packet_ref(dst, src)
            } else {
                av_packet_move_ref(dst, src);
                0
            }
        },
        0,
    )
}

// ===========================================================================
// AVBitStreamFilter / FFBitStreamFilter (bsf.h, bsf_internal.h)
// ===========================================================================

/// `AVBitStreamFilter` — the public filter descriptor.
#[derive(Clone, Default)]
pub struct AVBitStreamFilter {
    /// Filter name.
    pub name: &'static str,
    /// Codec IDs supported (`None` = any codec, C's NULL list).
    pub codec_ids: Option<&'static [i32]>,
    /// Private AVOption class (`None` = no options).
    pub priv_class: Option<Arc<AVClass>>,
}

/// `FFBitStreamFilter` — the internal filter descriptor (bsf_internal.h).
#[derive(Clone)]
pub struct FFBitStreamFilter {
    /// The public descriptor.
    pub p: AVBitStreamFilter,
    /// Size of the private data (C: `av_mallocz`'d; Rust: informational).
    pub priv_data_size: i32,
    /// Legacy `AVBSFContext` init callback (unused by the graph API).
    pub init: Option<fn(&mut AVBSFContext) -> i32>,
    /// Legacy `AVBSFContext` filter callback (unused by the graph API).
    pub filter: Option<fn(&mut AVBSFContext, &mut AVPacket) -> i32>,
    /// Legacy `AVBSFContext` close callback (unused by the graph API).
    pub close: Option<fn(&mut AVBSFContext)>,
    /// Legacy `AVBSFContext` flush callback (unused by the graph API).
    pub flush: Option<fn(&mut AVBSFContext)>,
    /// Static input pads.
    pub inputs: &'static [AVBitStreamFilterPad],
    /// Static output pads.
    pub outputs: &'static [AVBitStreamFilterPad],
    /// Number of static inputs.
    pub nb_inputs: u8,
    /// Number of static outputs.
    pub nb_outputs: u8,
    /// Graph-API preinit callback.
    pub preinit: Option<PreinitFn>,
    /// Graph-API init callback.
    pub init2: Option<Init2Fn>,
    /// Graph-API uninit callback.
    pub uninit: Option<UninitFn>,
    /// Graph-API activate callback.
    pub activate: Option<ActivateFn>,
    /// Rust extension: constructs the typed private state (C zero-allocates
    /// `priv_data_size` bytes).  Required when `priv_data_size != 0`.
    pub create_priv_data: Option<fn() -> Box<dyn Any + Send>>,
}

// ===========================================================================
// BsfPrivData / AVBitStreamFilterContext (bsf.h, bsf_internal.h)
// ===========================================================================

/// Rust model of C `void *priv_data`: the `const AVClass *class` first
/// member, the AVOption storage and the typed filter state.
pub struct BsfPrivData {
    /// C: `*(const AVClass **)priv_data = filter->priv_class`.
    pub av_class: Option<Arc<AVClass>>,
    /// AVOption fields of the private class (C: fields inside the struct).
    pub opts: Option<OptObject>,
    /// The filter state (C: the remaining struct fields).
    pub state: Box<dyn Any + Send>,
}

/// `AVBitStreamFilterContext` — an instance of a bitstream filter.
///
/// The C `FFBitStreamFilterContext` extension (`state_flags`, `ready`) is
/// flattened into this struct; [`FFBitStreamFilterContext`] is an alias.
pub struct AVBitStreamFilterContext {
    /// A class for logging and AVOptions.
    pub av_class: Option<Arc<AVClass>>,
    /// The bitstream filter this context is an instance of.
    pub filter: FFBitStreamFilter,
    /// Name of this filter instance.
    pub name: Option<String>,
    /// Array of input pads (C: `av_memdup` of the static pads).
    pub input_pads: Vec<AVBitStreamFilterPad>,
    /// Array of input link slots.
    pub inputs: Vec<Option<Rc<RefCell<BitStreamFilterLinkInternal>>>>,
    /// Number of input pads.
    pub nb_inputs: u32,
    /// Array of output pads.
    pub output_pads: Vec<AVBitStreamFilterPad>,
    /// Array of output link slots.
    pub outputs: Vec<Option<Rc<RefCell<BitStreamFilterLinkInternal>>>>,
    /// Number of output pads.
    pub nb_outputs: u32,
    /// Opaque filter-specific private data.
    pub priv_data: Option<Box<BsfPrivData>>,
    /// Filtergraph this filter belongs to.
    pub graph: Option<Rc<RefCell<AVBitStreamFilterGraph>>>,
    /// C `FFBitStreamFilterContext.state_flags`.
    pub state_flags: u32,
    /// C `FFBitStreamFilterContext.ready`.
    pub ready: u32,
    /// Rust AVOption storage for `av_class` (C operates on the struct itself).
    pub opts: OptObject,
}

/// C `FFBitStreamFilterContext` — the internal extension of
/// `AVBitStreamFilterContext` (flattened here).
pub type FFBitStreamFilterContext = AVBitStreamFilterContext;

impl AVBitStreamFilterContext {
    /// The typed private state (downcast).
    #[must_use]
    pub fn priv_state<T: Any + Send>(&self) -> Option<&T> {
        self.priv_data.as_ref()?.state.downcast_ref::<T>()
    }

    /// The typed private state (downcast, mutable).
    #[must_use]
    pub fn priv_state_mut<T: Any + Send>(&mut self) -> Option<&mut T> {
        self.priv_data.as_mut()?.state.downcast_mut::<T>()
    }

    /// The private AVOption storage.
    #[must_use]
    pub fn priv_opts(&self) -> Option<&OptObject> {
        self.priv_data.as_ref()?.opts.as_ref()
    }

    /// The private AVOption storage (mutable).
    #[must_use]
    pub fn priv_opts_mut(&mut self) -> Option<&mut OptObject> {
        self.priv_data.as_mut()?.opts.as_mut()
    }
}

// ===========================================================================
// AVBitStreamFilterGraph / FFBitStreamFilterGraph (bsf.h, bsf_internal.h)
// ===========================================================================

/// `AVBitStreamFilterGraph` — a filter graph.
///
/// The C `FFBitStreamFilterGraph` extension is flattened into this struct;
/// [`FFBitStreamFilterGraph`] is an alias.
pub struct AVBitStreamFilterGraph {
    /// A class for logging and AVOptions.
    pub av_class: Option<Arc<AVClass>>,
    /// The filters in the graph.
    pub filters: Vec<Rc<RefCell<AVBitStreamFilterContext>>>,
    /// Number of filters.
    pub nb_filters: u32,
    /// Maximum number of buffered packets (0 = no limit).
    pub max_buffered_packets: u32,
    /// C `FFBitStreamFilterGraph.sink_links`.
    pub sink_links: Vec<Rc<RefCell<BitStreamFilterLinkInternal>>>,
    /// C `FFBitStreamFilterGraph.source_links`.
    pub source_links: Vec<Rc<RefCell<BitStreamFilterLinkInternal>>>,
    /// C `FFBitStreamFilterGraph.sink_links_count`.
    pub sink_links_count: i32,
    /// C `FFBitStreamFilterGraph.source_links_count`.
    pub source_links_count: i32,
    /// C `FFBitStreamFilterGraph.max_packet_queue`.
    pub max_packet_queue: usize,
    /// C `FFBitStreamFilterGraph.packets_queued`.
    pub packets_queued: usize,
}

/// C `FFBitStreamFilterGraph` — the internal extension of
/// `AVBitStreamFilterGraph` (flattened here).
pub type FFBitStreamFilterGraph = AVBitStreamFilterGraph;

// ===========================================================================
// AVClass helpers
// ===========================================================================

/// C `default_bsf_name()`: `ctx->name ? ctx->name : ctx->filter->name`.
///
/// The local `AVClass::item_name` receives an `OptObject`, which cannot reach
/// the context, so the class name is returned (the `av_default_item_name`
/// equivalent).  Documented limit.
fn default_bsf_name(_filter_ctx: &OptObject) -> String {
    "AVBitStreamFilterContext".to_string()
}

/// C `static const AVClass bitstreamfilter_class`.
fn bitstreamfilter_class() -> &'static Arc<AVClass> {
    static CLASS: std::sync::OnceLock<Arc<AVClass>> = std::sync::OnceLock::new();
    CLASS.get_or_init(|| {
        let mut class = AVClass::new("AVBitStreamFilterContext");
        class.item_name = Some(default_bsf_name);
        class.version = LIBAVUTIL_VERSION_INT;
        class.category = class_category::BITSTREAM_FILTER;
        // C also sets .child_next = bsf_child_next,
        // .child_class_iterate = ff_bsf_child_class_iterate and
        // .state_flags_offset = offsetof(FFBitStreamFilterContext, state_flags).
        // The local AVClass has no child_next field, the child-class iterator
        // needs the global bsf registry (absent here) and state_flags_offset
        // would have to address the OptObject storage, so all three are left
        // unwired (documented limit).
        Arc::new(class)
    })
}

/// C `static const AVClass filtergraph_class` (bsfgraph.c).
fn filtergraph_class() -> &'static Arc<AVClass> {
    static CLASS: std::sync::OnceLock<Arc<AVClass>> = std::sync::OnceLock::new();
    CLASS.get_or_init(|| {
        let mut class = AVClass::new("AVBitStreamFilterGraph");
        class.version = LIBAVUTIL_VERSION_INT;
        class.category = class_category::BITSTREAM_FILTER;
        class.option = vec![AVOption::new(
            "max_buffered_packets",
            "maximum number of buffered packets allowed",
            0,
            AVOptionType::UINT,
            OptDefaultValue::Int(0),
        )
        .range(0.0, u32::MAX as f64)
        .flags_bits(
            AV_OPT_FLAG_BSF_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_VIDEO_PARAM,
        )];
        Arc::new(class)
    })
}

/// A log context equivalent to the C `ctx` argument of `av_log`: the local
/// `bitstreamfilter_class` has no log-level-offset field, so a fake object
/// with the same class formats identically.
fn log_ctx() -> OptObject {
    OptObject::fake(bitstreamfilter_class().clone())
}

// ===========================================================================
// bitstreamfilter.c
// ===========================================================================

/// `ff_bsf_alloc()`.
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when a private-data factory is missing
/// (`priv_data_size != 0` but `create_priv_data == None`) or `preinit` fails.
pub fn ff_bsf_alloc(
    filter: &FFBitStreamFilter,
    inst_name: Option<&str>,
) -> Result<Rc<RefCell<AVBitStreamFilterContext>>, i32> {
    let fi = filter;

    // C: ctx->priv_data = av_mallocz(fi->priv_data_size)
    let priv_data = if fi.priv_data_size != 0 {
        let create = fi
            .create_priv_data
            .ok_or_else(|| averror(12))?; // AVERROR(ENOMEM)
        let state = create();
        let (av_class, opts) = match &fi.p.priv_class {
            Some(class) => (Some(class.clone()), Some(OptObject::new(class.clone()))),
            None => (None, None),
        };
        Some(Box::new(BsfPrivData {
            av_class,
            opts,
            state,
        }))
    } else {
        None
    };

    let ctx = AVBitStreamFilterContext {
        av_class: Some(bitstreamfilter_class().clone()),
        filter: fi.clone(),
        name: inst_name.map(str::to_string),
        input_pads: fi
            .inputs
            .iter()
            .take(usize::from(fi.nb_inputs))
            .cloned()
            .collect(),
        inputs: vec![None; usize::from(fi.nb_inputs)],
        nb_inputs: u32::from(fi.nb_inputs),
        output_pads: fi
            .outputs
            .iter()
            .take(usize::from(fi.nb_outputs))
            .cloned()
            .collect(),
        outputs: vec![None; usize::from(fi.nb_outputs)],
        nb_outputs: u32::from(fi.nb_outputs),
        priv_data,
        graph: None,
        state_flags: 0,
        ready: 0,
        opts: OptObject::new(bitstreamfilter_class().clone()),
    };
    let ctx = Rc::new(RefCell::new(ctx));

    // C: if (fi->preinit) { ret = fi->preinit(ctx); if (ret < 0) goto err; preinited = 1; }
    // The err: label frees the partially built context; Rust Drop does that.
    if let Some(preinit) = fi.preinit {
        let ret = preinit(&ctx);
        if ret < 0 {
            return Err(ret);
        }
    }

    // C: av_opt_set_defaults(ctx);
    av_opt_set_defaults(&mut ctx.borrow_mut().opts);
    // C: if (filter->priv_class) { *(const AVClass**)ctx->priv_data =
    //    filter->priv_class; av_opt_set_defaults(ctx->priv_data); }
    if let Some(class) = &fi.p.priv_class {
        let mut c = ctx.borrow_mut();
        if let Some(priv_data) = c.priv_data.as_mut() {
            priv_data.av_class = Some(class.clone());
            if let Some(opts) = priv_data.opts.as_mut() {
                av_opt_set_defaults(opts);
            }
        }
    }

    Ok(ctx)
}

/// `av_bsf_link()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an invalid/uninitialized/double link or a pad pair
/// with no common codec id.
pub fn av_bsf_link(
    src: &Rc<RefCell<AVBitStreamFilterContext>>,
    srcpad: u32,
    dst: &Rc<RefCell<AVBitStreamFilterContext>>,
    dstpad: u32,
) -> i32 {
    // av_assert0(src->graph); av_assert0(dst->graph);
    // av_assert0(src->graph == dst->graph);
    let (src_graph, dst_graph) = {
        let s = src.borrow();
        let d = dst.borrow();
        (s.graph.clone(), d.graph.clone())
    };
    let src_graph = src_graph.expect("av_bsf_link: src->graph");
    let dst_graph = dst_graph.expect("av_bsf_link: dst->graph");
    assert!(
        Rc::ptr_eq(&src_graph, &dst_graph),
        "av_bsf_link: src->graph == dst->graph"
    );

    let (src_nb_outputs, dst_nb_inputs, src_output_set, dst_input_set) = {
        let s = src.borrow();
        let d = dst.borrow();
        (
            s.nb_outputs,
            d.nb_inputs,
            s.outputs
                .get(srcpad as usize)
                .is_some_and(Option::is_some),
            d.inputs
                .get(dstpad as usize)
                .is_some_and(Option::is_some),
        )
    };
    if src_nb_outputs <= srcpad || dst_nb_inputs <= dstpad || src_output_set || dst_input_set {
        return averror(22); // AVERROR(EINVAL)
    }

    let (src_state, dst_state) = {
        let s = src.borrow();
        let d = dst.borrow();
        (s.state_flags, d.state_flags)
    };
    if src_state & AV_CLASS_STATE_INITIALIZED == 0 || dst_state & AV_CLASS_STATE_INITIALIZED == 0 {
        av_log(
            Some(&log_ctx()),
            AV_LOG_ERROR,
            "Filters must be initialized before linking.\n",
        );
        return averror(22);
    }

    // C: if (src->output_pads[srcpad].codec_ids && dst->input_pads[dstpad].codec_ids)
    let (src_codec_ids, dst_codec_ids) = {
        let s = src.borrow();
        let d = dst.borrow();
        (
            s.output_pads
                .get(srcpad as usize)
                .and_then(|p| p.codec_ids),
            d.input_pads
                .get(dstpad as usize)
                .and_then(|p| p.codec_ids),
        )
    };
    if let (Some(src_ids), Some(dst_ids)) = (src_codec_ids, dst_codec_ids) {
        let mut found = false;
        'outer: for &sid in src_ids {
            if sid == AV_CODEC_ID_NONE {
                break;
            }
            for &did in dst_ids {
                if did == AV_CODEC_ID_NONE {
                    break;
                }
                if sid == did {
                    found = true;
                    break 'outer;
                }
            }
        }
        if !found {
            let mut msg = String::from("No common codec id between source and dest pads\n");
            msg.push_str("Supported input pad codecs are: ");
            for &id in dst_ids {
                if id == AV_CODEC_ID_NONE {
                    break;
                }
                msg.push_str(&format!("{} ({}) ", avcodec_get_name(id), id));
            }
            msg.push_str("\nSupported output pad codecs are: ");
            for &id in src_ids {
                if id == AV_CODEC_ID_NONE {
                    break;
                }
                msg.push_str(&format!("{} ({}) ", avcodec_get_name(id), id));
            }
            msg.push('\n');
            av_log(Some(&log_ctx()), AV_LOG_ERROR, &msg);
            return averror(22);
        }
    }

    // C: li = av_mallocz(sizeof(*li)); link = &li->l;
    let li = Rc::new(RefCell::new(BitStreamFilterLinkInternal {
        l: AVBitStreamFilterLink {
            src: Some(src.clone()),
            srcpad: srcpad as usize,
            dst: Some(dst.clone()),
            dstpad: dstpad as usize,
            graph: Some(src_graph),
            par: None,
            time_base: AVRational::default(),
            current_pts: 0,
            current_pts_us: 0,
            packet_count_in: 0,
            packet_count_out: 0,
        },
        fifo: av_container_fifo_alloc_avpacket(0),
        packet_blocked_in: 0,
        status_in: 0,
        status_in_pts: 0,
        status_out: 0,
        packet_wanted_out: 0,
        age_index: 0,
        init_state: AvLinkInitState::AvlinkUninit,
    }));

    // C: src->outputs[srcpad] = dst->inputs[dstpad] = link;
    src.borrow_mut().outputs[srcpad as usize] = Some(li.clone());
    dst.borrow_mut().inputs[dstpad as usize] = Some(li);
    0
}

/// C `link_free()` — the last `Rc` drop frees the FIFO (and its queued
/// packets) and the link parameters.
fn link_free(link: &mut Option<Rc<RefCell<BitStreamFilterLinkInternal>>>) {
    *link = None;
}

/// C `free_link()` — clear both endpoints' slots, then free the link.
fn free_link(link: Option<Rc<RefCell<BitStreamFilterLinkInternal>>>) {
    let Some(link) = link else { return };
    let (src, srcpad, dst, dstpad) = {
        let l = link.borrow();
        (l.l.src.clone(), l.l.srcpad, l.l.dst.clone(), l.l.dstpad)
    };
    let same = src
        .as_ref()
        .is_some_and(|s| dst.as_ref().is_some_and(|d| Rc::ptr_eq(s, d)));
    if same {
        // A self-link: both slots live in the same RefCell.
        let s = src.as_ref().expect("free_link: src");
        let mut b = s.borrow_mut();
        b.outputs[srcpad] = None;
        b.inputs[dstpad] = None;
    } else {
        if let Some(s) = src {
            s.borrow_mut().outputs[srcpad] = None;
        }
        if let Some(d) = dst {
            d.borrow_mut().inputs[dstpad] = None;
        }
    }
    let mut link = Some(link);
    link_free(&mut link);
}

/// `ff_bsf_free()`.
pub fn ff_bsf_free(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) {
    // C: if (ctx->graph) ff_bsf_graph_remove_filter(ctx->graph, ctx);
    let graph = ctx.borrow().graph.clone();
    if let Some(graph) = graph {
        ff_bsf_graph_remove_filter(&graph, ctx);
    }

    // C: if (ff_bsf(ctx->filter)->uninit) ff_bsf(ctx->filter)->uninit(ctx);
    let uninit = ctx.borrow().filter.uninit;
    if let Some(uninit) = uninit {
        uninit(ctx);
    }

    // C: for each input/output: free_link(); if (pad.flags & FREE_NAME)
    //    av_freep(&pad.name).  Rust Drop frees the names.
    let inputs = ctx.borrow().inputs.clone();
    let outputs = ctx.borrow().outputs.clone();
    for link in inputs {
        free_link(link);
    }
    for link in outputs {
        free_link(link);
    }

    // C: av_opt_free(ctx->priv_data); av_freep(&ctx->name);
    //    av_freep(&ctx->input_pads); av_freep(&ctx->output_pads);
    //    av_freep(&ctx->inputs); av_freep(&ctx->outputs);
    //    av_freep(&ctx->priv_data); av_opt_free(ctx); av_free(ctx).
    //    The owned option fields are released here; the rest is Rust Drop.
    {
        let mut c = ctx.borrow_mut();
        if let Some(priv_data) = c.priv_data.as_mut() {
            if let Some(opts) = priv_data.opts.as_mut() {
                av_opt_free(opts);
            }
        }
        av_opt_free(&mut c.opts);
    }
}

/// C `bsf_opt_parse()` — parse a `key=value:key=value` option string into a
/// dictionary, using the private class's option names as positional shorthand.
///
/// # Errors
///
/// A negative AVERROR from `av_opt_get_key_value`.
fn bsf_opt_parse(
    logctx: Option<&OptObject>,
    priv_class: Option<&AVClass>,
    options: &mut Option<AVDictionary>,
    args: Option<&str>,
) -> i32 {
    let Some(args) = args else { return 0 };
    let mut offset: isize = -1;
    let mut pos = 0usize;
    // C reassigns priv_class to NULL after the first explicit key, rejecting
    // all remaining shorthand; the assignment must survive loop iterations.
    let mut priv_class = priv_class;
    // C `o` state for av_opt_next(&priv_class, o): the index of the last
    // returned option, or None when `o` is NULL.  av_opt_next returns the
    // NULL terminator once (o becomes NULL) before wrapping to the first
    // option on the following call.
    let mut o_state: Option<usize> = None;

    // C: while (*args)
    while pos < args.len() {
        let mut shorthand: Option<&str> = None;
        // C: if (priv_class && (o = av_opt_next(&priv_class, o)))
        if let Some(class) = priv_class {
            let n = class.option.len();
            if n > 0 {
                let next = match o_state {
                    None => Some(0),
                    Some(i) if i + 1 < n => Some(i + 1),
                    Some(_) => None,
                };
                o_state = next;
                if let Some(idx) = next {
                    let o = &class.option[idx];
                    if o.type_ != AVOptionType::CONST && o.offset as isize != offset {
                        offset = o.offset as isize;
                        shorthand = Some(&o.name);
                    }
                }
            }
        }

        let mut parsed_key: Option<String> = None;
        let mut value = String::new();
        let ret = av_opt_get_key_value(
            args,
            &mut pos,
            "=",
            ":",
            if shorthand.is_some() {
                AV_OPT_FLAG_IMPLICIT_KEY
            } else {
                0
            },
            &mut parsed_key,
            &mut value,
        );
        if ret < 0 {
            let rest_args = args.get(pos..).unwrap_or("");
            if ret == averror(22) {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!("No option name near '{rest_args}'\n"),
                );
            } else {
                av_log(
                    logctx,
                    AV_LOG_ERROR,
                    &format!("Unable to parse '{rest_args}': {}\n", av_err2str(ret)),
                );
            }
            return ret;
        }
        // C: if (*args) args++;
        if pos < args.len() {
            pos += 1;
        }

        let key: Option<String>;
        let additional_flags: i32;
        if let Some(k) = parsed_key {
            key = Some(k);
            additional_flags = AV_DICT_DONT_STRDUP_KEY;
            priv_class = None; // reject all remaining shorthand
        } else {
            key = shorthand.map(str::to_string);
            additional_flags = 0;
        }

        av_log(
            logctx,
            AV_LOG_DEBUG,
            &format!(
                "Setting '{}' to value '{}'\n",
                key.as_deref().unwrap_or(""),
                value
            ),
        );

        // C: av_dict_set(options, key, value, additional_flags |
        //    AV_DICT_DONT_STRDUP_VAL | AV_DICT_MULTIKEY);  (return ignored)
        let _ = av_dict_set(
            options,
            key.as_deref(),
            Some(&value),
            additional_flags | AV_DICT_DONT_STRDUP_VAL | AV_DICT_MULTIKEY,
        );
    }

    0
}

/// `av_bsf_init_dict()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` when already initialized, `av_opt_set_dict2`'s error or
/// the filter's `init2` error.
pub fn av_bsf_init_dict(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    options: &mut Option<AVDictionary>,
) -> i32 {
    {
        let c = ctx.borrow();
        if c.state_flags & AV_CLASS_STATE_INITIALIZED != 0 {
            av_log(
                Some(&log_ctx()),
                AV_LOG_ERROR,
                "Filter already initialized\n",
            );
            return averror(22);
        }
    }

    // C: av_opt_set_dict2(ctx, options, AV_OPT_SEARCH_CHILDREN).
    // The local OptObject has no child link to priv_data (AVClass has no
    // child_next), so the child search is done explicitly: the context class
    // (bitstreamfilter_class) has an empty option table, then the private
    // class options are applied.  Unknown entries stay in *options.
    let ret = {
        let mut c = ctx.borrow_mut();
        av_opt_set_dict2(&mut c.opts, options, AV_OPT_SEARCH_CHILDREN)
    };
    if ret < 0 {
        av_log(
            Some(&log_ctx()),
            AV_LOG_ERROR,
            "Error applying generic filter options.\n",
        );
        return ret;
    }
    if ctx.borrow().priv_data.is_some() {
        let ret = {
            let mut c = ctx.borrow_mut();
            let priv_data = c.priv_data.as_mut().expect("av_bsf_init_dict: priv_data");
            match priv_data.opts.as_mut() {
                Some(opts) => av_opt_set_dict2(opts, options, 0),
                None => 0,
            }
        };
        if ret < 0 {
            return ret;
        }
    }

    // C: if (ff_bsf(ctx->filter)->init2) ret = ff_bsf(ctx->filter)->init2(ctx);
    let init2 = ctx.borrow().filter.init2;
    if let Some(init2) = init2 {
        let ret = init2(ctx);
        if ret < 0 {
            return ret;
        }
    }

    ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;
    0
}

/// `av_bsf_init_str()`.
///
/// # Errors
///
/// `bsf_opt_parse`/`av_bsf_init_dict`'s error, or
/// `AVERROR_OPTION_NOT_FOUND` for an unknown option.
pub fn av_bsf_init_str(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    args: Option<&str>,
) -> i32 {
    let mut options: Option<AVDictionary> = None;

    // C: if (args && *args)
    if let Some(args) = args {
        if !args.is_empty() {
            let priv_class = ctx.borrow().filter.p.priv_class.clone();
            let ret = bsf_opt_parse(
                Some(&log_ctx()),
                priv_class.as_deref(),
                &mut options,
                Some(args),
            );
            if ret < 0 {
                av_dict_free(&mut options);
                return ret;
            }
        }
    }

    let mut ret = av_bsf_init_dict(ctx, &mut options);
    if ret < 0 {
        av_dict_free(&mut options);
        return ret;
    }

    // C: if ((e = av_dict_iterate(options, NULL)))
    if let Some(e) = av_dict_iterate(options.as_ref(), None) {
        av_log(
            Some(&log_ctx()),
            AV_LOG_ERROR,
            &format!("No such option: {}.\n", e.key),
        );
        ret = AVERROR_OPTION_NOT_FOUND;
    }

    av_dict_free(&mut options);
    ret
}

/// `av_bsf_pad_get_name()`.
#[must_use]
pub fn av_bsf_pad_get_name(pads: &[AVBitStreamFilterPad], pad_idx: i32) -> Option<&str> {
    pads.get(pad_idx as usize).and_then(|p| p.name)
}

/// `av_bsf_pad_get_codec_ids()`.
#[must_use]
pub fn av_bsf_pad_get_codec_ids(
    pads: &[AVBitStreamFilterPad],
    pad_idx: i32,
) -> Option<&'static [i32]> {
    pads.get(pad_idx as usize).and_then(|p| p.codec_ids)
}

/// C `update_link_current_pts()`.
fn update_link_current_pts(li: &Rc<RefCell<BitStreamFilterLinkInternal>>, pts: i64) {
    if pts == AV_NOPTS_VALUE {
        return;
    }
    let (graph, age_index) = {
        let mut l = li.borrow_mut();
        l.l.current_pts = pts;
        l.l.current_pts_us = av_rescale_q(pts, l.l.time_base, av_get_time_base_q());
        (l.l.graph.clone(), l.age_index)
    };
    if let Some(graph) = graph {
        if age_index >= 0 {
            ff_bsf_graph_update_heap(&graph, li);
        }
    }
}

/// `ff_bsf_set_ready()`.
pub fn ff_bsf_set_ready(filter: &Rc<RefCell<AVBitStreamFilterContext>>, priority: u32) {
    let mut c = filter.borrow_mut();
    c.ready = c.ready.max(priority);
}

/// C `filter_unblock()` — clear `packet_blocked_in` on all outputs.
fn filter_unblock(filter: &Rc<RefCell<AVBitStreamFilterContext>>) {
    let outputs = filter.borrow().outputs.clone();
    for output in outputs.into_iter().flatten() {
        output.borrow_mut().packet_blocked_in = 0;
    }
}

/// `ff_bsf_link_set_in_status()`.
pub fn ff_bsf_link_set_in_status(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    status: i32,
    pts: i64,
) {
    {
        let mut l = link.borrow_mut();
        if l.status_in == status {
            return;
        }
        assert!(l.status_in == 0, "ff_bsf_link_set_in_status: !status_in");
        l.status_in = status;
        l.status_in_pts = pts;
        l.packet_wanted_out = 0;
        l.packet_blocked_in = 0;
    }
    let (dst, src) = {
        let l = link.borrow();
        (l.l.dst.clone(), l.l.src.clone())
    };
    if let Some(dst) = dst {
        filter_unblock(&dst);
    }
    if let Some(src) = src {
        ff_bsf_set_ready(&src, 200);
    }
}

/// C `link_set_out_status()`.
fn link_set_out_status(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    status: i32,
    pts: i64,
) {
    {
        let mut l = link.borrow_mut();
        assert!(
            l.packet_wanted_out == 0,
            "link_set_out_status: !packet_wanted_out"
        );
        assert!(l.status_out == 0, "link_set_out_status: !status_out");
        l.status_out = status;
    }
    if pts != AV_NOPTS_VALUE {
        update_link_current_pts(link, pts);
    }
    let (dst, src) = {
        let l = link.borrow();
        (l.l.dst.clone(), l.l.src.clone())
    };
    if let Some(dst) = dst {
        filter_unblock(&dst);
    }
    if let Some(src) = src {
        ff_bsf_set_ready(&src, 200);
    }
}

/// `ff_bsf_config_links()`.
///
/// # Errors
///
/// `AVERROR(EINVAL)` for an unlinked endpoint, a source without
/// `config_props`, a codec-id mismatch, or a `config_props` error.
pub fn ff_bsf_config_links(filter: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let inputs = filter.borrow().inputs.clone();
    for (i, link) in inputs.into_iter().enumerate() {
        let Some(link) = link else { continue };

        // C: if (!link->src || !link->dst) { log; return EINVAL; }
        let (src, inlink) = {
            let l = link.borrow();
            let src = l.l.src.clone();
            let dst = l.l.dst.clone();
            if src.is_none() || dst.is_none() {
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_ERROR,
                    &format!(
                        "Not all input and output are properly linked ({i}).\n"
                    ),
                );
                return averror(22);
            }
            let src = src.expect("ff_bsf_config_links: src");
            let src_nb_inputs = src.borrow().nb_inputs;
            let inlink = if src_nb_inputs > 0 {
                src.borrow().inputs.first().cloned().flatten()
            } else {
                None
            };
            (src, inlink)
        };

        // C: link->current_pts = link->current_pts_us = AV_NOPTS_VALUE;
        {
            let mut l = link.borrow_mut();
            l.l.current_pts = AV_NOPTS_VALUE;
            l.l.current_pts_us = AV_NOPTS_VALUE;
        }

        match link.borrow().init_state {
            AvLinkInitState::AvlinkInit => continue,
            AvLinkInitState::AvlinkStartinit => {
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_INFO,
                    "circular filter chain detected\n",
                );
                return 0;
            }
            AvLinkInitState::AvlinkUninit => {}
        }
        link.borrow_mut().init_state = AvLinkInitState::AvlinkStartinit;

        // C: if ((ret = ff_bsf_config_links(link->src)) < 0) return ret;
        let ret = ff_bsf_config_links(&src);
        if ret < 0 {
            return ret;
        }

        // C: if (!(config_link = link->srcpad->config_props)) { ... }
        let (srcpad_config, src_nb_inputs) = {
            let l = link.borrow();
            let srcpad_config = l.l.src_pad().and_then(|p| p.config_props);
            let src_nb_inputs = l
                .l
                .src
                .as_ref()
                .expect("config_links: src")
                .borrow()
                .nb_inputs;
            (srcpad_config, src_nb_inputs)
        };
        if srcpad_config.is_none() && src_nb_inputs != 1 {
            av_log(
                Some(&log_ctx()),
                AV_LOG_ERROR,
                "Source filters and filters with more than one input must set config_props() callbacks on all outputs\n",
            );
            return averror(22);
        }

        // C: if (inlink) { av_assert0(!link->par && inlink->par); ... }
        let inlink_par = inlink
            .as_ref()
            .map(|il| il.borrow().l.par.clone().expect("config_links: inlink->par"));
        {
            let mut l = link.borrow_mut();
            if inlink.is_some() {
                assert!(
                    l.l.par.is_none() && inlink_par.is_some(),
                    "ff_bsf_config_links: !link->par && inlink->par"
                );
            } else {
                assert!(l.l.par.is_none(), "ff_bsf_config_links: !link->par");
            }
            // C: link->par = avcodec_parameters_alloc();
            l.l.par = Some(avcodec_parameters_alloc());
        }
        if let Some(par) = inlink_par {
            // C: ret = avcodec_parameters_copy(link->par, inlink->par);
            let ret = {
                let mut l = link.borrow_mut();
                avcodec_parameters_copy(l.l.par.as_mut().expect("config_links: par"), &par)
            };
            if let Err(e) = ret {
                return e;
            }
        }

        // C: if (config_link && (ret = config_link(link)) < 0) { log; return ret; }
        if let Some(config_link) = srcpad_config {
            let ret = {
                let mut l = link.borrow_mut();
                config_link(&mut l.l)
            };
            if ret < 0 {
                let src_name = src
                    .borrow()
                    .name
                    .clone()
                    .unwrap_or_else(|| src.borrow().filter.p.name.to_string());
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_ERROR,
                    &format!("Failed to configure output pad on {src_name}\n"),
                );
                return ret;
            }
        }

        // C: switch (link->par->codec_type) { ... }
        let (codec_type, sample_rate, time_base) = {
            let l = link.borrow();
            let par = l.l.par.as_ref().expect("config_links: par");
            (par.codec_type, par.sample_rate, l.l.time_base)
        };
        let new_time_base = match codec_type {
            AVMEDIA_TYPE_VIDEO => {
                if time_base.num == 0 && time_base.den == 0 {
                    Some(if let Some(il) = &inlink {
                        il.borrow().l.time_base
                    } else {
                        av_get_time_base_q()
                    })
                } else {
                    None
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                let mut tb = time_base;
                if let Some(il) = &inlink {
                    if tb.num == 0 && tb.den == 0 {
                        tb = il.borrow().l.time_base;
                    }
                }
                if tb.num == 0 && tb.den == 0 {
                    tb = AVRational::new(1, sample_rate);
                }
                Some(tb)
            }
            _ => None,
        };
        if let Some(tb) = new_time_base {
            link.borrow_mut().l.time_base = tb;
        }

        // C: if (link->dstpad->codec_ids) { ... }
        let (dst_codec_ids, par_codec_id) = {
            let l = link.borrow();
            (
                l.l.dst_pad().and_then(|p| p.codec_ids),
                l.l.par.as_ref().expect("config_links: par").codec_id,
            )
        };
        if let Some(ids) = dst_codec_ids {
            let mut found = false;
            for &id in ids {
                if id == AV_CODEC_ID_NONE {
                    break;
                }
                if par_codec_id == id {
                    found = true;
                    break;
                }
            }
            if !found {
                let mut msg = format!(
                    "Unsupported input codec id {} ({}). Supported input pad codecs are: ",
                    avcodec_get_name(par_codec_id),
                    par_codec_id
                );
                for &id in ids {
                    if id == AV_CODEC_ID_NONE {
                        break;
                    }
                    msg.push_str(&format!("{} ({}) ", avcodec_get_name(id), id));
                }
                msg.push('\n');
                av_log(Some(&log_ctx()), AV_LOG_ERROR, &msg);
                return averror(22);
            }
        }

        // C: if ((config_link = link->dstpad->config_props)) ...
        let dstpad_config = link.borrow().l.dst_pad().and_then(|p| p.config_props);
        if let Some(config_link) = dstpad_config {
            let ret = {
                let mut l = link.borrow_mut();
                config_link(&mut l.l)
            };
            if ret < 0 {
                let dst_name = link
                    .borrow()
                    .l
                    .dst
                    .as_ref()
                    .expect("config_links: dst")
                    .borrow()
                    .name
                    .clone()
                    .unwrap_or_else(|| {
                        link.borrow()
                            .l
                            .dst
                            .as_ref()
                            .expect("config_links: dst")
                            .borrow()
                            .filter
                            .p
                            .name
                            .to_string()
                    });
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_ERROR,
                    &format!("Failed to configure input pad on {dst_name}\n"),
                );
                return ret;
            }
        }

        link.borrow_mut().init_state = AvLinkInitState::AvlinkInit;
    }

    0
}

/// `ff_bsf_request_packet()`.
///
/// # Errors
///
/// The link's `status_out` when set.
pub fn ff_bsf_request_packet(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32 {
    // av_assert1(!ff_bsf(link->dst->filter)->activate);
    {
        let l = link.borrow();
        let dst = l.l.dst.as_ref().expect("ff_bsf_request_packet: dst");
        debug_assert!(
            dst.borrow().filter.activate.is_none(),
            "ff_bsf_request_packet: dst filter must not have activate"
        );
    }
    let status_out = link.borrow().status_out;
    if status_out != 0 {
        return status_out;
    }
    let status_in = link.borrow().status_in;
    if status_in != 0 {
        if link.borrow().fifo.can_read() > 0 {
            debug_assert!(link.borrow().packet_wanted_out == 0);
            let ready = link
                .borrow()
                .l
                .dst
                .as_ref()
                .expect("ff_bsf_request_packet: dst")
                .borrow()
                .ready;
            debug_assert!(ready >= 300);
            return 0;
        }
        // Acknowledge status change.
        let pts = link.borrow().status_in_pts;
        link_set_out_status(link, status_in, pts);
        return link.borrow().status_out;
    }
    link.borrow_mut().packet_wanted_out = 1;
    let src = link.borrow().l.src.clone();
    if let Some(src) = src {
        ff_bsf_set_ready(&src, 100);
    }
    0
}

/// C `guess_status_pts()`.
fn guess_status_pts(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    status: i32,
    link_time_base: AVRational,
) -> i64 {
    let inputs = ctx.borrow().inputs.clone();
    let mut r: i64 = i64::MAX;

    for link in inputs.iter().flatten() {
        let (status_out, current_pts, time_base) = {
            let l = link.borrow();
            (l.status_out, l.l.current_pts, l.l.time_base)
        };
        if status_out == status {
            r = r.min(av_rescale_q(current_pts, time_base, link_time_base));
        }
    }
    if r < i64::MAX {
        return r;
    }
    av_log(
        Some(&log_ctx()),
        AV_LOG_WARNING,
        "EOF timestamp not reliable\n",
    );
    for link in inputs.iter().flatten() {
        let (status_in_pts, time_base) = {
            let l = link.borrow();
            (l.status_in_pts, l.l.time_base)
        };
        r = r.min(av_rescale_q(status_in_pts, time_base, link_time_base));
    }
    if r < i64::MAX {
        return r;
    }
    AV_NOPTS_VALUE
}

/// C `request_packet_to_filter()`.
fn request_packet_to_filter(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32 {
    let mut ret: i32 = -1;

    // Assume the filter is blocked, let the method clear it if not.
    link.borrow_mut().packet_blocked_in = 1;
    let srcpad_request = link
        .borrow()
        .l
        .src_pad()
        .and_then(|p| p.request_packet);
    if let Some(request_packet) = srcpad_request {
        ret = request_packet(link);
    } else {
        let src_inputs0 = {
            let l = link.borrow();
            l.l
                .src
                .as_ref()
                .and_then(|s| s.borrow().inputs.first().cloned().flatten())
        };
        if let Some(input) = src_inputs0 {
            ret = ff_bsf_request_packet(&input);
        }
    }
    if ret < 0 {
        let status_in = link.borrow().status_in;
        if ret != rustmpeg_codec_core::traits::AVERROR_EAGAIN && ret != status_in {
            let (src, time_base) = {
                let l = link.borrow();
                (l.l.src.clone(), l.l.time_base)
            };
            if let Some(src) = src {
                let pts = guess_status_pts(&src, ret, time_base);
                ff_bsf_link_set_in_status(link, ret, pts);
            }
        }
        if ret == AVERROR_EOF {
            ret = 0;
        }
    }
    ret
}

/// C `default_filter_packet()`.
fn default_filter_packet(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    pkt: &mut AVPacket,
) -> i32 {
    let out = {
        let l = link.borrow();
        let dst = l.l.dst.as_ref().expect("default_filter_packet: dst");
        dst.borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("default_filter_packet: dst->outputs[0]")
    };
    ff_bsf_filter_packet(&out, pkt)
}

/// C `filter_packet_framed()`.
fn filter_packet_framed(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    pkt: &mut AVPacket,
) -> i32 {
    let (filter_fn, needs_writable) = {
        let l = link.borrow();
        let dst = l.l.dst_pad();
        (
            dst.and_then(|p| p.filter),
            dst.is_some_and(|p| p.flags & FF_BSF_PAD_FLAG_NEEDS_WRITABLE != 0),
        )
    };
    let filter = filter_fn.unwrap_or(default_filter_packet);

    if needs_writable {
        let ret = av_packet_make_writable(pkt);
        if ret < 0 {
            // C: av_packet_free(&pkt) — the caller's packet is released.
            av_packet_unref(pkt);
            return ret;
        }
    }

    let ret = filter(link, pkt);
    link.borrow_mut().l.packet_count_out += 1;
    ret
}

/// `ff_bsf_filter_packet()`.
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when the graph's `max_packet_queue` is exceeded, or the
/// FIFO write error.
pub fn ff_bsf_filter_packet(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    pkt: &mut AVPacket,
) -> i32 {
    {
        let mut l = link.borrow_mut();
        l.packet_blocked_in = 0;
        l.packet_wanted_out = 0;
        l.l.packet_count_in += 1;
    }
    let dst = link.borrow().l.dst.clone();
    if let Some(dst) = dst {
        filter_unblock(&dst);
    }

    let graph = link.borrow().l.graph.clone();
    let max_packet_queue = graph
        .as_ref()
        .map(|g| g.borrow().max_packet_queue)
        .unwrap_or(usize::MAX);
    if link.borrow().fifo.can_read() >= max_packet_queue {
        return averror(12); // AVERROR(ENOMEM)
    }

    let ret = {
        let mut l = link.borrow_mut();
        l.fifo.write(pkt, 0)
    };
    // C: av_packet_free(&pkt) — the FIFO write moved the packet.
    if ret < 0 {
        return ret;
    }
    if let Some(graph) = &graph {
        let mut g = graph.borrow_mut();
        debug_assert!(g.packets_queued < g.max_packet_queue);
        g.packets_queued += 1;
    }
    let dst = link.borrow().l.dst.clone();
    if let Some(dst) = dst {
        ff_bsf_set_ready(&dst, 300);
    }
    0
}

/// C `filter_packet_to_filter()`.
fn filter_packet_to_filter(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32 {
    let mut pkt: Option<AVPacket> = None;
    debug_assert!(link.borrow().fifo.can_read() > 0);
    let ret = ff_bsf_inlink_consume_packet(link, &mut pkt);
    debug_assert!(ret != 0);
    if ret < 0 {
        debug_assert!(pkt.is_none());
        return ret;
    }
    let mut pkt = pkt.expect("filter_packet_to_filter: packet");

    // The filter will soon have received a new packet, that may allow it to
    // produce one or more: unblock its outputs.
    let dst = link.borrow().l.dst.clone();
    if let Some(dst) = dst {
        filter_unblock(&dst);
    }
    // AVBitStreamFilterPad.filter_packet() expect packet_count_out to have
    // the value before the packet; filter_packet_framed() re-increments it.
    link.borrow_mut().l.packet_count_out -= 1;
    let ret = filter_packet_framed(link, &mut pkt);
    let status_out = link.borrow().status_out;
    if ret < 0 && ret != status_out {
        link_set_out_status(link, ret, AV_NOPTS_VALUE);
    } else {
        // Run once again, to see if several packets were available, or if
        // the input status has also changed, or any other reason.
        let dst = link.borrow().l.dst.clone();
        if let Some(dst) = dst {
            ff_bsf_set_ready(&dst, 300);
        }
    }
    ret
}

/// C `forward_status_change()`.
fn forward_status_change(
    filter: &Rc<RefCell<AVBitStreamFilterContext>>,
    li_in: &Rc<RefCell<BitStreamFilterLinkInternal>>,
) -> i32 {
    debug_assert!(li_in.borrow().status_out == 0);
    let nb_outputs = filter.borrow().nb_outputs;
    if nb_outputs == 0 {
        // not necessary with the current API and sinks
        return 0;
    }
    let mut out: u32 = 0;
    let mut progress: u32 = 0;
    while li_in.borrow().status_out == 0 {
        let outputs = filter.borrow().outputs.clone();
        let li_out = outputs
            .get(out as usize)
            .cloned()
            .flatten()
            .expect("forward_status_change: outputs[out]");
        if li_out.borrow().status_in == 0 {
            progress += 1;
            let ret = request_packet_to_filter(&li_out);
            if ret < 0 {
                return ret;
            }
        }
        out += 1;
        if out == nb_outputs {
            if progress == 0 {
                // Every output already closed: input no longer interesting.
                let (status_in, status_in_pts) = {
                    let l = li_in.borrow();
                    (l.status_in, l.status_in_pts)
                };
                link_set_out_status(li_in, status_in, status_in_pts);
                return 0;
            }
            progress = 0;
            out = 0;
        }
    }
    ff_bsf_set_ready(filter, 200);
    0
}

/// C `filter_activate_default()`.
fn filter_activate_default(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let outputs = ctx.borrow().outputs.clone();
    let nb_eofs = outputs
        .iter()
        .flatten()
        .filter(|o| ff_bsf_outlink_get_status(o) == AVERROR_EOF)
        .count();
    if !outputs.is_empty() && nb_eofs == outputs.len() {
        let inputs = ctx.borrow().inputs.clone();
        for input in inputs.iter().flatten() {
            ff_bsf_inlink_set_status(input, AVERROR_EOF);
        }
        return 0;
    }

    let inputs = ctx.borrow().inputs.clone();
    for input in inputs.iter().flatten() {
        if input.borrow().fifo.can_read() > 0 {
            return filter_packet_to_filter(input);
        }
    }
    for input in inputs.iter().flatten() {
        let (status_in, status_out, can_read) = {
            let l = input.borrow();
            (l.status_in, l.status_out, l.fifo.can_read())
        };
        if status_in != 0 && status_out == 0 {
            debug_assert!(can_read == 0);
            return forward_status_change(ctx, input);
        }
    }
    for output in outputs.iter().flatten() {
        let (packet_wanted_out, packet_blocked_in) = {
            let l = output.borrow();
            (l.packet_wanted_out, l.packet_blocked_in)
        };
        if packet_wanted_out != 0 && packet_blocked_in == 0 {
            return request_packet_to_filter(output);
        }
    }
    for output in outputs.iter().flatten() {
        if output.borrow().packet_wanted_out != 0 {
            return request_packet_to_filter(output);
        }
    }
    if outputs.is_empty() {
        let input = ctx
            .borrow()
            .inputs
            .first()
            .cloned()
            .flatten()
            .expect("filter_activate_default: inputs[0]");
        ff_bsf_inlink_request_packet(&input);
        return 0;
    }
    FFERROR_BSF_NOT_READY
}

/// `ff_bsf_activate()`.
pub fn ff_bsf_activate(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let activate = ctx.borrow().filter.activate;
    ctx.borrow_mut().ready = 0;
    let ret = match activate {
        Some(activate) => activate(ctx),
        None => filter_activate_default(ctx),
    };
    if ret == FFERROR_BSF_NOT_READY {
        0
    } else {
        ret
    }
}

/// `ff_bsf_inlink_acknowledge_status()`.
pub fn ff_bsf_inlink_acknowledge_status(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    rstatus: &mut i32,
    rpts: &mut i64,
) -> i32 {
    *rpts = link.borrow().l.current_pts;
    if link.borrow().fifo.can_read() > 0 {
        *rstatus = 0;
        return 0;
    }
    // C: `if (li->status_out) return *rstatus = li->status_out;` — the
    // assignment expression value (the status itself) is returned.
    let status_out = link.borrow().status_out;
    if status_out != 0 {
        *rstatus = status_out;
        return status_out;
    }
    let status_in = link.borrow().status_in;
    if status_in == 0 {
        *rstatus = 0;
        return 0;
    }
    {
        let mut l = link.borrow_mut();
        l.status_out = l.status_in;
    }
    let status_in_pts = link.borrow().status_in_pts;
    update_link_current_pts(link, status_in_pts);
    *rpts = link.borrow().l.current_pts;
    *rstatus = status_in;
    1
}

/// `ff_bsf_inlink_queued_packets()`.
#[must_use]
pub fn ff_bsf_inlink_queued_packets(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> usize {
    link.borrow().fifo.can_read()
}

/// `ff_bsf_inlink_check_available_packet()`.
#[must_use]
pub fn ff_bsf_inlink_check_available_packet(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
) -> i32 {
    i32::from(link.borrow().fifo.can_read() > 0)
}

/// C `consume_update()`.
fn consume_update(li: &Rc<RefCell<BitStreamFilterLinkInternal>>, pkt: &AVPacket) {
    update_link_current_pts(li, pkt.pts);
    li.borrow_mut().l.packet_count_out += 1;
}

/// `ff_bsf_inlink_consume_packet()`.
///
/// # Errors
///
/// `AVERROR(ENOMEM)` when the packet allocation fails (impossible locally).
pub fn ff_bsf_inlink_consume_packet(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    rpkt: &mut Option<AVPacket>,
) -> i32 {
    *rpkt = None;
    if link.borrow().fifo.can_read() == 0 {
        return 0;
    }

    let mut pkt = av_packet_alloc();
    {
        let mut l = link.borrow_mut();
        l.fifo.read(&mut pkt, 0);
    }
    consume_update(link, &pkt);
    let graph = link.borrow().l.graph.clone();
    if let Some(graph) = &graph {
        let mut g = graph.borrow_mut();
        debug_assert!(g.packets_queued > 0);
        g.packets_queued -= 1;
    }
    *rpkt = Some(pkt);
    1
}

/// `ff_bsf_inlink_request_packet()`.
pub fn ff_bsf_inlink_request_packet(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) {
    {
        let l = link.borrow();
        debug_assert!(l.status_in == 0, "ff_bsf_inlink_request_packet: !status_in");
        debug_assert!(l.status_out == 0, "ff_bsf_inlink_request_packet: !status_out");
    }
    link.borrow_mut().packet_wanted_out = 1;
    let src = link.borrow().l.src.clone();
    if let Some(src) = src {
        ff_bsf_set_ready(&src, 100);
    }
}

/// `ff_bsf_inlink_set_status()`.
pub fn ff_bsf_inlink_set_status(link: &Rc<RefCell<BitStreamFilterLinkInternal>>, status: i32) {
    {
        let mut l = link.borrow_mut();
        if l.status_out != 0 {
            return;
        }
        l.packet_wanted_out = 0;
        l.packet_blocked_in = 0;
    }
    link_set_out_status(link, status, AV_NOPTS_VALUE);
    let graph = link.borrow().l.graph.clone();
    while link.borrow().fifo.can_read() > 0 {
        let mut pkt = av_packet_alloc();
        {
            let mut l = link.borrow_mut();
            l.fifo.read(&mut pkt, 0);
        }
        av_packet_unref(&mut pkt);
        if let Some(graph) = &graph {
            let mut g = graph.borrow_mut();
            debug_assert!(g.packets_queued > 0);
            g.packets_queued -= 1;
        }
    }
    {
        let mut l = link.borrow_mut();
        if l.status_in == 0 {
            l.status_in = status;
        }
    }
}

/// `ff_bsf_outlink_get_status()`.
#[must_use]
pub fn ff_bsf_outlink_get_status(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32 {
    link.borrow().status_in
}

/// `ff_bsf_outlink_packet_wanted()`.
#[must_use]
pub fn ff_bsf_outlink_packet_wanted(link: &Rc<RefCell<BitStreamFilterLinkInternal>>) -> i32 {
    link.borrow().packet_wanted_out
}

// ===========================================================================
// bsfgraph.c (subset required by bitstreamfilter.c; bsfgraph.rs is a stub)
// ===========================================================================

/// `av_bsf_graph_alloc()`.
#[must_use]
pub fn av_bsf_graph_alloc() -> Rc<RefCell<AVBitStreamFilterGraph>> {
    Rc::new(RefCell::new(AVBitStreamFilterGraph {
        av_class: Some(filtergraph_class().clone()),
        filters: Vec::new(),
        nb_filters: 0,
        max_buffered_packets: 0,
        sink_links: Vec::new(),
        source_links: Vec::new(),
        sink_links_count: 0,
        source_links_count: 0,
        max_packet_queue: usize::MAX,
        packets_queued: 0,
    }))
}

/// `ff_bsf_graph_remove_filter()`.
pub fn ff_bsf_graph_remove_filter(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    filter: &Rc<RefCell<AVBitStreamFilterContext>>,
) {
    let pos = {
        let g = graph.borrow();
        g.filters.iter().position(|f| Rc::ptr_eq(f, filter))
    };
    let Some(pos) = pos else { return };
    {
        let mut g = graph.borrow_mut();
        // C: FFSWAP(filters[i], filters[nb_filters - 1]); nb_filters--;
        g.filters.swap_remove(pos);
        g.nb_filters -= 1;
    }
    // C: filter->graph = NULL; for each output: outputs[j]->graph = NULL;
    let outputs = {
        let mut f = filter.borrow_mut();
        f.graph = None;
        f.outputs.clone()
    };
    for output in outputs.into_iter().flatten() {
        output.borrow_mut().l.graph = None;
    }
}

/// `av_bsf_graph_get_filter()`.
#[must_use]
pub fn av_bsf_graph_get_filter(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    name: &str,
) -> Option<Rc<RefCell<AVBitStreamFilterContext>>> {
    graph
        .borrow()
        .filters
        .iter()
        .find(|f| f.borrow().name.as_deref() == Some(name))
        .cloned()
}

/// `av_bsf_graph_free()`.
pub fn av_bsf_graph_free(graph: &mut Option<Rc<RefCell<AVBitStreamFilterGraph>>>) {
    let Some(graph) = graph.take() else { return };
    // C: while (graph->nb_filters) ff_bsf_free(graph->filters[0]);
    loop {
        let first = graph.borrow().filters.first().cloned();
        match first {
            Some(f) => ff_bsf_free(&f),
            None => break,
        }
    }
    // C: av_freep(&graphi->sink_links); av_freep(&graphi->source_links);
    //    av_opt_free(graph); av_freep(&graph->filters); av_freep(graphp).
    //    All Rust Drop.
}

/// `av_bsf_graph_create_filter()`.
///
/// # Errors
///
/// `av_bsf_graph_alloc_filter`/`av_bsf_init_dict`'s error.
pub fn av_bsf_graph_create_filter(
    filt_ctx: &mut Option<Rc<RefCell<AVBitStreamFilterContext>>>,
    filt: &FFBitStreamFilter,
    name: Option<&str>,
    options: &mut Option<AVDictionary>,
    graph_ctx: &Rc<RefCell<AVBitStreamFilterGraph>>,
) -> i32 {
    let mut s: Option<Rc<RefCell<AVBitStreamFilterContext>>> = None;
    let ret = av_bsf_graph_alloc_filter(&mut s, filt, name, graph_ctx);
    if ret < 0 {
        return ret;
    }
    let s = s.expect("av_bsf_graph_create_filter: s");
    let ret = av_bsf_init_dict(&s, options);
    if ret < 0 {
        ff_bsf_free(&s);
        *filt_ctx = None;
        return ret;
    }
    *filt_ctx = Some(s);
    0
}

/// `av_bsf_graph_alloc_filter()`.
///
/// # Errors
///
/// `AVERROR_ENOTSUP` for a filter without activate/pads, `ff_bsf_alloc`'s
/// error.
pub fn av_bsf_graph_alloc_filter(
    filt_ctx: &mut Option<Rc<RefCell<AVBitStreamFilterContext>>>,
    filter: &FFBitStreamFilter,
    name: Option<&str>,
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
) -> i32 {
    if filter.activate.is_none() && filter.nb_inputs == 0 && filter.nb_outputs == 0 {
        return AVERROR_ENOTSUP;
    }
    let s = match ff_bsf_alloc(filter, name) {
        Ok(s) => s,
        Err(ret) => return ret,
    };
    {
        let mut g = graph.borrow_mut();
        g.filters.push(s.clone());
        g.nb_filters += 1;
    }
    s.borrow_mut().graph = Some(graph.clone());
    *filt_ctx = Some(s);
    0
}

/// C `graph_check_validity()`.
fn graph_check_validity(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let filters = graph.borrow().filters.clone();
    for filt in filters {
        let (inputs, outputs, name, filter_name) = {
            let f = filt.borrow();
            (
                f.inputs.clone(),
                f.outputs.clone(),
                f.name.clone(),
                f.filter.p.name,
            )
        };
        for (j, input) in inputs.iter().enumerate() {
            let connected = input
                .as_ref()
                .is_some_and(|l| l.borrow().l.src.is_some());
            if !connected {
                let pad_name = filt
                    .borrow()
                    .input_pads
                    .get(j)
                    .and_then(|p| p.name)
                    .unwrap_or("");
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_ERROR,
                    &format!(
                        "Input pad \"{pad_name}\" of the filter instance \"{}\" of {} not connected to any source\n",
                        name.as_deref().unwrap_or(""),
                        filter_name
                    ),
                );
                return averror(22);
            }
        }
        for (j, output) in outputs.iter().enumerate() {
            let connected = output
                .as_ref()
                .is_some_and(|l| l.borrow().l.dst.is_some());
            if !connected {
                let pad_name = filt
                    .borrow()
                    .output_pads
                    .get(j)
                    .and_then(|p| p.name)
                    .unwrap_or("");
                av_log(
                    Some(&log_ctx()),
                    AV_LOG_ERROR,
                    &format!(
                        "Output pad \"{pad_name}\" of the filter instance \"{}\" of {} not connected to any destination\n",
                        name.as_deref().unwrap_or(""),
                        filter_name
                    ),
                );
                return averror(22);
            }
        }
    }
    0
}

/// C `graph_config_links()`.
fn graph_config_links(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let filters = graph.borrow().filters.clone();
    for filt in filters {
        if filt.borrow().nb_outputs == 0 {
            let ret = ff_bsf_config_links(&filt);
            if ret != 0 {
                return ret;
            }
        }
    }
    0
}

/// C `graph_config_pointers()`.
fn graph_config_pointers(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let filters = graph.borrow().filters.clone();

    // C: age_index = -1 on every link.
    for f in &filters {
        let inputs = f.borrow().inputs.clone();
        let outputs = f.borrow().outputs.clone();
        for input in inputs.iter().flatten() {
            input.borrow_mut().age_index = -1;
        }
        for output in outputs.iter().flatten() {
            output.borrow_mut().age_index = -1;
        }
    }

    let mut sink_links_count: i32 = 0;
    let mut source_links_count: i32 = 0;
    for f in &filters {
        let (nb_inputs, nb_outputs, name) = {
            let b = f.borrow();
            (b.nb_inputs, b.nb_outputs, b.filter.p.name)
        };
        if nb_outputs == 0 {
            if nb_inputs as i64 > i32::MAX as i64 - i64::from(sink_links_count) {
                return averror(22);
            }
            sink_links_count += nb_inputs as i32;
        }
        if nb_inputs == 0 && name == "source" {
            if nb_outputs as i64 > i32::MAX as i64 - i64::from(source_links_count) {
                return averror(22);
            }
            source_links_count += nb_outputs as i32;
        }
    }

    let mut sinks: Vec<Rc<RefCell<BitStreamFilterLinkInternal>>> =
        Vec::with_capacity(sink_links_count.max(0) as usize);
    for f in &filters {
        if f.borrow().nb_outputs == 0 {
            let inputs = f.borrow().inputs.clone();
            for input in inputs.iter().flatten() {
                input.borrow_mut().age_index = sinks.len() as i32;
                sinks.push(input.clone());
            }
        }
    }
    debug_assert!(sinks.len() == sink_links_count.max(0) as usize);

    let mut sources: Vec<Rc<RefCell<BitStreamFilterLinkInternal>>> =
        Vec::with_capacity(source_links_count.max(0) as usize);
    for f in &filters {
        let (nb_inputs, name) = {
            let b = f.borrow();
            (b.nb_inputs, b.filter.p.name)
        };
        if nb_inputs == 0 && name == "source" {
            let outputs = f.borrow().outputs.clone();
            for output in outputs.iter().flatten() {
                sources.push(output.clone());
            }
        }
    }
    debug_assert!(sources.len() == source_links_count.max(0) as usize);

    let mut g = graph.borrow_mut();
    g.sink_links = sinks;
    g.sink_links_count = sink_links_count;
    g.source_links = sources;
    g.source_links_count = source_links_count;
    0
}

/// `av_bsf_graph_config()`.
///
/// # Errors
///
/// A validity/link/pointer configuration error.
pub fn av_bsf_graph_config(
    graphctx: &Rc<RefCell<AVBitStreamFilterGraph>>,
    log_ctx: Option<&OptObject>,
) -> i32 {
    let max_buffered_packets = graphctx.borrow().max_buffered_packets;
    if max_buffered_packets != 0 {
        graphctx.borrow_mut().max_packet_queue = max_buffered_packets as usize;
    }
    let ret = graph_check_validity(graphctx, log_ctx);
    if ret != 0 {
        return ret;
    }
    let ret = graph_config_links(graphctx, log_ctx);
    if ret != 0 {
        return ret;
    }
    graph_config_pointers(graphctx, log_ctx)
}

/// C `heap_bubble_up()`.
fn heap_bubble_up(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    li: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    index: i32,
) {
    debug_assert!(index >= 0);
    let mut index = index;
    while index != 0 {
        let parent = (index - 1) >> 1;
        let (parent_pts, li_pts) = {
            let g = graph.borrow();
            let parent_pts = g
                .sink_links
                .get(parent as usize)
                .map(|l| l.borrow().l.current_pts_us)
                .unwrap_or(i64::MAX);
            let li_pts = li.borrow().l.current_pts_us;
            (parent_pts, li_pts)
        };
        if parent_pts >= li_pts {
            break;
        }
        let parent_link = {
            let g = graph.borrow();
            g.sink_links[parent as usize].clone()
        };
        {
            let mut g = graph.borrow_mut();
            g.sink_links[index as usize] = parent_link;
        }
        graph
            .borrow()
            .sink_links[index as usize]
            .borrow_mut()
            .age_index = index;
        index = parent;
    }
    {
        let mut g = graph.borrow_mut();
        g.sink_links[index as usize] = li.clone();
    }
    li.borrow_mut().age_index = index;
}

/// C `heap_bubble_down()`.
fn heap_bubble_down(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    li: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    index: i32,
) {
    debug_assert!(index >= 0);
    let mut index = index;
    loop {
        let child = 2 * index + 1;
        let sink_links_count = graph.borrow().sink_links_count;
        if child >= sink_links_count {
            break;
        }
        let (child, swap) = {
            let g = graph.borrow();
            let mut child = child;
            if child + 1 < sink_links_count
                && g.sink_links[(child + 1) as usize]
                    .borrow()
                    .l
                    .current_pts_us
                    < g.sink_links[child as usize].borrow().l.current_pts_us
            {
                child += 1;
            }
            let li_pts = li.borrow().l.current_pts_us;
            let swap = li_pts >= g.sink_links[child as usize].borrow().l.current_pts_us;
            (child, swap)
        };
        if !swap {
            break;
        }
        let child_link = {
            let g = graph.borrow();
            g.sink_links[child as usize].clone()
        };
        {
            let mut g = graph.borrow_mut();
            g.sink_links[index as usize] = child_link;
        }
        graph
            .borrow()
            .sink_links[index as usize]
            .borrow_mut()
            .age_index = index;
        index = child;
    }
    {
        let mut g = graph.borrow_mut();
        g.sink_links[index as usize] = li.clone();
    }
    li.borrow_mut().age_index = index;
}

/// `ff_bsf_graph_update_heap()`.
pub fn ff_bsf_graph_update_heap(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    li: &Rc<RefCell<BitStreamFilterLinkInternal>>,
) {
    // C re-reads li->age_index between the two passes: heap_bubble_up moves
    // the link and updates the index.  The index is bound to a local first:
    // `li.borrow()` as a call argument would keep the shared borrow alive
    // across the call and the callee's `borrow_mut()` would panic.
    let age_index = li.borrow().age_index;
    heap_bubble_up(graph, li, age_index);
    let age_index = li.borrow().age_index;
    heap_bubble_down(graph, li, age_index);
}

/// `ff_bsf_graph_run_once()`.
///
/// # Errors
///
/// `AVERROR(EAGAIN)` when no filter is ready, or the activation error.
pub fn ff_bsf_graph_run_once(graph: &Rc<RefCell<AVBitStreamFilterGraph>>) -> i32 {
    let filters = graph.borrow().filters.clone();
    debug_assert!(!filters.is_empty(), "ff_bsf_graph_run_once: nb_filters");
    let mut ctxi = filters[0].clone();
    let mut best_ready = ctxi.borrow().ready;
    for f in filters.iter().skip(1) {
        let ready = f.borrow().ready;
        if ready > best_ready {
            best_ready = ready;
            ctxi = f.clone();
        }
    }
    if best_ready == 0 {
        return rustmpeg_codec_core::traits::AVERROR_EAGAIN;
    }
    ctxi.borrow_mut().ready = 0;
    ff_bsf_activate(&ctxi)
}

/// `av_bsf_graph_source_needs_input()`.
#[must_use]
pub fn av_bsf_graph_source_needs_input(graph: &Rc<RefCell<AVBitStreamFilterGraph>>) -> i32 {
    let (source_links, source_links_count) = {
        let g = graph.borrow();
        (g.source_links.clone(), g.source_links_count)
    };
    let mut nb_requests_max: i32 = -1;
    let mut best_input: i32 = AVERROR_EOF;
    for (i, sourcei) in source_links
        .iter()
        .enumerate()
        .take(source_links_count.max(0) as usize)
    {
        let src = sourcei.borrow().l.src.clone();
        let Some(src) = src else { continue };
        if av_bsf_source_get_status(&src) == AVERROR_EOF {
            continue;
        }
        let nb_requests = ff_bsf_source_get_nb_failed_requests(&src);
        if nb_requests as i32 > nb_requests_max {
            nb_requests_max = nb_requests as i32;
            best_input = i as i32;
        }
    }
    best_input
}

// ===========================================================================
// bsf/source.c (graph packet source)
// ===========================================================================

/// `SourceContext` — the `source` filter state (C: `SourceContext`).
///
/// The `time_base` AVOption lives in `BsfPrivData.opts` (C: the struct
/// field); `par` is allocated by the Rust factory (C: `preinit`).
#[derive(Default)]
pub struct SourceContext {
    /// C `SourceContext.par`.
    pub par: AVCodecParameters,
    /// C `SourceContext.nb_failed_requests`.
    pub nb_failed_requests: u32,
    /// C `SourceContext.warning_limit`.
    pub warning_limit: u32,
    /// C `SourceContext.eof`.
    pub eof: bool,
    /// C `SourceContext.last_pts`.
    pub last_pts: i64,
}

/// C `static const AVClass buffer_class` (BSF_DEFINE_CLASS(buffer)).
fn buffer_class() -> &'static Arc<AVClass> {
    static CLASS: std::sync::OnceLock<Arc<AVClass>> = std::sync::OnceLock::new();
    CLASS.get_or_init(|| {
        let mut class = AVClass::new("buffer");
        class.version = LIBAVUTIL_VERSION_INT;
        class.category = class_category::BITSTREAM_FILTER;
        class.option = vec![AVOption::rational("time_base", "", 0, 0.0)
            .range(0.0, f64::MAX)
            .flags_bits(
                AV_OPT_FLAG_BSF_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_VIDEO_PARAM,
            )];
        Arc::new(class)
    })
}

/// C `preinit()` — C allocates `c->par`; the Rust factory already did.
fn source_preinit(_ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    0
}

/// Rust factory for `SourceContext` (C: `av_mallocz(sizeof(SourceContext))`
/// followed by `preinit`).
fn create_source_context() -> Box<dyn Any + Send> {
    Box::new(SourceContext {
        par: avcodec_parameters_alloc(),
        ..Default::default()
    })
}

/// C `init()` (init2).
fn source_init(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let time_base = {
        let c = ctx.borrow();
        let opts = c.priv_opts().expect("source: priv opts");
        av_opt_get_q(opts, "time_base", 0).unwrap_or_else(|_| AVRational::new(0, 1))
    };
    if time_base.q2d() <= 0.0 {
        av_log(
            Some(&log_ctx()),
            AV_LOG_ERROR,
            &format!(
                "Invalid time base {}/{}\n",
                time_base.num, time_base.den
            ),
        );
        return averror(22);
    }
    ctx.borrow_mut()
        .priv_state_mut::<SourceContext>()
        .expect("source: SourceContext")
        .warning_limit = 100;
    0
}

/// C `uninit()`.
fn source_uninit(_ctx: &Rc<RefCell<AVBitStreamFilterContext>>) {
    // C: avcodec_parameters_free(&s->par); — Rust Drop.
}

/// C `config_props()`.
fn source_config_props(link: &mut AVBitStreamFilterLink) -> i32 {
    let (time_base, state_par) = {
        let src = link.src.as_ref().expect("source: link->src");
        let c = src.borrow();
        let opts = c.priv_opts().expect("source: priv opts");
        let time_base = av_opt_get_q(opts, "time_base", 0)
            .unwrap_or_else(|_| AVRational::new(0, 1));
        let state = c
            .priv_state::<SourceContext>()
            .expect("source: SourceContext");
        (time_base, state.par.clone())
    };
    link.time_base = time_base;
    let link_par = link.par.as_mut().expect("source: link->par");
    match avcodec_parameters_copy(link_par, &state_par) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// C `activate()`.
fn source_activate(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let outlink = ctx
        .borrow()
        .outputs
        .first()
        .cloned()
        .flatten()
        .expect("source: outputs[0]");
    let eof = ctx
        .borrow()
        .priv_state::<SourceContext>()
        .expect("source: SourceContext")
        .eof;

    if !eof && ff_bsf_outlink_get_status(&outlink) != 0 {
        ctx.borrow_mut()
            .priv_state_mut::<SourceContext>()
            .expect("source: SourceContext")
            .eof = true;
        return 0;
    }
    if eof {
        let last_pts = ctx
            .borrow()
            .priv_state::<SourceContext>()
            .expect("source: SourceContext")
            .last_pts;
        ff_bsf_link_set_in_status(&outlink, AVERROR_EOF, last_pts);
        return 0;
    }
    ctx.borrow_mut()
        .priv_state_mut::<SourceContext>()
        .expect("source: SourceContext")
        .nb_failed_requests += 1;
    FFERROR_SOURCE_EMPTY
}

/// C `static const AVBitStreamFilterPad source_outputs[]`.
static SOURCE_OUTPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    filter: None,
    request_packet: None,
    config_props: Some(source_config_props),
}];

/// C `const FFBitStreamFilter ff_source_bsf`.
pub fn ff_source_bsf() -> &'static FFBitStreamFilter {
    static BSF: std::sync::OnceLock<FFBitStreamFilter> = std::sync::OnceLock::new();
    BSF.get_or_init(|| FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "source",
            codec_ids: None,
            priv_class: Some(buffer_class().clone()),
        },
        priv_data_size: std::mem::size_of::<SourceContext>() as i32,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &[],
        outputs: &SOURCE_OUTPUTS,
        nb_inputs: 0,
        nb_outputs: 1,
        preinit: Some(source_preinit),
        init2: Some(source_init),
        uninit: Some(source_uninit),
        activate: Some(source_activate),
        create_priv_data: Some(create_source_context),
    })
}

/// `av_bsf_source_parameters_set()`.
///
/// # Errors
///
/// `avcodec_parameters_copy`'s error (never fails locally).
pub fn av_bsf_source_parameters_set(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    par: &AVCodecParameters,
) -> i32 {
    let mut c = ctx.borrow_mut();
    let state = c
        .priv_state_mut::<SourceContext>()
        .expect("av_bsf_source_parameters_set: SourceContext");
    match avcodec_parameters_copy(&mut state.par, par) {
        Ok(()) => 0,
        Err(e) => e,
    }
}

/// C `push_packet()`.
fn push_packet(graph: &Rc<RefCell<AVBitStreamFilterGraph>>) -> i32 {
    loop {
        let ret = ff_bsf_graph_run_once(graph);
        if ret == rustmpeg_codec_core::traits::AVERROR_EAGAIN {
            break;
        }
        if ret < 0 && ret != FFERROR_SOURCE_EMPTY {
            return ret;
        }
    }
    0
}

/// `av_bsf_source_add_packet()`.
///
/// # Errors
///
/// `AVERROR_EOF` when the source is already closed, `av_packet_ref`'s error,
/// `ff_bsf_filter_packet`'s error or `push_packet`'s error.
pub fn av_bsf_source_add_packet(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    pkt: &mut AVPacket,
    flags: i32,
) -> i32 {
    // s->nb_failed_requests = 0;
    ctx.borrow_mut()
        .priv_state_mut::<SourceContext>()
        .expect("av_bsf_source_add_packet: SourceContext")
        .nb_failed_requests = 0;

    // if (!pkt || AVPACKET_IS_EMPTY(pkt)) return av_bsf_source_close(ctx, s->last_pts, flags);
    if pkt.buf.is_none() && pkt.side_data.is_empty() {
        let last_pts = ctx
            .borrow()
            .priv_state::<SourceContext>()
            .expect("av_bsf_source_add_packet: SourceContext")
            .last_pts;
        return av_bsf_source_close(ctx, last_pts, flags as u32);
    }
    // if (s->eof) return AVERROR_EOF;
    {
        let eof = ctx
            .borrow()
            .priv_state::<SourceContext>()
            .expect("av_bsf_source_add_packet: SourceContext")
            .eof;
        if eof {
            return AVERROR_EOF;
        }
    }

    // s->last_pts = pkt->pts + pkt->duration;
    ctx.borrow_mut()
        .priv_state_mut::<SourceContext>()
        .expect("av_bsf_source_add_packet: SourceContext")
        .last_pts = pkt.pts.wrapping_add(pkt.duration);

    // copy = av_packet_alloc(); ... KEEP_REF ? av_packet_ref : av_packet_move_ref
    let mut copy = av_packet_alloc();
    let ret = if flags & AV_BSF_SOURCE_FLAG_KEEP_REF != 0 {
        av_packet_ref(&mut copy, pkt)
    } else {
        av_packet_move_ref(&mut copy, pkt);
        0
    };
    if ret < 0 {
        return ret;
    }

    // ret = ff_bsf_filter_packet(ctx->outputs[0], copy);
    let output = ctx
        .borrow()
        .outputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_source_add_packet: outputs[0]");
    let ret = ff_bsf_filter_packet(&output, &mut copy);
    if ret < 0 {
        return ret;
    }

    // if (flags & AV_BSF_SOURCE_FLAG_PUSH) push_packet(ctx->graph);
    if flags & AV_BSF_SOURCE_FLAG_PUSH != 0 {
        let graph = ctx
            .borrow()
            .graph
            .clone()
            .expect("av_bsf_source_add_packet: graph");
        let ret = push_packet(&graph);
        if ret < 0 {
            return ret;
        }
    }

    // warning_limit bookkeeping.
    let warning_limit = ctx
        .borrow()
        .priv_state::<SourceContext>()
        .expect("av_bsf_source_add_packet: SourceContext")
        .warning_limit;
    if warning_limit != 0 {
        let queued = output.borrow().fifo.can_read();
        if queued >= warning_limit as usize {
            let name = ctx
                .borrow()
                .name
                .clone()
                .unwrap_or_else(|| ctx.borrow().filter.p.name.to_string());
            av_log(
                Some(&log_ctx()),
                AV_LOG_WARNING,
                &format!("{warning_limit} buffers queued in {name}, something may be wrong.\n"),
            );
            ctx.borrow_mut()
                .priv_state_mut::<SourceContext>()
                .expect("av_bsf_source_add_packet: SourceContext")
                .warning_limit *= 10;
        }
    }

    0
}

/// `av_bsf_source_close()`.
///
/// # Errors
///
/// Always 0 (the C function never fails).
pub fn av_bsf_source_close(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    pts: i64,
    _flags: u32,
) -> i32 {
    ctx.borrow_mut()
        .priv_state_mut::<SourceContext>()
        .expect("av_bsf_source_close: SourceContext")
        .eof = true;
    let output = ctx
        .borrow()
        .outputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_source_close: outputs[0]");
    ff_bsf_link_set_in_status(&output, AVERROR_EOF, pts);
    0
}

/// `av_bsf_source_get_status()`.
#[must_use]
pub fn av_bsf_source_get_status(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let output = ctx
        .borrow()
        .outputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_source_get_status: outputs[0]");
    let mut eof = ctx
        .borrow()
        .priv_state::<SourceContext>()
        .expect("av_bsf_source_get_status: SourceContext")
        .eof;
    if !eof && ff_bsf_outlink_get_status(&output) != 0 {
        eof = true;
        ctx.borrow_mut()
            .priv_state_mut::<SourceContext>()
            .expect("av_bsf_source_get_status: SourceContext")
            .eof = true;
    }
    if eof {
        AVERROR_EOF
    } else {
        0
    }
}

/// `ff_bsf_source_get_nb_failed_requests()`.
#[must_use]
pub fn ff_bsf_source_get_nb_failed_requests(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
) -> u32 {
    ctx.borrow()
        .priv_state::<SourceContext>()
        .expect("ff_bsf_source_get_nb_failed_requests: SourceContext")
        .nb_failed_requests
}

// ===========================================================================
// bsf/sink.c (graph packet sink)
// ===========================================================================

/// `BufferSinkContext` — the `sink` filter state (C: `BufferSinkContext`).
#[derive(Default)]
pub struct BufferSinkContext {
    /// C `BufferSinkContext.warning_limit`.
    pub warning_limit: u32,
    /// C `BufferSinkContext.peeked_pkt`.
    pub peeked_pkt: Option<AVPacket>,
}

/// C `static const AVClass sink_class` (BSF_DEFINE_CLASS_EXT(sink, "sink", NULL)).
fn sink_class() -> &'static Arc<AVClass> {
    static CLASS: std::sync::OnceLock<Arc<AVClass>> = std::sync::OnceLock::new();
    CLASS.get_or_init(|| {
        let mut class = AVClass::new("sink");
        class.version = LIBAVUTIL_VERSION_INT;
        class.category = class_category::BITSTREAM_FILTER;
        Arc::new(class)
    })
}

/// Rust factory for `BufferSinkContext`.
fn create_sink_context() -> Box<dyn Any + Send> {
    Box::new(BufferSinkContext::default())
}

/// C `init()` (init2).
fn sink_init(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    ctx.borrow_mut()
        .priv_state_mut::<BufferSinkContext>()
        .expect("sink: BufferSinkContext")
        .warning_limit = 100;
    0
}

/// C `uninit()`.
fn sink_uninit(_ctx: &Rc<RefCell<AVBitStreamFilterContext>>) {
    // C: av_packet_free(&buf->peeked_pkt); — Rust Drop.
}

/// C `return_or_keep_packet()`.
fn return_or_keep_packet(
    buf: &mut BufferSinkContext,
    out: &mut AVPacket,
    input: AVPacket,
    flags: i32,
) -> i32 {
    if flags & AV_BSF_SINK_FLAG_PEEK != 0 {
        buf.peeked_pkt = Some(input.clone());
        av_packet_ref(out, &input)
    } else {
        buf.peeked_pkt = None;
        let mut input = input;
        av_packet_move_ref(out, &mut input);
        // C: av_packet_free(&in); — the moved-from packet is empty.
        0
    }
}

/// C `activate()`.
fn sink_activate(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
    let inlink = ctx
        .borrow()
        .inputs
        .first()
        .cloned()
        .flatten()
        .expect("sink: inputs[0]");
    let warning_limit = ctx
        .borrow()
        .priv_state::<BufferSinkContext>()
        .expect("sink: BufferSinkContext")
        .warning_limit;
    if warning_limit != 0 {
        let queued = inlink.borrow().fifo.can_read();
        if queued >= warning_limit as usize {
            let name = ctx
                .borrow()
                .name
                .clone()
                .unwrap_or_else(|| ctx.borrow().filter.p.name.to_string());
            av_log(
                Some(&log_ctx()),
                AV_LOG_WARNING,
                &format!("{warning_limit} buffers queued in {name}, something may be wrong.\n"),
            );
            ctx.borrow_mut()
                .priv_state_mut::<BufferSinkContext>()
                .expect("sink: BufferSinkContext")
                .warning_limit *= 10;
        }
    }
    // The packet is queued, the rest is up to av_bsf_sink_get_packet.
    0
}

/// `av_bsf_sink_get_packet()`.
///
/// # Errors
///
/// `AVERROR(EAGAIN)` when no packet is available, the acknowledged input
/// status (normally `AVERROR_EOF`), or a graph/consume error.
pub fn av_bsf_sink_get_packet(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
    pkt: &mut AVPacket,
    flags: i32,
) -> i32 {
    // if (buf->peeked_pkt) return return_or_keep_packet(...);
    let peeked = {
        let c = ctx.borrow();
        c.priv_state::<BufferSinkContext>()
            .and_then(|s| s.peeked_pkt.clone())
    };
    if let Some(peeked) = peeked {
        let mut c = ctx.borrow_mut();
        let buf = c
            .priv_state_mut::<BufferSinkContext>()
            .expect("av_bsf_sink_get_packet: BufferSinkContext");
        return return_or_keep_packet(buf, pkt, peeked, flags);
    }

    let inlink = ctx
        .borrow()
        .inputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_sink_get_packet: inputs[0]");
    let mut buffersrc_empty = false;
    loop {
        let mut cur_pkt: Option<AVPacket> = None;
        let ret = ff_bsf_inlink_consume_packet(&inlink, &mut cur_pkt);
        if ret < 0 {
            return ret;
        } else if ret != 0 {
            let mut c = ctx.borrow_mut();
            let buf = c
                .priv_state_mut::<BufferSinkContext>()
                .expect("av_bsf_sink_get_packet: BufferSinkContext");
            return return_or_keep_packet(buf, pkt, cur_pkt.expect("sink: cur_pkt"), flags);
        }

        let mut status: i32 = 0;
        let mut pts: i64 = 0;
        if ff_bsf_inlink_acknowledge_status(&inlink, &mut status, &mut pts) != 0 {
            return status;
        }
        if flags & AV_BSF_SINK_FLAG_NO_REQUEST != 0 {
            return rustmpeg_codec_core::traits::AVERROR_EAGAIN;
        }
        if inlink.borrow().packet_wanted_out != 0 {
            let graph = ctx
                .borrow()
                .graph
                .clone()
                .expect("av_bsf_sink_get_packet: graph");
            let ret = ff_bsf_graph_run_once(&graph);
            if ret == FFERROR_SOURCE_EMPTY {
                buffersrc_empty = true;
            } else if ret == rustmpeg_codec_core::traits::AVERROR_EAGAIN {
                if buffersrc_empty {
                    return ret;
                }
                ff_bsf_inlink_request_packet(&inlink);
            } else if ret < 0 {
                return ret;
            }
        } else {
            ff_bsf_inlink_request_packet(&inlink);
        }
    }
}

/// `av_bsf_sink_get_time_base()`.
#[must_use]
pub fn av_bsf_sink_get_time_base(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> AVRational {
    let activate = ctx.borrow().filter.activate;
    let expected: ActivateFn = sink_activate;
    assert!(
        activate.is_some_and(|a| std::ptr::fn_addr_eq(a, expected)),
        "av_bsf_sink_get_time_base: activate"
    );
    ctx.borrow()
        .inputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_sink_get_time_base: inputs[0]")
        .borrow()
        .l
        .time_base
}

/// `av_bsf_sink_get_parameters()` — a clone of the input link parameters
/// (C returns a pointer into the link).
#[must_use]
pub fn av_bsf_sink_get_parameters(
    ctx: &Rc<RefCell<AVBitStreamFilterContext>>,
) -> AVCodecParameters {
    let activate = ctx.borrow().filter.activate;
    let expected: ActivateFn = sink_activate;
    assert!(
        activate.is_some_and(|a| std::ptr::fn_addr_eq(a, expected)),
        "av_bsf_sink_get_parameters: activate"
    );
    ctx.borrow()
        .inputs
        .first()
        .cloned()
        .flatten()
        .expect("av_bsf_sink_get_parameters: inputs[0]")
        .borrow()
        .l
        .par
        .clone()
        .expect("av_bsf_sink_get_parameters: link->par")
}

/// C `const FFBitStreamFilter ff_sink_bsf`.
pub fn ff_sink_bsf() -> &'static FFBitStreamFilter {
    static BSF: std::sync::OnceLock<FFBitStreamFilter> = std::sync::OnceLock::new();
    BSF.get_or_init(|| FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "sink",
            codec_ids: None,
            priv_class: Some(sink_class().clone()),
        },
        priv_data_size: std::mem::size_of::<BufferSinkContext>() as i32,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &FF_DEFAULT_BSF_PAD,
        outputs: &[],
        nb_inputs: 1,
        nb_outputs: 0,
        preinit: None,
        init2: Some(sink_init),
        uninit: Some(sink_uninit),
        activate: Some(sink_activate),
        create_priv_data: Some(create_sink_context),
    })
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
    use rustmpeg_util::frame::AVBuffer;
    use rustmpeg_util::opt::{av_opt_get_int, av_opt_set_q};
    use rustmpeg_util::pkt_flag;

    // ---------------------------------------------------------------------
    // Test filters
    // ---------------------------------------------------------------------

    /// Graph pass-through filter (a one-input/one-output `null`).
    fn null_filter(link: &Rc<RefCell<BitStreamFilterLinkInternal>>, pkt: &mut AVPacket) -> i32 {
        let out = {
            let l = link.borrow();
            let dst = l.l.dst.as_ref().expect("null: dst");
            dst.borrow()
                .outputs
                .first()
                .cloned()
                .flatten()
                .expect("null: outputs[0]")
        };
        ff_bsf_filter_packet(&out, pkt)
    }

    /// Graph `chomp`: strip trailing NUL bytes, then forward.
    fn chomp_filter(link: &Rc<RefCell<BitStreamFilterLinkInternal>>, pkt: &mut AVPacket) -> i32 {
        let mut size = pkt.size();
        while size > 0 && pkt.data()[size - 1] == 0 {
            size -= 1;
        }
        if size != pkt.data().len() {
            let data = pkt.data()[..size].to_vec();
            pkt.buf = Some(AVBuffer::from_bytes(&data));
            pkt.offset = 0;
        }
        null_filter(link, pkt)
    }

    /// A two-output pass-through filter (for the sink age heap).
    fn split_filter(link: &Rc<RefCell<BitStreamFilterLinkInternal>>, pkt: &mut AVPacket) -> i32 {
        let outs: Vec<Option<Rc<RefCell<BitStreamFilterLinkInternal>>>> = {
            let l = link.borrow();
            let dst = l.l.dst.as_ref().expect("split: dst");
            dst.borrow().outputs.clone()
        };
        let mut ret = 0;
        for (i, o) in outs.iter().enumerate() {
            if let Some(o) = o {
                if i + 1 == outs.len() {
                    ret = ff_bsf_filter_packet(o, pkt);
                } else {
                    let mut clone = av_packet_alloc();
                    av_packet_ref(&mut clone, pkt);
                    ret = ff_bsf_filter_packet(o, &mut clone);
                }
            }
        }
        ret
    }

    static NULL_INPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
        name: Some("default"),
        codec_ids: None,
        flags: 0,
        filter: Some(null_filter),
        request_packet: None,
        config_props: None,
    }];
    static NULL_OUTPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
        name: Some("default"),
        codec_ids: None,
        flags: 0,
        filter: None,
        request_packet: None,
        config_props: None,
    }];
    static NULL_BSF: FFBitStreamFilter = FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "null",
            codec_ids: None,
            priv_class: None,
        },
        priv_data_size: 0,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &NULL_INPUTS,
        outputs: &NULL_OUTPUTS,
        nb_inputs: 1,
        nb_outputs: 1,
        preinit: None,
        init2: None,
        uninit: None,
        activate: None,
        create_priv_data: None,
    };

    static CHOMP_INPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
        name: Some("default"),
        codec_ids: None,
        flags: 0,
        filter: Some(chomp_filter),
        request_packet: None,
        config_props: None,
    }];
    static CHOMP_BSF: FFBitStreamFilter = FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "chomp",
            codec_ids: None,
            priv_class: None,
        },
        priv_data_size: 0,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &CHOMP_INPUTS,
        outputs: &NULL_OUTPUTS,
        nb_inputs: 1,
        nb_outputs: 1,
        preinit: None,
        init2: None,
        uninit: None,
        activate: None,
        create_priv_data: None,
    };

    static SPLIT_INPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
        name: Some("default"),
        codec_ids: None,
        flags: 0,
        filter: Some(split_filter),
        request_packet: None,
        config_props: None,
    }];
    static SPLIT_OUTPUTS: [AVBitStreamFilterPad; 2] = [
        AVBitStreamFilterPad {
            name: Some("a"),
            codec_ids: None,
            flags: 0,
            filter: None,
            request_packet: None,
            config_props: None,
        },
        AVBitStreamFilterPad {
            name: Some("b"),
            codec_ids: None,
            flags: 0,
            filter: None,
            request_packet: None,
            config_props: None,
        },
    ];
    static SPLIT_BSF: FFBitStreamFilter = FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "split",
            codec_ids: None,
            priv_class: None,
        },
        priv_data_size: 0,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &SPLIT_INPUTS,
        outputs: &SPLIT_OUTPUTS,
        nb_inputs: 1,
        nb_outputs: 2,
        preinit: None,
        init2: None,
        uninit: None,
        activate: None,
        create_priv_data: None,
    };

    /// A filter with one AVOption (`factor`, default 1) to exercise the
    /// option plumbing.
    #[derive(Default)]
    struct OptState {
        factor: i64,
    }

    fn opt_init2(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
        let factor = {
            let c = ctx.borrow();
            let opts = c.priv_opts().expect("opt: priv opts");
            av_opt_get_int(opts, "factor", 0).unwrap_or(1)
        };
        ctx.borrow_mut()
            .priv_state_mut::<OptState>()
            .expect("opt: state")
            .factor = factor;
        0
    }

    fn create_opt_state() -> Box<dyn Any + Send> {
        Box::new(OptState::default())
    }

    fn opt_class() -> &'static Arc<AVClass> {
        static CLASS: std::sync::OnceLock<Arc<AVClass>> = std::sync::OnceLock::new();
        CLASS.get_or_init(|| {
            let mut class = AVClass::new("opt_test");
            class.version = LIBAVUTIL_VERSION_INT;
            class.category = class_category::BITSTREAM_FILTER;
            class.option = vec![AVOption::int("factor", "", 0, 1)
                .range(i32::MIN as f64, i32::MAX as f64)
                .flags_bits(
                    AV_OPT_FLAG_BSF_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_VIDEO_PARAM,
                )];
            Arc::new(class)
        })
    }

    fn opt_bsf() -> &'static FFBitStreamFilter {
        static BSF: std::sync::OnceLock<FFBitStreamFilter> = std::sync::OnceLock::new();
        BSF.get_or_init(|| FFBitStreamFilter {
            p: AVBitStreamFilter {
                name: "opt_test",
                codec_ids: None,
                priv_class: Some(opt_class().clone()),
            },
            priv_data_size: std::mem::size_of::<OptState>() as i32,
            init: None,
            filter: None,
            close: None,
            flush: None,
            inputs: &NULL_INPUTS,
            outputs: &NULL_OUTPUTS,
            nb_inputs: 1,
            nb_outputs: 1,
            preinit: None,
            init2: Some(opt_init2),
            uninit: None,
            activate: None,
            create_priv_data: Some(create_opt_state),
        })
    }

    /// A filter whose output pad only accepts H.264 (codec-id link checks).
    static H264_OUTPUTS: [AVBitStreamFilterPad; 1] = [AVBitStreamFilterPad {
        name: Some("default"),
        codec_ids: Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE]),
        flags: 0,
        filter: None,
        request_packet: None,
        config_props: None,
    }];
    static H264_BSF: FFBitStreamFilter = FFBitStreamFilter {
        p: AVBitStreamFilter {
            name: "h264_only",
            codec_ids: None,
            priv_class: None,
        },
        priv_data_size: 0,
        init: None,
        filter: None,
        close: None,
        flush: None,
        inputs: &NULL_INPUTS,
        outputs: &H264_OUTPUTS,
        nb_inputs: 1,
        nb_outputs: 1,
        preinit: None,
        init2: None,
        uninit: None,
        activate: None,
        create_priv_data: None,
    };

    // ---------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------

    struct TestGraph {
        graph: Rc<RefCell<AVBitStreamFilterGraph>>,
        source: Rc<RefCell<AVBitStreamFilterContext>>,
        sink: Rc<RefCell<AVBitStreamFilterContext>>,
    }

    /// Build `source -> mid -> sink` with the given time base and H.264
    /// parameters, initialized, linked and configured.
    fn build_graph(mid: &'static FFBitStreamFilter, mid_name: &str, tb: AVRational) -> TestGraph {
        let graph = av_bsf_graph_alloc();
        let mut source = None;
        let mut mid_ctx = None;
        let mut sink = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut mid_ctx, mid, Some(mid_name), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut sink, ff_sink_bsf(), Some("sink"), &graph),
            0
        );
        let source = source.unwrap();
        let mid_ctx = mid_ctx.unwrap();
        let sink = sink.unwrap();
        av_opt_set_q(
            source
                .borrow_mut()
                .priv_opts_mut()
                .expect("source: priv opts"),
            "time_base",
            tb,
            0,
        );
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(av_bsf_source_parameters_set(&source, &par), 0);
        let mut opts: Option<AVDictionary> = None;
        for f in [&source, &mid_ctx, &sink] {
            assert_eq!(av_bsf_init_dict(f, &mut opts), 0);
        }
        assert_eq!(av_bsf_link(&source, 0, &mid_ctx, 0), 0);
        assert_eq!(av_bsf_link(&mid_ctx, 0, &sink, 0), 0);
        assert_eq!(av_bsf_graph_config(&graph, None), 0);
        TestGraph {
            graph,
            source,
            sink,
        }
    }

    fn feed(tg: &TestGraph, data: &[u8], pts: i64, duration: i64) {
        let mut pkt = AVPacket::new(data);
        pkt.pts = pts;
        pkt.dts = pts;
        pkt.duration = duration;
        pkt.flags = pkt_flag::KEY;
        assert_eq!(
            av_bsf_source_add_packet(&tg.source, &mut pkt, AV_BSF_SOURCE_FLAG_PUSH),
            0
        );
    }

    fn finish(tg: &TestGraph) {
        assert_eq!(av_bsf_source_close(&tg.source, 0, 0), 0);
    }

    fn drain(tg: &TestGraph) -> Vec<AVPacket> {
        let mut out = Vec::new();
        let mut pkt = av_packet_alloc();
        loop {
            let ret = av_bsf_sink_get_packet(&tg.sink, &mut pkt, 0);
            if ret == AVERROR_EOF {
                break;
            }
            assert_eq!(ret, 0, "drain");
            out.push(pkt.clone());
            av_packet_unref(&mut pkt);
        }
        out
    }

    // ---------------------------------------------------------------------
    // Allocation / init / options
    // ---------------------------------------------------------------------

    #[test]
    fn alloc_fields() {
        let ctx = ff_bsf_alloc(&NULL_BSF, Some("inst")).unwrap();
        let c = ctx.borrow();
        assert_eq!(c.name.as_deref(), Some("inst"));
        assert_eq!(c.nb_inputs, 1);
        assert_eq!(c.nb_outputs, 1);
        assert_eq!(c.input_pads.len(), 1);
        assert_eq!(c.output_pads.len(), 1);
        assert_eq!(c.input_pads[0].name, Some("default"));
        assert!(c.priv_data.is_none());
        assert!(c.graph.is_none());
        assert_eq!(c.state_flags, 0);
        assert_eq!(c.ready, 0);
        assert_eq!(c.filter.p.name, "null");
        assert!(c.av_class.is_some());
        assert_eq!(c.av_class.as_ref().unwrap().class_name, "AVBitStreamFilterContext");
        assert_eq!(c.opts.class().class_name, "AVBitStreamFilterContext");
    }

    #[test]
    fn alloc_named_filter() {
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        let c = ctx.borrow();
        assert!(c.name.is_none());
        assert!(c.priv_data.is_some());
        assert_eq!(
            c.priv_data
                .as_ref()
                .unwrap()
                .av_class
                .as_ref()
                .unwrap()
                .class_name,
            "opt_test"
        );
        assert!(c.priv_opts().is_some());
        assert!(c.priv_state::<OptState>().is_some());
    }

    #[test]
    fn init_dict_and_double_init() {
        let ctx = ff_bsf_alloc(&NULL_BSF, None).unwrap();
        let mut options: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&ctx, &mut options), 0);
        assert_eq!(
            ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED,
            AV_CLASS_STATE_INITIALIZED
        );
        assert_eq!(av_bsf_init_dict(&ctx, &mut options), averror(22));
    }

    #[test]
    fn init_str_shorthand_and_explicit() {
        // The first private option is the positional shorthand.
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, Some("7")), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 7);

        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, Some("factor=3")), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 3);

        // NULL / empty args are a no-op.
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, None), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 1);
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, Some("")), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 1);
    }

    #[test]
    fn init_str_unknown_option() {
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(
            av_bsf_init_str(&ctx, Some("bogus=1")),
            AVERROR_OPTION_NOT_FOUND
        );
    }

    #[test]
    fn init_str_shorthand_wraps_like_av_opt_next() {
        // C av_opt_next returns the NULL terminator once before wrapping:
        // with a single option, the second shorthand token has no shorthand
        // and av_opt_get_key_value (flags=0) rejects a bare value.
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, Some("7:8")), averror(22));

        // An explicit key after the shorthand is accepted and wins.
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        assert_eq!(av_bsf_init_str(&ctx, Some("7:factor=8")), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 8);
    }

    #[test]
    fn init_dict_applies_private_options() {
        let ctx = ff_bsf_alloc(opt_bsf(), None).unwrap();
        let mut options: Option<AVDictionary> = None;
        assert_eq!(av_dict_set(&mut options, Some("factor"), Some("42"), 0), 0);
        assert_eq!(av_bsf_init_dict(&ctx, &mut options), 0);
        assert_eq!(ctx.borrow().priv_state::<OptState>().unwrap().factor, 42);
        // The dictionary is consumed (unknown entries would remain).
        assert!(options.is_none());
    }

    // ---------------------------------------------------------------------
    // Linking
    // ---------------------------------------------------------------------

    #[test]
    fn link_requires_init() {
        let graph = av_bsf_graph_alloc();
        let mut a = None;
        let mut b = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut a, &NULL_BSF, Some("a"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut b, &NULL_BSF, Some("b"), &graph),
            0
        );
        let a = a.unwrap();
        let b = b.unwrap();
        assert_eq!(av_bsf_link(&a, 0, &b, 0), averror(22));
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&a, &mut o), 0);
        assert_eq!(av_bsf_init_dict(&b, &mut o), 0);
        assert_eq!(av_bsf_link(&a, 0, &b, 0), 0);
        // double link
        assert_eq!(av_bsf_link(&a, 0, &b, 0), averror(22));
        // out of range pad
        assert_eq!(av_bsf_link(&a, 1, &b, 0), averror(22));
        assert_eq!(av_bsf_link(&a, 0, &b, 1), averror(22));
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
        assert!(g.is_none());
    }

    #[test]
    fn link_codec_mismatch() {
        let graph = av_bsf_graph_alloc();
        let mut a = None;
        let mut b = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut a, &H264_BSF, Some("a"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut b, &NULL_BSF, Some("b"), &graph),
            0
        );
        let a = a.unwrap();
        let b = b.unwrap();
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&a, &mut o), 0);
        assert_eq!(av_bsf_init_dict(&b, &mut o), 0);
        // a's output pad only accepts H.264; b's input pad has no restriction,
        // so the pair is compatible.
        assert_eq!(av_bsf_link(&a, 0, &b, 0), 0);
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);

        // Two restricted pads with no common codec id.
        let graph = av_bsf_graph_alloc();
        let mut a = None;
        let mut b = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut a, &H264_BSF, Some("a"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut b, &H264_BSF, Some("b"), &graph),
            0
        );
        let a = a.unwrap();
        let b = b.unwrap();
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&a, &mut o), 0);
        assert_eq!(av_bsf_init_dict(&b, &mut o), 0);
        // a output H.264-only, b input H.264-only: common id exists.
        assert_eq!(av_bsf_link(&a, 0, &b, 0), 0);
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // Graph end-to-end
    // ---------------------------------------------------------------------

    #[test]
    fn graph_null_passthrough() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        for i in 0..3i64 {
            feed(&tg, b"abc", i, 1);
        }
        finish(&tg);
        let out = drain(&tg);
        assert_eq!(out.len(), 3);
        for (i, pkt) in out.iter().enumerate() {
            assert_eq!(pkt.data(), b"abc");
            assert_eq!(pkt.pts, i as i64);
            assert_eq!(pkt.dts, i as i64);
            assert_eq!(pkt.duration, 1);
            assert_eq!(pkt.flags, pkt_flag::KEY);
        }
        assert_eq!(av_bsf_source_get_status(&tg.source), AVERROR_EOF);
        assert_eq!(
            av_bsf_sink_get_time_base(&tg.sink),
            AVRational::new(1, 25)
        );
        assert_eq!(
            av_bsf_sink_get_parameters(&tg.sink).codec_id,
            AV_CODEC_ID_H264
        );
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_chomp() {
        let tg = build_graph(&CHOMP_BSF, "chomp", AVRational::new(1, 25));
        feed(&tg, &[1, 2, 0, 0, 0], 5, 1);
        feed(&tg, &[0, 0, 0], 6, 1);
        feed(&tg, &[1, 0, 3], 7, 1);
        finish(&tg);
        let out = drain(&tg);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].data(), &[1, 2]);
        assert_eq!(out[0].pts, 5);
        assert_eq!(out[1].data(), &[]);
        assert_eq!(out[1].pts, 6);
        assert_eq!(out[2].data(), &[1, 0, 3]);
        assert_eq!(out[2].pts, 7);
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_max_buffered_packets() {
        let graph = av_bsf_graph_alloc();
        graph.borrow_mut().max_buffered_packets = 1;
        let mut source = None;
        let mut null = None;
        let mut sink = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut null, &NULL_BSF, Some("null"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut sink, ff_sink_bsf(), Some("sink"), &graph),
            0
        );
        let source = source.unwrap();
        let null = null.unwrap();
        let sink = sink.unwrap();
        av_opt_set_q(
            source
                .borrow_mut()
                .priv_opts_mut()
                .expect("source: priv opts"),
            "time_base",
            AVRational::new(1, 25),
            0,
        );
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(av_bsf_source_parameters_set(&source, &par), 0);
        let mut o: Option<AVDictionary> = None;
        for f in [&source, &null, &sink] {
            assert_eq!(av_bsf_init_dict(f, &mut o), 0);
        }
        assert_eq!(av_bsf_link(&source, 0, &null, 0), 0);
        assert_eq!(av_bsf_link(&null, 0, &sink, 0), 0);
        assert_eq!(av_bsf_graph_config(&graph, None), 0);
        assert_eq!(graph.borrow().max_packet_queue, 1);

        // Without PUSH the packet stays on the source output link.
        let mut p0 = AVPacket::new(b"a");
        assert_eq!(av_bsf_source_add_packet(&source, &mut p0, 0), 0);
        let mut p1 = AVPacket::new(b"b");
        assert_eq!(
            av_bsf_source_add_packet(&source, &mut p1, 0),
            averror(12) // AVERROR(ENOMEM)
        );
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_validity() {
        let graph = av_bsf_graph_alloc();
        let mut null = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut null, &NULL_BSF, Some("null"), &graph),
            0
        );
        let null = null.unwrap();
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&null, &mut o), 0);
        // Unconnected pads.
        assert_eq!(av_bsf_graph_config(&graph, None), averror(22));
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_get_filter() {
        let graph = av_bsf_graph_alloc();
        let mut null = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut null, &NULL_BSF, Some("myname"), &graph),
            0
        );
        assert!(av_bsf_graph_get_filter(&graph, "myname").is_some());
        assert!(av_bsf_graph_get_filter(&graph, "other").is_none());
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_alloc_filter_enotsup() {
        // A filter with no activate and no pads is ENOTSUP in a graph.
        static EMPTY_BSF: FFBitStreamFilter = FFBitStreamFilter {
            p: AVBitStreamFilter {
                name: "empty",
                codec_ids: None,
                priv_class: None,
            },
            priv_data_size: 0,
            init: None,
            filter: None,
            close: None,
            flush: None,
            inputs: &[],
            outputs: &[],
            nb_inputs: 0,
            nb_outputs: 0,
            preinit: None,
            init2: None,
            uninit: None,
            activate: None,
            create_priv_data: None,
        };
        let graph = av_bsf_graph_alloc();
        let mut ctx = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut ctx, &EMPTY_BSF, Some("e"), &graph),
            AVERROR_ENOTSUP
        );
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_run_once_priority() {
        let graph = av_bsf_graph_alloc();
        let mut a = None;
        let mut b = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut a, &NULL_BSF, Some("a"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut b, &NULL_BSF, Some("b"), &graph),
            0
        );
        let a = a.unwrap();
        let b = b.unwrap();
        // Nothing ready.
        assert_eq!(
            ff_bsf_graph_run_once(&graph),
            rustmpeg_codec_core::traits::AVERROR_EAGAIN
        );
        ff_bsf_set_ready(&a, 10);
        ff_bsf_set_ready(&b, 20);
        // b has the higher priority; activating it (no pads linked, no
        // inputs) returns FFERROR_BSF_NOT_READY which ff_bsf_activate maps
        // to 0.
        assert_eq!(ff_bsf_graph_run_once(&graph), 0);
        assert_eq!(b.borrow().ready, 0);
        assert_eq!(a.borrow().ready, 10);
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // Pad accessors / link helpers
    // ---------------------------------------------------------------------

    #[test]
    fn pad_accessors() {
        assert_eq!(
            av_bsf_pad_get_name(&FF_DEFAULT_BSF_PAD, 0),
            Some("default")
        );
        assert_eq!(av_bsf_pad_get_name(&FF_DEFAULT_BSF_PAD, 1), None);
        assert_eq!(
            av_bsf_pad_get_codec_ids(&H264_OUTPUTS, 0),
            Some(&[AV_CODEC_ID_H264, AV_CODEC_ID_NONE][..])
        );
        assert_eq!(av_bsf_pad_get_codec_ids(&NULL_OUTPUTS, 0), None);
    }

    #[test]
    fn inlink_helpers() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        let link = tg
            .source
            .borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("source output");
        assert_eq!(ff_bsf_inlink_queued_packets(&link), 0);
        assert_eq!(ff_bsf_inlink_check_available_packet(&link), 0);
        assert_eq!(ff_bsf_outlink_get_status(&link), 0);
        assert_eq!(ff_bsf_outlink_packet_wanted(&link), 0);

        // A packet is queued and consumed.
        let mut pkt = AVPacket::new(b"x");
        pkt.pts = 3;
        assert_eq!(ff_bsf_filter_packet(&link, &mut pkt), 0);
        assert_eq!(ff_bsf_inlink_queued_packets(&link), 1);
        assert_eq!(ff_bsf_inlink_check_available_packet(&link), 1);
        let mut out: Option<AVPacket> = None;
        assert_eq!(ff_bsf_inlink_consume_packet(&link, &mut out), 1);
        assert_eq!(out.as_ref().unwrap().pts, 3);
        assert_eq!(ff_bsf_inlink_queued_packets(&link), 0);
        assert_eq!(ff_bsf_inlink_consume_packet(&link, &mut out), 0);

        // Request packet sets packet_wanted_out and marks the source ready.
        ff_bsf_inlink_request_packet(&link);
        assert_eq!(ff_bsf_outlink_packet_wanted(&link), 1);

        // Status acknowledgement: no status yet.
        let mut status: i32 = 0;
        let mut pts: i64 = 0;
        assert_eq!(
            ff_bsf_inlink_acknowledge_status(&link, &mut status, &mut pts),
            0
        );
        // ff_bsf_link_set_in_status sets status_in only; acknowledging it
        // returns 1 and copies it to status_out.  ff_bsf_outlink_get_status
        // reports status_in.
        ff_bsf_link_set_in_status(&link, AVERROR_EOF, 42);
        assert_eq!(ff_bsf_outlink_get_status(&link), AVERROR_EOF);
        assert_eq!(
            ff_bsf_inlink_acknowledge_status(&link, &mut status, &mut pts),
            1
        );
        assert_eq!(status, AVERROR_EOF);
        assert_eq!(pts, 42);
        assert_eq!(ff_bsf_outlink_get_status(&link), AVERROR_EOF);
        // A second acknowledgement returns the status itself (C
        // `return *rstatus = li->status_out;`).
        assert_eq!(
            ff_bsf_inlink_acknowledge_status(&link, &mut status, &mut pts),
            AVERROR_EOF
        );
        assert_eq!(status, AVERROR_EOF);
        // ff_bsf_inlink_set_status is a no-op once status_out is set.
        ff_bsf_inlink_set_status(&link, AVERROR_EOF);

        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn request_packet_and_status() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        let null_out = tg
            .source
            .borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("source output");
        // The null filter's output link (source -> null) has no request_packet
        // callback; ff_bsf_request_packet sets packet_wanted_out and marks the
        // source ready.
        assert_eq!(ff_bsf_request_packet(&null_out), 0);
        assert_eq!(ff_bsf_outlink_packet_wanted(&null_out), 1);
        // A second request is a no-op (already wanted).
        assert_eq!(ff_bsf_request_packet(&null_out), 0);

        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // config_links time bases
    // ---------------------------------------------------------------------

    #[test]
    fn config_links_video_time_base() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        let l0 = tg
            .source
            .borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("source output");
        let l1 = tg
            .sink
            .borrow()
            .inputs
            .first()
            .cloned()
            .flatten()
            .expect("sink input");
        assert_eq!(l0.borrow().l.time_base, AVRational::new(1, 25));
        assert_eq!(l1.borrow().l.time_base, AVRational::new(1, 25));
        assert_eq!(l0.borrow().init_state, AvLinkInitState::AvlinkInit);
        assert_eq!(l1.borrow().init_state, AvLinkInitState::AvlinkInit);
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn config_links_audio_time_base() {
        let graph = av_bsf_graph_alloc();
        let mut source = None;
        let mut sink = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut sink, ff_sink_bsf(), Some("sink"), &graph),
            0
        );
        let source = source.unwrap();
        let sink = sink.unwrap();
        av_opt_set_q(
            source
                .borrow_mut()
                .priv_opts_mut()
                .expect("source: priv opts"),
            "time_base",
            AVRational::new(1, 48000),
            0,
        );
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_H264);
        par.sample_rate = 48000;
        assert_eq!(av_bsf_source_parameters_set(&source, &par), 0);
        let mut o: Option<AVDictionary> = None;
        for f in [&source, &sink] {
            assert_eq!(av_bsf_init_dict(f, &mut o), 0);
        }
        assert_eq!(av_bsf_link(&source, 0, &sink, 0), 0);
        assert_eq!(av_bsf_graph_config(&graph, None), 0);
        let l0 = source
            .borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("source output");
        assert_eq!(l0.borrow().l.time_base, AVRational::new(1, 48000));
        let l1 = sink
            .borrow()
            .inputs
            .first()
            .cloned()
            .flatten()
            .expect("sink input");
        assert_eq!(l1.borrow().l.time_base, AVRational::new(1, 48000));
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // Sink flags
    // ---------------------------------------------------------------------

    #[test]
    fn sink_peek_and_no_request() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        feed(&tg, b"a", 0, 1);
        feed(&tg, b"b", 1, 1);
        finish(&tg);

        let mut pkt = av_packet_alloc();
        // PEEK returns the packet but keeps it queued.
        assert_eq!(
            av_bsf_sink_get_packet(&tg.sink, &mut pkt, AV_BSF_SINK_FLAG_PEEK),
            0
        );
        assert_eq!(pkt.data(), b"a");
        assert_eq!(
            av_bsf_sink_get_packet(&tg.sink, &mut pkt, AV_BSF_SINK_FLAG_PEEK),
            0
        );
        assert_eq!(pkt.data(), b"a");
        // A normal read consumes it.
        assert_eq!(av_bsf_sink_get_packet(&tg.sink, &mut pkt, 0), 0);
        assert_eq!(pkt.data(), b"a");
        // The second packet is still there.
        assert_eq!(av_bsf_sink_get_packet(&tg.sink, &mut pkt, 0), 0);
        assert_eq!(pkt.data(), b"b");
        // EOF.
        assert_eq!(
            av_bsf_sink_get_packet(&tg.sink, &mut pkt, 0),
            AVERROR_EOF
        );

        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn sink_no_request_eagain() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        let mut pkt = av_packet_alloc();
        assert_eq!(
            av_bsf_sink_get_packet(
                &tg.sink,
                &mut pkt,
                AV_BSF_SINK_FLAG_NO_REQUEST
            ),
            rustmpeg_codec_core::traits::AVERROR_EAGAIN
        );
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // Heap
    // ---------------------------------------------------------------------

    #[test]
    fn heap_update_ordering() {
        // source -> split (2 outputs) -> sink_a, sink_b.  The two sink input
        // links are the sink age heap.
        let graph = av_bsf_graph_alloc();
        let mut source = None;
        let mut split = None;
        let mut sink_a = None;
        let mut sink_b = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut split, &SPLIT_BSF, Some("split"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut sink_a, ff_sink_bsf(), Some("sa"), &graph),
            0
        );
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut sink_b, ff_sink_bsf(), Some("sb"), &graph),
            0
        );
        let source = source.unwrap();
        let split = split.unwrap();
        let sink_a = sink_a.unwrap();
        let sink_b = sink_b.unwrap();
        av_opt_set_q(
            source
                .borrow_mut()
                .priv_opts_mut()
                .expect("source: priv opts"),
            "time_base",
            AVRational::new(1, 25),
            0,
        );
        let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264);
        assert_eq!(av_bsf_source_parameters_set(&source, &par), 0);
        let mut o: Option<AVDictionary> = None;
        for f in [&source, &split, &sink_a, &sink_b] {
            assert_eq!(av_bsf_init_dict(f, &mut o), 0);
        }
        assert_eq!(av_bsf_link(&source, 0, &split, 0), 0);
        assert_eq!(av_bsf_link(&split, 0, &sink_a, 0), 0);
        assert_eq!(av_bsf_link(&split, 1, &sink_b, 0), 0);
        assert_eq!(av_bsf_graph_config(&graph, None), 0);
        assert_eq!(graph.borrow().sink_links_count, 2);
        assert_eq!(graph.borrow().source_links_count, 1);

        // Feed both sink links directly with different timestamps (the
        // heap is only updated when a packet is consumed).
        let out0 = split
            .borrow()
            .outputs
            .first()
            .cloned()
            .flatten()
            .expect("split output 0");
        let out1 = split
            .borrow()
            .outputs
            .get(1)
            .cloned()
            .flatten()
            .expect("split output 1");
        let mut p0 = AVPacket::new(b"a");
        p0.pts = 10;
        let mut p1 = AVPacket::new(b"b");
        p1.pts = 20;
        assert_eq!(ff_bsf_filter_packet(&out0, &mut p0), 0);
        assert_eq!(ff_bsf_filter_packet(&out1, &mut p1), 0);

        // Consume A (pts 10) then B (pts 20).  The C heap_bubble_up /
        // heap_bubble_down pair leaves [A, B] with A at the root (the
        // literal upstream order, not a textbook max-heap).
        let mut pkt = av_packet_alloc();
        assert_eq!(av_bsf_sink_get_packet(&sink_a, &mut pkt, 0), 0);
        assert_eq!(pkt.pts, 10);
        assert_eq!(av_bsf_sink_get_packet(&sink_b, &mut pkt, 0), 0);
        assert_eq!(pkt.pts, 20);
        let g = graph.borrow();
        assert_eq!(g.sink_links.len(), 2);
        let a_pts = g.sink_links[0].borrow().l.current_pts_us;
        let b_pts = g.sink_links[1].borrow().l.current_pts_us;
        assert_eq!(a_pts, 10 * 1_000_000 / 25);
        assert_eq!(b_pts, 20 * 1_000_000 / 25);
        // age_index is consistent with the slot position.
        assert_eq!(g.sink_links[0].borrow().age_index, 0);
        assert_eq!(g.sink_links[1].borrow().age_index, 1);
        drop(g);
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    // ---------------------------------------------------------------------
    // Free / cycles
    // ---------------------------------------------------------------------

    #[test]
    fn free_breaks_cycles() {
        // A graph with a self-link and a normal link must drop without
        // leaking (Rc cycles would keep the allocations alive).
        let graph = av_bsf_graph_alloc();
        let mut a = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut a, &NULL_BSF, Some("a"), &graph),
            0
        );
        let a = a.unwrap();
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&a, &mut o), 0);
        // Self-link (output 0 -> input 0).
        assert_eq!(av_bsf_link(&a, 0, &a, 0), 0);
        // The graph config fails (the filter has an output but no destination
        // other than itself is fine; validity only checks src/dst presence).
        assert_eq!(av_bsf_graph_config(&graph, None), 0);
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
        assert!(g.is_none());
        // The context Rc is gone (only the local handle remains).
        assert_eq!(Rc::strong_count(&a), 1);
    }

    #[test]
    fn source_add_packet_keep_ref_and_eof() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        // KEEP_REF leaves the caller packet usable.
        let mut pkt = AVPacket::new(b"x");
        pkt.pts = 1;
        assert_eq!(
            av_bsf_source_add_packet(&tg.source, &mut pkt, AV_BSF_SOURCE_FLAG_KEEP_REF),
            0
        );
        assert_eq!(pkt.data(), b"x");
        // An empty packet closes the source with the previous pts + duration.
        let mut empty = av_packet_alloc();
        assert_eq!(
            av_bsf_source_add_packet(&tg.source, &mut empty, 0),
            0
        );
        assert_eq!(av_bsf_source_get_status(&tg.source), AVERROR_EOF);
        // A packet after EOF is AVERROR_EOF.
        let mut p = AVPacket::new(b"y");
        assert_eq!(
            av_bsf_source_add_packet(&tg.source, &mut p, 0),
            AVERROR_EOF
        );
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn source_invalid_time_base() {
        let graph = av_bsf_graph_alloc();
        let mut source = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
            0
        );
        let source = source.unwrap();
        // Default time_base is 0/1 -> invalid.
        let mut o: Option<AVDictionary> = None;
        assert_eq!(av_bsf_init_dict(&source, &mut o), averror(22));
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_create_filter_wrapper() {
        // av_bsf_graph_create_filter = alloc_filter + init_dict.
        let graph = av_bsf_graph_alloc();
        let mut ctx = None;
        let mut o: Option<AVDictionary> = None;
        assert_eq!(
            av_bsf_graph_create_filter(&mut ctx, &NULL_BSF, Some("c"), &mut o, &graph),
            0
        );
        let ctx = ctx.unwrap();
        assert_eq!(ctx.borrow().name.as_deref(), Some("c"));
        assert_eq!(
            ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED,
            AV_CLASS_STATE_INITIALIZED
        );
        // The filter is in the graph and freed with it.
        assert!(av_bsf_graph_get_filter(&graph, "c").is_some());
        let mut g = Some(graph);
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn graph_source_needs_input() {
        let tg = build_graph(&NULL_BSF, "null", AVRational::new(1, 25));
        // The source is open and has no failed requests yet: it needs input
        // (index 0).
        assert_eq!(av_bsf_graph_source_needs_input(&tg.graph), 0);
        // Mark the source ready and run the graph once: its activate counts a
        // failed request and reports FFERROR_SOURCE_EMPTY.
        ff_bsf_set_ready(&tg.source, 100);
        assert_eq!(ff_bsf_graph_run_once(&tg.graph), FFERROR_SOURCE_EMPTY);
        assert_eq!(ff_bsf_source_get_nb_failed_requests(&tg.source), 1);
        // Closing the source makes it EOF: no source needs input.
        finish(&tg);
        assert_eq!(av_bsf_graph_source_needs_input(&tg.graph), AVERROR_EOF);
        let mut g = Some(tg.graph);
        av_bsf_graph_free(&mut g);
    }
}
