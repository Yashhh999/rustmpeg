//! `libavcodec/bsfgraph.c` (release/9.1) — the experimental graph-based
//! bitstream-filter API — plus the minimal graph framework it depends on.
//!
//! # Scope
//!
//! The upstream file is small but sits on top of a large framework
//! (`bsf.h`, `bsf/filters.h`, `bsf_internal.h`, `bitstreamfilter.c`,
//! `bsf.c`, `bsf/source.c`, `bsf/sink.c`, `bsf/null.c`).  This module
//! ports, literally:
//!
//! * every function of `bsfgraph.c`:
//!   [`av_bsf_graph_alloc`], [`ff_bsf_graph_remove_filter`],
//!   [`av_bsf_graph_get_filter`], [`av_bsf_graph_free`],
//!   [`av_bsf_graph_create_filter`], [`av_bsf_graph_alloc_filter`],
//!   [`av_bsf_graph_config`], [`ff_bsf_graph_update_heap`],
//!   [`ff_bsf_graph_run_once`], [`av_bsf_graph_source_needs_input`] and the
//!   static helpers `graph_check_validity`, `graph_config_links`,
//!   `graph_config_pointers`, `heap_bubble_up`, `heap_bubble_down`;
//! * the framework entry points those functions call: [`ff_bsf_alloc`],
//!   [`ff_bsf_free`], [`ff_bsf_config_links`], [`ff_bsf_activate`],
//!   [`av_bsf_init_dict`], [`av_bsf_link`], [`av_bsf_pad_get_name`],
//!   [`av_bsf_pad_get_codec_ids`], [`av_bsf_source_get_status`],
//!   [`ff_bsf_source_get_nb_failed_requests`], plus the `source`, `sink`
//!   and `null` filter descriptors needed to build runnable graphs.
//!
//! # C -> Rust mapping
//!
//! | C | Rust |
//! |---|------|
//! | `AVBitStreamFilterContext *`, `AVBitStreamFilterLink *` | [`BsfFilterRef`] = `Rc<RefCell<AVBitStreamFilterContext>>`, [`BsfLinkRef`] = `Rc<RefCell<BitStreamFilterLinkInternal>>`; pointer identity is `Rc::ptr_eq` |
//! | `AVBitStreamFilterGraph *` | [`Rc<RefCell<AVBitStreamFilterGraph>>`]; `av_bsf_graph_free` takes `&mut Option<..>` |
//! | `void *priv_data` | `Option<Box<dyn Any>>`, downcast by the filter callbacks |
//! | `const AVBitStreamFilter *` (really `FFBitStreamFilter *`) | `&'static FFBitStreamFilter` stored in the context |
//! | `AVBitStreamFilterPad *srcpad` / `*dstpad` | pad index (`usize`) into the source/destination context's pad array |
//! | `FFBitStreamFilterGraph` embedding `AVBitStreamFilterGraph` | flattened into [`AVBitStreamFilterGraph`] (public fields first) |
//! | `FFBitStreamFilterContext` embedding `AVBitStreamFilterContext` | flattened into [`AVBitStreamFilterContext`] (`state_flags`, `ready` last) |
//! | `FFBitStreamFilter` embedding `AVBitStreamFilter` | flattened into [`FFBitStreamFilter`] |
//! | `av_mallocz` / `av_realloc_array` / `av_calloc` / `av_freep` | `Vec` / `Rc`; allocation failure aborts (Rust allocator) |
//! | `av_opt_set_defaults` / `av_opt_free` | no-ops: the graph exposes its `AVClass`/option table for introspection but has no `OptObject` |
//! | `av_log(log_ctx, ...)` | [`rustmpeg_util::log::av_log`] with `Option<&OptObject>` |
//! | `av_assert0` | `assert!` (panics; C aborts) |
//!
//! # Documented limits (forced by safe Rust / the crate model)
//!
//! * The crate root is `#![forbid(unsafe_code)]`; everything is safe Rust.
//!   Consequently the graph is reference counted: `av_bsf_graph_free` drops
//!   the caller's handle and detaches the graph's filters/links, but the
//!   graph object itself lives until the last `Rc` handle is dropped (C
//!   would free it immediately; holding another pointer to a freed graph is
//!   UB upstream, so no observable behaviour is lost).
//! * [`ff_bsf_free`] detaches and uninitializes a context; the caller's
//!   `Rc` keeps the object alive until dropped (C frees it in place).
//! * The packet path (`ff_bsf_filter_packet`, `ff_bsf_request_packet`,
//!   `ff_bsf_inlink_*`, `ff_bsf_outlink_packet_wanted`,
//!   `filter_activate_default`, the link FIFOs and status forwarding) is
//!   **not** ported: it lives in `bitstreamfilter.c`, a separate module.
//!   A filter without an `activate` callback therefore has a default
//!   activation that returns `FFERROR_BSF_NOT_READY` (mapped to 0 by
//!   [`ff_bsf_activate`]), and the link FIFO is always empty.
//! * `av_bsf_init_dict` cannot apply options: the local model has no
//!   `AVOption` table behind `priv_data`.  The option dictionary is left
//!   untouched (unknown entries remain), exactly like the local
//!   `rustmpeg-codec-core::bsf` framework documents.  `av_bsf_init_str`
//!   (the `':'`-separated option parser) lives in `bitstreamfilter.c` and
//!   is not ported.
//! * `av_bsf_graph_alloc_filter`'s header comment promises `*filt_ctx =
//!   NULL` on failure, but the C code never writes it on the failure
//!   paths; the port is literal (the handle is untouched).
//! * `av_bsf_graph_config` only propagates `max_buffered_packets` when it
//!   is non-zero (C: `if (graphctx->max_buffered_packets)`); zero leaves
//!   `max_packet_queue` at `SIZE_MAX`.
//! * `graph_config_pointers` detects sources by the *descriptor* name
//!   `"source"` (`!strcmp(f->filter->name, "source")`), not by pad count
//!   alone.
//! * `heap_bubble_up` is a **max**-heap by `current_pts_us` while
//!   `heap_bubble_down` is a **min**-heap (the two upstream functions
//!   disagree).  Both are ported literally, inconsistency included; the
//!   resulting array is whatever the C code produces.
//! * `av_bsf_graph_source_needs_input` returns the *index into
//!   `source_links`*, not a filter index, and starts from `AVERROR_EOF`
//!   (negative).  `ff_bsf_source_get_nb_failed_requests` returns
//!   `unsigned`; C assigns it to `int` (implementation-defined wrap) and
//!   the port uses `as i32`.
//! * Re-entrant `RefCell` borrows (a callback borrowing a context that is
//!   already borrowed by its caller) panic where C would allow it.  The
//!   graph never does this internally; user callbacks must not either.
//!
//! # Traps (upstream behaviour worth knowing)
//!
//! * `ff_bsf_graph_run_once` picks the filter with the **largest** `ready`
//!   value; ties keep the earlier filter (`>` comparison).  It returns
//!   `AVERROR(EAGAIN)` when every `ready` is zero, and asserts
//!   `graph->nb_filters != 0`.
//! * `ff_bsf_graph_run_once` clears `ready` *before* calling
//!   `ff_bsf_activate`, which clears it again; an `activate` callback that
//!   calls `ff_bsf_set_ready` re-arms it.
//! * `graph_config_pointers` sets `age_index = -1` on **every** input and
//!   output link first, then re-numbers only the sink links.  Source links
//!   keep `age_index = -1`.  `ff_bsf_graph_update_heap` asserts
//!   `age_index >= 0` (it is only called on sink links).
//! * `graph_config_pointers` overflow checks
//!   `f->nb_inputs > INT_MAX - sink_links_count` (and the source
//!   equivalent) and returns `AVERROR(EINVAL)`.
//! * `av_bsf_link` asserts both graphs are non-NULL and equal, then
//!   returns `AVERROR(EINVAL)` for out-of-range pads, already-linked pads,
//!   uninitialized filters (`AV_CLASS_STATE_INITIALIZED`), and disjoint
//!   pad codec-id lists.
//! * `ff_bsf_config_links` is recursive over the source chain, uses the
//!   `AVLINK_UNINIT`/`AVLINK_STARTINIT`/`AVLINK_INIT` state machine
//!   (circular chains log and return 0), and fills `par`/`time_base`
//!   defaults by codec type.  The `av_assert0(!link->par && inlink->par)`
//!   guard aborts (Rust panics) when the cycle reaches an unconfigured
//!   first input, exactly like C.
//! * `av_bsf_graph_free` frees `filters[0]` repeatedly: `ff_bsf_free`
//!   removes the filter from the graph with a swap-with-last, so the loop
//!   is not order-stable (C semantics).
//!
//! # Safety
//!
//! This module contains no `unsafe` code (`#![forbid(unsafe_code)]` in the
//! crate root).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]

use std::any::Any;
use std::cell::RefCell;
use std::rc::{Rc, Weak};

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_util::error::{averror, fferrtag, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_INFO};
use rustmpeg_util::opt::{
    class_category, AVClass, AVDictionary, AVOption, AVOptionType, OptDefaultValue, OptObject,
    AV_OPT_FLAG_AUDIO_PARAM, AV_OPT_FLAG_BSF_PARAM, AV_OPT_FLAG_VIDEO_PARAM,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::utils::av_get_time_base_q;

/// `AVERROR(EAGAIN)` (errno EAGAIN).
pub const AVERROR_EAGAIN: i32 = -11;
/// `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOTSUP)`.
pub const AVERROR_ENOTSUP: i32 = averror(95);

/// `AV_BSF_FLAG_DYNAMIC_INPUTS` (`bsf.h`).
pub const AV_BSF_FLAG_DYNAMIC_INPUTS: i32 = 1 << 0;
/// `AV_BSF_FLAG_DYNAMIC_OUTPUTS` (`bsf.h`).
pub const AV_BSF_FLAG_DYNAMIC_OUTPUTS: i32 = 1 << 1;
/// `AV_BSF_FLAG_METADATA_ONLY` (`bsf.h`).
pub const AV_BSF_FLAG_METADATA_ONLY: i32 = 1 << 2;

/// `FF_BSF_PAD_FLAG_NEEDS_WRITABLE` (`bsf/filters.h`).
pub const FF_BSF_PAD_FLAG_NEEDS_WRITABLE: i32 = 1 << 0;
/// `FF_BSF_PAD_FLAG_FREE_NAME` (`bsf/filters.h`).
pub const FF_BSF_PAD_FLAG_FREE_NAME: i32 = 1 << 1;

/// `AV_BSF_SOURCE_FLAG_PUSH` (`bsf.h`).
pub const AV_BSF_SOURCE_FLAG_PUSH: i32 = 1 << 0;
/// `AV_BSF_SOURCE_FLAG_KEEP_REF` (`bsf.h`).
pub const AV_BSF_SOURCE_FLAG_KEEP_REF: i32 = 1 << 1;

/// `AV_BSF_SINK_FLAG_PEEK` (`bsf.h`).
pub const AV_BSF_SINK_FLAG_PEEK: i32 = 1 << 0;
/// `AV_BSF_SINK_FLAG_NO_REQUEST` (`bsf.h`).
pub const AV_BSF_SINK_FLAG_NO_REQUEST: i32 = 1 << 1;

/// `FFERROR_BSF_NOT_READY` (`bsf/filters.h`, `FFERRTAG('N','R','D','Y')`).
pub const FFERROR_BSF_NOT_READY: i32 = fferrtag(b'N', b'R', b'D', b'Y');
/// `FFERROR_SOURCE_EMPTY` (`bsf/filters.h`, `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_SOURCE_EMPTY: i32 = fferrtag(b'M', b'P', b'T', b'Y');

/// `AV_CLASS_STATE_INITIALIZED` (`libavutil/opt.h`).
pub const AV_CLASS_STATE_INITIALIZED: u32 = 1 << 0;

/// `AVLINK_UNINIT` (`bsf_internal.h`).
pub const AVLINK_UNINIT: i32 = 0;
/// `AVLINK_STARTINIT` (`bsf_internal.h`).
pub const AVLINK_STARTINIT: i32 = 1;
/// `AVLINK_INIT` (`bsf_internal.h`).
pub const AVLINK_INIT: i32 = 2;

/// A handle to a filter context (`AVBitStreamFilterContext *` in C).
pub type BsfFilterRef = Rc<RefCell<AVBitStreamFilterContext>>;
/// A handle to a link (`AVBitStreamFilterLink *` / `BitStreamFilterLinkInternal *`).
pub type BsfLinkRef = Rc<RefCell<BitStreamFilterLinkInternal>>;

// ===========================================================================
// AVBitStreamFilterPad (bsf/filters.h)
// ===========================================================================

/// `AVBitStreamFilterPad` (`bsf/filters.h`).
///
/// Only the fields consumed by the graph machinery are present:
/// `filter` / `request_packet` belong to the packet path
/// (`bitstreamfilter.c`), which is not ported.
#[derive(Clone, Copy, Default)]
pub struct AVBitStreamFilterPad {
    /// Pad name (NULL if the pad is never referenced by name).
    pub name: Option<&'static str>,
    /// Codec IDs supported by the pad (`None` = any codec; the C
    /// `AV_CODEC_ID_NONE` terminator is not part of the slice).
    pub codec_ids: Option<&'static [i32]>,
    /// Combination of `FF_BSF_PAD_FLAG_*`.
    pub flags: i32,
    /// Link configuration callback (`config_props`).
    pub config_props: Option<fn(&BsfLinkRef) -> i32>,
}

/// `ff_default_bsf_pad` (`bitstreamfilter.c`): `{ .name = "default" }`.
pub static FF_DEFAULT_BSF_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    config_props: None,
};

// ===========================================================================
// AVBitStreamFilterLink / BitStreamFilterLinkInternal (bsf/filters.h, bsf_internal.h)
// ===========================================================================

/// `AVBitStreamFilterLink` (`bsf/filters.h`).
///
/// `srcpad` / `dstpad` are pad *indices* (C stores pointers into the
/// source/destination pad arrays, which are stable after allocation).
#[derive(Default)]
pub struct AVBitStreamFilterLink {
    /// Source filter.
    pub src: Option<BsfFilterRef>,
    /// Index of the output pad on the source filter.
    pub srcpad: usize,
    /// Destination filter.
    pub dst: Option<BsfFilterRef>,
    /// Index of the input pad on the destination filter.
    pub dstpad: usize,
    /// Graph the link belongs to.
    pub graph: Option<Weak<RefCell<AVBitStreamFilterGraph>>>,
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

/// `BitStreamFilterLinkInternal` (`bsf_internal.h`).
///
/// The packet FIFO and the full status machinery are not ported (see the
/// module docs); `status_in` / `status_in_pts` are kept because
/// `av_bsf_source_get_status` reads them.
#[derive(Default)]
pub struct BitStreamFilterLinkInternal {
    /// The public link.
    pub l: AVBitStreamFilterLink,
    /// True if a packet is currently wanted on the output of this filter.
    pub packet_blocked_in: i32,
    /// Link input status (0 = none).
    pub status_in: i32,
    /// Timestamp of the input status change.
    pub status_in_pts: i64,
    /// Link output status (0 = none).
    pub status_out: i32,
    /// True if a packet is currently wanted on the output of this filter.
    pub packet_wanted_out: i32,
    /// Index in the sink-link age array (-1 = not a sink link).
    pub age_index: i32,
    /// Stage of the initialization of the link properties.
    pub init_state: i32,
}

impl BitStreamFilterLinkInternal {
    /// `ff_link_internal()` is a no-op cast in C; here the struct is used
    /// directly.  Convenience accessor for the public link.
    #[must_use]
    pub fn link(&self) -> &AVBitStreamFilterLink {
        &self.l
    }
}

// ===========================================================================
// FFBitStreamFilter / AVBitStreamFilterContext (bsf_internal.h, bsf.h)
// ===========================================================================

/// `FFBitStreamFilter` (`bsf_internal.h`).
///
/// C embeds the public `AVBitStreamFilter` as the first member and casts
/// `const AVBitStreamFilter *` to `const FFBitStreamFilter *`; the Rust
/// descriptor flattens both.  `priv_data_size` becomes a `create` factory
/// (Rust values are sized), and the legacy `init` / `filter` / `close` /
/// `flush` callbacks (the `AVBSFContext` API) are not part of the graph
/// framework.
pub struct FFBitStreamFilter {
    /// Filter name.
    pub name: &'static str,
    /// Codec IDs supported (`None` = any codec; no `AV_CODEC_ID_NONE`
    /// terminator in the slice).
    pub codec_ids: Option<&'static [i32]>,
    /// Private option class (NULL for filters without options).
    pub priv_class: Option<AVClass>,
    /// Allocates the zeroed private data (`priv_data_size` + `av_mallocz`).
    pub create: fn() -> Box<dyn Any>,
    /// Graph-based pre-initialization callback.
    pub preinit: Option<fn(&mut AVBitStreamFilterContext) -> i32>,
    /// Graph-based initialization callback (`av_bsf_init_dict`).
    pub init2: Option<fn(&mut AVBitStreamFilterContext) -> i32>,
    /// Graph-based uninitialization callback (`ff_bsf_free`).
    pub uninit: Option<fn(&mut AVBitStreamFilterContext)>,
    /// Activation callback (`ff_bsf_activate`).
    pub activate: Option<fn(&mut AVBitStreamFilterContext) -> i32>,
    /// Static input pads.
    pub inputs: &'static [AVBitStreamFilterPad],
    /// Static output pads.
    pub outputs: &'static [AVBitStreamFilterPad],
}

/// `AVBitStreamFilterContext` + `FFBitStreamFilterContext` (`bsf.h` +
/// `bsf_internal.h`), flattened.
pub struct AVBitStreamFilterContext {
    /// A class for logging and AVOptions.
    pub av_class: Option<AVClass>,
    /// The bitstream filter this context is an instance of.
    pub filter: &'static FFBitStreamFilter,
    /// Name of this filter instance (NULL if none).
    pub name: Option<String>,
    /// Array of input pads (a copy of the descriptor's pads).
    pub input_pads: Vec<AVBitStreamFilterPad>,
    /// Array of input links (NULL until linked).
    pub inputs: Vec<Option<BsfLinkRef>>,
    /// Number of input pads.
    pub nb_inputs: u32,
    /// Array of output pads (a copy of the descriptor's pads).
    pub output_pads: Vec<AVBitStreamFilterPad>,
    /// Array of output links (NULL until linked).
    pub outputs: Vec<Option<BsfLinkRef>>,
    /// Number of output pads.
    pub nb_outputs: u32,
    /// Opaque filter-specific private data.
    pub priv_data: Option<Box<dyn Any>>,
    /// Filter graph this filter belongs to.
    pub graph: Option<Weak<RefCell<AVBitStreamFilterGraph>>>,
    /// `FFBitStreamFilterContext.state_flags` (`AV_CLASS_STATE_*`).
    pub state_flags: u32,
    /// `FFBitStreamFilterContext.ready`: non-zero means the filter needs
    /// activating; higher = more urgent.
    pub ready: u32,
}

// ===========================================================================
// AVBitStreamFilterGraph / FFBitStreamFilterGraph (bsf.h, bsf_internal.h)
// ===========================================================================

/// `AVBitStreamFilterGraph` + `FFBitStreamFilterGraph` (`bsf.h` +
/// `bsf_internal.h`), flattened.  The public fields come first, exactly
/// like the C embedding.
pub struct AVBitStreamFilterGraph {
    /// A class for logging and AVOptions.
    pub av_class: Option<AVClass>,
    /// The filter instances.
    pub filters: Vec<BsfFilterRef>,
    /// Number of filters.
    pub nb_filters: u32,
    /// Maximum number of buffered packets in the graph (0 = no limit);
    /// must be set before [`av_bsf_graph_config`].
    pub max_buffered_packets: u32,
    /// `FFBitStreamFilterGraph.sink_links`.
    pub sink_links: Vec<BsfLinkRef>,
    /// `FFBitStreamFilterGraph.source_links`.
    pub source_links: Vec<BsfLinkRef>,
    /// `FFBitStreamFilterGraph.sink_links_count`.
    pub sink_links_count: i32,
    /// `FFBitStreamFilterGraph.source_links_count`.
    pub source_links_count: i32,
    /// `FFBitStreamFilterGraph.max_packet_queue` (`SIZE_MAX` = no limit).
    pub max_packet_queue: usize,
    /// `FFBitStreamFilterGraph.packets_queued`.
    pub packets_queued: usize,
}

// ===========================================================================
// AVClass helpers
// ===========================================================================

/// `filtergraph_options` + `filtergraph_class` (`bsfgraph.c`).
fn filtergraph_class() -> AVClass {
    let offset = core::mem::offset_of!(AVBitStreamFilterGraph, max_buffered_packets);
    let option = AVOption::new(
        "max_buffered_packets",
        "maximum number of buffered packets allowed",
        offset,
        AVOptionType::UINT,
        OptDefaultValue::Int(0),
    )
    .range(0.0, u32::MAX as f64)
    .flags_bits(AV_OPT_FLAG_BSF_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_VIDEO_PARAM);
    let mut class = AVClass::with_options("AVBitStreamFilterGraph", vec![option]);
    class.category = class_category::BITSTREAM_FILTER;
    class
}

/// `bitstreamfilter_class` (`bitstreamfilter.c`).
fn bitstreamfilter_class() -> AVClass {
    let mut class = AVClass::new("AVBitStreamFilterContext");
    class.category = class_category::BITSTREAM_FILTER;
    class
}

/// `av_default_item_name` for the graph class.
#[must_use]
pub fn av_bsf_graph_default_item_name(_obj: &OptObject) -> &'static str {
    "AVBitStreamFilterGraph"
}

// ===========================================================================
// Framework: ff_bsf_alloc / ff_bsf_free (bitstreamfilter.c)
// ===========================================================================

/// `ff_bsf_alloc()` (`bitstreamfilter.c`).
///
/// Allocates a zeroed context, duplicates the instance name, creates the
/// private data, copies the static pads and allocates the (empty) link
/// arrays.  `preinit` runs before the context is returned.  Rust allocation
/// cannot fail; only a failing `preinit` returns an error (and, like C, its
/// `uninit` is *not* called on that path).
pub fn ff_bsf_alloc(
    filter: &'static FFBitStreamFilter,
    inst_name: Option<&str>,
) -> Result<BsfFilterRef, i32> {
    let priv_data = (filter.create)();
    let nb_inputs = filter.inputs.len();
    let nb_outputs = filter.outputs.len();
    let mut ctx = AVBitStreamFilterContext {
        av_class: Some(bitstreamfilter_class()),
        filter,
        name: inst_name.map(str::to_string),
        input_pads: filter.inputs.to_vec(),
        inputs: vec![None; nb_inputs],
        nb_inputs: nb_inputs as u32,
        output_pads: filter.outputs.to_vec(),
        outputs: vec![None; nb_outputs],
        nb_outputs: nb_outputs as u32,
        priv_data: Some(priv_data),
        graph: None,
        state_flags: 0,
        ready: 0,
    };

    if let Some(preinit) = filter.preinit {
        let ret = preinit(&mut ctx);
        if ret < 0 {
            return Err(ret);
        }
    }

    // av_opt_set_defaults(ctx) and the priv_class defaults are no-ops (no
    // OptObject behind the context; see the module docs).
    Ok(Rc::new(RefCell::new(ctx)))
}

/// `free_link()` (`bitstreamfilter.c`): clears the peer's slot and drops
/// the link.  The link itself is dropped by the caller.
fn free_link(link: &BsfLinkRef) {
    let (src, srcpad, dst, dstpad) = {
        let l = link.borrow();
        (
            l.l.src.clone(),
            l.l.srcpad,
            l.l.dst.clone(),
            l.l.dstpad,
        )
    };
    if let Some(src) = src {
        let mut s = src.borrow_mut();
        if srcpad < s.outputs.len() {
            s.outputs[srcpad] = None;
        }
    }
    if let Some(dst) = dst {
        let mut d = dst.borrow_mut();
        if dstpad < d.inputs.len() {
            d.inputs[dstpad] = None;
        }
    }
}

/// `ff_bsf_free()` (`bitstreamfilter.c`).
///
/// Removes the context from its graph, runs `uninit`, frees every link (and
/// clears the peer slots), and drops the private data / pads / name.  The
/// caller's `Rc` keeps the context object itself alive until dropped (C
/// frees it in place; see the module docs).
pub fn ff_bsf_free(ctx: &BsfFilterRef) {
    // if (ctx->graph) ff_bsf_graph_remove_filter(ctx->graph, ctx);
    let graph = ctx.borrow().graph.as_ref().and_then(Weak::upgrade);
    if let Some(graph) = graph {
        ff_bsf_graph_remove_filter(&graph, ctx);
    }

    // if (ff_bsf(ctx->filter)->uninit) ff_bsf(ctx->filter)->uninit(ctx);
    // (Copy the fn pointer out first: the Ref temporary must not live
    // across the mutable borrow below.)
    let uninit = ctx.borrow().filter.uninit;
    if let Some(uninit) = uninit {
        uninit(&mut ctx.borrow_mut());
    }

    // Take the link arrays out first so free_link() can borrow the peer
    // contexts (possibly this one) without a re-entrant RefCell borrow.
    let (inputs, outputs) = {
        let mut c = ctx.borrow_mut();
        let inputs = std::mem::take(&mut c.inputs);
        let outputs = std::mem::take(&mut c.outputs);
        c.nb_inputs = 0;
        c.nb_outputs = 0;
        (inputs, outputs)
    };
    for link in inputs.into_iter().flatten().chain(outputs.into_iter().flatten()) {
        free_link(&link);
    }

    let mut c = ctx.borrow_mut();
    c.priv_data = None;
    c.name = None;
    c.input_pads.clear();
    c.output_pads.clear();
}

// ===========================================================================
// Framework: av_bsf_init_dict (bitstreamfilter.c)
// ===========================================================================

/// `av_bsf_init_dict()` (`bitstreamfilter.c`).
///
/// Checks `AV_CLASS_STATE_INITIALIZED`, applies the generic options (a
/// no-op here: there is no `OptObject`, so `*options` is left untouched
/// exactly like the local framework's documented behaviour), runs `init2`
/// and sets the initialized flag.
pub fn av_bsf_init_dict(
    ctx: &BsfFilterRef,
    _options: Option<&mut Option<AVDictionary>>,
) -> i32 {
    let mut c = ctx.borrow_mut();
    if c.state_flags & AV_CLASS_STATE_INITIALIZED != 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Filter already initialized\n",
        );
        return AVERROR_EINVAL;
    }

    // av_opt_set_dict2(ctx, options, AV_OPT_SEARCH_CHILDREN): no AVOption
    // class -> returns 0 and leaves the dictionary unchanged.
    let ret = if let Some(init2) = c.filter.init2 {
        init2(&mut c)
    } else {
        0
    };
    if ret < 0 {
        return ret;
    }

    c.state_flags |= AV_CLASS_STATE_INITIALIZED;
    0
}

// ===========================================================================
// Framework: av_bsf_link (bitstreamfilter.c)
// ===========================================================================

/// `av_bsf_link()` (`bitstreamfilter.c`).
///
/// # Panics
///
/// Asserts (C `av_assert0`) that both contexts have a graph and that the
/// graphs are the same object.
pub fn av_bsf_link(src: &BsfFilterRef, srcpad: u32, dst: &BsfFilterRef, dstpad: u32) -> i32 {
    {
        let s = src.borrow();
        let d = dst.borrow();
        let sg = s.graph.as_ref().and_then(Weak::upgrade);
        let dg = d.graph.as_ref().and_then(Weak::upgrade);
        assert!(sg.is_some(), "av_bsf_link: src->graph");
        assert!(dg.is_some(), "av_bsf_link: dst->graph");
        assert!(
            Rc::ptr_eq(sg.as_ref().unwrap(), dg.as_ref().unwrap()),
            "av_bsf_link: src->graph == dst->graph"
        );

        if s.nb_outputs <= srcpad
            || d.nb_inputs <= dstpad
            || s.outputs[srcpad as usize].is_some()
            || d.inputs[dstpad as usize].is_some()
        {
            return AVERROR_EINVAL;
        }

        if s.state_flags & AV_CLASS_STATE_INITIALIZED == 0
            || d.state_flags & AV_CLASS_STATE_INITIALIZED == 0
        {
            av_log(
                None,
                AV_LOG_ERROR,
                "Filters must be initialized before linking.\n",
            );
            return AVERROR_EINVAL;
        }

        if let (Some(scids), Some(dcids)) = (
            s.output_pads[srcpad as usize].codec_ids,
            d.input_pads[dstpad as usize].codec_ids,
        ) {
            let mut found = false;
            'outer: for &sc in scids {
                for &dc in dcids {
                    if sc == dc {
                        found = true;
                        break 'outer;
                    }
                }
            }
            if !found {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "No common codec id between source and dest pads\n",
                );
                return AVERROR_EINVAL;
            }
        }
    }

    // C av_mallocz()s the link: every field starts zeroed (current_pts is
    // 0, not AV_NOPTS_VALUE; age_index is 0, not -1).  ff_bsf_config_links
    // later sets current_pts/current_pts_us to AV_NOPTS_VALUE and
    // graph_config_pointers renumbers the sink links.
    let graph = src.borrow().graph.clone();
    let mut link = BitStreamFilterLinkInternal::default();
    link.l.src = Some(Rc::clone(src));
    link.l.srcpad = srcpad as usize;
    link.l.dst = Some(Rc::clone(dst));
    link.l.dstpad = dstpad as usize;
    link.l.graph = graph;
    let link = Rc::new(RefCell::new(link));

    src.borrow_mut().outputs[srcpad as usize] = Some(Rc::clone(&link));
    dst.borrow_mut().inputs[dstpad as usize] = Some(link);
    0
}

// ===========================================================================
// Framework: pad accessors (bitstreamfilter.c)
// ===========================================================================

/// `av_bsf_pad_get_name()`.
#[must_use]
pub fn av_bsf_pad_get_name(pads: &[AVBitStreamFilterPad], pad_idx: usize) -> Option<&'static str> {
    pads[pad_idx].name
}

/// `av_bsf_pad_get_codec_ids()`.
#[must_use]
pub fn av_bsf_pad_get_codec_ids(
    pads: &[AVBitStreamFilterPad],
    pad_idx: usize,
) -> Option<&'static [i32]> {
    pads[pad_idx].codec_ids
}

// ===========================================================================
// Framework: ff_bsf_config_links (bitstreamfilter.c)
// ===========================================================================

/// `ff_bsf_config_links()` (`bitstreamfilter.c`).
///
/// Recursively configures the source chain of every input link, then calls
/// the source output pad's and destination input pad's `config_props`.
/// The `AVLINK_*` state machine detects circular chains.
pub fn ff_bsf_config_links(filter: &BsfFilterRef) -> i32 {
    let nb_inputs = filter.borrow().nb_inputs;
    for i in 0..nb_inputs {
        let link = {
            let f = filter.borrow();
            f.inputs[i as usize].clone()
        };
        let Some(link) = link else {
            continue;
        };

        let (src, dst, srcpad, dstpad) = {
            let l = link.borrow();
            (l.l.src.clone(), l.l.dst.clone(), l.l.srcpad, l.l.dstpad)
        };
        let (Some(src), Some(dst)) = (src, dst) else {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("Not all input and output are properly linked ({i}).\n"),
            );
            return AVERROR_EINVAL;
        };

        let inlink = {
            let s = src.borrow();
            if s.nb_inputs > 0 {
                s.inputs[0].clone()
            } else {
                None
            }
        };

        {
            let mut l = link.borrow_mut();
            l.l.current_pts = AV_NOPTS_VALUE;
            l.l.current_pts_us = AV_NOPTS_VALUE;
        }

        match link.borrow().init_state {
            AVLINK_INIT => continue,
            AVLINK_STARTINIT => {
                av_log(None, AV_LOG_INFO, "circular filter chain detected\n");
                return 0;
            }
            AVLINK_UNINIT => {}
            _ => continue,
        }
        link.borrow_mut().init_state = AVLINK_STARTINIT;

        let ret = ff_bsf_config_links(&src);
        if ret < 0 {
            return ret;
        }

        let config_link = src.borrow().output_pads[srcpad].config_props;
        if config_link.is_none() {
            let src_nb_inputs = src.borrow().nb_inputs;
            if src_nb_inputs != 1 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "Source filters and filters with more than one input must set config_props() callbacks on all outputs\n",
                );
                return AVERROR_EINVAL;
            }
        }

        // link->par = inlink ? avcodec_parameters_copy(inlink->par) : avcodec_parameters_alloc();
        {
            let mut l = link.borrow_mut();
            if let Some(inlink) = &inlink {
                // av_assert0(!link->par && inlink->par)
                assert!(
                    l.l.par.is_none() && inlink.borrow().l.par.is_some(),
                    "ff_bsf_config_links: !link->par && inlink->par"
                );
                l.l.par = inlink.borrow().l.par.clone();
            } else {
                l.l.par = Some(AVCodecParameters::default());
            }
        }

        if let Some(config_link) = config_link {
            let ret = config_link(&link);
            if ret < 0 {
                let name = src.borrow().name.clone().unwrap_or_default();
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Failed to configure output pad on {name}\n"),
                );
                return ret;
            }
        }

        // Time base defaults by codec type.
        {
            let mut l = link.borrow_mut();
            let codec_type = l.l.par.as_ref().map_or(0, |p| p.codec_type);
            match codec_type {
                AVMEDIA_TYPE_VIDEO => {
                    if l.l.time_base.num == 0 && l.l.time_base.den == 0 {
                        l.l.time_base = match &inlink {
                            Some(inlink) => inlink.borrow().l.time_base,
                            None => av_get_time_base_q(),
                        };
                    }
                }
                AVMEDIA_TYPE_AUDIO => {
                    if let Some(inlink) = &inlink
                        && l.l.time_base.num == 0
                        && l.l.time_base.den == 0
                    {
                        l.l.time_base = inlink.borrow().l.time_base;
                    }
                    if l.l.time_base.num == 0 && l.l.time_base.den == 0 {
                        let sample_rate = l.l.par.as_ref().map_or(0, |p| p.sample_rate);
                        l.l.time_base = AVRational::new(1, sample_rate);
                    }
                }
                _ => {}
            }

            let dstpad_codec_ids = dst.borrow().input_pads[dstpad].codec_ids;
            if let Some(codec_ids) = dstpad_codec_ids {
                let codec_id = l.l.par.as_ref().map_or(0, |p| p.codec_id);
                if !codec_ids.contains(&codec_id) {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        &format!(
                            "Unsupported input codec id {codec_id}. Supported input pad codecs are: \n"
                        ),
                    );
                    return AVERROR_EINVAL;
                }
            }
        }

        let dst_config_link = dst.borrow().input_pads[dstpad].config_props;
        if let Some(config_link) = dst_config_link {
            let ret = config_link(&link);
            if ret < 0 {
                let name = dst.borrow().name.clone().unwrap_or_default();
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Failed to configure input pad on {name}\n"),
                );
                return ret;
            }
        }

        link.borrow_mut().init_state = AVLINK_INIT;
    }

    0
}

// ===========================================================================
// Framework: activation (bitstreamfilter.c)
// ===========================================================================

/// `ff_bsf_set_ready()`: `ctxi->ready = FFMAX(ctxi->ready, priority)`.
pub fn ff_bsf_set_ready(filter: &BsfFilterRef, priority: u32) {
    let mut f = filter.borrow_mut();
    f.ready = f.ready.max(priority);
}

/// `filter_unblock()`: clears `packet_blocked_in` on all outputs.
fn filter_unblock(filter: &BsfFilterRef) {
    let outputs = {
        let f = filter.borrow();
        f.outputs.iter().filter_map(|o| o.clone()).collect::<Vec<_>>()
    };
    for out in outputs {
        out.borrow_mut().packet_blocked_in = 0;
    }
}

/// `ff_bsf_link_set_in_status()`.
pub fn ff_bsf_link_set_in_status(link: &BsfLinkRef, status: i32, pts: i64) {
    let dst = {
        let mut l = link.borrow_mut();
        if l.status_in == status {
            return;
        }
        assert_eq!(l.status_in, 0, "ff_bsf_link_set_in_status: !status_in");
        l.status_in = status;
        l.status_in_pts = pts;
        l.packet_wanted_out = 0;
        l.packet_blocked_in = 0;
        l.l.dst.clone()
    };
    if let Some(dst) = dst {
        filter_unblock(&dst);
        ff_bsf_set_ready(&dst, 200);
    }
}

/// `ff_bsf_outlink_get_status()`: returns `li->status_in`.
#[must_use]
pub fn ff_bsf_outlink_get_status(link: &BsfLinkRef) -> i32 {
    link.borrow().status_in
}

/// `ff_bsf_activate()`.
///
/// Clears `ready`, calls the filter's `activate` callback (or the default
/// activation, which is a no-op returning `FFERROR_BSF_NOT_READY` because
/// the packet path is not ported), and maps `FFERROR_BSF_NOT_READY` to 0.
pub fn ff_bsf_activate(ctx: &BsfFilterRef) -> i32 {
    let mut c = ctx.borrow_mut();
    c.ready = 0;
    let ret = if let Some(activate) = c.filter.activate {
        activate(&mut c)
    } else {
        // filter_activate_default(): the packet/status forwarding machinery
        // is bitstreamfilter.c and is not ported (see module docs).
        FFERROR_BSF_NOT_READY
    };
    if ret == FFERROR_BSF_NOT_READY {
        0
    } else {
        ret
    }
}

// ===========================================================================
// Framework: source filter (bsf/source.c, minimal)
// ===========================================================================

/// `SourceContext` (`bsf/source.c`), minimal: the fields the graph reads.
#[derive(Default)]
pub struct SourceContext {
    /// `par`.
    pub par: AVCodecParameters,
    /// `time_base` option.
    pub time_base: AVRational,
    /// `nb_failed_requests`.
    pub nb_failed_requests: u32,
    /// `eof`.
    pub eof: bool,
    /// `last_pts`.
    pub last_pts: i64,
}

/// `source_outputs[0]` (`bsf/source.c`).
pub static SOURCE_OUTPUT_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    config_props: Some(source_config_props),
};

/// `config_props` of the source output pad: copies the time base and
/// parameters onto the link.
fn source_config_props(link: &BsfLinkRef) -> i32 {
    let (time_base, par) = {
        let l = link.borrow();
        let src = l.l.src.as_ref().expect("source link src");
        let c = src.borrow();
        let s = c
            .priv_data
            .as_ref()
            .and_then(|p| p.downcast_ref::<SourceContext>())
            .expect("source priv_data");
        (s.time_base, s.par.clone())
    };
    let mut l = link.borrow_mut();
    l.l.time_base = time_base;
    l.l.par = Some(par);
    0
}

/// `activate` of the source filter (`bsf/source.c`).
pub fn source_activate(ctx: &mut AVBitStreamFilterContext) -> i32 {
    let outlink = match ctx.outputs.first().and_then(|o| o.as_ref()) {
        Some(o) => Rc::clone(o),
        None => return 0,
    };
    let s = ctx
        .priv_data
        .as_mut()
        .and_then(|p| p.downcast_mut::<SourceContext>())
        .expect("source priv_data");

    if !s.eof && ff_bsf_outlink_get_status(&outlink) != 0 {
        s.eof = true;
        return 0;
    }

    if s.eof {
        ff_bsf_link_set_in_status(&outlink, AVERROR_EOF, s.last_pts);
        return 0;
    }

    s.nb_failed_requests += 1;
    FFERROR_SOURCE_EMPTY
}

/// `ff_source_bsf` (`bsf/source.c`).
pub static FF_SOURCE_BSF: FFBitStreamFilter = FFBitStreamFilter {
    name: "source",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(SourceContext::default()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(source_activate),
    inputs: &[],
    outputs: &[SOURCE_OUTPUT_PAD],
};

/// `av_bsf_source_get_status()` (`bsf/source.c`).
///
/// Returns `AVERROR_EOF` once the source is closed (or the downstream link
/// status is set), 0 otherwise.  A context that is not a `source` filter
/// yields `AVERROR_EOF`.
pub fn av_bsf_source_get_status(ctx: &BsfFilterRef) -> i32 {
    let mut c = ctx.borrow_mut();
    let status = c
        .outputs
        .first()
        .and_then(|o| o.as_ref())
        .map_or(0, ff_bsf_outlink_get_status);
    let Some(s) = c
        .priv_data
        .as_mut()
        .and_then(|p| p.downcast_mut::<SourceContext>())
    else {
        return AVERROR_EOF;
    };
    if !s.eof && status != 0 {
        s.eof = true;
    }
    if s.eof {
        AVERROR_EOF
    } else {
        0
    }
}

/// `ff_bsf_source_get_nb_failed_requests()` (`bsf/source.c`).
#[must_use]
pub fn ff_bsf_source_get_nb_failed_requests(ctx: &BsfFilterRef) -> u32 {
    let c = ctx.borrow();
    c.priv_data
        .as_ref()
        .and_then(|p| p.downcast_ref::<SourceContext>())
        .map_or(0, |s| s.nb_failed_requests)
}

// ===========================================================================
// Framework: sink filter (bsf/sink.c, minimal)
// ===========================================================================

/// `BufferSinkContext` (`bsf/sink.c`), minimal.
#[derive(Default)]
pub struct SinkContext {
    /// `warning_limit`.
    pub warning_limit: u32,
}

/// `ff_default_bsf_pad` used as the sink's single input.
pub static SINK_INPUT_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
    name: Some("default"),
    codec_ids: None,
    flags: 0,
    config_props: None,
};

/// `activate` of the sink filter.
///
/// Upstream grows `warning_limit` by 10x when
/// `av_container_fifo_can_read(li->fifo) >= warning_limit`; the FIFO is
/// always empty here (the packet path is not ported), so the condition is
/// never true and the callback is a no-op.
fn sink_activate(_ctx: &mut AVBitStreamFilterContext) -> i32 {
    0
}

/// `ff_sink_bsf` (`bsf/sink.c`).
pub static FF_SINK_BSF: FFBitStreamFilter = FFBitStreamFilter {
    name: "sink",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(SinkContext::default()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: Some(sink_activate),
    inputs: &[SINK_INPUT_PAD],
    outputs: &[],
};

// ===========================================================================
// Framework: null filter (bsf/null.c, minimal)
// ===========================================================================

/// `ff_null_bsf` (`bsf/null.c`): no `activate` callback, one default input
/// and one default output.
pub static FF_NULL_BSF: FFBitStreamFilter = FFBitStreamFilter {
    name: "null",
    codec_ids: None,
    priv_class: None,
    create: || Box::new(()),
    preinit: None,
    init2: None,
    uninit: None,
    activate: None,
    inputs: &[FF_DEFAULT_BSF_PAD],
    outputs: &[FF_DEFAULT_BSF_PAD],
};

// ===========================================================================
// bsfgraph.c: graph allocation / destruction
// ===========================================================================

/// `av_bsf_graph_alloc()`.
///
/// C returns NULL on allocation failure; Rust allocation aborts, so the
/// handle is returned directly.  `max_buffered_packets` is 0 (no limit) and
/// `max_packet_queue` is `SIZE_MAX`.
#[must_use]
pub fn av_bsf_graph_alloc() -> Rc<RefCell<AVBitStreamFilterGraph>> {
    Rc::new(RefCell::new(AVBitStreamFilterGraph {
        av_class: Some(filtergraph_class()),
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
///
/// Finds `filter` by pointer identity, swaps it with the last filter,
/// decrements `nb_filters`, clears `filter->graph` and the `graph` field of
/// every output link.  A filter that is not in the graph is a no-op.
pub fn ff_bsf_graph_remove_filter(graph: &Rc<RefCell<AVBitStreamFilterGraph>>, filter: &BsfFilterRef) {
    let removed = {
        let mut g = graph.borrow_mut();
        let Some(i) = g.filters.iter().position(|f| Rc::ptr_eq(f, filter)) else {
            return;
        };
        let removed = g.filters.swap_remove(i);
        g.nb_filters = g.filters.len() as u32;
        removed
    };

    let mut f = removed.borrow_mut();
    f.graph = None;
    for out in f.outputs.iter().flatten() {
        out.borrow_mut().l.graph = None;
    }
}

/// `av_bsf_graph_get_filter()`.
///
/// Linear search by instance name (`strcmp`); the first match wins.  Filters
/// without a name are skipped.
pub fn av_bsf_graph_get_filter(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    name: &str,
) -> Option<BsfFilterRef> {
    let g = graph.borrow();
    for f in &g.filters {
        let fb = f.borrow();
        if fb.name.as_deref() == Some(name) {
            return Some(Rc::clone(f));
        }
    }
    None
}

/// `av_bsf_graph_free()`.
///
/// Frees every filter (`ff_bsf_free(graph->filters[0])` in a loop), the
/// sink/source link arrays, the option object and the graph itself.  The
/// caller's handle is set to `None`.
pub fn av_bsf_graph_free(graphp: &mut Option<Rc<RefCell<AVBitStreamFilterGraph>>>) {
    let Some(graph) = graphp.take() else {
        return;
    };

    // Take the filters out first: ff_bsf_free() removes the filter from the
    // graph, and holding the graph borrow across that would be re-entrant.
    let filters = {
        let mut g = graph.borrow_mut();
        g.nb_filters = 0;
        std::mem::take(&mut g.filters)
    };
    for f in filters {
        ff_bsf_free(&f);
    }

    let mut g = graph.borrow_mut();
    g.sink_links.clear();
    g.source_links.clear();
    g.sink_links_count = 0;
    g.source_links_count = 0;
    g.packets_queued = 0;
    // av_opt_free(graph): no OptObject (see module docs).
}

// ===========================================================================
// bsfgraph.c: filter creation
// ===========================================================================

/// `av_bsf_graph_create_filter()`.
///
/// Convenience wrapper: [`av_bsf_graph_alloc_filter`] followed by
/// [`av_bsf_init_dict`].  On failure the filter is freed and `*filt_ctx` is
/// set to `None`.
pub fn av_bsf_graph_create_filter(
    filt_ctx: Option<&mut Option<BsfFilterRef>>,
    filt: &'static FFBitStreamFilter,
    name: Option<&str>,
    options: Option<&mut Option<AVDictionary>>,
    graph_ctx: &Rc<RefCell<AVBitStreamFilterGraph>>,
) -> i32 {
    let mut s: Option<BsfFilterRef> = None;
    let ret = av_bsf_graph_alloc_filter(Some(&mut s), filt, name, graph_ctx);
    if ret < 0 {
        return ret;
    }

    let ret = av_bsf_init_dict(s.as_ref().expect("allocated filter"), options);
    if ret < 0 {
        ff_bsf_free(s.as_ref().expect("allocated filter"));
        if let Some(fc) = filt_ctx {
            *fc = None;
        }
        return ret;
    }

    if let Some(fc) = filt_ctx {
        *fc = s;
    }
    0
}

/// `av_bsf_graph_alloc_filter()`.
///
/// Rejects descriptors without `activate`, inputs or outputs
/// (`AVERROR(ENOTSUP)`), appends a new context to the graph and sets
/// `s->graph`.  On failure `*filt_ctx` is *not* touched (literal C; see the
/// module docs).
pub fn av_bsf_graph_alloc_filter(
    filt_ctx: Option<&mut Option<BsfFilterRef>>,
    filter: &'static FFBitStreamFilter,
    name: Option<&str>,
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
) -> i32 {
    if filter.activate.is_none() && filter.inputs.is_empty() && filter.outputs.is_empty() {
        return AVERROR_ENOTSUP;
    }

    let s = match ff_bsf_alloc(filter, name) {
        Ok(s) => s,
        Err(ret) => return ret,
    };

    s.borrow_mut().graph = Some(Rc::downgrade(graph));
    {
        let mut g = graph.borrow_mut();
        g.filters.push(Rc::clone(&s));
        g.nb_filters = g.filters.len() as u32;
    }

    if let Some(fc) = filt_ctx {
        *fc = Some(s);
    }
    0
}


// ===========================================================================
// bsfgraph.c: graph configuration
// ===========================================================================

/// `graph_check_validity()`: every input link must have a source and every
/// output link a destination.
fn graph_check_validity(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    log_ctx: Option<&OptObject>,
) -> i32 {
    let g = graph.borrow();
    for f in &g.filters {
        let fb = f.borrow();
        for j in 0..fb.nb_inputs {
            let connected = fb.inputs[j as usize]
                .as_ref()
                .is_some_and(|l| l.borrow().l.src.is_some());
            if !connected {
                let pad_name = fb.input_pads[j as usize].name.unwrap_or("(null)");
                let inst_name = fb.name.as_deref().unwrap_or("(null)");
                av_log(
                    log_ctx,
                    AV_LOG_ERROR,
                    &format!(
                        "Input pad \"{pad_name}\" of the filter instance \"{inst_name}\" of {} not connected to any source\n",
                        fb.filter.name
                    ),
                );
                return AVERROR_EINVAL;
            }
        }

        for j in 0..fb.nb_outputs {
            let connected = fb.outputs[j as usize]
                .as_ref()
                .is_some_and(|l| l.borrow().l.dst.is_some());
            if !connected {
                let pad_name = fb.output_pads[j as usize].name.unwrap_or("(null)");
                let inst_name = fb.name.as_deref().unwrap_or("(null)");
                av_log(
                    log_ctx,
                    AV_LOG_ERROR,
                    &format!(
                        "Output pad \"{pad_name}\" of the filter instance \"{inst_name}\" of {} not connected to any destination\n",
                        fb.filter.name
                    ),
                );
                return AVERROR_EINVAL;
            }
        }
    }
    0
}

/// `graph_config_links()`: configure the links of every filter without
/// outputs (the sinks).
fn graph_config_links(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let g = graph.borrow();
    for f in &g.filters {
        let nb_outputs = f.borrow().nb_outputs;
        if nb_outputs == 0 {
            let ret = ff_bsf_config_links(f);
            if ret != 0 {
                return ret;
            }
        }
    }
    0
}

/// `graph_config_pointers()`: initialize the age array and the sink/source
/// link arrays.
fn graph_config_pointers(
    graph: &Rc<RefCell<AVBitStreamFilterGraph>>,
    _log_ctx: Option<&OptObject>,
) -> i32 {
    let mut sink_links_count = 0i32;
    let mut source_links_count = 0i32;

    // First pass: age_index = -1 everywhere, count sink/source links.
    {
        let g = graph.borrow();
        for f in &g.filters {
            let fb = f.borrow();
            for j in 0..fb.nb_inputs {
                if let Some(l) = &fb.inputs[j as usize] {
                    l.borrow_mut().age_index = -1;
                }
            }
            for j in 0..fb.nb_outputs {
                if let Some(l) = &fb.outputs[j as usize] {
                    l.borrow_mut().age_index = -1;
                }
            }
            if fb.nb_outputs == 0 {
                if fb.nb_inputs > (i32::MAX - sink_links_count) as u32 {
                    return AVERROR_EINVAL;
                }
                sink_links_count += fb.nb_inputs as i32;
            }
            if fb.nb_inputs == 0 && fb.filter.name == "source" {
                if fb.nb_outputs > (i32::MAX - source_links_count) as u32 {
                    return AVERROR_EINVAL;
                }
                source_links_count += fb.nb_outputs as i32;
            }
        }
    }

    // Sinks: filters without outputs.
    let mut sinks: Vec<BsfLinkRef> = Vec::new();
    {
        let g = graph.borrow();
        for f in &g.filters {
            let fb = f.borrow();
            if fb.nb_outputs == 0 {
                for j in 0..fb.nb_inputs {
                    if let Some(l) = &fb.inputs[j as usize] {
                        sinks.push(Rc::clone(l));
                        l.borrow_mut().age_index = sinks.len() as i32 - 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        sinks.len() as i32,
        sink_links_count,
        "graph_config_pointers: n == sink_links_count"
    );

    // Sources: filters without inputs whose descriptor is named "source".
    let mut sources: Vec<BsfLinkRef> = Vec::new();
    {
        let g = graph.borrow();
        for f in &g.filters {
            let fb = f.borrow();
            if fb.nb_inputs == 0 && fb.filter.name == "source" {
                for j in 0..fb.nb_outputs {
                    if let Some(l) = &fb.outputs[j as usize] {
                        sources.push(Rc::clone(l));
                    }
                }
            }
        }
    }
    assert_eq!(
        sources.len() as i32,
        source_links_count,
        "graph_config_pointers: n == source_links_count"
    );

    let mut g = graph.borrow_mut();
    g.sink_links = sinks;
    g.sink_links_count = sink_links_count;
    g.source_links = sources;
    g.source_links_count = source_links_count;
    0
}

/// `av_bsf_graph_config()`.
pub fn av_bsf_graph_config(
    graphctx: &Rc<RefCell<AVBitStreamFilterGraph>>,
    log_ctx: Option<&OptObject>,
) -> i32 {
    {
        let mut g = graphctx.borrow_mut();
        if g.max_buffered_packets != 0 {
            g.max_packet_queue = g.max_buffered_packets as usize;
        }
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

// ===========================================================================
// bsfgraph.c: sink-link age heap
// ===========================================================================

/// `heap_bubble_up()`: max-heap by `current_pts_us` (see module docs).
fn heap_bubble_up(graph: &mut AVBitStreamFilterGraph, li: &BsfLinkRef, index: i32) {
    assert!(index >= 0, "heap_bubble_up: index >= 0");
    let mut index = index as usize;
    let li_pts = li.borrow().l.current_pts_us;

    while index != 0 {
        let parent = (index - 1) >> 1;
        let parent_pts = graph.sink_links[parent].borrow().l.current_pts_us;
        if parent_pts >= li_pts {
            break;
        }
        let parent_link = Rc::clone(&graph.sink_links[parent]);
        graph.sink_links[index] = parent_link;
        graph.sink_links[index].borrow_mut().age_index = index as i32;
        index = parent;
    }
    graph.sink_links[index] = Rc::clone(li);
    li.borrow_mut().age_index = index as i32;
}

/// `heap_bubble_down()`: min-heap by `current_pts_us` (see module docs).
fn heap_bubble_down(graph: &mut AVBitStreamFilterGraph, li: &BsfLinkRef, index: i32) {
    assert!(index >= 0, "heap_bubble_down: index >= 0");
    let mut index = index as usize;
    let li_pts = li.borrow().l.current_pts_us;
    let count = graph.sink_links_count as usize;

    loop {
        let mut child = 2 * index + 1;
        if child >= count {
            break;
        }
        if child + 1 < count {
            let c0 = graph.sink_links[child].borrow().l.current_pts_us;
            let c1 = graph.sink_links[child + 1].borrow().l.current_pts_us;
            if c1 < c0 {
                child += 1;
            }
        }
        let child_pts = graph.sink_links[child].borrow().l.current_pts_us;
        if li_pts < child_pts {
            break;
        }
        let child_link = Rc::clone(&graph.sink_links[child]);
        graph.sink_links[index] = child_link;
        graph.sink_links[index].borrow_mut().age_index = index as i32;
        index = child;
    }
    graph.sink_links[index] = Rc::clone(li);
    li.borrow_mut().age_index = index as i32;
}

/// `ff_bsf_graph_update_heap()`.
///
/// # Panics
///
/// Asserts `li->age_index >= 0` (C `av_assert0`); only sink links have a
/// valid age index.
pub fn ff_bsf_graph_update_heap(graph: &Rc<RefCell<AVBitStreamFilterGraph>>, li: &BsfLinkRef) {
    let mut g = graph.borrow_mut();
    let index = li.borrow().age_index;
    heap_bubble_up(&mut g, li, index);
    let index = li.borrow().age_index;
    heap_bubble_down(&mut g, li, index);
}

// ===========================================================================
// bsfgraph.c: scheduling
// ===========================================================================

/// `ff_bsf_graph_run_once()`.
///
/// Activates the filter with the largest `ready` value (ties: the earliest
/// filter).  Returns `AVERROR(EAGAIN)` when no filter is ready.
///
/// # Panics
///
/// Asserts `graph->nb_filters != 0`.
pub fn ff_bsf_graph_run_once(graph: &Rc<RefCell<AVBitStreamFilterGraph>>) -> i32 {
    let (best, best_ready) = {
        let g = graph.borrow();
        assert!(!g.filters.is_empty(), "ff_bsf_graph_run_once: nb_filters");
        let mut best = Rc::clone(&g.filters[0]);
        let mut best_ready = g.filters[0].borrow().ready;
        for f in &g.filters[1..] {
            let ready = f.borrow().ready;
            if ready > best_ready {
                best_ready = ready;
                best = Rc::clone(f);
            }
        }
        (best, best_ready)
    };

    if best_ready == 0 {
        return AVERROR_EAGAIN;
    }

    best.borrow_mut().ready = 0;
    ff_bsf_activate(&best)
}

/// `av_bsf_graph_source_needs_input()`.
///
/// Returns the index into `source_links` of the source that reported needing
/// input most urgently (largest failed-request count), or `AVERROR_EOF`
/// when no source is accepting packets.
pub fn av_bsf_graph_source_needs_input(graph: &Rc<RefCell<AVBitStreamFilterGraph>>) -> i32 {
    let g = graph.borrow();
    let mut nb_requests_max = -1i32;
    let mut best_input = AVERROR_EOF;

    for (i, sourcei) in g.source_links.iter().enumerate() {
        let src = sourcei.borrow().l.src.clone();
        let Some(src) = src else {
            continue;
        };

        if av_bsf_source_get_status(&src) == AVERROR_EOF {
            continue;
        }

        let nb_requests = ff_bsf_source_get_nb_failed_requests(&src) as i32;
        if nb_requests > nb_requests_max {
            nb_requests_max = nb_requests;
            best_input = i as i32;
        }
    }

    best_input
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
    use rustmpeg_util::error::AVERROR_INVALIDDATA;

    fn graph() -> Rc<RefCell<AVBitStreamFilterGraph>> {
        av_bsf_graph_alloc()
    }

    fn add(
        g: &Rc<RefCell<AVBitStreamFilterGraph>>,
        filter: &'static FFBitStreamFilter,
        name: Option<&str>,
    ) -> BsfFilterRef {
        let mut ctx = None;
        assert_eq!(av_bsf_graph_alloc_filter(Some(&mut ctx), filter, name, g), 0);
        ctx.unwrap()
    }

    fn link(src: &BsfFilterRef, dst: &BsfFilterRef) {
        assert_eq!(av_bsf_link(src, 0, dst, 0), 0);
    }

    fn init(ctx: &BsfFilterRef) {
        assert_eq!(av_bsf_init_dict(ctx, None), 0);
    }

    fn par() -> AVCodecParameters {
        AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H264)
    }

    #[test]
    fn graph_alloc_defaults() {
        let g = graph();
        {
            let g = g.borrow();
            assert_eq!(g.nb_filters, 0);
            assert_eq!(g.max_buffered_packets, 0);
            assert_eq!(g.max_packet_queue, usize::MAX);
            assert_eq!(g.sink_links_count, 0);
            assert_eq!(g.source_links_count, 0);
            assert!(g.av_class.is_some());
            assert_eq!(g.av_class.as_ref().unwrap().class_name, "AVBitStreamFilterGraph");
            assert_eq!(g.av_class.as_ref().unwrap().category, class_category::BITSTREAM_FILTER);
            assert_eq!(g.av_class.as_ref().unwrap().option.len(), 1);
            assert_eq!(g.av_class.as_ref().unwrap().option[0].name, "max_buffered_packets");
        }
        let mut g = Some(g);
        av_bsf_graph_free(&mut g);
        assert!(g.is_none());
        // free(NULL) is a no-op.
        av_bsf_graph_free(&mut g);
    }

    #[test]
    fn alloc_filter_validation() {
        // A descriptor with no activate and no pads is ENOTSUP.
        static EMPTY: FFBitStreamFilter = FFBitStreamFilter {
            name: "empty",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: None,
            inputs: &[],
            outputs: &[],
        };
        let g = graph();
        let mut ctx: Option<BsfFilterRef> = None;
        assert_eq!(
            av_bsf_graph_alloc_filter(Some(&mut ctx), &EMPTY, Some("e"), &g),
            AVERROR_ENOTSUP
        );
        assert!(ctx.is_none());

        // activate-only, inputs-only and outputs-only descriptors are OK.
        static ACT: FFBitStreamFilter = FFBitStreamFilter {
            name: "act",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[],
            outputs: &[],
        };
        let a = add(&g, &ACT, Some("a"));
        assert_eq!(a.borrow().nb_inputs, 0);
        assert_eq!(a.borrow().nb_outputs, 0);
        assert!(a.borrow().graph.as_ref().unwrap().upgrade().is_some());

        static IN_ONLY: FFBitStreamFilter = FFBitStreamFilter {
            name: "in_only",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: None,
            inputs: &[FF_DEFAULT_BSF_PAD],
            outputs: &[],
        };
        let i = add(&g, &IN_ONLY, None);
        assert!(i.borrow().name.is_none());
        assert_eq!(i.borrow().nb_inputs, 1);

        static OUT_ONLY: FFBitStreamFilter = FFBitStreamFilter {
            name: "out_only",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: None,
            inputs: &[],
            outputs: &[FF_DEFAULT_BSF_PAD],
        };
        let o = add(&g, &OUT_ONLY, Some("o"));
        assert_eq!(o.borrow().nb_outputs, 1);

        let g = g.borrow();
        assert_eq!(g.nb_filters, 3);
        assert_eq!(g.filters.len(), 3);
    }

    #[test]
    fn get_filter_and_remove_filter() {
        let g = graph();
        let a = add(&g, &FF_NULL_BSF, Some("a"));
        let b = add(&g, &FF_NULL_BSF, Some("b"));
        let c = add(&g, &FF_NULL_BSF, Some("c"));
        let anon = add(&g, &FF_NULL_BSF, None);

        assert!(Rc::ptr_eq(&av_bsf_graph_get_filter(&g, "a").unwrap(), &a));
        assert!(Rc::ptr_eq(&av_bsf_graph_get_filter(&g, "c").unwrap(), &c));
        assert!(av_bsf_graph_get_filter(&g, "nope").is_none());
        // Anonymous filters are never found.
        assert!(av_bsf_graph_get_filter(&g, "").is_none());

        // Removing a non-member is a no-op.
        let outsider = ff_bsf_alloc(&FF_NULL_BSF, Some("out")).unwrap();
        ff_bsf_graph_remove_filter(&g, &outsider);
        assert_eq!(g.borrow().nb_filters, 4);

        // Remove the middle filter: swap-with-last (C FFSWAP with the last
        // element, so anon moves into b's slot).
        ff_bsf_graph_remove_filter(&g, &b);
        {
            let g = g.borrow();
            assert_eq!(g.nb_filters, 3);
            assert!(Rc::ptr_eq(&g.filters[0], &a));
            assert!(Rc::ptr_eq(&g.filters[1], &anon));
            assert!(Rc::ptr_eq(&g.filters[2], &c));
        }
        assert!(b.borrow().graph.is_none());

        // Removing the same filter twice is a no-op.
        ff_bsf_graph_remove_filter(&g, &b);
        assert_eq!(g.borrow().nb_filters, 3);
    }

    #[test]
    fn remove_filter_clears_output_link_graph() {
        let g = graph();
        let src = add(&g, &FF_NULL_BSF, Some("src"));
        let dst = add(&g, &FF_NULL_BSF, Some("dst"));
        init(&src);
        init(&dst);
        link(&src, &dst);
        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        assert!(l.borrow().l.graph.as_ref().unwrap().upgrade().is_some());

        ff_bsf_graph_remove_filter(&g, &src);
        assert!(l.borrow().l.graph.is_none());
        assert!(src.borrow().graph.is_none());
        // The destination still references the link.
        assert!(Rc::ptr_eq(dst.borrow().inputs[0].as_ref().unwrap(), &l));
    }

    #[test]
    fn link_validation() {
        let g = graph();
        let src = add(&g, &FF_NULL_BSF, Some("src"));
        let dst = add(&g, &FF_NULL_BSF, Some("dst"));

        // Uninitialized filters.
        assert_eq!(av_bsf_link(&src, 0, &dst, 0), AVERROR_EINVAL);

        init(&src);
        init(&dst);
        // Out of range pads.
        assert_eq!(av_bsf_link(&src, 1, &dst, 0), AVERROR_EINVAL);
        assert_eq!(av_bsf_link(&src, 0, &dst, 1), AVERROR_EINVAL);
        // Valid.
        assert_eq!(av_bsf_link(&src, 0, &dst, 0), 0);
        // Already linked.
        assert_eq!(av_bsf_link(&src, 0, &dst, 0), AVERROR_EINVAL);

        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        {
            let l = l.borrow();
            assert!(Rc::ptr_eq(l.l.src.as_ref().unwrap(), &src));
            assert!(Rc::ptr_eq(l.l.dst.as_ref().unwrap(), &dst));
            assert_eq!(l.l.srcpad, 0);
            assert_eq!(l.l.dstpad, 0);
            // av_mallocz() zero-initializes the link.
            assert_eq!(l.l.current_pts, 0);
            assert_eq!(l.l.current_pts_us, 0);
            assert_eq!(l.age_index, 0);
            assert_eq!(l.init_state, AVLINK_UNINIT);
        }
        assert!(Rc::ptr_eq(dst.borrow().inputs[0].as_ref().unwrap(), &l));
    }

    #[test]
    fn link_codec_ids_mismatch() {
        static IDS: [i32; 1] = [AV_CODEC_ID_H264];
        static OUT_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
            name: Some("default"),
            codec_ids: Some(&IDS),
            flags: 0,
            config_props: None,
        };
        static IN_PAD: AVBitStreamFilterPad = AVBitStreamFilterPad {
            name: Some("default"),
            codec_ids: Some(&[AV_CODEC_ID_H264 + 1]),
            flags: 0,
            config_props: None,
        };
        static SRC: FFBitStreamFilter = FFBitStreamFilter {
            name: "src",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[],
            outputs: &[OUT_PAD],
        };
        static DST: FFBitStreamFilter = FFBitStreamFilter {
            name: "dst",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[IN_PAD],
            outputs: &[],
        };
        let g = graph();
        let src = add(&g, &SRC, Some("src"));
        let dst = add(&g, &DST, Some("dst"));
        init(&src);
        init(&dst);
        assert_eq!(av_bsf_link(&src, 0, &dst, 0), AVERROR_EINVAL);
    }

    #[test]
    fn config_validity() {
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let dst = add(&g, &FF_SINK_BSF, Some("dst"));
        init(&src);
        init(&dst);

        // Unconnected output pad.
        assert_eq!(av_bsf_graph_config(&g, None), AVERROR_EINVAL);

        link(&src, &dst);
        // Now the destination's input is connected, but the source's output
        // is connected too: valid.
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        assert_eq!(g.borrow().sink_links_count, 1);
        assert_eq!(g.borrow().source_links_count, 1);
    }

    #[test]
    fn config_validity_unconnected_input() {
        let g = graph();
        let dst = add(&g, &FF_NULL_BSF, Some("dst"));
        init(&dst);
        assert_eq!(av_bsf_graph_config(&g, None), AVERROR_EINVAL);
    }

    #[test]
    fn config_pointers_sink_source() {
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let mid = add(&g, &FF_NULL_BSF, Some("mid"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&mid);
        init(&sink);
        link(&src, &mid);
        link(&mid, &sink);

        assert_eq!(av_bsf_graph_config(&g, None), 0);
        {
            let g = g.borrow();
            assert_eq!(g.sink_links_count, 1);
            assert_eq!(g.source_links_count, 1);
            assert_eq!(g.sink_links.len(), 1);
            assert_eq!(g.source_links.len(), 1);
            // The sink link is mid -> sink.
            assert!(Rc::ptr_eq(
                &g.sink_links[0],
                mid.borrow().outputs[0].as_ref().unwrap()
            ));
            assert_eq!(g.sink_links[0].borrow().age_index, 0);
            // The source link is src -> mid, age_index stays -1.
            assert!(Rc::ptr_eq(
                &g.source_links[0],
                src.borrow().outputs[0].as_ref().unwrap()
            ));
            assert_eq!(g.source_links[0].borrow().age_index, -1);
            // The mid -> sink link is the same object as the sink link.
            assert_eq!(sink.borrow().inputs[0].as_ref().unwrap().borrow().age_index, 0);
        }
    }

    #[test]
    fn config_pointers_multiple_sinks() {
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let s1 = add(&g, &FF_SINK_BSF, Some("s1"));
        let s2 = add(&g, &FF_SINK_BSF, Some("s2"));
        init(&src);
        init(&s1);
        init(&s2);
        // A source with one output can only feed one sink; use a 2-output
        // source-like filter instead.
        static TWO_OUT: FFBitStreamFilter = FFBitStreamFilter {
            name: "source",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(SourceContext::default()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(source_activate),
            inputs: &[],
            outputs: &[SOURCE_OUTPUT_PAD, SOURCE_OUTPUT_PAD],
        };
        let _ = src;
        let g = graph();
        let src = add(&g, &TWO_OUT, Some("src"));
        let s1 = add(&g, &FF_SINK_BSF, Some("s1"));
        let s2 = add(&g, &FF_SINK_BSF, Some("s2"));
        init(&src);
        init(&s1);
        init(&s2);
        link(&src, &s1); // srcpad 0
        assert_eq!(av_bsf_link(&src, 1, &s2, 0), 0);
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        {
            let g = g.borrow();
            assert_eq!(g.sink_links_count, 2);
            assert_eq!(g.source_links_count, 2);
            let a0 = g.sink_links[0].borrow().age_index;
            let a1 = g.sink_links[1].borrow().age_index;
            assert_eq!((a0, a1), (0, 1));
        }
    }

    #[test]
    fn config_max_buffered_packets() {
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        g.borrow_mut().max_buffered_packets = 5;
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        assert_eq!(g.borrow().max_packet_queue, 5);

        // Zero means "no limit": max_packet_queue is left untouched.
        let g2 = graph();
        let src = add(&g2, &FF_SOURCE_BSF, Some("src"));
        let sink = add(&g2, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        assert_eq!(av_bsf_graph_config(&g2, None), 0);
        assert_eq!(g2.borrow().max_packet_queue, usize::MAX);
    }

    #[test]
    fn heap_update_ordering() {
        // Build a graph with three sink links and drive the age heap.
        static TWO_OUT: FFBitStreamFilter = FFBitStreamFilter {
            name: "source",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(SourceContext::default()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(source_activate),
            inputs: &[],
            outputs: &[SOURCE_OUTPUT_PAD, SOURCE_OUTPUT_PAD, SOURCE_OUTPUT_PAD],
        };
        let g = graph();
        let src = add(&g, &TWO_OUT, Some("src"));
        let s1 = add(&g, &FF_SINK_BSF, Some("s1"));
        let s2 = add(&g, &FF_SINK_BSF, Some("s2"));
        let s3 = add(&g, &FF_SINK_BSF, Some("s3"));
        for f in [&src, &s1, &s2, &s3] {
            init(f);
        }
        for (i, s) in [&s1, &s2, &s3].into_iter().enumerate() {
            assert_eq!(av_bsf_link(&src, i as u32, s, 0), 0);
        }
        assert_eq!(av_bsf_graph_config(&g, None), 0);

        let links: Vec<BsfLinkRef> = {
            let g = g.borrow();
            g.sink_links.clone()
        };
        assert_eq!(links.len(), 3);
        // Initial age indices.
        for (i, l) in links.iter().enumerate() {
            assert_eq!(l.borrow().age_index, i as i32);
        }

        // Set timestamps and update the heap one link at a time.  The
        // resulting array is the literal C result: bubble_up is a max-heap
        // while bubble_down is a min-heap, so the array is neither.  The
        // trace below was derived by hand from the C functions (and is
        // cross-checked by the C oracle harness).
        //
        // links = [L0, L1, L2] (the original sink_links order).
        let pts = [30i64, 10, 20];
        for (l, p) in links.iter().zip(pts) {
            l.borrow_mut().l.current_pts_us = p;
            ff_bsf_graph_update_heap(&g, l);
        }
        let order: Vec<(i64, i32)> = {
            let g = g.borrow();
            g.sink_links
                .iter()
                .map(|l| {
                    let l = l.borrow();
                    (l.l.current_pts_us, l.age_index)
                })
                .collect()
        };
        // update(L0,30): bubble_down sinks L0 over L1 -> [L1,L0,L2].
        // update(L1,10): L1 at 0, bubble_down sinks it over L2 -> [L2,L0,L1].
        // update(L2,20): L2 at 0, bubble_down sinks it over L1 -> [L1,L0,L2].
        assert_eq!(order, vec![(10, 0), (30, 1), (20, 2)]);

        // Raise L2 (heap index 2) from 20 to 40: bubble_up swaps it with
        // L1, then bubble_down swaps it back -> [L1,L0,L2] with L2=40.
        links[2].borrow_mut().l.current_pts_us = 40;
        ff_bsf_graph_update_heap(&g, &links[2]);
        let order: Vec<(i64, i32)> = {
            let g = g.borrow();
            g.sink_links
                .iter()
                .map(|l| {
                    let l = l.borrow();
                    (l.l.current_pts_us, l.age_index)
                })
                .collect()
        };
        assert_eq!(order, vec![(10, 0), (30, 1), (40, 2)]);

        // Lower L0 (heap index 1) from 30 to 5: bubble_up stops (parent
        // L1=10 >= 5), bubble_down has no child -> unchanged.
        links[0].borrow_mut().l.current_pts_us = 5;
        ff_bsf_graph_update_heap(&g, &links[0]);
        let order: Vec<(i64, i32)> = {
            let g = g.borrow();
            g.sink_links
                .iter()
                .map(|l| {
                    let l = l.borrow();
                    (l.l.current_pts_us, l.age_index)
                })
                .collect()
        };
        assert_eq!(order, vec![(10, 0), (5, 1), (40, 2)]);
    }

    #[test]
    fn run_once_ready_selection() {
        static CNT: FFBitStreamFilter = FFBitStreamFilter {
            name: "cnt",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(0u32),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|ctx| {
                let n = ctx
                    .priv_data
                    .as_mut()
                    .and_then(|p| p.downcast_mut::<u32>())
                    .unwrap();
                *n += 1;
                0
            }),
            inputs: &[],
            outputs: &[],
        };
        let g = graph();
        let a = add(&g, &CNT, Some("a"));
        let b = add(&g, &CNT, Some("b"));
        let c = add(&g, &CNT, Some("c"));

        // Nobody ready -> EAGAIN.
        assert_eq!(ff_bsf_graph_run_once(&g), AVERROR_EAGAIN);

        // b is the most ready; ties keep the earlier filter.
        ff_bsf_set_ready(&a, 3);
        ff_bsf_set_ready(&b, 7);
        ff_bsf_set_ready(&c, 7);
        assert_eq!(ff_bsf_graph_run_once(&g), 0);
        assert_eq!(
            b.borrow()
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<u32>())
                .copied(),
            Some(1)
        );
        assert_eq!(
            c.borrow()
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<u32>())
                .copied(),
            Some(0)
        );
        // ready was cleared.
        assert_eq!(b.borrow().ready, 0);

        // Tie: a and c both 5 -> a (earlier) wins.  Clear the stale ready
        // values first (only b was cleared by the previous run).
        a.borrow_mut().ready = 0;
        c.borrow_mut().ready = 0;
        ff_bsf_set_ready(&a, 5);
        ff_bsf_set_ready(&c, 5);
        assert_eq!(ff_bsf_graph_run_once(&g), 0);
        assert_eq!(
            a.borrow()
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<u32>())
                .copied(),
            Some(1)
        );

        // An activate callback returning an error propagates it.
        static ERR: FFBitStreamFilter = FFBitStreamFilter {
            name: "err",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| AVERROR_INVALIDDATA),
            inputs: &[],
            outputs: &[],
        };
        let g2 = graph();
        let e = add(&g2, &ERR, Some("e"));
        ff_bsf_set_ready(&e, 1);
        assert_eq!(ff_bsf_graph_run_once(&g2), AVERROR_INVALIDDATA);
        assert_eq!(e.borrow().ready, 0);
    }

    #[test]
    fn source_needs_input() {
        let g = graph();
        let s1 = add(&g, &FF_SOURCE_BSF, Some("s1"));
        let s2 = add(&g, &FF_SOURCE_BSF, Some("s2"));
        let k1 = add(&g, &FF_SINK_BSF, Some("k1"));
        let k2 = add(&g, &FF_SINK_BSF, Some("k2"));
        for f in [&s1, &s2, &k1, &k2] {
            init(f);
        }
        link(&s1, &k1);
        link(&s2, &k2);
        assert_eq!(av_bsf_graph_config(&g, None), 0);

        // No failed requests yet: both sources report 0 -> index 0.
        assert_eq!(av_bsf_graph_source_needs_input(&g), 0);

        // Drive activations: s1 once, s2 three times.
        assert_eq!(ff_bsf_activate(&s1), FFERROR_SOURCE_EMPTY);
        for _ in 0..3 {
            assert_eq!(ff_bsf_activate(&s2), FFERROR_SOURCE_EMPTY);
        }
        assert_eq!(
            s1.borrow()
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<SourceContext>())
                .map(|s| s.nb_failed_requests),
            Some(1)
        );
        assert_eq!(
            s2.borrow()
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<SourceContext>())
                .map(|s| s.nb_failed_requests),
            Some(3)
        );
        assert_eq!(av_bsf_graph_source_needs_input(&g), 1);

        // Close s2: it is skipped, s1 wins.
        {
            let s2 = s2.borrow();
            let s = s2
                .priv_data
                .as_ref()
                .and_then(|p| p.downcast_ref::<SourceContext>())
                .unwrap();
            let _ = s;
        }
        // av_bsf_source_close equivalent: set eof + link status.
        {
            let mut s2 = s2.borrow_mut();
            let s = s2
                .priv_data
                .as_mut()
                .and_then(|p| p.downcast_mut::<SourceContext>())
                .unwrap();
            s.eof = true;
            let out = s2.outputs[0].as_ref().unwrap().clone();
            drop(s2);
            ff_bsf_link_set_in_status(&out, AVERROR_EOF, 0);
        }
        assert_eq!(av_bsf_graph_source_needs_input(&g), 0);

        // Close s1 too: no source accepts input -> AVERROR_EOF.
        {
            let mut s1 = s1.borrow_mut();
            let s = s1
                .priv_data
                .as_mut()
                .and_then(|p| p.downcast_mut::<SourceContext>())
                .unwrap();
            s.eof = true;
            let out = s1.outputs[0].as_ref().unwrap().clone();
            drop(s1);
            ff_bsf_link_set_in_status(&out, AVERROR_EOF, 0);
        }
        assert_eq!(av_bsf_graph_source_needs_input(&g), AVERROR_EOF);
    }

    #[test]
    fn create_filter_and_init() {
        let g = graph();
        let mut ctx: Option<BsfFilterRef> = None;
        assert_eq!(
            av_bsf_graph_create_filter(Some(&mut ctx), &FF_NULL_BSF, Some("n"), None, &g),
            0
        );
        let ctx = ctx.unwrap();
        assert_eq!(ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED, AV_CLASS_STATE_INITIALIZED);
        assert!(Rc::ptr_eq(&av_bsf_graph_get_filter(&g, "n").unwrap(), &ctx));

        // Double initialization is EINVAL.
        assert_eq!(av_bsf_init_dict(&ctx, None), AVERROR_EINVAL);

        // init2 failure: create_filter frees the filter and sets *filt_ctx.
        static BAD: FFBitStreamFilter = FFBitStreamFilter {
            name: "bad",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: Some(|_| AVERROR_INVALIDDATA),
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[],
            outputs: &[],
        };
        let mut ctx2: Option<BsfFilterRef> = None;
        assert_eq!(
            av_bsf_graph_create_filter(Some(&mut ctx2), &BAD, Some("bad"), None, &g),
            AVERROR_INVALIDDATA
        );
        assert!(ctx2.is_none());
        assert_eq!(g.borrow().nb_filters, 1);
    }

    #[test]
    fn preinit_failure() {
        static BAD_PRE: FFBitStreamFilter = FFBitStreamFilter {
            name: "badpre",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: Some(|_| AVERROR_ENOMEM),
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[],
            outputs: &[],
        };
        assert_eq!(ff_bsf_alloc(&BAD_PRE, Some("x")).err(), Some(AVERROR_ENOMEM));
    }

    #[test]
    fn pad_accessors() {
        let pads = [FF_DEFAULT_BSF_PAD];
        assert_eq!(av_bsf_pad_get_name(&pads, 0), Some("default"));
        assert_eq!(av_bsf_pad_get_codec_ids(&pads, 0), None);
        let pads = [SOURCE_OUTPUT_PAD];
        assert_eq!(av_bsf_pad_get_name(&pads, 0), Some("default"));
    }

    #[test]
    fn config_links_time_base_defaults() {
        // A source -> sink chain with a video codec gets AV_TIME_BASE_Q.
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        // The source's config_props copies its (zero) time base; the video
        // default then kicks in.
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        assert_eq!(l.borrow().l.time_base, AVRational::new(1, 1_000_000));
        assert!(l.borrow().l.par.is_some());
        assert_eq!(l.borrow().init_state, AVLINK_INIT);
    }

    #[test]
    fn config_links_audio_time_base() {
        static AUDIO_SRC: FFBitStreamFilter = FFBitStreamFilter {
            name: "source",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(SourceContext::default()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(source_activate),
            inputs: &[],
            outputs: &[SOURCE_OUTPUT_PAD],
        };
        let g = graph();
        let src = add(&g, &AUDIO_SRC, Some("src"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        // Set audio parameters on the source.
        {
            let mut s = src.borrow_mut();
            let sc = s
                .priv_data
                .as_mut()
                .and_then(|p| p.downcast_mut::<SourceContext>())
                .unwrap();
            sc.par = AVCodecParameters::new(rustmpeg_codec_core::codec_id::AVMEDIA_TYPE_AUDIO, 0);
            sc.par.sample_rate = 48000;
        }
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        let l = src.borrow().outputs[0].as_ref().unwrap().clone();
        assert_eq!(l.borrow().l.time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn config_links_config_props_error() {
        static BAD_CFG: AVBitStreamFilterPad = AVBitStreamFilterPad {
            name: Some("default"),
            codec_ids: None,
            flags: 0,
            config_props: Some(|_| AVERROR_INVALIDDATA),
        };
        static SRC: FFBitStreamFilter = FFBitStreamFilter {
            name: "src",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[],
            outputs: &[BAD_CFG],
        };
        let g = graph();
        let src = add(&g, &SRC, Some("src"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        assert_eq!(av_bsf_graph_config(&g, None), AVERROR_INVALIDDATA);
    }

    #[test]
    fn config_links_circular_aborts() {
        // Circular chain reachable from a sink:
        //   A(1 in, 2 out).out0 -> B(1 in, 1 out).in0
        //   B.out0 -> A.in0   (cycle)
        //   A.out1 -> T(sink).in0
        // graph_config_links configures T, recurses into A.in0 (STARTINIT),
        // then B.in0, then back into A.in0 -> "circular filter chain
        // detected".  Continuing B's configuration hits
        // av_assert0(!link->par && inlink->par): inlink is A.in0, still
        // STARTINIT with par == NULL.  C aborts; the Rust port panics.
        static A: FFBitStreamFilter = FFBitStreamFilter {
            name: "a",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[FF_DEFAULT_BSF_PAD],
            outputs: &[FF_DEFAULT_BSF_PAD, FF_DEFAULT_BSF_PAD],
        };
        static B: FFBitStreamFilter = FFBitStreamFilter {
            name: "b",
            codec_ids: None,
            priv_class: None,
            create: || Box::new(()),
            preinit: None,
            init2: None,
            uninit: None,
            activate: Some(|_| 0),
            inputs: &[FF_DEFAULT_BSF_PAD],
            outputs: &[FF_DEFAULT_BSF_PAD],
        };
        let g = graph();
        let a = add(&g, &A, Some("a"));
        let b = add(&g, &B, Some("b"));
        let t = add(&g, &FF_SINK_BSF, Some("t"));
        init(&a);
        init(&b);
        init(&t);
        // A.out0 -> B.in0, B.out0 -> A.in0, A.out1 -> T.in0.
        assert_eq!(av_bsf_link(&a, 0, &b, 0), 0);
        assert_eq!(av_bsf_link(&b, 0, &a, 0), 0);
        assert_eq!(av_bsf_link(&a, 1, &t, 0), 0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            av_bsf_graph_config(&g, None)
        }));
        assert!(
            result.is_err(),
            "circular chain must panic like C av_assert0"
        );
    }

    #[test]
    fn graph_free_drops_filters() {
        let g = graph();
        let a = add(&g, &FF_NULL_BSF, Some("a"));
        let b = add(&g, &FF_NULL_BSF, Some("b"));
        init(&a);
        init(&b);
        link(&a, &b);
        let l = a.borrow().outputs[0].as_ref().unwrap().clone();
        let mut g = Some(g);
        av_bsf_graph_free(&mut g);
        assert!(g.is_none());
        // The links are detached: both sides no longer reference it.
        assert!(a.borrow().outputs.is_empty());
        assert!(b.borrow().inputs.is_empty());
        // The link object itself is still alive through our handle.
        assert!(l.borrow().l.src.is_some());
        assert!(l.borrow().l.dst.is_some());
    }

    #[test]
    fn source_filter_activate() {
        let g = graph();
        let src = add(&g, &FF_SOURCE_BSF, Some("src"));
        let sink = add(&g, &FF_SINK_BSF, Some("sink"));
        init(&src);
        init(&sink);
        link(&src, &sink);
        assert_eq!(av_bsf_graph_config(&g, None), 0);
        assert_eq!(av_bsf_source_get_status(&src), 0);
        assert_eq!(ff_bsf_activate(&src), FFERROR_SOURCE_EMPTY);
        assert_eq!(ff_bsf_source_get_nb_failed_requests(&src), 1);
        assert_eq!(av_bsf_graph_source_needs_input(&g), 0);
    }

    #[test]
    fn par_helper() {
        let p = par();
        assert_eq!(p.codec_id, AV_CODEC_ID_H264);
        assert_eq!(p.codec_type, AVMEDIA_TYPE_VIDEO);
    }
}
