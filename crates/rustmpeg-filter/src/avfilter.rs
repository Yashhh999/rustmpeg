//! Port of `libavfilter/avfilter.c` (FFmpeg release/9.1) — the generic
//! filter layer: filter/pad/link/context lifecycle, link configuration,
//! frame queueing and consumption, status propagation, the activation
//! scheduler and the generic filter options.
//!
//! # Model
//!
//! Upstream uses raw pointers with shared ownership (`AVFilterLink` is
//! referenced from both `src->outputs[i]` and `dst->inputs[j]`).  This port
//! models the same graph with safe Rust shared ownership:
//!
//! * [`FilterContextRef`] = `Rc<RefCell<AVFilterContext>>`
//! * [`FilterLinkRef`]     = `Rc<RefCell<AVFilterLink>>`
//! * [`AVFilterGraphRef`]  = `Rc<RefCell<AVFilterGraph>>`
//!
//! Links hold [`Weak`] references back to their source/destination contexts
//! and to the graph, so the ownership graph is acyclic: a graph owns its
//! contexts, a context owns its links, and links only weakly reference the
//! contexts/graph.  `AVFilterLink` flattens the C `AVFilterLink` +
//! `FilterLink` + `FilterLinkInternal` nesting (`li->l.pub`, `li->l`,
//! `li->...`) into one struct; pad pointers become pad indices.
//!
//! `AVFilter` merges the public `AVFilter` and the internal `FFFilter`
//! (upstream casts `AVFilter*` to `FFFilter*`); callbacks are plain `fn`
//! pointers and filter private data is an opaque `Box<dyn Any>` (downcast by
//! the filter).  Option-backed filters store an [`OptObject`] in `priv_`.
//!
//! # Literal-port notes / documented limits
//!
//! * `av_assert0` (always-on) maps to `panic!`; `av_assert1` (debug-only)
//!   maps to `debug_assert!`.
//! * The graph age heap (`ff_avfilter_graph_update_heap`) and the graph
//!   scheduler (`ff_filter_graph_run_once`) are not part of `avfilter.c`;
//!   the heap update is a no-op.  `age_index` starts at 0 like the C
//!   `av_mallocz` zero-initialisation (callers such as
//!   `avfilter_graph_config` set it to -1 for non-sink links).
//! * Frame pools (`FFFramePool`) are an allocation optimisation in upstream;
//!   this port allocates a fresh [`AVFrame`] per buffer request.  The
//!   observable frame contents/properties are identical.
//! * `AVFilterFormats`/`AVFilterChannelLayouts` refcounted lists are modeled
//!   with `Rc<RefCell<..>>`; `changeref` moves the list from `oldref` to
//!   `newref` (C: `*newref = *oldref; *oldref = NULL`) and `unref` drops
//!   the reference, which is observationally equivalent.
//! * Hardware frames (`hw_frames_ctx` payload, `ff_filter_init_hw_frames`)
//!   are not modeled; the context is carried as an opaque [`AVBufferRef`].
//! * `av_log` calls keep the exact upstream format strings but are passed a
//!   `None` context (the C log context is the private struct).
//! * Generic filter options (`thread_type`, `enable`, `threads`,
//!   `extra_hw_frames`) are applied through an [`OptObject`] built from the
//!   upstream `avfilter_options` table and copied into the context fields;
//!   the C `offsetof` values therefore differ from the Rust struct offsets.
//! * Private filter options are applied when `priv_` holds an
//!   [`OptObject`] whose class is the filter's `priv_class`.

use std::any::Any;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::{Rc, Weak};
use std::sync::{Arc, OnceLock};

use rustmpeg_util::buffer::{av_buffer_ref, av_buffer_unref, AVBufferRef};
use rustmpeg_util::error::{
    averror, fferrtag, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND, AVERROR_PATCHWELCOME,
    AV_NOPTS_VALUE,
};
use rustmpeg_util::eval::{av_expr_eval, av_expr_parse, AVExpr};
use rustmpeg_util::frame::{
    av_frame_copy, av_frame_copy_props, av_frame_get_buffer, av_frame_is_writable,
    av_frame_make_writable, AVChannelLayout, AVFrame, AVFrameSideData, AV_NUM_DATA_POINTERS,
};
use rustmpeg_util::log::{av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_INFO, AV_LOG_VERBOSE,
                          AV_LOG_WARNING};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::mem::{EINVAL, ENOMEM};
use rustmpeg_util::opt::{
    av_dict_free, av_dict_iterate, av_dict_set, av_opt_find2, av_opt_get, av_opt_get_int,
    av_opt_set, av_opt_set_defaults, AVDictionary, AVClass, AVOption,
    AVOptionType, OptDefaultValue, OptObject, AV_OPT_FLAG_AUDIO_PARAM,
    AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_IMPLICIT_KEY, AV_OPT_FLAG_RUNTIME_PARAM,
    AV_OPT_FLAG_VIDEO_PARAM, AV_OPT_SEARCH_CHILDREN,
    AV_DICT_DONT_STRDUP_KEY, AV_DICT_DONT_STRDUP_VAL, AV_DICT_MULTIKEY,
};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_NONE};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{av_get_bytes_per_sample, av_sample_fmt_is_planar,
                               AV_SAMPLE_FMT_NONE};
use rustmpeg_util::side_data::{av_frame_side_data_clone, av_frame_side_data_free};
use rustmpeg_util::utils::{av_get_media_type_string, av_get_time_base_q};

// ---------------------------------------------------------------- errors

// AVERROR(errno) values (C: AVERROR(ENOSYS), AVERROR(EAGAIN)); used
// directly, not wrapped in averror() again.
const ENOSYS: i32 = averror(38);
const EAGAIN: i32 = averror(11);

/// `AV_CLASS_STATE_INITIALIZED` (libavutil/opt.h).
const AV_CLASS_STATE_INITIALIZED: u32 = 1 << 0;

// ------------------------------------------------------------ media types

/// `AVMEDIA_TYPE_UNKNOWN`.
pub const AVMEDIA_TYPE_UNKNOWN: i32 = -1;
/// `AVMEDIA_TYPE_VIDEO`.
pub const AVMEDIA_TYPE_VIDEO: i32 = 0;
/// `AVMEDIA_TYPE_AUDIO`.
pub const AVMEDIA_TYPE_AUDIO: i32 = 1;
/// `AVMEDIA_TYPE_DATA`.
pub const AVMEDIA_TYPE_DATA: i32 = 2;
/// `AVMEDIA_TYPE_SUBTITLE`.
pub const AVMEDIA_TYPE_SUBTITLE: i32 = 3;
/// `AVMEDIA_TYPE_ATTACHMENT`.
pub const AVMEDIA_TYPE_ATTACHMENT: i32 = 4;

// ----------------------------------------------------------------- flags

/// `AVFILTERPAD_FLAG_NEEDS_WRITABLE`.
pub const AVFILTERPAD_FLAG_NEEDS_WRITABLE: i32 = 1 << 0;
/// `AVFILTERPAD_FLAG_FREE_NAME`.
pub const AVFILTERPAD_FLAG_FREE_NAME: i32 = 1 << 1;

/// `AVFILTER_FLAG_DYNAMIC_INPUTS`.
pub const AVFILTER_FLAG_DYNAMIC_INPUTS: i32 = 1 << 0;
/// `AVFILTER_FLAG_DYNAMIC_OUTPUTS`.
pub const AVFILTER_FLAG_DYNAMIC_OUTPUTS: i32 = 1 << 1;
/// `AVFILTER_FLAG_SLICE_THREADS`.
pub const AVFILTER_FLAG_SLICE_THREADS: i32 = 1 << 2;
/// `AVFILTER_FLAG_METADATA_ONLY`.
pub const AVFILTER_FLAG_METADATA_ONLY: i32 = 1 << 3;
/// `AVFILTER_FLAG_HWDEVICE`.
pub const AVFILTER_FLAG_HWDEVICE: i32 = 1 << 4;
/// `AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC`.
pub const AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC: i32 = 1 << 16;
/// `AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL`.
pub const AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL: i32 = 1 << 17;
/// `AVFILTER_FLAG_SUPPORT_TIMELINE`.
pub const AVFILTER_FLAG_SUPPORT_TIMELINE: i32 =
    AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC | AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL;

/// `AVFILTER_THREAD_SLICE`.
pub const AVFILTER_THREAD_SLICE: i32 = 1 << 0;

/// `FF_FILTER_FLAG_HWFRAME_AWARE`.
pub const FF_FILTER_FLAG_HWFRAME_AWARE: i32 = 1 << 0;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE`.
pub const FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE: i32 = 1 << 1;
/// `FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT`.
pub const FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT: i32 = 1 << 2;

/// `FFERROR_NOT_READY` (`filters.h`: `FFERRTAG('N','R','D','Y')`).
pub const FFERROR_NOT_READY: i32 = fferrtag(b'N', b'R', b'D', b'Y');
/// `FFERROR_BUFFERSRC_EMPTY` (`filters.h`: `FFERRTAG('M','P','T','Y')`).
pub const FFERROR_BUFFERSRC_EMPTY: i32 = fferrtag(b'M', b'P', b'T', b'Y');

/// `AVFILTER_CMD_FLAG_ONE`.
pub const AVFILTER_CMD_FLAG_ONE: i32 = 1;
/// `AVFILTER_CMD_FLAG_FAST`.
pub const AVFILTER_CMD_FLAG_FAST: i32 = 2;

// ----------------------------------------------------------------- enums

/// `AVLINK_UNINIT` (FilterLinkInternal.init_state).
pub const AVLINK_UNINIT: u8 = 0;
/// `AVLINK_STARTINIT`.
pub const AVLINK_STARTINIT: u8 = 1;
/// `AVLINK_INIT`.
pub const AVLINK_INIT: u8 = 2;

/// `VAR_T` (enable expression variable index).
pub const VAR_T: usize = 0;
/// `VAR_N`.
pub const VAR_N: usize = 1;
/// `VAR_W`.
pub const VAR_W: usize = 2;
/// `VAR_H`.
pub const VAR_H: usize = 3;
/// `VAR_VARS_NB`.
pub const VAR_VARS_NB: usize = 4;

/// `var_names[]` for the enable expression.
const VAR_NAMES: [&str; VAR_VARS_NB] = ["t", "n", "w", "h"];

/// `AVCOL_SPC_UNSPECIFIED`.
pub const AVCOL_SPC_UNSPECIFIED: i32 = 2;

// ------------------------------------------------------------- callbacks

/// `AVFilterPad.get_buffer` union: video or audio buffer allocation.
#[derive(Clone, Copy, Debug)]
pub enum GetBufferFn {
    /// `.get_buffer.video`
    Video(fn(&FilterLinkRef, i32, i32) -> Option<AVFrame>),
    /// `.get_buffer.audio`
    Audio(fn(&FilterLinkRef, i32) -> Option<AVFrame>),
}

/// `int (*filter_frame)(AVFilterLink *link, AVFrame *frame)`.
///
/// Ownership contract (as in C): the callback takes ownership of the frame
/// by setting `*frame = None` once it has consumed or forwarded it.  On
/// error the callback must also take ownership (C requires the frame to be
/// unreferenced on error).
pub type FilterFrameFn = fn(&FilterLinkRef, &mut Option<AVFrame>) -> i32;
/// `int (*request_frame)(AVFilterLink *link)`.
pub type RequestFrameFn = fn(&FilterLinkRef) -> i32;
/// `int (*config_props)(AVFilterLink *link)`.
pub type ConfigPropsFn = fn(&FilterLinkRef) -> i32;
/// `int (*activate)(AVFilterContext *ctx)`.
pub type ActivateFn = fn(&FilterContextRef) -> i32;
/// `int (*preinit)(AVFilterContext *ctx)`.
pub type PreinitFn = fn(&FilterContextRef) -> i32;
/// `int (*init)(AVFilterContext *ctx)`.
pub type InitFn = fn(&FilterContextRef) -> i32;
/// `void (*uninit)(AVFilterContext *ctx)`.
pub type UninitFn = fn(&FilterContextRef);
/// `int (*query_func)(AVFilterContext *)`.
pub type QueryFormatsFn = fn(&FilterContextRef) -> i32;
/// `int (*process_command)(AVFilterContext *, const char *cmd, const char *arg, char *res, int res_len, int flags)`.
pub type ProcessCommandFn = fn(
    &FilterContextRef,
    cmd: &str,
    arg: &str,
    res: Option<&mut [u8]>,
    res_len: i32,
    flags: i32,
) -> i32;

/// `avfilter_action_func`.
pub type AvfilterActionFunc = fn(&FilterContextRef, &mut (dyn Any + 'static), i32, i32) -> i32;
/// `avfilter_execute_func`.
pub type AvfilterExecuteFunc = fn(
    &FilterContextRef,
    AvfilterActionFunc,
    &mut (dyn Any + 'static),
    Option<&mut [i32]>,
    i32,
) -> i32;

// ---------------------------------------------------------- shared types

/// Shared handle to a filter graph.
pub type AVFilterGraphRef = Rc<RefCell<AVFilterGraph>>;
/// Shared handle to a filter context.
pub type FilterContextRef = Rc<RefCell<AVFilterContext>>;
/// Shared handle to a filter link.
pub type FilterLinkRef = Rc<RefCell<AVFilterLink>>;
/// Shared handle to the graph-wide frame queue statistics.
pub type FrameQueueGlobalRef = Rc<RefCell<FFFrameQueueGlobal>>;

// ============================================================ framequeue

/// `FFFrameQueueGlobal` (framequeue.h).
#[derive(Debug, Default)]
pub struct FFFrameQueueGlobal {
    /// `max_queued`.
    pub max_queued: usize,
    /// `queued`.
    pub queued: usize,
}

/// `FFFrameQueue` (framequeue.h).
///
/// The C circular buffer of buckets is modeled with a `VecDeque`; the
/// head/tail statistics are kept bit-exactly.
#[derive(Debug, Default)]
pub struct FFFrameQueue {
    /// `global`.
    pub global: Option<FrameQueueGlobalRef>,
    /// `queue` (buckets).
    pub queue: VecDeque<AVFrame>,
    /// `total_frames_head`.
    pub total_frames_head: u64,
    /// `total_frames_tail`.
    pub total_frames_tail: u64,
    /// `total_samples_head`.
    pub total_samples_head: u64,
    /// `total_samples_tail`.
    pub total_samples_tail: u64,
    /// `samples_skipped`.
    pub samples_skipped: i32,
}

/// `ff_framequeue_global_init()`.
pub fn ff_framequeue_global_init(fqg: &mut FFFrameQueueGlobal) {
    fqg.max_queued = usize::MAX;
    fqg.queued = 0;
}

/// `ff_framequeue_init()`.
pub fn ff_framequeue_init(fq: &mut FFFrameQueue, fqg: FrameQueueGlobalRef) {
    fq.global = Some(fqg);
}

/// `ff_framequeue_free()`.
///
/// Upstream does not clear `fq->global` (the global struct is owned by the
/// graph and outlives the queue); the `Rc` handle is kept as well.
pub fn ff_framequeue_free(fq: &mut FFFrameQueue) {
    while ff_framequeue_take(fq).is_some() {}
}

/// `ff_framequeue_add()`.
pub fn ff_framequeue_add(fq: &mut FFFrameQueue, frame: AVFrame) -> i32 {
    if let Some(g) = &fq.global {
        if g.borrow().queued >= g.borrow().max_queued {
            return averror(ENOMEM);
        }
    }
    let nb_samples = frame.nb_samples as u64;
    fq.queue.push_back(frame);
    if let Some(g) = &fq.global {
        g.borrow_mut().queued += 1;
    }
    fq.total_frames_head += 1;
    fq.total_samples_head = fq.total_samples_head.wrapping_add(nb_samples);
    0
}

/// `ff_framequeue_take()`.
pub fn ff_framequeue_take(fq: &mut FFFrameQueue) -> Option<AVFrame> {
    let frame = fq.queue.pop_front()?;
    if let Some(g) = &fq.global {
        g.borrow_mut().queued -= 1;
    }
    fq.total_frames_tail += 1;
    fq.total_samples_tail = fq
        .total_samples_tail
        .wrapping_add(frame.nb_samples as u64);
    fq.samples_skipped = 0;
    Some(frame)
}

/// `ff_framequeue_peek()`.
#[must_use]
pub fn ff_framequeue_peek(fq: &FFFrameQueue, idx: usize) -> Option<&AVFrame> {
    fq.queue.get(idx)
}

/// `ff_framequeue_queued_frames()`.
#[must_use]
pub fn ff_framequeue_queued_frames(fq: &FFFrameQueue) -> usize {
    fq.queue.len()
}

/// `ff_framequeue_queued_samples()`.
#[must_use]
pub fn ff_framequeue_queued_samples(fq: &FFFrameQueue) -> u64 {
    fq.total_samples_head.wrapping_sub(fq.total_samples_tail)
}

/// `ff_framequeue_skip_samples()`.
///
/// Adjusts the head frame's data pointers, timestamps and sample count after
/// `samples` samples were consumed from it.  In the Rust `AVFrame` model the
/// C data pointers are plane offsets, so skipping advances `data_offset[i]`
/// (and `extended_data_offset`) by `bytes` and shrinks `linesize[0]`.
pub fn ff_framequeue_skip_samples(fq: &mut FFFrameQueue, samples: usize, time_base: AVRational) {
    let Some(frame) = fq.queue.front_mut() else {
        return;
    };
    let planar = av_sample_fmt_is_planar(frame.format);
    let planes = if planar { frame.ch_layout.nb_channels } else { 1 };
    let mut bytes = samples.wrapping_mul(av_get_bytes_per_sample(frame.format) as usize);
    if !planar {
        bytes = bytes.wrapping_mul(frame.ch_layout.nb_channels as usize);
    }
    if frame.pts != AV_NOPTS_VALUE {
        frame.pts = frame
            .pts
            .wrapping_add(av_rescale_q(
                samples as i64,
                AVRational::new(1, frame.sample_rate),
                time_base,
            ));
    }
    frame.nb_samples = frame.nb_samples.wrapping_sub(samples as i32);
    frame.linesize[0] = frame.linesize[0].wrapping_sub(bytes as i32);
    for i in 0..planes.max(0) as usize {
        if i < AV_NUM_DATA_POINTERS {
            frame.data_offset[i] += bytes;
        } else if let Some(off) = frame
            .extended_data_offset
            .get_mut(i - AV_NUM_DATA_POINTERS)
        {
            *off += bytes;
        }
    }
    fq.total_samples_tail = fq.total_samples_tail.wrapping_add(samples as u64);
    fq.samples_skipped = 1;
}

// ============================================================ framepool

/// `FFFramePool` (libavutil/framepool.h) — allocation optimisation only.
///
/// Upstream pools frames per link; this port allocates a fresh frame per
/// buffer request, so the pool is a placeholder that is only ever
/// uninitialised.
#[derive(Debug, Default)]
pub struct FFFramePool;

/// `ff_frame_pool_uninit()`.
pub fn ff_frame_pool_uninit(_pool: &mut FFFramePool) {}

// ============================================================ formats

/// `AVFilterFormats` (formats.h) — a shared list of media formats.
#[derive(Debug, Default)]
pub struct AVFilterFormats {
    /// `formats`.
    pub formats: Vec<i32>,
}

/// `AVFilterChannelLayouts` (formats.h).
#[derive(Debug, Default)]
pub struct AVFilterChannelLayouts {
    /// `channel_layouts`.
    pub channel_layouts: Vec<AVChannelLayout>,
    /// `all_layouts`.
    pub all_layouts: i32,
    /// `all_counts`.
    pub all_counts: i32,
}

/// `AVFilterFormatsConfig` (avfilter.h).
#[derive(Debug, Default)]
pub struct AVFilterFormatsConfig {
    /// `formats`.
    pub formats: Option<Rc<RefCell<AVFilterFormats>>>,
    /// `samplerates`.
    pub samplerates: Option<Rc<RefCell<AVFilterFormats>>>,
    /// `channel_layouts`.
    pub channel_layouts: Option<Rc<RefCell<AVFilterChannelLayouts>>>,
    /// `color_spaces`.
    pub color_spaces: Option<Rc<RefCell<AVFilterFormats>>>,
    /// `color_ranges`.
    pub color_ranges: Option<Rc<RefCell<AVFilterFormats>>>,
    /// `alpha_modes`.
    pub alpha_modes: Option<Rc<RefCell<AVFilterFormats>>>,
    /// `chroma_locations`.
    pub chroma_locations: Option<Rc<RefCell<AVFilterFormats>>>,
}

/// `ff_formats_unref()`.
pub fn ff_formats_unref(r#ref: &mut Option<Rc<RefCell<AVFilterFormats>>>) {
    *r#ref = None;
}

/// `ff_formats_changeref()`.
///
/// C transfers the list: `*newref = *oldref; *oldref = NULL;` (the refs
/// array is re-pointed at `newref`).  The `Rc` model moves the handle.
pub fn ff_formats_changeref(
    oldref: &mut Option<Rc<RefCell<AVFilterFormats>>>,
    newref: &mut Option<Rc<RefCell<AVFilterFormats>>>,
) {
    if oldref.is_some() {
        *newref = oldref.take();
    }
}

/// `ff_channel_layouts_unref()`.
pub fn ff_channel_layouts_unref(r#ref: &mut Option<Rc<RefCell<AVFilterChannelLayouts>>>) {
    *r#ref = None;
}

/// `ff_channel_layouts_changeref()`.
///
/// C transfers the list: `*newref = *oldref; *oldref = NULL;`.
pub fn ff_channel_layouts_changeref(
    oldref: &mut Option<Rc<RefCell<AVFilterChannelLayouts>>>,
    newref: &mut Option<Rc<RefCell<AVFilterChannelLayouts>>>,
) {
    if oldref.is_some() {
        *newref = oldref.take();
    }
}

// ================================================================ pads

/// `AVFilterPad` (filters.h).
#[derive(Clone, Debug, Default)]
pub struct AVFilterPad {
    /// `.name` (NULL when the pad is never referenced by name).
    pub name: Option<String>,
    /// `.type` (`AVMEDIA_TYPE_*`).
    pub type_: i32,
    /// `.flags` (`AVFILTERPAD_FLAG_*`).
    pub flags: i32,
    /// `.get_buffer` union.
    pub get_buffer: Option<GetBufferFn>,
    /// `.filter_frame`.
    pub filter_frame: Option<FilterFrameFn>,
    /// `.request_frame`.
    pub request_frame: Option<RequestFrameFn>,
    /// `.config_props`.
    pub config_props: Option<ConfigPropsFn>,
}

impl AVFilterPad {
    /// A pad with a name and media type.
    #[must_use]
    pub fn new(name: &str, type_: i32) -> Self {
        Self {
            name: Some(name.to_string()),
            type_,
            ..Self::default()
        }
    }
}

// ============================================================== AVFilter

/// `AVFilter` merged with `FFFilter` (filters.h).
///
/// Upstream keeps the public `AVFilter` as the first member of `FFFilter`
/// and casts between them; this port uses one struct.
#[derive(Clone, Debug, Default)]
pub struct AVFilter {
    /// `.name`.
    pub name: &'static str,
    /// `.description`.
    pub description: Option<&'static str>,
    /// `.inputs` (static input pads).
    pub inputs: Vec<AVFilterPad>,
    /// `.outputs` (static output pads).
    pub outputs: Vec<AVFilterPad>,
    /// `.priv_class`.
    pub priv_class: Option<AVClass>,
    /// `.flags` (`AVFILTER_FLAG_*`).
    pub flags: i32,
    /// `FFFilter.preinit`.
    pub preinit: Option<PreinitFn>,
    /// `FFFilter.init`.
    pub init: Option<InitFn>,
    /// `FFFilter.uninit`.
    pub uninit: Option<UninitFn>,
    /// `FFFilter.formats.query_func` (query_formats).
    pub query_formats: Option<QueryFormatsFn>,
    /// `FFFilter.priv_size`.
    pub priv_size: usize,
    /// `FFFilter.flags_internal` (`FF_FILTER_FLAG_*`).
    pub flags_internal: i32,
    /// `FFFilter.process_command`.
    pub process_command: Option<ProcessCommandFn>,
    /// `FFFilter.activate`.
    pub activate: Option<ActivateFn>,
}

impl AVFilter {
    /// A filter definition with a name.
    #[must_use]
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            ..Self::default()
        }
    }
}

// ======================================================= AVFilterCommand

/// `AVFilterCommand` (avfilter_internal.h).
#[derive(Debug, Default)]
pub struct AVFilterCommand {
    /// `time` (seconds).
    pub time: f64,
    /// `command`.
    pub command: String,
    /// `arg`.
    pub arg: String,
    /// `flags`.
    pub flags: i32,
    /// `next`.
    pub next: Option<Box<AVFilterCommand>>,
}

// ============================================================ AVFilterGraph

/// `AVFilterGraph` merged with `FFFilterGraph` (avfilter_internal.h).
#[derive(Debug, Default)]
pub struct AVFilterGraph {
    /// `av_class`.
    pub av_class: Option<AVClass>,
    /// `filters`.
    pub filters: Vec<FilterContextRef>,
    /// `nb_filters`.
    pub nb_filters: u32,
    /// `scale_sws_opts`.
    pub scale_sws_opts: Option<String>,
    /// `thread_type`.
    pub thread_type: i32,
    /// `nb_threads`.
    pub nb_threads: i32,
    /// `opaque`.
    pub opaque: Option<Box<dyn Any>>,
    /// `execute`.
    pub execute: Option<AvfilterExecuteFunc>,
    /// `aresample_swr_opts`.
    pub aresample_swr_opts: Option<String>,
    /// `max_buffered_frames`.
    pub max_buffered_frames: u32,
    /// `FFFilterGraph.sink_links`.
    pub sink_links: Vec<FilterLinkRef>,
    /// `FFFilterGraph.disable_auto_convert`.
    pub disable_auto_convert: u32,
    /// `FFFilterGraph.thread`.
    pub thread: Option<Box<dyn Any>>,
    /// `FFFilterGraph.thread_execute`.
    pub thread_execute: Option<AvfilterExecuteFunc>,
    /// `FFFilterGraph.frame_queues`.
    pub frame_queues: FrameQueueGlobalRef,
}

/// `avfilter_graph_alloc()`.
///
/// `av_opt_set_defaults(ret)` on the graph applies the `filtergraph_options`
/// defaults: `thread_type = AVFILTER_THREAD_SLICE`, everything else zeroed.
#[must_use]
pub fn avfilter_graph_alloc() -> AVFilterGraphRef {
    let mut graph = AVFilterGraph::default();
    let mut fqg = FFFrameQueueGlobal::default();
    ff_framequeue_global_init(&mut fqg);
    graph.frame_queues = Rc::new(RefCell::new(fqg));
    graph.av_class = Some(avfilter_graph_class());
    graph.thread_type = AVFILTER_THREAD_SLICE;
    Rc::new(RefCell::new(graph))
}

/// `avfilter_graph_alloc_filter()`.
pub fn avfilter_graph_alloc_filter(
    graph: &AVFilterGraphRef,
    filter: Option<&AVFilter>,
    name: Option<&str>,
) -> Option<FilterContextRef> {
    // if (graph->thread_type && !graphi->thread_execute) {
    //     if (graph->execute) graphi->thread_execute = graph->execute;
    //     else ff_graph_thread_init(graphi);  // not modeled (no thread pool)
    // }
    {
        let mut g = graph.borrow_mut();
        if g.thread_type != 0 && g.thread_execute.is_none() {
            if let Some(exec) = g.execute {
                g.thread_execute = Some(exec);
            }
        }
    }
    let ctx = ff_filter_alloc(filter, name)?;
    ctx.borrow_mut().graph = Some(Rc::downgrade(graph));
    graph.borrow_mut().filters.push(ctx.clone());
    graph.borrow_mut().nb_filters += 1;
    Some(ctx)
}

/// `ff_filter_graph_remove_filter()`.
pub fn ff_filter_graph_remove_filter(graph: &AVFilterGraphRef, filter: &FilterContextRef) {
    let mut g = graph.borrow_mut();
    let Some(pos) = g
        .filters
        .iter()
        .position(|f| Rc::ptr_eq(f, filter))
    else {
        return;
    };
    g.filters.swap_remove(pos);
    if g.nb_filters > 0 {
        g.nb_filters -= 1;
    }
    filter.borrow_mut().graph = None;
    let outputs: Vec<Option<FilterLinkRef>> = filter.borrow().outputs.clone();
    for out in outputs.into_iter().flatten() {
        out.borrow_mut().graph = None;
    }
}

/// `avfilter_graph_free()`.
pub fn avfilter_graph_free(graph: &mut Option<AVFilterGraphRef>) {
    let Some(g) = graph.take() else {
        return;
    };
    // NOTE: the Ref from `g.borrow()` must not be held across
    // `avfilter_free()` (which mutably borrows the graph through
    // `ff_filter_graph_remove_filter`), so the next filter is fetched in a
    // scoped block.
    loop {
        let f = {
            let gg = g.borrow();
            gg.filters.first().cloned()
        };
        let Some(f) = f else {
            break;
        };
        avfilter_free(f);
    }
    g.borrow_mut().filters.clear();
    g.borrow_mut().nb_filters = 0;
    g.borrow_mut().sink_links.clear();
}

// ============================================================ AVFilterLink

/// `AVFilterLink` merged with `FilterLink` and `FilterLinkInternal`.
///
/// The C layout nests `FilterLinkInternal { FilterLink { AVFilterLink } }`;
/// all fields are flattened here.  `srcpad`/`dstpad` are pad indices into
/// the source/destination context's pad arrays (C stores pointers).
#[derive(Debug)]
pub struct AVFilterLink {
    // ---- public AVFilterLink
    /// `src`.
    pub src: Option<Weak<RefCell<AVFilterContext>>>,
    /// `srcpad` (index).
    pub srcpad: usize,
    /// `dst`.
    pub dst: Option<Weak<RefCell<AVFilterContext>>>,
    /// `dstpad` (index).
    pub dstpad: usize,
    /// `type`.
    pub type_: i32,
    /// `format`.
    pub format: i32,
    /// `w` (video).
    pub w: i32,
    /// `h` (video).
    pub h: i32,
    /// `sample_aspect_ratio`.
    pub sample_aspect_ratio: AVRational,
    /// `colorspace`.
    pub colorspace: i32,
    /// `color_range`.
    pub color_range: i32,
    /// `sample_rate` (audio).
    pub sample_rate: i32,
    /// `ch_layout` (audio).
    pub ch_layout: AVChannelLayout,
    /// `time_base`.
    pub time_base: AVRational,
    /// `side_data`.
    pub side_data: Vec<AVFrameSideData>,
    /// `nb_side_data`.
    pub nb_side_data: i32,
    /// `alpha_mode`.
    pub alpha_mode: i32,
    /// `chroma_location`.
    pub chroma_location: i32,
    /// `incfg`.
    pub incfg: AVFilterFormatsConfig,
    /// `outcfg`.
    pub outcfg: AVFilterFormatsConfig,
    // ---- FilterLink
    /// `graph`.
    pub graph: Option<Weak<RefCell<AVFilterGraph>>>,
    /// `current_pts`.
    pub current_pts: i64,
    /// `current_pts_us`.
    pub current_pts_us: i64,
    /// `min_samples`.
    pub min_samples: i32,
    /// `max_samples`.
    pub max_samples: i32,
    /// `frame_count_in`.
    pub frame_count_in: i64,
    /// `frame_count_out`.
    pub frame_count_out: i64,
    /// `sample_count_in`.
    pub sample_count_in: i64,
    /// `sample_count_out`.
    pub sample_count_out: i64,
    /// `frame_rate`.
    pub frame_rate: AVRational,
    /// `hw_frames_ctx`.
    pub hw_frames_ctx: Option<AVBufferRef>,
    // ---- FilterLinkInternal
    /// `frame_pool`.
    pub frame_pool: FFFramePool,
    /// `fifo`.
    pub fifo: FFFrameQueue,
    /// `cfg_format`.
    pub cfg_format: i32,
    /// `cfg_w`.
    pub cfg_w: i32,
    /// `cfg_h`.
    pub cfg_h: i32,
    /// `frame_blocked_in`.
    pub frame_blocked_in: i32,
    /// `status_in`.
    pub status_in: i32,
    /// `status_in_pts`.
    pub status_in_pts: i64,
    /// `status_out`.
    pub status_out: i32,
    /// `frame_wanted_out`.
    pub frame_wanted_out: i32,
    /// `age_index`.
    pub age_index: i32,
    /// `init_state` (`AVLINK_*`).
    pub init_state: u8,
}

impl Default for AVFilterLink {
    fn default() -> Self {
        Self {
            src: None,
            srcpad: 0,
            dst: None,
            dstpad: 0,
            type_: AVMEDIA_TYPE_UNKNOWN,
            format: -1,
            w: 0,
            h: 0,
            sample_aspect_ratio: AVRational::default(),
            colorspace: AVCOL_SPC_UNSPECIFIED,
            color_range: 0,
            sample_rate: 0,
            ch_layout: AVChannelLayout::EMPTY,
            time_base: AVRational::default(),
            side_data: Vec::new(),
            nb_side_data: 0,
            alpha_mode: 0,
            chroma_location: 0,
            incfg: AVFilterFormatsConfig::default(),
            outcfg: AVFilterFormatsConfig::default(),
            graph: None,
            // C av_mallocz() zero-initializes the whole FilterLinkInternal;
            // these fields are only set to AV_NOPTS_VALUE later (e.g. by
            // ff_filter_config_links / update_link_current_pts).
            current_pts: 0,
            current_pts_us: 0,
            min_samples: 0,
            max_samples: 0,
            frame_count_in: 0,
            frame_count_out: 0,
            sample_count_in: 0,
            sample_count_out: 0,
            frame_rate: AVRational::default(),
            hw_frames_ctx: None,
            frame_pool: FFFramePool,
            fifo: FFFrameQueue::default(),
            cfg_format: 0,
            cfg_w: 0,
            cfg_h: 0,
            frame_blocked_in: 0,
            status_in: 0,
            status_in_pts: 0,
            status_out: 0,
            frame_wanted_out: 0,
            age_index: 0,
            init_state: AVLINK_UNINIT,
        }
    }
}

// ========================================================= AVFilterContext

/// `AVFilterContext` merged with `FFFilterContext` (avfilter_internal.h).
pub struct AVFilterContext {
    // ---- public AVFilterContext
    /// `av_class`.
    pub av_class: Option<AVClass>,
    /// `filter`.
    pub filter: AVFilter,
    /// `name`.
    pub name: Option<String>,
    /// `input_pads`.
    pub input_pads: Vec<AVFilterPad>,
    /// `inputs`.
    pub inputs: Vec<Option<FilterLinkRef>>,
    /// `nb_inputs`.
    pub nb_inputs: u32,
    /// `output_pads`.
    pub output_pads: Vec<AVFilterPad>,
    /// `outputs`.
    pub outputs: Vec<Option<FilterLinkRef>>,
    /// `nb_outputs`.
    pub nb_outputs: u32,
    /// `priv` (filter private data; an `OptObject` for option-backed filters).
    pub priv_: Option<Box<dyn Any>>,
    /// `graph`.
    pub graph: Option<Weak<RefCell<AVFilterGraph>>>,
    /// `thread_type`.
    pub thread_type: i32,
    /// `nb_threads`.
    pub nb_threads: i32,
    /// `enable_str`.
    pub enable_str: Option<String>,
    /// `is_disabled`.
    pub is_disabled: i32,
    /// `hw_device_ctx`.
    pub hw_device_ctx: Option<AVBufferRef>,
    /// `extra_hw_frames`.
    pub extra_hw_frames: i32,
    // ---- FFFilterContext
    /// `execute`.
    pub execute: Option<AvfilterExecuteFunc>,
    /// `state_flags` (`AV_CLASS_STATE_*`).
    pub state_flags: u32,
    /// `ready`.
    pub ready: u32,
    /// `enable` (parsed expression).
    pub enable: Option<AVExpr>,
    /// `var_values` (enable expression variables).
    pub var_values: Option<Vec<f64>>,
    /// `command_queue`.
    pub command_queue: Option<Box<AVFilterCommand>>,
}

impl Default for AVFilterContext {
    fn default() -> Self {
        Self {
            av_class: None,
            filter: AVFilter::default(),
            name: None,
            input_pads: Vec::new(),
            inputs: Vec::new(),
            nb_inputs: 0,
            output_pads: Vec::new(),
            outputs: Vec::new(),
            nb_outputs: 0,
            priv_: None,
            graph: None,
            thread_type: 0,
            nb_threads: 0,
            enable_str: None,
            is_disabled: 0,
            hw_device_ctx: None,
            extra_hw_frames: 0,
            execute: None,
            state_flags: 0,
            ready: 0,
            enable: None,
            var_values: None,
            command_queue: None,
        }
    }
}

impl std::fmt::Debug for AVFilterContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AVFilterContext")
            .field("name", &self.name)
            .field("filter", &self.filter)
            .field("nb_inputs", &self.nb_inputs)
            .field("nb_outputs", &self.nb_outputs)
            .field("state_flags", &self.state_flags)
            .field("ready", &self.ready)
            .field("is_disabled", &self.is_disabled)
            .finish_non_exhaustive()
    }
}

// ============================================================ helpers

/// `av_q2d()`.
#[inline]
#[must_use]
pub fn av_q2d(a: AVRational) -> f64 {
    a.num as f64 / a.den as f64
}

/// `av_make_q()`.
#[inline]
#[must_use]
pub fn av_make_q(num: i32, den: i32) -> AVRational {
    AVRational::new(num, den)
}

/// `av_samples_copy()` — copy samples between two frames.
fn av_samples_copy(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_offset: i32,
    src_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align =
        av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let data_size = nb_samples * block_align;
    for i in 0..planes.max(0) as usize {
        let d_off = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let s_off = src_offset.max(0) as usize * block_align.max(0) as usize;
        let n = data_size.max(0) as usize;
        let src_plane = src.plane(i);
        let dst_plane = dst.plane_mut(i);
        if d_off + n <= dst_plane.len() && s_off + n <= src_plane.len() {
            dst_plane[d_off..d_off + n].copy_from_slice(&src_plane[s_off..s_off + n]);
        }
    }
}

/// `av_samples_set_silence()`.
fn av_samples_set_silence(
    dst: &mut AVFrame,
    dst_offset: i32,
    nb_samples: i32,
    nb_channels: i32,
    sample_fmt: i32,
) {
    let planar = av_sample_fmt_is_planar(sample_fmt);
    let planes = if planar { nb_channels } else { 1 };
    let block_align =
        av_get_bytes_per_sample(sample_fmt) * if planar { 1 } else { nb_channels };
    let data_size = nb_samples * block_align;
    for i in 0..planes.max(0) as usize {
        let d_off = dst_offset.max(0) as usize * block_align.max(0) as usize;
        let n = data_size.max(0) as usize;
        let dst_plane = dst.plane_mut(i);
        if d_off + n <= dst_plane.len() {
            dst_plane[d_off..d_off + n].fill(0);
        }
    }
}

// ===================================================== video/audio buffers

/// `ff_null_get_video_buffer()` (video.c).
pub fn ff_null_get_video_buffer(link: &FilterLinkRef, w: i32, h: i32) -> Option<AVFrame> {
    let out = link.borrow().dst.as_ref().and_then(|d| d.upgrade()).and_then(|d| {
        d.borrow().outputs.first().and_then(|o| o.clone())
    })?;
    ff_get_video_buffer(&out, w, h)
}

/// `set_link_props()` (video.c).
fn set_link_props(frame: &mut AVFrame, link: &AVFilterLink) {
    frame.sample_aspect_ratio = link.sample_aspect_ratio;
    frame.colorspace = link.colorspace;
    frame.color_range = link.color_range;
    frame.alpha_mode = link.alpha_mode;
    frame.chroma_location = link.chroma_location;
}

/// `ff_default_get_video_buffer()` (video.c).
///
/// Frame pools are not modeled: a fresh frame is allocated each call
/// (upstream `ff_frame_pool_get()` would return a pooled frame with the
/// same format/width/height).
pub fn ff_default_get_video_buffer(link: &FilterLinkRef, w: i32, h: i32) -> Option<AVFrame> {
    let format = link.borrow().format;
    let mut frame = AVFrame::new();
    frame.format = format;
    frame.width = w;
    frame.height = h;
    if av_frame_get_buffer(&mut frame, 0) < 0 {
        return None;
    }
    {
        let l = link.borrow();
        set_link_props(&mut frame, &l);
    }
    Some(frame)
}

/// `ff_get_video_buffer()` (video.c).
pub fn ff_get_video_buffer(link: &FilterLinkRef, w: i32, h: i32) -> Option<AVFrame> {
    let get_buffer = {
        let l = link.borrow();
        let dst = l.dst.as_ref().and_then(|d| d.upgrade());
        dst.and_then(|d| {
            let b = d.borrow();
            b.input_pads.get(l.dstpad).and_then(|p| p.get_buffer)
        })
    };
    if let Some(GetBufferFn::Video(f)) = get_buffer {
        if let Some(frame) = f(link, w, h) {
            return Some(frame);
        }
    }
    ff_default_get_video_buffer(link, w, h)
}

/// `ff_null_get_audio_buffer()` (audio.c).
pub fn ff_null_get_audio_buffer(link: &FilterLinkRef, nb_samples: i32) -> Option<AVFrame> {
    let out = link.borrow().dst.as_ref().and_then(|d| d.upgrade()).and_then(|d| {
        d.borrow().outputs.first().and_then(|o| o.clone())
    })?;
    ff_get_audio_buffer(&out, nb_samples)
}

/// `ff_default_get_audio_buffer()` (audio.c).
pub fn ff_default_get_audio_buffer(link: &FilterLinkRef, nb_samples: i32) -> Option<AVFrame> {
    let (channels, format, sample_rate, ch_layout) = {
        let l = link.borrow();
        (
            l.ch_layout.nb_channels,
            l.format,
            l.sample_rate,
            l.ch_layout.clone(),
        )
    };
    let mut frame = AVFrame::new();
    frame.format = format;
    frame.nb_samples = nb_samples;
    frame.ch_layout = ch_layout;
    frame.sample_rate = sample_rate;
    if av_frame_get_buffer(&mut frame, 0) < 0 {
        return None;
    }
    av_samples_set_silence(&mut frame, 0, nb_samples, channels, format);
    Some(frame)
}

/// `ff_get_audio_buffer()` (audio.c).
pub fn ff_get_audio_buffer(link: &FilterLinkRef, nb_samples: i32) -> Option<AVFrame> {
    let get_buffer = {
        let l = link.borrow();
        let dst = l.dst.as_ref().and_then(|d| d.upgrade());
        dst.and_then(|d| {
            let b = d.borrow();
            b.input_pads.get(l.dstpad).and_then(|p| p.get_buffer)
        })
    };
    if let Some(GetBufferFn::Audio(f)) = get_buffer {
        if let Some(frame) = f(link, nb_samples) {
            return Some(frame);
        }
    }
    ff_default_get_audio_buffer(link, nb_samples)
}

// ============================================================ avfilter class

/// `avfilter_options[]` (avfilter.c).
fn avfilter_options() -> Vec<AVOption> {
    const FLAGS: i32 = AV_OPT_FLAG_FILTERING_PARAM;
    const TFLAGS: i32 = AV_OPT_FLAG_FILTERING_PARAM | AV_OPT_FLAG_RUNTIME_PARAM;
    let int_max = i32::MAX as f64;
    vec![
        AVOption::flags(
            "thread_type",
            "Allowed thread types",
            core::mem::offset_of!(AVFilterContext, thread_type),
            AVFILTER_THREAD_SLICE as i64,
            "thread_type",
        )
        .range(0.0, int_max)
        .flags_bits(FLAGS),
        AVOption::constant("slice", "", "thread_type", AVFILTER_THREAD_SLICE as i64),
        AVOption::string(
            "enable",
            "set enable expression",
            core::mem::offset_of!(AVFilterContext, enable_str),
            None,
        )
        .flags_bits(TFLAGS),
        AVOption::int(
            "threads",
            "Allowed number of threads",
            core::mem::offset_of!(AVFilterContext, nb_threads),
            0,
        )
        .range(0.0, int_max)
        .flags_bits(FLAGS)
        .unit("threads"),
        AVOption::constant("auto", "autodetect a suitable number of threads to use", "threads", 0),
        AVOption::int(
            "extra_hw_frames",
            "Number of extra hardware frames to allocate for the user",
            core::mem::offset_of!(AVFilterContext, extra_hw_frames),
            -1,
        )
        .range(-1.0, int_max)
        .flags_bits(FLAGS),
    ]
}

/// `avfilter_class` (avfilter.c).
fn avfilter_class() -> AVClass {
    AVClass {
        class_name: "AVFilter",
        item_name: None,
        option: avfilter_options(),
        version: rustmpeg_util::version::LIBAVUTIL_VERSION_INT,
        category: rustmpeg_util::opt::class_category::FILTER,
        state_flags_offset: core::mem::offset_of!(AVFilterContext, state_flags),
        ..AVClass::new("AVFilter")
    }
}

/// `filtergraph_options[]` (avfiltergraph.c).
fn filtergraph_options() -> Vec<AVOption> {
    const F: i32 = AV_OPT_FLAG_FILTERING_PARAM;
    const V: i32 = AV_OPT_FLAG_VIDEO_PARAM;
    const A: i32 = AV_OPT_FLAG_AUDIO_PARAM;
    let int_max = i32::MAX as f64;
    let uint_max = u32::MAX as f64;
    vec![
        AVOption::flags(
            "thread_type",
            "Allowed thread types",
            core::mem::offset_of!(AVFilterGraph, thread_type),
            AVFILTER_THREAD_SLICE as i64,
            "thread_type",
        )
        .range(0.0, int_max)
        .flags_bits(F | V | A),
        AVOption::constant("slice", "", "thread_type", AVFILTER_THREAD_SLICE as i64)
            .flags_bits(F | V | A),
        AVOption::int(
            "threads",
            "Maximum number of threads",
            core::mem::offset_of!(AVFilterGraph, nb_threads),
            0,
        )
        .range(0.0, int_max)
        .flags_bits(F | V | A)
        .unit("threads"),
        AVOption::constant(
            "auto",
            "autodetect a suitable number of threads to use",
            "threads",
            0,
        )
        .flags_bits(F | V | A),
        AVOption::string(
            "scale_sws_opts",
            "default scale filter options",
            core::mem::offset_of!(AVFilterGraph, scale_sws_opts),
            None,
        )
        .flags_bits(F | V),
        AVOption::string(
            "aresample_swr_opts",
            "default aresample filter options",
            core::mem::offset_of!(AVFilterGraph, aresample_swr_opts),
            None,
        )
        .flags_bits(F | A),
        AVOption::new(
            "max_buffered_frames",
            "maximum number of buffered frames allowed",
            core::mem::offset_of!(AVFilterGraph, max_buffered_frames),
            AVOptionType::UINT,
            OptDefaultValue::Int(0),
        )
        .range(0.0, uint_max)
        .flags_bits(F | V | A),
    ]
}

/// `filtergraph_class` (avfiltergraph.c).
fn avfilter_graph_class() -> AVClass {
    AVClass {
        class_name: "AVFilterGraph",
        option: filtergraph_options(),
        version: rustmpeg_util::version::LIBAVUTIL_VERSION_INT,
        category: rustmpeg_util::opt::class_category::FILTER,
        ..AVClass::new("AVFilterGraph")
    }
}

/// `avfilter_get_class()`.
#[must_use]
pub fn avfilter_get_class() -> &'static AVClass {
    static CLASS: OnceLock<AVClass> = OnceLock::new();
    CLASS.get_or_init(avfilter_class)
}

// ====================================================== append pads

/// `append_pad()`.
fn append_pad(
    count: &mut u32,
    pads: &mut Vec<AVFilterPad>,
    links: &mut Vec<Option<FilterLinkRef>>,
    newpad: &AVFilterPad,
) -> i32 {
    let idx = *count as usize;
    if idx < pads.len() {
        pads[idx] = newpad.clone();
    } else {
        pads.push(newpad.clone());
    }
    if idx < links.len() {
        links[idx] = None;
    } else {
        links.push(None);
    }
    *count += 1;
    0
}

/// `ff_append_inpad()`.
pub fn ff_append_inpad(f: &FilterContextRef, p: &AVFilterPad) -> i32 {
    let mut ctx = f.borrow_mut();
    let c: &mut AVFilterContext = &mut *ctx;
    append_pad(&mut c.nb_inputs, &mut c.input_pads, &mut c.inputs, p)
}

/// `ff_append_inpad_free_name()`.
pub fn ff_append_inpad_free_name(f: &FilterContextRef, p: &AVFilterPad) -> i32 {
    let mut p = p.clone();
    p.flags |= AVFILTERPAD_FLAG_FREE_NAME;
    ff_append_inpad(f, &p)
}

/// `ff_append_outpad()`.
pub fn ff_append_outpad(f: &FilterContextRef, p: &AVFilterPad) -> i32 {
    let mut ctx = f.borrow_mut();
    let c: &mut AVFilterContext = &mut *ctx;
    append_pad(&mut c.nb_outputs, &mut c.output_pads, &mut c.outputs, p)
}

/// `ff_append_outpad_free_name()`.
pub fn ff_append_outpad_free_name(f: &FilterContextRef, p: &AVFilterPad) -> i32 {
    let mut p = p.clone();
    p.flags |= AVFILTERPAD_FLAG_FREE_NAME;
    ff_append_outpad(f, &p)
}

// ============================================================ avfilter_link

/// `avfilter_link()`.
pub fn avfilter_link(
    src: &FilterContextRef,
    srcpad: u32,
    dst: &FilterContextRef,
    dstpad: u32,
) -> i32 {
    // av_assert0(src->graph); av_assert0(dst->graph); av_assert0(src->graph == dst->graph);
    let src_graph = src.borrow().graph.clone();
    let dst_graph = dst.borrow().graph.clone();
    let (src_graph, dst_graph) = match (src_graph, dst_graph) {
        (Some(a), Some(b)) => (a, b),
        _ => panic!("avfilter_link: filter has no graph"),
    };
    let (src_graph, dst_graph) = (src_graph.upgrade(), dst_graph.upgrade());
    match (src_graph, dst_graph) {
        (Some(a), Some(b)) => assert!(Rc::ptr_eq(&a, &b), "avfilter_link: graphs differ"),
        _ => panic!("avfilter_link: dangling graph"),
    }

    let (src_nb_outputs, dst_nb_inputs, src_out, dst_in) = {
        let s = src.borrow();
        let d = dst.borrow();
        (
            s.nb_outputs,
            d.nb_inputs,
            s.outputs.get(srcpad as usize).is_some_and(|o| o.is_some()),
            d.inputs.get(dstpad as usize).is_some_and(|i| i.is_some()),
        )
    };
    if src_nb_outputs <= srcpad || dst_nb_inputs <= dstpad || src_out || dst_in {
        return averror(EINVAL);
    }

    let (src_state, dst_state) = (
        src.borrow().state_flags,
        dst.borrow().state_flags,
    );
    if src_state & AV_CLASS_STATE_INITIALIZED == 0 || dst_state & AV_CLASS_STATE_INITIALIZED == 0 {
        av_log(None, AV_LOG_ERROR, "Filters must be initialized before linking.\n");
        return averror(EINVAL);
    }

    let (src_pad_type, dst_pad_type, src_name, dst_name) = {
        let s = src.borrow();
        let d = dst.borrow();
        (
            s.output_pads.get(srcpad as usize).map(|p| p.type_),
            d.input_pads.get(dstpad as usize).map(|p| p.type_),
            s.name.clone(),
            d.name.clone(),
        )
    };
    let (Some(src_pad_type), Some(dst_pad_type)) = (src_pad_type, dst_pad_type) else {
        return averror(EINVAL);
    };
    if src_pad_type != dst_pad_type {
        let src_type = av_get_media_type_string(src_pad_type).unwrap_or("?");
        let dst_type = av_get_media_type_string(dst_pad_type).unwrap_or("?");
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Media type mismatch between the '{}' filter output pad {} ({}) and the '{}' filter input pad {} ({})\n",
                src_name.as_deref().unwrap_or(""),
                srcpad,
                src_type,
                dst_name.as_deref().unwrap_or(""),
                dstpad,
                dst_type
            ),
        );
        return averror(EINVAL);
    }

    let mut link = AVFilterLink::default();
    link.src = Some(Rc::downgrade(src));
    link.dst = Some(Rc::downgrade(dst));
    link.srcpad = srcpad as usize;
    link.dstpad = dstpad as usize;
    link.type_ = src_pad_type;
    link.format = -1;
    link.colorspace = AVCOL_SPC_UNSPECIFIED;
    // li->l.graph = src->graph (held weakly here to keep the ownership
    // graph acyclic).
    link.graph = src.borrow().graph.clone();
    // av_assert0(AV_PIX_FMT_NONE == -1 && AV_SAMPLE_FMT_NONE == -1);
    debug_assert_eq!(AV_PIX_FMT_NONE, -1);
    debug_assert_eq!(AV_SAMPLE_FMT_NONE, -1);
    let graph = src.borrow().graph.as_ref().and_then(|g| g.upgrade());
    if let Some(graph) = graph {
        let fqg = graph.borrow().frame_queues.clone();
        ff_framequeue_init(&mut link.fifo, fqg);
    }
    let link = Rc::new(RefCell::new(link));

    src.borrow_mut().outputs[srcpad as usize] = Some(link.clone());
    dst.borrow_mut().inputs[dstpad as usize] = Some(link);
    0
}

// ============================================================ link freeing

/// `link_free()` (avfilter.c).
fn link_free(link: &FilterLinkRef) {
    ff_framequeue_free(&mut link.borrow_mut().fifo);
    ff_frame_pool_uninit(&mut link.borrow_mut().frame_pool);
    link.borrow_mut().ch_layout.uninit();
    av_frame_side_data_free(&mut link.borrow_mut().side_data);
    av_buffer_unref(&mut link.borrow_mut().hw_frames_ctx);
}

/// `update_link_current_pts()` (avfilter.c).
fn update_link_current_pts(link: &mut AVFilterLink, pts: i64) {
    if pts == AV_NOPTS_VALUE {
        return;
    }
    link.current_pts = pts;
    link.current_pts_us = av_rescale_q(pts, link.time_base, av_get_time_base_q());
    // TODO use duration; the age heap is only used by the graph scheduler.
    if link.graph.is_some() && link.age_index >= 0 {
        // ff_avfilter_graph_update_heap(graph, li) — no-op in this model.
    }
}

/// `ff_filter_set_ready()` (avfilter.c).
pub fn ff_filter_set_ready(filter: &FilterContextRef, priority: u32) {
    let mut ctx = filter.borrow_mut();
    ctx.ready = ctx.ready.max(priority);
}

/// `filter_unblock()` (avfilter.c).
fn filter_unblock(filter: &FilterContextRef) {
    let outputs: Vec<Option<FilterLinkRef>> = filter.borrow().outputs.clone();
    for out in outputs.into_iter().flatten() {
        out.borrow_mut().frame_blocked_in = 0;
    }
}

/// `ff_avfilter_link_set_in_status()` (avfilter.c).
pub fn ff_avfilter_link_set_in_status(link: &FilterLinkRef, status: i32, pts: i64) {
    {
        let mut l = link.borrow_mut();
        if l.status_in == status {
            return;
        }
        // av_assert0(!li->status_in);
        l.status_in = status;
        l.status_in_pts = pts;
        l.frame_wanted_out = 0;
        l.frame_blocked_in = 0;
    }
    let dst = link.borrow().dst.as_ref().and_then(|d| d.upgrade());
    if let Some(dst) = dst {
        filter_unblock(&dst);
        ff_filter_set_ready(&dst, 200);
    }
}

/// `link_set_out_status()` (avfilter.c).
fn link_set_out_status(link: &FilterLinkRef, status: i32, pts: i64) {
    {
        let mut l = link.borrow_mut();
        // av_assert0(!li->frame_wanted_out);
        // av_assert0(!li->status_out);
        l.status_out = status;
        if pts != AV_NOPTS_VALUE {
            update_link_current_pts(&mut l, pts);
        }
    }
    let dst = link.borrow().dst.as_ref().and_then(|d| d.upgrade());
    let src = link.borrow().src.as_ref().and_then(|s| s.upgrade());
    if let Some(dst) = dst {
        filter_unblock(&dst);
    }
    if let Some(src) = src {
        ff_filter_set_ready(&src, 200);
    }
}

// ==================================================== avfilter_insert_filter

/// `avfilter_insert_filter()` (avfilter.c).
pub fn avfilter_insert_filter(
    link: &FilterLinkRef,
    filt: &FilterContextRef,
    filt_srcpad_idx: u32,
    filt_dstpad_idx: u32,
) -> i32 {
    let (dst, dstpad_idx, filt_name, src_name, dst_name) = {
        let l = link.borrow();
        let dst = l.dst.as_ref().and_then(|d| d.upgrade());
        let src = l.src.as_ref().and_then(|s| s.upgrade());
        let dst_name = dst.as_ref().and_then(|d| d.borrow().name.clone());
        (
            dst,
            l.dstpad,
            filt.borrow().name.clone().unwrap_or_default(),
            src.and_then(|s| s.borrow().name.clone()),
            dst_name,
        )
    };
    let Some(dst) = dst else {
        return averror(EINVAL);
    };
    av_log(
        None,
        AV_LOG_VERBOSE,
        &format!(
            "auto-inserting filter '{}' between the filter '{}' and the filter '{}'\n",
            filt_name,
            src_name.unwrap_or_default(),
            dst_name.unwrap_or_default()
        ),
    );

    dst.borrow_mut().inputs[dstpad_idx] = None;
    let ret = avfilter_link(filt, filt_dstpad_idx, &dst, dstpad_idx as u32);
    if ret < 0 {
        dst.borrow_mut().inputs[dstpad_idx] = Some(link.clone());
        return ret;
    }

    {
        let mut l = link.borrow_mut();
        l.dst = Some(Rc::downgrade(filt));
        l.dstpad = filt_srcpad_idx as usize;
    }
    filt.borrow_mut().inputs[filt_srcpad_idx as usize] = Some(link.clone());

    // Preserve any negotiated format information on the link.
    {
        let mut l = link.borrow_mut();
        let f = filt.borrow();
        let out = f.outputs.get(filt_dstpad_idx as usize).and_then(|o| o.clone());
        if let Some(out) = out {
            let mut o = out.borrow_mut();
            if l.outcfg.formats.is_some() {
                ff_formats_changeref(&mut l.outcfg.formats, &mut o.outcfg.formats);
            }
            if l.outcfg.color_spaces.is_some() {
                ff_formats_changeref(&mut l.outcfg.color_spaces, &mut o.outcfg.color_spaces);
            }
            if l.outcfg.color_ranges.is_some() {
                ff_formats_changeref(&mut l.outcfg.color_ranges, &mut o.outcfg.color_ranges);
            }
            if l.outcfg.alpha_modes.is_some() {
                ff_formats_changeref(&mut l.outcfg.alpha_modes, &mut o.outcfg.alpha_modes);
            }
            if l.outcfg.chroma_locations.is_some() {
                ff_formats_changeref(&mut l.outcfg.chroma_locations, &mut o.outcfg.chroma_locations);
            }
            if l.outcfg.samplerates.is_some() {
                ff_formats_changeref(&mut l.outcfg.samplerates, &mut o.outcfg.samplerates);
            }
            if l.outcfg.channel_layouts.is_some() {
                ff_channel_layouts_changeref(&mut l.outcfg.channel_layouts, &mut o.outcfg.channel_layouts);
            }
        }
    }
    0
}

// ==================================================== ff_filter_config_links

/// `ff_filter_config_links()` (avfilter.c).
pub fn ff_filter_config_links(filter: &FilterContextRef) -> i32 {
    let inputs: Vec<Option<FilterLinkRef>> = filter.borrow().inputs.clone();
    for (i, link_opt) in inputs.into_iter().enumerate() {
        let Some(link) = link_opt else {
            continue;
        };

        let (src, dst, init_state, type_) = {
            let l = link.borrow();
            (
                l.src.as_ref().and_then(|s| s.upgrade()),
                l.dst.as_ref().and_then(|d| d.upgrade()),
                l.init_state,
                l.type_,
            )
        };
        let (Some(src), Some(dst)) = (src, dst) else {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Not all input and output are properly linked ({}).\n",
                    i
                ),
            );
            return averror(EINVAL);
        };

        // inlink = link->src->nb_inputs ? link->src->inputs[0] : NULL
        let inlink: Option<FilterLinkRef> = {
            let s = src.borrow();
            if s.nb_inputs > 0 {
                s.inputs.first().and_then(|x| x.clone())
            } else {
                None
            }
        };

        {
            let mut l = link.borrow_mut();
            l.current_pts = AV_NOPTS_VALUE;
            l.current_pts_us = AV_NOPTS_VALUE;
        }

        match init_state {
            AVLINK_INIT => continue,
            AVLINK_STARTINIT => {
                av_log(None, AV_LOG_INFO, "circular filter chain detected\n");
                return 0;
            }
            _ => {}
        }

        link.borrow_mut().init_state = AVLINK_STARTINIT;

        let ret = ff_filter_config_links(&src);
        if ret < 0 {
            return ret;
        }

        let srcpad_config_props = {
            let l = link.borrow();
            let s = src.borrow();
            s.output_pads.get(l.srcpad).and_then(|p| p.config_props)
        };
        if srcpad_config_props.is_none() && src.borrow().nb_inputs != 1 {
            av_log(
                None,
                AV_LOG_ERROR,
                "Source filters and filters with more than one input must set config_props() callbacks on all outputs\n",
            );
            return averror(EINVAL);
        }

        // Copy side data before config_props() is called, so the filter may
        // remove it for the next filter in the chain.
        {
            let inlink_sd: Vec<AVFrameSideData> = inlink
                .as_ref()
                .map(|il| il.borrow().side_data.clone())
                .unwrap_or_default();
            let inlink_nb = inlink
                .as_ref()
                .map(|il| il.borrow().nb_side_data)
                .unwrap_or(0);
            let mut l = link.borrow_mut();
            if inlink_nb > 0 && l.nb_side_data == 0 {
                for sd in &inlink_sd {
                    let ret = av_frame_side_data_clone(&mut l.side_data, Some(sd), 0);
                    if ret < 0 {
                        av_frame_side_data_free(&mut l.side_data);
                        return ret;
                    }
                }
                l.nb_side_data = l.side_data.len() as i32;
            }
        }

        if let Some(config_link) = srcpad_config_props {
            let ret = config_link(&link);
            if ret < 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to configure output pad on {}\n",
                        src.borrow().name.as_deref().unwrap_or("")
                    ),
                );
                return ret;
            }
        }

        match type_ {
            AVMEDIA_TYPE_VIDEO => {
                let mut l = link.borrow_mut();
                if l.time_base.num == 0 && l.time_base.den == 0 {
                    l.time_base = inlink
                        .as_ref()
                        .map(|il| il.borrow().time_base)
                        .unwrap_or_else(av_get_time_base_q);
                }
                if l.sample_aspect_ratio.num == 0 && l.sample_aspect_ratio.den == 0 {
                    l.sample_aspect_ratio = inlink
                        .as_ref()
                        .map(|il| il.borrow().sample_aspect_ratio)
                        .unwrap_or(AVRational::new(1, 1));
                }
                if let Some(il) = &inlink {
                    let (fr, w, h) = {
                        let b = il.borrow();
                        (b.frame_rate, b.w, b.h)
                    };
                    if l.frame_rate.num == 0 && l.frame_rate.den == 0 {
                        l.frame_rate = fr;
                    }
                    if l.w == 0 {
                        l.w = w;
                    }
                    if l.h == 0 {
                        l.h = h;
                    }
                } else if l.w == 0 || l.h == 0 {
                    av_log(
                        None,
                        AV_LOG_ERROR,
                        "Video source filters must set their output link's width and height\n",
                    );
                    return averror(EINVAL);
                }
            }
            AVMEDIA_TYPE_AUDIO => {
                let mut l = link.borrow_mut();
                if let Some(il) = &inlink {
                    let tb = il.borrow().time_base;
                    if l.time_base.num == 0 && l.time_base.den == 0 {
                        l.time_base = tb;
                    }
                }
                if l.time_base.num == 0 && l.time_base.den == 0 {
                    l.time_base = AVRational::new(1, l.sample_rate);
                }
            }
            _ => {}
        }

        // Propagate the hardware frames context through non-hwframe-aware
        // filters.
        {
            let (src_nb_inputs, flags_internal) = {
                let s = src.borrow();
                (s.nb_inputs, s.filter.flags_internal)
            };
            if src_nb_inputs > 0 && flags_internal & FF_FILTER_FLAG_HWFRAME_AWARE == 0 {
                let l0 = src.borrow().inputs.first().and_then(|x| x.clone());
                if let Some(l0) = l0 {
                    let hw = l0.borrow().hw_frames_ctx.clone();
                    if let Some(hw) = hw {
                        let mut l = link.borrow_mut();
                        // av_assert0(!li->l.hw_frames_ctx && "should not be set by non-hwframe-aware filter");
                        debug_assert!(l.hw_frames_ctx.is_none());
                        l.hw_frames_ctx = Some(hw);
                    }
                }
            }
        }

        let dstpad_config_props = {
            let l = link.borrow();
            let d = dst.borrow();
            d.input_pads.get(l.dstpad).and_then(|p| p.config_props)
        };
        if let Some(config_link) = dstpad_config_props {
            let ret = config_link(&link);
            if ret < 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Failed to configure input pad on {}\n",
                        dst.borrow().name.as_deref().unwrap_or("")
                    ),
                );
                return ret;
            }
        }

        {
            let (fmt, w, h) = {
                let l = link.borrow();
                (l.format, l.w, l.h)
            };
            let mut l = link.borrow_mut();
            l.cfg_format = fmt;
            l.cfg_w = w;
            l.cfg_h = h;
            l.init_state = AVLINK_INIT;
        }
    }
    0
}

// ============================================================ ff_request_frame

/// `ff_request_frame()` (avfilter.c).
pub fn ff_request_frame(link: &FilterLinkRef) -> i32 {
    let (status_out, status_in, queued, status_in_pts) = {
        let l = link.borrow();
        (l.status_out, l.status_in, l.fifo.queue.len(), l.status_in_pts)
    };
    if status_out != 0 {
        return status_out;
    }
    if status_in != 0 {
        if queued > 0 {
            return 0;
        }
        link_set_out_status(link, status_in, status_in_pts);
        return link.borrow().status_out;
    }
    link.borrow_mut().frame_wanted_out = 1;
    let src = link.borrow().src.as_ref().and_then(|s| s.upgrade());
    if let Some(src) = src {
        ff_filter_set_ready(&src, 100);
    }
    0
}

/// `guess_status_pts()` (avfilter.c).
fn guess_status_pts(filter: &FilterContextRef, status: i32, link_time_base: AVRational) -> i64 {
    let inputs: Vec<Option<FilterLinkRef>> = filter.borrow().inputs.clone();
    let mut r: i64 = i64::MAX;
    for input in inputs.iter().flatten() {
        let (status_out, current_pts, time_base) = {
            let l = input.borrow();
            (l.status_out, l.current_pts, l.time_base)
        };
        if status_out == status {
            r = r.min(av_rescale_q(current_pts, time_base, link_time_base));
        }
    }
    if r < i64::MAX {
        return r;
    }
    av_log(None, AV_LOG_WARNING, "EOF timestamp not reliable\n");
    for input in inputs.iter().flatten() {
        let (status_in_pts, time_base) = {
            let l = input.borrow();
            (l.status_in_pts, l.time_base)
        };
        r = r.min(av_rescale_q(status_in_pts, time_base, link_time_base));
    }
    if r < i64::MAX {
        return r;
    }
    AV_NOPTS_VALUE
}

/// `request_frame_to_filter()` (avfilter.c).
fn request_frame_to_filter(link: &FilterLinkRef) -> i32 {
    let (request_frame, src_inputs0, status_in, time_base, src) = {
        let l = link.borrow();
        let src = l.src.as_ref().and_then(|s| s.upgrade());
        let srcpad_request_frame = src
            .as_ref()
            .and_then(|s| {
                let b = s.borrow();
                b.output_pads.get(l.srcpad).and_then(|p| p.request_frame)
            });
        let inputs0 = src
            .as_ref()
            .and_then(|s| s.borrow().inputs.first().and_then(|x| x.clone()));
        (srcpad_request_frame, inputs0, l.status_in, l.time_base, src)
    };
    link.borrow_mut().frame_blocked_in = 1;
    let mut ret: i32 = -1;
    if let Some(request_frame) = request_frame {
        ret = request_frame(link);
    } else if let Some(in0) = src_inputs0 {
        ret = ff_request_frame(&in0);
    }
    if ret < 0 {
        if ret != EAGAIN && ret != status_in {
            let pts = src
                .as_ref()
                .map(|s| guess_status_pts(s, ret, time_base))
                .unwrap_or(AV_NOPTS_VALUE);
            ff_avfilter_link_set_in_status(link, ret, pts);
        }
        if ret == AVERROR_EOF {
            ret = 0;
        }
    }
    ret
}

// ============================================================ enable expression

/// `set_enable_expr()` (avfilter.c).
fn set_enable_expr(filter: &FilterContextRef, expr: &str) -> i32 {
    let (filter_name, flags) = {
        let c = filter.borrow();
        (c.filter.name, c.filter.flags)
    };
    if flags & AVFILTER_FLAG_SUPPORT_TIMELINE == 0 {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "Timeline ('enable' option) not supported with filter '{}'\n",
                filter_name
            ),
        );
        return AVERROR_PATCHWELCOME;
    }

    let mut c = filter.borrow_mut();
    if c.var_values.is_none() {
        c.var_values = Some(vec![0.0; VAR_VARS_NB]);
    }
    match av_expr_parse(expr, &VAR_NAMES, &[], &[], &[], &[]) {
        Ok(e) => {
            c.enable = Some(e);
            c.enable_str = Some(expr.to_string());
            0
        }
        Err(ret) => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Error when evaluating the expression '{}' for enable\n",
                    expr
                ),
            );
            ret
        }
    }
}

// ============================================================ process_command

/// `avfilter_process_command()` (avfilter.c).
pub fn avfilter_process_command(
    filter: &FilterContextRef,
    cmd: &str,
    arg: &str,
    res: Option<&mut [u8]>,
    res_len: i32,
    flags: i32,
) -> i32 {
    if cmd == "ping" {
        let local_res = [0u8; 256];
        let mut owned: Vec<u8>;
        let (buf, is_local): (&mut [u8], bool) = match res {
            Some(r) => (r, false),
            None => {
                owned = local_res.to_vec();
                (owned.as_mut_slice(), true)
            }
        };
        let name = filter.borrow().filter.name;
        let inst = filter.borrow().name.clone().unwrap_or_default();
        let _ = rustmpeg_util::avstring::av_strlcatf(
            buf,
            format_args!("pong from:{} {}\n", name, inst),
        );
        if is_local {
            // C: av_log(filter, AV_LOG_INFO, "%s", res) — "%s" stops at the
            // first NUL; the Rust buffer is a fixed-size slice, so truncate.
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let s = String::from_utf8_lossy(&buf[..end]);
            av_log(None, AV_LOG_INFO, &s);
        }
        0
    } else if cmd == "enable" {
        set_enable_expr(filter, arg)
    } else if let Some(process_command) = filter.borrow().filter.process_command {
        process_command(filter, cmd, arg, res, res_len, flags)
    } else {
        ENOSYS
    }
}

/// `avfilter_filter_pad_count()` (avfilter.c).
#[must_use]
pub fn avfilter_filter_pad_count(filter: &AVFilter, is_output: i32) -> u32 {
    if is_output != 0 {
        filter.outputs.len() as u32
    } else {
        filter.inputs.len() as u32
    }
}

/// `default_execute()` (avfilter.c).
fn default_execute(
    ctx: &FilterContextRef,
    func: AvfilterActionFunc,
    arg: &mut (dyn Any + 'static),
    mut ret: Option<&mut [i32]>,
    nb_jobs: i32,
) -> i32 {
    for i in 0..nb_jobs {
        let r = func(ctx, arg, i, nb_jobs);
        if let Some(ret) = ret.as_mut() {
            ret[i as usize] = r;
        }
    }
    0
}

// ============================================================ ff_filter_alloc

/// `ff_filter_alloc()` (avfilter.c).
pub fn ff_filter_alloc(
    filter: Option<&AVFilter>,
    inst_name: Option<&str>,
) -> Option<FilterContextRef> {
    let filter = filter?;
    let mut ctx = AVFilterContext::default();
    ctx.av_class = Some(avfilter_get_class().clone());
    ctx.filter = filter.clone();
    ctx.name = inst_name.map(str::to_string);
    if filter.priv_size > 0 {
        let class = filter
            .priv_class
            .clone()
            .map(Arc::new)
            .unwrap_or_else(|| Arc::new(AVClass::new("")));
        ctx.priv_ = Some(Box::new(OptObject::with_size(class, filter.priv_size)));
    }
    let rc = Rc::new(RefCell::new(ctx));

    if let Some(preinit) = filter.preinit {
        if preinit(&rc) < 0 {
            return None;
        }
    }

    // av_opt_set_defaults(ret)
    {
        let mut c = rc.borrow_mut();
        c.thread_type = AVFILTER_THREAD_SLICE;
        c.enable_str = None;
        c.nb_threads = 0;
        c.extra_hw_frames = -1;
    }
    if filter.priv_class.is_some() {
        if let Some(priv_obj) = rc
            .borrow_mut()
            .priv_
            .as_mut()
            .and_then(|p| p.downcast_mut::<OptObject>())
        {
            av_opt_set_defaults(priv_obj);
        }
    }

    rc.borrow_mut().execute = Some(default_execute);

    let nb_inputs = filter.inputs.len();
    let nb_outputs = filter.outputs.len();
    {
        let mut c = rc.borrow_mut();
        c.nb_inputs = nb_inputs as u32;
        c.input_pads = filter.inputs.clone();
        c.inputs = vec![None; nb_inputs];
        c.nb_outputs = nb_outputs as u32;
        c.output_pads = filter.outputs.clone();
        c.outputs = vec![None; nb_outputs];
    }
    Some(rc)
}

// ============================================================ free_link / avfilter_free

/// `free_link()` (avfilter.c).
fn free_link(link: &FilterLinkRef) {
    let (src, srcpad, dst, dstpad) = {
        let l = link.borrow();
        (l.src.clone(), l.srcpad, l.dst.clone(), l.dstpad)
    };
    if let Some(src) = src.and_then(|s| s.upgrade()) {
        src.borrow_mut().outputs[srcpad] = None;
    }
    if let Some(dst) = dst.and_then(|d| d.upgrade()) {
        dst.borrow_mut().inputs[dstpad] = None;
    }
    {
        let mut l = link.borrow_mut();
        ff_formats_unref(&mut l.incfg.formats);
        ff_formats_unref(&mut l.outcfg.formats);
        ff_formats_unref(&mut l.incfg.color_spaces);
        ff_formats_unref(&mut l.outcfg.color_spaces);
        ff_formats_unref(&mut l.incfg.color_ranges);
        ff_formats_unref(&mut l.outcfg.color_ranges);
        ff_formats_unref(&mut l.incfg.alpha_modes);
        ff_formats_unref(&mut l.outcfg.alpha_modes);
        ff_formats_unref(&mut l.incfg.chroma_locations);
        ff_formats_unref(&mut l.outcfg.chroma_locations);
        ff_formats_unref(&mut l.incfg.samplerates);
        ff_formats_unref(&mut l.outcfg.samplerates);
        ff_channel_layouts_unref(&mut l.incfg.channel_layouts);
        ff_channel_layouts_unref(&mut l.outcfg.channel_layouts);
    }
    link_free(link);
}

/// `avfilter_free()` (avfilter.c).
pub fn avfilter_free(filter: FilterContextRef) {
    let graph = filter.borrow().graph.clone().and_then(|g| g.upgrade());
    if let Some(graph) = graph {
        ff_filter_graph_remove_filter(&graph, &filter);
    }

    if let Some(uninit) = filter.borrow().filter.uninit {
        uninit(&filter);
    }

    let inputs: Vec<Option<FilterLinkRef>> = filter.borrow().inputs.clone();
    for l in inputs.into_iter().flatten() {
        free_link(&l);
    }
    let outputs: Vec<Option<FilterLinkRef>> = filter.borrow().outputs.clone();
    for l in outputs.into_iter().flatten() {
        free_link(&l);
    }

    {
        let mut c = filter.borrow_mut();
        for p in &mut c.input_pads {
            if p.flags & AVFILTERPAD_FLAG_FREE_NAME != 0 {
                p.name = None;
            }
        }
        for p in &mut c.output_pads {
            if p.flags & AVFILTERPAD_FLAG_FREE_NAME != 0 {
                p.name = None;
            }
        }
        if c.filter.priv_class.is_some() {
            if let Some(priv_obj) = c
                .priv_
                .as_mut()
                .and_then(|p| p.downcast_mut::<OptObject>())
            {
                rustmpeg_util::opt::av_opt_free(priv_obj);
            }
        }
        av_buffer_unref(&mut c.hw_device_ctx);
        c.name = None;
        c.enable = None;
        c.var_values = None;
    }
    while filter.borrow().command_queue.is_some() {
        command_queue_pop(&filter);
    }
}

/// `command_queue_pop()` (avfilter.c).
fn command_queue_pop(filter: &FilterContextRef) {
    let mut c = filter.borrow_mut();
    let Some(mut cmd) = c.command_queue.take() else {
        return;
    };
    c.command_queue = cmd.next.take();
    // cmd (and its command/arg strings) is dropped here.
}

// ============================================================ threads / options

/// `ff_filter_get_nb_threads()` (avfilter.c).
pub fn ff_filter_get_nb_threads(ctx: &FilterContextRef) -> i32 {
    let (nb_threads, graph_nb_threads) = {
        let c = ctx.borrow();
        let g = c.graph.as_ref().and_then(|g| g.upgrade());
        (c.nb_threads, g.map(|g| g.borrow().nb_threads).unwrap_or(0))
    };
    if nb_threads > 0 {
        nb_threads.min(graph_nb_threads)
    } else {
        graph_nb_threads
    }
}

/// `ff_filter_opt_parse()` (avfilter.c).
pub fn ff_filter_opt_parse(
    _logctx: Option<&FilterContextRef>,
    priv_class: Option<&AVClass>,
    options: &mut Option<AVDictionary>,
    args: &str,
) -> i32 {
    let args = args;
    let mut pos = 0usize;
    let mut opt_idx = 0usize;
    let mut offset: isize = -1;
    let mut priv_class_opt = priv_class;

    while pos < args.len() {
        let mut shorthand: Option<String> = None;
        let mut additional_flags = 0;

        if let Some(pc) = priv_class_opt {
            while opt_idx < pc.option.len() {
                let o = &pc.option[opt_idx];
                opt_idx += 1;
                if o.type_ == AVOptionType::CONST || o.offset as isize == offset {
                    continue;
                }
                offset = o.offset as isize;
                shorthand = Some(o.name.clone());
                break;
            }
        }

        let mut parsed_key: Option<String> = None;
        let mut value = String::new();
        let flags = if shorthand.is_some() {
            AV_OPT_FLAG_IMPLICIT_KEY
        } else {
            0
        };
        let ret = rustmpeg_util::opt::av_opt_get_key_value(
            args,
            &mut pos,
            "=",
            ":",
            flags,
            &mut parsed_key,
            &mut value,
        );
        if ret < 0 {
            if ret == averror(EINVAL) {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("No option name near '{}'\n", &args[pos..]),
                );
            } else {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!("Unable to parse '{}': {}\n", &args[pos..], rustmpeg_util::error::av_err2str(ret)),
                );
            }
            return ret;
        }
        if pos < args.len() {
            pos += 1;
        }

        let key: Option<String>;
        if let Some(k) = parsed_key {
            key = Some(k);
            additional_flags = AV_DICT_DONT_STRDUP_KEY;
            priv_class_opt = None; // reject all remaining shorthand
        } else {
            key = shorthand;
        }

        if let Some(key) = key {
            av_log(
                None,
                AV_LOG_DEBUG,
                &format!("Setting '{}' to value '{}'\n", key, value),
            );
            av_dict_set(
                options,
                Some(&key),
                Some(&value),
                additional_flags | AV_DICT_DONT_STRDUP_VAL | AV_DICT_MULTIKEY,
            );
        }
    }
    0
}

/// `ff_filter_process_command()` (avfilter.c).
pub fn ff_filter_process_command(
    ctx: &FilterContextRef,
    cmd: &str,
    arg: &str,
    _res: Option<&mut [u8]>,
    _res_len: i32,
    _flags: i32,
) -> i32 {
    if ctx.borrow().filter.priv_class.is_none() {
        return 0;
    }
    let found = {
        let c = ctx.borrow();
        c.priv_
            .as_ref()
            .and_then(|p| p.downcast_ref::<OptObject>())
            .is_some_and(|po| {
                av_opt_find2(
                    po,
                    cmd,
                    None,
                    AV_OPT_FLAG_RUNTIME_PARAM | AV_OPT_FLAG_FILTERING_PARAM,
                    AV_OPT_SEARCH_CHILDREN,
                )
                .is_some()
            })
    };
    if !found {
        return ENOSYS;
    }
    let ret = {
        let mut c = ctx.borrow_mut();
        c.priv_
            .as_mut()
            .and_then(|p| p.downcast_mut::<OptObject>())
            .map(|po| av_opt_set(po, cmd, Some(arg), 0))
            .unwrap_or(ENOSYS)
    };
    ret
}

// ============================================================ init

/// Apply one option from the init dictionary to the context (generic
/// options first, then the private `OptObject`).
fn apply_one_option(
    ctx: &FilterContextRef,
    key: &str,
    value: Option<&str>,
) -> i32 {
    match key {
        "thread_type" | "threads" | "extra_hw_frames" | "enable" => {
            let mut obj = OptObject::with_size(
                Arc::new(avfilter_class()),
                avfilter_class().required_size(),
            );
            av_opt_set_defaults(&mut obj);
            let ret = av_opt_set(&mut obj, key, value, 0);
            if ret < 0 {
                return ret;
            }
            let mut c = ctx.borrow_mut();
            match key {
                "thread_type" => {
                    c.thread_type = av_opt_get_int(&obj, "thread_type", 0).unwrap_or(0) as i32
                }
                "threads" => {
                    c.nb_threads = av_opt_get_int(&obj, "threads", 0).unwrap_or(0) as i32
                }
                "extra_hw_frames" => {
                    c.extra_hw_frames = av_opt_get_int(&obj, "extra_hw_frames", 0).unwrap_or(-1)
                        as i32
                }
                "enable" => {
                    let mut s = None;
                    let _ = av_opt_get(&obj, "enable", 0, &mut s);
                    c.enable_str = s;
                }
                _ => unreachable!(),
            }
            0
        }
        _ => {
            let mut c = ctx.borrow_mut();
            if let Some(priv_obj) = c
                .priv_
                .as_mut()
                .and_then(|p| p.downcast_mut::<OptObject>())
            {
                av_opt_set(priv_obj, key, value, 0)
            } else {
                AVERROR_OPTION_NOT_FOUND
            }
        }
    }
}

/// `avfilter_init_dict()` (avfilter.c).
pub fn avfilter_init_dict(
    ctx: &FilterContextRef,
    options: &mut Option<AVDictionary>,
) -> i32 {
    if ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED != 0 {
        av_log(None, AV_LOG_ERROR, "Filter already initialized\n");
        return averror(EINVAL);
    }

    // av_opt_set_dict2(ctx, options, AV_OPT_SEARCH_CHILDREN)
    if let Some(dict) = options.as_ref() {
        let entries: Vec<(String, Option<String>)> = dict
            .entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone()))
            .collect();
        let mut tmp: Option<AVDictionary> = None;
        for (key, value) in entries {
            let ret = apply_one_option(ctx, &key, value.as_deref());
            if ret == AVERROR_OPTION_NOT_FOUND {
                av_dict_set(&mut tmp, Some(&key), value.as_deref(), AV_DICT_MULTIKEY);
            } else if ret < 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    "Error applying generic filter options.\n",
                );
                return ret;
            }
        }
        *options = tmp;
    }

    // Threading setup.
    let (slice_flag, thread_type, graph_thread_type, thread_execute) = {
        let c = ctx.borrow();
        let g = c.graph.as_ref().and_then(|g| g.upgrade());
        (
            c.filter.flags & AVFILTER_FLAG_SLICE_THREADS != 0,
            c.thread_type,
            g.as_ref().map(|g| g.borrow().thread_type).unwrap_or(0),
            g.as_ref().and_then(|g| g.borrow().thread_execute),
        )
    };
    {
        let mut c = ctx.borrow_mut();
        if slice_flag
            && thread_type & graph_thread_type & AVFILTER_THREAD_SLICE != 0
            && thread_execute.is_some()
        {
            c.thread_type = AVFILTER_THREAD_SLICE;
            c.execute = thread_execute;
        } else {
            c.thread_type = 0;
        }
    }

    if let Some(init) = ctx.borrow().filter.init {
        let ret = init(ctx);
        if ret < 0 {
            return ret;
        }
    }

    let enable_str = ctx.borrow().enable_str.clone();
    if let Some(enable_str) = enable_str {
        let ret = set_enable_expr(ctx, &enable_str);
        if ret < 0 {
            return ret;
        }
    }

    ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;
    0
}

/// `avfilter_init_str()` (avfilter.c).
pub fn avfilter_init_str(filter: &FilterContextRef, args: Option<&str>) -> i32 {
    let mut options: Option<AVDictionary> = None;

    if let Some(args) = args {
        if !args.is_empty() {
            let priv_class = filter.borrow().filter.priv_class.clone();
            let ret = ff_filter_opt_parse(Some(filter), priv_class.as_ref(), &mut options, args);
            if ret < 0 {
                av_dict_free(&mut options);
                return ret;
            }
        }
    }

    let mut ret = avfilter_init_dict(filter, &mut options);
    if ret < 0 {
        av_dict_free(&mut options);
        return ret;
    }

    if let Some(dict) = options.as_ref() {
        if let Some(e) = av_dict_iterate(Some(dict), None) {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!("No such option: {}.\n", e.key),
            );
            ret = AVERROR_OPTION_NOT_FOUND;
        }
    }
    av_dict_free(&mut options);
    ret
}

// ============================================================ pad accessors

/// `avfilter_pad_get_name()` (avfilter.c).
#[must_use]
pub fn avfilter_pad_get_name(pads: &[AVFilterPad], pad_idx: i32) -> Option<&str> {
    pads.get(pad_idx as usize).and_then(|p| p.name.as_deref())
}

/// `avfilter_pad_get_type()` (avfilter.c).
#[must_use]
pub fn avfilter_pad_get_type(pads: &[AVFilterPad], pad_idx: i32) -> Option<i32> {
    pads.get(pad_idx as usize).map(|p| p.type_)
}

/// `avfilter_link_get_hw_frames_ctx()` (avfilter.c).
#[must_use]
pub fn avfilter_link_get_hw_frames_ctx(link: &FilterLinkRef) -> Option<AVBufferRef> {
    let hw = link.borrow().hw_frames_ctx.clone();
    hw.as_ref().and_then(av_buffer_ref)
}

// ============================================================ frame flow

/// `default_filter_frame()` (avfilter.c).
fn default_filter_frame(link: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    let out = link
        .borrow()
        .dst
        .as_ref()
        .and_then(|d| d.upgrade())
        .and_then(|d| d.borrow().outputs.first().and_then(|o| o.clone()));
    let Some(out) = out else {
        return averror(EINVAL);
    };
    let Some(frame) = frame.take() else {
        return 0;
    };
    ff_filter_frame(&out, frame)
}

/// `evaluate_timeline_at_frame()` (avfilter.c).
///
/// Returns `>0` if the filter is enabled for this frame.
fn evaluate_timeline_at_frame(link: &FilterLinkRef, frame: &AVFrame) -> i32 {
    let (frame_count_out, time_base, w, h, dst) = {
        let l = link.borrow();
        (
            l.frame_count_out,
            l.time_base,
            l.w,
            l.h,
            l.dst.as_ref().and_then(|d| d.upgrade()),
        )
    };
    let Some(dst) = dst else {
        return 1;
    };
    if dst.borrow().enable_str.is_none() {
        return 1;
    }
    let mut d_guard = dst.borrow_mut();
    let d: &mut AVFilterContext = &mut *d_guard;
    let vv = d.var_values.get_or_insert_with(|| vec![0.0; VAR_VARS_NB]);
    vv[VAR_N] = frame_count_out as f64;
    vv[VAR_T] = if frame.pts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        frame.pts as f64 * av_q2d(time_base)
    };
    vv[VAR_W] = w as f64;
    vv[VAR_H] = h as f64;
    let Some(enable) = d.enable.as_mut() else {
        return 1;
    };
    let val = av_expr_eval(enable, vv, &mut ());
    i32::from(val.abs() >= 0.5)
}

/// `filter_frame_framed()` (avfilter.c).
fn filter_frame_framed(link: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    let (dst, filter_frame_fn, needs_writable, timeline_generic) = {
        let l = link.borrow();
        let dst = l.dst.as_ref().and_then(|d| d.upgrade());
        let Some(dst) = dst else {
            return averror(EINVAL);
        };
        let (filter_frame_fn, needs_writable, timeline_generic) = {
            let b = dst.borrow();
            let pad = b.input_pads.get(l.dstpad);
            (
                pad.and_then(|p| p.filter_frame),
                pad.is_some_and(|p| p.flags & AVFILTERPAD_FLAG_NEEDS_WRITABLE != 0),
                b.filter.flags & AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC != 0,
            )
        };
        (dst, filter_frame_fn, needs_writable, timeline_generic)
    };

    let mut filter_frame = filter_frame_fn.unwrap_or(default_filter_frame);

    if needs_writable {
        let ret = ff_inlink_make_frame_writable(link, frame);
        if ret < 0 {
            *frame = None;
            return ret;
        }
    }

    let frame_ref = frame.as_ref().expect("frame present");
    ff_inlink_process_commands(link, frame_ref);
    let disabled = evaluate_timeline_at_frame(link, frame_ref) == 0;
    dst.borrow_mut().is_disabled = i32::from(disabled);

    if disabled && timeline_generic {
        filter_frame = default_filter_frame;
    }
    let ret = filter_frame(link, frame);
    link.borrow_mut().frame_count_out += 1;
    ret
}

/// `ff_filter_frame()` (avfilter.c).
pub fn ff_filter_frame(link: &FilterLinkRef, mut frame: AVFrame) -> i32 {
    let (type_, dst, dynamic_flags, format, alpha_mode) = {
        let l = link.borrow();
        let dst = l.dst.as_ref().and_then(|d| d.upgrade());
        let dynamic_flags = dst
            .as_ref()
            .map(|d| d.borrow().filter.flags_internal)
            .unwrap_or(0);
        (l.type_, dst, dynamic_flags, l.format, l.alpha_mode)
    };

    if type_ == AVMEDIA_TYPE_VIDEO {
        let ret = ff_inlink_check_frame_params(link, &frame, dynamic_flags);
        if ret < 0 {
            drop(frame);
            return ret;
        }
        if dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT == 0 {
            if let Some(desc) = av_pix_fmt_desc_get(format) {
                if desc.flags & AV_PIX_FMT_FLAG_ALPHA as u64 != 0 {
                    debug_assert_eq!(frame.alpha_mode, alpha_mode);
                }
            }
        }
    } else {
        let (link_format, link_ch_layout, link_sample_rate, link_time_base) = {
            let l = link.borrow();
            (l.format, l.ch_layout.clone(), l.sample_rate, l.time_base)
        };
        if frame.format != link_format {
            av_log(None, AV_LOG_ERROR, "Format change is not supported\n");
            drop(frame);
            return AVERROR_PATCHWELCOME;
        }
        if link_ch_layout.compare(&frame.ch_layout) != 0 {
            av_log(None, AV_LOG_ERROR, "Channel layout change is not supported\n");
            drop(frame);
            return AVERROR_PATCHWELCOME;
        }
        if frame.sample_rate != link_sample_rate {
            av_log(None, AV_LOG_ERROR, "Sample rate change is not supported\n");
            drop(frame);
            return AVERROR_PATCHWELCOME;
        }
        frame.duration = av_rescale_q(
            frame.nb_samples as i64,
            AVRational::new(1, frame.sample_rate),
            link_time_base,
        );
    }

    {
        let mut l = link.borrow_mut();
        l.frame_blocked_in = 0;
        l.frame_wanted_out = 0;
        l.frame_count_in += 1;
        l.sample_count_in += frame.nb_samples as i64;
    }
    let dst = dst.expect("link has a destination");
    filter_unblock(&dst);
    let ret = {
        let mut l = link.borrow_mut();
        ff_framequeue_add(&mut l.fifo, frame)
    };
    if ret < 0 {
        // C logs "Exhausted frame queue capacity" when ENOMEM && queued >= max_queued.
        return ret;
    }
    ff_filter_set_ready(&dst, 300);
    0
}

/// `samples_ready()` (avfilter.c).
fn samples_ready(link: &FilterLinkRef, min: u32) -> bool {
    let l = link.borrow();
    !l.fifo.queue.is_empty()
        && (ff_framequeue_queued_samples(&l.fifo) >= min as u64 || l.status_in != 0)
}

/// `take_samples()` (avfilter.c).
fn take_samples(link: &FilterLinkRef, min: u32, max: u32, rframe: &mut Option<AVFrame>) -> i32 {
    // av_assert1(samples_ready(li, l->min_samples));
    let frame0: AVFrame = {
        let l = link.borrow();
        l.fifo.queue.front().cloned().expect("samples ready")
    };
    let samples_skipped = link.borrow().fifo.samples_skipped;
    if samples_skipped == 0
        && frame0.nb_samples >= min as i32
        && frame0.nb_samples <= max as i32
    {
        *rframe = {
            let mut l = link.borrow_mut();
            ff_framequeue_take(&mut l.fifo)
        };
        return 0;
    }

    let mut nb_frames: u32 = 0;
    let mut nb_samples: u32 = 0;
    loop {
        let frame_nb = {
            let l = link.borrow();
            l.fifo
                .queue
                .get(nb_frames as usize)
                .map(|f| f.nb_samples)
                .unwrap_or(0)
        };
        if nb_samples.wrapping_add(frame_nb as u32) > max {
            if nb_samples < min {
                nb_samples = max;
            }
            break;
        }
        nb_samples = nb_samples.wrapping_add(frame_nb as u32);
        nb_frames += 1;
        let queued = link.borrow().fifo.queue.len();
        if nb_frames as usize == queued {
            break;
        }
    }

    let Some(mut buf) = ff_get_audio_buffer(link, nb_samples as i32) else {
        return averror(ENOMEM);
    };
    let ret = av_frame_copy_props(&mut buf, &frame0);
    if ret < 0 {
        return ret;
    }

    let (channels, format) = {
        let l = link.borrow();
        (l.ch_layout.nb_channels, l.format)
    };
    let mut p: u32 = 0;
    for _ in 0..nb_frames {
        let frame = {
            let mut l = link.borrow_mut();
            ff_framequeue_take(&mut l.fifo)
        };
        let Some(frame) = frame else {
            break;
        };
        av_samples_copy(
            &mut buf,
            &frame,
            p as i32,
            0,
            frame.nb_samples,
            channels,
            format,
        );
        p = p.wrapping_add(frame.nb_samples as u32);
    }
    if p < nb_samples {
        let n = nb_samples - p;
        let frame = {
            let l = link.borrow();
            l.fifo.queue.front().cloned()
        };
        if let Some(frame) = frame {
            av_samples_copy(
                &mut buf,
                &frame,
                p as i32,
                0,
                n as i32,
                channels,
                format,
            );
        }
        let time_base = link.borrow().time_base;
        {
            let mut l = link.borrow_mut();
            ff_framequeue_skip_samples(&mut l.fifo, n as usize, time_base);
        }
    }

    *rframe = Some(buf);
    0
}

/// `filter_frame_to_filter()` (avfilter.c).
fn filter_frame_to_filter(link: &FilterLinkRef) -> i32 {
    let (min_samples, max_samples, dst) = {
        let l = link.borrow();
        (
            l.min_samples,
            l.max_samples,
            l.dst.as_ref().and_then(|d| d.upgrade()),
        )
    };
    let Some(dst) = dst else {
        return averror(EINVAL);
    };
    let mut frame: Option<AVFrame> = None;
    let ret = if min_samples != 0 {
        ff_inlink_consume_samples(
            link,
            min_samples as u32,
            max_samples as u32,
            &mut frame,
        )
    } else {
        ff_inlink_consume_frame(link, &mut frame)
    };
    // av_assert1(ret);
    if ret < 0 {
        return ret;
    }
    filter_unblock(&dst);
    link.borrow_mut().frame_count_out -= 1;
    let ret = filter_frame_framed(link, &mut frame);
    let status_out = link.borrow().status_out;
    if ret < 0 && ret != status_out {
        link_set_out_status(link, ret, AV_NOPTS_VALUE);
    } else {
        ff_filter_set_ready(&dst, 300);
    }
    ret
}

/// `forward_status_change()` (avfilter.c).
fn forward_status_change(filter: &FilterContextRef, li_in: &FilterLinkRef) -> i32 {
    // av_assert0(!li_in->status_out);
    let nb_outputs = filter.borrow().nb_outputs;
    if nb_outputs == 0 {
        return 0;
    }
    let (status_in, status_in_pts) = {
        let l = li_in.borrow();
        (l.status_in, l.status_in_pts)
    };
    let mut out: u32 = 0;
    let mut progress: u32 = 0;
    while li_in.borrow().status_out == 0 {
        let out_link = filter
            .borrow()
            .outputs
            .get(out as usize)
            .and_then(|o| o.clone());
        let Some(out_link) = out_link else {
            break;
        };
        if out_link.borrow().status_in == 0 {
            progress += 1;
            let ret = request_frame_to_filter(&out_link);
            if ret < 0 {
                return ret;
            }
        }
        out += 1;
        if out == nb_outputs {
            if progress == 0 {
                link_set_out_status(li_in, status_in, status_in_pts);
                return 0;
            }
            progress = 0;
            out = 0;
        }
    }
    ff_filter_set_ready(filter, 200);
    0
}

/// `filter_activate_default()` (avfilter.c).
fn filter_activate_default(filter: &FilterContextRef) -> i32 {
    let nb_outputs = filter.borrow().nb_outputs;
    let mut nb_eofs: u32 = 0;
    for i in 0..nb_outputs as usize {
        if let Some(l) = filter.borrow().outputs.get(i).and_then(|o| o.clone()) {
            if ff_outlink_get_status(&l) == AVERROR_EOF {
                nb_eofs += 1;
            }
        }
    }
    if nb_outputs != 0 && nb_eofs == nb_outputs {
        let nb_inputs = filter.borrow().nb_inputs;
        for j in 0..nb_inputs as usize {
            if let Some(l) = filter.borrow().inputs.get(j).and_then(|o| o.clone()) {
                ff_inlink_set_status(&l, AVERROR_EOF);
            }
        }
        return 0;
    }

    let inputs: Vec<Option<FilterLinkRef>> = filter.borrow().inputs.clone();
    for l in inputs.iter().flatten() {
        let min_samples = l.borrow().min_samples;
        if samples_ready(l, min_samples as u32) {
            return filter_frame_to_filter(l);
        }
    }
    for l in inputs.iter().flatten() {
        let (status_in, status_out, queued) = {
            let b = l.borrow();
            (b.status_in, b.status_out, b.fifo.queue.len())
        };
        if status_in != 0 && status_out == 0 {
            debug_assert_eq!(queued, 0);
            return forward_status_change(filter, l);
        }
    }

    let outputs: Vec<Option<FilterLinkRef>> = filter.borrow().outputs.clone();
    for l in outputs.iter().flatten() {
        let (wanted, blocked) = {
            let b = l.borrow();
            (b.frame_wanted_out, b.frame_blocked_in)
        };
        if wanted != 0 && blocked == 0 {
            return request_frame_to_filter(l);
        }
    }
    for l in outputs.iter().flatten() {
        if l.borrow().frame_wanted_out != 0 {
            return request_frame_to_filter(l);
        }
    }

    if nb_outputs == 0 {
        let in0 = filter.borrow().inputs.first().and_then(|o| o.clone());
        let status_out = in0
            .as_ref()
            .map(|l| l.borrow().status_out)
            .unwrap_or(0);
        if status_out == 0 {
            if let Some(in0) = in0 {
                ff_inlink_request_frame(&in0);
            }
            return 0;
        }
    }
    FFERROR_NOT_READY
}

/// `ff_filter_activate()` (avfilter.c).
pub fn ff_filter_activate(filter: &FilterContextRef) -> i32 {
    let activate = filter.borrow().filter.activate;
    filter.borrow_mut().ready = 0;
    let ret = match activate {
        Some(f) => f(filter),
        None => filter_activate_default(filter),
    };
    if ret == FFERROR_NOT_READY {
        0
    } else {
        ret
    }
}

// ============================================================ inlink API

/// `ff_inlink_acknowledge_status()` (avfilter.c).
pub fn ff_inlink_acknowledge_status(
    link: &FilterLinkRef,
    rstatus: &mut i32,
    rpts: &mut i64,
) -> i32 {
    let mut l = link.borrow_mut();
    *rpts = l.current_pts;
    if !l.fifo.queue.is_empty() {
        *rstatus = 0;
        return 0;
    }
    if l.status_out != 0 {
        *rstatus = l.status_out;
        return l.status_out;
    }
    if l.status_in == 0 {
        *rstatus = 0;
        return 0;
    }
    l.status_out = l.status_in;
    *rstatus = l.status_out;
    let status_in_pts = l.status_in_pts;
    update_link_current_pts(&mut l, status_in_pts);
    *rpts = l.current_pts;
    1
}

/// `ff_inlink_queued_frames()` (avfilter.c).
#[must_use]
pub fn ff_inlink_queued_frames(link: &FilterLinkRef) -> usize {
    link.borrow().fifo.queue.len()
}

/// `ff_inlink_check_available_frame()` (avfilter.c).
pub fn ff_inlink_check_available_frame(link: &FilterLinkRef) -> i32 {
    i32::from(!link.borrow().fifo.queue.is_empty())
}

/// `ff_inlink_queued_samples()` (avfilter.c).
pub fn ff_inlink_queued_samples(link: &FilterLinkRef) -> i32 {
    let s = {
        let l = link.borrow();
        ff_framequeue_queued_samples(&l.fifo)
    };
    s as i32
}

/// `ff_inlink_check_available_samples()` (avfilter.c).
pub fn ff_inlink_check_available_samples(link: &FilterLinkRef, min: u32) -> i32 {
    let (samples, status_in) = {
        let l = link.borrow();
        (ff_framequeue_queued_samples(&l.fifo), l.status_in)
    };
    i32::from(samples >= min as u64 || (status_in != 0 && samples != 0))
}

/// `consume_update()` (avfilter.c).
fn consume_update(link: &FilterLinkRef, frame: &AVFrame) {
    {
        let mut l = link.borrow_mut();
        update_link_current_pts(&mut l, frame.pts);
    }
    ff_inlink_process_commands(link, frame);
    let dst = link.borrow().dst.as_ref().and_then(|d| d.upgrade());
    if let Some(dst) = dst {
        let first = dst.borrow().inputs.first().and_then(|x| x.clone());
        if let Some(first) = first {
            if Rc::ptr_eq(&first, link) {
                let disabled = i32::from(evaluate_timeline_at_frame(link, frame) == 0);
                dst.borrow_mut().is_disabled = disabled;
            }
        }
    }
    {
        let mut l = link.borrow_mut();
        l.frame_count_out += 1;
        l.sample_count_out += frame.nb_samples as i64;
    }
}

/// `ff_inlink_consume_frame()` (avfilter.c).
pub fn ff_inlink_consume_frame(link: &FilterLinkRef, rframe: &mut Option<AVFrame>) -> i32 {
    *rframe = None;
    if ff_inlink_check_available_frame(link) == 0 {
        return 0;
    }
    let samples_skipped = link.borrow().fifo.samples_skipped;
    if samples_skipped != 0 {
        let nb = {
            let l = link.borrow();
            l.fifo.queue.front().map(|f| f.nb_samples).unwrap_or(0)
        };
        return ff_inlink_consume_samples(link, nb as u32, nb as u32, rframe);
    }
    let frame = {
        let mut l = link.borrow_mut();
        ff_framequeue_take(&mut l.fifo)
    };
    if let Some(f) = &frame {
        consume_update(link, f);
    }
    *rframe = frame;
    1
}

/// `ff_inlink_consume_samples()` (avfilter.c).
pub fn ff_inlink_consume_samples(
    link: &FilterLinkRef,
    min: u32,
    max: u32,
    rframe: &mut Option<AVFrame>,
) -> i32 {
    debug_assert!(min != 0);
    *rframe = None;
    if ff_inlink_check_available_samples(link, min) == 0 {
        return 0;
    }
    let mut min = min;
    let status_in = link.borrow().status_in;
    if status_in != 0 {
        let queued = {
            let l = link.borrow();
            ff_framequeue_queued_samples(&l.fifo)
        };
        min = (min as u64).min(queued) as u32;
    }
    let mut frame: Option<AVFrame> = None;
    let ret = take_samples(link, min, max, &mut frame);
    if ret < 0 {
        return ret;
    }
    if let Some(f) = &frame {
        consume_update(link, f);
    }
    *rframe = frame;
    1
}

/// `ff_inlink_peek_frame()` (avfilter.c).
///
/// Upstream returns a borrowed pointer; this returns a refcount clone.
#[must_use]
pub fn ff_inlink_peek_frame(link: &FilterLinkRef, idx: usize) -> Option<AVFrame> {
    link.borrow().fifo.queue.get(idx).cloned()
}

/// `ff_inlink_check_frame_params()` (avfilter.c).
pub fn ff_inlink_check_frame_params(
    link: &FilterLinkRef,
    frame: &AVFrame,
    dynamic_flags: i32,
) -> i32 {
    let (cfg_format, cfg_w, cfg_h) = {
        let l = link.borrow();
        (l.cfg_format, l.cfg_w, l.cfg_h)
    };
    if (frame.format == cfg_format
        || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT != 0)
        && (frame.width == cfg_w && frame.height == cfg_h
            || dynamic_flags & FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE != 0)
    {
        return 0;
    }
    av_log(
        None,
        AV_LOG_ERROR,
        "Frame size or format changed without filter graph reinitialization\n",
    );
    averror(EINVAL)
}

/// `ff_inlink_make_frame_writable()` (avfilter.c).
pub fn ff_inlink_make_frame_writable(
    link: &FilterLinkRef,
    rframe: &mut Option<AVFrame>,
) -> i32 {
    let frame = rframe.as_ref().expect("frame present");
    if av_frame_is_writable(frame) != 0 {
        return 0;
    }
    av_log(None, AV_LOG_DEBUG, "Copying data in avfilter.\n");

    let type_ = link.borrow().type_;
    let out: Option<AVFrame> = match type_ {
        AVMEDIA_TYPE_VIDEO => {
            let format = link.borrow().format;
            if frame.format != format {
                let mut f = rframe.take().expect("frame present");
                let ret = av_frame_make_writable(&mut f);
                *rframe = Some(f);
                return ret;
            }
            let (w, h) = {
                let f = rframe.as_ref().expect("frame present");
                (f.width, f.height)
            };
            ff_get_video_buffer(link, w, h)
        }
        AVMEDIA_TYPE_AUDIO => {
            let nb = rframe.as_ref().expect("frame present").nb_samples;
            ff_get_audio_buffer(link, nb)
        }
        _ => return averror(EINVAL),
    };
    let Some(mut out) = out else {
        return averror(ENOMEM);
    };

    let ret = av_frame_copy_props(&mut out, frame);
    if ret < 0 {
        return ret;
    }
    let ret = av_frame_copy(&mut out, frame);
    if ret < 0 {
        return ret;
    }
    *rframe = Some(out);
    0
}

/// `ff_inlink_process_commands()` (avfilter.c).
pub fn ff_inlink_process_commands(link: &FilterLinkRef, frame: &AVFrame) -> i32 {
    let dst = link.borrow().dst.as_ref().and_then(|d| d.upgrade());
    let Some(dst) = dst else {
        return 0;
    };
    let time_base = link.borrow().time_base;
    loop {
        let (cmd_time, command, arg, flags) = {
            let d = dst.borrow();
            match &d.command_queue {
                Some(c) => (Some(c.time), c.command.clone(), c.arg.clone(), c.flags),
                None => (None, String::new(), String::new(), 0),
            }
        };
        let Some(t) = cmd_time else {
            break;
        };
        if !(t <= frame.pts as f64 * av_q2d(time_base)) {
            break;
        }
        av_log(
            None,
            AV_LOG_DEBUG,
            &format!(
                "Processing command time:{} command:{} arg:{}\n",
                t, command, arg
            ),
        );
        avfilter_process_command(&dst, &command, &arg, None, 0, flags);
        command_queue_pop(&dst);
    }
    0
}

/// `ff_inlink_request_frame()` (avfilter.c).
pub fn ff_inlink_request_frame(link: &FilterLinkRef) {
    let (status_in, status_out) = {
        let l = link.borrow();
        (l.status_in, l.status_out)
    };
    debug_assert_eq!(status_in, 0);
    debug_assert_eq!(status_out, 0);
    link.borrow_mut().frame_wanted_out = 1;
    let src = link.borrow().src.as_ref().and_then(|s| s.upgrade());
    if let Some(src) = src {
        ff_filter_set_ready(&src, 100);
    }
}

/// `ff_inlink_set_status()` (avfilter.c).
pub fn ff_inlink_set_status(link: &FilterLinkRef, status: i32) {
    {
        let mut l = link.borrow_mut();
        if l.status_out != 0 {
            return;
        }
        l.frame_wanted_out = 0;
        l.frame_blocked_in = 0;
    }
    link_set_out_status(link, status, AV_NOPTS_VALUE);
    while let Some(_) = {
        let mut l = link.borrow_mut();
        ff_framequeue_take(&mut l.fifo)
    } {
        // av_frame_free(&frame) — the taken frame is dropped here.
    }
    {
        let mut l = link.borrow_mut();
        if l.status_in == 0 {
            l.status_in = status;
        }
    }
}

/// `ff_outlink_get_status()` (avfilter.c).
#[must_use]
pub fn ff_outlink_get_status(link: &FilterLinkRef) -> i32 {
    link.borrow().status_in
}

/// `ff_inoutlink_check_flow()` (avfilter.c).
pub fn ff_inoutlink_check_flow(inlink: &FilterLinkRef, outlink: &FilterLinkRef) -> i32 {
    let wanted = ff_outlink_frame_wanted(outlink);
    let available = ff_inlink_check_available_frame(inlink);
    let status_out = inlink.borrow().status_out;
    i32::from(wanted != 0 || available != 0 || status_out != 0)
}

// ============================================================ misc

/// `ff_filter_init_hw_frames()` (avfilter.c).
///
/// Hardware frames are not modeled; upstream asserts `hw_frames_ctx` is set
/// and adjusts `AVHWFramesContext.initial_pool_size`.
pub fn ff_filter_init_hw_frames(
    _avctx: &FilterContextRef,
    link: &FilterLinkRef,
    _default_pool_size: i32,
) -> i32 {
    let _ = link.borrow().hw_frames_ctx.is_some();
    0
}

/// `ff_outlink_frame_wanted()` (avfilter.c).
#[must_use]
pub fn ff_outlink_frame_wanted(link: &FilterLinkRef) -> i32 {
    link.borrow().frame_wanted_out
}

/// `ff_filter_execute()` (avfilter.c).
pub fn ff_filter_execute(
    ctx: &FilterContextRef,
    func: AvfilterActionFunc,
    arg: &mut (dyn Any + 'static),
    ret: Option<&mut [i32]>,
    nb_jobs: i32,
) -> i32 {
    let execute = ctx.borrow().execute.expect("filter execute not set");
    execute(ctx, func, arg, ret, nb_jobs)
}

// == END OF CHUNK 4 ==
