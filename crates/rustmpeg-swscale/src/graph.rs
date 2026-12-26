//! Port of `libswscale/graph.c` (FFmpeg release/9.1), default build
//! (`CONFIG_UNSTABLE == 0`).
//!
//! This file implements the `SwsGraph` / `SwsPass` filter-graph machinery:
//! pass allocation and linking (`ff_sws_graph_add_pass`,
//! `ff_sws_pass_link_output`, `ff_sws_graph_rollback`), graph
//! construction/initialization (`ff_sws_graph_init`, `init_passes`,
//! `generate_3dlut`, `add_convert_pass`, `add_legacy_sws_pass`,
//! `init_legacy_subpass`), metadata updates (`ff_sws_graph_update_metadata`,
//! `ff_sws_graph_reinit`) and dispatch (`ff_sws_graph_run`, `get_field`).
//!
//! Safe-Rust adaptations (the crate is `#![forbid(unsafe_code)]`):
//! * Passes are stored in `SwsGraph.passes: Vec<SwsPass>` and reference their
//!   input by index (`SwsPass.input: Option<usize>`) instead of a raw
//!   `SwsPass *`. Output buffers are shared through
//!   `Rc<RefCell<SwsPassBuffer>>` (the upstream `av_refstruct`).
//! * The pass function pointers (`SwsPassFunc`) are an enum (`PassKind`)
//!   dispatched by `run_pass`; the setup callback is a bool
//!   (`SwsPass.setup_legacy`).
//! * The graph runs single-threaded: `ff_sws_graph_init` always sets
//!   `num_threads = 1` and no slice thread is created (upstream falls back to
//!   the same path when `ctx->threads == 1` or slicethread creation returns
//!   `AVERROR(ENOSYS)`).
//! * The legacy backend is wired to the crate's existing `Sws` conversion
//!   engine (`sws.rs`) instead of a full `SwsInternal` with function
//!   pointers. The engine already handles XYZ12 and alpha sources internally,
//!   so the `run_rgb0` / `run_xyz2rgb` / `run_rgb2xyz` prepasses are not added
//!   by `init_legacy_subpass` (they are ported and unit-tested below).
//! * The ops-based backend (`add_ops_convert_pass`) is compiled out upstream
//!   (`CONFIG_UNSTABLE == 0`) and returns `AVERROR(ENOTSUP)`.
//! * Gamut/tone mapping (`cms.c` / `lut3d.c`) is not ported: the
//!   `ff_sws_color_map_noop` predicate is ported, but a non-trivial color map
//!   returns `AVERROR(ENOTSUP)` from `generate_3dlut`.
//! * `SwsFrame` plane views are `Rc<RefCell<Vec<u8>>>`; `ff_sws_graph_run`
//!   copies the input planes in and the final output planes back out.

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_util::imgutils::{
    av_image_fill_linesizes, av_image_fill_plane_sizes, av_image_get_linesize,
    av_pix_fmt_count_planes,
};
use rustmpeg_util::pixdesc_data::av_pix_fmt_desc_get;
use rustmpeg_util::csp::AVCOL_SPC_UNSPECIFIED;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_NONE};
use rustmpeg_util::{AVBuffer, AVFrame};

use crate::format::{
    ff_color_update_dynamic, ff_fmt_equal, ff_infer_chroma_loc, ff_infer_colors,
    ff_sws_chroma_pos, ff_sws_frame_from_avframe, sws_is_supported_input, sws_is_supported_output,
    SwsColor, SwsFormat, SwsFrame, FIELD_BOTTOM, FIELD_TOP, SWS_BACKEND_LEGACY,
    AVCOL_RANGE_JPEG, AVCOL_RANGE_UNSPECIFIED,
};
use crate::internal::{
    ff_sws_color_map_noop, ff_sws_enabled_backends, ff_sws_lut3d_alloc, ff_sws_lut3d_generate,
    ff_sws_lut3d_update, SwsColorMap, SwsContext, SwsInternal, SwsLut3D, SWS_DITHER_ED,
    SWS_NUM_SCALER_PARAMS,
};
use crate::scale::{SwsContext as PublicSwsContext, SWS_UNSTABLE};
use crate::sws::Sws;
use crate::{fmt, xyz};

/// `AVERROR(ENOTSUP)`.
const ENOTSUP: i32 = -95;
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = -22;

/// Ceiling division for non-negative values (C `FF_CEIL_RSHIFT`-style).
#[inline]
fn ceil_div(a: i32, b: i32) -> i32 {
    debug_assert!(b > 0);
    (a + b - 1) / b
}

/// Ceiling division for non-negative values (i64).
#[inline]
fn ceil_div64(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    (a + b - 1) / b
}

/// The pass kinds (`SwsPassFunc` function pointers upstream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassKind {
    /// `run_copy`
    Copy,
    /// `run_rgb0`
    Rgb0,
    /// `run_xyz2rgb`
    Xyz2Rgb,
    /// `run_rgb2xyz`
    Rgb2Xyz,
    /// `run_legacy_unscaled`
    LegacyUnscaled,
    /// `run_legacy_swscale`
    LegacySwscale,
    /// `run_legacy_lut3d`
    LegacyLut3D,
}

/// `SwsPassBuffer` (graph.h): the output buffer of a filter pass. During
/// graph construction these merely hold the metadata; allocation of the
/// underlying storage is deferred until after all filter passes are settled.
#[derive(Debug, Clone, Default)]
pub struct SwsPassBuffer {
    pub frame: SwsFrame,
    /// dimensions of this buffer
    pub width: i32,
    pub height: i32,
    /// backing storage for `frame` (upstream `AVFrame *avframe`)
    pub avframe: Option<AVFrame>,
    /// Align width to a multiple of this.
    pub width_align: i32,
    /// Extra padding pixels.
    pub width_pad: i32,
    /// Map of planes which are directly copied from the pass input. Each
    /// entry maps the output index to the corresponding input plane index, or
    /// -1 for no copythrough.
    pub plane_copy: [i32; 4],
}

/// `SwsPass` (graph.h): a single filter pass in the scaling graph.
#[derive(Debug, Clone)]
pub struct SwsPass {
    /// Filter main execution function.
    pub kind: PassKind,
    /// backend this pass is using, or 0
    pub backend: u32,
    /// new pixel format
    pub format: i32,
    /// pass dispatch size
    pub lines: i32,
    /// filter granularity
    pub slice_h: i32,
    pub num_slices: i32,
    /// Filter input: index into `SwsGraph::passes`, or `None` for the
    /// original input image.
    pub input: Option<usize>,
    /// Filter output buffer (always allocated).
    pub output: Rc<RefCell<SwsPassBuffer>>,
    /// Called once from the main thread before running the filter.
    pub setup_legacy: bool,
    /// Optional private state.
    pub priv_: Option<Box<SwsInternal>>,
}

/// `SwsGraph` (graph.h): a 'baked' pixel format conversion.
#[derive(Debug, Clone, Default)]
pub struct SwsGraph {
    pub ctx: SwsContext,
    /// resolved at init() time
    pub num_threads: i32,
    /// set during init() if formats had to be inferred
    pub incomplete: bool,
    /// set during init() if the graph is a no-op
    pub noop: bool,
    /// backends this graph is using, set during init()
    pub backend: u32,
    /// Map of planes which directly copied from the input.
    pub plane_copy: [i32; 4],
    /// Sorted sequence of filter passes to apply.
    pub passes: Vec<SwsPass>,
    /// Currently active format and processing parameters.
    pub src: SwsFormat,
    pub dst: SwsFormat,
    /// 3DLUT state used for gamut/tone mapping. (Optional)
    pub lut3d: Option<SwsLut3D>,
    /// Cached copy of the public options used to construct this graph.
    pub opts_copy: SwsContext,
    /// Whether `ff_sws_graph_init` has run.
    pub initialized: bool,
}

/// `ff_sws_pass_aligned_width` (graph.c).
#[must_use]
pub fn ff_sws_pass_aligned_width(pass: Option<&SwsPass>, width: i32) -> i32 {
    let Some(pass) = pass else {
        return width;
    };

    let output = pass.output.borrow();
    let align = output.width_align.max(1) as i64;
    let mut aligned_w = ceil_div64(width as i64, align) * align;
    aligned_w += output.width_pad as i64;
    if aligned_w <= i32::MAX as i64 {
        aligned_w as i32
    } else {
        width
    }
}

/// `frame_alloc_planes_ref` (graph.c): allocate (or ref) one buffer per plane.
fn frame_alloc_planes_ref(
    dst: &mut AVFrame,
    padding: &mut [i32; 4],
    src: Option<&AVFrame>,
    plane_copy: &[i32; 4],
) -> i32 {
    // av_image_check_size2(dst->width, dst->height, INT64_MAX, dst->format, 0, NULL)
    if dst.width <= 0 || dst.height <= 0 {
        return EINVAL;
    }

    let align = rustmpeg_util::cpu::av_cpu_max_align() as i32;
    let aligned_w = ceil_div(dst.width.saturating_add(1), align) * align; /* add space for over-write */
    let linesizes = match av_image_fill_linesizes(dst.format, aligned_w) {
        Ok(l) => l,
        Err(_) => return EINVAL,
    };

    let mut linesize1 = [0i32; 4];
    for i in 0..4 {
        let v = ceil_div(linesizes[i], align) * align;
        linesize1[i] = v;
        dst.linesize[i] = v;
    }

    let sizes = match av_image_fill_plane_sizes(dst.format, dst.height, &linesize1) {
        Ok(s) => s,
        Err(_) => return EINVAL,
    };

    for i in 0..4 {
        if sizes[i] == 0 {
            break;
        }
        let src_idx = plane_copy[i];
        if src_idx >= 0 {
            if let Some(src) = src {
                // Ref the source plane instead of allocating a new buffer.
                if let Some(sb) = &src.buf[src_idx as usize] {
                    dst.buf[i] = Some(AVBuffer::from_bytes(sb.as_slice()));
                    dst.linesize[i] = src.linesize[src_idx as usize];
                    continue;
                }
            }
        }

        dst.buf[i] = Some(AVBuffer::new(sizes[i] as usize));
    }

    for i in 0..4 {
        if dst.buf[i].is_none() {
            break;
        }
        padding[i] = dst.linesize[i]
            - av_image_get_linesize(dst.format, dst.width, i).unwrap_or(0);
    }

    0
}

/// `pass_alloc_output` (graph.c).
fn pass_alloc_output(graph: &SwsGraph, pass_idx: Option<usize>) -> i32 {
    let Some(pass_idx) = pass_idx else {
        return 0;
    };
    let pass = &graph.passes[pass_idx];
    if pass.output.borrow().avframe.is_some() {
        return 0;
    }

    let (width, height, format) = {
        let output = pass.output.borrow();
        (output.width, output.height, pass.format)
    };

    let mut avframe = AVFrame::new();
    avframe.width = width;
    avframe.height = height;
    avframe.format = format;

    let mut padding = [0i32; 4];
    let src = pass.input.and_then(|i| {
        let out = graph.passes[i].output.borrow();
        out.avframe.as_ref().cloned()
    });
    let plane_copy = pass.output.borrow().plane_copy;
    let ret = frame_alloc_planes_ref(&mut avframe, &mut padding, src.as_ref(), &plane_copy);
    if ret < 0 {
        return ret;
    }

    // Build the SwsFrame view from the allocated AVFrame.
    let mut frame = SwsFrame::default();
    ff_sws_frame_from_avframe(&mut frame, &avframe);
    for i in 0..4 {
        frame.padding[i] = padding[i];
    }

    let mut output = graph.passes[pass_idx].output.borrow_mut();
    output.avframe = Some(avframe);
    output.frame = frame;
    0
}

/// `ff_sws_graph_add_pass` (graph.c): allocate and add a new pass to the
/// filter graph. Takes over ownership of `priv`, even on failure.
#[allow(clippy::too_many_arguments)]
pub fn ff_sws_graph_add_pass(
    graph: &mut SwsGraph,
    fmt: i32,
    width: i32,
    height: i32,
    input: Option<usize>,
    lines: i32,
    align: i32,
    kind: PassKind,
    setup_legacy: bool,
    priv_: Option<Box<SwsInternal>>,
    out_pass: &mut Option<usize>,
) -> i32 {
    let lines = if lines == 0 { height } else { lines };

    let mut output = SwsPassBuffer {
        width,
        height,
        width_align: 1,
        plane_copy: [-1; 4],
        ..Default::default()
    };
    output.frame.format = fmt;
    output.frame.width = width;
    output.frame.height = height;

    let slice_h;
    let num_slices;
    if align == 0 {
        slice_h = lines;
        num_slices = 1;
    } else {
        let mut sh = ceil_div(lines, graph.num_threads.max(1));
        sh = ceil_div(sh, align) * align;
        slice_h = sh;
        num_slices = ceil_div(lines, slice_h);
    }

    let pass = SwsPass {
        kind,
        backend: 0,
        format: fmt,
        lines,
        slice_h,
        num_slices,
        input,
        output: Rc::new(RefCell::new(output)),
        setup_legacy,
        priv_,
    };
    graph.passes.push(pass);
    *out_pass = Some(graph.passes.len() - 1);
    0
}

/// `ff_sws_pass_link_output` (graph.c): link the output buffers to a
/// different pass, rather than allocating new image buffers.
pub fn ff_sws_pass_link_output(graph: &mut SwsGraph, dst: usize, src: usize) {
    if dst == src {
        return;
    }
    assert_eq!(graph.passes[dst].format, graph.passes[src].format);
    let keep = graph.passes[src].output.clone();
    let drop = graph.passes[dst].output.clone();

    let (keep_w, keep_h) = {
        let k = keep.borrow();
        (k.width, k.height)
    };
    let (drop_w, drop_h) = {
        let d = drop.borrow();
        (d.width, d.height)
    };
    assert_eq!(keep_w, drop_w);
    assert_eq!(keep_h, drop_h);

    {
        let mut keep = keep.borrow_mut();
        let drop = drop.borrow();
        keep.width_align = keep.width_align.max(drop.width_align);
        keep.width_pad = keep.width_pad.max(drop.width_pad);
        for i in 0..4 {
            if keep.plane_copy[i] < 0 {
                keep.plane_copy[i] = drop.plane_copy[i];
            } else if drop.plane_copy[i] >= 0 {
                assert_eq!(keep.plane_copy[i], drop.plane_copy[i]);
            }
        }
    }
    graph.passes[dst].output = keep;
}

/// `frame_shift` (graph.c): shift the frame data pointers by `y` lines.
///
/// For `y == 0` (the only case the single-threaded dispatcher uses) the
/// original buffer is shared, so writes through the returned view propagate
/// to the frame. For `y > 0` a shifted copy is returned (upstream would
/// adjust the raw data pointer).
fn frame_shift(f: &SwsFrame, y: i32) -> [Option<Rc<RefCell<Vec<u8>>>>; 4] {
    let mut data: [Option<Rc<RefCell<Vec<u8>>>>; 4] = [None, None, None, None];
    for i in 0..4 {
        if let Some(buf) = &f.data[i] {
            let vshift = ff_fmt_vshift(f.format, i);
            let off = (y >> vshift) as usize * f.linesize[i] as usize;
            if off == 0 {
                data[i] = Some(buf.clone());
            } else {
                let b = buf.borrow();
                let shifted = b.get(off..).unwrap_or(&[]).to_vec();
                drop(b);
                data[i] = Some(Rc::new(RefCell::new(shifted)));
            }
        } else {
            data[i] = None;
        }
    }
    data
}

/// `ff_fmt_vshift` (graph.h).
#[inline]
#[must_use]
pub fn ff_fmt_vshift(fmt: i32, plane: usize) -> i32 {
    let desc = av_pix_fmt_desc_get(fmt).expect("av_pix_fmt_desc_get");
    if plane == 1 || plane == 2 {
        desc.log2_chroma_h
    } else {
        0
    }
}

/// `run_copy` (graph.c).
fn run_copy(out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, _pass: &SwsPass) {
    let in_data = frame_shift(in_, y);
    let out_data = frame_shift(out, y);

    for i in 0..4 {
        let Some(out_buf) = &out_data[i] else {
            break;
        };
        let lines = h >> ff_fmt_vshift(in_.format, i);
        let Some(in_buf) = &in_data[i] else {
            continue;
        };

        if i == 1 && av_pix_fmt_desc_get(in_.format).unwrap().flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
            if y == 0 {
                let ib = in_buf.borrow();
                let ob = out_buf.borrow();
                if !Rc::ptr_eq(in_buf, out_buf) {
                    drop(ob);
                    let mut ob = out_buf.borrow_mut();
                    let n = ib.len().min(1024); // AVPALETTE_SIZE
                    ob[..n].copy_from_slice(&ib[..n]);
                }
            }
            break;
        }

        if Rc::ptr_eq(in_buf, out_buf) {
            // in_data[i] == out_data[i]
        } else {
            let ib = in_buf.borrow();
            let mut ob = out_buf.borrow_mut();
            let width = av_image_get_linesize(out.format, out.width, i).unwrap_or(0) as usize;
            let in_stride = in_.linesize[i] as usize;
            let out_stride = out.linesize[i] as usize;
            for row in 0..lines as usize {
                let s = row * in_stride;
                let d = row * out_stride;
                if s + width <= ib.len() && d + width <= ob.len() {
                    ob[d..d + width].copy_from_slice(&ib[s..s + width]);
                }
            }
        }
    }
}

/// `run_rgb0` (graph.c).
fn run_rgb0(out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, pass: &SwsPass) {
    let c = pass.priv_.as_ref().expect("run_rgb0 priv");
    // Upstream only adds this pass when src0Alpha is set; keep the loop
    // guarded so a direct call with src0Alpha == 0 is a no-op instead of
    // underflowing.
    let x0: i32 = if c.src0_alpha { 0 } else { -1 };
    let w4 = 4 * out.width;
    let src_stride = in_.linesize[0];
    let dst_stride = out.linesize[0];
    let Some(src) = &in_.data[0] else {
        return;
    };
    let Some(dst) = &out.data[0] else {
        return;
    };
    let src = src.borrow();
    let mut dst = dst.borrow_mut();
    let mut srow = y as usize * src_stride as usize;
    let mut drow = y as usize * dst_stride as usize;
    for _ in 0..h {
        let n = (w4 as usize)
            .min(src.len().saturating_sub(srow))
            .min(dst.len().saturating_sub(drow));
        dst[drow..drow + n].copy_from_slice(&src[srow..srow + n]);
        let mut x = x0;
        while x >= 0
            && (x as usize) < (w4 as usize)
            && drow + (x as usize) < dst.len()
        {
            dst[drow + (x as usize)] = 0xFF;
            x += 4;
        }
        srow += src_stride as usize;
        drow += dst_stride as usize;
    }
}

/// `run_xyz2rgb` (graph.c).
fn run_xyz2rgb(out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, pass: &SwsPass) {
    let c = pass.priv_.as_ref().expect("run_xyz2rgb priv");
    let be = c.src_xyz && c.opts.src_format == fmt::AV_PIX_FMT_XYZ12BE;
    let Some(src) = &in_.data[0] else {
        return;
    };
    let Some(dst) = &out.data[0] else {
        return;
    };
    let src = src.borrow();
    let mut dst = dst.borrow_mut();
    let src_stride = in_.linesize[0] as usize;
    let dst_stride = out.linesize[0] as usize;
    let srow = y as usize * src_stride;
    let drow = y as usize * dst_stride;
    let w = out.width as usize;
    let hh = h as usize;
    let src_slice = &src[srow..];
    let dst_slice = &mut dst[drow..];
    xyz::xyz12_to_rgb48(src_slice, src_stride, dst_slice, dst_stride, w, hh, be);
}

/// `run_rgb2xyz` (graph.c).
fn run_rgb2xyz(out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, pass: &SwsPass) {
    let c = pass.priv_.as_ref().expect("run_rgb2xyz priv");
    let be = c.dst_xyz && c.opts.dst_format == fmt::AV_PIX_FMT_XYZ12BE;
    let Some(src) = &in_.data[0] else {
        return;
    };
    let Some(dst) = &out.data[0] else {
        return;
    };
    let src = src.borrow();
    let mut dst = dst.borrow_mut();
    let src_stride = in_.linesize[0] as usize;
    let dst_stride = out.linesize[0] as usize;
    let srow = y as usize * src_stride;
    let drow = y as usize * dst_stride;
    let w = out.width as usize;
    let hh = h as usize;
    let src_slice = &src[srow..];
    let dst_slice = &mut dst[drow..];
    xyz::rgb48_to_xyz12(src_slice, src_stride, dst_slice, dst_stride, w, hh, be);
}

/// `setup_legacy_swscale` (graph.c): run from the main thread before
/// processing any lines. The crate's engine owns its dither/palette state, so
/// this is a no-op (upstream resets `dither_error` for SWS_BITEXACT +
/// SWS_DITHER_ED and calls `ff_update_palette`).
///
/// The upstream `free_legacy_swscale` callback is not needed: the pass `priv`
/// is a `Box<SwsInternal>` that is dropped with the pass.
fn setup_legacy_swscale(_out: &SwsFrame, _in: &SwsFrame, _pass: &SwsPass) -> i32 {
    0
}

/// `run_legacy_unscaled` (graph.c).
fn run_legacy_unscaled(out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, pass: &SwsPass) {
    run_legacy_swscale(out, in_, y, h, pass);
}

/// Build an `AVFrame` view over a `SwsFrame` (copies the plane bytes).
fn sws_frame_to_avframe(f: &SwsFrame) -> AVFrame {
    let mut av = AVFrame::new();
    av.width = f.width;
    av.height = f.height;
    av.format = f.format;
    for p in 0..4 {
        av.linesize[p] = f.linesize[p];
        if let Some(buf) = &f.data[p] {
            let b = buf.borrow();
            av.buf[p] = Some(AVBuffer::from_bytes(&b));
            av.data_offset[p] = 0;
        }
    }
    av
}

/// Plane height in rows for `fmt`/`height`/plane.
fn plane_height(fmt: i32, height: i32, p: usize) -> usize {
    let desc = av_pix_fmt_desc_get(fmt).expect("av_pix_fmt_desc_get");
    let vsub = desc.log2_chroma_h as usize;
    if p == 1 || p == 2 {
        (height as usize + (1 << vsub) - 1) >> vsub
    } else {
        height as usize
    }
}

/// Copy the engine output into the pass output frame.
fn copy_engine_output(av: &AVFrame, out: &mut SwsFrame) {
    for p in 0..4 {
        let Some(dst_buf) = &out.data[p] else {
            break;
        };
        let src = av.plane(p);
        if src.is_empty() {
            continue;
        }
        let src_stride = av.linesize[p];
        let dst_stride = out.linesize[p];
        let rows = plane_height(av.format, av.height, p);
        let row_bytes = av_image_get_linesize(av.format, av.width, p).unwrap_or(0) as usize;
        let mut dst = dst_buf.borrow_mut();
        for row in 0..rows {
            let s = row * src_stride as usize;
            let d = row * dst_stride as usize;
            if s + row_bytes <= src.len() && d + row_bytes <= dst.len() {
                dst[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
            }
        }
    }
}

/// `run_legacy_swscale` (graph.c): the crate's `Sws` engine replaces the
/// legacy `ff_swscale` function pointer.
fn run_legacy_swscale(out: &mut SwsFrame, in_: &SwsFrame, _y: i32, _h: i32, pass: &SwsPass) {
    let c = pass.priv_.as_ref().expect("legacy pass priv");
    let Some(engine) = &c.engine else {
        return;
    };
    let src = sws_frame_to_avframe(in_);
    match engine.convert(&src) {
        Ok(av) => copy_engine_output(&av, out),
        Err(_) => {}
    }
}

/// `run_legacy_lut3d` (graph.c): the LUT generation is not ported, so this
/// pass is never added.
fn run_legacy_lut3d(_out: &mut SwsFrame, _in: &SwsFrame, _y: i32, _h: i32, _pass: &SwsPass) {}

/// `legacy_chr_pos` (graph.c).
fn legacy_chr_pos(_graph: &SwsGraph, chr_pos: &mut i32, override_: i32, warned: &mut bool) {
    if override_ == -513 || override_ == *chr_pos {
        return;
    }

    if !*warned {
        // av_log(NULL, AV_LOG_WARNING, "Setting chroma position directly is deprecated...")
        *warned = true;
    }

    *chr_pos = override_;
}

/// `init_legacy_subpass` (graph.c): takes over ownership of `sws`.
fn init_legacy_subpass(
    graph: &mut SwsGraph,
    sws: SwsInternal,
    input: Option<usize>,
    output: &mut Option<usize>,
) -> i32 {
    let src_w = sws.opts.src_w;
    let src_h = sws.opts.src_h;
    let dst_w = sws.opts.dst_w;
    let dst_h = sws.opts.dst_h;
    let unscaled = src_w == dst_w && src_h == dst_h;
    let mut align = sws.dst_slice_align as i32;
    let mut input = input;
    let mut pass: Option<usize> = None;

    // Cascaded contexts are handled inside the crate's engine.
    if sws.opts.dither == SWS_DITHER_ED && !sws.convert_unscaled {
        align = 0; // disable slice threading
    }

    // The crate's engine handles 0rgb alpha sources and XYZ12 internally, so
    // the run_rgb0 / run_xyz2rgb / run_rgb2xyz prepasses are not added here.
    let _ = (unscaled, &mut input);

    let kind = if sws.convert_unscaled {
        PassKind::LegacyUnscaled
    } else {
        PassKind::LegacySwscale
    };
    let ret = ff_sws_graph_add_pass(
        graph,
        sws.opts.dst_format,
        dst_w,
        dst_h,
        input,
        0,
        align,
        kind,
        true,
        Some(Box::new(sws)),
        &mut pass,
    );
    if ret < 0 {
        return ret;
    }
    graph.passes[pass.unwrap()].backend = SWS_BACKEND_LEGACY;

    // Slice contexts are not created (num_threads == 1).

    *output = pass;
    0
}

/// `add_legacy_3dlut_pass` (graph.c): the LUT generation is not ported.
fn add_legacy_3dlut_pass(
    _graph: &mut SwsGraph,
    _src: &SwsFormat,
    _input: Option<usize>,
    _output: &mut Option<usize>,
) -> i32 {
    ENOTSUP
}

/// `add_legacy_sws_pass` (graph.c).
fn add_legacy_sws_pass(
    graph: &mut SwsGraph,
    src: &SwsFormat,
    dst: &SwsFormat,
    has_lut3d: bool,
    input: Option<usize>,
    output: &mut Option<usize>,
) -> i32 {
    let mut input = input;
    let mut warned = false;
    let ctx = &graph.ctx;
    let backend = ff_sws_enabled_backends(ctx);
    if backend & SWS_BACKEND_LEGACY == 0 {
        return ENOTSUP;
    }
    if src.hw_format != AV_PIX_FMT_NONE || dst.hw_format != AV_PIX_FMT_NONE {
        return ENOTSUP;
    }

    // Re-check this here because this might not be excluded if the caller was
    // testing against multiple backends
    if !sws_is_supported_input(src.format) || !sws_is_supported_output(dst.format) {
        return ENOTSUP;
    }

    // If we need to apply a 3D LUT, add it as an explicit input prepass
    if has_lut3d {
        let ret = add_legacy_3dlut_pass(graph, src, input, &mut input);
        if ret < 0 {
            return ret;
        }
        let mut tmp = *src;
        tmp.format = graph.passes[input.unwrap()].format;
        tmp.color = graph.lut3d.as_ref().unwrap().map.dst;
        return add_legacy_sws_pass(graph, &tmp, dst, false, input, output);
    }

    let mut sws = SwsInternal::default();
    sws.opts.flags = ctx.flags;
    sws.opts.dither = ctx.dither;
    sws.opts.alpha_blend = ctx.alpha_blend;
    sws.opts.gamma_flag = ctx.gamma_flag;
    sws.opts.scaler = ctx.scaler;
    sws.opts.scaler_sub = ctx.scaler_sub;

    sws.opts.src_w = src.width;
    sws.opts.src_h = src.height;
    sws.opts.src_format = src.format;
    sws.opts.src_range = i32::from(src.range == AVCOL_RANGE_JPEG);

    sws.opts.dst_w = dst.width;
    sws.opts.dst_h = dst.height;
    sws.opts.dst_format = dst.format;
    sws.opts.dst_range = i32::from(dst.range == AVCOL_RANGE_JPEG);
    ff_sws_chroma_pos(src, &mut graph.incomplete, &mut sws.opts.src_h_chr_pos, &mut sws.opts.src_v_chr_pos);
    ff_sws_chroma_pos(dst, &mut graph.incomplete, &mut sws.opts.dst_h_chr_pos, &mut sws.opts.dst_v_chr_pos);

    graph.incomplete |= src.range == AVCOL_RANGE_UNSPECIFIED;
    graph.incomplete |= dst.range == AVCOL_RANGE_UNSPECIFIED;

    // Allow overriding chroma position with the legacy API
    legacy_chr_pos(graph, &mut sws.opts.src_h_chr_pos, ctx.src_h_chr_pos, &mut warned);
    legacy_chr_pos(graph, &mut sws.opts.src_v_chr_pos, ctx.src_v_chr_pos, &mut warned);
    legacy_chr_pos(graph, &mut sws.opts.dst_h_chr_pos, ctx.dst_h_chr_pos, &mut warned);
    legacy_chr_pos(graph, &mut sws.opts.dst_v_chr_pos, ctx.dst_v_chr_pos, &mut warned);

    // Explicitly strip chroma offsets when not subsampling, because it
    // interferes with the operation of flags like SWS_FULL_CHR_H_INP
    let src_desc = src.desc.expect("av_pix_fmt_desc_get");
    let dst_desc = dst.desc.expect("av_pix_fmt_desc_get");
    if src_desc.log2_chroma_w == 0 {
        sws.opts.src_h_chr_pos = -513;
    }
    if src_desc.log2_chroma_h == 0 {
        sws.opts.src_v_chr_pos = -513;
    }
    if dst_desc.log2_chroma_w == 0 {
        sws.opts.dst_h_chr_pos = -513;
    }
    if dst_desc.log2_chroma_h == 0 {
        sws.opts.dst_v_chr_pos = -513;
    }

    for i in 0..SWS_NUM_SCALER_PARAMS {
        sws.opts.scaler_params[i] = ctx.scaler_params[i];
    }

    let ret = sws_init_context(&mut sws);
    if ret < 0 {
        return ret;
    }

    // Set correct color matrices. The crate's engine derives the matrices
    // from the pixel formats; the explicit colorspace tables are not ported.
    graph.incomplete |= src.csp != dst.csp
        && (src.csp == AVCOL_SPC_UNSPECIFIED || dst.csp == AVCOL_SPC_UNSPECIFIED);

    init_legacy_subpass(graph, sws, input, output)
}

/// `sws_init_context` (utils.c): construct the crate's conversion engine.
fn sws_init_context(c: &mut SwsInternal) -> i32 {
    let opts = c.opts;
    let flags = opts.flags as i32;
    let param = opts.scaler_params;
    match Sws::init(
        opts.src_w,
        opts.src_h,
        opts.src_format,
        opts.dst_w,
        opts.dst_h,
        opts.dst_format,
        flags,
        param,
    ) {
        Ok(engine) => {
            c.engine = Some(engine);
            c.convert_unscaled = false;
            0
        }
        Err(e) => e.0,
    }
}

/// `add_ops_convert_pass` (graph.c): the ops backend is compiled out
/// (`CONFIG_UNSTABLE == 0`).
fn add_ops_convert_pass(
    _graph: &mut SwsGraph,
    _src: &SwsFormat,
    _dst: &SwsFormat,
    _has_lut3d: bool,
    _input: Option<usize>,
    _output: &mut Option<usize>,
) -> i32 {
    ENOTSUP
}

/// `prefer_ops_backend` (graph.c).
fn prefer_ops_backend(ctx: &SwsContext, src: &SwsFormat, dst: &SwsFormat) -> bool {
    if ctx.flags & SWS_UNSTABLE as u32 != 0 {
        return true;
    }
    if fmt::is_float(src.format) || fmt::is_float(dst.format) {
        return true; // ops backend has better support for float formats
    }
    false // default to legacy for stability reasons
}

/// `add_convert_pass` (graph.c).
fn add_convert_pass(
    graph: &mut SwsGraph,
    src: &SwsFormat,
    dst: &SwsFormat,
    has_lut3d: bool,
    input: Option<usize>,
    output: &mut Option<usize>,
) -> i32 {
    if prefer_ops_backend(&graph.ctx, src, dst) {
        let mut ret = add_ops_convert_pass(graph, src, dst, has_lut3d, input, output);
        if ret == ENOTSUP {
            ret = add_legacy_sws_pass(graph, src, dst, has_lut3d, input, output);
        }
        ret
    } else {
        let mut ret = add_legacy_sws_pass(graph, src, dst, has_lut3d, input, output);
        if ret == ENOTSUP {
            ret = add_ops_convert_pass(graph, src, dst, has_lut3d, input, output);
        }
        ret
    }
}

/// `generate_3dlut` (graph.c).
fn generate_3dlut(graph: &mut SwsGraph, src: &mut SwsFormat, dst: &mut SwsFormat) -> i32 {
    let mut map = SwsColorMap::default();

    // Grayspace does not really have primaries, so just force the use of the
    // equivalent other primary set to avoid a conversion.
    if fmt::is_gray(dst.format) {
        dst.color = src.color;
    } else if fmt::is_gray(src.format) {
        src.color = dst.color;
    }

    // Fully infer color spaces before color mapping logic
    graph.incomplete |= ff_infer_colors(&mut src.color, &mut dst.color);

    map.intent = graph.ctx.intent;
    map.src = src.color;
    map.dst = dst.color;

    if ff_sws_color_map_noop(&map) {
        return 0;
    }

    if src.hw_format != AV_PIX_FMT_NONE || dst.hw_format != AV_PIX_FMT_NONE {
        return ENOTSUP;
    }

    let mut lut3d = ff_sws_lut3d_alloc();
    let ret = ff_sws_lut3d_generate(&mut lut3d, &map);
    if ret < 0 {
        return ret;
    }
    graph.lut3d = Some(lut3d);
    0
}

/// `init_passes` (graph.c).
fn init_passes(graph: &mut SwsGraph) -> i32 {
    let mut src = graph.src;
    let mut dst = graph.dst;
    let mut pass: Option<usize> = None; /* read from main input image */

    graph.incomplete |= ff_infer_chroma_loc(&mut src, &mut dst);

    let ret = generate_3dlut(graph, &mut src, &mut dst);
    if ret < 0 {
        return ret;
    }

    let has_lut3d = graph.lut3d.is_some();
    if !ff_fmt_equal(&src, &dst) || has_lut3d {
        let ret = add_convert_pass(graph, &src, &dst, has_lut3d, pass, &mut pass);
        if ret < 0 {
            return ret;
        }
    }

    if pass.is_none() {
        // Plane passthrough is not implemented for hardware frames
        if src.hw_format != AV_PIX_FMT_NONE || dst.hw_format != AV_PIX_FMT_NONE {
            return ENOTSUP;
        }

        // No passes were added, so no operations were necessary
        graph.noop = true;

        let nb_planes = match av_pix_fmt_count_planes(dst.format) {
            Ok(n) => n,
            Err(_) => return EINVAL,
        };
        for i in 0..nb_planes as usize {
            graph.plane_copy[i] = i as i32;
        }

        // Add threaded memcpy pass
        return ff_sws_graph_add_pass(
            graph,
            dst.format,
            dst.width,
            dst.height,
            pass,
            0,
            1,
            PassKind::Copy,
            false,
            None,
            &mut pass,
        );
    }

    // Compute end-to-end plane copy map
    for n in 0..graph.passes.len() {
        let (avframe, input, plane_copy) = {
            let p = &graph.passes[n];
            (p.output.borrow().avframe.is_some(), p.input, p.output.borrow().plane_copy)
        };
        // This pass writes to an output buffer other than the image output, or
        // copies from the output of a different pass
        if avframe || input.is_some() {
            continue;
        }
        for i in 0..4 {
            let idx = plane_copy[i];
            if idx < 0 {
                continue;
            }
            if graph.plane_copy[i] < 0 {
                graph.plane_copy[i] = idx;
            } else {
                assert_eq!(graph.plane_copy[i], idx);
            }
        }
    }

    0
}

/// `ff_sws_graph_alloc` (graph.c): allocate an empty `SwsGraph`.
#[must_use]
pub fn ff_sws_graph_alloc() -> SwsGraph {
    SwsGraph::default()
}

/// `graph_uninit` (graph.c).
fn graph_uninit(graph: &mut SwsGraph) {
    graph.passes.clear();
    graph.lut3d = None;
    *graph = SwsGraph::default();
}

/// `ff_sws_graph_init` (graph.c): initialize the filter graph for a given
/// pair of formats.
pub fn ff_sws_graph_init(
    graph: &mut SwsGraph,
    ctx: &SwsContext,
    dst: &SwsFormat,
    src: &SwsFormat,
) -> i32 {
    if graph.initialized {
        // av_log(ctx, AV_LOG_ERROR, "Graph is already initialized\n");
        return EINVAL;
    }

    graph.ctx = *ctx;
    graph.src = *src;
    graph.dst = *dst;
    graph.opts_copy = *ctx;
    assert_eq!(src.interlaced, dst.interlaced);
    assert_eq!(src.field, dst.field);
    graph.plane_copy = [-1; 4];
    graph.initialized = true;

    // Single-threaded operation (upstream falls back to this when
    // ctx->threads == 1 or slicethread creation returns ENOSYS).
    graph.num_threads = 1;

    let ret = init_passes(graph);
    if ret < 0 {
        graph_uninit(graph);
        return ret;
    }

    // Resolve output buffers for all intermediate passes
    for i in 0..graph.passes.len() {
        let input = graph.passes[i].input;
        graph.backend |= graph.passes[i].backend;
        let ret = pass_alloc_output(graph, input);
        if ret < 0 {
            graph_uninit(graph);
            return ret;
        }
    }

    0
}

/// `ff_sws_graph_rollback` (graph.c): remove all passes added since `since_idx`.
pub fn ff_sws_graph_rollback(graph: &mut SwsGraph, since_idx: usize) {
    graph.passes.truncate(since_idx);
}

/// `ff_sws_graph_free` (graph.c): uninitialize any state associated with this
/// filter graph and free it.
pub fn ff_sws_graph_free(graph: &mut SwsGraph) {
    graph_uninit(graph);
}

/// `opts_equal` (graph.c): tests only options relevant to `SwsGraph`.
fn opts_equal(c1: &SwsContext, c2: &SwsContext) -> bool {
    c1.flags == c2.flags
        && c1.threads == c2.threads
        && c1.dither == c2.dither
        && c1.alpha_blend == c2.alpha_blend
        && c1.gamma_flag == c2.gamma_flag
        && c1.src_h_chr_pos == c2.src_h_chr_pos
        && c1.src_v_chr_pos == c2.src_v_chr_pos
        && c1.dst_h_chr_pos == c2.dst_h_chr_pos
        && c1.dst_v_chr_pos == c2.dst_v_chr_pos
        && c1.intent == c2.intent
        && c1.scaler == c2.scaler
        && c1.scaler_sub == c2.scaler_sub
        && c1.backends == c2.backends
        && c1.scaler_params == c2.scaler_params
}

/// `ff_sws_graph_reinit` (graph.c): wrapper around `ff_sws_graph_init` that
/// reuses the existing graph if the format is compatible.
pub fn ff_sws_graph_reinit(
    graph: &mut SwsGraph,
    ctx: &SwsContext,
    dst: &SwsFormat,
    src: &SwsFormat,
) -> i32 {
    if ff_fmt_equal(&graph.src, src) && ff_fmt_equal(&graph.dst, dst) && opts_equal(ctx, &graph.opts_copy)
    {
        ff_sws_graph_update_metadata(graph, Some(&src.color));
        return 0;
    }

    graph_uninit(graph);
    ff_sws_graph_init(graph, ctx, dst, src)
}

/// `ff_sws_graph_update_metadata` (graph.c): update dynamic per-frame HDR
/// metadata without requiring a full reinit.
pub fn ff_sws_graph_update_metadata(graph: &mut SwsGraph, color: Option<&SwsColor>) {
    let Some(color) = color else {
        return;
    };

    ff_color_update_dynamic(&mut graph.src.color, color);

    if let Some(lut3d) = &mut graph.lut3d {
        ff_sws_lut3d_update(lut3d, &graph.src.color);
    }
}

/// `get_field` (graph.c). The `graph` argument is unused upstream as well
/// (it is passed for API symmetry).
fn get_field(_graph: &SwsGraph, fmt: &SwsFormat, avframe: &AVFrame, frame: &mut SwsFrame) {
    ff_sws_frame_from_avframe(frame, avframe);

    if avframe.flags & rustmpeg_util::frame::frame_flag::INTERLACED == 0 {
        assert_eq!(fmt.field, 0, "av_assert1(!fmt->field)");
        return;
    }

    if fmt.field == FIELD_BOTTOM {
        // Odd rows, offset by one line
        let desc = av_pix_fmt_desc_get(frame.format).expect("av_pix_fmt_desc_get");
        for i in 0..4 {
            if frame.data[i].is_some() {
                let ls = frame.linesize[i] as usize;
                let buf = frame.data[i].as_ref().unwrap().borrow();
                let shifted = buf.get(ls..).unwrap_or(&[]).to_vec();
                drop(buf);
                *frame.data[i].as_ref().unwrap().borrow_mut() = shifted;
            }
            if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
                break;
            }
        }
    }

    // Take only every second line
    for i in 0..4 {
        frame.linesize[i] *= 2;
    }

    frame.height = (frame.height + i32::from(fmt.field == FIELD_TOP)) >> 1;
}

/// Ensure `frame` has plane buffers (tight linesizes).
fn ensure_frame_buffers(frame: &mut AVFrame) -> i32 {
    if frame.buf[0].is_some() {
        return 0;
    }
    let linesizes = match av_image_fill_linesizes(frame.format, frame.width) {
        Ok(l) => l,
        Err(_) => return EINVAL,
    };
    let sizes = match av_image_fill_plane_sizes(frame.format, frame.height, &linesizes) {
        Ok(s) => s,
        Err(_) => return EINVAL,
    };
    for p in 0..4 {
        frame.linesize[p] = linesizes[p];
        if sizes[p] > 0 {
            frame.buf[p] = Some(AVBuffer::new(sizes[p] as usize));
            frame.data_offset[p] = 0;
        }
    }
    0
}

/// Copy the final `SwsFrame` output back into the user's `AVFrame`.
fn copy_frame_out(src: &SwsFrame, dst: &mut AVFrame) -> i32 {
    let ret = ensure_frame_buffers(dst);
    if ret < 0 {
        return ret;
    }
    for p in 0..4 {
        let Some(sbuf) = &src.data[p] else {
            break;
        };
        let sb = sbuf.borrow();
        let db = dst.buf[p].as_mut().expect("plane buffer");
        let db = db.make_mut();
        let rows = plane_height(dst.format, dst.height, p);
        let row_bytes = av_image_get_linesize(dst.format, dst.width, p).unwrap_or(0) as usize;
        let src_stride = src.linesize[p] as usize;
        let dst_stride = dst.linesize[p] as usize;
        for row in 0..rows {
            let s = row * src_stride;
            let d = row * dst_stride;
            if s + row_bytes <= sb.len() && d + row_bytes <= db.len() {
                db[d..d + row_bytes].copy_from_slice(&sb[s..s + row_bytes]);
            }
        }
    }
    0
}

/// `ff_sws_graph_run` (graph.c): dispatch the filter graph on a single field
/// of the given frames.
pub fn ff_sws_graph_run(graph: &mut SwsGraph, dst: &mut AVFrame, src: &AVFrame) -> i32 {
    assert!(
        dst.format == graph.dst.hw_format || dst.format == graph.dst.format,
        "av_assert0(dst->format == graph->dst.hw_format || dst->format == graph->dst.format)"
    );
    assert!(
        src.format == graph.src.hw_format || src.format == graph.src.format,
        "av_assert0(src->format == graph->src.hw_format || src->format == graph->src.format)"
    );

    // Allocate the destination planes when the caller did not provide any
    // (upstream's sws_scale_frame() does this before dispatching the graph).
    let ret = ensure_frame_buffers(dst);
    if ret < 0 {
        return ret;
    }

    let mut src_field = SwsFrame::default();
    let mut dst_field = SwsFrame::default();
    get_field(graph, &graph.dst, dst, &mut dst_field);
    get_field(graph, &graph.src, src, &mut src_field);

    // AVFrame.data requires 16 bytes of padding after the planes for reading
    for i in 0..4 {
        src_field.padding[i] = 16;
    }

    for n in 0..graph.passes.len() {
        let pass = &graph.passes[n];
        let input_frame: SwsFrame;
        let input: &SwsFrame = match pass.input {
            Some(idx) => {
                let out = graph.passes[idx].output.borrow();
                input_frame = out.frame.clone();
                &input_frame
            }
            None => &src_field,
        };
        let output_is_internal = pass.output.borrow().avframe.is_some();
        let mut output_frame = if output_is_internal {
            let out = graph.passes[n].output.borrow();
            out.frame.clone()
        } else {
            SwsFrame::default()
        };
        let output: &mut SwsFrame = if output_is_internal {
            &mut output_frame
        } else {
            &mut dst_field
        };

        if pass.setup_legacy {
            let ret = setup_legacy_swscale(output, input, pass);
            if ret < 0 {
                return ret;
            }
        }

        let kind = pass.kind;
        run_pass(kind, output, input, 0, pass.lines, pass);

        if output_is_internal {
            let mut out = graph.passes[n].output.borrow_mut();
            out.frame = output_frame;
        }
    }

    copy_frame_out(&dst_field, dst)
}

/// Dispatch a pass by kind (`SwsPassFunc` upstream).
fn run_pass(kind: PassKind, out: &mut SwsFrame, in_: &SwsFrame, y: i32, h: i32, pass: &SwsPass) {
    match kind {
        PassKind::Copy => run_copy(out, in_, y, h, pass),
        PassKind::Rgb0 => run_rgb0(out, in_, y, h, pass),
        PassKind::Xyz2Rgb => run_xyz2rgb(out, in_, y, h, pass),
        PassKind::Rgb2Xyz => run_rgb2xyz(out, in_, y, h, pass),
        PassKind::LegacyUnscaled => run_legacy_unscaled(out, in_, y, h, pass),
        PassKind::LegacySwscale => run_legacy_swscale(out, in_, y, h, pass),
        PassKind::LegacyLut3D => run_legacy_lut3d(out, in_, y, h, pass),
    }
}

/// `ff_sws_graph_run` convenience wrapper over the public `SwsContext` value
/// object (the crate's `scale::SwsContext`).
pub fn sws_graph_scale_frame(
    graph: &mut SwsGraph,
    ctx: &PublicSwsContext,
    dst: &mut AVFrame,
    src: &AVFrame,
) -> i32 {
    let internal = SwsContext {
        flags: ctx.flags as u32,
        scaler_params: ctx.param,
        threads: 1,
        ..Default::default()
    };
    let mut src_fmt = SwsFormat::default();
    let mut dst_fmt = SwsFormat::default();
    crate::format::ff_fmt_from_pixfmt(ctx.src_fmt, &mut src_fmt);
    crate::format::ff_fmt_from_pixfmt(ctx.dst_fmt, &mut dst_fmt);
    src_fmt.width = ctx.src_w;
    src_fmt.height = ctx.src_h;
    dst_fmt.width = ctx.dst_w;
    dst_fmt.height = ctx.dst_h;
    let ret = ff_sws_graph_reinit(graph, &internal, &dst_fmt, &src_fmt);
    if ret < 0 {
        return ret;
    }
    ff_sws_graph_run(graph, dst, src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::csp::{AVCOL_PRI_BT709, AVCOL_TRC_BT709};
    use rustmpeg_util::pixfmt::{
        AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB48LE, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUVA420P,
    };

    use crate::format::ff_fmt_from_pixfmt;
    use crate::internal::SWS_INTENT_PERCEPTUAL;

    fn ctx_for(src_fmt: i32, dst_fmt: i32, sw: i32, sh: i32, dw: i32, dh: i32, flags: i32) -> SwsContext {
        SwsContext {
            flags: flags as u32,
            scaler_params: [0.0, 0.6],
            threads: 1,
            src_w: sw,
            src_h: sh,
            dst_w: dw,
            dst_h: dh,
            src_format: src_fmt,
            dst_format: dst_fmt,
            ..Default::default()
        }
    }

    fn fmt_for(fmt: i32, w: i32, h: i32) -> SwsFormat {
        let mut f = SwsFormat::default();
        ff_fmt_from_pixfmt(fmt, &mut f);
        f.width = w;
        f.height = h;
        f
    }

    fn zero_avframe(fmt: i32, w: i32, h: i32) -> AVFrame {
        let linesizes = av_image_fill_linesizes(fmt, w).unwrap();
        let sizes = av_image_fill_plane_sizes(fmt, h, &linesizes).unwrap();
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = fmt;
        for p in 0..4 {
            f.linesize[p] = linesizes[p];
            if sizes[p] > 0 {
                f.buf[p] = Some(AVBuffer::new(sizes[p] as usize));
                f.data_offset[p] = 0;
            }
        }
        f
    }

    fn fill_avframe(f: &mut AVFrame, seed: u8) {
        for p in 0..4 {
            if let Some(b) = f.buf[p].as_mut() {
                let b = b.make_mut();
                for (i, x) in b.iter_mut().enumerate() {
                    *x = seed.wrapping_add(i as u8);
                }
            }
        }
    }

    #[test]
    fn graph_noop_copy() {
        let ctx = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 8, 8, 4);
        let src_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let dst_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let mut graph = ff_sws_graph_alloc();
        assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), 0);
        assert!(graph.noop);
        assert_eq!(graph.passes.len(), 1);
        assert_eq!(graph.passes[0].kind, PassKind::Copy);
        assert_eq!(graph.plane_copy, [0, 1, 2, -1]);

        let mut src = zero_avframe(AV_PIX_FMT_YUV420P, 8, 8);
        fill_avframe(&mut src, 7);
        let mut dst = zero_avframe(AV_PIX_FMT_YUV420P, 8, 8);
        assert_eq!(ff_sws_graph_run(&mut graph, &mut dst, &src), 0);
        for p in 0..3 {
            assert_eq!(src.plane(p), dst.plane(p));
        }
    }

    #[test]
    fn graph_add_pass_link_rollback() {
        let ctx = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 8, 8, 4);
        let src_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let dst_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let mut graph = ff_sws_graph_alloc();
        graph.num_threads = 1;
        let mut p0 = None;
        assert_eq!(
            ff_sws_graph_add_pass(&mut graph, AV_PIX_FMT_YUV420P, 8, 8, None, 0, 1,
                PassKind::Copy, false, None, &mut p0),
            0
        );
        let mut p1 = None;
        assert_eq!(
            ff_sws_graph_add_pass(&mut graph, AV_PIX_FMT_YUV420P, 8, 8, p0, 0, 1,
                PassKind::Copy, false, None, &mut p1),
            0
        );
        assert_eq!(graph.passes.len(), 2);
        assert_eq!(graph.passes[1].input, p0);
        // Link p1's output to p0's output.
        ff_sws_pass_link_output(&mut graph, p1.unwrap(), p0.unwrap());
        assert!(Rc::ptr_eq(&graph.passes[0].output, &graph.passes[1].output));
        // Rollback removes p1.
        ff_sws_graph_rollback(&mut graph, 1);
        assert_eq!(graph.passes.len(), 1);
        let _ = ctx;
        let _ = (src_fmt, dst_fmt);
    }

    #[test]
    fn graph_run_rgb0() {
        // run_rgb0 writes 0xFF into the alpha byte of a 0rgb source.
        let mut c = SwsInternal::default();
        c.src0_alpha = true;
        let pass = SwsPass {
            kind: PassKind::Rgb0,
            backend: 0,
            format: AV_PIX_FMT_RGB24,
            lines: 2,
            slice_h: 2,
            num_slices: 1,
            input: None,
            output: Rc::new(RefCell::new(SwsPassBuffer::default())),
            setup_legacy: false,
            priv_: Some(Box::new(c)),
        };
        let mut out = SwsFrame::default();
        out.format = AV_PIX_FMT_RGB24;
        out.width = 2;
        out.height = 2;
        out.linesize[0] = 8;
        out.data[0] = Some(Rc::new(RefCell::new(vec![0u8; 16])));
        let mut in_ = SwsFrame::default();
        in_.format = AV_PIX_FMT_RGB24;
        in_.width = 2;
        in_.height = 2;
        in_.linesize[0] = 8;
        in_.data[0] = Some(Rc::new(RefCell::new(vec![0x11u8; 16])));
        run_pass(PassKind::Rgb0, &mut out, &in_, 0, 2, &pass);
        let o = out.data[0].as_ref().unwrap().borrow();
        // x0 = src0Alpha - 1 = 0 -> every 4th byte starting at 0 is alpha.
        assert_eq!(o[0], 0xFF);
        assert_eq!(o[4], 0xFF);
        assert_eq!(o[8], 0xFF);
        assert_eq!(o[12], 0xFF);
        assert_eq!(o[1], 0x11);
    }

    #[test]
    fn graph_run_xyz_roundtrip() {
        // The XYZ pass functions must dispatch to the same kernels as the
        // direct `xyz` module (the gamma/matrix pair is not an exact inverse,
        // so the test compares against the reference kernels instead of a
        // round-trip tolerance).
        let mut c = SwsInternal::default();
        c.src_xyz = true;
        c.dst_xyz = true;
        c.opts.src_format = fmt::AV_PIX_FMT_XYZ12LE;
        c.opts.dst_format = fmt::AV_PIX_FMT_XYZ12LE;
        let pass = SwsPass {
            kind: PassKind::Xyz2Rgb,
            backend: 0,
            format: AV_PIX_FMT_RGB48LE,
            lines: 2,
            slice_h: 2,
            num_slices: 1,
            input: None,
            output: Rc::new(RefCell::new(SwsPassBuffer::default())),
            setup_legacy: false,
            priv_: Some(Box::new(c)),
        };
        let w = 4usize;
        let h = 2usize;
        let stride = (w * 6) as i32;
        let mut in_ = SwsFrame::default();
        in_.format = fmt::AV_PIX_FMT_XYZ12LE;
        in_.width = w as i32;
        in_.height = h as i32;
        in_.linesize[0] = stride;
        let mut data = vec![0u8; (stride * h as i32) as usize];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (i * 37 + 11) as u8;
        }
        in_.data[0] = Some(Rc::new(RefCell::new(data)));
        let mut mid = SwsFrame::default();
        mid.format = AV_PIX_FMT_RGB48LE;
        mid.width = w as i32;
        mid.height = h as i32;
        mid.linesize[0] = stride;
        mid.data[0] = Some(Rc::new(RefCell::new(vec![0u8; (stride * h as i32) as usize])));
        run_pass(PassKind::Xyz2Rgb, &mut mid, &in_, 0, h as i32, &pass);

        let mut c2 = SwsInternal::default();
        c2.dst_xyz = true;
        c2.opts.dst_format = fmt::AV_PIX_FMT_XYZ12LE;
        let pass2 = SwsPass {
            kind: PassKind::Rgb2Xyz,
            backend: 0,
            format: fmt::AV_PIX_FMT_XYZ12LE,
            lines: 2,
            slice_h: 2,
            num_slices: 1,
            input: None,
            output: Rc::new(RefCell::new(SwsPassBuffer::default())),
            setup_legacy: false,
            priv_: Some(Box::new(c2)),
        };
        let mut out = SwsFrame::default();
        out.format = fmt::AV_PIX_FMT_XYZ12LE;
        out.width = w as i32;
        out.height = h as i32;
        out.linesize[0] = stride;
        out.data[0] = Some(Rc::new(RefCell::new(vec![0u8; (stride * h as i32) as usize])));
        run_pass(PassKind::Rgb2Xyz, &mut out, &mid, 0, h as i32, &pass2);

        // Reference: call the kernels directly on the same input.
        let src = in_.data[0].as_ref().unwrap().borrow();
        let mut ref_mid = vec![0u8; src.len()];
        xyz::xyz12_to_rgb48(&src, stride as usize, &mut ref_mid, stride as usize, w, h, false);
        let mid_buf = mid.data[0].as_ref().unwrap().borrow();
        assert_eq!(&*mid_buf, &ref_mid[..], "xyz2rgb pass mismatch");
        let mut ref_out = vec![0u8; src.len()];
        xyz::rgb48_to_xyz12(&ref_mid, stride as usize, &mut ref_out, stride as usize, w, h, false);
        let out_buf = out.data[0].as_ref().unwrap().borrow();
        assert_eq!(&*out_buf, &ref_out[..], "rgb2xyz pass mismatch");
    }

    #[test]
    fn graph_legacy_conversions() {
        // The graph's legacy backend must agree with the crate's public
        // sws_scale_frame for a few representative conversions.
        let cases = [
            (AV_PIX_FMT_YUV420P, AV_PIX_FMT_RGB24, 16, 12, 16, 12, 4),
            (AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 16, 12, 20, 18, 4),
            (AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, 16, 12, 16, 12, 4),
            (AV_PIX_FMT_YUVA420P, AV_PIX_FMT_RGB24, 16, 12, 16, 12, 4),
        ];
        for (sf, df, sw, sh, dw, dh, flags) in cases {
            let ctx = ctx_for(sf, df, sw, sh, dw, dh, flags);
            let src_fmt = fmt_for(sf, sw, sh);
            let dst_fmt = fmt_for(df, dw, dh);
            let mut graph = ff_sws_graph_alloc();
            assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), 0, "{sf}->{df}");
            let mut src = zero_avframe(sf, sw, sh);
            fill_avframe(&mut src, 3);
            let mut dst = zero_avframe(df, dw, dh);
            assert_eq!(ff_sws_graph_run(&mut graph, &mut dst, &src), 0, "{sf}->{df}");

            let pubctx = crate::scale::SwsContext::new(sw, sh, sf, dw, dh, df, flags);
            let expect = crate::sws_scale_frame(&src, &pubctx).unwrap();
            for p in 0..4 {
                assert_eq!(dst.plane(p), expect.plane(p), "{sf}->{df} plane {p}");
            }
        }
    }

    #[test]
    fn graph_reinit_and_metadata() {
        let ctx = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 8, 8, 4);
        let src_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let dst_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let mut graph = ff_sws_graph_alloc();
        assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), 0);
        let passes = graph.passes.len();
        // Same options: reused.
        assert_eq!(ff_sws_graph_reinit(&mut graph, &ctx, &dst_fmt, &src_fmt), 0);
        assert_eq!(graph.passes.len(), passes);
        // Different size: rebuilt.
        let ctx2 = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 16, 16, 4);
        let dst_fmt2 = fmt_for(AV_PIX_FMT_YUV420P, 16, 16);
        assert_eq!(ff_sws_graph_reinit(&mut graph, &ctx2, &dst_fmt2, &src_fmt), 0);
        assert_eq!(graph.dst.width, 16);

        // Metadata update only touches the dynamic per-frame fields.
        let mut color = SwsColor {
            prim: AVCOL_PRI_BT709,
            trc: AVCOL_TRC_BT709,
            ..Default::default()
        };
        color.frame_peak = rustmpeg_util::rational::AVRational::new(1000, 1);
        color.frame_avg = rustmpeg_util::rational::AVRational::new(500, 1);
        ff_sws_graph_update_metadata(&mut graph, Some(&color));
        assert_eq!(graph.src.color.frame_peak, color.frame_peak);
        assert_eq!(graph.src.color.frame_avg, color.frame_avg);
        ff_sws_graph_update_metadata(&mut graph, None);
    }

    #[test]
    fn graph_aligned_width() {
        let mut graph = SwsGraph::default();
        graph.num_threads = 1;
        let mut p = None;
        assert_eq!(
            ff_sws_graph_add_pass(&mut graph, AV_PIX_FMT_YUV420P, 8, 8, None, 0, 1,
                PassKind::Copy, false, None, &mut p),
            0
        );
        assert_eq!(ff_sws_pass_aligned_width(graph.passes.get(p.unwrap()), 7), 7);
        // width_align defaults to 1.
        assert_eq!(graph.passes[p.unwrap()].output.borrow().width_align, 1);
    }

    #[test]
    fn graph_init_twice_errors() {
        let ctx = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 8, 8, 4);
        let src_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let dst_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let mut graph = ff_sws_graph_alloc();
        assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), 0);
        assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), EINVAL);
        ff_sws_graph_free(&mut graph);
        assert!(!graph.initialized);
        assert!(graph.passes.is_empty());
    }

    #[test]
    fn graph_range_add() {
        let mut rl = crate::internal::RangeList::default();
        assert_eq!(crate::internal::ff_range_add(&mut rl, 0, 4), 0);
        assert_eq!(crate::internal::ff_range_add(&mut rl, 4, 4), 0);
        assert_eq!(rl.nb_ranges, 1);
        assert_eq!(rl.ranges[0].len, 8);
    }

    #[test]
    fn graph_sws_graph_scale_frame_wrapper() {
        let mut graph = ff_sws_graph_alloc();
        let pubctx = crate::scale::SwsContext::new(8, 8, AV_PIX_FMT_YUV420P, 8, 8, AV_PIX_FMT_RGB24, 4);
        let mut src = zero_avframe(AV_PIX_FMT_YUV420P, 8, 8);
        fill_avframe(&mut src, 5);
        let mut dst = zero_avframe(AV_PIX_FMT_RGB24, 8, 8);
        assert_eq!(sws_graph_scale_frame(&mut graph, &pubctx, &mut dst, &src), 0);
        let expect = crate::sws_scale_frame(&src, &pubctx).unwrap();
        assert_eq!(dst.plane(0), expect.plane(0));
    }

    #[test]
    fn graph_interlaced_field() {
        // Interlaced input: the graph processes the field with doubled
        // linesizes and halved height. The noop copy writes the top field
        // (every other source row) into the first half of the output.
        let ctx = ctx_for(AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P, 8, 8, 8, 8, 4);
        let src_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let dst_fmt = fmt_for(AV_PIX_FMT_YUV420P, 8, 8);
        let mut graph = ff_sws_graph_alloc();
        assert_eq!(ff_sws_graph_init(&mut graph, &ctx, &dst_fmt, &src_fmt), 0);
        let mut src = zero_avframe(AV_PIX_FMT_YUV420P, 8, 8);
        src.flags |= rustmpeg_util::frame::frame_flag::INTERLACED;
        fill_avframe(&mut src, 9);
        let mut dst = zero_avframe(AV_PIX_FMT_YUV420P, 8, 8);
        assert_eq!(ff_sws_graph_run(&mut graph, &mut dst, &src), 0);
        // Luma: output row y is source row 2*y for y < 4, zero afterwards.
        let src_plane = src.plane(0);
        let dst_plane = dst.plane(0);
        let src_stride = src.linesize[0] as usize;
        let dst_stride = dst.linesize[0] as usize;
        for y in 0..8 {
            for x in 0..8 {
                let expected = if y < 4 {
                    src_plane[(2 * y) * src_stride + x]
                } else {
                    0
                };
                assert_eq!(dst_plane[y * dst_stride + x], expected, "row {y} col {x}");
            }
        }
    }

    #[test]
    fn graph_default_context_values() {
        let c = SwsContext::default();
        assert_eq!(c.dither, crate::internal::SWS_DITHER_AUTO);
        assert_eq!(c.alpha_blend, 0);
        assert_eq!(c.intent, SWS_INTENT_PERCEPTUAL);
        assert_eq!(c.scaler, 0);
        assert_eq!(c.scaler_sub, 0);
        assert_eq!(c.backends, 0);
        assert_eq!(c.src_format, -1);
        assert_eq!(c.dst_format, -1);
        assert_eq!(c.src_v_chr_pos, -513);
    }
}