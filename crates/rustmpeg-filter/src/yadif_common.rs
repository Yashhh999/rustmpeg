//! `libavfilter/yadif_common.c` + `libavfilter/yadif.h` (FFmpeg release/9.1)
//! — the deinterlacing frame pipeline shared by `vf_yadif.c`.
//!
//! Clean-room 1:1 port of the upstream source.  The module keeps the C
//! function names and argument order; the C `YADIFContext` is reproduced
//! field-for-field (same order) and the C pad callbacks become the crate's
//! [`crate::avfilter`] callback types:
//!
//! * [`ff_yadif_filter_frame`] — `int ff_yadif_filter_frame(AVFilterLink *,
//!   AVFrame *)` (input pad `filter_frame`).  The C function takes ownership
//!   of `frame`; the Rust port takes `&mut Option<AVFrame>` and always
//!   consumes it (stored in `next`, or dropped on the error paths), exactly
//!   like the C `av_frame_free(&frame)` / ownership transfer.
//! * [`ff_yadif_request_frame`] — `int ff_yadif_request_frame(AVFilterLink *)`
//!   (output pad `request_frame`).
//! * [`ff_yadif_config_output_common`] — `int ff_yadif_config_output_common(
//!   AVFilterLink *)` (output pad `config_props`).
//! * [`ff_yadif_uninit`] — `void ff_yadif_uninit(AVFilterContext *)`.
//! * [`ff_yadif_options`] — the `const AVOption ff_yadif_options[]` table
//!   (the `{ NULL }` terminator is the `Vec` end).
//!
//! # Private-data model (documented adaptation)
//!
//! Upstream stores the whole `YADIFContext` in `AVFilterContext.priv`
//! (`av_mallocz` + option defaults) and every function does
//! `YADIFContext *yadif = ctx->priv;`.  The crate's [`crate::avfilter`]
//! models `priv_` as `Option<Box<dyn Any>>`, so this port installs an
//! `Rc<RefCell<YADIFContext>>` handle (same trick as `f_segment.rs` /
//! `stack_internal.rs`); [`yadif_context`] is the installer and
//! [`yadif_handle`] the downcast accessor.  The `Rc<RefCell<_>>` indirection
//! also avoids the C `RefCell` double-borrow that a plain `Box<dyn Any>`
//! would cause when a function needs `ctx->outputs[0]` and `ctx->priv`
//! simultaneously.
//!
//! # Integer exactness
//!
//! * `pts`/`duration` arithmetic is `i64` and wraps with `wrapping_*`
//!   (C `-fwrapv`): `cur_pts + next_pts`, `next->pts * 2 - cur->pts`,
//!   `pts *= pts_multiplier`, `duration *= pts_multiplier`.
//! * `>>= 1` on the signed `i64` fields is an arithmetic shift, exactly like
//!   C (implementation-defined but gcc arithmetic).
//! * `av_reduce` / `av_mul_q` are the crate's bit-exact ports
//!   ([`rustmpeg_util::rational`]).
//!
//! # Documented limits
//!
//! * `YADIFContext.filter` is a Rust `fn` pointer
//!   ([`YadifFilterFn`]); the C `vf_yadif.c` `filter()` pixel routine is
//!   installed by the caller (the oracle harness installs a deterministic
//!   stub).  `filter_line` / `filter_edges` are never called by
//!   `yadif_common.c`; they are modelled as slice-taking `fn` pointers
//!   ([`YadifLineFn`]) and are `None` unless the caller sets them.
//! * `YADIFContext.temp_line` / `temp_line_size` (C `uint8_t *`) are
//!   `Option<Vec<u8>>` / `i32`; `yadif_common.c` never touches them.
//! * `YADIFContext.class` (C `const AVClass *`) is `Option<AVClass>`;
//!   `yadif_common.c` never reads it.
//! * `ff_ccfifo_init`'s C `void *log_ctx` is the `AVFilterContext *`; the
//!   crate's `CCFifo` takes `Option<&OptObject>`, so `None` is passed (the
//!   log context is only observable through `av_log_once`'s message, which
//!   is unchanged).
//! * `fixstride()`'s C `av_image_copy2(dst->data, dst->linesize, f->data,
//!   f->linesize, ...)` is replicated by [`av_image_copy2_frame`]: the
//!   crate's slice-based `av_image_copy2` cannot be handed four disjoint
//!   `&mut` views of one frame in safe Rust when the planes share a single
//!   allocation, so the C plane loop is reproduced byte-for-byte (same
//!   `av_image_get_linesize` widths, same chroma heights, same
//!   bounds-checked row copies).
//! * `av_assert0(frame)` is a Rust `expect` (always-on upstream).
//! * `YADIFContext.csp == None` (C `NULL`) would crash upstream; the Rust
//!   port treats it as zero components in `checkstride` (the C code only
//!   runs after `config_output` set `csp`).

use std::cell::RefCell;
use std::rc::Rc;

use rustmpeg_util::error::{averror, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{
    av_frame_clone, av_frame_copy_props, av_frame_move_ref, av_frame_unref, frame_flag, AVFrame,
};
use rustmpeg_util::imgutils::av_image_get_linesize;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE, AV_LOG_WARNING};
use rustmpeg_util::mem::{EINVAL, ENOMEM};
use rustmpeg_util::opt::{
    AVClass, AVOption, AVOptionType, AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM,
    OptDefaultValue,
};
use rustmpeg_util::pixdesc_data::{av_pix_fmt_desc_get, PixDesc};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PALETTE};
use rustmpeg_util::rational::{av_mul_q, av_reduce, AVRational};

use crate::avfilter::{
    ff_default_get_video_buffer, ff_filter_frame, ff_get_video_buffer, ff_request_frame,
    FilterContextRef, FilterLinkRef,
};
use crate::ccfifo::{
    ff_ccfifo_extract, ff_ccfifo_init, ff_ccfifo_inject, ff_ccfifo_uninit, CCFifo,
};

/// `AVERROR(EINVAL)`.
const EINVAL_ERR: i32 = averror(EINVAL);

/// `enum YADIFMode` (yadif.h).
pub const YADIF_MODE_SEND_FRAME: i32 = 0;
/// `enum YADIFMode`.
pub const YADIF_MODE_SEND_FIELD: i32 = 1;
/// `enum YADIFMode`.
pub const YADIF_MODE_SEND_FRAME_NOSPATIAL: i32 = 2;
/// `enum YADIFMode`.
pub const YADIF_MODE_SEND_FIELD_NOSPATIAL: i32 = 3;

/// `enum YADIFParity` (yadif.h).
pub const YADIF_PARITY_TFF: i32 = 0;
/// `enum YADIFParity`.
pub const YADIF_PARITY_BFF: i32 = 1;
/// `enum YADIFParity`.
pub const YADIF_PARITY_AUTO: i32 = -1;

/// `enum YADIFDeint` (yadif.h).
pub const YADIF_DEINT_ALL: i32 = 0;
/// `enum YADIFDeint`.
pub const YADIF_DEINT_INTERLACED: i32 = 1;

/// `enum YADIFCurrentField` (yadif.h).
pub const YADIF_FIELD_BACK_END: i32 = -1;
/// `enum YADIFCurrentField`.
pub const YADIF_FIELD_END: i32 = 0;
/// `enum YADIFCurrentField`.
pub const YADIF_FIELD_NORMAL: i32 = 1;

/// C `int (*filter)(AVFilterContext *ctx, AVFrame *dstpic, int parity, int tff)`.
pub type YadifFilterFn = fn(&FilterContextRef, &mut AVFrame, i32, i32) -> i32;

/// C `void (*filter_line)(void *dst, void *prev, void *cur, void *next,
/// int w, int prefs, int mrefs, int parity, int mode)` (and `filter_edges`).
///
/// Rust model: the four plane pointers become slices.  `yadif_common.c`
/// never invokes these; they are part of the struct for layout parity.
pub type YadifLineFn = fn(&mut [u8], &[u8], &[u8], &[u8], i32, i32, i32, i32, i32);

/// `typedef struct YADIFContext` (yadif.h), field-for-field in the C order.
pub struct YADIFContext {
    /// `const AVClass *class`.
    pub class: Option<AVClass>,
    /// `int mode` (`YADIFMode`).
    pub mode: i32,
    /// `int parity` (`YADIFParity`).
    pub parity: i32,
    /// `int deint` (`YADIFDeint`).
    pub deint: i32,
    /// `int frame_pending`.
    pub frame_pending: i32,
    /// `AVFrame *cur`.
    pub cur: Option<AVFrame>,
    /// `AVFrame *next`.
    pub next: Option<AVFrame>,
    /// `AVFrame *prev`.
    pub prev: Option<AVFrame>,
    /// `AVFrame *out`.
    pub out: Option<AVFrame>,
    /// `int (*filter)(...)`.
    pub filter: Option<YadifFilterFn>,
    /// `void (*filter_line)(...)`.
    pub filter_line: Option<YadifLineFn>,
    /// `void (*filter_edges)(...)`.
    pub filter_edges: Option<YadifLineFn>,
    /// `const AVPixFmtDescriptor *csp`.
    pub csp: Option<&'static PixDesc>,
    /// `int eof`.
    pub eof: i32,
    /// `uint8_t *temp_line`.
    pub temp_line: Option<Vec<u8>>,
    /// `int temp_line_size`.
    pub temp_line_size: i32,
    /// `CCFifo cc_fifo`.
    pub cc_fifo: CCFifo,
    /// `int current_field` (`YADIFCurrentField`).
    pub current_field: i32,
    /// `int pts_multiplier`.
    pub pts_multiplier: i32,
}

impl Default for YADIFContext {
    /// `av_mallocz(sizeof(YADIFContext))` (all fields zero).  The option
    /// defaults (`mode = 0`, `parity = -1`, `deint = 0`) are applied by the
    /// caller, exactly like `av_opt_set_defaults` upstream.
    fn default() -> Self {
        Self {
            class: None,
            mode: 0,
            parity: 0,
            deint: 0,
            frame_pending: 0,
            cur: None,
            next: None,
            prev: None,
            out: None,
            filter: None,
            filter_line: None,
            filter_edges: None,
            csp: None,
            eof: 0,
            temp_line: None,
            temp_line_size: 0,
            cc_fifo: CCFifo::default(),
            current_field: 0,
            pts_multiplier: 0,
        }
    }
}

/// Install `yadif` as `ctx->priv` (the C `av_mallocz` + option-defaults
/// state).  The C code addresses the context through `ctx->priv`; the Rust
/// port keeps an `Rc<RefCell<_>>` handle so a function can hold the private
/// data and the link/context borrows at the same time.
pub fn yadif_context(ctx: &FilterContextRef, yadif: YADIFContext) {
    ctx.borrow_mut().priv_ = Some(Box::new(Rc::new(RefCell::new(yadif))));
}

/// `YADIFContext *yadif = ctx->priv;` — downcast accessor.
#[must_use]
pub fn yadif_handle(ctx: &FilterContextRef) -> Rc<RefCell<YADIFContext>> {
    ctx.borrow()
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<YADIFContext>>>())
        .cloned()
        .unwrap_or_else(|| panic!("yadif: AVFilterContext.priv is not a YADIFContext"))
}

/// `static int return_frame(AVFilterContext *ctx, int is_second)`.
fn return_frame(ctx: &FilterContextRef, is_second: bool) -> i32 {
    let link = ctx
        .borrow()
        .outputs
        .first()
        .and_then(|l| l.clone())
        .expect("yadif: ctx->outputs[0]");
    let yadif = yadif_handle(ctx);
    let mut y = yadif.borrow_mut();
    let tff;
    if y.parity == -1 {
        let flags = y.cur.as_ref().expect("yadif: cur").flags;
        tff = if flags & frame_flag::INTERLACED != 0 {
            i32::from(flags & frame_flag::TOP_FIELD_FIRST != 0)
        } else {
            1
        };
    } else {
        tff = y.parity ^ 1;
    }

    if is_second {
        let (w, h) = {
            let l = link.borrow();
            (l.w, l.h)
        };
        let mut out = match ff_get_video_buffer(&link, w, h) {
            Some(f) => f,
            None => return averror(ENOMEM),
        };

        av_frame_copy_props(&mut out, y.cur.as_ref().expect("yadif: cur"));
        out.flags &= !frame_flag::INTERLACED;
        if y.current_field == YADIF_FIELD_BACK_END {
            y.current_field = YADIF_FIELD_END;
        }
        y.out = Some(out);
    }

    let mut out = y.out.take().expect("yadif: out");
    let filter = y.filter.expect("yadif: filter");
    let ret = filter(ctx, &mut out, tff ^ i32::from(!is_second), tff);
    if ret < 0 {
        // C: av_frame_free(&yadif->out);
        return ret;
    }

    if is_second {
        let cur_pts = y.cur.as_ref().expect("yadif: cur").pts;
        let next_pts = y.next.as_ref().expect("yadif: next").pts;

        if next_pts != AV_NOPTS_VALUE && cur_pts != AV_NOPTS_VALUE {
            out.pts = cur_pts.wrapping_add(next_pts);
            if y.pts_multiplier == 1 {
                out.pts >>= 1;
                out.duration >>= 1;
            }
        } else {
            out.pts = AV_NOPTS_VALUE;
        }
    }

    ff_ccfifo_inject(&mut y.cc_fifo, &mut out);
    let ret = ff_filter_frame(&link, out);

    y.frame_pending = i32::from((y.mode & 1) != 0 && !is_second);
    ret
}

/// `static int checkstride(YADIFContext *yadif, const AVFrame *a, const AVFrame *b)`.
fn checkstride(yadif: &YADIFContext, a: &AVFrame, b: &AVFrame) -> i32 {
    let nb_components = yadif.csp.map(|c| c.nb_components).unwrap_or(0);
    for i in 0..nb_components.max(0) as usize {
        if a.linesize[i] != b.linesize[i] {
            return 1;
        }
    }
    0
}

/// `av_image_copy2()` (imgutils.c) restricted to the active picture area.
///
/// The crate's `rustmpeg_util::hwcontext_dxva2::av_image_copy2` takes four
/// disjoint plane slices; a single `AVFrame`'s planes share one allocation
/// in the common case, so safe Rust cannot hand over four `&mut` views.
/// This helper reproduces the C plane loop byte-for-byte: the same
/// `av_image_get_linesize` widths, the same chroma heights, and the same
/// bounds-checked row copies as `image_copy_plane()`.
fn av_image_copy2_frame(dst: &mut AVFrame, src: &AVFrame) {
    let Some(desc) = av_pix_fmt_desc_get(dst.format) else {
        return;
    };
    if desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
        return;
    }
    if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
        // C copies the 1024-byte palette from data[1]; PAL8 is not in
        // vf_yadif.c's pix_fmts[], so this branch is unreachable here.
        return;
    }
    let mut planes_nb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        planes_nb = planes_nb.max(desc.comp[i].plane + 1);
    }
    for i in 0..planes_nb.max(0) as usize {
        let Ok(bytewidth) = av_image_get_linesize(dst.format, dst.width, i) else {
            continue;
        };
        if bytewidth < 0 {
            continue;
        }
        let h = if i == 1 || i == 2 {
            // AV_CEIL_RSHIFT(height, log2_chroma_h)
            ((i64::from(dst.height) + (1 << desc.log2_chroma_h) - 1)
                >> desc.log2_chroma_h) as i32
        } else {
            dst.height
        };
        let src_ls = src.linesize[i];
        let dst_ls = dst.linesize[i];
        let src_plane = src.plane(i);
        let dst_plane = dst.plane_mut(i);
        for y in 0..h.max(0) {
            let d = y as isize * dst_ls as isize;
            let s = y as isize * src_ls as isize;
            if d < 0 || s < 0 {
                continue;
            }
            let (d, s) = (d as usize, s as usize);
            let n = bytewidth as usize;
            if d + n <= dst_plane.len() && s + n <= src_plane.len() {
                dst_plane[d..d + n].copy_from_slice(&src_plane[s..s + n]);
            }
        }
    }
}

/// `static void fixstride(AVFilterLink *link, AVFrame *f)`.
fn fixstride(link: &FilterLinkRef, f: &mut AVFrame) {
    let (w, h) = (f.width, f.height);
    let mut dst = match ff_default_get_video_buffer(link, w, h) {
        Some(d) => d,
        None => return,
    };
    av_frame_copy_props(&mut dst, f);
    av_image_copy2_frame(&mut dst, f);
    av_frame_unref(f);
    av_frame_move_ref(f, &mut dst);
    // C: av_frame_free(&dst) — dst is now default-initialised (dropped).
}

/// `int ff_yadif_filter_frame(AVFilterLink *link, AVFrame *frame)`.
pub fn ff_yadif_filter_frame(link: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    let ctx = link
        .borrow()
        .dst
        .as_ref()
        .and_then(|d| d.upgrade())
        .expect("yadif: link->dst");
    let out_link = ctx
        .borrow()
        .outputs
        .first()
        .and_then(|l| l.clone())
        .expect("yadif: ctx->outputs[0]");
    let yadif = yadif_handle(&ctx);

    // av_assert0(frame);
    let mut frame = frame.take().expect("av_assert0(frame)");

    {
        let mut y = yadif.borrow_mut();
        ff_ccfifo_extract(&mut y.cc_fifo, &mut frame);
    }

    {
        let pending = yadif.borrow().frame_pending != 0;
        if pending {
            let ret = return_frame(&ctx, true);
            if ret < 0 {
                // C: av_frame_free(&frame);
                return ret;
            }
        }
    }

    {
        let mut y = yadif.borrow_mut();
        // if (yadif->prev) av_frame_free(&yadif->prev);
        y.prev = None;
        y.prev = y.cur.take();
        y.cur = y.next.take();
        y.next = Some(frame);
    }

    {
        let mut y = yadif.borrow_mut();
        if y.cur.is_none() {
            y.cur = av_frame_clone(y.next.as_ref().expect("yadif: next"));
            if y.cur.is_none() {
                return averror(ENOMEM);
            }
            y.current_field = YADIF_FIELD_END;
        }
    }

    {
        let fix_next = {
            let y = yadif.borrow();
            checkstride(
                &y,
                y.next.as_ref().expect("yadif: next"),
                y.cur.as_ref().expect("yadif: cur"),
            ) != 0
        };
        if fix_next {
            av_log(
                None,
                AV_LOG_VERBOSE,
                "Reallocating frame due to differing stride\n",
            );
            let mut y = yadif.borrow_mut();
            fixstride(link, y.next.as_mut().expect("yadif: next"));
        }
        let fix_cur = {
            let y = yadif.borrow();
            checkstride(
                &y,
                y.next.as_ref().expect("yadif: next"),
                y.cur.as_ref().expect("yadif: cur"),
            ) != 0
        };
        if fix_cur {
            let mut y = yadif.borrow_mut();
            fixstride(link, y.cur.as_mut().expect("yadif: cur"));
        }
        let fix_prev = {
            let y = yadif.borrow();
            match y.prev.as_ref() {
                Some(p) => {
                    checkstride(
                        &y,
                        y.next.as_ref().expect("yadif: next"),
                        p,
                    ) != 0
                }
                None => false,
            }
        };
        if fix_prev {
            let mut y = yadif.borrow_mut();
            fixstride(link, y.prev.as_mut().expect("yadif: prev"));
        }
        let bad = {
            let y = yadif.borrow();
            let bad_cur = checkstride(
                &y,
                y.next.as_ref().expect("yadif: next"),
                y.cur.as_ref().expect("yadif: cur"),
            ) != 0;
            let bad_prev = match y.prev.as_ref() {
                Some(p) => {
                    checkstride(
                        &y,
                        y.next.as_ref().expect("yadif: next"),
                        p,
                    ) != 0
                }
                None => false,
            };
            bad_cur || bad_prev
        };
        if bad {
            av_log(None, AV_LOG_ERROR, "Failed to reallocate frame\n");
            return -1;
        }
    }

    let deint_passthrough = {
        let y = yadif.borrow();
        if y.prev.is_none() {
            return 0;
        }
        (y.deint != 0
            && y.cur
                .as_ref()
                .expect("yadif: cur")
                .flags
                & frame_flag::INTERLACED
                == 0)
            || ctx.borrow().is_disabled != 0
            || (y.deint != 0
                && y.prev
                    .as_ref()
                    .expect("yadif: prev")
                    .flags
                    & frame_flag::INTERLACED
                    == 0
                && y.prev
                    .as_ref()
                    .expect("yadif: prev")
                    .repeat_pict
                    != 0)
            || (y.deint != 0
                && y.next
                    .as_ref()
                    .expect("yadif: next")
                    .flags
                    & frame_flag::INTERLACED
                    == 0
                && y.next
                    .as_ref()
                    .expect("yadif: next")
                    .repeat_pict
                    != 0)
    };

    if deint_passthrough {
        let mut out = {
            let y = yadif.borrow();
            match av_frame_clone(y.cur.as_ref().expect("yadif: cur")) {
                Some(f) => f,
                None => return averror(ENOMEM),
            }
        };
        {
            let mut y = yadif.borrow_mut();
            ff_ccfifo_inject(&mut y.cc_fifo, &mut out);
            y.prev = None;
            if out.pts != AV_NOPTS_VALUE {
                out.pts = out.pts.wrapping_mul(i64::from(y.pts_multiplier));
            }
            out.duration = out.duration.wrapping_mul(i64::from(y.pts_multiplier));
        }
        return ff_filter_frame(&out_link, out);
    }

    {
        let mut y = yadif.borrow_mut();
        let (w, h) = {
            let l = link.borrow();
            (l.w, l.h)
        };
        let mut out = match ff_get_video_buffer(&out_link, w, h) {
            Some(f) => f,
            None => return averror(ENOMEM),
        };

        av_frame_copy_props(&mut out, y.cur.as_ref().expect("yadif: cur"));
        out.flags &= !frame_flag::INTERLACED;

        if out.pts != AV_NOPTS_VALUE {
            out.pts = out.pts.wrapping_mul(i64::from(y.pts_multiplier));
        }
        if y.mode & 1 == 0 {
            out.duration = out.duration.wrapping_mul(i64::from(y.pts_multiplier));
        } else if y.pts_multiplier == 1 {
            out.duration >>= 1;
        }
        y.out = Some(out);
    }

    return_frame(&ctx, false)
}

/// `int ff_yadif_request_frame(AVFilterLink *link)`.
pub fn ff_yadif_request_frame(link: &FilterLinkRef) -> i32 {
    let ctx = link
        .borrow()
        .src
        .as_ref()
        .and_then(|s| s.upgrade())
        .expect("yadif: link->src");
    let yadif = yadif_handle(&ctx);

    {
        let pending = yadif.borrow().frame_pending != 0;
        if pending {
            return return_frame(&ctx, true);
        }
        let eof = yadif.borrow().eof != 0;
        if eof {
            return AVERROR_EOF;
        }
    }

    let in_link = ctx
        .borrow()
        .inputs
        .first()
        .and_then(|l| l.clone())
        .expect("yadif: ctx->inputs[0]");
    let mut ret = ff_request_frame(&in_link);

    let eof_clone = {
        let y = yadif.borrow();
        if ret == AVERROR_EOF && y.cur.is_some() {
            match av_frame_clone(y.next.as_ref().expect("yadif: next")) {
                Some(f) => Some(f),
                None => return averror(ENOMEM),
            }
        } else {
            None
        }
    };
    if let Some(mut next) = eof_clone {
        {
            let mut y = yadif.borrow_mut();
            y.current_field = YADIF_FIELD_BACK_END;
            next.pts = y
                .next
                .as_ref()
                .expect("yadif: next")
                .pts
                .wrapping_mul(2)
                .wrapping_sub(y.cur.as_ref().expect("yadif: cur").pts);
        }
        let mut next_opt = Some(next);
        ret = ff_yadif_filter_frame(&in_link, &mut next_opt);
        yadif.borrow_mut().eof = 1;
    }

    ret
}

/// `int ff_yadif_config_output_common(AVFilterLink *outlink)`.
pub fn ff_yadif_config_output_common(outlink: &FilterLinkRef) -> i32 {
    let ctx = outlink
        .borrow()
        .src
        .as_ref()
        .and_then(|s| s.upgrade())
        .expect("yadif: outlink->src");
    let in_link = ctx
        .borrow()
        .inputs
        .first()
        .and_then(|l| l.clone())
        .expect("yadif: ctx->inputs[0]");
    let yadif = yadif_handle(&ctx);
    let tb = in_link.borrow().time_base;

    // av_reduce(&outlink->time_base.num, &outlink->time_base.den,
    //           tb.num, tb.den * 2LL, INT_MAX)
    let (num, den, exact) =
        av_reduce(i64::from(tb.num), i64::from(tb.den) * 2, i64::from(i32::MAX));
    if exact != 0 {
        outlink.borrow_mut().time_base = AVRational::new(num, den);
        yadif.borrow_mut().pts_multiplier = 2;
    } else {
        av_log(None, AV_LOG_WARNING, "Cannot use exact output timebase\n");
        outlink.borrow_mut().time_base = tb;
        yadif.borrow_mut().pts_multiplier = 1;
    }

    let (w, h) = {
        let l = in_link.borrow();
        (l.w, l.h)
    };
    outlink.borrow_mut().w = w;
    outlink.borrow_mut().h = h;

    if w < 3 || h < 3 {
        av_log(
            None,
            AV_LOG_ERROR,
            "Video of less than 3 columns or lines is not supported\n",
        );
        return EINVAL_ERR;
    }

    let frame_rate = {
        let y = yadif.borrow();
        let il = in_link.borrow();
        if y.mode & 1 != 0 {
            av_mul_q(il.frame_rate, AVRational::new(2, 1))
        } else {
            il.frame_rate
        }
    };
    outlink.borrow_mut().frame_rate = frame_rate;

    let ret = {
        let mut y = yadif.borrow_mut();
        ff_ccfifo_init(&mut y.cc_fifo, frame_rate, None)
    };
    if ret < 0 {
        av_log(None, AV_LOG_ERROR, "Failure to setup CC FIFO queue\n");
        return ret;
    }

    0
}

/// `void ff_yadif_uninit(AVFilterContext *ctx)`.
pub fn ff_yadif_uninit(ctx: &FilterContextRef) {
    let yadif = yadif_handle(ctx);
    let mut y = yadif.borrow_mut();
    y.prev = None;
    y.cur = None;
    y.next = None;
    ff_ccfifo_uninit(&mut y.cc_fifo);
}

/// `#define FLAGS AV_OPT_FLAG_VIDEO_PARAM|AV_OPT_FLAG_FILTERING_PARAM`.
const FLAGS: i32 = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;

/// `#define CONST(name, help, val, u) { name, help, 0, AV_OPT_TYPE_CONST,
/// {.i64=val}, INT_MIN, INT_MAX, FLAGS, .unit = u }`.
fn const_opt(name: &str, help: &str, val: i64, unit: &str) -> AVOption {
    AVOption {
        name: name.to_string(),
        help: help.to_string(),
        offset: 0,
        type_: AVOptionType::CONST,
        default_val: OptDefaultValue::Int(val),
        min: i32::MIN as f64,
        max: i32::MAX as f64,
        flags: FLAGS,
        unit: Some(unit.to_string()),
    }
}

/// `const AVOption ff_yadif_options[]` (the `{ NULL }` terminator is the
/// `Vec` end).  Offsets are `offset_of!` on the Rust struct; they do not
/// match the C layout (same documented divergence as the other AVOption
/// tables in this crate).
#[must_use]
pub fn ff_yadif_options() -> Vec<AVOption> {
    vec![
        AVOption {
            name: "mode".to_string(),
            help: "specify the interlacing mode".to_string(),
            offset: core::mem::offset_of!(YADIFContext, mode),
            type_: AVOptionType::INT,
            default_val: OptDefaultValue::Int(i64::from(YADIF_MODE_SEND_FRAME)),
            min: 0.0,
            max: 3.0,
            flags: FLAGS,
            unit: Some("mode".to_string()),
        },
        const_opt(
            "send_frame",
            "send one frame for each frame",
            i64::from(YADIF_MODE_SEND_FRAME),
            "mode",
        ),
        const_opt(
            "send_field",
            "send one frame for each field",
            i64::from(YADIF_MODE_SEND_FIELD),
            "mode",
        ),
        const_opt(
            "send_frame_nospatial",
            "send one frame for each frame, but skip spatial interlacing check",
            i64::from(YADIF_MODE_SEND_FRAME_NOSPATIAL),
            "mode",
        ),
        const_opt(
            "send_field_nospatial",
            "send one frame for each field, but skip spatial interlacing check",
            i64::from(YADIF_MODE_SEND_FIELD_NOSPATIAL),
            "mode",
        ),
        AVOption {
            name: "parity".to_string(),
            help: "specify the assumed picture field parity".to_string(),
            offset: core::mem::offset_of!(YADIFContext, parity),
            type_: AVOptionType::INT,
            default_val: OptDefaultValue::Int(i64::from(YADIF_PARITY_AUTO)),
            min: -1.0,
            max: 1.0,
            flags: FLAGS,
            unit: Some("parity".to_string()),
        },
        const_opt(
            "tff",
            "assume top field first",
            i64::from(YADIF_PARITY_TFF),
            "parity",
        ),
        const_opt(
            "bff",
            "assume bottom field first",
            i64::from(YADIF_PARITY_BFF),
            "parity",
        ),
        const_opt(
            "auto",
            "auto detect parity",
            i64::from(YADIF_PARITY_AUTO),
            "parity",
        ),
        AVOption {
            name: "deint".to_string(),
            help: "specify which frames to deinterlace".to_string(),
            offset: core::mem::offset_of!(YADIFContext, deint),
            type_: AVOptionType::INT,
            default_val: OptDefaultValue::Int(i64::from(YADIF_DEINT_ALL)),
            min: 0.0,
            max: 1.0,
            flags: FLAGS,
            unit: Some("deint".to_string()),
        },
        const_opt(
            "all",
            "deinterlace all frames",
            i64::from(YADIF_DEINT_ALL),
            "deint",
        ),
        const_opt(
            "interlaced",
            "only deinterlace frames marked as interlaced",
            i64::from(YADIF_DEINT_INTERLACED),
            "deint",
        ),
    ]
}
