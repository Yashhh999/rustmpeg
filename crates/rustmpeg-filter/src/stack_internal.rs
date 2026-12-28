//! `libavfilter/stack_internal.c` + `stack_internal.h` (FFmpeg release/9.1)
//! — the hardware-accelerator-agnostic core of the `hstack` / `vstack` /
//! `xstack` filter family, shared by `vf_stack_vaapi.c` and
//! `vf_stack_qsv.c` (which `#include` the C fragment textually).
//!
//! The fragment provides the mode dispatch (`stack_init`), the output-link
//! configuration (`config_comm_output`: horizontal / vertical / fixed-grid /
//! custom-layout region computation), the `FFFrameSync` wiring
//! (`init_framesync`), the teardown (`stack_uninit`) and the activation
//! forwarder (`stack_activate`), plus the `STACK_COMMON_OPTS` /
//! `DEFINE_HSTACK_OPTIONS` / `DEFINE_VSTACK_OPTIONS` / `DEFINE_XSTACK_OPTIONS`
//! option tables.  The per-API filter descriptors (`DEFINE_STACK_FILTER`)
//! and the `process_frame` / `config_output` / `HWContext` /
//! `StackHWContext` / `HSTACK_NAME` / `VSTACK_NAME` / `XSTACK_NAME` pieces
//! live in the including translation unit (the VA-API / QSV ports).
//!
//! # Mapping onto the local filter model
//!
//! The port targets [`crate::avfilter`] (the crate's literal libavfilter
//! internal model: `AVFilterContext`/`AVFilterLink` behind `Rc<RefCell<_>>`)
//! and [`crate::framesync`] (the canonical `framesync.c` port).
//!
//! * The C fragment is textually `#include`d twice with different
//!   `HWContext` / `StackHWContext` / `*_NAME` macros.  Rust cannot include
//!   textually, so the per-API names are passed to [`stack_init`] as a
//!   [`StackNames`] triple (C: the `HSTACK_NAME` / `VSTACK_NAME` /
//!   `XSTACK_NAME` macros) and the `process_frame` callback (C: the
//!   includer's static, referenced by `init_framesync`) is a parameter of
//!   [`init_framesync`] and [`config_comm_output`].
//! * `StackBaseContext` is stored in `avctx->priv` as
//!   `Rc<RefCell<StackBaseContext>>` (the same private-data trick as
//!   `f_streamselect.rs`); [`stack_base_context`] /
//!   [`stack_set_private`] are the canonical constructor / installer and
//!   the private `stack_base` helper is the downcast accessor the functions
//!   use (C: `StackBaseContext *sctx = avctx->priv;`).
//! * The C struct begins with `HWContext hwctx; /**< must be the first
//!   field */` so that `avctx->priv`, `sctx` and the hardware context alias
//!   one address.  The Rust struct omits the leading hardware embed (the
//!   VA-API / QSV ports keep their hardware context in their own private
//!   struct and share the [`StackBaseContext`] handle); this is the only
//!   structural divergence and it makes the `AVOption.offset` values
//!   differ from C (same documented divergence as `framesync.rs`).
//! * `FFFrameSync` is inline (C-faithful).  `fs.opaque` (C: raw
//!   `sctx->fs.opaque = sctx` self-pointer) holds the strong
//!   `Rc<RefCell<StackBaseContext>>` handle itself as the `Rc<dyn Any>`
//!   pointee (downcast with
//!   `opaque.downcast_ref::<Rc<RefCell<StackBaseContext>>>()`);
//!   [`stack_uninit`] clears it to break the ownership cycle, mirroring the
//!   C lifetime where the raw pointer dangles after the context is freed.
//! * `StackItemRegion *regions` (C: `av_calloc`'d array, `av_freep`'d) is a
//!   `Vec<StackItemRegion>`; `av_freep` maps to `Vec::clear` (the
//!   NULL-ness observable in the C oracle is the empty/non-empty
//!   distinction).
//!
//! # Integer exactness
//!
//! * `av_rescale(height, w, h)` returns `i64`; the C assignments to `int`
//!   region fields and the `width += av_rescale(...)` accumulation truncate
//!   to `i32` (gcc `-fwrapv`).  The accumulation is ported as
//!   `(w as i64).wrapping_add(r) as i32` — the int64 add followed by the
//!   int truncation, exactly like C (truncation is a ring homomorphism, so
//!   this equals `w.wrapping_add(r as i32)` for all inputs, including the
//!   `i64::MIN` overflow sentinel of `av_rescale`).
//! * Grid `width = ow * nb_grid_columns`, `ypos += oh`, `xpos += ow` and
//!   the layout `xpos + ow` / `FFMAX` accumulations wrap with
//!   `wrapping_*` (C `-fwrapv`).
//! * `stack_init`'s `nb_inputs = nb_grid_rows * nb_grid_columns` wraps.
//! * The layout parser uses the libc `sscanf(arg, "w%d" / "h%d" / "%d")`
//!   semantics through the glibc-exact helper [`scan_int`] (see there).
//!
//! # Documented limits
//!
//! * Allocation failures (`av_asprintf` / `av_calloc` / `av_strdup`) are not
//!   modelled (Rust `format!` / `Vec` are infallible); the C `ENOMEM`
//!   return for a failed `av_asprintf("input%d")` is unreachable.
//! * `av_assert0(strcmp(filter->name, XSTACK_NAME) == 0)` is a Rust
//!   `assert_eq!` (always-on upstream).
//! * `fillcolor_str == None` (C `NULL`) would segfault upstream
//!   (`strcmp(NULL, "none")`); the Rust port panics on the
//!   `expect("fillcolor_str")`.  The option default is `"none"`.
//! * `av_parse_color` writes `rgba[3] = 255` into the caller's buffer
//!   before *any* failure return; the rustmpeg-util port builds the RGBA
//!   locally and does not write on error, so [`stack_init`] replicates the
//!   `fillcolor[3] = 255` side effect explicitly.  The rustmpeg-util port
//!   also drops `av_parse_color`'s log messages and rejects the
//!   nondeterministic `random` / `bikeshed` colors (upstream uses
//!   `av_get_random_seed()`); those divergences are crate-wide, not
//!   specific to this file.
//! * The per-API `FFFilter` descriptors (`ff_vf_hstack_vaapi` etc.) are
//!   assembled by the VA-API / QSV ports (they wrap [`stack_init`] /
//!   [`stack_uninit`] with their hardware allocations and supply the pixel
//!   format list); this module provides the option tables and the shared
//!   functions only.
//! * Re-initialisation (`stack_init` / `init_framesync` called twice) is
//!   not guarded, exactly like upstream.

use std::any::Any;
use std::cell::RefCell;
use std::rc::{Rc, Weak};

use rustmpeg_util::avstring::av_strtok;
use rustmpeg_util::error::averror;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR, AV_LOG_VERBOSE};
use rustmpeg_util::mathematics::av_rescale;
use rustmpeg_util::opt::{
    av_parse_color, av_parse_video_size, AVOption, AVOptionType, OptDefaultValue,
    AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM,
};
use rustmpeg_util::rational::AVRational;

use crate::avfilter::{
    ff_append_inpad_free_name, AVFilterPad, AVMEDIA_TYPE_VIDEO, FilterContextRef, FilterLinkRef,
};
use crate::framesync::{
    ff_framesync_activate, ff_framesync_configure, ff_framesync_init, ff_framesync_uninit,
    EXT_INFINITY, EXT_STOP, FFFrameSync,
};

/// `AVERROR(EINVAL)`.
const EINVAL: i32 = averror(22);

// ============================================================ stack enums

/// `enum { STACK_H, STACK_V, STACK_X }` (stack_internal.h).
pub const STACK_H: i32 = 0;
/// `enum { STACK_H, STACK_V, STACK_X }` (stack_internal.h).
pub const STACK_V: i32 = 1;
/// `enum { STACK_H, STACK_V, STACK_X }` (stack_internal.h).
pub const STACK_X: i32 = 2;

// ============================================================ StackItemRegion

/// `StackItemRegion` (stack_internal.h).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StackItemRegion {
    /// `int x`.
    pub x: i32,
    /// `int y`.
    pub y: i32,
    /// `int width`.
    pub width: i32,
    /// `int height`.
    pub height: i32,
}

// ============================================================ StackBaseContext

/// `StackBaseContext` (stack_internal.h).
///
/// Field order matches upstream after the leading `HWContext hwctx` embed
/// (omitted; see the module docs).
#[derive(Debug, Default)]
pub struct StackBaseContext {
    /// `FFFrameSync fs`.
    pub fs: FFFrameSync,
    /// `int mode` (`STACK_*`).
    pub mode: i32,
    /// `uint8_t fillcolor[4]`.
    pub fillcolor: [u8; 4],
    /// `int fillcolor_enable`.
    pub fillcolor_enable: i32,
    /// `StackItemRegion *regions` (C heap array; Rust `Vec`).
    pub regions: Vec<StackItemRegion>,
    // ---- options
    /// `int nb_inputs`.
    pub nb_inputs: i32,
    /// `int shortest`.
    pub shortest: i32,
    /// `int tile_width`.
    pub tile_width: i32,
    /// `int tile_height`.
    pub tile_height: i32,
    /// `int nb_grid_columns`.
    pub nb_grid_columns: i32,
    /// `int nb_grid_rows`.
    pub nb_grid_rows: i32,
    /// `char *layout`.
    pub layout: Option<String>,
    /// `char *fillcolor_str`.
    pub fillcolor_str: Option<String>,
}

/// The per-API filter names (C: the `HSTACK_NAME` / `VSTACK_NAME` /
/// `XSTACK_NAME` macros defined by the including `vf_stack_vaapi.c` /
/// `vf_stack_qsv.c` before `#include "stack_internal.h"`).
#[derive(Clone, Copy, Debug)]
pub struct StackNames {
    /// `HSTACK_NAME`.
    pub hstack: &'static str,
    /// `VSTACK_NAME`.
    pub vstack: &'static str,
    /// `XSTACK_NAME`.
    pub xstack: &'static str,
}

/// The VA-API instantiation of the fragment (`vf_stack_vaapi.c`).
pub const STACK_NAMES_VAAPI: StackNames = StackNames {
    hstack: "hstack_vaapi",
    vstack: "vstack_vaapi",
    xstack: "xstack_vaapi",
};

/// The QSV instantiation of the fragment (`vf_stack_qsv.c`).
pub const STACK_NAMES_QSV: StackNames = StackNames {
    hstack: "hstack_qsv",
    vstack: "vstack_qsv",
    xstack: "xstack_qsv",
};

// ============================================================ priv accessors

/// Allocate the canonical [`StackBaseContext`] private object.
///
/// The caller stores it in `avctx->priv` with [`stack_set_private`] (C:
/// `av_mallocz`'d private data addressed by `avctx->priv`).
#[must_use]
pub fn stack_base_context() -> Rc<RefCell<StackBaseContext>> {
    Rc::new(RefCell::new(StackBaseContext::default()))
}

/// Install the private object into `avctx->priv` (C: the filter core's
/// `av_mallocz(fi->priv_size)` + option defaults).
pub fn stack_set_private(avctx: &FilterContextRef, sctx: Rc<RefCell<StackBaseContext>>) {
    avctx.borrow_mut().priv_ = Some(Box::new(sctx));
}

/// `StackBaseContext *sctx = avctx->priv;` — downcast accessor.
fn stack_base(avctx: &FilterContextRef) -> Rc<RefCell<StackBaseContext>> {
    let c = avctx.borrow();
    c.priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<StackBaseContext>>>())
        .cloned()
        .expect("stack private data")
}

/// `avctx->inputs[i]->w/h` with a short immutable borrow.
fn input_wh(avctx: &FilterContextRef, i: usize) -> (i32, i32) {
    let link = avctx
        .borrow()
        .inputs
        .get(i)
        .and_then(|l| l.clone())
        .expect("stack input link");
    let link = link.borrow();
    (link.w, link.h)
}

/// `ff_filter_link(avctx->inputs[i])->frame_rate` with a short borrow.
fn input_frame_rate(avctx: &FilterContextRef, i: usize) -> AVRational {
    let link = avctx
        .borrow()
        .inputs
        .get(i)
        .and_then(|l| l.clone())
        .expect("stack input link");
    link.borrow().frame_rate
}

// ============================================================ sscanf port

/// glibc `sscanf(token, "w%d" | "h%d" | "%d", &size) == 1`, bit-exact.
///
/// The C fragment calls the *libc* `sscanf` (not `av_sscanf`).  The crate's
/// `rustmpeg_util::avsscanf` is musl-derived and diverges from glibc on
/// negative integer overflow: `"-99999999999999999999"` yields
/// `(int)LONG_MIN == 0` in glibc (strtol saturates to `LONG_MIN`, then the
/// `int` assignment truncates) but `(int)LONG_MAX == -1` in musl.  The three
/// literal formats are therefore parsed here with glibc semantics:
///
/// * an optional literal `w` / `h` that must match the first byte exactly
///   (no whitespace skipping before a literal);
/// * `%d`: skip leading whitespace (`isspace`), optional `+`/`-` sign,
///   then a non-empty digit run (trailing bytes are ignored, like `%d`);
/// * the digit run saturates to `LONG_MAX` / `LONG_MIN` (glibc `strtol`)
///   and the `i64` is truncated to `i32` (gcc `-fwrapv` assignment);
/// * every outcome other than `1` maps to `None`: glibc returns `0` on a
///   matching failure and `EOF` on an input failure before the first
///   conversion, and the C code only tests `== 1`.
fn scan_int(token: &[u8], literal: Option<u8>) -> Option<i32> {
    let mut i = 0;
    if let Some(l) = literal {
        if token.get(i) != Some(&l) {
            return None;
        }
        i += 1;
    }
    while i < token.len()
        && matches!(token[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
    {
        i += 1;
    }
    let mut neg = false;
    if i < token.len() && (token[i] == b'+' || token[i] == b'-') {
        neg = token[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let lim = if neg {
        (i64::MAX as u64) + 1 // LONG_MIN magnitude
    } else {
        i64::MAX as u64
    };
    let mut mag: u64 = 0;
    let mut over = false;
    while i < token.len() && token[i].is_ascii_digit() {
        let d = u64::from(token[i] - b'0');
        if !over {
            if mag > (lim - d) / 10 {
                over = true;
            } else {
                mag = mag * 10 + d;
            }
        }
        i += 1;
    }
    if i == digits_start {
        return None;
    }
    let val = if over {
        if neg { i64::MIN } else { i64::MAX }
    } else if neg {
        (mag as i64).wrapping_neg()
    } else {
        mag as i64
    };
    Some(val as i32)
}

// ============================================================ init_framesync

/// `static int init_framesync(AVFilterContext *avctx)` (stack_internal.c).
///
/// `process_frame` is the including file's static callback (C: the
/// fragment is textually included, so the includer's `process_frame` is in
/// scope); it is stored in `fs.on_event` together with the private-object
/// back-pointer in `fs.opaque`.
pub fn init_framesync(
    avctx: &FilterContextRef,
    process_frame: fn(&mut FFFrameSync) -> i32,
) -> i32 {
    let sctx = stack_base(avctx);
    let nb_inputs = avctx.borrow().nb_inputs;

    let ret = {
        let mut s = sctx.borrow_mut();
        ff_framesync_init(&mut s.fs, avctx, nb_inputs)
    };
    if ret < 0 {
        return ret;
    }

    {
        let mut s = sctx.borrow_mut();
        s.fs.on_event = Some(process_frame);
        // C: sctx->fs.opaque = sctx (raw self-pointer).  Rust: the strong
        // Rc handle itself is the type-erased pointee (same idiom as the
        // crate's priv_: downcast_ref::<Rc<RefCell<StackBaseContext>>>());
        // stack_uninit clears it to break the ownership cycle (see the
        // module docs).
        s.fs.opaque = Some(Rc::new(Rc::clone(&sctx)) as Rc<dyn Any>);
    }

    let n = sctx.borrow().nb_inputs;
    for i in 0..n.max(0) as usize {
        // C: in->time_base = avctx->inputs[i]->time_base;
        let time_base = avctx
            .borrow()
            .inputs
            .get(i)
            .and_then(|l| l.clone())
            .map(|l| l.borrow().time_base)
            .expect("stack input link");
        let shortest = sctx.borrow().shortest;
        let mut s = sctx.borrow_mut();
        let inp = &mut s.fs.in_[i];
        inp.before = EXT_STOP;
        inp.after = if shortest != 0 { EXT_STOP } else { EXT_INFINITY };
        inp.sync = 1;
        inp.time_base = time_base;
    }

    let mut s = sctx.borrow_mut();
    let ret = ff_framesync_configure(&mut s.fs);
    // framesync.rs currently returns the positive POSIX errno (+22) where
    // upstream returns AVERROR(EINVAL) (-22) on the "Impossible to set time
    // base" path; normalize so the observable return code of this function
    // (and of config_comm_output) matches C.  The normalization is a no-op
    // once framesync.rs is fixed to return the AVERROR value.
    if ret == rustmpeg_util::mem::EINVAL {
        -ret
    } else {
        ret
    }
}

// ============================================================ config_comm_output

/// `static int config_comm_output(AVFilterLink *outlink)` (stack_internal.c).
///
/// Computes the per-input [`StackItemRegion`]s and the output link
/// geometry for the four layout modes (horizontal, vertical, fixed grid,
/// custom layout string), propagates the frame rate / sample aspect ratio,
/// initialises the framesync and publishes its time base.  `process_frame`
/// is forwarded to [`init_framesync`] (C: the includer's static).
pub fn config_comm_output(
    outlink: &FilterLinkRef,
    process_frame: fn(&mut FFFrameSync) -> i32,
) -> i32 {
    let avctx: FilterContextRef = {
        let ol = outlink.borrow();
        ol.src
            .as_ref()
            .and_then(Weak::upgrade)
            .expect("config_comm_output: outlink->src")
    };
    let sctx = stack_base(&avctx);
    let inlink0: FilterLinkRef = avctx
        .borrow()
        .inputs
        .first()
        .and_then(|l| l.clone())
        .expect("config_comm_output: inputs[0]");
    let (in0_w, in0_h, inl0_frame_rate, sar) = {
        let l = inlink0.borrow();
        (l.w, l.h, l.frame_rate, l.sample_aspect_ratio)
    };

    let mut width: i32;
    let mut height: i32;

    let mode = sctx.borrow().mode;
    if mode == STACK_H {
        let mut h = sctx.borrow().tile_height;
        let mut w: i32 = 0;

        if h == 0 {
            h = in0_h;
        }

        let n = sctx.borrow().nb_inputs;
        for i in 0..n.max(0) as usize {
            let (iw, ih) = input_wh(&avctx, i);
            // C: SET_OUTPUT_REGION(region, width, 0,
            //     av_rescale(height, inlink->w, inlink->h), height);
            //     width += av_rescale(height, inlink->w, inlink->h);
            let r = av_rescale(i64::from(h), i64::from(iw), i64::from(ih));
            let mut s = sctx.borrow_mut();
            s.regions[i] = StackItemRegion {
                x: w,
                y: 0,
                width: r as i32,
                height: h,
            };
            w = (i64::from(w)).wrapping_add(r) as i32;
        }
        width = w;
        height = h;
    } else if mode == STACK_V {
        let mut w = sctx.borrow().tile_width;
        let mut h: i32 = 0;

        if w == 0 {
            w = in0_w;
        }

        let n = sctx.borrow().nb_inputs;
        for i in 0..n.max(0) as usize {
            let (iw, ih) = input_wh(&avctx, i);
            // C: SET_OUTPUT_REGION(region, 0, height, width,
            //     av_rescale(width, inlink->h, inlink->w));
            //     height += av_rescale(width, inlink->h, inlink->w);
            let r = av_rescale(i64::from(w), i64::from(ih), i64::from(iw));
            let mut s = sctx.borrow_mut();
            s.regions[i] = StackItemRegion {
                x: 0,
                y: h,
                width: w,
                height: r as i32,
            };
            h = (i64::from(h)).wrapping_add(r) as i32;
        }
        width = w;
        height = h;
    } else if sctx.borrow().nb_grid_rows != 0 && sctx.borrow().nb_grid_columns != 0 {
        let mut xpos: i32 = 0;
        let mut ypos: i32;
        let mut k: usize = 0;
        let (mut ow, mut oh) = {
            let s = sctx.borrow();
            (s.tile_width, s.tile_height)
        };

        if ow == 0 || oh == 0 {
            ow = in0_w;
            oh = in0_h;
        }

        let (cols, rows) = {
            let s = sctx.borrow();
            (s.nb_grid_columns, s.nb_grid_rows)
        };
        // C: column-major walk (i over columns, j over rows).
        for _ in 0..cols.max(0) {
            ypos = 0;
            for _ in 0..rows.max(0) {
                let mut s = sctx.borrow_mut();
                s.regions[k] = StackItemRegion {
                    x: xpos,
                    y: ypos,
                    width: ow,
                    height: oh,
                };
                k += 1;
                ypos = ypos.wrapping_add(oh);
            }
            xpos = xpos.wrapping_add(ow);
        }

        width = ow.wrapping_mul(cols);
        height = oh.wrapping_mul(rows);
    } else {
        // C: char *arg, *p = sctx->layout, *saveptr = NULL; ...
        let layout = sctx
            .borrow()
            .layout
            .clone()
            .expect("config_comm_output: layout");
        let n = sctx.borrow().nb_inputs;
        let layout_bytes = layout.as_bytes();
        let mut saveptr: Option<&[u8]> = None;
        let mut p: Option<&[u8]> = Some(layout_bytes);

        width = 0;
        height = 0;

        for i in 0..n.max(0) as usize {
            let (ow0, oh0) = input_wh(&avctx, i);
            let mut ow = ow0;
            let mut oh = oh0;

            // arg = av_strtok(p, "|", &saveptr)
            let arg = match av_strtok(p, b"|", &mut saveptr) {
                Some(a) => a,
                None => return EINVAL,
            };
            p = None;
            let mut saveptr2: Option<&[u8]> = None;
            let mut p2: Option<&[u8]> = Some(arg);
            let mut xpos: i32 = 0;
            let mut ypos: i32 = 0;

            for j in 0..3 {
                let arg2 = match av_strtok(p2, b"_", &mut saveptr2) {
                    Some(a) => a,
                    None => {
                        if j == 2 {
                            break;
                        } else {
                            return EINVAL;
                        }
                    }
                };
                p2 = None;
                let mut saveptr3: Option<&[u8]> = None;
                let mut p3: Option<&[u8]> = Some(arg2);

                if j == 2 {
                    // av_parse_video_size(&ow, &oh, p3)
                    let token = std::str::from_utf8(arg2)
                        .expect("config_comm_output: layout token is UTF-8");
                    match av_parse_video_size(token) {
                        Ok((w, h)) => {
                            ow = w;
                            oh = h;
                        }
                        Err(ret) => {
                            av_log(
                                None,
                                AV_LOG_ERROR,
                                &format!("Invalid size '{token}'\n"),
                            );
                            return ret;
                        }
                    }
                    break;
                }

                // while ((arg3 = av_strtok(p3, "+", &saveptr3)))
                while let Some(arg3) = av_strtok(p3, b"+", &mut saveptr3) {
                    p3 = None;
                    if let Some(size) = scan_int(arg3, Some(b'w')) {
                        if size == i as i32 || size < 0 || size >= n {
                            return EINVAL;
                        }
                        let v = sctx.borrow().regions[size as usize].width;
                        if j == 0 {
                            xpos = xpos.wrapping_add(v);
                        } else {
                            ypos = ypos.wrapping_add(v);
                        }
                    } else if let Some(size) = scan_int(arg3, Some(b'h')) {
                        if size == i as i32 || size < 0 || size >= n {
                            return EINVAL;
                        }
                        let v = sctx.borrow().regions[size as usize].height;
                        if j == 0 {
                            xpos = xpos.wrapping_add(v);
                        } else {
                            ypos = ypos.wrapping_add(v);
                        }
                    } else if let Some(size) = scan_int(arg3, None) {
                        if size < 0 {
                            return EINVAL;
                        }
                        if j == 0 {
                            xpos = xpos.wrapping_add(size);
                        } else {
                            ypos = ypos.wrapping_add(size);
                        }
                    } else {
                        return EINVAL;
                    }
                }
            }

            let mut s = sctx.borrow_mut();
            s.regions[i] = StackItemRegion {
                x: xpos,
                y: ypos,
                width: ow,
                height: oh,
            };
            // C: width = FFMAX(width, xpos + ow); height = FFMAX(height, ypos + oh);
            width = width.max(xpos.wrapping_add(ow));
            height = height.max(ypos.wrapping_add(oh));
        }
    }

    {
        let mut ol = outlink.borrow_mut();
        ol.w = width;
        ol.h = height;
        ol.frame_rate = inl0_frame_rate;
        ol.sample_aspect_ratio = sar;
    }

    let n = sctx.borrow().nb_inputs;
    let mut frame_rate = inl0_frame_rate;
    for i in 1..n.max(1) as usize {
        let ifr = input_frame_rate(&avctx, i);
        if frame_rate.num != ifr.num || frame_rate.den != ifr.den {
            av_log(
                None,
                AV_LOG_VERBOSE,
                "Video inputs have different frame rates, output will be VFR\n",
            );
            frame_rate = AVRational::new(1, 0); // av_make_q(1, 0)
            break;
        }
    }
    outlink.borrow_mut().frame_rate = frame_rate;

    let ret = init_framesync(&avctx, process_frame);
    if ret < 0 {
        return ret;
    }

    let tb = sctx.borrow().fs.time_base;
    outlink.borrow_mut().time_base = tb;

    0
}

// ============================================================ stack_init

/// `static int stack_init(AVFilterContext *avctx)` (stack_internal.c).
///
/// `names` carries the per-API filter names (C: the `HSTACK_NAME` /
/// `VSTACK_NAME` / `XSTACK_NAME` macros).  Appends the dynamic input pads
/// and allocates the zeroed region array.
pub fn stack_init(avctx: &FilterContextRef, names: &StackNames) -> i32 {
    let sctx = stack_base(avctx);
    let filter_name = avctx.borrow().filter.name;

    if filter_name == names.hstack {
        sctx.borrow_mut().mode = STACK_H;
    } else if filter_name == names.vstack {
        sctx.borrow_mut().mode = STACK_V;
    } else {
        assert_eq!(
            filter_name, names.xstack,
            "av_assert0(strcmp(avctx->filter->name, XSTACK_NAME) == 0)"
        );
        let mut s = sctx.borrow_mut();
        s.mode = STACK_X;
        let mut is_grid = s.nb_grid_rows != 0 && s.nb_grid_columns != 0;

        if s.layout.is_some() && is_grid {
            av_log(
                None,
                AV_LOG_ERROR,
                "Both layout and grid were specified. Only one is allowed.\n",
            );
            return EINVAL;
        }

        if s.layout.is_none() && !is_grid {
            if s.nb_inputs == 2 {
                s.nb_grid_rows = 1;
                s.nb_grid_columns = 2;
                is_grid = true;
            } else {
                av_log(None, AV_LOG_ERROR, "No layout or grid specified.\n");
                return EINVAL;
            }
        }

        if is_grid {
            s.nb_inputs = s.nb_grid_rows.wrapping_mul(s.nb_grid_columns);
        }

        // C: strcmp(sctx->fillcolor_str, "none") &&
        //    av_parse_color(sctx->fillcolor, sctx->fillcolor_str, -1, avctx) >= 0
        // av_parse_color writes rgba[3] = 255 into the caller's buffer before
        // any failure return; the rustmpeg-util port does not write on error,
        // so replicate the side effect (see the module docs).
        let mut fillcolor_enable = 0;
        if s.fillcolor_str.as_deref() != Some("none") {
            let fill = s.fillcolor_str.clone().expect("fillcolor_str");
            s.fillcolor[3] = 255;
            if let Ok(color) = av_parse_color(&fill) {
                s.fillcolor = color;
                fillcolor_enable = 1;
            }
        }
        s.fillcolor_enable = fillcolor_enable;
    }

    let n = sctx.borrow().nb_inputs;
    for i in 0..n.max(0) as usize {
        // C: AVFilterPad pad = { 0 }; pad.type = AVMEDIA_TYPE_VIDEO;
        //    pad.name = av_asprintf("input%d", i);
        //    if (!pad.name) return AVERROR(ENOMEM);
        //    if ((ret = ff_append_inpad_free_name(avctx, &pad)) < 0) return ret;
        let pad = AVFilterPad::new(&format!("input{i}"), AVMEDIA_TYPE_VIDEO);
        let ret = ff_append_inpad_free_name(avctx, &pad);
        if ret < 0 {
            return ret;
        }
    }

    let mut s = sctx.borrow_mut();
    // C: sctx->regions = av_calloc(sctx->nb_inputs, sizeof(*sctx->regions));
    s.regions = vec![StackItemRegion::default(); s.nb_inputs.max(0) as usize];

    0
}

// ============================================================ stack_uninit

/// `static av_cold void stack_uninit(AVFilterContext *avctx)`
/// (stack_internal.c).
pub fn stack_uninit(avctx: &FilterContextRef) {
    let sctx = stack_base(avctx);
    let mut s = sctx.borrow_mut();

    // C: av_freep(&sctx->regions);
    s.regions.clear();
    // Rust-only: drop the fs.opaque strong self-reference (C: raw pointer).
    s.fs.opaque = None;
    ff_framesync_uninit(&mut s.fs);
}

// ============================================================ stack_activate

/// `static int stack_activate(AVFilterContext *avctx)` (stack_internal.c).
pub fn stack_activate(avctx: &FilterContextRef) -> i32 {
    let sctx = stack_base(avctx);
    let mut s = sctx.borrow_mut();
    ff_framesync_activate(&mut s.fs)
}

// ============================================================ option tables

/// `STACK_COMMON_OPTS` (stack_internal.c): the `inputs` / `shortest`
/// prefix shared by the three per-API option tables.
fn stack_common_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    vec![
        AVOption::int(
            "inputs",
            "Set number of inputs",
            core::mem::offset_of!(StackBaseContext, nb_inputs),
            2,
        )
        .range(2.0, u16::MAX as f64)
        .flags_bits(flags),
        AVOption::boolean(
            "shortest",
            "Force termination when the shortest input terminates",
            core::mem::offset_of!(StackBaseContext, shortest),
            0,
        )
        .flags_bits(flags),
    ]
}

/// `DEFINE_HSTACK_OPTIONS(api)` (stack_internal.c) — the
/// `hstack_<api>_options[]` table (api-independent content).
#[must_use]
pub fn hstack_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    let mut opts = stack_common_options();
    opts.push(
        AVOption::int(
            "height",
            "Set output height (0 to use the height of input 0)",
            core::mem::offset_of!(StackBaseContext, tile_height),
            0,
        )
        .range(0.0, u16::MAX as f64)
        .flags_bits(flags),
    );
    opts
}

/// `DEFINE_VSTACK_OPTIONS(api)` (stack_internal.c) — the
/// `vstack_<api>_options[]` table (api-independent content).
#[must_use]
pub fn vstack_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    let mut opts = stack_common_options();
    opts.push(
        AVOption::int(
            "width",
            "Set output width (0 to use the width of input 0)",
            core::mem::offset_of!(StackBaseContext, tile_width),
            0,
        )
        .range(0.0, u16::MAX as f64)
        .flags_bits(flags),
    );
    opts
}

/// `DEFINE_XSTACK_OPTIONS(api)` (stack_internal.c) — the
/// `xstack_<api>_options[]` table (api-independent content).
#[must_use]
pub fn xstack_options() -> Vec<AVOption> {
    let flags = AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    let mut opts = stack_common_options();
    // C: STRING / IMAGE_SIZE options carry the explicit range 0..0 (the
    // "fill" option's omitted min/max zero-initialise to 0..0 as well).
    opts.push(
        AVOption::string(
            "layout",
            "Set custom layout",
            core::mem::offset_of!(StackBaseContext, layout),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    );
    opts.push(
        AVOption::new(
            "grid",
            "set fixed size grid layout",
            core::mem::offset_of!(StackBaseContext, nb_grid_columns),
            AVOptionType::IMAGE_SIZE,
            OptDefaultValue::Str(None),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    );
    opts.push(
        AVOption::new(
            "grid_tile_size",
            "set tile size in grid layout",
            core::mem::offset_of!(StackBaseContext, tile_width),
            AVOptionType::IMAGE_SIZE,
            OptDefaultValue::Str(None),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    );
    opts.push(
        AVOption::string(
            "fill",
            "Set the color for unused pixels",
            core::mem::offset_of!(StackBaseContext, fillcolor_str),
            Some("none"),
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    );
    opts
}
