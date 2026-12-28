//! Filter graphs to bad ASCII-art — `libavfilter/graphdump.c`
//! (FFmpeg release/9.1).
//!
//! Literal port of the three functions of `graphdump.c`:
//!
//! * [`print_link_prop`] — format the negotiated properties of one link
//!   (`[WxH num:den pixfmt]`, `[Hz samplefmt:layout]` or `?`).
//! * [`avfilter_graph_dump_to_buf`] — the box-drawing renderer.
//! * [`avfilter_graph_dump`] — the public entry point (two passes: count
//!   the length with a count-only buffer, then render into an
//!   exactly-sized buffer).
//!
//! # Literal-port notes
//!
//! * `print_link_prop()` returns `buf->len` — the *total* buffer length,
//!   not the property length (upstream quirk).  Callers pass a count-only
//!   dummy buffer to measure a property and ignore the return value when
//!   appending to the real buffer; both behaviors are preserved.
//! * The C code relies on `unsigned` wrap-around in
//!   `in_no = j - (height - nb_inputs) / 2` so that out-of-range row
//!   indices fail the `< nb_inputs` test; Rust uses `wrapping_sub` for the
//!   same effect (a plain `-` would panic in debug builds).
//! * `filter->name` and pad names are `char *` in C and may be NULL (only
//!   for contexts allocated with a NULL instance name, which would crash
//!   the C `strlen`); the Rust model uses `Option<String>` and treats a
//!   missing name as the empty string.  Likewise a NULL/dangling
//!   `src`/`dst`/pad (unreachable for a fully linked graph, where the C
//!   code would dereference NULL) degrades to empty strings / the
//!   no-link branch instead of UB.
//! * `options` is accepted but unused, exactly as in upstream 9.1.
//! * The C `avfilter_graph_dump()` returns NULL when `av_malloc` fails;
//!   Rust allocation failure aborts, so the returned [`Option`] is always
//!   [`Some`].
//! * The two upstream `static` functions are exposed `pub` so the
//!   differential oracle can drive them individually (the C harness
//!   `#include`s the verbatim `graphdump.c` for the same reason).
//! * The graph must not be mutably borrowed while dumping: every context
//!   and link is only read (`RefCell::borrow`), mirroring the C reader.

use std::cell::RefCell;
use std::rc::Weak;

use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_COUNT_ONLY};
use rustmpeg_util::pixfmt::av_pix_fmt_name;
use rustmpeg_util::samplefmt::av_get_sample_fmt_name;

use crate::avfilter::{
    AVFilterContext, AVFilterGraph, AVFilterLink, AVFilterPad, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO,
};

/// `strlen()` of the context name reached through a link's `src`/`dst`
/// weak pointer.  A dangling weak (stale C pointer would be UB) or a NULL
/// name yields the empty string.
fn weak_ctx_name(weak: &Option<Weak<RefCell<AVFilterContext>>>) -> String {
    weak.as_ref()
        .and_then(Weak::upgrade)
        .map_or_else(String::new, |ctx| {
            ctx.borrow().name.clone().unwrap_or_default()
        })
}

/// `strlen(pads[idx].name)` — out-of-range or NULL pad names yield "".
fn pad_name(pads: &[AVFilterPad], idx: usize) -> String {
    pads.get(idx).and_then(|p| p.name.clone()).unwrap_or_default()
}

/// `strlen(l->srcpad->name)`: the source context's output pad.
fn link_srcpad_name(link: &AVFilterLink) -> String {
    link.src
        .as_ref()
        .and_then(Weak::upgrade)
        .map_or_else(String::new, |ctx| {
            let c = ctx.borrow();
            pad_name(&c.output_pads, link.srcpad)
        })
}

/// `strlen(l->dstpad->name)`: the destination context's input pad.
fn link_dstpad_name(link: &AVFilterLink) -> String {
    link.dst
        .as_ref()
        .and_then(Weak::upgrade)
        .map_or_else(String::new, |ctx| {
            let c = ctx.borrow();
            pad_name(&c.input_pads, link.dstpad)
        })
}

/// `print_link_prop()` (static in upstream).
///
/// Appends the link's negotiated properties to `buf` and returns
/// `buf->len` — the *total* buffer length.  `buf == None` models the C
/// `NULL` argument: a fresh `AV_BPRINT_SIZE_COUNT_ONLY` dummy buffer is
/// used, so the return value is exactly the property length.
pub fn print_link_prop(buf: Option<&mut AVBPrint>, link: &AVFilterLink) -> u32 {
    let mut dummy_buffer = AVBPrint::default();
    let buf = match buf {
        Some(b) => b,
        None => {
            dummy_buffer.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
            &mut dummy_buffer
        }
    };
    match link.type_ {
        AVMEDIA_TYPE_VIDEO => {
            let format = av_pix_fmt_name(link.format).unwrap_or("?");
            buf.av_bprintf(format_args!(
                "[{}x{} {}:{} {}]",
                link.w,
                link.h,
                link.sample_aspect_ratio.num,
                link.sample_aspect_ratio.den,
                format
            ));
        }
        AVMEDIA_TYPE_AUDIO => {
            let format = av_get_sample_fmt_name(link.format).unwrap_or("?");
            buf.av_bprintf(format_args!("[{}Hz {}:", link.sample_rate, format));
            link.ch_layout.describe_bprint(buf);
            buf.av_bprint_chars(b']', 1);
        }
        _ => {
            buf.av_bprintf(format_args!("?"));
        }
    }
    buf.len()
}

/// `avfilter_graph_dump_to_buf()` (static in upstream).
pub fn avfilter_graph_dump_to_buf(buf: &mut AVBPrint, graph: &AVFilterGraph) {
    let nb_filters = graph.nb_filters as usize;
    for i in 0..nb_filters {
        let Some(filter) = graph.filters.get(i) else {
            break;
        };
        let fctx = filter.borrow();
        let lname = fctx.name.as_deref().unwrap_or("").len() as u32;
        let ltype = fctx.filter.name.len() as u32;
        let nb_inputs = fctx.nb_inputs;
        let nb_outputs = fctx.nb_outputs;

        let mut max_src_name = 0u32;
        let mut max_dst_name = 0u32;
        let mut max_in_name = 0u32;
        let mut max_out_name = 0u32;
        let mut max_in_fmt = 0u32;
        let mut max_out_fmt = 0u32;

        for j in 0..nb_inputs as usize {
            let Some(l) = fctx.inputs.get(j).and_then(Option::as_ref) else {
                continue;
            };
            let link = l.borrow();
            let ln = weak_ctx_name(&link.src).len() as u32
                + 1
                + link_srcpad_name(&link).len() as u32;
            max_src_name = max_src_name.max(ln);
            max_in_name = max_in_name.max(link_dstpad_name(&link).len() as u32);
            max_in_fmt = max_in_fmt.max(print_link_prop(None, &link));
        }
        for j in 0..nb_outputs as usize {
            let Some(l) = fctx.outputs.get(j).and_then(Option::as_ref) else {
                continue;
            };
            let link = l.borrow();
            let ln = weak_ctx_name(&link.dst).len() as u32
                + 1
                + link_dstpad_name(&link).len() as u32;
            max_dst_name = max_dst_name.max(ln);
            max_out_name = max_out_name.max(link_srcpad_name(&link).len() as u32);
            max_out_fmt = max_out_fmt.max(print_link_prop(None, &link));
        }

        let mut in_indent = max_src_name + max_in_name + max_in_fmt;
        in_indent += if in_indent != 0 { 4 } else { 0 };
        let width = (lname + 2).max(ltype + 4);
        let height = 2u32.max(nb_inputs).max(nb_outputs);
        buf.av_bprint_chars(b' ', in_indent);
        buf.av_bprintf(format_args!("+"));
        buf.av_bprint_chars(b'-', width);
        buf.av_bprintf(format_args!("+\n"));
        for j in 0..height {
            // unsigned wrap-around is load-bearing: see module docs.
            let in_no = j.wrapping_sub((height - nb_inputs) / 2);
            let out_no = j.wrapping_sub((height - nb_outputs) / 2);

            /* Input link */
            if in_no < nb_inputs {
                let link = fctx
                    .inputs
                    .get(in_no as usize)
                    .and_then(Option::as_ref)
                    .map(|l| l.borrow());
                match link {
                    Some(link) => {
                        let e = buf.len() + max_src_name + 2;
                        buf.av_bprintf(format_args!(
                            "{}:{}",
                            weak_ctx_name(&link.src),
                            link_srcpad_name(&link)
                        ));
                        let n = e - buf.len();
                        buf.av_bprint_chars(b'-', n);
                        let e = buf.len() + max_in_fmt + 2 + max_in_name
                            - link_dstpad_name(&link).len() as u32;
                        print_link_prop(Some(&mut *buf), &link);
                        let n = e - buf.len();
                        buf.av_bprint_chars(b'-', n);
                        buf.av_bprintf(format_args!("{}", link_dstpad_name(&link)));
                    }
                    None => buf.av_bprint_chars(b' ', in_indent),
                }
            } else {
                buf.av_bprint_chars(b' ', in_indent);
            }

            /* Filter */
            buf.av_bprintf(format_args!("|"));
            if j == (height - 2) / 2 {
                let x = (width - lname) / 2;
                let name = fctx.name.as_deref().unwrap_or("");
                buf.av_bprint_chars(b' ', x);
                buf.av_bprint_append_data(name.as_bytes());
                // C `%-*s` pads to the field width in BYTES; Rust's format
                // width counts chars, so the padding is done explicitly.
                buf.av_bprint_chars(b' ', (width - x).saturating_sub(name.len() as u32));
            } else if j == (height - 2) / 2 + 1 {
                let x = (width - ltype - 2) / 2;
                buf.av_bprint_chars(b' ', x);
                buf.av_bprintf(format_args!("({})", fctx.filter.name));
                buf.av_bprint_chars(b' ', width - ltype - 2 - x);
            } else {
                buf.av_bprint_chars(b' ', width);
            }
            buf.av_bprintf(format_args!("|"));

            /* Output link */
            if out_no < nb_outputs {
                let link = fctx
                    .outputs
                    .get(out_no as usize)
                    .and_then(Option::as_ref)
                    .map(|l| l.borrow());
                match link {
                    Some(link) => {
                        let ln = weak_ctx_name(&link.dst).len() as u32
                            + 1
                            + link_dstpad_name(&link).len() as u32;
                        let e = buf.len() + max_out_name + 2;
                        buf.av_bprintf(format_args!("{}", link_srcpad_name(&link)));
                        let n = e - buf.len();
                        buf.av_bprint_chars(b'-', n);
                        let e = buf.len() + max_out_fmt + 2 + max_dst_name - ln;
                        print_link_prop(Some(&mut *buf), &link);
                        let n = e - buf.len();
                        buf.av_bprint_chars(b'-', n);
                        buf.av_bprintf(format_args!(
                            "{}:{}",
                            weak_ctx_name(&link.dst),
                            link_dstpad_name(&link)
                        ));
                    }
                    None => {}
                }
            }
            buf.av_bprintf(format_args!("\n"));
        }
        buf.av_bprint_chars(b' ', in_indent);
        buf.av_bprintf(format_args!("+"));
        buf.av_bprint_chars(b'-', width);
        buf.av_bprintf(format_args!("+\n"));
        buf.av_bprintf(format_args!("\n"));
    }
}

/// `avfilter_graph_dump()` (public API).
///
/// Returns the ASCII-art dump of `graph`, or `None` if the C `av_malloc`
/// would have failed (unreachable in Rust: allocation failure aborts).
/// `options` is accepted but unused, exactly as in upstream 9.1.
pub fn avfilter_graph_dump(graph: &AVFilterGraph, options: Option<&str>) -> Option<String> {
    let _ = options; // unused upstream (9.1)
    let mut buf = AVBPrint::default();
    buf.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
    avfilter_graph_dump_to_buf(&mut buf, graph);
    let len = buf.len();
    let mut dump = AVBPrint::default();
    dump.av_bprint_init_for_buffer(len + 1);
    avfilter_graph_dump_to_buf(&mut dump, graph);
    let mut out: Option<String> = None;
    dump.av_bprint_finalize_string(Some(&mut out));
    out
}
