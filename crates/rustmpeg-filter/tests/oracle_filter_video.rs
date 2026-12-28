//! Oracle differential for `libavfilter/video.c` (FFmpeg release/9.1).
//!
//! The expected transcript is the exact stdout of the C harness in
//! `tests/oracle_filter_video/harness.c`, which compiles the verbatim
//! upstream `libavfilter/video.c` against the FFmpeg 9.1 source tree and
//! links against the static `libavutil.a` of the 9.1 build:
//!
//! ```text
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavutil -DHAVE_AV_CONFIG_H ... \
//!     harness.c $FF9/libavfilter/video.c \
//!     $FF9/libavutil/libavutil.a -lm -lpthread -latomic -lz
//! ./harness > transcript.txt
//! ```
//!
//! (On the swarm image `$FF9 = /home/vscode/ffmpeg9`; `sh build.sh`
//! regenerates and diffs the fixture.)
//!
//! The harness drives `ff_video_default_filterpad`,
//! `ff_default_get_video_buffer2` (explicit alignments 1..256, formats,
//! geometries, error paths, hardware-context branches),
//! `ff_default_get_video_buffer` (default alignment), `ff_null_get_video_buffer`
//! (the `link->dst->outputs[0]` indirection), `ff_hwupload_get_video_buffer`
//! (fallback and transfer paths) and `ff_get_video_buffer` (destination-pad
//! callback dispatch), plus per-link pool persistence/reinit.  Every line is
//! replayed against `rustmpeg_filter::video` and the full transcript must
//! match byte-for-byte.
//!
//! # Address-dependence policy (same as the framepool oracle)
//!
//! * `data[i] - buf[i]->data` for pool `align > 16`: the reference build's
//!   `av_malloc` returns 16-byte-aligned bases, so `FFALIGN(base, align)`
//!   depends on `base mod align`.  Both sides print the sentinel `?`.  For
//!   `align <= 16` the offset is always 0 and is compared.
//! * `REUSE` compares pool-pointer *equality* across a free, never the
//!   pointer value.
//!
//! # CPU pinning
//!
//! The reference build (`--disable-asm`) detects no SIMD flags, so
//! `av_cpu_max_align()` is 8.  Both sides call `av_force_cpu_flags(0)` to
//! make the default-alignment path deterministic on any host.
//!
//! # Hardware contexts
//!
//! No hardware device exists on the test host.  The C harness fabricates an
//! `FFHWFramesContext` whose `hw_type` is a zeroed `HWContextType` (all
//! callbacks NULL): `av_hwframe_get_buffer()` returns `ENOSYS` and
//! `av_hwframe_get_transfer_buffer()` fails through
//! `ff_frame_get_video_buffer()`'s format/size validation.  The Rust port
//! has no hw backends (its `hwcontext` registry is unpopulatable without a
//! device) and returns `EINVAL` from the same calls — both sides observe
//! `None`, so the failure/fallback paths are differentially identical.  The
//! hw *success* paths are not observable across the two models and are not
//! exercised.

#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use std::fmt::Write as _;

use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_filter::video::{
    FilterLinkInternal, ff_default_get_video_buffer, ff_default_get_video_buffer2,
    ff_get_video_buffer, ff_hwupload_get_video_buffer, ff_null_get_video_buffer,
    ff_video_default_filterpad,
};
use rustmpeg_util::cpu::{av_cpu_max_align, av_force_cpu_flags};
use rustmpeg_util::frame::{AVBuffer, AVFrame};
use rustmpeg_util::log::{AV_LOG_QUIET, av_log_set_level};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GBRP, AV_PIX_FMT_GRAY8, AV_PIX_FMT_NONE, AV_PIX_FMT_NV12, AV_PIX_FMT_PAL8,
    AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE, AV_PIX_FMT_YUVA420P,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::{AVBufferRef, av_buffer_alloc};

/// Exact stdout of the C harness (`harness.c`) linked against release/9.1
/// libavutil + the verbatim libavfilter/video.c.
const VIDEO_EXPECTED: &str = include_str!("fixtures/oracle_filter_video.txt");

// ---------------------------------------------------------------------------
// Transcript helpers (mirror the C harness's dump/print functions).
// ---------------------------------------------------------------------------

/// `dump_frame_fields()`: the deterministic frame surface.  `<off>` is the
/// numeric data offset for `align <= 16`, else the `?` sentinel.
fn dump_frame_fields(f: &AVFrame, align: i32, out: &mut String) {
    let offsets = align > 0 && align <= 16;
    let _ = write!(
        out,
        "fmt={} w={} h={} sar={}/{} cs={} cr={} am={} cl={}",
        f.format,
        f.width,
        f.height,
        f.sample_aspect_ratio.num,
        f.sample_aspect_ratio.den,
        f.colorspace,
        f.color_range,
        f.alpha_mode,
        f.chroma_location
    );
    let _ = write!(
        out,
        " ls={},{},{},{}",
        f.linesize[0], f.linesize[1], f.linesize[2], f.linesize[3]
    );
    let mut allzero = true;
    for i in 0..4 {
        let Some(b) = &f.buf[i] else {
            let _ = write!(out, " p{i}=-");
            continue;
        };
        let _ = write!(out, " p{i}={}", b.len());
        if offsets {
            let _ = write!(out, "/{}", f.data_offset[i]);
        } else {
            out.push_str("/?");
        }
        for &byte in b.as_slice() {
            if byte != 0 {
                allzero = false;
                break;
            }
        }
        if !allzero {
            break;
        }
    }
    let _ = write!(out, " zero={}", i32::from(allzero));
    if f.format == AV_PIX_FMT_PAL8 {
        if let Some(b) = &f.buf[1] {
            let off = f.data_offset[1];
            let d = &b.as_slice()[off..];
            let word = |o: usize| u32::from_ne_bytes(d[o..o + 4].try_into().unwrap());
            let _ = write!(
                out,
                " pal0={:08x} pal1={:08x} pal255={:08x}",
                word(0),
                word(4),
                word(255 * 4)
            );
        }
    }
}

fn print_buf2(
    tag: &str,
    li: &mut FilterLinkInternal,
    w: i32,
    h: i32,
    align: i32,
    out: &mut String,
) {
    let f = ff_default_get_video_buffer2(li, w, h, align);
    let _ = write!(out, "BUF2 {tag} {align} {}", i32::from(f.is_none()));
    if let Some(f) = &f {
        out.push(' ');
        dump_frame_fields(f, align, out);
    }
    out.push('\n');
    drop(f);
}

fn print_buf(tag: &str, li: &mut FilterLinkInternal, w: i32, h: i32, out: &mut String) {
    let f = ff_default_get_video_buffer(li, w, h);
    let _ = write!(out, "BUF {tag} {}", i32::from(f.is_none()));
    if let Some(f) = &f {
        out.push(' ');
        dump_frame_fields(f, av_cpu_max_align() as i32, out);
    }
    out.push('\n');
    drop(f);
}

fn print_null(
    tag: &str,
    in_li: &mut FilterLinkInternal,
    out_li: FilterLinkInternal,
    w: i32,
    h: i32,
    out: &mut String,
) {
    in_li.dst_output = Some(Box::new(out_li));
    let f = ff_null_get_video_buffer(in_li, w, h);
    let _ = write!(out, "NULL {tag} {}", i32::from(f.is_none()));
    if let Some(f) = &f {
        out.push(' ');
        dump_frame_fields(f, av_cpu_max_align() as i32, out);
    }
    out.push('\n');
    drop(f);
}

fn print_hwp(
    tag: &str,
    in_li: &mut FilterLinkInternal,
    out_li: FilterLinkInternal,
    w: i32,
    h: i32,
    out: &mut String,
) {
    in_li.dst_output = Some(Box::new(out_li));
    let f = ff_hwupload_get_video_buffer(in_li, w, h);
    let _ = write!(out, "HWP {tag} {}", i32::from(f.is_none()));
    if let Some(f) = &f {
        out.push(' ');
        dump_frame_fields(f, av_cpu_max_align() as i32, out);
    }
    out.push('\n');
    drop(f);
}

fn print_seq(
    tag: &str,
    step: i32,
    li: &mut FilterLinkInternal,
    w: i32,
    h: i32,
    align: i32,
    out: &mut String,
) {
    let f = ff_default_get_video_buffer2(li, w, h, align);
    let _ = write!(out, "SEQ {tag} {step} {align} {}", i32::from(f.is_none()));
    if let Some(f) = &f {
        out.push(' ');
        dump_frame_fields(f, align, out);
    }
    out.push('\n');
    drop(f);
}

fn print_reuse(
    tag: &str,
    li: &mut FilterLinkInternal,
    w: i32,
    h: i32,
    align: i32,
    out: &mut String,
) {
    let f1 = ff_default_get_video_buffer2(li, w, h, align);
    let p1 = f1
        .as_ref()
        .and_then(|f| f.buf[0].as_ref())
        .map(AVBuffer::data_ptr);
    drop(f1);
    let f2 = ff_default_get_video_buffer2(li, w, h, align);
    let p2 = f2
        .as_ref()
        .and_then(|f| f.buf[0].as_ref())
        .map(AVBuffer::data_ptr);
    let _ = writeln!(
        out,
        "REUSE {tag} {}",
        i32::from(p1.is_some() && p2.is_some() && p1 == p2)
    );
    drop(f2);
}

// ---------------------------------------------------------------------------
// Link construction (mirrors the C harness's LinkProps/make_li).
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn make_li(
    fmt: i32,
    w: i32,
    h: i32,
    sar_num: i32,
    sar_den: i32,
    cs: i32,
    cr: i32,
    am: i32,
    cl: i32,
) -> FilterLinkInternal {
    let mut link = Link::new(MEDIA_VIDEO);
    link.format = fmt;
    link.w = w;
    link.h = h;
    let mut li = FilterLinkInternal::new(link);
    li.sample_aspect_ratio = AVRational {
        num: sar_num,
        den: sar_den,
    };
    li.colorspace = cs;
    li.color_range = cr;
    li.alpha_mode = am;
    li.chroma_location = cl;
    li
}

/// The C harness's fabricated `AVBufferRef`: 8 zero bytes decode to
/// registry id 0, which is never registered (ids start at 1), so both
/// `av_hwframe_get_buffer` and `av_hwframe_get_transfer_buffer` return
/// `EINVAL` — the Rust analogue of the C fake context's `ENOSYS`.
fn fake_hw_frames_ctx() -> AVBufferRef {
    av_buffer_alloc(8).expect("fake hw frames context")
}

/// C `sentinel_get_buffer`: a hand-built frame that is not a pool
/// allocation.
#[allow(clippy::unnecessary_wraps)]
fn sentinel_get_buffer(_li: &mut FilterLinkInternal, _w: i32, _h: i32) -> Option<AVFrame> {
    let mut f = AVFrame::new();
    f.format = 42;
    f.width = 7;
    f.height = 9;
    f.sample_aspect_ratio = AVRational { num: 3, den: 4 };
    f.colorspace = 5;
    f.color_range = 2;
    f.alpha_mode = 1;
    f.chroma_location = 6;
    f.linesize[0] = 4;
    f.buf[0] = Some(AVBuffer::from_bytes(&[0xAA, 0xAA, 0xAA, 0xAA]));
    f.data_offset[0] = 0;
    Some(f)
}

fn null_get_buffer(_li: &mut FilterLinkInternal, _w: i32, _h: i32) -> Option<AVFrame> {
    None
}

// ---------------------------------------------------------------------------
// Replay of the C harness's main().
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn video_harness() -> String {
    let mut out = String::new();

    // The error paths log through av_log (stderr); keep the test output clean.
    av_log_set_level(AV_LOG_QUIET);
    // Pin av_cpu_max_align() to the reference build's value (8).
    av_force_cpu_flags(0);

    out.push_str("VERSION 9.1\n");
    let pad = ff_video_default_filterpad();
    let _ = writeln!(out, "PAD {} {}", pad.name, pad.media_type);
    let _ = writeln!(out, "CPUMAXALIGN {}", av_cpu_max_align());

    /* ---- BUF2: alignment sweep on yuv420p 64x48 with link properties ---- */
    {
        let aligns = [
            1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 24, 32, 48, 64, 128, 256,
        ];
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0);
        for align in aligns {
            let tag = format!("yuv420p_64x48_a{align}");
            print_buf2(&tag, &mut li, 64, 48, align, &mut out);
        }
    }

    /* ---- BUF2: formats / geometries ---- */
    {
        let mut li = make_li(AV_PIX_FMT_RGB24, 33, 17, 0, 1, 2, 0, 0, 0);
        print_buf2("rgb24_33x17_a16", &mut li, 33, 17, 16, &mut out);
        print_buf2("rgb24_33x17_a3", &mut li, 33, 17, 3, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_GRAY8, 7, 5, 0, 1, 0, 0, 0, 0);
        print_buf2("gray8_7x5_a8", &mut li, 7, 5, 8, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_NV12, 64, 48, 0, 1, 0, 0, 0, 0);
        print_buf2("nv12_64x48_a16", &mut li, 64, 48, 16, &mut out);
        print_buf2("nv12_65x49_a16", &mut li, 65, 49, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUVA420P, 32, 32, 0, 1, 0, 0, 0, 0);
        print_buf2("yuva420p_32x32_a16", &mut li, 32, 32, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P10LE, 32, 32, 0, 1, 0, 0, 0, 0);
        print_buf2("yuv420p10le_32x32_a16", &mut li, 32, 32, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_GBRP, 32, 32, 0, 1, 0, 0, 0, 0);
        print_buf2("gbrp_32x32_a16", &mut li, 32, 32, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_PAL8, 16, 16, 0, 1, 0, 0, 0, 0);
        print_buf2("pal8_16x16_a16", &mut li, 16, 16, 16, &mut out);
        print_buf2("pal8_16x16_a3", &mut li, 16, 16, 3, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 1920, 1080, 0, 1, 0, 0, 0, 0);
        print_buf2("yuv420p_1920x1080_a16", &mut li, 1920, 1080, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 1, 1, 0, 1, 0, 0, 0, 0);
        print_buf2("yuv420p_1x1_a16", &mut li, 1, 1, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 63, 47, 0, 1, 0, 0, 0, 0);
        print_buf2("yuv420p_63x47_a16", &mut li, 63, 47, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 65, 49, 0, 1, 0, 0, 0, 0);
        print_buf2("yuv420p_65x49_a16", &mut li, 65, 49, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 0, 0, 0, 0, 0);
        print_buf2("yuv420p_64x48_a16_sar0", &mut li, 64, 48, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, -3, 7, 2, 2, 1, 5);
        print_buf2("yuv420p_64x48_a16_props", &mut li, 64, 48, 16, &mut out);
    }

    /* ---- BUF2: error paths ---- */
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 0, 48, 0, 1, 0, 0, 0, 0);
        print_buf2("err_w0", &mut li, 0, 48, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 0, 0, 1, 0, 0, 0, 0);
        print_buf2("err_h0", &mut li, 64, 0, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, -1, 48, 0, 1, 0, 0, 0, 0);
        print_buf2("err_wneg", &mut li, -1, 48, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, -1, 0, 1, 0, 0, 0, 0);
        print_buf2("err_hneg", &mut li, 64, -1, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0);
        print_buf2("err_fmt_none", &mut li, 64, 48, 16, &mut out);
    }
    {
        let mut li = make_li(1000, 64, 48, 0, 1, 0, 0, 0, 0);
        print_buf2("err_fmt_1000", &mut li, 64, 48, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 100_000, 100_000, 0, 1, 0, 0, 0, 0);
        print_buf2("err_huge", &mut li, 100_000, 100_000, 16, &mut out);
    }

    /* ---- BUF2: hardware frames context branches ---- */
    {
        // hw format matches the link format -> av_hwframe_get_buffer()
        // path, which fails -> None.
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_buf2("hw_match_fail", &mut li, 64, 48, 16, &mut out);
    }
    {
        // hw format differs from the link format -> software frame pool.
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        li.hw_frames_ctx_format = Some(AV_PIX_FMT_RGB24);
        print_buf2("hw_mismatch", &mut li, 64, 48, 16, &mut out);
    }

    /* ---- BUF: default alignment (av_cpu_max_align() == 8) ---- */
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0);
        print_buf("def_yuv420p", &mut li, 64, 48, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_RGB24, 33, 17, 0, 1, 0, 0, 0, 0);
        print_buf("def_rgb24", &mut li, 33, 17, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_PAL8, 16, 16, 0, 1, 0, 0, 0, 0);
        print_buf("def_pal8", &mut li, 16, 16, &mut out);
    }

    /* ---- SEQ: per-link pool persistence / reinit ---- */
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        print_seq("reuse", 0, &mut li, 64, 48, 16, &mut out);
        print_seq("reuse", 1, &mut li, 64, 48, 16, &mut out);
        print_reuse("reuse", &mut li, 64, 48, 16, &mut out);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        print_seq("reinit", 0, &mut li, 64, 48, 16, &mut out);
        print_seq("reinit", 1, &mut li, 63, 47, 16, &mut out); // same aligned geometry
        print_seq("reinit", 2, &mut li, 32, 24, 16, &mut out); // different geometry
        print_seq("reinit", 3, &mut li, 33, 25, 8, &mut out); // different align
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        print_seq("reinit_fmt", 0, &mut li, 64, 48, 16, &mut out);
        // switch the link format behind the pool's back
        li.link.format = AV_PIX_FMT_RGB24;
        print_seq("reinit_fmt", 1, &mut li, 64, 48, 16, &mut out);
        li.link.format = AV_PIX_FMT_NONE;
        print_seq("reinit_fmt", 2, &mut li, 64, 48, 16, &mut out);
    }

    /* ---- NULL: link->dst->outputs[0] indirection ---- */
    {
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0);
        let out_li = make_li(AV_PIX_FMT_RGB24, 33, 17, 2, 3, 2, 2, 1, 5);
        print_null("null_yuv_to_rgb", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        let mut in_li = make_li(AV_PIX_FMT_RGB24, 33, 17, 0, 1, 0, 0, 0, 0);
        let out_li = make_li(AV_PIX_FMT_GRAY8, 7, 5, 0, 1, 0, 0, 0, 0);
        print_null("null_rgb_to_gray", &mut in_li, out_li, 33, 17, &mut out);
    }
    {
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        print_null("null_same", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        // output link carries a matching hw frames context: the default
        // handler takes the hw path and fails -> None.
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_null("null_out_hw", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let out_li = make_li(AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0);
        print_null("null_out_badfmt", &mut in_li, out_li, 64, 48, &mut out);
    }

    /* ---- HWP: hwupload ---- */
    {
        // no hw context anywhere -> default path on the input link
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 1, 1, 1, 1, 0, 0);
        let out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        print_hwp("hwp_nohw", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        // both links carry hw contexts -> default path on the input link,
        // which itself takes the (failing) hw path -> None.
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        in_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        in_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_selfhw", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        // transfer path: invalid frame format -> EINVAL -> None
        let mut in_li = make_li(AV_PIX_FMT_NONE, 64, 48, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_badfmt", &mut in_li, out_li, 64, 48, &mut out);
    }
    {
        // transfer path: zero width -> EINVAL -> None
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_w0", &mut in_li, out_li, 0, 48, &mut out);
    }
    {
        // transfer path: zero height -> EINVAL -> None
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_hwp("hwp_transfer_h0", &mut in_li, out_li, 64, 0, &mut out);
    }
    {
        // transfer path: oversized frame -> EINVAL -> None
        let mut in_li = make_li(AV_PIX_FMT_YUV420P, 100_000, 100_000, 0, 1, 0, 0, 0, 0);
        let mut out_li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        out_li.hw_frames_ctx = Some(fake_hw_frames_ctx());
        out_li.hw_frames_ctx_format = Some(AV_PIX_FMT_YUV420P);
        print_hwp(
            "hwp_transfer_huge",
            &mut in_li,
            out_li,
            100_000,
            100_000,
            &mut out,
        );
    }

    /* ---- GET: dstpad->get_buffer.video dispatch ---- */
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        let f = ff_get_video_buffer(&mut li, 64, 48);
        let _ = write!(out, "GET get_nocb {}", i32::from(f.is_none()));
        if let Some(f) = &f {
            out.push(' ');
            dump_frame_fields(f, av_cpu_max_align() as i32, &mut out);
        }
        out.push('\n');
        drop(f);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        li.get_buffer_video = Some(sentinel_get_buffer);
        let f = ff_get_video_buffer(&mut li, 64, 48);
        let _ = write!(out, "GET get_sentinel {}", i32::from(f.is_none()));
        if let Some(f) = &f {
            out.push(' ');
            dump_frame_fields(f, av_cpu_max_align() as i32, &mut out);
        }
        out.push('\n');
        drop(f);
    }
    {
        let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
        li.get_buffer_video = Some(null_get_buffer);
        let f = ff_get_video_buffer(&mut li, 64, 48);
        let _ = write!(out, "GET get_nullcb {}", i32::from(f.is_none()));
        if let Some(f) = &f {
            out.push(' ');
            dump_frame_fields(f, av_cpu_max_align() as i32, &mut out);
        }
        out.push('\n');
        drop(f);
    }

    // Restore the global CPU flags.  (The only other test in this binary
    // asserts alignment-independent properties, so the forced state cannot
    // affect it.)
    av_force_cpu_flags(-1);

    out
}

/// Rust-only check of the documented `dst_output == None` fallback (C would
/// dereference a NULL `link->dst->outputs[0]`, which a configured graph
/// never has): both indirection helpers fall back to the same link instead
/// of panicking.  Alignment-independent assertions only, because the
/// transcript test above pins the global CPU flags while it runs.
#[test]
fn null_dst_output_fallback() {
    let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
    let f = ff_null_get_video_buffer(&mut li, 64, 48);
    let f = f.expect("null fallback frame");
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    assert_eq!((f.width, f.height), (64, 48));

    let mut li = make_li(AV_PIX_FMT_YUV420P, 64, 48, 0, 1, 0, 0, 0, 0);
    let f = ff_hwupload_get_video_buffer(&mut li, 64, 48);
    let f = f.expect("hwupload fallback frame");
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    assert_eq!((f.width, f.height), (64, 48));
}

#[test]
fn oracle_video_c() {
    let transcript = video_harness();
    if transcript != VIDEO_EXPECTED {
        // Print a line-by-line diff for debugging.
        for (i, (a, b)) in transcript.lines().zip(VIDEO_EXPECTED.lines()).enumerate() {
            assert!(
                a == b,
                "transcript mismatch at line {}:\n  rust: {a}\n  c:    {b}",
                i + 1
            );
        }
        panic!(
            "transcript length mismatch: rust {} lines, c {} lines",
            transcript.lines().count(),
            VIDEO_EXPECTED.lines().count()
        );
    }
}
