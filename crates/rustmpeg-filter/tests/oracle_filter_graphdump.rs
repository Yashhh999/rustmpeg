//! Oracle differential for `rustmpeg_filter::graphdump`
//! (`libavfilter/graphdump.c`, FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The fixture `tests/fixtures/oracle_filter_graphdump.txt` is the verbatim
//! transcript of the C harness `tests/oracle_filter_graphdump/harness.c`,
//! which `#include`s the **verbatim** upstream `libavfilter/graphdump.c`
//! (so the file-scope static functions `print_link_prop()` /
//! `avfilter_graph_dump_to_buf()` are visible) and links the release/9.1
//! static `libavfilter.a` / `libavutil.a` (`/home/vscode/ffmpeg9-inst`,
//! `--disable-asm --enable-static`, git `08fe207`):
//!
//! ```text
//! gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
//!     -I/home/vscode/ffmpeg9/libavfilter \
//!     -I/home/vscode/ffmpeg9-inst/include \
//!     -o /tmp/opencode/graphdump/harness harness.c \
//!     -L/home/vscode/ffmpeg9-inst/lib \
//!     -lavfilter -lswscale -lavformat -lavcodec -lswresample -lavutil \
//!     -pthread -lm -latomic -lz -lbz2 -lcurl -llzma
//! ./harness > ../fixtures/oracle_filter_graphdump.txt
//! ```
//!
//! The full dependency cone is required because `avfiltergraph.o` (pulled in
//! for `avfilter_graph_alloc()`) references `avfilter_get_by_name()`, which
//! drags `allfilters.o` and every registered filter into the link.  The
//! fixture was also verified byte-identical when built with
//! `-fsanitize=address,undefined` (run with `ASAN_OPTIONS=handle_segv=0` to
//! keep the sanitizer signal handler off the static FFmpeg build), so no
//! exercised path relies on upstream UB.
//!
//! This test replays the identical scenario against
//! `rustmpeg_filter::graphdump` and compares the transcript byte-for-byte.
//!
//! # Scenario coverage
//!
//! Every function of `graphdump.c` is driven: `print_link_prop()` (NULL /
//! count-only / unlimited / pre-filled buffers — the last one pins the
//! upstream quirk that the return value is the *total* buffer length, not
//! the property length), `avfilter_graph_dump_to_buf()` (count-only and
//! unlimited buffers) and `avfilter_graph_dump()` (the two-pass public
//! entry point, with `options == NULL`, `""` and a non-empty string — the
//! parameter is unused upstream).  Graphs cover: empty graph; video/audio
//! chains; 2/3/4/5-input merges; 2/3/4-output splits; 2-in-2-out; pad-less
//! filters (alone and mixed into a graph); unknown pixel/sample formats
//! (`?`); DATA and UNKNOWN media types (`?`); long/short/empty instance
//! names, type names and pad names (box centering and dash padding);
//! same-source fan-in; sample aspect ratios `0:1 1:1 25:24 -3:4 100:1`;
//! channel layouts mono / stereo / 5.1 / 7.1 / FL-only / custom
//! (native-mask fallback) / named custom (`@name`) / ambisonic orders 1
//! and 2 / ambisonic with extra channels / unspecified; a filter with a
//! video input link and an audio output link; insertion (non-topological)
//! order; and mixed pad-name lengths on the two sides of one filter.
//!
//! # Fixture format
//!
//! Line-oriented; the dump text is escaped (`\\` -> `\\\\`, `\n` -> `\\n`)
//! so every record is a single line:
//!
//! ```text
//! VER 9.1
//! SEC <name>                      section header
//! DUMP <tag> <0|1> <len>          avfilter_graph_dump() (1 = non-NULL)
//! TEXT <tag> <esc>                the dump text
//! D2B <tag> count <len>           avfilter_graph_dump_to_buf(), count-only
//! D2B <tag> real <len>            ... unlimited buffer
//! D2B <tag> text <esc>            ... the rendered text
//! PLP <tag> null <len>            print_link_prop(NULL, link)
//! PLP <tag> count <ret> <len>     print_link_prop(), count-only buffer
//! PLP <tag> real <ret> <len> <s>  ... unlimited buffer
//! PLP <tag> nonempty <ret> <len> <s>  ... pre-filled buffer (total len)
//! DONE
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop
)]

use std::fmt;

use rustmpeg_filter::avfilter::{
    avfilter_graph_alloc, avfilter_graph_alloc_filter, avfilter_graph_free, avfilter_init_str,
    avfilter_link, AVFilter, AVFilterGraphRef, AVFilterPad, FilterContextRef, FilterLinkRef,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_filter::graphdump::{
    avfilter_graph_dump, avfilter_graph_dump_to_buf, print_link_prop,
};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_COUNT_ONLY, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::frame::{
    AVChannelCustom, AVChannelLayout, AV_CHANNEL_ORDER_AMBISONIC, AV_CHANNEL_ORDER_CUSTOM,
    AV_CHANNEL_ORDER_UNSPEC,
};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_NONE, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_NONE,
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8,
};

const ORACLE: &str = include_str!("fixtures/oracle_filter_graphdump.txt");

// AV_CHAN_* enum values (libavutil/channel_layout.h); not re-exported by
// rustmpeg-util, so they are mirrored here for the custom maps.
const AV_CHAN_FRONT_LEFT: i32 = 0;
const AV_CHAN_FRONT_RIGHT: i32 = 1;
const AV_CHAN_LOW_FREQUENCY: i32 = 3;

// ---------------------------------------------------------------------------
// transcript
// ---------------------------------------------------------------------------

/// `print_escaped()`: `\\` -> `\\\\`, `\n` -> `\\n` (single-line records).
fn print_escaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out
}

struct Replay {
    out: String,
}

impl Replay {
    fn new() -> Self {
        Self { out: String::new() }
    }

    /// `P(fmt, ...)`.
    fn p(&mut self, args: fmt::Arguments<'_>) {
        self.out.push_str(&args.to_string());
        self.out.push('\n');
    }

    fn sec(&mut self, name: &str) {
        self.p(format_args!("SEC {name}"));
    }

    /// `dump_graph()`: `avfilter_graph_dump()` + the escaped TEXT record.
    fn dump_graph(&mut self, tag: &str, graph: &AVFilterGraphRef, opts: Option<&str>) {
        let g = graph.borrow();
        let d = avfilter_graph_dump(&g, opts);
        let len = d.as_ref().map_or(0, String::len);
        self.p(format_args!(
            "DUMP {tag} {} {len}",
            d.is_some() as i32
        ));
        if let Some(d) = d {
            self.p(format_args!("TEXT {tag} {}", print_escaped(&d)));
        }
    }

    /// `d2b_test()`: `avfilter_graph_dump_to_buf()` into count-only and
    /// unlimited buffers.
    fn d2b_test(&mut self, tag: &str, graph: &AVFilterGraphRef) {
        let g = graph.borrow();
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
        avfilter_graph_dump_to_buf(&mut bp, &g);
        self.p(format_args!("D2B {tag} count {}", bp.len()));

        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        avfilter_graph_dump_to_buf(&mut bp, &g);
        let mut s: Option<String> = None;
        bp.av_bprint_finalize_string(Some(&mut s));
        let s = s.unwrap_or_default();
        self.p(format_args!("D2B {tag} real {}", s.len()));
        self.p(format_args!("D2B {tag} text {}", print_escaped(&s)));
    }

    /// `plp_test()`: `print_link_prop()` with NULL / count-only / unlimited.
    fn plp_test(&mut self, tag: &str, link: &FilterLinkRef) {
        let l = link.borrow();
        let ret = print_link_prop(None, &l);
        self.p(format_args!("PLP {tag} null {ret}"));

        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_COUNT_ONLY);
        let ret = print_link_prop(Some(&mut bp), &l);
        self.p(format_args!("PLP {tag} count {ret} {}", bp.len()));

        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        let ret = print_link_prop(Some(&mut bp), &l);
        let mut s: Option<String> = None;
        bp.av_bprint_finalize_string(Some(&mut s));
        let s = s.unwrap_or_default();
        self.p(format_args!("PLP {tag} real {ret} {} {s}", s.len()));
    }

    /// `plp_nonempty_test()`: `print_link_prop()` on a pre-filled buffer.
    /// The return value is the TOTAL buffer length (upstream quirk), so it
    /// must exceed the property length by the prefix length.
    fn plp_nonempty_test(&mut self, tag: &str, link: &FilterLinkRef) {
        let l = link.borrow();
        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
        bp.av_bprintf(format_args!("PREFIX:"));
        let ret = print_link_prop(Some(&mut bp), &l);
        let mut s: Option<String> = None;
        bp.av_bprint_finalize_string(Some(&mut s));
        let s = s.unwrap_or_default();
        self.p(format_args!("PLP {tag} nonempty {ret} {} {s}", s.len()));
    }
}

// ---------------------------------------------------------------------------
// graph helpers
// ---------------------------------------------------------------------------

/// `graph_alloc()`: `avfilter_graph_alloc()` with `thread_type` zeroed (the
/// Rust port does not model the graph thread pool).
fn graph_alloc() -> AVFilterGraphRef {
    let g = avfilter_graph_alloc();
    g.borrow_mut().thread_type = 0;
    g
}

/// `addf()`: `avfilter_graph_alloc_filter()` + `avfilter_init_str(ctx, NULL)`.
fn addf(g: &AVFilterGraphRef, f: &AVFilter, name: &str) -> FilterContextRef {
    let ctx = avfilter_graph_alloc_filter(g, Some(f), Some(name)).expect("avfilter_graph_alloc_filter");
    let r = avfilter_init_str(&ctx, None);
    assert_eq!(r, 0, "avfilter_init_str");
    ctx
}

/// `linkf()`: `avfilter_link()`, asserting success.
fn linkf(src: &FilterContextRef, sp: u32, dst: &FilterContextRef, dp: u32) {
    let r = avfilter_link(src, sp, dst, dp);
    assert_eq!(r, 0, "avfilter_link");
}

/// `vprops()`: write the negotiated video link parameters.
fn vprops(link: &FilterLinkRef, fmt: i32, w: i32, h: i32, sn: i32, sd: i32) {
    let mut l = link.borrow_mut();
    l.format = fmt;
    l.w = w;
    l.h = h;
    l.sample_aspect_ratio = AVRational::new(sn, sd);
}

/// `aprops()`: write the negotiated audio link parameters.
fn aprops(link: &FilterLinkRef, fmt: i32, rate: i32, layout: &AVChannelLayout) {
    let mut l = link.borrow_mut();
    l.format = fmt;
    l.sample_rate = rate;
    l.ch_layout = layout.clone();
}

/// Free a graph exactly like the C harness' `avfilter_graph_free(&g)`.
fn free_graph(g: AVFilterGraphRef) {
    let mut opt = Some(g);
    avfilter_graph_free(&mut opt);
}

/// `ctx->outputs[i]` (an `Rc` clone, like the C pointer).
fn outl(ctx: &FilterContextRef, i: usize) -> FilterLinkRef {
    ctx.borrow().outputs[i].clone().unwrap()
}

// ---------------------------------------------------------------------------
// filter / pad / layout definitions
// ---------------------------------------------------------------------------

fn pad(name: &str, type_: i32) -> AVFilterPad {
    AVFilterPad {
        name: Some(name.to_string()),
        type_,
        ..AVFilterPad::default()
    }
}

fn pads(names: &[(&str, i32)]) -> Vec<AVFilterPad> {
    names
        .iter()
        .map(|(n, t)| pad(n, *t))
        .collect()
}

/// The static `FFFilter` tables of the C harness, as `AVFilter` values.
struct Filters {
    vsrc: AVFilter,
    vnull: AVFilter,
    vsink: AVFilter,
    asrc: AVFilter,
    anull: AVFilter,
    asink: AVFilter,
    two_in: AVFilter,
    split: AVFilter,
    three_in: AVFilter,
    one_in_three_out: AVFilter,
    two_in_two_out: AVFilter,
    four_in: AVFilter,
    four_out: AVFilter,
    five_in: AVFilter,
    nop: AVFilter,
    data: AVFilter,
    dsrc: AVFilter,
    dsnk: AVFilter,
    unk: AVFilter,
    usrc: AVFilter,
    usnk: AVFilter,
    longname: AVFilter,
    a: AVFilter,
    averylong: AVFilter,
    shortname: AVFilter,
    shortsrc: AVFilter,
    shortsnk: AVFilter,
    mix: AVFilter,
}

impl Filters {
    fn new() -> Self {
        let v = |n: &str| pads(&[(n, AVMEDIA_TYPE_VIDEO)]);
        let a = |n: &str| pads(&[(n, AVMEDIA_TYPE_AUDIO)]);
        Self {
            vsrc: AVFilter {
                name: "vsrc_filter",
                inputs: Vec::new(),
                outputs: v("default"),
                ..AVFilter::default()
            },
            vnull: AVFilter {
                name: "vnull_filter",
                inputs: v("default"),
                outputs: v("default"),
                ..AVFilter::default()
            },
            vsink: AVFilter {
                name: "vsink_filter",
                inputs: v("default"),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            asrc: AVFilter {
                name: "asrc_filter",
                inputs: Vec::new(),
                outputs: a("default"),
                ..AVFilter::default()
            },
            anull: AVFilter {
                name: "anull_filter",
                inputs: a("default"),
                outputs: a("default"),
                ..AVFilter::default()
            },
            asink: AVFilter {
                name: "asink_filter",
                inputs: a("default"),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            two_in: AVFilter {
                name: "two_in_filter",
                inputs: pads(&[("a", AVMEDIA_TYPE_VIDEO), ("b", AVMEDIA_TYPE_VIDEO)]),
                outputs: v("default"),
                ..AVFilter::default()
            },
            split: AVFilter {
                name: "split_filter",
                inputs: v("default"),
                outputs: pads(&[("x", AVMEDIA_TYPE_VIDEO), ("y", AVMEDIA_TYPE_VIDEO)]),
                ..AVFilter::default()
            },
            three_in: AVFilter {
                name: "three_in_filter",
                inputs: pads(&[
                    ("i0", AVMEDIA_TYPE_VIDEO),
                    ("i1", AVMEDIA_TYPE_VIDEO),
                    ("i2", AVMEDIA_TYPE_VIDEO),
                ]),
                outputs: v("default"),
                ..AVFilter::default()
            },
            one_in_three_out: AVFilter {
                name: "one_in_three_out_filter",
                inputs: v("default"),
                outputs: pads(&[
                    ("o0", AVMEDIA_TYPE_VIDEO),
                    ("o1", AVMEDIA_TYPE_VIDEO),
                    ("o2", AVMEDIA_TYPE_VIDEO),
                ]),
                ..AVFilter::default()
            },
            two_in_two_out: AVFilter {
                name: "two_in_two_out_filter",
                inputs: pads(&[("a", AVMEDIA_TYPE_VIDEO), ("b", AVMEDIA_TYPE_VIDEO)]),
                outputs: pads(&[("x", AVMEDIA_TYPE_VIDEO), ("y", AVMEDIA_TYPE_VIDEO)]),
                ..AVFilter::default()
            },
            four_in: AVFilter {
                name: "four_in_filter",
                inputs: pads(&[
                    ("i0", AVMEDIA_TYPE_VIDEO),
                    ("i1", AVMEDIA_TYPE_VIDEO),
                    ("i2", AVMEDIA_TYPE_VIDEO),
                    ("i3", AVMEDIA_TYPE_VIDEO),
                ]),
                outputs: v("default"),
                ..AVFilter::default()
            },
            four_out: AVFilter {
                name: "four_out_filter",
                inputs: v("default"),
                outputs: pads(&[
                    ("o0", AVMEDIA_TYPE_VIDEO),
                    ("o1", AVMEDIA_TYPE_VIDEO),
                    ("o2", AVMEDIA_TYPE_VIDEO),
                    ("o3", AVMEDIA_TYPE_VIDEO),
                ]),
                ..AVFilter::default()
            },
            five_in: AVFilter {
                name: "five_in_filter",
                inputs: pads(&[
                    ("i0", AVMEDIA_TYPE_VIDEO),
                    ("i1", AVMEDIA_TYPE_VIDEO),
                    ("i2", AVMEDIA_TYPE_VIDEO),
                    ("i3", AVMEDIA_TYPE_VIDEO),
                    ("i4", AVMEDIA_TYPE_VIDEO),
                ]),
                outputs: v("default"),
                ..AVFilter::default()
            },
            nop: AVFilter {
                name: "nop_filter",
                inputs: Vec::new(),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            data: AVFilter {
                name: "data_filter",
                inputs: pads(&[("default", AVMEDIA_TYPE_DATA)]),
                outputs: pads(&[("default", AVMEDIA_TYPE_DATA)]),
                ..AVFilter::default()
            },
            dsrc: AVFilter {
                name: "dsrc_filter",
                inputs: Vec::new(),
                outputs: pads(&[("default", AVMEDIA_TYPE_DATA)]),
                ..AVFilter::default()
            },
            dsnk: AVFilter {
                name: "dsnk_filter",
                inputs: pads(&[("default", AVMEDIA_TYPE_DATA)]),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            unk: AVFilter {
                name: "unk_filter",
                inputs: pads(&[("default", AVMEDIA_TYPE_UNKNOWN)]),
                outputs: pads(&[("default", AVMEDIA_TYPE_UNKNOWN)]),
                ..AVFilter::default()
            },
            usrc: AVFilter {
                name: "usrc_filter",
                inputs: Vec::new(),
                outputs: pads(&[("default", AVMEDIA_TYPE_UNKNOWN)]),
                ..AVFilter::default()
            },
            usnk: AVFilter {
                name: "usnk_filter",
                inputs: pads(&[("default", AVMEDIA_TYPE_UNKNOWN)]),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            longname: AVFilter {
                name: "longname_filter",
                inputs: v("a_very_long_input_pad_name"),
                outputs: v("another_extremely_long_output_pad"),
                ..AVFilter::default()
            },
            a: AVFilter {
                name: "a",
                inputs: v("default"),
                outputs: v("default"),
                ..AVFilter::default()
            },
            averylong: AVFilter {
                name: "averylongfilternamethatkeepsgoing",
                inputs: v("default"),
                outputs: v("default"),
                ..AVFilter::default()
            },
            shortname: AVFilter {
                name: "shortname_filter",
                inputs: v("short"),
                outputs: v("s"),
                ..AVFilter::default()
            },
            shortsrc: AVFilter {
                name: "shortsrc_filter",
                inputs: Vec::new(),
                outputs: v("s"),
                ..AVFilter::default()
            },
            shortsnk: AVFilter {
                name: "shortsnk_filter",
                inputs: v("short"),
                outputs: Vec::new(),
                ..AVFilter::default()
            },
            mix: AVFilter {
                name: "mix_filter",
                inputs: v("v"),
                outputs: a("a"),
                ..AVFilter::default()
            },
        }
    }
}

/// The C harness' `lay_*` statics.
struct Layouts {
    mono: AVChannelLayout,
    stereo: AVChannelLayout,
    five_one: AVChannelLayout,
    seven_one: AVChannelLayout,
    fl: AVChannelLayout,
    custom: AVChannelLayout,
    named: AVChannelLayout,
    ambi1: AVChannelLayout,
    ambi2: AVChannelLayout,
    ambi1x: AVChannelLayout,
    unspec: AVChannelLayout,
}

fn init_layouts() -> Layouts {
    Layouts {
        mono: AVChannelLayout::default_for(1),
        stereo: AVChannelLayout::default_for(2),
        five_one: AVChannelLayout::default_for(6),
        seven_one: AVChannelLayout::default_for(8),
        fl: AVChannelLayout::from_mask(0x1).expect("from_mask"),
        custom: AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            nb_channels: 3,
            mask: 0,
            map: vec![
                AVChannelCustom { id: AV_CHAN_FRONT_LEFT, name: String::new() },
                AVChannelCustom { id: AV_CHAN_FRONT_RIGHT, name: String::new() },
                AVChannelCustom { id: AV_CHAN_LOW_FREQUENCY, name: String::new() },
            ],
        },
        named: AVChannelLayout {
            order: AV_CHANNEL_ORDER_CUSTOM,
            nb_channels: 2,
            mask: 0,
            map: vec![
                AVChannelCustom { id: AV_CHAN_FRONT_LEFT, name: "foo".to_string() },
                AVChannelCustom { id: AV_CHAN_FRONT_RIGHT, name: "bar".to_string() },
            ],
        },
        ambi1: AVChannelLayout {
            order: AV_CHANNEL_ORDER_AMBISONIC,
            nb_channels: 4,
            mask: 0,
            map: Vec::new(),
        },
        ambi2: AVChannelLayout {
            order: AV_CHANNEL_ORDER_AMBISONIC,
            nb_channels: 9,
            mask: 0,
            map: Vec::new(),
        },
        ambi1x: AVChannelLayout {
            order: AV_CHANNEL_ORDER_AMBISONIC,
            nb_channels: 5,
            mask: 0x1,
            map: Vec::new(),
        },
        unspec: AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: 0,
            mask: 0,
            map: Vec::new(),
        },
    }
}

// ---------------------------------------------------------------------------
// scenarios (1:1 with the C harness)
// ---------------------------------------------------------------------------

fn test_empty(r: &mut Replay) {
    r.sec("empty");
    let g = graph_alloc();
    r.dump_graph("empty", &g, None);
    r.dump_graph("empty.opts", &g, Some("foo=bar:baz=1"));
    r.d2b_test("empty", &g);
    free_graph(g);
}

fn test_vchain(r: &mut Replay, f: &Filters) {
    r.sec("vchain");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let nul = addf(&g, &f.vnull, "nul");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 4, 3);
    vprops(&outl(&nul, 0), AV_PIX_FMT_YUV444P, 1280, 720, 1, 1);
    r.dump_graph("vchain", &g, None);
    r.d2b_test("vchain", &g);
    r.plp_test("vchain.l0", &outl(&src, 0));
    r.plp_test("vchain.l1", &outl(&nul, 0));
    r.plp_nonempty_test("vchain.l0", &outl(&src, 0));
    free_graph(g);
}

fn test_achain(r: &mut Replay, f: &Filters, l: &Layouts) {
    r.sec("achain");
    let g = graph_alloc();
    let src = addf(&g, &f.asrc, "asrc");
    let nul = addf(&g, &f.anull, "anull");
    let snk = addf(&g, &f.asink, "asnk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    aprops(&outl(&src, 0), AV_SAMPLE_FMT_S16, 48000, &l.stereo);
    aprops(&outl(&nul, 0), AV_SAMPLE_FMT_FLTP, 44100, &l.five_one);
    r.dump_graph("achain", &g, None);
    r.d2b_test("achain", &g);
    r.plp_test("achain.l0", &outl(&src, 0));
    r.plp_test("achain.l1", &outl(&nul, 0));
    r.plp_nonempty_test("achain.l1", &outl(&nul, 0));
    free_graph(g);
}

fn test_merge(r: &mut Replay, f: &Filters) {
    r.sec("merge");
    let g = graph_alloc();
    let left = addf(&g, &f.vsrc, "left");
    let right = addf(&g, &f.vsrc, "right");
    let m = addf(&g, &f.two_in, "merge");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&left, 0, &m, 0);
    linkf(&right, 0, &m, 1);
    linkf(&m, 0, &snk, 0);
    vprops(&outl(&left, 0), AV_PIX_FMT_YUV420P, 320, 240, 0, 1);
    vprops(&outl(&right, 0), AV_PIX_FMT_RGB24, 320, 240, 1, 1);
    vprops(&outl(&m, 0), AV_PIX_FMT_YUV420P, 320, 240, 0, 1);
    r.dump_graph("merge", &g, None);
    r.d2b_test("merge", &g);
    r.plp_test("merge.l0", &outl(&left, 0));
    r.plp_test("merge.l1", &outl(&right, 0));
    r.plp_test("merge.out", &outl(&m, 0));
    free_graph(g);
}

fn test_split(r: &mut Replay, f: &Filters) {
    r.sec("split");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let sp = addf(&g, &f.split, "split");
    let s1 = addf(&g, &f.vsink, "s1");
    let s2 = addf(&g, &f.vsink, "s2");
    linkf(&src, 0, &sp, 0);
    linkf(&sp, 0, &s1, 0);
    linkf(&sp, 1, &s2, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&sp, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&sp, 1), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("split", &g, None);
    r.d2b_test("split", &g);
    free_graph(g);
}

fn test_three_in(r: &mut Replay, f: &Filters) {
    r.sec("three_in");
    let g = graph_alloc();
    let s0 = addf(&g, &f.vsrc, "s0");
    let s1 = addf(&g, &f.vsrc, "s1");
    let s2 = addf(&g, &f.vsrc, "s2");
    let m = addf(&g, &f.three_in, "tri");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&s0, 0, &m, 0);
    linkf(&s1, 0, &m, 1);
    linkf(&s2, 0, &m, 2);
    linkf(&m, 0, &snk, 0);
    vprops(&outl(&s0, 0), AV_PIX_FMT_YUV420P, 16, 16, 1, 1);
    vprops(&outl(&s1, 0), AV_PIX_FMT_YUV422P, 32, 16, 1, 1);
    vprops(&outl(&s2, 0), AV_PIX_FMT_YUV444P, 48, 16, 1, 1);
    vprops(&outl(&m, 0), AV_PIX_FMT_YUV420P, 48, 16, 1, 1);
    r.dump_graph("three_in", &g, None);
    r.d2b_test("three_in", &g);
    free_graph(g);
}

fn test_one_in_three_out(r: &mut Replay, f: &Filters) {
    r.sec("one_in_three_out");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let fan = addf(&g, &f.one_in_three_out, "fan");
    let s0 = addf(&g, &f.vsink, "s0");
    let s1 = addf(&g, &f.vsink, "s1");
    let s2 = addf(&g, &f.vsink, "s2");
    linkf(&src, 0, &fan, 0);
    linkf(&fan, 0, &s0, 0);
    linkf(&fan, 1, &s1, 0);
    linkf(&fan, 2, &s2, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&fan, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&fan, 1), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&fan, 2), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("one_in_three_out", &g, None);
    r.d2b_test("one_in_three_out", &g);
    free_graph(g);
}

fn test_two_in_two_out(r: &mut Replay, f: &Filters) {
    r.sec("two_in_two_out");
    let g = graph_alloc();
    let a = addf(&g, &f.vsrc, "a");
    let b = addf(&g, &f.vsrc, "b");
    let twin = addf(&g, &f.two_in_two_out, "twin");
    let s0 = addf(&g, &f.vsink, "s0");
    let s1 = addf(&g, &f.vsink, "s1");
    linkf(&a, 0, &twin, 0);
    linkf(&b, 0, &twin, 1);
    linkf(&twin, 0, &s0, 0);
    linkf(&twin, 1, &s1, 0);
    vprops(&outl(&a, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&b, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&twin, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&twin, 1), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("two_in_two_out", &g, None);
    r.d2b_test("two_in_two_out", &g);
    free_graph(g);
}

fn test_four_in(r: &mut Replay, f: &Filters) {
    r.sec("four_in");
    let g = graph_alloc();
    let mut s = Vec::new();
    for i in 0..4 {
        s.push(addf(&g, &f.vsrc, &format!("s{i}")));
    }
    let m = addf(&g, &f.four_in, "four");
    let snk = addf(&g, &f.vsink, "snk");
    for i in 0..4 {
        linkf(&s[i], 0, &m, i as u32);
    }
    linkf(&m, 0, &snk, 0);
    for i in 0..4 {
        vprops(&outl(&s[i], 0), AV_PIX_FMT_YUV420P, 16 * (i as i32 + 1), 16, 1, 1);
    }
    vprops(&outl(&m, 0), AV_PIX_FMT_YUV420P, 64, 16, 1, 1);
    r.dump_graph("four_in", &g, None);
    r.d2b_test("four_in", &g);
    free_graph(g);
}

fn test_four_out(r: &mut Replay, f: &Filters) {
    r.sec("four_out");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let fan = addf(&g, &f.four_out, "fan4");
    let mut s = Vec::new();
    for i in 0..4 {
        s.push(addf(&g, &f.vsink, &format!("k{i}")));
    }
    linkf(&src, 0, &fan, 0);
    for i in 0..4 {
        linkf(&fan, i as u32, &s[i], 0);
    }
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    for i in 0..4 {
        vprops(&outl(&fan, i), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    }
    r.dump_graph("four_out", &g, None);
    r.d2b_test("four_out", &g);
    free_graph(g);
}

fn test_five_in(r: &mut Replay, f: &Filters) {
    r.sec("five_in");
    let g = graph_alloc();
    let mut s = Vec::new();
    for i in 0..5 {
        s.push(addf(&g, &f.vsrc, &format!("q{i}")));
    }
    let m = addf(&g, &f.five_in, "five");
    let snk = addf(&g, &f.vsink, "snk");
    for i in 0..5 {
        linkf(&s[i], 0, &m, i as u32);
    }
    linkf(&m, 0, &snk, 0);
    for i in 0..5 {
        vprops(&outl(&s[i], 0), AV_PIX_FMT_YUV420P, 8 * (i as i32 + 1), 8, 1, 1);
    }
    vprops(&outl(&m, 0), AV_PIX_FMT_YUV420P, 40, 8, 1, 1);
    r.dump_graph("five_in", &g, None);
    r.d2b_test("five_in", &g);
    free_graph(g);
}

fn test_nop(r: &mut Replay, f: &Filters) {
    r.sec("nop");
    let g = graph_alloc();
    let _nop = addf(&g, &f.nop, "nop");
    r.dump_graph("nop", &g, None);
    r.d2b_test("nop", &g);
    free_graph(g);

    // a pad-less filter mixed into a normal graph, inserted first
    let g2 = graph_alloc();
    let _n2 = addf(&g2, &f.nop, "nop");
    let src = addf(&g2, &f.vsrc, "src");
    let snk = addf(&g2, &f.vsink, "snk");
    linkf(&src, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("nop.mixed", &g2, None);
    r.d2b_test("nop.mixed", &g2);
    free_graph(g2);
}

fn test_unknown_fmt(r: &mut Replay, f: &Filters, l: &Layouts) {
    r.sec("unknown_fmt");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let nul = addf(&g, &f.vnull, "nul");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_NONE, 0, 0, 0, 0);
    vprops(&outl(&nul, 0), AV_PIX_FMT_NONE, 0, 0, 0, 0);
    r.dump_graph("unknown_fmt", &g, None);
    r.d2b_test("unknown_fmt", &g);
    r.plp_test("unknown_fmt.l0", &outl(&src, 0));
    free_graph(g);

    let g2 = graph_alloc();
    let asrc = addf(&g2, &f.asrc, "asrc");
    let anul = addf(&g2, &f.anull, "anull");
    let asnk = addf(&g2, &f.asink, "asnk");
    linkf(&asrc, 0, &anul, 0);
    linkf(&anul, 0, &asnk, 0);
    aprops(&outl(&asrc, 0), AV_SAMPLE_FMT_NONE, 0, &l.unspec);
    aprops(&outl(&anul, 0), AV_SAMPLE_FMT_NONE, 0, &l.unspec);
    r.dump_graph("unknown_fmt.audio", &g2, None);
    r.d2b_test("unknown_fmt.audio", &g2);
    r.plp_test("unknown_fmt.audio.l0", &outl(&asrc, 0));
    free_graph(g2);
}

fn test_data_type(r: &mut Replay, f: &Filters) {
    r.sec("data_type");
    let g = graph_alloc();
    let src = addf(&g, &f.dsrc, "dsrc");
    let nul = addf(&g, &f.data, "dnul");
    let snk = addf(&g, &f.dsnk, "dsnk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), 0, 0, 0, 0, 0);
    vprops(&outl(&nul, 0), 0, 0, 0, 0, 0);
    r.dump_graph("data_type", &g, None);
    r.d2b_test("data_type", &g);
    r.plp_test("data_type.l0", &outl(&src, 0));
    free_graph(g);
}

fn test_unk_type(r: &mut Replay, f: &Filters) {
    r.sec("unk_type");
    let g = graph_alloc();
    let src = addf(&g, &f.usrc, "usrc");
    let nul = addf(&g, &f.unk, "unul");
    let snk = addf(&g, &f.usnk, "usnk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), 0, 0, 0, 0, 0);
    vprops(&outl(&nul, 0), 0, 0, 0, 0, 0);
    r.dump_graph("unk_type", &g, None);
    r.d2b_test("unk_type", &g);
    r.plp_test("unk_type.l0", &outl(&src, 0));
    free_graph(g);
}

fn test_long_names(r: &mut Replay, f: &Filters) {
    r.sec("long_names");
    // long instance name + long pad names, short type name
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "s");
    let ln = addf(&g, &f.longname, "instance_with_a_rather_long_name");
    let snk = addf(&g, &f.vsink, "k");
    linkf(&src, 0, &ln, 0);
    linkf(&ln, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&ln, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("long_names", &g, None);
    r.d2b_test("long_names", &g);
    free_graph(g);

    // 1-char type name, long instance name
    let g2 = graph_alloc();
    let src2 = addf(&g2, &f.vsrc, "s");
    let a1 = addf(&g2, &f.a, "a_somewhat_longer_instance_name");
    let snk2 = addf(&g2, &f.vsink, "k");
    linkf(&src2, 0, &a1, 0);
    linkf(&a1, 0, &snk2, 0);
    vprops(&outl(&src2, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&a1, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("long_names.shorttype", &g2, None);
    r.d2b_test("long_names.shorttype", &g2);
    free_graph(g2);

    // long type name, 1-char instance name
    let g3 = graph_alloc();
    let src3 = addf(&g3, &f.vsrc, "s");
    let lg = addf(&g3, &f.averylong, "z");
    let snk3 = addf(&g3, &f.vsink, "k");
    linkf(&src3, 0, &lg, 0);
    linkf(&lg, 0, &snk3, 0);
    vprops(&outl(&src3, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&lg, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("long_names.longtype", &g3, None);
    r.d2b_test("long_names.longtype", &g3);
    free_graph(g3);

    // short pad names vs long pad names on the two sides of one filter
    let g4 = graph_alloc();
    let src4 = addf(&g4, &f.shortsrc, "sh");
    let mid1 = addf(&g4, &f.shortname, "mid1");
    let mid2 = addf(&g4, &f.longname, "mid2");
    let snk4 = addf(&g4, &f.shortsnk, "sk");
    linkf(&src4, 0, &mid1, 0);
    linkf(&mid1, 0, &mid2, 0);
    linkf(&mid2, 0, &snk4, 0);
    vprops(&outl(&src4, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&mid1, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&mid2, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("long_names.pads", &g4, None);
    r.d2b_test("long_names.pads", &g4);
    free_graph(g4);
}

fn test_empty_name(r: &mut Replay, f: &Filters) {
    r.sec("empty_name");
    // a zero-length instance name: lname == 0, the name row is blank
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let nul = addf(&g, &f.vnull, "");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&nul, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("empty_name", &g, None);
    r.d2b_test("empty_name", &g);
    free_graph(g);
}

fn test_fan_in_same_src(r: &mut Replay, f: &Filters) {
    r.sec("fan_in_same_src");
    // both inputs of the merge come from the same source filter
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let sp = addf(&g, &f.split, "sp");
    let m = addf(&g, &f.two_in, "m");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &sp, 0);
    linkf(&sp, 0, &m, 0);
    linkf(&sp, 1, &m, 1);
    linkf(&m, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&sp, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&sp, 1), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&m, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("fan_in_same_src", &g, None);
    r.d2b_test("fan_in_same_src", &g);
    free_graph(g);
}

fn test_nonascii_name(r: &mut Replay, f: &Filters) {
    r.sec("nonascii_name");
    // multi-byte UTF-8 instance names: the name row is padded by BYTES
    // (C %-*s), not by characters
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let nul = addf(&g, &f.vnull, "caf\u{e9}");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&nul, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("nonascii_name.cafe", &g, None);
    r.d2b_test("nonascii_name.cafe", &g);
    free_graph(g);

    let g2 = graph_alloc();
    let src2 = addf(&g2, &f.vsrc, "src");
    let nul2 = addf(&g2, &f.vnull, "\u{65e5}\u{672c}\u{8a9e}");
    let snk2 = addf(&g2, &f.vsink, "snk");
    linkf(&src2, 0, &nul2, 0);
    linkf(&nul2, 0, &snk2, 0);
    vprops(&outl(&src2, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&nul2, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("nonascii_name.cjk", &g2, None);
    r.d2b_test("nonascii_name.cjk", &g2);
    free_graph(g2);
}

fn test_mixed_types(r: &mut Replay, f: &Filters, l: &Layouts) {
    r.sec("mixed_types");
    // one filter whose input link is video and output link is audio
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let mx = addf(&g, &f.mix, "mx");
    let snk = addf(&g, &f.asink, "asnk");
    linkf(&src, 0, &mx, 0);
    linkf(&mx, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    aprops(&outl(&mx, 0), AV_SAMPLE_FMT_S16, 48000, &l.stereo);
    r.dump_graph("mixed_types", &g, None);
    r.d2b_test("mixed_types", &g);
    r.plp_test("mixed_types.in", &outl(&src, 0));
    r.plp_test("mixed_types.out", &outl(&mx, 0));
    free_graph(g);
}

fn test_sar_variants(r: &mut Replay, f: &Filters) {
    r.sec("sar_variants");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let n1 = addf(&g, &f.vnull, "n1");
    let n2 = addf(&g, &f.vnull, "n2");
    let n3 = addf(&g, &f.vnull, "n3");
    let n4 = addf(&g, &f.vnull, "n4");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &n1, 0);
    linkf(&n1, 0, &n2, 0);
    linkf(&n2, 0, &n3, 0);
    linkf(&n3, 0, &n4, 0);
    linkf(&n4, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 0, 1);
    vprops(&outl(&n1, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&n2, 0), AV_PIX_FMT_YUV420P, 64, 48, 25, 24);
    vprops(&outl(&n3, 0), AV_PIX_FMT_YUV420P, 64, 48, -3, 4);
    vprops(&outl(&n4, 0), AV_PIX_FMT_YUV420P, 64, 48, 100, 1);
    r.dump_graph("sar_variants", &g, None);
    r.d2b_test("sar_variants", &g);
    r.plp_test("sar_variants.l2", &outl(&n2, 0));
    r.plp_test("sar_variants.l3", &outl(&n3, 0));
    r.plp_test("sar_variants.l4", &outl(&n4, 0));
    free_graph(g);
}

fn test_layouts_native(r: &mut Replay, f: &Filters, l: &Layouts) {
    r.sec("layouts_native");
    let g = graph_alloc();
    let src = addf(&g, &f.asrc, "src");
    let n1 = addf(&g, &f.anull, "n1");
    let n2 = addf(&g, &f.anull, "n2");
    let n3 = addf(&g, &f.anull, "n3");
    let n4 = addf(&g, &f.anull, "n4");
    let snk = addf(&g, &f.asink, "snk");
    linkf(&src, 0, &n1, 0);
    linkf(&n1, 0, &n2, 0);
    linkf(&n2, 0, &n3, 0);
    linkf(&n3, 0, &n4, 0);
    linkf(&n4, 0, &snk, 0);
    aprops(&outl(&src, 0), AV_SAMPLE_FMT_U8, 8000, &l.mono);
    aprops(&outl(&n1, 0), AV_SAMPLE_FMT_S16, 16000, &l.stereo);
    aprops(&outl(&n2, 0), AV_SAMPLE_FMT_S32, 22050, &l.five_one);
    aprops(&outl(&n3, 0), AV_SAMPLE_FMT_DBL, 96000, &l.seven_one);
    aprops(&outl(&n4, 0), AV_SAMPLE_FMT_FLT, 12345, &l.fl);
    r.dump_graph("layouts_native", &g, None);
    r.d2b_test("layouts_native", &g);
    r.plp_test("layouts_native.l4", &outl(&n4, 0));
    free_graph(g);
}

fn test_layouts_special(r: &mut Replay, f: &Filters, l: &Layouts) {
    r.sec("layouts_special");
    let g = graph_alloc();
    let src = addf(&g, &f.asrc, "src");
    let n1 = addf(&g, &f.anull, "n1");
    let n2 = addf(&g, &f.anull, "n2");
    let n3 = addf(&g, &f.anull, "n3");
    let n4 = addf(&g, &f.anull, "n4");
    let n5 = addf(&g, &f.anull, "n5");
    let n6 = addf(&g, &f.anull, "n6");
    let snk = addf(&g, &f.asink, "snk");
    linkf(&src, 0, &n1, 0);
    linkf(&n1, 0, &n2, 0);
    linkf(&n2, 0, &n3, 0);
    linkf(&n3, 0, &n4, 0);
    linkf(&n4, 0, &n5, 0);
    linkf(&n5, 0, &n6, 0);
    linkf(&n6, 0, &snk, 0);
    aprops(&outl(&src, 0), AV_SAMPLE_FMT_S16P, 48000, &l.custom);
    aprops(&outl(&n1, 0), AV_SAMPLE_FMT_S16P, 48000, &l.named);
    aprops(&outl(&n2, 0), AV_SAMPLE_FMT_S16P, 48000, &l.ambi1);
    aprops(&outl(&n3, 0), AV_SAMPLE_FMT_S16P, 48000, &l.ambi2);
    aprops(&outl(&n4, 0), AV_SAMPLE_FMT_S16P, 48000, &l.ambi1x);
    aprops(&outl(&n5, 0), AV_SAMPLE_FMT_S16P, 48000, &l.unspec);
    aprops(&outl(&n6, 0), AV_SAMPLE_FMT_S16P, 48000, &l.mono);
    r.dump_graph("layouts_special", &g, None);
    r.d2b_test("layouts_special", &g);
    r.plp_test("layouts_special.l0", &outl(&src, 0));
    r.plp_test("layouts_special.l1", &outl(&n1, 0));
    r.plp_test("layouts_special.l4", &outl(&n4, 0));
    r.plp_test("layouts_special.l5", &outl(&n5, 0));
    free_graph(g);
}

fn test_insertion_order(r: &mut Replay, f: &Filters) {
    r.sec("insertion_order");
    // filters are dumped in graph->filters[] (insertion) order, not
    // topological order
    let g = graph_alloc();
    let snk = addf(&g, &f.vsink, "snk");
    let nul = addf(&g, &f.vnull, "nul");
    let src = addf(&g, &f.vsrc, "src");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&nul, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("insertion_order", &g, None);
    r.d2b_test("insertion_order", &g);
    free_graph(g);
}

fn test_options(r: &mut Replay, f: &Filters) {
    r.sec("options");
    let g = graph_alloc();
    let src = addf(&g, &f.vsrc, "src");
    let nul = addf(&g, &f.vnull, "nul");
    let snk = addf(&g, &f.vsink, "snk");
    linkf(&src, 0, &nul, 0);
    linkf(&nul, 0, &snk, 0);
    vprops(&outl(&src, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    vprops(&outl(&nul, 0), AV_PIX_FMT_YUV420P, 64, 48, 1, 1);
    r.dump_graph("options.null", &g, None);
    r.dump_graph("options.empty", &g, Some(""));
    r.dump_graph("options.str", &g, Some("scale_sws_opts=flags=bicubic"));
    free_graph(g);
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

#[test]
fn graphdump_oracle_replay() {
    let mut r = Replay::new();
    r.p(format_args!("VER 9.1"));
    let f = Filters::new();
    let l = init_layouts();

    test_empty(&mut r);
    test_vchain(&mut r, &f);
    test_achain(&mut r, &f, &l);
    test_merge(&mut r, &f);
    test_split(&mut r, &f);
    test_three_in(&mut r, &f);
    test_one_in_three_out(&mut r, &f);
    test_two_in_two_out(&mut r, &f);
    test_four_in(&mut r, &f);
    test_four_out(&mut r, &f);
    test_five_in(&mut r, &f);
    test_nop(&mut r, &f);
    test_unknown_fmt(&mut r, &f, &l);
    test_data_type(&mut r, &f);
    test_unk_type(&mut r, &f);
    test_long_names(&mut r, &f);
    test_empty_name(&mut r, &f);
    test_fan_in_same_src(&mut r, &f);
    test_nonascii_name(&mut r, &f);
    test_mixed_types(&mut r, &f, &l);
    test_sar_variants(&mut r, &f);
    test_layouts_native(&mut r, &f, &l);
    test_layouts_special(&mut r, &f, &l);
    test_insertion_order(&mut r, &f);
    test_options(&mut r, &f);
    r.p(format_args!("DONE"));

    let expected = ORACLE;
    let mut exp_lines = expected.lines();
    let mut got_lines = r.out.lines();
    for (i, (e, g)) in exp_lines.by_ref().zip(got_lines.by_ref()).enumerate() {
        if e != g {
            panic!(
                "oracle mismatch at line {i}:\n  expected: {e:?}\n  actual:   {g:?}\n  context (expected):\n{}",
                expected
                    .lines()
                    .skip(i.saturating_sub(3))
                    .take(7)
                    .map(|l| format!("    {l}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
    }
    let exp_rest: Vec<_> = exp_lines.collect();
    let got_rest: Vec<_> = got_lines.collect();
    assert!(
        exp_rest.is_empty() && got_rest.is_empty(),
        "transcript length mismatch: expected {} trailing lines, got {} trailing lines",
        exp_rest.len(),
        got_rest.len()
    );
}
