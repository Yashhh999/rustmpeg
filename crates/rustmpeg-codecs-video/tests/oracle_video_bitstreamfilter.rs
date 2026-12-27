//! Oracle tests for `libavcodec/bitstreamfilter.c` — the graph-based
//! bitstream-filter API (`AVBitStreamFilterContext`, pads, links,
//! activation, packet FIFOs), ported in
//! `rustmpeg_codecs_video::bitstreamfilter`.
//!
//! # Fixtures
//!
//! * `RAWVIDEO_FRAMES_HEX` — three 16x16 gray rawvideo frames (256 bytes
//!   each, 768 bytes total); the third frame ends in five NUL bytes.
//!   Produced with the system `FFmpeg` 9.1 rawvideo muxer
//!   (`-f lavfi -i testsrc=size=16x16:rate=1 -pix_fmt gray`).
//! * `TINY_H264_HEX` — one 16x16 H.264 IDR frame (libx264, 923 bytes).
//!
//! # Live oracle
//!
//! The live tests walk `PATH` for `ffmpeg`/`ffprobe`, skipping binaries
//! whose `-version` mentions `rustmpeg` (the workspace CLI shim).  When no
//! real ffmpeg is present the embedded fixtures still run.  The live checks:
//!
//! * `ffprobe -show_packets -of csv` on the rawvideo file gives the packet
//!   metadata (`pts,dts,duration,size,flags`) that the graph must reproduce.
//! * `ffmpeg -bsf:v chomp` on the rawvideo file gives the 763-byte chomped
//!   output the graph must reproduce byte-for-byte.
//! * `ffmpeg -bsf:v null` on the H.264 file is a byte-exact passthrough.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::process::Command;

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::packet::{av_packet_alloc, av_packet_unref};
use rustmpeg_util::frame::AVBuffer;
use rustmpeg_util::opt::{av_opt_set_q, AVDictionary};
use rustmpeg_util::pkt_flag;
use rustmpeg_util::{AVPacket, AVRational};

use rustmpeg_codecs_video::bitstreamfilter::{
    av_bsf_graph_alloc, av_bsf_graph_alloc_filter, av_bsf_graph_config, av_bsf_graph_free,
    av_bsf_init_dict, av_bsf_init_str, av_bsf_link, av_bsf_sink_get_packet,
    av_bsf_sink_get_parameters, av_bsf_sink_get_time_base, av_bsf_source_add_packet,
    av_bsf_source_close, av_bsf_source_get_status, av_bsf_source_parameters_set,
    av_bsf_pad_get_name, av_bsf_pad_get_codec_ids, ff_bsf_filter_packet, ff_bsf_graph_run_once,
    ff_bsf_inlink_consume_packet, ff_bsf_inlink_queued_packets, ff_bsf_outlink_get_status,
    ff_source_bsf, ff_sink_bsf, AVBitStreamFilterContext, AVBitStreamFilterGraph,
    BitStreamFilterLinkInternal, AVBitStreamFilterPad, FFBitStreamFilter, AVERROR_ENOTSUP,
    AV_BSF_SINK_FLAG_PEEK, AV_BSF_SOURCE_FLAG_PUSH, FF_DEFAULT_BSF_PAD,
};
use rustmpeg_util::error::AVERROR_EOF;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Three 16x16 gray rawvideo frames; the third ends in five NUL bytes.
const RAWVIDEO_FRAMES_HEX: &str = concat!(
    "040b121920272e353c434a51585f666d747b828990979ea5acb3bac1c8cfd6dde4ebf2f9050c131a21282f363d444b525960676e757c838a91989fa6adb4bbc2c9d0d7dee5ecf3fa060d141b222930373e454c535a61686f767d848b9299a0a7aeb5bcc3cad1d8dfe6edf4fb070e151c232a31383f464d545b626970777e858c939aa1a8afb6bdc4cbd2d9e0e7eef501080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3dae1e8eff6020910171e252c333a41484f565d646b727980878e959ca3aab1b8bfc6cdd4dbe2e9f0f7030a11181f262d343b424950575e656c737a81888f969da4abb2b9c0c7ced5dce3eaf1f8040b121920",
    "0613202d3a4754616e7b8895a2afbcc9d6e3f0020f1c293643505d6a7784919eabb8c5d2dfecf90b1825323f4c596673808d9aa7b4c1cedbe8f50714212e3b4855626f7c8996a3b0bdcad7e4f103101d2a3744515e6b7885929facb9c6d3e0edfa0c192633404d5a6774818e9ba8b5c2cfdce9f60815222f3c495663707d8a97a4b1becbd8e5f204111e2b3845525f6c798693a0adbac7d4e1eefb0d1a2734414e5b6875828f9ca9b6c3d0ddeaf7091623303d4a5764717e8b98a5b2bfccd9e6f305121f2c394653606d7a8794a1aebbc8d5e2ef010e1b2835424f5c697683909daab7c4d1deebf80a1724313e4b5865727f8c99a6b3c0cddae7f40613202d3a",
    "08192a3b4c5d6e7f90a1b2c3d4e5f60c1d2e3f5061728394a5b6c7d8e9fa102132435465768798a9bacbdced031425364758697a8b9cadbecfe0f10718293a4b5c6d7e8fa0b1c2d3e4f50b1c2d3e4f60718293a4b5c6d7e8f90f2031425364758697a8b9cadbec02132435465768798a9bacbdcedff0061728394a5b6c7d8e9fb0c1d2e3f40a1b2c3d4e5f708192a3b4c5d6e7f80e1f30415263748596a7b8c9daeb0112233445566778899aabbccddeef05162738495a6b7c8d9eafc0d1e2f3091a2b3c4d5e6f8091a2b3c4d5e6f70d1e2f405162738495a6b7c8d9eafb112233445566778899aabbccddee0415263748596a7b8c9daebfd0e1f20000000000",
);

/// One 16x16 H.264 IDR frame (libx264).
const TINY_H264_HEX: &str = "000000016764000aacd95ec044000003000400000300083c4896580000000168ebe3cb22c00000010605ffffa7dc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d31207265663d33206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d3220746872656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d30206e723d3020646563696d6174653d3120696e7472615f726566726573683d3020626c757261795f636f6d7061743d3020626672616d65733d3320625f707972616d69643d3220625f61646170743d3120625f626961733d30206469726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32206b6579696e743d3130206b6579696e745f6d696e3d36207363656e656375743d3020696e7472615f726566726573683d302072635f6c6f6f6b61686561643d31302072633d637266206d62747265653d31206372663d32332e302071636f6d703d302e36302071706d696e3d302071706d61783d3639207170737465703d342069705f726174696f3d312e34302061713d313a312e30300080000001658884017fe9002dfb25201d5c51f39dde937d3937f4019714b0fdbd1344e1f37a7a34163e726a42fcac9dfaf8458521c9ea62bd1c600201ba5e6aaba578e92e06130a82eae80346117b43de5d216ef22f6ebfab8803d5924cf01f5abea0042923796038a3ab7031cd3575a2b4f671d55c2ddfb7d60aa6bc9569dee0450f8d44e880c8737378d6d1346bff508c86ef66487a7f06fb6d49b5876dbfb3facb345aaafee2e6395f4e4136301de59ea6aa2142db6ef853e0217639d77c1d363348ed1ad1baf5d5e23c2691bb655b817d13dd0406fdd9943d";

fn hex_bytes(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// The three rawvideo frames.
fn raw_frames() -> Vec<Vec<u8>> {
    let raw = hex_bytes(RAWVIDEO_FRAMES_HEX);
    assert_eq!(raw.len(), 768);
    raw.chunks(256).map(<[u8]>::to_vec).collect()
}

// ---------------------------------------------------------------------------
// Live oracle discovery
// ---------------------------------------------------------------------------

/// Walk `PATH` for a real `ffmpeg`/`ffprobe`, skipping rustmpeg shadow builds.
fn system_tool(name: &str) -> Option<PathBuf> {
    let env_var = if name == "ffmpeg" { "FFMPEG" } else { "FFPROBE" };
    if let Some(p) = std::env::var_os(env_var) {
        return Some(PathBuf::from(p));
    }
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let candidate = dir.join(&exe);
        if candidate.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(candidate);
    }
    None
}

fn system_ffmpeg() -> Option<PathBuf> {
    system_tool("ffmpeg")
}

fn system_ffprobe() -> Option<PathBuf> {
    system_tool("ffprobe")
}

// ---------------------------------------------------------------------------
// Test filters (graph API)
// ---------------------------------------------------------------------------

/// Graph pass-through filter (a one-input/one-output `null`).
fn null_filter(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    pkt: &mut AVPacket,
) -> i32 {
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
fn chomp_filter(
    link: &Rc<RefCell<BitStreamFilterLinkInternal>>,
    pkt: &mut AVPacket,
) -> i32 {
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
    p: rustmpeg_codecs_video::bitstreamfilter::AVBitStreamFilter {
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
    p: rustmpeg_codecs_video::bitstreamfilter::AVBitStreamFilter {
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

// ---------------------------------------------------------------------------
// Graph helper
// ---------------------------------------------------------------------------

struct TestGraph {
    graph: Rc<RefCell<AVBitStreamFilterGraph>>,
    source: Rc<RefCell<AVBitStreamFilterContext>>,
    sink: Rc<RefCell<AVBitStreamFilterContext>>,
}

fn build_graph(mid: &'static FFBitStreamFilter, tb: AVRational) -> TestGraph {
    let graph = av_bsf_graph_alloc();
    let mut source = None;
    let mut mid_ctx = None;
    let mut sink = None;
    assert_eq!(
        av_bsf_graph_alloc_filter(&mut source, ff_source_bsf(), Some("src"), &graph),
        0
    );
    assert_eq!(
        av_bsf_graph_alloc_filter(&mut mid_ctx, mid, Some("mid"), &graph),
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

// ---------------------------------------------------------------------------
// Embedded-fixture tests
// ---------------------------------------------------------------------------

#[test]
fn graph_null_passthrough_fixture() {
    let frames = raw_frames();
    let tg = build_graph(&NULL_BSF, AVRational::new(1, 25));
    for (i, f) in frames.iter().enumerate() {
        feed(&tg, f, i as i64, 1);
    }
    finish(&tg);
    let out = drain(&tg);
    assert_eq!(out.len(), 3);
    for (i, pkt) in out.iter().enumerate() {
        assert_eq!(pkt.data(), frames[i].as_slice());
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
fn graph_chomp_fixture() {
    let frames = raw_frames();
    let tg = build_graph(&CHOMP_BSF, AVRational::new(1, 25));
    for (i, f) in frames.iter().enumerate() {
        feed(&tg, f, i as i64, 1);
    }
    finish(&tg);
    let out = drain(&tg);
    assert_eq!(out.len(), 3);
    // The first two frames have no trailing NULs; the third loses five.
    assert_eq!(out[0].data(), frames[0].as_slice());
    assert_eq!(out[1].data(), frames[1].as_slice());
    assert_eq!(out[2].data(), &frames[2][..251]);
    assert_eq!(out[2].pts, 2);
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}

#[test]
fn graph_eof_status_fixture() {
    let frames = raw_frames();
    let tg = build_graph(&NULL_BSF, AVRational::new(1, 25));
    feed(&tg, &frames[0], 0, 1);
    finish(&tg);
    let out = drain(&tg);
    assert_eq!(out.len(), 1);
    // Draining past EOF keeps returning AVERROR_EOF.
    let mut pkt = av_packet_alloc();
    assert_eq!(
        av_bsf_sink_get_packet(&tg.sink, &mut pkt, 0),
        AVERROR_EOF
    );
    assert_eq!(av_bsf_source_get_status(&tg.source), AVERROR_EOF);
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}

#[test]
fn graph_max_buffered_packets_fixture() {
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
    // Without PUSH the packet stays on the source output link; the second
    // one exceeds max_buffered_packets.
    let mut p0 = AVPacket::new(b"a");
    assert_eq!(av_bsf_source_add_packet(&source, &mut p0, 0), 0);
    let mut p1 = AVPacket::new(b"b");
    assert_eq!(
        av_bsf_source_add_packet(&source, &mut p1, 0),
        rustmpeg_util::error::averror(12)
    );
    let mut g = Some(graph);
    av_bsf_graph_free(&mut g);
}

#[test]
fn graph_link_validation_fixture() {
    // A filter with no activate and no pads is ENOTSUP in a graph.
    static EMPTY_BSF: FFBitStreamFilter = FFBitStreamFilter {
        p: rustmpeg_codecs_video::bitstreamfilter::AVBitStreamFilter {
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

    // Uninitialized filters cannot be linked.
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
    assert_eq!(
        av_bsf_link(&a, 0, &b, 0),
        rustmpeg_util::error::averror(22)
    );
    let mut g = Some(graph);
    av_bsf_graph_free(&mut g);
}

#[test]
fn graph_options_fixture() {
    // A filter with one AVOption to exercise av_bsf_init_str.
    #[derive(Default)]
    struct OptState {
        factor: i64,
    }
    fn opt_init2(ctx: &Rc<RefCell<AVBitStreamFilterContext>>) -> i32 {
        let factor = {
            let c = ctx.borrow();
            let opts = c.priv_opts().expect("opt: priv opts");
            rustmpeg_util::opt::av_opt_get_int(opts, "factor", 0).unwrap_or(1)
        };
        ctx.borrow_mut()
            .priv_state_mut::<OptState>()
            .expect("opt: state")
            .factor = factor;
        0
    }
    fn create_opt_state() -> Box<dyn std::any::Any + Send> {
        Box::new(OptState::default())
    }
    fn opt_class() -> &'static std::sync::Arc<rustmpeg_util::opt::AVClass> {
        static CLASS: std::sync::OnceLock<std::sync::Arc<rustmpeg_util::opt::AVClass>> =
            std::sync::OnceLock::new();
        CLASS.get_or_init(|| {
            let mut class = rustmpeg_util::opt::AVClass::new("opt_test");
            class.version = rustmpeg_util::version::LIBAVUTIL_VERSION_INT;
            class.category = rustmpeg_util::opt::class_category::BITSTREAM_FILTER;
            class.option = vec![rustmpeg_util::opt::AVOption::int("factor", "", 0, 1)
                .range(i32::MIN as f64, i32::MAX as f64)
                .flags_bits(
                    rustmpeg_util::opt::AV_OPT_FLAG_BSF_PARAM
                        | rustmpeg_util::opt::AV_OPT_FLAG_AUDIO_PARAM
                        | rustmpeg_util::opt::AV_OPT_FLAG_VIDEO_PARAM,
                )];
            std::sync::Arc::new(class)
        })
    }
    // The descriptor is built lazily because priv_class needs the OnceLock class.
    fn opt_bsf() -> &'static FFBitStreamFilter {
        static BSF: std::sync::OnceLock<FFBitStreamFilter> = std::sync::OnceLock::new();
        BSF.get_or_init(|| FFBitStreamFilter {
            p: rustmpeg_codecs_video::bitstreamfilter::AVBitStreamFilter {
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

    let ctx = rustmpeg_codecs_video::bitstreamfilter::ff_bsf_alloc(opt_bsf(), None).unwrap();
    assert_eq!(av_bsf_init_str(&ctx, Some("7")), 0);
    assert_eq!(
        ctx.borrow()
            .priv_state::<OptState>()
            .unwrap()
            .factor,
        7
    );
    let ctx = rustmpeg_codecs_video::bitstreamfilter::ff_bsf_alloc(opt_bsf(), None).unwrap();
    assert_eq!(
        av_bsf_init_str(&ctx, Some("bogus=1")),
        rustmpeg_util::error::AVERROR_OPTION_NOT_FOUND
    );
}

#[test]
fn pad_accessors_fixture() {
    assert_eq!(av_bsf_pad_get_name(&FF_DEFAULT_BSF_PAD, 0), Some("default"));
    assert_eq!(av_bsf_pad_get_name(&FF_DEFAULT_BSF_PAD, 1), None);
    assert_eq!(av_bsf_pad_get_codec_ids(&NULL_OUTPUTS, 0), None);
}

#[test]
fn inlink_helpers_fixture() {
    let tg = build_graph(&NULL_BSF, AVRational::new(1, 25));
    let link = tg
        .source
        .borrow()
        .outputs
        .first()
        .cloned()
        .flatten()
        .expect("source output");
    assert_eq!(ff_bsf_inlink_queued_packets(&link), 0);
    let mut pkt = AVPacket::new(b"x");
    pkt.pts = 3;
    assert_eq!(ff_bsf_filter_packet(&link, &mut pkt), 0);
    assert_eq!(ff_bsf_inlink_queued_packets(&link), 1);
    let mut out: Option<AVPacket> = None;
    assert_eq!(
        rustmpeg_codecs_video::bitstreamfilter::ff_bsf_inlink_consume_packet(
            &link, &mut out
        ),
        1
    );
    assert_eq!(out.as_ref().unwrap().pts, 3);
    assert_eq!(ff_bsf_outlink_get_status(&link), 0);
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}

#[test]
fn graph_run_once_fixture() {
    let graph = av_bsf_graph_alloc();
    let mut a = None;
    assert_eq!(
        av_bsf_graph_alloc_filter(&mut a, &NULL_BSF, Some("a"), &graph),
        0
    );
    let a = a.unwrap();
    // Nothing ready.
    assert_eq!(
        ff_bsf_graph_run_once(&graph),
        rustmpeg_codec_core::traits::AVERROR_EAGAIN
    );
    rustmpeg_codecs_video::bitstreamfilter::ff_bsf_set_ready(&a, 10);
    assert_eq!(ff_bsf_graph_run_once(&graph), 0);
    assert_eq!(a.borrow().ready, 0);
    let mut g = Some(graph);
    av_bsf_graph_free(&mut g);
}

// ---------------------------------------------------------------------------
// Live oracle tests
// ---------------------------------------------------------------------------

/// `ffprobe -show_packets -of csv` on the rawvideo file must match the
/// packet metadata the graph produces.
#[test]
fn live_ffprobe_packet_metadata() {
    let frames = raw_frames();
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("system ffprobe not found on PATH; skipping live oracle");
        return;
    };

    let dir = std::env::temp_dir().join(format!("bsf_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join("in.raw");
    let raw: Vec<u8> = frames.iter().flatten().copied().collect();
    std::fs::write(&in_path, &raw).unwrap();

    let out = Command::new(&ffprobe)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray",
            "-video_size",
            "16x16",
            "-show_entries",
            "packet=pts,dts,duration,size,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(&in_path)
        .output()
        .expect("ffprobe run");
    assert!(out.status.success(), "ffprobe failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    // csv rows: pts,dts,duration,size,flags (flags is "K__" etc.)
    let reference: Vec<(i64, i64, i64, i64, String)> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let fields: Vec<&str> = l.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 5, "ffprobe row: {l}");
            (
                fields[0].parse().unwrap(),
                fields[1].parse().unwrap(),
                fields[2].parse().unwrap(),
                fields[3].parse().unwrap(),
                fields[4].to_string(),
            )
        })
        .collect();
    assert_eq!(reference.len(), 3, "ffprobe packets: {stdout}");

    // Our graph: the same three packets through a null filter.
    let tg = build_graph(&NULL_BSF, AVRational::new(1, 25));
    for (i, f) in frames.iter().enumerate() {
        feed(&tg, f, i as i64, 1);
    }
    finish(&tg);
    let out = drain(&tg);
    assert_eq!(out.len(), reference.len());
    for (i, pkt) in out.iter().enumerate() {
        assert_eq!(pkt.pts, reference[i].0, "packet {i} pts");
        assert_eq!(pkt.dts, reference[i].1, "packet {i} dts");
        assert_eq!(pkt.duration, reference[i].2, "packet {i} duration");
        assert_eq!(pkt.size(), reference[i].3 as usize, "packet {i} size");
        // flags: K__ == AV_PKT_FLAG_KEY (1)
        assert_eq!(reference[i].4, "K__", "packet {i} flags");
        assert_eq!(pkt.flags & pkt_flag::KEY, 1, "packet {i} flags");
    }
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}

/// `ffmpeg -bsf:v chomp` on the rawvideo file must match the graph's chomp
/// output byte-for-byte.
#[test]
fn live_ffmpeg_chomp() {
    let frames = raw_frames();
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found on PATH; skipping live oracle");
        return;
    };

    let dir = std::env::temp_dir().join(format!("bsf_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join("in.raw");
    let out_path = dir.join("out_chomp.raw");
    let raw: Vec<u8> = frames.iter().flatten().copied().collect();
    std::fs::write(&in_path, &raw).unwrap();

    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray",
            "-video_size",
            "16x16",
            "-i",
        ])
        .arg(&in_path)
        .args([
            "-c:v",
            "copy",
            "-bsf:v",
            "chomp",
            "-f",
            "rawvideo",
        ])
        .arg(&out_path)
        .arg("-y")
        .output()
        .expect("ffmpeg run");
    assert!(out.status.success(), "ffmpeg chomp failed");
    let expected = std::fs::read(&out_path).unwrap();
    assert_eq!(expected.len(), 763, "ffmpeg chomp output size");

    // Our graph: source -> chomp -> sink.
    let tg = build_graph(&CHOMP_BSF, AVRational::new(1, 25));
    for (i, f) in frames.iter().enumerate() {
        feed(&tg, f, i as i64, 1);
    }
    finish(&tg);
    let out = drain(&tg);
    let actual: Vec<u8> = out.iter().flat_map(|p| p.data().iter().copied()).collect();
    assert_eq!(actual, expected, "graph chomp != ffmpeg chomp");
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}

/// `ffmpeg -bsf:v null` on the H.264 file is a byte-exact passthrough; the
/// graph's null filter must produce the same bytes.
#[test]
fn live_ffmpeg_null_h264() {
    let input = hex_bytes(TINY_H264_HEX);
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found on PATH; skipping live oracle");
        return;
    };

    let dir = std::env::temp_dir().join(format!("bsf_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let in_path = dir.join("in.h264");
    let out_path = dir.join("out.h264");
    std::fs::write(&in_path, &input).unwrap();

    let out = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
        ])
        .arg(&in_path)
        .args(["-c", "copy", "-bsf:v", "null", "-f", "h264"])
        .arg(&out_path)
        .arg("-y")
        .output()
        .expect("ffmpeg run");
    assert!(out.status.success(), "ffmpeg null failed");
    let expected = std::fs::read(&out_path).unwrap();
    assert_eq!(expected, input, "ffmpeg null is not a passthrough");

    // Our graph: one packet through a null filter.
    let tg = build_graph(&NULL_BSF, AVRational::new(1, 25));
    feed(&tg, &input, 0, 1);
    finish(&tg);
    let out = drain(&tg);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].data(), input.as_slice());
    let mut g = Some(tg.graph);
    av_bsf_graph_free(&mut g);
}
