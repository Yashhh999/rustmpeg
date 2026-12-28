//! Oracle differential for the VC-1 / WMV3 parser
//! (`rustmpeg_codecs_video::vc1_parser`, FFmpeg release/9.1
//! `libavcodec/vc1_parser.c`).
//!
//! # Oracle
//!
//! The fixtures in `vc1_parser_harness/transcript.txt` were produced by a
//! harness that compiles the **verbatim** release/9.1 `vc1_parser.c`
//! (sha256 `a3980ca9…`) with `gcc -O2 -fwrapv` and links it against the
//! **real FFmpeg 9.1 static build** (`/home/vscode/ffmpeg9-inst`, git
//! `08fe207`, `--disable-asm --enable-static --disable-shared`, libavcodec
//! 63.24.101).  The harness generates deterministic synthetic VC-1 / WMV3
//! elementary streams with a bit writer, feeds them through the public
//! `av_parser_init` / `av_parser_parse2` API with a configurable chunk
//! size, and dumps, for every call, the return index, the packet bytes,
//! the full `AVCodecParserContext`, the `AVCodecContext` and the
//! `VC1ParseContext` internals (`pc`, `v`, unescaping / search state).
//! The Rust test replays the same bytes through the port and requires
//! every field to match.
//!
//! Covered:
//! * All four profiles: simple, main, complex, advanced sequence headers
//!   (sprite, res_fasttx, reserved-bit error paths, display info with every
//!   aspect-ratio branch, framerate table / 16-bit numerator, color
//!   primaries, HRD with 0..3 leaky buckets, PsF / chroma-format errors,
//!   interlace + broadcast + tfcntrflag + finterpflag).
//! * Entry points (coded size, extended MV/DMV, range mapping, HRD full).
//! * Simple-profile frame headers (I / P / B / BI, bfraction index 21
//!   error, rangered, finterpflag, MSS2 codec id).
//! * Advanced frame headers (I / P / B / BI / skipped, field and
//!   interlace-frame modes, broadcast rptfrm, tfcntrflag, panscanflag,
//!   postprocflag, all four quantizer modes, pqindex 0 error, refdist +
//!   unary, truncated).
//! * Stream splitting at every chunk size 1..37 and whole-buffer, field /
//!   slice / end-of-sequence start codes, emulation-prevention bytes,
//!   garbage, EOF without a trailing marker, start code at the very end,
//!   zero-length frames, `PARSER_FLAG_COMPLETE_FRAMES`.
//! * Extradata pre-parse (seq, seq+ep, multiple markers, <16 bytes,
//!   empty, truncated, garbage, entry-point only).
//! * Options: `skip_loop_filter = AVDISCARD_ALL`, `bf`, `max_pixels`,
//!   `lowres`, preset `video_size`.
//!
//! # Regenerating
//!
//! ```text
//! cd crates/rustmpeg-codecs-video/tests/vc1_parser_harness
//! gcc -O2 -fwrapv -I "$FFMPEG9_SRC" -I "$FFMPEG9_SRC/libavcodec" \
//!     -I "$FFMPEG9_SRC/libavutil" -o harness harness.c \
//!     -L "$FFMPEG9_INST/lib" -lavcodec -lavutil -lswresample -lm -lz \
//!     -latomic -pthread -llzma
//! ./harness > transcript.txt
//! ```
//!
//! with `FFMPEG9_SRC=/home/vscode/ffmpeg9` (the source tree the static
//! build was made from) and `FFMPEG9_INST=/home/vscode/ffmpeg9-inst`.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::collapsible_if,
    clippy::doc_markdown,
    clippy::implicit_hasher,
    clippy::manual_is_multiple_of,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::wildcard_imports
)]

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VC1;
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, AVCodecParserContext, ParserImpl, ParserRegistry,
};
use rustmpeg_codecs_video::vc1_parser::{vc1_parse_init, Vc1Parser};
use rustmpeg_util::AVPacket;
use std::sync::{Arc, Mutex};

/// Embedded C-oracle transcript (see module docs).
const TRANSCRIPT: &str = include_str!("vc1_parser_harness/transcript.txt");

// ---------------------------------------------------------------------------
// transcript parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Call {
    index: i32,
    buf_size: i32,
    pts: i64,
    dts: i64,
    pos: i64,
    pkt_size: i32,
    pkt: Vec<u8>,
    pkt_hash: Option<u64>,
    s: Vec<i64>,
    a: Vec<i64>,
    v: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Case {
    name: String,
    codec_id: i32,
    flags: i32,
    chunk: i32,
    skip_loop_filter: i64,
    bf: i64,
    max_pixels: i64,
    lowres: i64,
    vs_w: i32,
    vs_h: i32,
    extra_size: i32,
    data_size: i32,
    extra: Vec<u8>,
    data: Vec<u8>,
    calls: Vec<Call>,
    no_parser: bool,
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn parse_ints(s: &str) -> Vec<i64> {
    s.split_whitespace()
        .map(|t| t.parse::<i64>().unwrap_or_else(|e| panic!("bad int {t:?}: {e}")))
        .collect()
}

fn parse_transcript(text: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut cur: Option<Case> = None;
    let mut cur_call: Option<Call> = None;

    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        let mut it = line.splitn(2, ' ');
        let tag = it.next().unwrap();
        let rest = it.next().unwrap_or("");
        match tag {
            "CASE" => {
                cur = Some(Case {
                    name: rest.to_string(),
                    codec_id: 0,
                    flags: 0,
                    chunk: 0,
                    skip_loop_filter: -1,
                    bf: -1,
                    max_pixels: -1,
                    lowres: -1,
                    vs_w: -1,
                    vs_h: -1,
                    extra_size: 0,
                    data_size: 0,
                    extra: Vec::new(),
                    data: Vec::new(),
                    calls: Vec::new(),
                    no_parser: false,
                });
            }
            "CFG" => {
                let v = parse_ints(rest);
                let c = cur.as_mut().unwrap();
                c.codec_id = v[0] as i32;
                c.flags = v[1] as i32;
                c.chunk = v[2] as i32;
                c.skip_loop_filter = v[3];
                c.bf = v[4];
                c.max_pixels = v[5];
                c.lowres = v[6];
                c.vs_w = v[7] as i32;
                c.vs_h = v[8] as i32;
                c.extra_size = v[9] as i32;
                c.data_size = v[10] as i32;
            }
            "EXTRA" => {
                cur.as_mut().unwrap().extra = hex_bytes(rest.trim());
            }
            "DATA" => {
                cur.as_mut().unwrap().data = hex_bytes(rest.trim());
            }
            "CALL" => {
                if let Some(call) = cur_call.take() {
                    cur.as_mut().unwrap().calls.push(call);
                }
                let v = parse_ints(rest);
                cur_call = Some(Call {
                    index: v[0] as i32,
                    buf_size: v[1] as i32,
                    pts: v[2],
                    dts: v[3],
                    pos: v[4],
                    pkt_size: 0,
                    pkt: Vec::new(),
                    pkt_hash: None,
                    s: Vec::new(),
                    a: Vec::new(),
                    v: Vec::new(),
                });
            }
            "RET" => {
                let mut it2 = rest.split_whitespace();
                let index = it2.next().unwrap().parse::<i32>().unwrap();
                let pkt_size = it2.next().unwrap().parse::<i32>().unwrap();
                let payload = it2.next();
                let call = cur_call.as_mut().unwrap();
                assert_eq!(index, call.index, "RET index");
                call.pkt_size = pkt_size;
                if let Some(p) = payload {
                    if let Some(h) = p.strip_prefix('H') {
                        call.pkt_hash = Some(u64::from_str_radix(h, 16).unwrap());
                    } else {
                        call.pkt = hex_bytes(p);
                    }
                }
            }
            "S" => {
                cur_call.as_mut().unwrap().s = parse_ints(rest);
            }
            "A" => {
                cur_call.as_mut().unwrap().a = parse_ints(rest);
            }
            "V" => {
                cur_call.as_mut().unwrap().v = parse_ints(rest);
            }
            "NOPARSER" => {
                cur.as_mut().unwrap().no_parser = true;
            }
            "END" => {
                if let Some(call) = cur_call.take() {
                    cur.as_mut().unwrap().calls.push(call);
                }
                let c = cur.take().unwrap();
                assert_eq!(c.extra_size, c.extra.len() as i32, "extra_size");
                assert_eq!(c.data_size, c.data.len() as i32, "data_size");
                cases.push(c);
            }
            "DONE" => {}
            other => panic!("unknown transcript tag {other:?}"),
        }
    }
    // A CALL is only pushed on END; the last call of each case is pending.
    // (The loop above pushes it when it sees END, so nothing to do here.)
    cases
}

// ---------------------------------------------------------------------------
// Rust-side line builders (must match the C harness field order)
// ---------------------------------------------------------------------------

fn s_line(s: &AVCodecParserContext) -> Vec<i64> {
    let mut v = vec![
        s.pict_type as i64,
        s.repeat_pict as i64,
        s.field_order as i64,
        s.format as i64,
        s.width as i64,
        s.height as i64,
        s.coded_width as i64,
        s.coded_height as i64,
        s.key_frame as i64,
        s.flags as i64,
        s.pts,
        s.dts,
        s.pos,
        s.offset,
        s.frame_offset,
        s.next_frame_offset,
        s.cur_offset,
        s.fetch_timestamp as i64,
        s.cur_frame_start_index as i64,
    ];
    for i in 0..4 {
        v.push(s.cur_frame_offset[i]);
    }
    for i in 0..4 {
        v.push(s.cur_frame_end[i]);
    }
    for i in 0..4 {
        v.push(s.cur_frame_pts[i]);
    }
    for i in 0..4 {
        v.push(s.cur_frame_dts[i]);
    }
    for i in 0..4 {
        v.push(s.cur_frame_pos[i]);
    }
    v
}

fn a_line(avctx: &AVCodecContext) -> Vec<i64> {
    let sar = avctx.sample_aspect_ratio();
    vec![
        avctx.width() as i64,
        avctx.height() as i64,
        avctx.coded_width as i64,
        avctx.coded_height as i64,
        avctx.pix_fmt() as i64,
        avctx.bit_rate(),
        avctx.profile() as i64,
        avctx.level() as i64,
        avctx.framerate.num as i64,
        avctx.framerate.den as i64,
        sar.num as i64,
        sar.den as i64,
        avctx.option_int("bf"),
        avctx.option_int("skip_loop_filter"),
        avctx.option_int("max_pixels"),
        avctx.option_int("lowres"),
        avctx.codec_id as i64,
        avctx.codec_type as i64,
    ]
}

fn v_line(p: &Vc1Parser) -> Vec<i64> {
    let c = &p.v;
    let v = vec![
        p.prev_start_code as i64,
        p.extradata_parsed as i64,
        p.bytes_to_skip as i64,
        p.unesc_index as i64,
        p.search_state as i64,
        p.pc.index as i64,
        p.pc.last_index as i64,
        p.pc.buffer_size as i64,
        p.pc.state as i64,
        p.pc.frame_start_found as i64,
        p.pc.overread as i64,
        p.pc.overread_index as i64,
        p.pc.state64 as i64,
        c.profile as i64,
        c.chromaformat as i64,
        c.pict_type as i64,
        c.broadcast as i64,
        c.interlace as i64,
        c.psf as i64,
        c.tff as i64,
        c.rff as i64,
        c.rptfrm as i64,
        c.max_b_frames as i64,
        c.quantizer_mode as i64,
        c.field_mode as i64,
        c.fcm as i64,
        c.fptype as i64,
        c.refdist_flag as i64,
        c.extended_mv as i64,
        c.dquant as i64,
        c.vstransform as i64,
        c.overlap as i64,
        c.postprocflag as i64,
        c.hrd_param_flag as i64,
        c.hrd_num_leaky_buckets as i64,
        c.pqindex as i64,
        c.pq as i64,
        c.halfpq as i64,
        c.pquantizer as i64,
        c.bfraction as i64,
        c.bfraction_lut_index as i64,
        c.rangered as i64,
        c.rangeredfrm as i64,
        c.res_rtm_flag as i64,
        c.level as i64,
        c.max_coded_width as i64,
        c.max_coded_height as i64,
        c.color_prim as i64,
        c.transfer_char as i64,
        c.matrix_coef as i64,
        c.frmrtq_postproc as i64,
        c.bitrtq_postproc as i64,
        c.loop_filter as i64,
        c.multires as i64,
        c.res_fasttx as i64,
        c.fastuvmc as i64,
        c.extended_dmv as i64,
        c.resync_marker as i64,
        c.res_x8 as i64,
        c.res_sprite as i64,
        c.res_y411 as i64,
        c.broken_link as i64,
        c.closed_entry as i64,
        c.panscanflag as i64,
        c.refdist as i64,
        c.frfd as i64,
        c.brfd as i64,
        c.numref as i64,
        c.reffield as i64,
        c.cur_field_type as i64,
        c.ref_field_type[0] as i64,
        c.ref_field_type[1] as i64,
        c.p_frame_skipped as i64,
        c.uvsamp as i64,
        c.postproc as i64,
        c.dquantfrm as i64,
        c.dqprofile as i64,
        c.dqsbedge as i64,
        c.dqbilevel as i64,
        c.altpq as i64,
        c.interpfrm as i64,
        c.bi_type as i64,
        c.respic as i64,
        c.first_pic_header_flag as i64,
        c.pic_header_flag as i64,
        c.second_field as i64,
        c.parse_only as i64,
        c.slice_context_count as i64,
        c.height as i64,
        c.mb_height as i64,
        c.finterpflag as i64,
        c.range_mapy_flag as i64,
        c.range_mapy as i64,
        c.range_mapuv_flag as i64,
        c.range_mapuv as i64,
        c.res_transtab as i64,
    ];
    v
}

fn fnv1a(d: &[u8]) -> u64 {
    let mut h = 1469598103934665603u64;
    for &b in d {
        h ^= u64::from(b);
        h = h.wrapping_mul(1099511628211);
    }
    h
}

// ---------------------------------------------------------------------------
// snapshot wrapper: exposes the private Vc1Parser state after each parse
// ---------------------------------------------------------------------------

struct SnapParser {
    inner: Vc1Parser,
    snap: Arc<Mutex<Vec<i64>>>,
}

impl ParserImpl for SnapParser {
    fn parse(
        &mut self,
        s: &mut AVCodecParserContext,
        avctx: &mut AVCodecContext,
        buf: &[u8],
    ) -> Result<(i32, Option<AVPacket>), i32> {
        let r = self.inner.parse(s, avctx, buf);
        *self.snap.lock().unwrap() = v_line(&self.inner);
        r
    }

    fn close(&mut self) {}

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VC1
    }
}

// ---------------------------------------------------------------------------
// replay
// ---------------------------------------------------------------------------

fn registry() -> ParserRegistry {
    let mut reg = ParserRegistry::new();
    reg.register(Vc1Parser::descriptor());
    reg
}

fn compare_call(
    case: &Case,
    call_idx: usize,
    index: i32,
    pkt: &Option<AVPacket>,
    s: &AVCodecParserContext,
    avctx: &AVCodecContext,
    snap: &[i64],
) {
    let call = &case.calls[call_idx];
    let ctx = format!("case {} call {call_idx}", case.name);
    assert_eq!(index, call.index, "{ctx}: index");
    let (size, bytes) = match pkt {
        Some(p) => (p.size() as i64, p.data().to_vec()),
        None => (0, Vec::new()),
    };
    assert_eq!(size, i64::from(call.pkt_size), "{ctx}: pkt_size");
    if let Some(hash) = call.pkt_hash {
        assert_eq!(fnv1a(&bytes), hash, "{ctx}: pkt_hash");
    } else {
        assert_eq!(bytes, call.pkt, "{ctx}: pkt bytes");
    }
    assert_eq!(s_line(s), call.s, "{ctx}: S line");
    assert_eq!(a_line(avctx), call.a, "{ctx}: A line");
    assert_eq!(snap, &call.v[..], "{ctx}: V line");
}

fn replay(case: &Case) {
    let reg = registry();
    if case.no_parser {
        assert!(
            av_parser_init(&reg, case.codec_id).is_none(),
            "case {}: expected no parser",
            case.name
        );
        return;
    }
    let snap = Arc::new(Mutex::new(Vec::<i64>::new()));
    let parser = SnapParser {
        inner: Vc1Parser::new(),
        snap: Arc::clone(&snap),
    };
    let mut s = AVCodecParserContext::new(Vc1Parser::descriptor());
    s.priv_data = Some(Box::new(parser));
    // The C av_parser_init() runs the parser's init callback; the local
    // factory cannot touch `s`, so invoke it explicitly (see vc1_parse_init).
    assert_eq!(vc1_parse_init(&mut s), 0);

    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = case.codec_id;
    if case.skip_loop_filter >= 0 {
        avctx.set_option_int("skip_loop_filter", case.skip_loop_filter);
    }
    if case.bf >= 0 {
        avctx.set_option_int("bf", case.bf);
    }
    if case.max_pixels >= 0 {
        avctx.set_option_int("max_pixels", case.max_pixels);
    }
    if case.lowres >= 0 {
        avctx.set_option_int("lowres", case.lowres);
    }
    if case.vs_w >= 0 && case.vs_h >= 0 {
        avctx.set_width_height(case.vs_w, case.vs_h);
    }
    if !case.extra.is_empty() {
        avctx.extradata = case.extra.clone();
        avctx.extradata_size = case.extra.len() as i32;
    }

    let mut off = 0usize;
    let mut call_idx = 0usize;
    while off < case.data.len() {
        let n = if case.chunk > 0 {
            (case.chunk as usize).min(case.data.len() - off)
        } else {
            case.data.len() - off
        };
        let pos = off as i64;
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &case.data[off..off + n], 0, 0, pos)
            .unwrap_or_else(|e| panic!("case {}: parse error {e}", case.name));
        let snap = snap.lock().unwrap();
        compare_call(case, call_idx, index, &pkt, &s, &avctx, &snap);
        drop(snap);
        assert!(index >= 0, "case {}: negative index {index}", case.name);
        off += index as usize;
        call_idx += 1;
        assert!(
            call_idx < case.calls.len(),
            "case {}: more calls than transcript",
            case.name
        );
    }
    // EOF flush (C passes a zeroed dummy buffer; the local API takes &[]).
    let pos = off as i64;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pos)
        .unwrap_or_else(|e| panic!("case {}: EOF parse error {e}", case.name));
    let snap = snap.lock().unwrap();
    compare_call(case, call_idx, index, &pkt, &s, &avctx, &snap);
    assert_eq!(
        call_idx + 1,
        case.calls.len(),
        "case {}: call count",
        case.name
    );
}

#[test]
fn oracle_replay() {
    let cases = parse_transcript(TRANSCRIPT);
    assert!(!cases.is_empty(), "empty transcript");
    for case in &cases {
        replay(case);
    }
}

// ---------------------------------------------------------------------------
// optional live gcc replay
// ---------------------------------------------------------------------------

/// Recompiles the committed C harness against a FFmpeg 9.1 static build
/// and compares a fresh transcript against the embedded fixtures.
/// Skips (no-op) when gcc, the FFmpeg 9.1 source tree or the static build
/// is unavailable.
#[test]
fn gcc_oracle_live_replay() {
    let harness_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vc1_parser_harness");
    let ffmpeg9_src = std::env::var("FFMPEG9_SRC")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.join("libavcodec/vc1.c").exists())
        .or_else(|| {
            let p = std::path::PathBuf::from("/home/vscode/ffmpeg9");
            (p.join("libavcodec/vc1.c").exists()).then_some(p)
        });
    let ffmpeg9_inst = std::env::var("FFMPEG9_INST")
        .ok()
        .map(std::path::PathBuf::from)
        .filter(|p| p.join("lib/libavcodec.a").exists())
        .or_else(|| {
            let p = std::path::PathBuf::from("/home/vscode/ffmpeg9-inst");
            (p.join("lib/libavcodec.a").exists()).then_some(p)
        });
    let (Some(src), Some(inst)) = (ffmpeg9_src, ffmpeg9_inst) else {
        eprintln!("gcc_oracle_live_replay: no FFmpeg 9.1 tree/build, skipping");
        return;
    };
    let gcc = std::process::Command::new("gcc")
        .arg("--version")
        .output();
    if gcc.as_ref().map_or(true, |o| !o.status.success()) {
        eprintln!("gcc_oracle_live_replay: no gcc, skipping");
        return;
    }

    let work = std::env::temp_dir().join("rustmpeg_vc1_parser_harness");
    std::fs::create_dir_all(&work).unwrap();
    let exe = work.join("harness");
    let status = std::process::Command::new("gcc")
        .arg("-O2")
        .arg("-fwrapv")
        .arg("-I")
        .arg(&src)
        .arg("-I")
        .arg(src.join("libavcodec"))
        .arg("-I")
        .arg(src.join("libavutil"))
        .arg("-o")
        .arg(&exe)
        .arg(harness_dir.join("harness.c"))
        .arg("-L")
        .arg(inst.join("lib"))
        .arg("-lavcodec")
        .arg("-lavutil")
        .arg("-lswresample")
        .arg("-lm")
        .arg("-lz")
        .arg("-latomic")
        .arg("-pthread")
        .arg("-llzma")
        .status()
        .expect("gcc spawn");
    assert!(status.success(), "gcc build of the C harness failed");

    let out = std::process::Command::new(&exe)
        .output()
        .expect("harness spawn");
    assert!(out.status.success(), "harness run failed");
    let fresh = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        fresh, TRANSCRIPT,
        "live harness transcript differs from the embedded fixtures"
    );
    std::fs::remove_dir_all(&work).ok();
}
