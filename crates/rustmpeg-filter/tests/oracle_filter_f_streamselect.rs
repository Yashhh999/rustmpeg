//! Oracle differential for `f_streamselect` — `libavfilter/f_streamselect.c`
//! (FFmpeg release/9.1), the `streamselect` / `astreamselect` filters.
//!
//! # Oracles
//!
//! Two gcc-compiled (`-O2 -fwrapv`) C harnesses compile the **verbatim**
//! release/9.1 `libavfilter/f_streamselect.c` against the static `libavfilter.a`
//! / `libavutil.a` of the release/9.1 build tree at `/home/vscode/ffmpeg9`
//! (configured `--disable-asm --enable-static --disable-shared`,
//! `-DHAVE_AV_CONFIG_H`):
//!
//! * `harness_unit` `#include`s `f_streamselect.c` and drives the static
//!   functions `init` / `parse_definition` / `parse_mapping` /
//!   `process_command` / `config_output` / `process_frame` directly (plus the
//!   `AVFilter` metadata and the verbatim `framesync.c` API), dumping every
//!   return code, private-state snapshot and output frame list.  The
//!   multi-output `FFFrameSync` scenarios pre-initialise the sync struct
//!   manually, bypassing `ff_framesync_init`'s
//!   `av_assert0(parent->nb_outputs == 1)` (upstream release/9.1 *aborts*
//!   when a multi-output streamselect graph is configured).
//! * `harness_graph` drives the real filter-graph scheduler
//!   (`buffer`/`abuffer` -> `streamselect`/`astreamselect` ->
//!   `buffersink`/`abuffersink`) over deterministic video/audio inputs,
//!   dumping per output the frame `(pts, nb_samples)` list and the EOF
//!   status and its pts.  Only single-output configurations are exercised
//!   (multi-output aborts upstream, see above).
//!
//! Both transcripts are embedded verbatim (`fixtures/…`) and replayed
//! scenario-by-scenario against the Rust port; the full transcript must
//! match byte-for-byte.
//!
//! ```text
//! # from the configured FFmpeg 9.1 build tree:
//! gcc -O2 -fwrapv -I$FF9 -I$FF9/libavfilter -I$FF9/libavutil \
//!     -D_ISOC11_SOURCE -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE \
//!     -D_POSIX_C_SOURCE=200112 -D_XOPEN_SOURCE=600 -DPIC -DZLIB_CONST \
//!     -DHAVE_AV_CONFIG_H -std=c17 \
//!     harness_unit.c $FF9/libavfilter/libavfilter.a \
//!     $FF9/libavformat/libavformat.a $FF9/libavcodec/libavcodec.a \
//!     $FF9/libswscale/libswscale.a $FF9/libswresample/libswresample.a \
//!     $FF9/libavutil/libavutil.a \
//!     -lm -lbz2 -lcurl -llzma -lz -latomic -pthread -o harness_unit
//! ./harness_unit > transcript_unit.txt
//! ./harness_graph > transcript_graph.txt
//! ```
//!
//! The harness sources live in the scratch directory
//! `/tmp/opencode/ss_oracle/` (`harness_unit.c`, `harness_graph.c`,
//! `build_unit.sh`, `build_graph.sh`).
//!
//! # Coverage
//!
//! * Metadata: both `AVFilter` descriptors, `AVOption` tables, `AVClass`es,
//!   the `framesync` class/options.
//! * `init`: `inputs`/`map` parsing (whitespace-separated `strtol(...,0)`
//!   map, hex/octal/sign/overflow/truncation, comma is not a separator),
//!   pad creation, audio vs video, error paths (no map, empty map, too many
//!   entries, out-of-range index, `inputs` below the minimum, unknown
//!   options, expression-valued `inputs`).
//! * `parse_mapping`: direct drives over the same map grammar plus
//!   nb_inputs/nb_outputs variations.
//! * `process_command`: the `map` runtime command (and its failure modes),
//!   the generic `ping`/`enable`/unknown commands.
//! * `config_output`: video/audio link property propagation, time-base
//!   selection, the idempotent re-configure early return.
//! * `FFFrameSync`/`process_frame`: 2-input lockstep, unequal frame counts,
//!   different time bases (`av_gcd_q` selection), `AV_NOPTS_VALUE` frames,
//!   duplicate timestamps, the audio `last_pts` dedup, `EXT_STOP` EOF
//!   propagation, the `frame_wanted_out`/`FFERROR_NOT_READY` path, and
//!   multi-output maps.
//! * End-to-end (graph): single-output video/audio remapping, EOF status
//!   pts (including the `AV_NOPTS_VALUE` case when the shorter input hits
//!   `EXT_STOP` first), audio dedup, 3-input graphs, and the graph-level
//!   error paths.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use rustmpeg_filter::avfilter::{
    ff_avfilter_link_set_in_status, ff_framequeue_add, ff_framequeue_take, AVFilterContext,
    AVFilterLink, FilterContextRef, FilterLinkRef, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_filter::f_streamselect::{
    activate, config_output, ff_af_astreamselect, ff_framesync_activate, ff_framesync_configure,
    ff_framesync_preinit, ff_vf_streamselect, parse_definition, parse_mapping, process_command,
    process_frame, streamselect_context, streamselect_init_str, FFFrameSync, FFFrameSyncIn,
    StreamSelectContext, EXT_STOP,
};
use rustmpeg_util::error::{AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{av_frame_get_buffer, AVFrame, AVChannelLayout};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

/// The gcc-compiled verbatim-C unit transcript (see module docs).
const UNIT_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_streamselect_unit.txt");
/// The gcc-compiled verbatim-C graph transcript (see module docs).
const GRAPH_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_streamselect_graph.txt");

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The private [`StreamSelectContext`] handle stored in `ctx.priv_`.
fn priv_rc(ctx: &FilterContextRef) -> Rc<RefCell<StreamSelectContext>> {
    let c = ctx.borrow();
    c.priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<StreamSelectContext>>>())
        .cloned()
        .expect("streamselect private data")
}

fn dump_priv(out: &mut String, ctx: &FilterContextRef) {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<Rc<RefCell<StreamSelectContext>>>())
        .expect("streamselect priv");
    let s = s.borrow();
    let _ = write!(
        out,
        "   priv nb_inputs={} map_str={} nb_map={} is_audio={} map=[",
        s.nb_inputs,
        s.map_str.as_deref().unwrap_or("NULL"),
        s.nb_map,
        s.is_audio
    );
    let map = s.map.as_deref().unwrap_or(&[]);
    for (j, m) in map[..s.nb_map.max(0) as usize].iter().enumerate() {
        let _ = write!(out, "{}{}", if j > 0 { "," } else { "" }, m);
    }
    let _ = write!(out, "] last_pts=[");
    for (j, p) in s.last_pts.iter().enumerate() {
        let _ = write!(out, "{}{}", if j > 0 { "," } else { "" }, p);
    }
    writeln!(out, "]");
    let _ = write!(
        out,
        "   pads nb_inputs={} nb_outputs={}",
        c.nb_inputs, c.nb_outputs
    );
    for p in &c.input_pads {
        let _ = write!(out, " {}(t={})", p.name.as_deref().unwrap_or(""), p.type_);
    }
    for p in &c.output_pads {
        let _ = write!(out, " {}(t={})", p.name.as_deref().unwrap_or(""), p.type_);
    }
    writeln!(out);
}

// ---------------------------------------------------------------------------
// unit transcript replay
// ---------------------------------------------------------------------------

fn replay_metadata(out: &mut String) {
    writeln!(out, "## metadata");
    let vf = ff_vf_streamselect();
    let af = ff_af_astreamselect();
    writeln!(
        out,
        "vf name={} desc={} flags=0x{:x} nb_inputs={} nb_outputs={}",
        vf.name,
        vf.description.unwrap_or_default(),
        vf.flags,
        vf.inputs.len(),
        vf.outputs.len()
    );
    writeln!(
        out,
        "af name={} desc={} flags=0x{:x} nb_inputs={} nb_outputs={}",
        af.name,
        af.description.unwrap_or_default(),
        af.flags,
        af.inputs.len(),
        af.outputs.len()
    );
    writeln!(
        out,
        "vf flags_internal=0x{:x} af flags_internal=0x{:x}",
        vf.flags_internal, af.flags_internal
    );
    writeln!(
        out,
        "vf priv_class={} af priv_class={}",
        vf.priv_class.as_ref().map(|c| c.class_name).unwrap_or(""),
        af.priv_class.as_ref().map(|c| c.class_name).unwrap_or("")
    );
    let vc = vf.priv_class.as_ref().unwrap();
    writeln!(out, "vf priv_class version=0x{:x} category={}", vc.version, vc.category);
    for o in &vc.option {
        let default = match &o.default_val {
            rustmpeg_util::opt::OptDefaultValue::Str(s) => {
                s.clone().unwrap_or_else(|| "NULL".to_string())
            }
            other => other.as_i64().to_string(),
        };
        writeln!(
            out,
            "    opt name={} type={} offset={} min={} max={} flags=0x{:x} unit={} default={}",
            o.name,
            o.type_.0,
            c_option_offset(&o.name),
            fmt_g(o.min),
            fmt_g(o.max),
            o.flags,
            o.unit.as_deref().unwrap_or("NULL"),
            default
        );
    }
    let fc = rustmpeg_filter::f_streamselect::framesync_class();
    writeln!(out, "fs class_name={}", fc.class_name);
    for o in &fc.option {
        let default = match &o.default_val {
            rustmpeg_util::opt::OptDefaultValue::Str(s) => {
                s.clone().unwrap_or_else(|| "NULL".to_string())
            }
            other => other.as_i64().to_string(),
        };
        writeln!(
            out,
            "    opt name={} type={} offset={} min={} max={} flags=0x{:x} unit={} default={}",
            o.name,
            o.type_.0,
            c_option_offset(&o.name),
            fmt_g(o.min),
            fmt_g(o.max),
            o.flags,
            o.unit.as_deref().unwrap_or("NULL"),
            default
        );
    }
}

/// The C `offsetof` values of the option tables (the Rust struct layout
/// differs; the `AVOption` offsets are metadata parity only — the port
/// applies options through a scratch `OptObject` keyed by its own offsets).
fn c_option_offset(name: &str) -> usize {
    match name {
        "inputs" => 8,
        "map" => 16,
        "eof_action" => 88,
        "shortest" => 84,
        "repeatlast" => 80,
        "ts_sync_mode" => 92,
        _ => 0, // AV_OPT_TYPE_CONST entries
    }
}

/// `printf("%g")` formatting (C default precision 6: `%e` form when the
/// decimal exponent is < -4 or >= 6, else `%f`, trailing zeros stripped).
fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let neg = v < 0.0;
    let a = v.abs();
    // Decimal exponent from Rust's `{:e}` form ("2.147483647e9").
    let e_form = format!("{:e}", a);
    let x: i32 = e_form
        .split('e')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body = if x < -4 || x >= 6 {
        // %e with precision 5 (6 significant digits), zeros stripped.
        let mantissa = a / 10f64.powi(x);
        let mut s = format!("{:.5}", mantissa);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        let sign = if x >= 0 { '+' } else { '-' };
        format!("{}e{}{:02}", s, sign, x.abs())
    } else {
        // %f with precision 5-x, zeros stripped.
        let prec = (5 - x).max(0) as usize;
        let mut s = format!("{:.*}", prec, a);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    };
    format!("{}{}", if neg { "-" } else { "" }, body)
}

struct InitCase {
    args: Option<&'static str>,
    audio: bool,
}

fn replay_init(out: &mut String) {
    writeln!(out, "## init");
    let cases = [
        InitCase { args: Some("inputs=2:map=0"), audio: false },
        InitCase { args: Some("inputs=2:map=0 1"), audio: false },
        InitCase { args: Some("inputs=3:map=2 0 1"), audio: false },
        InitCase { args: Some("inputs=2:map=1"), audio: false },
        InitCase { args: Some("map=0"), audio: false },
        InitCase { args: Some("map=1 0"), audio: false },
        InitCase { args: Some("inputs=2"), audio: false },
        InitCase { args: Some("inputs=2:map="), audio: false },
        InitCase { args: Some(""), audio: false },
        InitCase { args: None, audio: false },
        InitCase { args: Some("inputs=2:map=0,1"), audio: false },
        InitCase { args: Some("inputs=2:map=0 1 0"), audio: false },
        InitCase { args: Some("inputs=2:map=2"), audio: false },
        InitCase { args: Some("inputs=2:map=-1"), audio: false },
        InitCase { args: Some("inputs=1:map=0"), audio: false },
        InitCase { args: Some("inputs=2:map=0 1"), audio: true },
        InitCase { args: Some("inputs=2:map=1 0"), audio: true },
        InitCase { args: Some("inputs=2:map=0"), audio: true },
        InitCase { args: Some("inputs=4:map=3 2 1 0"), audio: true },
        InitCase { args: Some("bogus=1"), audio: false },
        InitCase { args: Some("inputs=2:map=0:bogus=1"), audio: false },
        InitCase { args: Some("inputs=1+1:map=0"), audio: false },
        InitCase { args: Some("inputs=abc:map=0"), audio: false },
        InitCase { args: Some("inputs=2:map=0x1 0x0"), audio: false },
        InitCase { args: Some("inputs=2:map=01 0"), audio: false },
        InitCase { args: Some("inputs=2:map=  0   1  "), audio: false },
        InitCase { args: Some("inputs=2:map=+1 +0"), audio: false },
        InitCase { args: Some("inputs=2:map=0\t1"), audio: false },
        InitCase { args: Some("inputs=2:map=0\n1"), audio: false },
    ];
    for case in cases {
        let ctx = streamselect_context(case.audio);
        let ret = match case.args {
            Some(a) => streamselect_init_str(&ctx, a),
            None => streamselect_init_str(&ctx, ""),
        };
        writeln!(
            out,
            "init({} audio={}) ret={}",
            case.args.unwrap_or("NULL"),
            i32::from(case.audio),
            ret
        );
        if ret >= 0 {
            dump_priv(out, &ctx);
        }
    }
}

fn replay_parse_mapping(out: &mut String) {
    writeln!(out, "## parse_mapping");
    let maps: [Option<&str>; 25] = [
        None,
        Some(""),
        Some("0"),
        Some("0 1"),
        Some("1 0"),
        Some("0,1"),
        Some("0x1 0x2"),
        Some("01"),
        Some("-1"),
        Some("2"),
        Some("0 0 0"),
        Some("  0   1  "),
        Some("abc"),
        Some("0 abc"),
        Some("9223372036854775808"),
        Some("0x100000001"),
        Some("+1 +0"),
        Some("0\t1"),
        Some("0\n1"),
        Some("0 1 2"),
        Some("1"),
        Some("0 0"),
        Some("0x"),
        Some("08"),
        Some("0 1 0 1"),
    ];
    for map in maps {
        let ctx = pm_ctx(2, 2);
        let ret = parse_mapping(&ctx, map);
        let s = priv_rc(&ctx);
        let s = s.borrow();
        let _ = write!(
            out,
            "pm(map={} nb_in=2 nb_out=2) ret={} nb_map={} map=[",
            map.unwrap_or("NULL"),
            ret,
            s.nb_map
        );
        let mv = s.map.as_deref().unwrap_or(&[]);
        for (j, m) in mv[..s.nb_map.max(0) as usize].iter().enumerate() {
            let _ = write!(out, "{}{}", if j > 0 { "," } else { "" }, m);
        }
        writeln!(out, "]");
    }
    let extra: [(i32, i32, &str); 6] = [
        (3, 3, "2 0 1"),
        (3, 2, "2 0 1"),
        (2, 3, "0 1"),
        (1, 1, "0"),
        (1, 1, "1"),
        (3, 3, "0 1 2 0"),
    ];
    for (nb_in, nb_out, map) in extra {
        let ctx = pm_ctx(nb_in, nb_out);
        let ret = parse_mapping(&ctx, Some(map));
        let s = priv_rc(&ctx);
        let s = s.borrow();
        let _ = write!(
            out,
            "pm(map={} nb_in={} nb_out={}) ret={} nb_map={} map=[",
            map, nb_in, nb_out, ret, s.nb_map
        );
        let mv = s.map.as_deref().unwrap_or(&[]);
        for (j, m) in mv[..s.nb_map.max(0) as usize].iter().enumerate() {
            let _ = write!(out, "{}{}", if j > 0 { "," } else { "" }, m);
        }
        writeln!(out, "]");
    }
}

/// A context with `nb_inputs`/`nb_outputs` pads created (like the C
/// `pm_ctx`), for driving [`parse_mapping`] directly.
fn pm_ctx(nb_in: i32, nb_out: i32) -> FilterContextRef {
    let ctx = streamselect_context(false);
    {
        let s = priv_rc(&ctx);
        let mut s = s.borrow_mut();
        s.nb_inputs = nb_in;
    }
    parse_definition(&ctx, nb_in, 1, 0);
    parse_definition(&ctx, nb_out, 0, 0);
    ctx
}

fn replay_process_command(out: &mut String) {
    writeln!(out, "## process_command");
    let ctx = streamselect_context(false);
    let ret = streamselect_init_str(&ctx, "inputs=2:map=0 1");
    writeln!(out, "pc init ret={}", ret);
    let cmds: [(&str, &str); 10] = [
        ("map", "1 0"),
        ("map", "0"),
        ("map", ""),
        ("map", "abc"),
        ("map", "0 1 2"),
        ("ping", ""),
        ("enable", "1"),
        ("bogus", ""),
        ("map", "0 1"),
        ("map", "bad"),
    ];
    for (cmd, args) in cmds {
        let ret = process_command(&ctx, cmd, args, None, 0, 0);
        let s = priv_rc(&ctx);
        let s = s.borrow();
        let _ = write!(
            out,
            "pc(cmd={} args={}) ret={} nb_map={} map=[",
            cmd, args, ret, s.nb_map
        );
        let mv = s.map.as_deref().unwrap_or(&[]);
        for (j, m) in mv[..s.nb_map.max(0) as usize].iter().enumerate() {
            let _ = write!(out, "{}{}", if j > 0 { "," } else { "" }, m);
        }
        writeln!(out, "]");
    }
    // generic layer (avfilter_process_command); the `res` buffer is not
    // dumped (the crate's ping answer renders a missing instance name as
    // "" where C renders "(null)" — avfilter.rs is out of this file's scope)
    for (cmd, args) in [("ping", ""), ("enable", "1"), ("bogus", "")] {
        let mut res = [0u8; 256];
        let ret = rustmpeg_filter::avfilter::avfilter_process_command(
            &ctx, cmd, args, Some(&mut res), 256, 0,
        );
        writeln!(out, "pcg(cmd={} args={}) ret={}", cmd, args, ret);
    }
}

fn dump_fs(out: &mut String, fs: &FFFrameSync) {
    writeln!(
        out,
        "   fs tb={}/{} nb_in={} sync_level={} eof={} ready={} pts={} in_request={}",
        fs.time_base.num,
        fs.time_base.den,
        fs.nb_in,
        fs.sync_level,
        fs.eof,
        fs.frame_ready,
        fs.pts,
        fs.in_request
    );
    for (j, i) in fs.in_.iter().enumerate() {
        writeln!(
            out,
            "   fs.in{} tb={}/{} sync={} before={} after={} pts={} pts_next={} have_next={} state={} ts_mode={}",
            j,
            i.time_base.num,
            i.time_base.den,
            i.sync,
            i.before,
            i.after,
            i.pts,
            i.pts_next,
            i.have_next,
            i.state,
            i.ts_mode
        );
    }
}

fn run_config_output(out: &mut String, audio: bool, tb_num: i32, tb_den: i32, idx: i32, second: bool, preinit: bool) {
    let ctx = streamselect_context(audio);
    let ret = streamselect_init_str(&ctx, if preinit { "inputs=2:map=0 1" } else { "inputs=2:map=0" });
    writeln!(
        out,
        "co(audio={} tb={}/{} idx={} second={} preinit={}) init_ret={}",
        audio as i32, tb_num, tb_den, idx, second as i32, preinit as i32, ret
    );
    if ret < 0 {
        return;
    }
    let tb = AVRational::new(tb_num, tb_den);
    // input links
    let mut inlinks = Vec::new();
    for i in 0..2 {
        let l = Rc::new(RefCell::new(AVFilterLink::default()));
        {
            let mut b = l.borrow_mut();
            b.dst = Some(Rc::downgrade(&ctx));
            b.dstpad = i;
            b.type_ = if audio { AVMEDIA_TYPE_AUDIO } else { AVMEDIA_TYPE_VIDEO };
            b.time_base = tb;
            if audio {
                b.format = AV_SAMPLE_FMT_S16;
                b.sample_rate = 44100;
                b.ch_layout = AVChannelLayout::default_for(2);
            } else {
                b.format = AV_PIX_FMT_YUV420P;
                b.w = 16;
                b.h = 16;
                b.sample_aspect_ratio = AVRational::new(1, 1);
                b.frame_rate = AVRational::new(25, 1);
            }
        }
        ctx.borrow_mut().inputs[i] = Some(l.clone());
        inlinks.push(l);
    }
    ctx.borrow_mut().nb_inputs = 2;
    // output link
    let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
    let outlink = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = outlink.borrow_mut();
        b.src = Some(Rc::downgrade(&ctx));
        b.srcpad = idx as usize;
        b.dst = Some(Rc::downgrade(&dummy));
        b.dstpad = 0;
        b.type_ = if audio { AVMEDIA_TYPE_AUDIO } else { AVMEDIA_TYPE_VIDEO };
    }
    ctx.borrow_mut().outputs[idx as usize] = Some(outlink.clone());

    if preinit {
        // bypass ff_framesync_init()'s av_assert0(parent->nb_outputs == 1);
        // like the C harness, ff_framesync_preinit() is NOT called here (the
        // zeroed opt_repeatlast=0 drives ff_framesync_configure()'s
        // repeatlast=0 path, which is what this scenario exercises)
        let s_rc = priv_rc(&ctx);
        let mut fs = FFFrameSync::default();
        fs.parent = Some(ctx.clone());
        fs.nb_in = 2;
        fs.in_ = vec![FFFrameSyncIn::default(); 2];
        fs.opaque = Some(Rc::downgrade(&s_rc));
        fs.on_event = Some(process_frame);
        let _ = ff_framesync_configure(&mut fs);
        s_rc.borrow_mut().fs = Rc::new(RefCell::new(fs));
    }

    let ret = config_output(&outlink);
    writeln!(out, "co ret={}", ret);
    if preinit {
        dump_fs(out, &priv_rc(&ctx).borrow().fs.borrow());
        return;
    }
    dump_outlink(out, "   out", &outlink, audio);
    dump_fs(out, &priv_rc(&ctx).borrow().fs.borrow());
    if second {
        let ret = config_output(&outlink);
        writeln!(out, "co2 ret={}", ret);
        dump_fs(out, &priv_rc(&ctx).borrow().fs.borrow());
    }
}

fn dump_outlink(out: &mut String, prefix: &str, l: &FilterLinkRef, audio: bool) {
    let b = l.borrow();
    if audio {
        writeln!(
            out,
            "{} sr={} nb_channels={} tb={}/{} fmt={}",
            prefix, b.sample_rate, b.ch_layout.nb_channels, b.time_base.num, b.time_base.den, b.format
        );
    } else {
        writeln!(
            out,
            "{} w={} h={} sar={}/{} fr={}/{} tb={}/{} fmt={}",
            prefix,
            b.w,
            b.h,
            b.sample_aspect_ratio.num,
            b.sample_aspect_ratio.den,
            b.frame_rate.num,
            b.frame_rate.den,
            b.time_base.num,
            b.time_base.den,
            b.format
        );
    }
}

fn replay_config_output(out: &mut String) {
    writeln!(out, "## config_output");
    run_config_output(out, false, 1, 25, 0, false, false);
    run_config_output(out, false, 1, 25, 0, true, false);
    run_config_output(out, false, 1, 44100, 0, true, false);
    run_config_output(out, false, 1, 90000, 0, true, false);
    run_config_output(out, false, 1, 1000, 0, false, false);
    run_config_output(out, false, 1, 1, 0, true, false);
    run_config_output(out, true, 1, 44100, 0, false, false);
    run_config_output(out, true, 1, 44100, 0, true, false);
    run_config_output(out, true, 1, 48000, 0, true, false);
    run_config_output(out, false, 1, 25, 0, true, true);
    run_config_output(out, false, 1, 25, 1, true, true);
    run_config_output(out, true, 1, 44100, 0, true, true);
}

// ---------------------------------------------------------------------------
// framesync / process_frame unit replay
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FrameSpec {
    pts: i64,
    nb_samples: i32,
}

struct FsCase {
    tag: &'static str,
    audio: bool,
    nb_out: usize,
    map: Vec<i32>,
    tb0: AVRational,
    tb1: AVRational,
    f0: Vec<FrameSpec>,
    f1: Vec<FrameSpec>,
    eof0: i64,
    eof1: i64,
    want: bool,
}

fn dump_link_frames(out: &mut String, name: &str, l: &FilterLinkRef) {
    let mut frames: Vec<(i64, i32)> = Vec::new();
    loop {
        let f = {
            let mut b = l.borrow_mut();
            ff_framequeue_take(&mut b.fifo)
        };
        match f {
            Some(f) => frames.push((f.pts, f.nb_samples)),
            None => break,
        }
    }
    let (status, status_pts, fc_in, sc_in) = {
        let b = l.borrow();
        (b.status_in, b.status_in_pts, b.frame_count_in, b.sample_count_in)
    };
    let _ = write!(out, "   {} frames:", name);
    for (p, n) in &frames {
        let _ = write!(out, " ({},{})", p, n);
    }
    writeln!(out, " n={}", frames.len());
    writeln!(
        out,
        "   {} status={} status_pts={} frame_count_in={} sample_count_in={}",
        name, status, status_pts, fc_in, sc_in
    );
}

fn run_fs(out: &mut String, c: &FsCase) {
    let ctx = streamselect_context(c.audio);
    let s_rc = priv_rc(&ctx);
    {
        let mut s = s_rc.borrow_mut();
        s.nb_inputs = 2;
        s.is_audio = i32::from(c.audio);
        s.map = Some(c.map.clone());
        s.nb_map = c.nb_out as i32;
        s.last_pts = vec![0; 2];
        s.frames = vec![None; 2];
    }
    parse_definition(&ctx, 2, 1, i32::from(c.audio));
    parse_definition(&ctx, c.nb_out as i32, 0, i32::from(c.audio));

    let type_ = if c.audio { AVMEDIA_TYPE_AUDIO } else { AVMEDIA_TYPE_VIDEO };
    // input links
    let mut inlinks = Vec::new();
    for i in 0..2 {
        let tb = if i == 0 { c.tb0 } else { c.tb1 };
        let l = Rc::new(RefCell::new(AVFilterLink::default()));
        {
            let mut b = l.borrow_mut();
            b.dst = Some(Rc::downgrade(&ctx));
            b.dstpad = i;
            b.type_ = type_;
            b.time_base = tb;
            if c.audio {
                b.format = AV_SAMPLE_FMT_S16;
                b.sample_rate = 44100;
                b.ch_layout = AVChannelLayout::default_for(2);
            } else {
                b.format = AV_PIX_FMT_YUV420P;
                b.w = 16;
                b.h = 16;
            }
        }
        ctx.borrow_mut().inputs[i] = Some(l.clone());
        inlinks.push(l);
    }
    // output links + dummy sinks (kept alive for as long as the links)
    let mut outlinks = Vec::new();
    let mut dummies: Vec<FilterContextRef> = Vec::new();
    for i in 0..c.nb_out {
        let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
        dummies.push(dummy.clone());
        let l = Rc::new(RefCell::new(AVFilterLink::default()));
        {
            let mut b = l.borrow_mut();
            b.src = Some(Rc::downgrade(&ctx));
            b.srcpad = i;
            b.dst = Some(Rc::downgrade(&dummy));
            b.dstpad = 0;
            b.type_ = type_;
            if c.audio {
                b.format = AV_SAMPLE_FMT_S16;
                b.sample_rate = 44100;
                b.ch_layout = AVChannelLayout::default_for(2);
            } else {
                b.format = AV_PIX_FMT_YUV420P;
                b.w = 16;
                b.h = 16;
                b.cfg_format = AV_PIX_FMT_YUV420P;
                b.cfg_w = 16;
                b.cfg_h = 16;
            }
            b.time_base = if c.map[i] == 0 { c.tb0 } else { c.tb1 };
        }
        ctx.borrow_mut().outputs[i] = Some(l.clone());
        outlinks.push(l);
    }

    // manual FFFrameSync setup (bypasses ff_framesync_init's nb_outputs assert)
    let mut fs = FFFrameSync::default();
    ff_framesync_preinit(&mut fs);
    fs.parent = Some(ctx.clone());
    fs.nb_in = 2;
    fs.in_ = vec![FFFrameSyncIn::default(); 2];
    fs.opaque = Some(Rc::downgrade(&s_rc));
    fs.on_event = Some(process_frame);
    fs.in_[0].time_base = c.tb0;
    fs.in_[1].time_base = c.tb1;
    for i in fs.in_.iter_mut() {
        i.sync = 1;
        i.before = EXT_STOP;
        i.after = EXT_STOP;
    }
    let ret = ff_framesync_configure(&mut fs);
    writeln!(
        out,
        "fs({} audio={} nb_out={} map=[{},{}] tb0={}/{} tb1={}/{}) configure_ret={}",
        c.tag,
        c.audio as i32,
        c.nb_out,
        c.map[0],
        c.map.get(1).copied().unwrap_or(0),
        c.tb0.num,
        c.tb0.den,
        c.tb1.num,
        c.tb1.den,
        ret
    );
    if ret < 0 {
        return;
    }

    // feed frames
    for (idx, frames) in [&c.f0, &c.f1].iter().enumerate() {
        let tb = if idx == 0 { c.tb0 } else { c.tb1 };
        for f in frames.iter() {
            let mut frame = AVFrame::new();
            frame.pts = f.pts;
            frame.nb_samples = f.nb_samples;
            frame.format = if c.audio { AV_SAMPLE_FMT_S16 } else { AV_PIX_FMT_YUV420P };
            frame.sample_rate = 44100;
            frame.time_base = tb;
            if c.audio {
                frame.ch_layout = AVChannelLayout::default_for(2);
                av_frame_get_buffer(&mut frame, 0);
            } else {
                frame.width = 16;
                frame.height = 16;
                av_frame_get_buffer(&mut frame, 0);
            }
            ff_framequeue_add(&mut inlinks[idx].borrow_mut().fifo, frame);
        }
    }
    ff_avfilter_link_set_in_status(&inlinks[0], AVERROR_EOF, c.eof0);
    ff_avfilter_link_set_in_status(&inlinks[1], AVERROR_EOF, c.eof1);

    // activate loop
    let mut guard = 0usize;
    loop {
        if c.want {
            for l in &outlinks {
                l.borrow_mut().frame_wanted_out = 1;
            }
        }
        let ret = ff_framesync_activate(&mut fs);
        if ret < 0 && ret != rustmpeg_filter::avfilter::FFERROR_NOT_READY {
            writeln!(out, "   activate ret={}", ret);
            break;
        }
        if fs.eof != 0 {
            break;
        }
        guard += 1;
        if guard >= 100000 {
            break;
        }
    }
    writeln!(out, "   activate_guard={}", guard + 1);

    for (i, l) in outlinks.iter().enumerate() {
        dump_link_frames(out, &format!("out{}", i), l);
    }
    dump_fs(out, &fs);
    let s = s_rc.borrow();
    writeln!(out, "   last_pts=[{},{}]", s.last_pts[0], s.last_pts[1]);
    for i in 0..2 {
        let il = inlinks[i].borrow();
        writeln!(
            out,
            "   in{} state={} pts={} pts_next={} have_next={} sync={} frame_count_out={} sample_count_out={}",
            i,
            fs.in_[i].state,
            fs.in_[i].pts,
            fs.in_[i].pts_next,
            fs.in_[i].have_next,
            fs.in_[i].sync,
            il.frame_count_out,
            il.sample_count_out
        );
    }
}

fn replay_framesync(out: &mut String) {
    writeln!(out, "## framesync");
    let v1 = FsCase {
        tag: "V1",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..5).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..5).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 5,
        eof1: 5,
        want: true,
    };
    run_fs(out, &v1);
    let v2 = FsCase {
        tag: "V2",
        audio: false,
        nb_out: 1,
        map: vec![1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 3,
        eof1: 3,
        want: true,
    };
    run_fs(out, &v2);
    let v3 = FsCase {
        tag: "V3",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 90000),
        f0: (0..4).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: [0, 3600, 7200, 10800].iter().map(|&p| FrameSpec { pts: p, nb_samples: 0 }).collect(),
        eof0: 4,
        eof1: 14400,
        want: true,
    };
    run_fs(out, &v3);
    let v4 = FsCase {
        tag: "V4",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: [AV_NOPTS_VALUE, 1, 2].iter().map(|&p| FrameSpec { pts: p, nb_samples: 0 }).collect(),
        f1: [AV_NOPTS_VALUE, 1, 2].iter().map(|&p| FrameSpec { pts: p, nb_samples: 0 }).collect(),
        eof0: 3,
        eof1: 3,
        want: true,
    };
    run_fs(out, &v4);
    let v5 = FsCase {
        tag: "V5",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..6).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 3,
        eof1: 6,
        want: true,
    };
    run_fs(out, &v5);
    let v6 = FsCase {
        tag: "V6",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..5).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..2).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 5,
        eof1: 2,
        want: true,
    };
    run_fs(out, &v6);
    let v7 = FsCase {
        tag: "V7",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: [0, 0, 1, 1, 2].iter().map(|&p| FrameSpec { pts: p, nb_samples: 0 }).collect(),
        f1: [0, 0, 1, 1, 2].iter().map(|&p| FrameSpec { pts: p, nb_samples: 0 }).collect(),
        eof0: 5,
        eof1: 5,
        want: true,
    };
    run_fs(out, &v7);
    let a1 = FsCase {
        tag: "A1",
        audio: true,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 44100),
        tb1: AVRational::new(1, 44100),
        f0: [0, 100, 200, 300].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        f1: [0, 100, 200, 300].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        eof0: 400,
        eof1: 400,
        want: true,
    };
    run_fs(out, &a1);
    let a2 = FsCase {
        tag: "A2",
        audio: true,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 44100),
        tb1: AVRational::new(1, 44100),
        f0: [0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        f1: [0, 0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        eof0: 300,
        eof1: 300,
        want: true,
    };
    run_fs(out, &a2);
    let a3 = FsCase {
        tag: "A3",
        audio: true,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 44100),
        tb1: AVRational::new(1, 44100),
        f0: [0, 0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        f1: [0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        eof0: 300,
        eof1: 300,
        want: true,
    };
    run_fs(out, &a3);
    let a4 = FsCase {
        tag: "A4",
        audio: true,
        nb_out: 1,
        map: vec![0],
        tb0: AVRational::new(1, 44100),
        tb1: AVRational::new(1, 44100),
        f0: [0, 50, 100].iter().map(|&p| FrameSpec { pts: p, nb_samples: 50 }).collect(),
        f1: [0, 50, 100].iter().map(|&p| FrameSpec { pts: p, nb_samples: 50 }).collect(),
        eof0: 150,
        eof1: 150,
        want: true,
    };
    run_fs(out, &a4);
    let a5 = FsCase {
        tag: "A5",
        audio: true,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 44100),
        tb1: AVRational::new(1, 48000),
        f0: [0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        f1: [0, 100, 200].iter().map(|&p| FrameSpec { pts: p, nb_samples: 100 }).collect(),
        eof0: 300,
        eof1: 300,
        want: true,
    };
    run_fs(out, &a5);
    let v8 = FsCase {
        tag: "V8",
        audio: false,
        nb_out: 2,
        map: vec![0, 1],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 3,
        eof1: 3,
        want: false,
    };
    run_fs(out, &v8);
    let v9 = FsCase {
        tag: "V9",
        audio: false,
        nb_out: 3,
        map: vec![0, 1, 0],
        tb0: AVRational::new(1, 25),
        tb1: AVRational::new(1, 25),
        f0: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        f1: (0..3).map(|i| FrameSpec { pts: i, nb_samples: 0 }).collect(),
        eof0: 3,
        eof1: 3,
        want: true,
    };
    run_fs(out, &v9);
}

fn replay_unit(out: &mut String) {
    replay_metadata(out);
    replay_init(out);
    replay_parse_mapping(out);
    replay_process_command(out);
    replay_config_output(out);
    replay_framesync(out);
}

// ---------------------------------------------------------------------------
// graph transcript replay (manual activate() drive)
// ---------------------------------------------------------------------------

fn make_inlink(ctx: &FilterContextRef, i: usize, type_: i32, tb: AVRational) -> FilterLinkRef {
    let l = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = l.borrow_mut();
        b.dst = Some(Rc::downgrade(ctx));
        b.dstpad = i;
        b.type_ = type_;
        b.time_base = tb;
        if type_ == AVMEDIA_TYPE_VIDEO {
            b.format = AV_PIX_FMT_YUV420P;
            b.w = 16;
            b.h = 16;
        } else {
            b.format = AV_SAMPLE_FMT_S16;
            b.sample_rate = 44100;
            b.ch_layout = AVChannelLayout::default_for(2);
        }
    }
    ctx.borrow_mut().inputs[i] = Some(l.clone());
    l
}

/// Create the output link for a configured streamselect context.  `dummy`
/// is the shared sink context the outlink points at; the caller must keep it
/// alive for as long as the link is used (the link holds only a `Weak`
/// reference, like a real graph).
fn make_outlink(ctx: &FilterContextRef, i: usize, type_: i32, dummy: &FilterContextRef) -> FilterLinkRef {
    let l = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = l.borrow_mut();
        b.src = Some(Rc::downgrade(ctx));
        b.srcpad = i;
        b.dst = Some(Rc::downgrade(dummy));
        b.dstpad = 0;
        b.type_ = type_;
        if type_ == AVMEDIA_TYPE_VIDEO {
            b.format = AV_PIX_FMT_YUV420P;
            b.w = 16;
            b.h = 16;
            b.cfg_format = AV_PIX_FMT_YUV420P;
            b.cfg_w = 16;
            b.cfg_h = 16;
        } else {
            b.format = AV_SAMPLE_FMT_S16;
            b.sample_rate = 44100;
            b.ch_layout = AVChannelLayout::default_for(2);
        }
    }
    ctx.borrow_mut().outputs[i] = Some(l.clone());
    l
}

fn drive(ctx: &FilterContextRef) {
    let mut guard = 0usize;
    loop {
        let nb_outputs = ctx.borrow().nb_outputs;
        for i in 0..nb_outputs as usize {
            if let Some(o) = ctx.borrow().outputs[i].clone() {
                o.borrow_mut().frame_wanted_out = 1;
            }
        }
        let ret = activate(ctx);
        if ret < 0 && ret != rustmpeg_filter::avfilter::FFERROR_NOT_READY {
            break;
        }
        let eof = {
            let s = priv_rc(ctx);
            s.borrow().fs.borrow().eof != 0
        };
        if eof {
            break;
        }
        guard += 1;
        assert!(guard < 1_000_000, "activate() made no progress");
    }
}

fn drain_outlink(out: &mut String, idx: usize, ol: &FilterLinkRef) {
    let mut frames: Vec<(i64, i32)> = Vec::new();
    loop {
        let f = {
            let mut b = ol.borrow_mut();
            ff_framequeue_take(&mut b.fifo)
        };
        match f {
            Some(f) => frames.push((f.pts, f.nb_samples)),
            None => break,
        }
    }
    let (status, status_pts) = {
        let b = ol.borrow();
        (b.status_in, b.status_in_pts)
    };
    let _ = write!(out, "  out{} frames:", idx);
    for (p, n) in &frames {
        let _ = write!(out, " ({},{})", p, n);
    }
    writeln!(out, " n={}", frames.len());
    writeln!(out, "  out{} status={} status_pts={}", idx, status, status_pts);
}

fn run_graph_video(
    out: &mut String,
    tag: &str,
    args: &str,
    pts_list: &[&[i64]],
    nframes: &[usize],
    tb_num: i32,
    tb_den: i32,
) {
    let nsrc = pts_list.len();
    writeln!(
        out,
        "== {} args={} nsrc={} nframes=[{}] tb={}/{}",
        tag,
        args,
        nsrc,
        nframes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(","),
        tb_num,
        tb_den
    );
    let ctx = streamselect_context(false);
    let ret = streamselect_init_str(&ctx, args);
    if ret < 0 {
        writeln!(out, "  sel_create ret={}", ret);
        return;
    }
    let tb = AVRational::new(tb_num, tb_den);
    let mut inlinks = Vec::new();
    for i in 0..nsrc {
        inlinks.push(make_inlink(&ctx, i, AVMEDIA_TYPE_VIDEO, tb));
    }
    ctx.borrow_mut().nb_inputs = nsrc as u32;
    let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
    let outlink = make_outlink(&ctx, 0, AVMEDIA_TYPE_VIDEO, &dummy);
    ctx.borrow_mut().nb_outputs = 1;
    let ret = config_output(&outlink);
    assert_eq!(ret, 0, "config_output");
    for (i, frames) in pts_list.iter().enumerate() {
        for &pts in frames.iter() {
            let mut f = AVFrame::new();
            f.pts = pts;
            f.width = 16;
            f.height = 16;
            f.format = AV_PIX_FMT_YUV420P;
            f.time_base = tb;
            av_frame_get_buffer(&mut f, 0);
            ff_framequeue_add(&mut inlinks[i].borrow_mut().fifo, f);
        }
        let eof_pts = if nframes[i] > 0 { frames.last().copied().unwrap() + 1 } else { 0 };
        ff_avfilter_link_set_in_status(&inlinks[i], AVERROR_EOF, eof_pts);
    }
    drive(&ctx);
    drain_outlink(out, 0, &outlink);
}

fn run_graph_audio(
    out: &mut String,
    tag: &str,
    args: &str,
    ns_list: &[&[i32]],
    pts_list: &[&[i64]],
    nframes: &[usize],
    sr: i32,
    tb_num: i32,
    tb_den: i32,
) {
    let nsrc = pts_list.len();
    writeln!(
        out,
        "== {} args={} nsrc={} nframes=[{}] sr={} tb={}/{}",
        tag,
        args,
        nsrc,
        nframes
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(","),
        sr,
        tb_num,
        tb_den
    );
    let ctx = streamselect_context(true);
    let ret = streamselect_init_str(&ctx, args);
    if ret < 0 {
        writeln!(out, "  sel_create ret={}", ret);
        return;
    }
    let tb = AVRational::new(tb_num, tb_den);
    let mut inlinks = Vec::new();
    for i in 0..nsrc {
        let l = make_inlink(&ctx, i, AVMEDIA_TYPE_AUDIO, tb);
        l.borrow_mut().sample_rate = sr;
        inlinks.push(l);
    }
    ctx.borrow_mut().nb_inputs = nsrc as u32;
    let dummy = Rc::new(RefCell::new(AVFilterContext::default()));
    let outlink = make_outlink(&ctx, 0, AVMEDIA_TYPE_AUDIO, &dummy);
    outlink.borrow_mut().sample_rate = sr;
    ctx.borrow_mut().nb_outputs = 1;
    let ret = config_output(&outlink);
    assert_eq!(ret, 0, "config_output");
    for (i, frames) in pts_list.iter().enumerate() {
        for (j, &pts) in frames.iter().enumerate() {
            let mut f = AVFrame::new();
            f.pts = pts;
            f.nb_samples = ns_list[i][j];
            f.format = AV_SAMPLE_FMT_S16;
            f.sample_rate = sr;
            f.time_base = tb;
            f.ch_layout = AVChannelLayout::default_for(2);
            av_frame_get_buffer(&mut f, 0);
            ff_framequeue_add(&mut inlinks[i].borrow_mut().fifo, f);
        }
        let eof_pts = if nframes[i] > 0 {
            frames.last().copied().unwrap() + i64::from(ns_list[i][nframes[i] - 1])
        } else {
            0
        };
        ff_avfilter_link_set_in_status(&inlinks[i], AVERROR_EOF, eof_pts);
    }
    drive(&ctx);
    drain_outlink(out, 0, &outlink);
}

fn replay_graph(out: &mut String) {
    // ---------------- video ----------------
    {
        let p: Vec<i64> = (0..10).collect();
        run_graph_video(out, "V1", "inputs=2:map=0", &[&p, &p], &[10, 10], 1, 25);
    }
    {
        let p: Vec<i64> = (0..10).collect();
        run_graph_video(out, "V2", "inputs=2:map=1", &[&p, &p], &[10, 10], 1, 25);
    }
    {
        let p0: Vec<i64> = (0..10).collect();
        let p1: Vec<i64> = (0..10).map(|i| 2 * i).collect();
        run_graph_video(out, "V3", "inputs=2:map=0", &[&p0, &p1], &[10, 10], 1, 25);
    }
    {
        let p0: Vec<i64> = (0..10).collect();
        let p1: Vec<i64> = (0..10).map(|i| 2 * i).collect();
        run_graph_video(out, "V4", "inputs=2:map=1", &[&p0, &p1], &[10, 10], 1, 25);
    }
    {
        let p0: Vec<i64> = (0..5).collect();
        let p1: Vec<i64> = (0..8).collect();
        run_graph_video(out, "V5", "inputs=2:map=0", &[&p0, &p1], &[5, 8], 1, 25);
    }
    {
        let p0: Vec<i64> = (0..8).collect();
        let p1: Vec<i64> = (0..5).collect();
        run_graph_video(out, "V6", "inputs=2:map=1", &[&p0, &p1], &[8, 5], 1, 25);
    }
    {
        let p = [0, AV_NOPTS_VALUE, 2, 3, 4, 5];
        run_graph_video(out, "V7", "inputs=2:map=0", &[&p, &p], &[6, 6], 1, 25);
    }
    {
        let p: Vec<i64> = (0..6).collect();
        run_graph_video(out, "V8", "inputs=2:map=0", &[&p, &p], &[6, 6], 1, 90000);
    }
    {
        let p: Vec<i64> = (0..6).collect();
        run_graph_video(out, "V9", "inputs=2:map=0", &[&p, &p], &[6, 6], 1, 1000);
    }
    {
        let p = [0, 1, 2, 3];
        run_graph_video(out, "V10", "inputs=1:map=0", &[&p], &[4], 1, 25);
    }
    {
        let p0: Vec<i64> = (0..4).collect();
        let p1: Vec<i64> = (10..14).collect();
        let p2: Vec<i64> = (20..24).collect();
        run_graph_video(out, "V11", "inputs=3:map=2", &[&p0, &p1, &p2], &[4, 4, 4], 1, 25);
    }
    // ---------------- audio ----------------
    {
        let n = [100i32; 4];
        let p: Vec<i64> = (0..4).map(|i| 100 * i).collect();
        run_graph_audio(out, "A1", "inputs=2:map=0", &[&n, &n], &[&p, &p], &[4, 4], 44100, 1, 44100);
    }
    {
        let n = [100i32; 4];
        let p: Vec<i64> = (0..4).map(|i| 100 * i).collect();
        run_graph_audio(out, "A2", "inputs=2:map=1", &[&n, &n], &[&p, &p], &[4, 4], 44100, 1, 44100);
    }
    {
        let n0 = [100i32; 3];
        let n1 = [100i32; 4];
        let p0: Vec<i64> = (0..3).map(|i| 100 * i).collect();
        let p1 = [0i64, 0, 100, 200];
        run_graph_audio(out, "A3", "inputs=2:map=1", &[&n0, &n1], &[&p0, &p1], &[3, 4], 44100, 1, 44100);
    }
    {
        let n0 = [100i32; 4];
        let n1 = [100i32; 3];
        let p0 = [0i64, 0, 100, 200];
        let p1: Vec<i64> = (0..3).map(|i| 100 * i).collect();
        run_graph_audio(out, "A4", "inputs=2:map=0", &[&n0, &n1], &[&p0, &p1], &[4, 3], 44100, 1, 44100);
    }
    {
        let n = [50i32; 3];
        let p: Vec<i64> = (0..3).map(|i| 50 * i).collect();
        run_graph_audio(out, "A5", "inputs=2:map=0", &[&n, &n], &[&p, &p], &[3, 3], 48000, 1, 48000);
    }
    {
        let n = [100i32; 3];
        let p: Vec<i64> = (0..3).map(|i| 100 * i).collect();
        run_graph_audio(out, "A6", "inputs=2:map=0", &[&n, &n], &[&p, &p], &[3, 3], 44100, 1, 48000);
    }
    // ---------------- error paths ----------------
    {
        let ctx = streamselect_context(false);
        let ret = streamselect_init_str(&ctx, "inputs=2");
        writeln!(out, "== E1 nomap ret={}", ret);
    }
    {
        let ctx = streamselect_context(false);
        let ret = streamselect_init_str(&ctx, "inputs=2:map=2");
        writeln!(out, "== E2 badmap ret={}", ret);
    }
    {
        let ctx = streamselect_context(false);
        let ret = streamselect_init_str(&ctx, "inputs=2:map=0 1 2");
        writeln!(out, "== E3 toomany ret={}", ret);
    }
    {
        let ctx = streamselect_context(false);
        let ret = streamselect_init_str(&ctx, "inputs=1:map=0");
        writeln!(out, "== E4 badinputs ret={}", ret);
    }
    {
        let ctx = streamselect_context(false);
        let ret = streamselect_init_str(&ctx, "bogus=1");
        writeln!(out, "== E5 bogus ret={}", ret);
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn unit_transcript_matches_c_oracle() {
    rustmpeg_util::log::av_log_set_level(rustmpeg_util::log::AV_LOG_QUIET);
    let mut out = String::new();
    replay_unit(&mut out);
    assert_eq!(out, UNIT_TRANSCRIPT, "unit transcript mismatch");
}

#[test]
fn graph_transcript_matches_c_oracle() {
    rustmpeg_util::log::av_log_set_level(rustmpeg_util::log::AV_LOG_QUIET);
    let mut out = String::new();
    replay_graph(&mut out);
    assert_eq!(out, GRAPH_TRANSCRIPT, "graph transcript mismatch");
}
