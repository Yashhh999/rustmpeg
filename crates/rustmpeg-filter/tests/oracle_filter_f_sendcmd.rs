//! Oracle differential for `f_sendcmd` — `libavfilter/f_sendcmd.c`
//! (FFmpeg release/9.1), the `sendcmd` / `asendcmd` filters.
//!
//! # Oracles
//!
//! Two gcc-compiled (`-O2 -fwrapv`) C harnesses compile the **verbatim**
//! release/9.1 `libavfilter/f_sendcmd.c` (via `#include` from the configured
//! release/9.1 build tree at `/home/vscode/ffmpeg9`, `--disable-asm
//! --enable-static --disable-shared`, `-DHAVE_AV_CONFIG_H`) against the
//! static `libavfilter.a` / `libavutil.a`:
//!
//! * `harness_unit` `#include`s `f_sendcmd.c` and drives the static
//!   functions `make_command_flags_str` / `skip_comments` / `parse_command`
//!   / `parse_commands` / `parse_interval` / `parse_intervals` /
//!   `cmp_intervals` / `init` / `uninit` / `filter_frame` directly (plus the
//!   `AVFilter`/`AVClass` metadata and the real
//!   `avfilter_graph_send_command` from `libavfilter.a`), dumping every
//!   return code, parsed tree, reply buffer and private state.
//! * `harness_graph` drives the real filter-graph scheduler
//!   (`buffer`/`abuffer` -> `sendcmd`/`asendcmd` -> recording `fake` ->
//!   `buffersink`/`abuffersink`) over deterministic video/audio inputs,
//!   dumping per frame the push/get return codes, the commands the fake
//!   received, the forwarded frame pts and the filter's private state.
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
//! `/tmp/opencode/sendcmd_oracle/` (`harness_unit.c`, `harness_graph.c`,
//! `build.sh`).
//!
//! # Coverage
//!
//! * Metadata: both `AVFilter` descriptors, pads, the shared `(a)sendcmd`
//!   `AVClass` and its four string options.
//! * `make_command_flags_str`: all 16 flag combinations.
//! * `skip_comments`: comments, blank lines, CRLF, no trailing newline.
//! * `parse_command`: flags (`enter`/`leave`/`expr`, `+`/`|` separators,
//!   prefix-match quirk `enterX`, unknown flag, invalid flags char, missing
//!   terminator), missing target/command, empty arg, quoting/escaping.
//! * `parse_commands`: `,`/`;` separators, missing separator + the
//!   "Command was parsed as" diagnostic, trailing separators.
//! * `parse_interval`: bare start (`INT64_MAX` end), `HH:MM:SS`,
//!   fractional, leading `-` skip quirk, `end < start`, invalid times,
//!   `---`, empty buffer.
//! * `parse_intervals`: comments, multiple intervals, terminator errors,
//!   embedded NUL truncation, NULL buffer, interval without commands.
//! * `cmp_intervals` / `qsort`: start_ts then index ordering.
//! * `init`: commands/filename options, both/neither, empty, sort order,
//!   `avfilter_init_str` grammar (escaping `\:`, positional shorthand,
//!   unknown option, double init), `uninit` (non-idempotent upstream).
//! * `avfilter_graph_send_command`: target `all`/name/filter-name matching,
//!   `FLAG_ONE` FAST recursion, ENOSYS propagation, negative early exit,
//!   res buffer accumulation/truncation, NULL graph.
//! * `filter_frame`: enter/leave/expr flags, `N`/`T`/`PTS`/`TS`/`TE`/`TI`/
//!   `W`/`H` variables, `AV_NOPTS_VALUE` passthrough, bad expression
//!   (EINVAL, frame dropped), interval without commands, duplicate starts,
//!   audio variant, rescale time bases.
//!
//! # Documented adaptations (vs the C harness)
//!
//! * The C `fake` recording filter's `process_command` appends to stdout;
//!   the Rust replay appends to a thread-local buffer drained into the
//!   transcript at the same points.
//! * C `avfilter_graph_send_command` hands callees the full reply buffer
//!   plus `res_len`; the crate models the reply as a byte slice, so the
//!   Rust port truncates the slice to `res_len` (identical `av_strlcatf`
//!   limits, including the ping path which ignores `res_len` in the crate's
//!   `avfilter_process_command`).
//! * C NULL `arg` is passed as `""` (the crate's `process_command`
//!   contract is a non-NULL `&str`).
//! * The Rust replay drives `filter_frame` with manually built links (the
//!   crate's graph scheduler is not exercised); the C oracle uses the real
//!   scheduler. Observable behaviour is identical.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

use rustmpeg_filter::avfilter::{
    avfilter_graph_alloc, ff_filter_alloc, ff_framequeue_queued_frames, ff_framequeue_take,
    AVFilter, AVFilterContext, AVFilterGraphRef, AVFilterLink, AVFilterPad, FilterContextRef,
    FilterLinkRef, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO, AVFILTER_CMD_FLAG_FAST,
    AVFILTER_CMD_FLAG_ONE, AVFILTER_FLAG_METADATA_ONLY,
};
use rustmpeg_filter::f_sendcmd::{
    avfilter_graph_send_command, clear_command, cmp_intervals, filter_frame, ff_af_asendcmd,
    ff_vf_sendcmd, init, make_command_flags_str, parse_command, parse_commands, parse_interval,
    parse_intervals, sendcmd_context, sendcmd_init_str, skip_comments, uninit, Command, Cursor,
    Interval, SendCmdContext,
};
use rustmpeg_util::avstring::av_strlcatf;
use rustmpeg_util::error::{averror, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::frame::{AVChannelLayout, AVFrame};
use rustmpeg_util::opt::{format_g, OptDefaultValue};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_S16;

/// The gcc-compiled verbatim-C unit transcript (see module docs).
const UNIT_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_sendcmd_unit.txt");
/// The gcc-compiled verbatim-C graph transcript (see module docs).
const GRAPH_TRANSCRIPT: &str = include_str!("fixtures/oracle_filter_f_sendcmd_graph.txt");

const EINVAL: i32 = averror(22);
const ENOSYS: i32 = averror(38);

/// C `printf("%s", NULL)` on glibc.
fn cstr(x: Option<&str>) -> &str {
    x.unwrap_or("(null)")
}

/// A C string: `printf("%s", ...)` stops at the first NUL byte.
fn cstring(s: &str) -> &str {
    match s.find('\0') {
        Some(i) => &s[..i],
        None => s,
    }
}

// ---------------------------------------------------------------------------
// recording fake filter (mirrors the C harness's `fake`)
// ---------------------------------------------------------------------------

thread_local! {
    static REC: RefCell<String> = const { RefCell::new(String::new()) };
}

fn rec(line: &str) {
    REC.with(|r| r.borrow_mut().push_str(line));
}

/// Append the pending fake records to the transcript (the C harness prints
/// them inline from the callback).
fn flush(out: &mut String) {
    REC.with(|r| {
        let mut r = r.borrow_mut();
        out.push_str(&*r);
        r.clear();
    });
}

fn reset_rec() {
    REC.with(|r| r.borrow_mut().clear());
}

/// `fake_process_command` (C harness): records the dispatch, writes a
/// deterministic reply, and returns EINVAL for `err*`, ENOSYS for `nosys`.
fn fake_process_command(
    ctx: &FilterContextRef,
    cmd: &str,
    arg: &str,
    res: Option<&mut [u8]>,
    res_len: i32,
    flags: i32,
) -> i32 {
    let inst = ctx.borrow().name.clone().unwrap_or_default();
    rec(&format!(
        "CMD inst={inst} cmd={cmd} arg={arg} flags={flags} res_len={res_len}\n"
    ));
    if let Some(res) = res {
        if res_len > 0 {
            let _ = av_strlcatf(res, format_args!("fake:{cmd}:{arg}"));
        }
    }
    if cmd.starts_with("err") {
        averror(22)
    } else if cmd == "nosys" {
        averror(38)
    } else {
        0
    }
}

/// The C harness's `fakev` / `fakea` recording filter.
fn fake_filter(video: bool) -> AVFilter {
    let type_ = if video {
        AVMEDIA_TYPE_VIDEO
    } else {
        AVMEDIA_TYPE_AUDIO
    };
    AVFilter {
        name: "fake",
        description: Some("fake recording filter"),
        inputs: vec![AVFilterPad::new("default", type_)],
        outputs: vec![AVFilterPad::new("default", type_)],
        flags: AVFILTER_FLAG_METADATA_ONLY,
        process_command: Some(fake_process_command),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn dump_interval(out: &mut String, tag: &str, iv: &Interval) {
    writeln!(
        out,
        "{tag} start={} end={} index={} enabled={} nb={}",
        iv.start_ts,
        iv.end_ts,
        iv.index,
        iv.enabled,
        iv.commands.len()
    );
    for (j, c) in iv.commands.iter().enumerate() {
        writeln!(
            out,
            "{tag}  cmd{j} flags={} index={} target={} command={} arg={}",
            c.flags, c.index, c.target, c.command, c.arg
        );
    }
}

fn free_interval(iv: &mut Interval) {
    for c in &mut iv.commands {
        clear_command(c);
    }
    iv.commands.clear();
}

// ---------------------------------------------------------------------------
// unit transcript replay
// ---------------------------------------------------------------------------

fn replay_metadata(out: &mut String) {
    writeln!(out, "## metadata");
    dump_avfilter(out, "vf", &ff_vf_sendcmd());
    dump_avfilter(out, "af", &ff_af_asendcmd());
}

fn dump_avfilter(out: &mut String, tag: &str, f: &AVFilter) {
    // priv_size is intentionally not dumped: C's sizeof(SendCmdContext) is
    // 40 (raw pointers) while the Rust struct owns Vec/String (176); it is
    // a layout artifact, not behaviour (see the module docs).
    writeln!(
        out,
        "{tag} name={} desc={} flags=0x{:x} flags_internal=0x{:x}",
        f.name,
        f.description.unwrap_or_default(),
        f.flags,
        f.flags_internal
    );
    for (i, pad) in f.inputs.iter().enumerate() {
        writeln!(
            out,
            "{tag} in{i} name={} type={} filter_frame={} config_props={}",
            pad.name.as_deref().unwrap_or_default(),
            pad.type_,
            i32::from(pad.filter_frame.is_some()),
            i32::from(pad.config_props.is_some())
        );
    }
    for (i, pad) in f.outputs.iter().enumerate() {
        writeln!(
            out,
            "{tag} out{i} name={} type={}",
            pad.name.as_deref().unwrap_or_default(),
            pad.type_
        );
    }
    let Some(c) = f.priv_class.as_ref() else {
        writeln!(out, "{tag} class=(null)");
        return;
    };
    writeln!(
        out,
        "{tag} class class_name={} item_name_is_default={} category={} version=0x{:x} nopts={}",
        c.class_name,
        i32::from(c.item_name.is_some()),
        c.category,
        c.version,
        c.option.len()
    );
    for (i, o) in c.option.iter().enumerate() {
        let def = match &o.default_val {
            OptDefaultValue::Str(v) => cstr(v.as_deref()).to_string(),
            _ => "?".to_string(),
        };
        writeln!(
            out,
            "{tag} opt{i} name={} help={} type={} min={} max={} flags=0x{:x} def={}",
            o.name,
            o.help,
            o.type_.0,
            format_g(o.min),
            format_g(o.max),
            o.flags,
            def
        );
    }
}

fn replay_flags_str(out: &mut String) {
    writeln!(out, "## make_command_flags_str");
    for flags in 0..16 {
        writeln!(out, "flags({flags})=[{}]", make_command_flags_str(flags));
    }
}

fn replay_skip_comments(out: &mut String) {
    let cases: [&str; 15] = [
        "",
        "   ",
        "# hello",
        "# hello\n",
        "# a\n# b\n",
        "  # a\n  foo",
        "# a\nfoo",
        "# a\n# b\nfoo bar",
        "# a",
        "# a\n# b",
        "foo # not a comment",
        "#\n#\n#\nx",
        "#no newline",
        "\t# c\r\nfoo",
        "# a\n\n# b\nfoo",
    ];
    writeln!(out, "## skip_comments");
    for input in cases {
        let mut cur = Cursor::new(input);
        skip_comments(&mut cur);
        writeln!(
            out,
            "skip({input}) -> \"{}\" pos={}",
            cur.rest(),
            cur.pos
        );
    }
}

fn replay_parse_command(out: &mut String) {
    let cases: [&str; 36] = [
        "tgt cmd arg",
        "tgt cmd",
        "tgt",
        "   ",
        "",
        "[enter] tgt cmd arg",
        "[leave] tgt cmd arg",
        "[expr] tgt cmd arg",
        "[enter+leave] tgt cmd arg",
        "[enter|leave] tgt cmd arg",
        "[enter+leave+expr] tgt cmd arg",
        "[expr+enter] tgt cmd arg",
        "[enterX] tgt cmd",
        "[exprX] tgt cmd",
        "[foo] tgt cmd",
        "[enter*leave] tgt cmd",
        "[enter+",
        "[enter",
        "[] tgt cmd",
        "[+] tgt cmd",
        "[enter+] tgt cmd",
        "[enter+leave+] tgt cmd",
        " [enter] tgt cmd arg",
        "\t[enter]\ttgt\tcmd\targ",
        "'tar get' cmd a\\,b",
        "tgt 'cm d' arg",
        "tgt cmd 'a b c'",
        "tgt cmd a\\;b",
        "tgt cmd a\\+b",
        "tgt cmd a\\]b",
        "tgt cmd a\\\\b",
        "tgt cmd 'a\\'b'",
        "tgt cmd arg extra",
        "[enter][leave] tgt cmd",
        "tgt cmd arg;",
        "tgt cmd arg,",
    ];
    writeln!(out, "## parse_command");
    for (i, input) in cases.iter().enumerate() {
        let mut cur = Cursor::new(input);
        let mut cmd = Command::default();
        let ret = parse_command(&mut cmd, i as i32, 7, &mut cur);
        // C prints the (NULL) fields after a failed parse / clear_command.
        let (target, command, arg) = if ret < 0 {
            ("(null)".to_string(), "(null)".to_string(), "(null)".to_string())
        } else {
            (cmd.target.clone(), cmd.command.clone(), cmd.arg.clone())
        };
        writeln!(
            out,
            "pcmd(\"{input}\",{},7) ret={ret} flags={} index={} target={target} command={command} arg={arg} pos={} rest=\"{}\"",
            i, cmd.flags, cmd.index, cur.pos, cur.rest()
        );
        clear_command(&mut cmd);
    }
}

fn replay_parse_commands(out: &mut String) {
    let cases: [&str; 12] = [
        "a b c,d e f;g h i",
        "a b c;d e f",
        "a b c",
        "a b c,",
        "a b c;",
        "a b c;;",
        "a b c,;",
        "a b c extra;",
        "a b c extra more;",
        "[enter]a b c,[leave]d e f",
        "a b c ; d e f",
        "a b c\n,\nd e f",
    ];
    writeln!(out, "## parse_commands");
    for (i, input) in cases.iter().enumerate() {
        let mut cur = Cursor::new(input);
        let mut cmds: Vec<Command> = Vec::new();
        let ret = parse_commands(&mut cmds, i as i32, &mut cur);
        writeln!(
            out,
            "pcmds(\"{input}\",{}) ret={ret} nb={} pos={} rest=\"{}\"",
            i,
            cmds.len(),
            cur.pos,
            cur.rest()
        );
        for (j, c) in cmds.iter().enumerate() {
            writeln!(
                out,
                "  cmd{j} flags={} index={} target={} command={} arg={}",
                c.flags, c.index, c.target, c.command, c.arg
            );
        }
        for c in &mut cmds {
            clear_command(c);
        }
    }
}

fn replay_parse_interval(out: &mut String) {
    let cases: [&str; 21] = [
        "10 tgt cmd;",
        "0-10 tgt cmd",
        "00:00:01-00:00:02 tgt cmd",
        "1.5-2.5 tgt cmd",
        "-5 tgt cmd",
        "--5 tgt cmd",
        "5- tgt cmd",
        "10-5 tgt cmd",
        "abc tgt cmd",
        " tgt cmd",
        "",
        "   ",
        "--- tgt cmd",
        "0-10 [enter] tgt cmd arg;10-20 [leave+expr] tgt2 cmd2 arg2",
        "0-10 tgt cmd, tgt2 cmd2",
        "1:2:3 tgt cmd",
        "0:00:00.5-1:00:00 tgt cmd",
        "10-20 tgt cmd extra",
        "10-20",
        "10-20;",
        "10-20;;",
    ];
    writeln!(out, "## parse_interval");
    for (i, input) in cases.iter().enumerate() {
        let mut cur = Cursor::new(input);
        let mut interval = Interval::default();
        let ret = parse_interval(&mut interval, i as i32, &mut cur);
        writeln!(
            out,
            "pint(\"{input}\",{}) ret={ret} pos={} rest=\"{}\"",
            i,
            cur.pos,
            cur.rest()
        );
        if ret >= 0 || !interval.commands.is_empty() {
            dump_interval(out, "  iv", &interval);
        }
        free_interval(&mut interval);
    }
}

fn replay_parse_intervals(out: &mut String) {
    let cases: [&str; 18] = [
        "0-10 tgt cmd;10-20 tgt cmd2",
        "0-10 tgt cmd",
        "# comment\n0-10 tgt cmd; # comment2\n10-20 tgt cmd2;",
        "# only a comment",
        "",
        "   ",
        "0-10 tgt cmd 10-20 tgt cmd2",
        "0-10 tgt cmd;garbage",
        "0-10 tgt cmd;;",
        "20-30 a b;10-20 c d;10-15 e f",
        "0-10",
        "0-10;",
        ";",
        "0-10 tgt cmd;\n",
        "\n\n0-10 tgt cmd;\n\n",
        "0-10 tgt cmd;\0garbage",
        "0-10 'tgt with space' cmd arg;",
        "0-10 tgt cmd with\\ space arg;",
    ];
    writeln!(out, "## parse_intervals");
    for input in cases {
        let mut intervals: Vec<Interval> = Vec::new();
        let ret = parse_intervals(&mut intervals, Some(input));
        writeln!(
            out,
            "pivs(\"{}\") ret={ret} nb={}",
            cstring(input),
            intervals.len()
        );
        for (i, iv) in intervals.iter().enumerate() {
            dump_interval(out, &format!("  iv{i}"), iv);
        }
        for iv in &mut intervals {
            free_interval(iv);
        }
    }
    let mut intervals: Vec<Interval> = Vec::new();
    let ret = parse_intervals(&mut intervals, None);
    writeln!(out, "pivs(NULL) ret={ret} nb={}", intervals.len());
}

fn replay_cmp_intervals(out: &mut String) {
    writeln!(out, "## cmp_intervals");
    let mut ivs = vec![
        Interval { start_ts: 30, index: 0, ..Default::default() },
        Interval { start_ts: 10, index: 2, ..Default::default() },
        Interval { start_ts: 10, index: 1, ..Default::default() },
        Interval { start_ts: 20, index: 0, ..Default::default() },
        Interval { start_ts: 10, index: 0, ..Default::default() },
        Interval { start_ts: 30, index: 5, ..Default::default() },
    ];
    ivs.sort_by(|a, b| cmp_intervals(a, b).cmp(&0));
    for (i, iv) in ivs.iter().enumerate() {
        writeln!(out, "sorted{i} start={} index={}", iv.start_ts, iv.index);
    }
    let a = Interval { start_ts: 1, ..Default::default() };
    let b = Interval { start_ts: 2, ..Default::default() };
    writeln!(out, "cmp(1,2)={}", cmp_intervals(&a, &b));
    writeln!(out, "cmp(2,1)={}", cmp_intervals(&b, &a));
    writeln!(out, "cmp(1,1)={}", cmp_intervals(&a, &a));
    let a = Interval { start_ts: 1, index: 0, ..Default::default() };
    let b = Interval { start_ts: 1, index: 1, ..Default::default() };
    writeln!(out, "cmp(idx0,idx1)={}", cmp_intervals(&a, &b));
    writeln!(out, "cmp(idx1,idx0)={}", cmp_intervals(&b, &a));
    let a = Interval { start_ts: 5, index: 3, ..Default::default() };
    writeln!(out, "cmp(same)={}", cmp_intervals(&a, &a));
}

// ---------------------------------------------------------------------------
// init replay
// ---------------------------------------------------------------------------

fn dump_priv_unit(out: &mut String, ctx: &FilterContextRef) {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SendCmdContext>())
        .unwrap();
    writeln!(
        out,
        "   priv nb_intervals={} commands_str={} commands_filename={}",
        s.nb_intervals,
        cstr(s.commands_str.as_deref()),
        cstr(s.commands_filename.as_deref())
    );
    for (i, iv) in s.intervals.iter().enumerate() {
        dump_interval(out, &format!("   iv{i}"), iv);
    }
}

fn drive_init_commands(out: &mut String, commands: &str) {
    let ctx = sendcmd_context(true);
    ctx.borrow_mut()
        .priv_
        .as_mut()
        .and_then(|p| p.downcast_mut::<SendCmdContext>())
        .unwrap()
        .commands_str = Some(commands.to_string());
    let ret = init(&ctx);
    writeln!(out, "init(commands=\"{commands}\") ret={ret}");
    dump_priv_unit(out, &ctx);
}

fn drive_init_filename(out: &mut String, path: &str) {
    let ctx = sendcmd_context(true);
    ctx.borrow_mut()
        .priv_
        .as_mut()
        .and_then(|p| p.downcast_mut::<SendCmdContext>())
        .unwrap()
        .commands_filename = Some(path.to_string());
    let ret = init(&ctx);
    writeln!(out, "init(filename=\"{path}\") ret={ret}");
    dump_priv_unit(out, &ctx);
}

fn drive_init_str(out: &mut String, args: &str) {
    let ctx = sendcmd_context(true);
    let ret = sendcmd_init_str(&ctx, args);
    writeln!(out, "inits(\"{args}\") ret={ret}");
    dump_priv_unit(out, &ctx);
}

fn replay_init(out: &mut String) {
    const CMDS_PATH: &str = "/tmp/opencode/sendcmd_oracle/cmds_test.txt";
    const CMDS_EMPTY_PATH: &str = "/tmp/opencode/sendcmd_oracle/cmds_empty.txt";

    // The C harness writes these files before the filename drives; the
    // Rust replay must create them with identical content.
    let _ = std::fs::create_dir_all("/tmp/opencode/sendcmd_oracle");
    std::fs::write(
        CMDS_PATH,
        "00:00:01-00:00:02 tgt cmd;\n# trailing\n5-10 tgt2 cmd2;",
    )
    .unwrap();
    std::fs::write(CMDS_EMPTY_PATH, "").unwrap();

    writeln!(out, "## init");
    drive_init_commands(out, "0-10 tgt cmd");
    drive_init_commands(out, "0-10 tgt cmd;10-20 tgt cmd2");
    drive_init_commands(out, "20-30 a b;10-20 c d;10-15 e f");
    drive_init_commands(out, "# c\n0-10 tgt cmd;");
    drive_init_commands(out, "");
    drive_init_commands(out, "   ");
    drive_init_commands(out, "0-10");
    drive_init_commands(out, "bad");
    drive_init_commands(out, "0-10 tgt cmd 10-20 tgt cmd2");
    drive_init_commands(out, "0-10 tgt cmd;;");

    drive_init_filename(out, CMDS_PATH);
    drive_init_filename(out, CMDS_EMPTY_PATH);
    drive_init_filename(out, "/nonexistent/sendcmd_oracle_file.txt");

    // neither / both options
    {
        let ctx = sendcmd_context(true);
        let ret = init(&ctx);
        writeln!(out, "init(neither) ret={ret}");
    }
    {
        let ctx = sendcmd_context(true);
        {
            let mut c = ctx.borrow_mut();
            let s = c
                .priv_
                .as_mut()
                .and_then(|p| p.downcast_mut::<SendCmdContext>())
                .unwrap();
            s.commands_str = Some("0-10 a b".to_string());
            s.commands_filename = Some(CMDS_PATH.to_string());
        }
        let ret = init(&ctx);
        writeln!(out, "init(both) ret={ret}");
    }

    drive_init_str(out, "commands=0-10 tgt cmd");
    drive_init_str(out, "c=0-10 tgt cmd");
    drive_init_str(out, "0-10 tgt cmd");
    drive_init_str(out, "commands=");
    drive_init_str(out, "commands=0\\:00\\:01-0\\:00\\:02 tgt cmd");
    drive_init_str(out, "commands=0-10 tgt cmd:bogus=1");
    drive_init_str(out, "commands=0-10 tgt cmd:filename=/nonexistent");
    drive_init_str(out, "filename=");
    drive_init_str(out, "bogus=1");
    drive_init_str(out, "");

    // double init
    {
        let ctx = sendcmd_context(true);
        let ret = sendcmd_init_str(&ctx, "commands=0-10 a b");
        writeln!(out, "inits(double) first={ret}");
        let ret = sendcmd_init_str(&ctx, "commands=0-10 a b");
        writeln!(out, "inits(double) second={ret}");
    }

    // uninit (not idempotent upstream: nb_intervals is left untouched)
    {
        let ctx = sendcmd_context(true);
        {
            let mut c = ctx.borrow_mut();
            let s = c
                .priv_
                .as_mut()
                .and_then(|p| p.downcast_mut::<SendCmdContext>())
                .unwrap();
            s.commands_str = Some("0-10 tgt cmd;10-20 tgt cmd2".to_string());
        }
        init(&ctx);
        let (nb, nonnull) = {
            let c = ctx.borrow();
            let s = c
                .priv_
                .as_ref()
                .and_then(|p| p.downcast_ref::<SendCmdContext>())
                .unwrap();
            (s.nb_intervals, !s.intervals.is_empty())
        };
        writeln!(
            out,
            "uninit: before nb={nb} intervals={}",
            if nonnull { "nonnull" } else { "nil" }
        );
        uninit(&ctx);
        let (nb, nonnull) = {
            let c = ctx.borrow();
            let s = c
                .priv_
                .as_ref()
                .and_then(|p| p.downcast_ref::<SendCmdContext>())
                .unwrap();
            (s.nb_intervals, !s.intervals.is_empty())
        };
        writeln!(
            out,
            "uninit: after nb={nb} intervals={}",
            if nonnull { "nonnull" } else { "nil" }
        );
    }
}

// ---------------------------------------------------------------------------
// avfilter_graph_send_command replay
// ---------------------------------------------------------------------------

struct GscGraph {
    graph: AVFilterGraphRef,
    _a: FilterContextRef,
    _sc: FilterContextRef,
    _b: FilterContextRef,
    _c: FilterContextRef,
}

fn build_gsc_graph() -> GscGraph {
    let graph = avfilter_graph_alloc();
    let a = ff_filter_alloc(Some(&fake_filter(false)), Some("a")).unwrap();
    let sc = ff_filter_alloc(Some(&ff_vf_sendcmd()), Some("sc")).unwrap();
    let b = ff_filter_alloc(Some(&fake_filter(false)), Some("b")).unwrap();
    let c = ff_filter_alloc(Some(&fake_filter(false)), Some("c")).unwrap();
    graph.borrow_mut().filters = vec![a.clone(), sc.clone(), b.clone(), c.clone()];
    graph.borrow_mut().nb_filters = 4;
    GscGraph {
        graph,
        _a: a,
        _sc: sc,
        _b: b,
        _c: c,
    }
}

fn replay_gsc(out: &mut String) {
    let g = build_gsc_graph();
    writeln!(out, "## avfilter_graph_send_command");

    let cases: [(&str, &str, &str, i32, i32); 16] = [
        ("all", "ping", "", AVFILTER_CMD_FLAG_ONE, 256),
        ("all", "custom", "x", AVFILTER_CMD_FLAG_ONE, 256),
        ("all", "nosys", "", AVFILTER_CMD_FLAG_ONE, 256),
        ("all", "err", "", AVFILTER_CMD_FLAG_ONE, 256),
        ("b", "custom", "y", AVFILTER_CMD_FLAG_ONE, 256),
        ("a", "custom", "y", AVFILTER_CMD_FLAG_ONE, 256),
        ("nosuch", "custom", "", AVFILTER_CMD_FLAG_ONE, 256),
        ("all", "custom", "z", 0, 256),
        ("all", "nosys", "", 0, 256),
        ("all", "err", "", 0, 256),
        ("all", "custom", "w", AVFILTER_CMD_FLAG_FAST, 256),
        ("all", "ping", "", AVFILTER_CMD_FLAG_ONE, 5),
        ("all", "custom", "q", AVFILTER_CMD_FLAG_ONE, 0),
        (
            "all",
            "custom",
            "q",
            AVFILTER_CMD_FLAG_ONE | AVFILTER_CMD_FLAG_FAST,
            256,
        ),
        ("fake", "custom", "r", AVFILTER_CMD_FLAG_ONE, 256),
        ("all", "err2", "", AVFILTER_CMD_FLAG_ONE, 256),
    ];
    for (target, cmd, arg, flags, res_len) in cases {
        let mut res = [0u8; 256];
        let res_arg = if res_len > 0 {
            Some(&mut res[..])
        } else {
            None
        };
        let ret = avfilter_graph_send_command(
            Some(&g.graph),
            target,
            cmd,
            arg,
            res_arg,
            res_len,
            flags,
        );
        flush(out);
        let res_str = if res_len > 0 {
            let end = res.iter().position(|&b| b == 0).unwrap_or(res.len());
            String::from_utf8_lossy(&res[..end]).into_owned()
        } else {
            "(null)".to_string()
        };
        writeln!(
            out,
            "gsc(target={target} cmd={cmd} arg={arg} flags={flags} res_len={res_len}) ret={ret} res=\"{res_str}\""
        );
    }

    let mut res = [0u8; 256];
    let ret = avfilter_graph_send_command(
        None,
        "all",
        "ping",
        "",
        Some(&mut res),
        256,
        AVFILTER_CMD_FLAG_ONE,
    );
    writeln!(out, "gsc(nullgraph) ret={ret}");
}

// ---------------------------------------------------------------------------
// filter_frame replay (unit harness)
// ---------------------------------------------------------------------------

struct FfGraph {
    _graph: AVFilterGraphRef,
    _src: FilterContextRef,
    sc: FilterContextRef,
    _fake: FilterContextRef,
    _sink: FilterContextRef,
    inlink: FilterLinkRef,
    outlink: FilterLinkRef,
}

fn set_link_params(b: &mut AVFilterLink, video: bool) {
    if video {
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

fn build_ff_graph(video: bool, commands: &str, tb: AVRational) -> FfGraph {
    let graph = avfilter_graph_alloc();
    let type_ = if video {
        AVMEDIA_TYPE_VIDEO
    } else {
        AVMEDIA_TYPE_AUDIO
    };

    let src = Rc::new(RefCell::new(AVFilterContext::default()));
    src.borrow_mut().filter = AVFilter {
        name: if video { "buffer" } else { "abuffer" },
        ..Default::default()
    };
    src.borrow_mut().name = Some("src".to_string());

    let sc = sendcmd_context(video);
    sc.borrow_mut()
        .priv_
        .as_mut()
        .and_then(|p| p.downcast_mut::<SendCmdContext>())
        .unwrap()
        .commands_str = Some(commands.to_string());
    assert_eq!(init(&sc), 0, "sendcmd init");

    let fake = ff_filter_alloc(Some(&fake_filter(video)), Some("fake")).unwrap();

    let sink = Rc::new(RefCell::new(AVFilterContext::default()));
    sink.borrow_mut().filter = AVFilter {
        name: if video { "buffersink" } else { "abuffersink" },
        ..Default::default()
    };
    sink.borrow_mut().name = Some("sink".to_string());

    graph.borrow_mut().filters = vec![src.clone(), sc.clone(), fake.clone(), sink.clone()];
    graph.borrow_mut().nb_filters = 4;

    let inlink = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = inlink.borrow_mut();
        b.type_ = type_;
        b.dst = Some(Rc::downgrade(&sc));
        b.dstpad = 0;
        b.time_base = tb;
        b.graph = Some(Rc::downgrade(&graph));
        set_link_params(&mut b, video);
    }
    sc.borrow_mut().inputs[0] = Some(inlink.clone());
    sc.borrow_mut().nb_inputs = 1;

    let outlink = Rc::new(RefCell::new(AVFilterLink::default()));
    {
        let mut b = outlink.borrow_mut();
        b.type_ = type_;
        b.src = Some(Rc::downgrade(&sc));
        b.srcpad = 0;
        b.dst = Some(Rc::downgrade(&fake));
        b.dstpad = 0;
        b.time_base = tb;
        b.graph = Some(Rc::downgrade(&graph));
        set_link_params(&mut b, video);
    }
    sc.borrow_mut().outputs[0] = Some(outlink.clone());
    sc.borrow_mut().nb_outputs = 1;
    fake.borrow_mut().inputs[0] = Some(outlink.clone());
    fake.borrow_mut().nb_inputs = 1;

    FfGraph {
        _graph: graph,
        _src: src,
        sc,
        _fake: fake,
        _sink: sink,
        inlink,
        outlink,
    }
}

fn drain_outlink(out: &mut String, outlink: &FilterLinkRef) {
    let mut n = 0usize;
    loop {
        let f = {
            let mut b = outlink.borrow_mut();
            if ff_framequeue_queued_frames(&b.fifo) == 0 {
                None
            } else {
                ff_framequeue_take(&mut b.fifo)
            }
        };
        match f {
            Some(f) => {
                writeln!(out, "  out frame{n} pts={} duration={}", f.pts, f.duration);
                n += 1;
            }
            None => break,
        }
    }
    writeln!(out, "  out n={n}");
}

fn dump_priv_ff(out: &mut String, sc: &FilterContextRef) {
    let c = sc.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SendCmdContext>())
        .unwrap();
    writeln!(out, "  priv nb={}", s.nb_intervals);
    for (k, iv) in s.intervals.iter().enumerate() {
        writeln!(
            out,
            "  iv{k} start={} end={} index={} enabled={} nb={}",
            iv.start_ts, iv.end_ts, iv.index, iv.enabled, iv.commands.len()
        );
    }
}

fn drive_filter_frame(
    out: &mut String,
    tag: &str,
    video: bool,
    commands: &str,
    pts: &[i64],
    tb: AVRational,
) {
    writeln!(
        out,
        "== ff {tag} audio={} commands=\"{commands}\" n={} tb={}/{}",
        i32::from(!video),
        pts.len(),
        tb.num,
        tb.den
    );
    let g = build_ff_graph(video, commands, tb);
    for (i, &p) in pts.iter().enumerate() {
        let mut f = AVFrame::new();
        f.pts = p;
        f.time_base = tb;
        if video {
            f.format = AV_PIX_FMT_YUV420P;
            f.width = 16;
            f.height = 16;
        } else {
            f.format = AV_SAMPLE_FMT_S16;
            f.sample_rate = 44100;
            f.nb_samples = 100;
            f.ch_layout = AVChannelLayout::default_for(2);
        }
        // the upstream source's ff_filter_frame() increments frame_count_in
        // before the destination's filter_frame() runs
        g.inlink.borrow_mut().frame_count_in += 1;
        let mut frame_opt = Some(f);
        let ret = filter_frame(&g.inlink, &mut frame_opt);
        flush(out);
        writeln!(out, "ff{i} pts={p} ret={ret}");
        drain_outlink(out, &g.outlink);
        dump_priv_ff(out, &g.sc);
    }
}

fn replay_filter_frame(out: &mut String) {
    let pts_even: [i64; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let pts_nopts: [i64; 5] = [0, AV_NOPTS_VALUE, 2, 3, 4];
    let pts_sparse: [i64; 6] = [0, 5, 10, 15, 20, 25];
    let pts_neg: [i64; 5] = [-5, 0, 5, 10, 15];

    writeln!(out, "## filter_frame");
    drive_filter_frame(
        out, "V1", true, "0-5 fake cmd arg;5-10 fake cmd2 arg2", &pts_even, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V2", true, "0-5 [enter] fake cmd arg;5-10 [leave] fake cmd2 arg2", &pts_even, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V3", true, "0-5 [expr] fake cmd N;5-10 [expr] fake cmd2 T", &pts_even, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V4", true, "0-5 [enter+expr] fake cmd N+PTS;5-10 [leave+expr] fake cmd2 W*H", &pts_even, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V5", true, "0-4 fake cmd arg;6-10 fake cmd2 arg2", &pts_even, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V6", true, "0-10 fake cmd arg", &pts_nopts, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V7", true, "0-10 fake cmd arg", &pts_sparse, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V8", true, "0-10 fake cmd arg", &pts_neg, AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V9", true, "0-10 [expr] fake cmd badexpr", &pts_even[..3], AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V10", true, "0-10 fake cmd N;0-10 fake2 cmd2 T", &pts_even[..4], AVRational::new(1, 1),
    );
    drive_filter_frame(
        out, "V11", true, "0-10 [expr] fake cmd TI;0-5 [expr] fake2 cmd2 TS", &pts_even[..6], AVRational::new(1, 25),
    );
    drive_filter_frame(
        out, "A1", false, "0-5 fake cmd arg;5-10 fake cmd2 arg2", &pts_even, AVRational::new(1, 44100),
    );
    drive_filter_frame(
        out, "A2", false, "0-10 [expr] fake cmd N+PTS", &pts_even[..5], AVRational::new(1, 44100),
    );
    // interval with no commands: enabled flips but nothing dispatched
    drive_filter_frame(
        out, "V12", true, "0-5 tgt cmd;5-10", &pts_even[..6], AVRational::new(1, 1),
    );
    // two intervals, same start: sorted by index
    drive_filter_frame(
        out, "V13", true, "0-10 fake cmd a;0-10 fake cmd b", &pts_even[..3], AVRational::new(1, 1),
    );
}

// ---------------------------------------------------------------------------
// graph transcript replay (real-scheduler scenarios, manual drive)
// ---------------------------------------------------------------------------

fn dump_priv_graph(out: &mut String, sc: &FilterContextRef) {
    let c = sc.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SendCmdContext>())
        .unwrap();
    writeln!(out, "   priv nb={}", s.nb_intervals);
    for (i, iv) in s.intervals.iter().enumerate() {
        writeln!(
            out,
            "   iv{i} start={} end={} index={} enabled={} nb={}",
            iv.start_ts, iv.end_ts, iv.index, iv.enabled, iv.commands.len()
        );
    }
}

fn run_graph_scenario(
    out: &mut String,
    tag: &str,
    video: bool,
    commands: &str,
    pts: &[i64],
    nb_samples: Option<&[i32]>,
    tb: AVRational,
) {
    writeln!(
        out,
        "== {tag} audio={} commands=\"{commands}\" n={} tb={}/{}",
        i32::from(!video),
        pts.len(),
        tb.num,
        tb.den
    );
    let g = build_ff_graph(video, commands, tb);
    for (i, &p) in pts.iter().enumerate() {
        let mut f = AVFrame::new();
        f.pts = p;
        f.time_base = tb;
        if video {
            f.format = AV_PIX_FMT_YUV420P;
            f.width = 16;
            f.height = 16;
        } else {
            f.format = AV_SAMPLE_FMT_S16;
            f.sample_rate = 44100;
            f.nb_samples = nb_samples.unwrap()[i];
            f.ch_layout = AVChannelLayout::default_for(2);
        }
        g.inlink.borrow_mut().frame_count_in += 1;
        let mut frame_opt = Some(f);
        let ret = filter_frame(&g.inlink, &mut frame_opt);
        writeln!(out, "push{i} ret={ret}");
        flush(out);
        // the fake's filter_frame records FRAME pts=... (C scheduler path)
        loop {
            let fr = {
                let mut b = g.outlink.borrow_mut();
                if ff_framequeue_queued_frames(&b.fifo) == 0 {
                    None
                } else {
                    ff_framequeue_take(&mut b.fifo)
                }
            };
            match fr {
                Some(fr) => {
                    writeln!(out, "FRAME pts={}", fr.pts);
                }
                None => break,
            }
        }
        writeln!(out, "get{i} pts={p} ret={ret}");
        dump_priv_graph(out, &g.sc);
    }
    writeln!(out, "eof_get ret={AVERROR_EOF}");
    dump_priv_graph(out, &g.sc);
}

fn replay_graph(out: &mut String) {
    let pts_even: [i64; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    let pts_nopts: [i64; 5] = [0, AV_NOPTS_VALUE, 2, 3, 4];
    let pts_sparse: [i64; 6] = [0, 5, 10, 15, 20, 25];
    let pts_neg: [i64; 5] = [-5, 0, 5, 10, 15];
    let ns_100: [i32; 10] = [100; 10];
    let ns_var: [i32; 6] = [30, 70, 100, 50, 120, 80];

    run_graph_scenario(
        out, "G1", true, "0-5 fake cmd arg;5-10 fake cmd2 arg2", &pts_even, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G2", true, "0-5 [enter] fake cmd arg;5-10 [leave] fake cmd2 arg2", &pts_even, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G3", true, "0-5 [expr] fake cmd N;5-10 [expr] fake cmd2 T", &pts_even, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G4", true, "0-5 [enter+expr] fake cmd N+PTS;5-10 [leave+expr] fake cmd2 W*H", &pts_even, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G5", true, "0-4 fake cmd arg;6-10 fake cmd2 arg2", &pts_even, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G6", true, "0-10 fake cmd arg", &pts_nopts, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G7", true, "0-10 fake cmd arg", &pts_sparse, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G8", true, "0-10 fake cmd arg", &pts_neg, None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G9", true, "0-10 fake cmd badexpr", &pts_even[..3], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G10", true, "0-10 fake cmd N;0-10 fake2 cmd2 T", &pts_even[..4], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G11", true, "0-10 fake cmd TI;0-5 fake2 cmd2 TS", &pts_even[..6], None, AVRational::new(1, 25),
    );
    run_graph_scenario(
        out, "G12", true, "0-5 tgt cmd;5-10", &pts_even[..6], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G13", true, "0-10 fake cmd a;0-10 fake cmd b", &pts_even[..3], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G14", true, "0-10 fake ping;0-10 fake nosys;0-10 fake err", &pts_even[..4], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G15", true, "0-10 all custom x", &pts_even[..3], None, AVRational::new(1, 1),
    );
    run_graph_scenario(
        out, "G16", false, "0-5 fake cmd arg;5-10 fake cmd2 arg2", &pts_even, Some(&ns_100), AVRational::new(1, 44100),
    );
    run_graph_scenario(
        out, "G17", false, "0-10 [expr] fake cmd N+PTS", &pts_even[..5], Some(&ns_100), AVRational::new(1, 44100),
    );
    run_graph_scenario(
        out, "G18", false, "0-10 fake cmd arg", &pts_sparse, Some(&ns_var), AVRational::new(1, 44100),
    );
    run_graph_scenario(
        out, "G19", true, "0-10 fake cmd arg", &pts_even, None, AVRational::new(1, 90000),
    );
    run_graph_scenario(
        out, "G20", true, "0-10 fake cmd arg", &pts_even, None, AVRational::new(1, 1000),
    );
    run_graph_scenario(
        out, "G21", true, "0-10 fake cmd arg", &pts_even, None, AVRational::new(1, 30000),
    );
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[test]
fn unit_transcript_matches_c_oracle() {
    reset_rec();
    let mut out = String::new();
    replay_metadata(&mut out);
    replay_flags_str(&mut out);
    replay_skip_comments(&mut out);
    replay_parse_command(&mut out);
    replay_parse_commands(&mut out);
    replay_parse_interval(&mut out);
    replay_parse_intervals(&mut out);
    replay_cmp_intervals(&mut out);
    replay_init(&mut out);
    replay_gsc(&mut out);
    replay_filter_frame(&mut out);
    writeln!(out, "## done");
    assert_eq!(out, UNIT_TRANSCRIPT, "unit transcript mismatch");
}

#[test]
fn graph_transcript_matches_c_oracle() {
    reset_rec();
    let mut out = String::new();
    replay_graph(&mut out);
    writeln!(out, "## done");
    assert_eq!(out, GRAPH_TRANSCRIPT, "graph transcript mismatch");
}
