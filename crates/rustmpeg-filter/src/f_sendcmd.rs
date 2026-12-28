//! `libavfilter/f_sendcmd.c` (FFmpeg release/9.1) — the `sendcmd` (video)
//! and `asendcmd` (audio) filters.
//!
//! Clean-room 1:1 port of the upstream source.  The filters parse a script
//! of timed *intervals* (`START[-END] [FLAGS] target command arg ... ;`)
//! and, for every input frame whose timestamp falls inside an interval,
//! dispatch the interval's commands to the filter graph through
//! `avfilter_graph_send_command()` — `enter` commands on interval entry,
//! `leave` commands on exit and `expr` commands for every frame while the
//! interval is enabled (the `arg` is evaluated as an expression with the
//! `N`/`T`/`PTS`/`TS`/`TE`/`TI`/`W`/`H` variables).
//!
//! # Mapping onto the local filter model
//!
//! The port targets [`crate::avfilter`], the crate's literal libavfilter
//! internal model (`AVFilterContext`/`AVFilterLink` behind
//! `Rc<RefCell<_>>`, `filter_frame` pad callbacks, `ff_filter_frame`).
//! Every upstream function is kept with the same name and the same
//! observable behaviour:
//!
//! * [`make_command_flags_str`], [`skip_comments`], [`clear_command`],
//!   [`parse_command`], [`parse_commands`], [`parse_interval`],
//!   [`parse_intervals`], [`cmp_intervals`], [`init`], [`uninit`],
//!   [`filter_frame`] are line-by-line ports of the static C functions.
//!   The C `const char **buf` cursor is modelled by the public
//!   [`Cursor`] (a `&str` plus a byte position); C string semantics are
//!   preserved (an embedded NUL terminates the buffer, see
//!   [`parse_intervals`]).
//! * [`avfilter_graph_send_command`] is a local port of the
//!   `libavfilter/avfiltergraph.c` function of the same name (the crate
//!   does not export it); it drives the crate's
//!   [`avfilter_process_command`] over `AVFilterGraph.filters` in order.
//! * [`ff_vf_sendcmd`] / [`ff_af_asendcmd`] build the `AVFilter`
//!   descriptors (`sendcmd` / `asendcmd`), including the `AVOption` tables
//!   and `AVClass` as metadata parity.
//! * [`ts2d`] / [`ts2t`] are the `TS2D` / `TS2T` macros of
//!   `libavfilter/filters.h` (NAN for `AV_NOPTS_VALUE`, otherwise
//!   `(double)ts [* av_q2d(tb)]`).
//!
//! # Private-data model (documented adaptation)
//!
//! Upstream keeps the whole `SendCmdContext` (including the heap
//! `Interval *intervals` array) in one `av_mallocz`'d private struct
//! addressed by `AVOption.offset`.  The crate's [`crate::avfilter`] models
//! `priv_` as an `OptObject` (raw POD bytes + an owned side map) which
//! cannot host the `Vec<Interval>` tree, so this port stores a plain
//! [`SendCmdContext`] in `priv_` instead (same trick as `f_segment.rs`).
//! Consequences:
//!
//! * The `AVOption` tables / `AVClass` are metadata parity only; offsets
//!   are computed with `offset_of!` on the Rust struct (which does not
//!   match the C layout).  Options are applied by [`sendcmd_init_str`],
//!   which reuses the crate's `ff_filter_opt_parse` (identical
//!   `key=val:key=val` grammar, escaping and positional shorthand) and
//!   then calls the filter's `init` callback, mirroring
//!   `avfilter_init_str` for this filter's four string options.  Generic
//!   options (`threads`, `enable`, ...) are not applied.
//! * `priv_size` is `size_of::<SendCmdContext>()` (176: the Rust struct
//!   owns `Vec`/`String`s) rather than C's `sizeof(SendCmdContext)` (40:
//!   raw pointers).  It is a layout artifact only — the private object is
//!   always the Rust struct (see [`sendcmd_context`]).
//! * [`sendcmd_context`] is the canonical constructor: it runs
//!   `ff_filter_alloc` (which sets up the class, pads, `execute`, ...)
//!   and then installs the [`SendCmdContext`] private object.
//! * `av_log` calls keep the exact upstream strings but pass a `None` log
//!   context (the C context is the private struct, which is not an
//!   `OptObject` here).
//! * `clear_command` clears the Rust `String`s where C `av_freep`s the
//!   `char *` fields (both leave the command unusable; the pointers are
//!   never read after `uninit`).
//!
//! # Integer / floating point exactness
//!
//! All arithmetic that C performs with `-fwrapv` uses `wrapping_*` here
//! (`cmd_count++`, `interval_count++`, `flags += ...`).  The interval
//! sort uses the exact upstream comparator
//! `2 * FFDIFFSIGN(start_ts) + FFDIFFSIGN(index)`; because `index` is
//! unique this is a total order, so Rust's stable `sort_by` produces the
//! same permutation as C `qsort`.  Expression evaluation goes through the
//! crate's bit-exact `av_expr_parse_and_eval`; the `%g` formatting of the
//! result uses [`format_g`] (the crate's C-printf `%g` port).  Timestamp
//! rescaling uses the crate's bit-exact `av_rescale_q`.
//!
//! # Documented limits
//!
//! * The graph scheduler is not exercised by this module; tests drive
//!   [`filter_frame`] / [`avfilter_graph_send_command`] directly (see
//!   `tests/oracle_filter_f_sendcmd.rs`).
//! * Non-UTF-8 bytes in a commands file are replaced with U+FFFD
//!   (`String::from_utf8_lossy`), where C would keep the raw bytes; token
//!   boundaries are unaffected because every delimiter is ASCII.
//! * C `qsort`/`av_realloc_f` growth patterns (16, doubling) are not
//!   reproduced (a `Vec` is used); they are not observable.
//! * The `res` reply buffer is a zeroed `[u8; 1024]` (C leaves it
//!   uninitialized but always writes `res[0] = 0` first, so the bytes are
//!   equivalent).
//! * [`avfilter_graph_send_command`] truncates the reply slice to
//!   `res_len` before calling [`avfilter_process_command`]: C hands
//!   callees the full buffer plus `res_len` (and `av_strlcatf` limits
//!   itself to `res_len`), while the crate models the reply as a byte
//!   slice — the crate's ping path ignores `res_len`, so the truncation
//!   keeps the limits identical.
//! * C NULL `arg` is not representable (the crate's `process_command`
//!   contract is a non-NULL `&str`); [`avfilter_graph_send_command`]
//!   takes `arg: &str`.

use rustmpeg_util::avstring::av_strtok;
use rustmpeg_util::error::{
    av_err2str, averror, AVERROR_OPTION_NOT_FOUND, AV_NOPTS_VALUE,
};
use rustmpeg_util::eval::av_expr_parse_and_eval;
use rustmpeg_util::file::av_file_map;
use rustmpeg_util::frame::AVFrame;
use rustmpeg_util::log::{
    av_default_item_name, av_log, AV_LOG_DEBUG, AV_LOG_ERROR, AV_LOG_VERBOSE,
};
use rustmpeg_util::mathematics::av_rescale_q;
use rustmpeg_util::opt::{
    av_get_token, format_g, AVClass, AVOption, AV_OPT_FLAG_AUDIO_PARAM,
    AV_OPT_FLAG_FILTERING_PARAM, AV_OPT_FLAG_VIDEO_PARAM, AVDictionary,
    AV_CLASS_STATE_INITIALIZED, OptObject,
};
use rustmpeg_util::parseutils::av_parse_time;
use rustmpeg_util::rational::AVRational;
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

use crate::avfilter::{
    avfilter_process_command, ff_filter_alloc, ff_filter_frame, ff_filter_opt_parse, AVFilter,
    AVFilterGraphRef, AVFilterPad, FilterContextRef, FilterLinkRef, AVMEDIA_TYPE_AUDIO,
    AVMEDIA_TYPE_VIDEO, AVFILTER_CMD_FLAG_FAST, AVFILTER_CMD_FLAG_ONE, AVFILTER_FLAG_METADATA_ONLY,
    FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT, FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE,
};

/// `FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS` (filters.h): the C macro combines
/// the SIZE and FORMAT bits; the crate exports the two bits separately.
const FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS: i32 =
    FF_FILTER_FLAG_DYNAMIC_FRAME_SIZE | FF_FILTER_FLAG_DYNAMIC_FRAME_FORMAT;

/// `COMMAND_FLAG_ENTER`.
pub const COMMAND_FLAG_ENTER: i32 = 1;
/// `COMMAND_FLAG_LEAVE`.
pub const COMMAND_FLAG_LEAVE: i32 = 2;
/// `COMMAND_FLAG_EXPR`.
pub const COMMAND_FLAG_EXPR: i32 = 4;

/// `AV_TIME_BASE_Q` (`(AVRational){1, AV_TIME_BASE}`).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `AVERROR(EINVAL)` (returned directly, like the C `return AVERROR(EINVAL)`).
const EINVAL: i32 = averror(22);
/// The POSIX `ENOSYS` errno (positive): every use is `AVERROR(ENOSYS)`,
/// i.e. `averror(ENOSYS)` — the C `int r = AVERROR(ENOSYS)` idiom.
const ENOSYS: i32 = 38;

/// `var_names[]` (frame number, frame time, frame pts, interval start/end,
/// interpolated value, width, height).
const VAR_NAMES: [&str; 8] = ["N", "T", "PTS", "TS", "TE", "TI", "W", "H"];

/// `enum var_name`.
const VAR_N: usize = 0;
const VAR_T: usize = 1;
const VAR_PTS: usize = 2;
const VAR_TS: usize = 3;
const VAR_TE: usize = 4;
const VAR_TI: usize = 5;
const VAR_W: usize = 6;
const VAR_H: usize = 7;
const VAR_VARS_NB: usize = 8;

/// `#define SPACES " \f\t\n\r"`.
const SPACES: &[u8] = b" \x0c\t\n\r";
/// `#define COMMAND_DELIMS " \f\t\n\r,;"`.
const COMMAND_DELIMS: &str = " \x0c\t\n\r,;";
/// `#define DELIMS " \f\t\n\r,;"`.
const DELIMS: &str = " \x0c\t\n\r,;";

// ============================================================ Command/Interval

/// `typedef struct Command`.
///
/// `target`/`command`/`arg` are Rust `String`s: C's `av_get_token` only
/// returns NULL on OOM, so after a successful [`parse_command`] the fields
/// are always non-NULL (possibly empty) strings.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Command {
    /// `int flags`.
    pub flags: i32,
    /// `char *target`.
    pub target: String,
    /// `char *command`.
    pub command: String,
    /// `char *arg`.
    pub arg: String,
    /// `int index`.
    pub index: i32,
}

/// `typedef struct Interval`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Interval {
    /// `int64_t start_ts` (microseconds).
    pub start_ts: i64,
    /// `int64_t end_ts` (microseconds).
    pub end_ts: i64,
    /// `int index`.
    pub index: i32,
    /// `Command *commands` (C heap array; Rust `Vec`).
    pub commands: Vec<Command>,
    /// `int enabled`.
    pub enabled: i32,
}

/// `typedef struct SendCmdContext`.
///
/// Field order matches upstream.  `class` is kept for fidelity; the crate
/// stores the `AVClass` on the `AVFilter` (see the module docs).
#[derive(Debug, Default)]
pub struct SendCmdContext {
    /// `const AVClass *class` (unused; metadata only).
    pub class: Option<AVClass>,
    /// `Interval *intervals`.
    pub intervals: Vec<Interval>,
    /// `int nb_intervals`.
    pub nb_intervals: i32,
    /// `char *commands_filename`.
    pub commands_filename: Option<String>,
    /// `char *commands_str`.
    pub commands_str: Option<String>,
}

// ============================================================ priv accessors

/// Short immutable borrow of the [`SendCmdContext`] private object.
fn sendcmd_read<T>(ctx: &FilterContextRef, f: impl FnOnce(&SendCmdContext) -> T) -> T {
    let c = ctx.borrow();
    let s = c
        .priv_
        .as_ref()
        .and_then(|p| p.downcast_ref::<SendCmdContext>())
        .expect("sendcmd private data");
    f(s)
}

/// Short mutable borrow of the [`SendCmdContext`] private object.
///
/// No `RefCell` borrow of `ctx` may be held across the closure: command
/// dispatch re-enters the graph (and potentially this very context).
fn sendcmd_write<T>(ctx: &FilterContextRef, f: impl FnOnce(&mut SendCmdContext) -> T) -> T {
    let mut c = ctx.borrow_mut();
    let s = c
        .priv_
        .as_mut()
        .and_then(|p| p.downcast_mut::<SendCmdContext>())
        .expect("sendcmd private data");
    f(s)
}

// ==================================================================== Cursor

/// Byte cursor over the commands string, mirroring C's advancing
/// `const char **buf` (`*buf += strspn(...)`, `(*buf)++`, ...).
///
/// All operations are byte-oriented like the C string functions; the
/// buffer is a `&str` whose delimiter set is ASCII, so multi-byte UTF-8
/// sequences never interfere with token boundaries.
#[derive(Debug, Clone, Copy)]
pub struct Cursor<'a> {
    /// The whole buffer (C keeps the original allocation; only the
    /// position advances).
    pub buf: &'a str,
    /// Current byte offset (C: the `*buf` pointer value).
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    /// `const char *buf = ...;` — a cursor at offset 0.
    #[must_use]
    pub fn new(buf: &'a str) -> Self {
        Self { buf, pos: 0 }
    }

    /// `**buf` (0 at the end of the buffer).
    #[must_use]
    pub fn cur(&self) -> u8 {
        self.buf.as_bytes().get(self.pos).copied().unwrap_or(0)
    }

    /// The remaining string (`*buf`).
    #[must_use]
    pub fn rest(&self) -> &'a str {
        &self.buf[self.pos..]
    }

    /// `*buf += n` (clamped to the buffer end; C would run off the end
    /// only on a bug, every caller advances by a `strspn`/`strcspn` count
    /// or by 1 after a non-NUL check).
    pub fn advance(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }

    /// `(*buf)++` (no-op at the end).
    pub fn inc(&mut self) {
        if self.pos < self.buf.len() {
            self.pos += 1;
        }
    }

    /// `strspn(*buf, chars)` at the cursor.
    #[must_use]
    pub fn strspn(&self, chars: &[u8]) -> usize {
        let b = self.buf.as_bytes();
        let mut i = self.pos;
        while i < b.len() && chars.contains(&b[i]) {
            i += 1;
        }
        i - self.pos
    }

    /// `strcspn(*buf, chars)` at the cursor.
    #[must_use]
    pub fn strcspn(&self, chars: &[u8]) -> usize {
        let b = self.buf.as_bytes();
        let mut i = self.pos;
        while i < b.len() && !chars.contains(&b[i]) {
            i += 1;
        }
        i - self.pos
    }

    /// `*buf += strspn(*buf, SPACES)`.
    pub fn skip_spaces(&mut self) {
        let n = self.strspn(SPACES);
        self.advance(n);
    }

    /// `av_get_token(buf, term)` — extracts the token at the cursor
    /// (skipping leading whitespace, processing `\` escapes and `'...'`
    /// quotes, trimming trailing whitespace) and advances the cursor.
    pub fn get_token(&mut self, term: &str) -> String {
        av_get_token(self.buf, &mut self.pos, term)
    }
}

// ===================================================== make_command_flags_str

/// `static inline char *make_command_flags_str(AVBPrint *pbuf, int flags)`.
///
/// Joins the set flag names with `+` (`"enter+leave+expr"`); the C
/// `AVBPrint` is replaced by a `String` (same bytes).
#[must_use]
pub fn make_command_flags_str(flags: i32) -> String {
    const FLAG_STRINGS: [&str; 3] = ["enter", "leave", "expr"];
    let mut out = String::new();
    let mut is_first = true;
    for (i, s) in FLAG_STRINGS.iter().enumerate() {
        if flags & (1 << i) != 0 {
            if !is_first {
                out.push('+');
            }
            out.push_str(s);
            is_first = false;
        }
    }
    out
}

// ============================================================== clear_command

/// `static void clear_command(Command *cmd)`.
///
/// C `av_freep`s the three strings (leaving NULL); Rust clears them in
/// place (see the module docs).
pub fn clear_command(cmd: &mut Command) {
    cmd.flags = 0;
    cmd.index = 0;
    cmd.target.clear();
    cmd.command.clear();
    cmd.arg.clear();
}

// ============================================================ skip_comments

/// `static void skip_comments(const char **buf)`.
pub fn skip_comments(cur: &mut Cursor) {
    while cur.cur() != 0 {
        // skip leading spaces
        cur.skip_spaces();
        if cur.cur() != b'#' {
            break;
        }

        cur.inc();

        // skip comment until the end of line
        let n = cur.strcspn(b"\n");
        cur.advance(n);
        if cur.cur() != 0 {
            cur.inc();
        }
    }
}

// ============================================================ parse_command

/// `static int parse_command(Command *cmd, int cmd_count, int interval_count,
/// const char **buf, void *log_ctx)`.
///
/// Returns 1 on success, `AVERROR(EINVAL)` on a parse error.
pub fn parse_command(
    cmd: &mut Command,
    cmd_count: i32,
    interval_count: i32,
    cur: &mut Cursor,
) -> i32 {
    // memset(cmd, 0, sizeof(Command)); cmd->index = cmd_count;
    *cmd = Command::default();
    cmd.index = cmd_count;

    /* format: [FLAGS] target command arg */
    cur.skip_spaces();

    /* parse flags */
    if cur.cur() == b'[' {
        cur.inc(); /* skip "[" */

        while cur.cur() != 0 {
            let len = cur.strcspn(b"|+]");
            let rest = cur.rest();

            // strncmp(*buf, "enter", strlen("enter")) — a prefix match.
            if rest.starts_with("enter") {
                cmd.flags |= COMMAND_FLAG_ENTER;
            } else if rest.starts_with("leave") {
                cmd.flags |= COMMAND_FLAG_LEAVE;
            } else if rest.starts_with("expr") {
                cmd.flags |= COMMAND_FLAG_EXPR;
            } else {
                // av_strlcpy(flag_buf, *buf, sizeof(flag_buf)): <= 63 bytes.
                let bytes = cur.rest().as_bytes();
                let flag_buf =
                    String::from_utf8_lossy(&bytes[..bytes.len().min(63)]).into_owned();
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Unknown flag '{flag_buf}' in interval #{interval_count}, command #{cmd_count}\n"
                    ),
                );
                return EINVAL;
            }
            cur.advance(len);
            if cur.cur() == b']' {
                break;
            }
            if cur.strspn(b"+|") == 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Invalid flags char '{}' in interval #{interval_count}, command #{cmd_count}\n",
                        cur.cur() as char
                    ),
                );
                return EINVAL;
            }
            if cur.cur() != 0 {
                cur.inc();
            }
        }

        if cur.cur() != b']' {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    concat!(
                        "Missing flag terminator or extraneous data found at the end of flags ",
                        "in interval #{0}, command #{1}\n"
                    ),
                    interval_count, cmd_count
                ),
            );
            return EINVAL;
        }
        cur.inc(); /* skip "]" */
    } else {
        cmd.flags = COMMAND_FLAG_ENTER;
    }

    cur.skip_spaces();
    cmd.target = cur.get_token(COMMAND_DELIMS);
    if cmd.target.is_empty() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "No target specified in interval #{interval_count}, command #{cmd_count}\n"
            ),
        );
        clear_command(cmd);
        return EINVAL;
    }

    cur.skip_spaces();
    cmd.command = cur.get_token(COMMAND_DELIMS);
    if cmd.command.is_empty() {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!(
                "No command specified in interval #{interval_count}, command #{cmd_count}\n"
            ),
        );
        clear_command(cmd);
        return EINVAL;
    }

    cur.skip_spaces();
    cmd.arg = cur.get_token(COMMAND_DELIMS);

    1
}

// ============================================================ parse_commands

/// `static int parse_commands(Command **cmds, int *nb_cmds, int interval_count,
/// const char **buf, void *log_ctx)`.
///
/// The C `av_realloc_f` growth (16, doubling) is replaced by a `Vec`
/// (unobservable).  Returns 0 on success, `AVERROR(EINVAL)` on error.
pub fn parse_commands(cmds: &mut Vec<Command>, interval_count: i32, cur: &mut Cursor) -> i32 {
    let mut cmd_count: i32 = 0;

    cmds.clear();

    while cur.cur() != 0 {
        let mut cmd = Command::default();

        let ret = parse_command(&mut cmd, cmd_count, interval_count, cur);
        if ret < 0 {
            return ret;
        }
        cmd_count = cmd_count.wrapping_add(1);

        // (re)allocate commands array if required — Vec::push.
        cmds.push(cmd);

        cur.skip_spaces();
        if cur.cur() != 0 && cur.cur() != b';' && cur.cur() != b',' {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    concat!(
                        "Missing separator or extraneous data found at the end of ",
                        "interval #{0}, in command #{1}\n"
                    ),
                    interval_count, cmd_count
                ),
            );
            let cmd = cmds.last().expect("command just pushed");
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Command was parsed as: flags:[{}] target:{} command:{} arg:{}\n",
                    make_command_flags_str(cmd.flags),
                    cmd.target,
                    cmd.command,
                    cmd.arg
                ),
            );
            return EINVAL;
        }
        if cur.cur() == b';' {
            break;
        }
        if cur.cur() == b',' {
            cur.inc();
        }
    }

    0
}

// ============================================================ parse_interval

/// `static int parse_interval(Interval *interval, int interval_count,
/// const char **buf, void *log_ctx)`.
pub fn parse_interval(
    interval: &mut Interval,
    interval_count: i32,
    cur: &mut Cursor,
) -> i32 {
    cur.skip_spaces();
    if cur.cur() == 0 {
        return 0;
    }

    /* reset data */
    *interval = Interval::default();
    interval.index = interval_count;

    /* format: INTERVAL COMMANDS */

    /* parse interval */
    let intervalstr = cur.get_token(DELIMS);
    if !intervalstr.is_empty() {
        // av_strtok(intervalstr, "-", &end) — in-place split in C; here a
        // non-consuming split of the token bytes.
        let mut saveptr: Option<&[u8]> = None;
        let start = av_strtok(Some(intervalstr.as_bytes()), b"-", &mut saveptr);
        let Some(start) = start else {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Invalid interval specification '{intervalstr}' in interval #{interval_count}\n"
                ),
            );
            return EINVAL;
        };
        let start_str = String::from_utf8_lossy(start).into_owned();

        // av_parse_time writes INT64_MIN into *timeval even on failure.
        let mut ret = av_parse_time(&mut interval.start_ts, &start_str, true);
        if ret < 0 {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Invalid start time specification '{start_str}' in interval #{interval_count}\n"
                ),
            );
            return ret;
        }

        let mut end_str: Option<String> = None;
        if let Some(end) = saveptr {
            let end_s = String::from_utf8_lossy(end).into_owned();
            ret = av_parse_time(&mut interval.end_ts, &end_s, true);
            if ret < 0 {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Invalid end time specification '{end_s}' in interval #{interval_count}\n"
                    ),
                );
                return ret;
            }
            end_str = Some(end_s);
        } else {
            interval.end_ts = i64::MAX;
        }
        if interval.end_ts < interval.start_ts {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    concat!(
                        "Invalid end time '{0}' in interval #{1}: ",
                        "cannot be lesser than start time '{2}'\n"
                    ),
                    end_str.as_deref().unwrap_or_default(),
                    interval_count,
                    start_str
                ),
            );
            return EINVAL;
        }
    } else {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("No interval specified for interval #{interval_count}\n"),
        );
        return EINVAL;
    }

    /* parse commands */
    parse_commands(&mut interval.commands, interval_count, cur)
}

// ============================================================ parse_intervals

/// `static int parse_intervals(Interval **intervals, int *nb_intervals,
/// const char *buf, void *log_ctx)`.
///
/// `buf` is `Option` to mirror C's `if (!buf) return 0;` NULL guard.
/// An embedded NUL truncates the buffer (C string semantics: every
/// `strspn`/`strcspn`/`av_get_token` stops at the first NUL).
pub fn parse_intervals(intervals: &mut Vec<Interval>, buf: Option<&str>) -> i32 {
    intervals.clear();

    let Some(buf) = buf else {
        return 0;
    };
    let buf = match buf.find('\0') {
        Some(i) => &buf[..i],
        None => buf,
    };

    let mut cur = Cursor::new(buf);
    let mut interval_count: i32 = 0;

    loop {
        let mut interval = Interval::default();

        skip_comments(&mut cur);
        if cur.cur() == 0 {
            break;
        }

        let ret = parse_interval(&mut interval, interval_count, &mut cur);
        if ret < 0 {
            return ret;
        }

        cur.skip_spaces();
        if cur.cur() != 0 {
            if cur.cur() != b';' {
                av_log(
                    None,
                    AV_LOG_ERROR,
                    &format!(
                        "Missing terminator or extraneous data found at the end of interval #{interval_count}\n"
                    ),
                );
                return EINVAL;
            }
            cur.inc(); /* skip ';' */
        }
        interval_count = interval_count.wrapping_add(1);

        // (re)allocate intervals array if required — Vec::push.
        intervals.push(interval);
    }

    0
}

// ============================================================= cmp_intervals

/// `FFDIFFSIGN(a, b)` = `((a) > (b)) - ((a) < (b))`.
fn ff_diff_sign(a: i64, b: i64) -> i32 {
    i32::from(a > b) - i32::from(a < b)
}

/// `static int cmp_intervals(const void *a, const void *b)`.
///
/// `2 * FFDIFFSIGN(start_ts) + FFDIFFSIGN(index)`; `index` is unique, so
/// this is a total order and Rust's stable sort matches C `qsort`.
pub fn cmp_intervals(a: &Interval, b: &Interval) -> i32 {
    2 * ff_diff_sign(a.start_ts, b.start_ts)
        + ff_diff_sign(i64::from(a.index), i64::from(b.index))
}

/// `qsort` comparator adapter for `sort_by`.
fn cmp_intervals_ordering(a: &Interval, b: &Interval) -> std::cmp::Ordering {
    cmp_intervals(a, b).cmp(&0)
}

// ======================================================================= init

/// `static av_cold int init(AVFilterContext *ctx)`.
pub fn init(ctx: &FilterContextRef) -> i32 {
    let (commands_filename, commands_str) =
        sendcmd_read(ctx, |s| (s.commands_filename.clone(), s.commands_str.clone()));

    if (i32::from(commands_filename.is_some()) + i32::from(commands_str.is_some())) != 1 {
        av_log(
            None,
            AV_LOG_ERROR,
            "One and only one of the filename or commands options must be specified\n",
        );
        return EINVAL;
    }

    let mut commands_str = commands_str;
    if let Some(filename) = commands_filename {
        // av_file_map() + av_malloc(file_bufsize + 1) + memcpy + NUL:
        // the Vec is the file bytes; the trailing NUL is implicit.
        match av_file_map(&filename, 0) {
            Ok(file_buf) => {
                commands_str = Some(String::from_utf8_lossy(&file_buf).into_owned());
            }
            Err(ret) => return ret,
        }
    }

    sendcmd_write(ctx, |s| s.commands_str = commands_str);

    let mut intervals = Vec::new();
    let ret = {
        let cs = sendcmd_read(ctx, |s| s.commands_str.clone());
        parse_intervals(&mut intervals, cs.as_deref())
    };
    if ret < 0 {
        // C leaves the partially parsed array in s->intervals.
        sendcmd_write(ctx, |s| {
            s.nb_intervals = intervals.len() as i32;
            s.intervals = intervals;
        });
        return ret;
    }

    if intervals.is_empty() {
        av_log(None, AV_LOG_ERROR, "No commands were specified\n");
        sendcmd_write(ctx, |s| {
            s.nb_intervals = 0;
            s.intervals = intervals;
        });
        return EINVAL;
    }

    intervals.sort_by(cmp_intervals_ordering);

    let nb_intervals = intervals.len() as i32;
    sendcmd_write(ctx, |s| {
        s.intervals = intervals;
        s.nb_intervals = nb_intervals;
    });

    av_log(None, AV_LOG_DEBUG, "Parsed commands:\n");
    let intervals = sendcmd_read(ctx, |s| s.intervals.clone());
    for interval in &intervals {
        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "start_time:{} end_time:{} index:{}\n",
                fmt_f64(interval.start_ts as f64 / 1_000_000.0),
                fmt_f64(interval.end_ts as f64 / 1_000_000.0),
                interval.index
            ),
        );
        for cmd in &interval.commands {
            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "    [{}] target:{} command:{} arg:{} index:{}\n",
                    make_command_flags_str(cmd.flags),
                    cmd.target,
                    cmd.command,
                    cmd.arg,
                    cmd.index
                ),
            );
        }
    }

    0
}

/// C `%f` (default precision 6) for the `av_log` time dumps.
fn fmt_f64(x: f64) -> String {
    format!("{x:.6}")
}

// ===================================================================== uninit

/// `static av_cold void uninit(AVFilterContext *ctx)`.
pub fn uninit(ctx: &FilterContextRef) {
    sendcmd_write(ctx, |s| {
        for interval in &mut s.intervals {
            for cmd in &mut interval.commands {
                clear_command(cmd);
            }
            interval.commands.clear();
        }
        s.intervals.clear();
    });
}

// ================================================================ TS2D / TS2T

/// `TS2D(ts)` (`libavfilter/filters.h`): NAN for `AV_NOPTS_VALUE`,
/// otherwise `(double)ts`.
#[must_use]
pub fn ts2d(ts: i64) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64
    }
}

/// `TS2T(ts, tb)` (`libavfilter/filters.h`): NAN for `AV_NOPTS_VALUE`,
/// otherwise `(double)ts * av_q2d(tb)`.
#[must_use]
pub fn ts2t(ts: i64, tb: AVRational) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64 * tb.q2d()
    }
}

// ============================================================ filter_frame

/// `static int filter_frame(AVFilterLink *inlink, AVFrame *ref)`.
///
/// Takes ownership of the frame (the framed wrapper's contract): the frame
/// is forwarded to `inlink->dst->outputs[0]` or dropped on error.
pub fn filter_frame(inlink: &FilterLinkRef, frame: &mut Option<AVFrame>) -> i32 {
    let Some(ref_) = frame.take() else {
        // C would dereference NULL; unreachable through the framed wrapper.
        return 0;
    };

    let ctx = {
        let l = inlink.borrow();
        l.dst.as_ref().and_then(|d| d.upgrade())
    }
    .expect("sendcmd input link destination");

    if ref_.pts == AV_NOPTS_VALUE {
        return filter_frame_end(inlink, &ctx, ref_);
    }

    let (time_base, graph, frame_count_in) = {
        let l = inlink.borrow();
        (l.time_base, l.graph.clone(), l.frame_count_in)
    };

    let ts = av_rescale_q(ref_.pts, time_base, AV_TIME_BASE_Q);

    let nb_intervals = sendcmd_read(&ctx, |s| s.nb_intervals);
    for i in 0..nb_intervals {
        // Compute the flags for this frame, mutating interval->enabled,
        // and snapshot the commands (the dispatch below re-enters the
        // graph, so no RefCell borrow may be held across it).
        let (flags, index, start_ts, end_ts, commands) = sendcmd_write(&ctx, |s| {
            let interval = &mut s.intervals[i as usize];
            let mut flags = 0;

            let within = ts >= interval.start_ts && ts < interval.end_ts;
            if interval.enabled == 0 && within {
                flags += COMMAND_FLAG_ENTER;
                interval.enabled = 1;
            }
            if interval.enabled != 0 && !within {
                flags += COMMAND_FLAG_LEAVE;
                interval.enabled = 0;
            }
            if interval.enabled != 0 {
                flags += COMMAND_FLAG_EXPR;
            }

            (
                flags,
                interval.index,
                interval.start_ts,
                interval.end_ts,
                interval.commands.clone(),
            )
        });

        if flags == 0 {
            continue;
        }

        av_log(
            None,
            AV_LOG_VERBOSE,
            &format!(
                "[{}] interval #{} start_ts:{} end_ts:{} ts:{}\n",
                make_command_flags_str(flags),
                index,
                fmt_f64(start_ts as f64 / 1_000_000.0),
                fmt_f64(end_ts as f64 / 1_000_000.0),
                fmt_f64(ts as f64 / 1_000_000.0)
            ),
        );

        for cmd in &commands {
            if cmd.flags & flags == 0 {
                continue;
            }

            let cmd_arg: String;
            if cmd.flags & COMMAND_FLAG_EXPR != 0 {
                let start = ts2t(start_ts, AV_TIME_BASE_Q);
                let end = ts2t(end_ts, AV_TIME_BASE_Q);
                let current = ts2t(ref_.pts, time_base);

                let mut var_values = [0.0f64; VAR_VARS_NB];
                var_values[VAR_N] = frame_count_in as f64;
                var_values[VAR_PTS] = ts2d(ref_.pts);
                var_values[VAR_T] = current;
                var_values[VAR_TS] = start;
                var_values[VAR_TE] = end;
                var_values[VAR_TI] = (current - start) / (end - start);
                var_values[VAR_W] = ref_.width as f64;
                var_values[VAR_H] = ref_.height as f64;

                match av_expr_parse_and_eval(
                    &cmd.arg,
                    &VAR_NAMES,
                    &var_values,
                    &[],
                    &[],
                    &[],
                    &[],
                    &mut (),
                ) {
                    Ok(res) => cmd_arg = format_g(res),
                    Err(_) => {
                        av_log(
                            None,
                            AV_LOG_ERROR,
                            &format!(
                                "Invalid expression '{}' for command argument.\n",
                                cmd.arg
                            ),
                        );
                        // av_frame_free(&ref): dropping ref_ frees it.
                        return EINVAL;
                    }
                }
            } else {
                cmd_arg = cmd.arg.clone();
            }

            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "Processing command #{} target:{} command:{} arg:{}\n",
                    cmd.index, cmd.target, cmd.command, cmd_arg
                ),
            );

            // char buf[1024]; — zeroed (C writes res[0] = 0 before use).
            let mut res = [0u8; 1024];
            let res_len = res.len() as i32;
            let graph = graph.as_ref().and_then(|w| w.upgrade());
            let ret = avfilter_graph_send_command(
                graph.as_ref(),
                &cmd.target,
                &cmd.command,
                &cmd_arg,
                Some(&mut res),
                res_len,
                AVFILTER_CMD_FLAG_ONE,
            );
            let res_str = match res.iter().position(|&b| b == 0) {
                Some(end) => String::from_utf8_lossy(&res[..end]).into_owned(),
                None => String::from_utf8_lossy(&res[..]).into_owned(),
            };
            av_log(
                None,
                AV_LOG_VERBOSE,
                &format!(
                    "Command reply for command #{}: ret:{} res:{}\n",
                    cmd.index,
                    av_err2str(ret),
                    res_str
                ),
            );
            // C av_freep(&cmd_arg) for EXPR commands: cmd_arg is a local
            // String here, dropped at the end of the iteration.
        }
    }

    filter_frame_end(inlink, &ctx, ref_)
}

/// The `end:` label of the C `filter_frame`: forward the frame according
/// to the input link media type.
fn filter_frame_end(inlink: &FilterLinkRef, ctx: &FilterContextRef, frame: AVFrame) -> i32 {
    let type_ = inlink.borrow().type_;
    match type_ {
        AVMEDIA_TYPE_VIDEO | AVMEDIA_TYPE_AUDIO => {
            let out = {
                let c = ctx.borrow();
                c.outputs.first().and_then(|o| o.clone())
            }
            .expect("sendcmd output link");
            ff_filter_frame(&out, frame)
        }
        _ => averror(ENOSYS),
    }
}

// ================================================== avfilter_graph_send_command

/// `int avfilter_graph_send_command(AVFilterGraph *graph, const char *target,
/// const char *cmd, const char *arg, char *res, int res_len, int flags)`
/// (libavfilter/avfiltergraph.c) — local port, drives the crate's
/// [`avfilter_process_command`].
///
/// `graph` is `Option` to mirror C's `if (!graph) return AVERROR(ENOSYS);`
/// (the C caller passes `inl->graph`, which is NULL for links outside a
/// graph).
pub fn avfilter_graph_send_command(
    graph: Option<&AVFilterGraphRef>,
    target: &str,
    cmd: &str,
    arg: &str,
    mut res: Option<&mut [u8]>,
    res_len: i32,
    flags: i32,
) -> i32 {
    let mut r = averror(ENOSYS);

    let Some(graph) = graph else {
        return r;
    };

    if flags & AVFILTER_CMD_FLAG_ONE != 0 && flags & AVFILTER_CMD_FLAG_FAST == 0 {
        r = avfilter_graph_send_command(
            Some(graph),
            target,
            cmd,
            arg,
            res.as_deref_mut(),
            res_len,
            flags | AVFILTER_CMD_FLAG_FAST,
        );
        if r != averror(ENOSYS) {
            return r;
        }
    }

    if res_len != 0 {
        if let Some(res) = res.as_deref_mut() {
            // C writes res[0] = 0 unconditionally; skip an empty slice
            // (would be out of bounds in C too).
            if !res.is_empty() {
                res[0] = 0;
            }
        }
    }

    let nb_filters = graph.borrow().nb_filters;
    for i in 0..nb_filters {
        let filter = {
            let g = graph.borrow();
            g.filters.get(i as usize).cloned()
        };
        let Some(filter) = filter else {
            break;
        };
        let (name, filter_name) = {
            let f = filter.borrow();
            (f.name.clone(), f.filter.name.to_string())
        };
        if target == "all"
            || name.as_deref().is_some_and(|n| n == target)
            || filter_name == target
        {
            // C hands the callee the full buffer plus `res_len`; the crate's
            // `avfilter_process_command` models the reply as a byte slice,
            // so truncate it to `res_len` to keep `av_strlcatf` limits
            // identical (the ping path ignores `res_len` otherwise).
            let res_trunc = res.as_deref_mut().map(|r| {
                let n = if res_len > 0 {
                    (res_len as usize).min(r.len())
                } else {
                    0
                };
                &mut r[..n]
            });
            r = avfilter_process_command(&filter, cmd, arg, res_trunc, res_len, flags);
            if r != averror(ENOSYS) {
                if flags & AVFILTER_CMD_FLAG_ONE != 0 || r < 0 {
                    return r;
                }
            }
        }
    }

    r
}

// ================================================================ AVOptions

/// `options[]` (`AVFILTER_DEFINE_CLASS_EXT(sendcmd, "(a)sendcmd", options)`).
#[must_use]
pub fn sendcmd_options() -> Vec<AVOption> {
    let flags =
        AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_FILTERING_PARAM;
    vec![
        AVOption::string(
            "commands",
            "set commands",
            core::mem::offset_of!(SendCmdContext, commands_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::string(
            "c",
            "set commands",
            core::mem::offset_of!(SendCmdContext, commands_str),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::string(
            "filename",
            "set commands file",
            core::mem::offset_of!(SendCmdContext, commands_filename),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
        AVOption::string(
            "f",
            "set commands file",
            core::mem::offset_of!(SendCmdContext, commands_filename),
            None,
        )
        .range(0.0, 0.0)
        .flags_bits(flags),
    ]
}

/// `av_default_item_name` adapted to `AVClass.item_name`'s `String` return.
fn sendcmd_item_name(obj: &OptObject) -> String {
    av_default_item_name(obj).to_string()
}

/// `sendcmd_class` (`AVFILTER_DEFINE_CLASS_EXT(sendcmd, "(a)sendcmd", options)`).
///
/// Note the class name is `"(a)sendcmd"` (the `desc` argument of
/// `AVFILTER_DEFINE_CLASS_EXT`), shared by both filters.
#[must_use]
pub fn sendcmd_class() -> AVClass {
    AVClass {
        class_name: "(a)sendcmd",
        item_name: Some(sendcmd_item_name),
        option: sendcmd_options(),
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 0,
        parent_log_context_offset: 0,
        category: 7, // AV_CLASS_CATEGORY_FILTER
        query_ranges: None,
        child_class_iterate: None,
        state_flags_offset: 0,
    }
}

// ================================================================ FFFilter

/// `ff_vf_sendcmd` (`const FFFilter ff_vf_sendcmd`).
///
/// Built fresh on each call because `AVFilter` owns `Vec`s (the C object is
/// a static const).
#[must_use]
pub fn ff_vf_sendcmd() -> AVFilter {
    AVFilter {
        name: "sendcmd",
        description: Some("Send commands to filters."),
        inputs: vec![AVFilterPad {
            filter_frame: Some(filter_frame),
            ..AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)
        }],
        outputs: vec![AVFilterPad::new("default", AVMEDIA_TYPE_VIDEO)],
        priv_class: Some(sendcmd_class()),
        flags: AVFILTER_FLAG_METADATA_ONLY,
        init: Some(init),
        uninit: Some(uninit),
        priv_size: core::mem::size_of::<SendCmdContext>(),
        flags_internal: FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS,
        ..Default::default()
    }
}

/// `ff_af_asendcmd` (`const FFFilter ff_af_asendcmd`).
#[must_use]
pub fn ff_af_asendcmd() -> AVFilter {
    AVFilter {
        name: "asendcmd",
        description: Some("Send commands to filters."),
        inputs: vec![AVFilterPad {
            filter_frame: Some(filter_frame),
            ..AVFilterPad::new("default", AVMEDIA_TYPE_AUDIO)
        }],
        outputs: vec![AVFilterPad::new("default", AVMEDIA_TYPE_AUDIO)],
        priv_class: Some(sendcmd_class()),
        flags: AVFILTER_FLAG_METADATA_ONLY,
        init: Some(init),
        uninit: Some(uninit),
        priv_size: core::mem::size_of::<SendCmdContext>(),
        flags_internal: 0,
        ..Default::default()
    }
}

// ============================================================ construction

/// Allocate a sendcmd (`video = true`) / asendcmd (`video = false`) filter
/// context with a fresh [`SendCmdContext`] private object.
///
/// This is the canonical constructor: `ff_filter_alloc` sets up the class,
/// input pads, `execute` and threading fields; the private object is then
/// replaced with the plain [`SendCmdContext`] (see the module docs).
#[must_use]
pub fn sendcmd_context(video: bool) -> FilterContextRef {
    let filter = if video {
        ff_vf_sendcmd()
    } else {
        ff_af_asendcmd()
    };
    let ctx = ff_filter_alloc(Some(&filter), None).expect("sendcmd filter alloc");
    ctx.borrow_mut().priv_ = Some(Box::new(SendCmdContext::default()));
    ctx
}

/// `avfilter_init_str(ctx, args)` restricted to this filter's four string
/// options (`commands`/`c`, `filename`/`f`).
///
/// Reuses `ff_filter_opt_parse` for the exact upstream `key=val:key=val`
/// grammar (escaping, positional shorthand against the `AVOption` table),
/// applies the known options to the [`SendCmdContext`], runs the filter's
/// `init` callback, and only then reports unknown options — the same order
/// as `avfilter_init_dict` + `avfilter_init_str` (including its
/// "Filter already initialized" guard).  Generic options (`threads`,
/// `enable`, ...) are not applied (documented limit).
pub fn sendcmd_init_str(ctx: &FilterContextRef, args: &str) -> i32 {
    let priv_class = ctx.borrow().filter.priv_class.clone();
    let mut options: Option<AVDictionary> = None;
    let mut ret = ff_filter_opt_parse(None, priv_class.as_ref(), &mut options, args);
    if ret < 0 {
        return ret;
    }

    // avfilter_init_dict: refuse to re-initialize.
    if ctx.borrow().state_flags & AV_CLASS_STATE_INITIALIZED != 0 {
        av_log(None, AV_LOG_ERROR, "Filter already initialized\n");
        return EINVAL;
    }

    // av_opt_set_dict2: apply known options, keep the unknown ones.
    let mut unknown: Vec<String> = Vec::new();
    if let Some(dict) = options.as_ref() {
        let entries: Vec<(String, Option<String>)> = dict
            .entries()
            .iter()
            .map(|e| (e.key.clone(), e.value.clone()))
            .collect();
        for (key, value) in entries {
            match key.as_str() {
                "commands" | "c" => sendcmd_write(ctx, |s| s.commands_str = value),
                "filename" | "f" => sendcmd_write(ctx, |s| s.commands_filename = value),
                _ => unknown.push(key),
            }
        }
    }

    // filter->init (runs even when unknown options are present, like C).
    let init = ctx.borrow().filter.init.expect("sendcmd init");
    ret = init(ctx);
    if ret < 0 {
        return ret;
    }

    if let Some(key) = unknown.first() {
        av_log(None, AV_LOG_ERROR, &format!("No such option: {key}.\n"));
        return AVERROR_OPTION_NOT_FOUND;
    }

    ctx.borrow_mut().state_flags |= AV_CLASS_STATE_INITIALIZED;
    ret
}

// ====================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(s: &str) -> (i32, Vec<Interval>) {
        let mut intervals = Vec::new();
        let ret = parse_intervals(&mut intervals, Some(s));
        (ret, intervals)
    }

    fn dump_interval(i: &Interval) -> String {
        let mut out = format!(
            "start={} end={} index={} enabled={} nb={}",
            i.start_ts,
            i.end_ts,
            i.index,
            i.enabled,
            i.commands.len()
        );
        for c in &i.commands {
            out.push_str(&format!(
                " [{}:{}:{}:{}:{}]",
                make_command_flags_str(c.flags),
                c.target,
                c.command,
                c.arg,
                c.index
            ));
        }
        out
    }

    #[test]
    fn make_flags_str() {
        for (flags, want) in [
            (0, ""),
            (1, "enter"),
            (2, "leave"),
            (3, "enter+leave"),
            (4, "expr"),
            (5, "enter+expr"),
            (7, "enter+leave+expr"),
            (8, ""),
        ] {
            assert_eq!(make_command_flags_str(flags), want);
        }
    }

    #[test]
    fn skip_comments_drives() {
        for (input, want) in [
            ("", ""),
            ("   ", ""),
            ("# hello", ""),
            ("# hello\n", ""),
            ("# a\n# b\n", ""),
            ("  # a\n  foo", "foo"),
            ("# a\nfoo", "foo"),
            ("# a\n# b\nfoo bar", "foo bar"),
            ("# a", ""),
            ("# a\n# b", ""),
            ("foo # not a comment", "foo # not a comment"),
            ("#\n#\n#\nx", "x"),
        ] {
            let mut cur = Cursor::new(input);
            skip_comments(&mut cur);
            assert_eq!(cur.rest(), want, "skip_comments({input:?})");
        }
    }

    #[test]
    fn parse_command_drives() {
        // plain command: default ENTER flag
        let mut cur = Cursor::new("tgt cmd arg");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), 1);
        assert_eq!(cmd.flags, COMMAND_FLAG_ENTER);
        assert_eq!(cmd.target, "tgt");
        assert_eq!(cmd.command, "cmd");
        assert_eq!(cmd.arg, "arg");
        assert_eq!(cur.rest(), "");

        // flags
        let mut cur = Cursor::new("[enter+leave+expr] tgt cmd arg");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 3, 2, &mut cur), 1);
        assert_eq!(cmd.flags, 7);
        assert_eq!(cmd.index, 3);

        // prefix quirk: "enterX" matches "enter" (strncmp of 5 bytes)
        let mut cur = Cursor::new("[enterX] tgt cmd");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), 1);
        assert_eq!(cmd.flags, COMMAND_FLAG_ENTER);

        // unknown flag
        let mut cur = Cursor::new("[foo] tgt cmd");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), EINVAL);

        // prefix quirk: "enter*leave" is one flag token (strcspn stops at
        // |+]) and the 5-byte strncmp matches "enter" — the '*' is absorbed
        let mut cur = Cursor::new("[enter*leave] tgt cmd");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), 1);
        assert_eq!(cmd.flags, COMMAND_FLAG_ENTER);

        // invalid flags char: the flag token runs to the end of the buffer
        // (no ']' and no +| separator) — "Invalid flags char '\0'"
        let mut cur = Cursor::new("[enter");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), EINVAL);

        // missing terminator
        let mut cur = Cursor::new("[enter+");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), EINVAL);

        // no target
        let mut cur = Cursor::new("  ");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), EINVAL);
        assert_eq!(cmd.flags, 0);
        assert_eq!(cmd.index, 0);

        // no command
        let mut cur = Cursor::new("tgt");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), EINVAL);

        // empty arg is fine
        let mut cur = Cursor::new("tgt cmd");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), 1);
        assert_eq!(cmd.arg, "");

        // quoted target with spaces, escaped delimiter
        let mut cur = Cursor::new("'tar get' cmd a\\,b");
        let mut cmd = Command::default();
        assert_eq!(parse_command(&mut cmd, 0, 0, &mut cur), 1);
        assert_eq!(cmd.target, "tar get");
        assert_eq!(cmd.arg, "a,b");
    }

    #[test]
    fn parse_commands_drives() {
        // ';' terminates the command list (the rest is left to the caller)
        let mut cur = Cursor::new("a b c,d e f;g h i");
        let mut cmds = Vec::new();
        assert_eq!(parse_commands(&mut cmds, 0, &mut cur), 0);
        assert_eq!(cmds.len(), 2);
        assert_eq!(cmds[0].target, "a");
        assert_eq!(cmds[1].target, "d");
        assert_eq!(cur.rest(), ";g h i");

        // missing separator
        let mut cur = Cursor::new("a b c extra;");
        let mut cmds = Vec::new();
        assert_eq!(parse_commands(&mut cmds, 0, &mut cur), EINVAL);

        // trailing comma then end
        let mut cur = Cursor::new("a b c,");
        let mut cmds = Vec::new();
        assert_eq!(parse_commands(&mut cmds, 0, &mut cur), 0);
        assert_eq!(cmds.len(), 1);
    }

    #[test]
    fn parse_interval_drives() {
        // bare start: end_ts = INT64_MAX
        let mut cur = Cursor::new("10 tgt cmd;");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), 0);
        assert_eq!(interval.start_ts, 10_000_000);
        assert_eq!(interval.end_ts, i64::MAX);
        assert_eq!(interval.commands.len(), 1);

        // range with HH:MM:SS
        let mut cur = Cursor::new("00:00:01-00:00:02 tgt cmd");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 1, &mut cur), 0);
        assert_eq!(interval.start_ts, 1_000_000);
        assert_eq!(interval.end_ts, 2_000_000);
        assert_eq!(interval.index, 1);

        // leading '-' is skipped by av_strtok
        let mut cur = Cursor::new("-5 tgt cmd");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), 0);
        assert_eq!(interval.start_ts, 5_000_000);
        assert_eq!(interval.end_ts, i64::MAX);

        // end < start
        let mut cur = Cursor::new("10-5 tgt cmd");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), EINVAL);

        // invalid start
        let mut cur = Cursor::new("abc tgt cmd");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), EINVAL);

        // no interval
        let mut cur = Cursor::new(" tgt cmd");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), EINVAL);

        // empty buffer: early 0
        let mut cur = Cursor::new("");
        let mut interval = Interval::default();
        assert_eq!(parse_interval(&mut interval, 0, &mut cur), 0);
    }

    #[test]
    fn parse_intervals_drives() {
        let (ret, iv) = parse_all("0-10 tgt cmd;10-20 tgt cmd2");
        assert_eq!(ret, 0);
        assert_eq!(iv.len(), 2);
        assert_eq!(dump_interval(&iv[0]), "start=0 end=10000000 index=0 enabled=0 nb=1 [enter:tgt:cmd::0]");
        assert_eq!(dump_interval(&iv[1]), "start=10000000 end=20000000 index=1 enabled=0 nb=1 [enter:tgt:cmd2::0]");

        // comments + whitespace
        let (ret, iv) = parse_all("# c\n0-10 tgt cmd ; # c2\n20-30 tgt cmd2 ;");
        assert_eq!(ret, 0);
        assert_eq!(iv.len(), 2);

        // NULL buf
        let mut v = Vec::new();
        assert_eq!(parse_intervals(&mut v, None), 0);
        assert!(v.is_empty());

        // empty / spaces only
        for s in ["", "   ", "# only a comment", "# c\n"] {
            let (ret, iv) = parse_all(s);
            assert_eq!(ret, 0, "{s:?}");
            assert!(iv.is_empty(), "{s:?}");
        }

        // missing terminator
        let (ret, _) = parse_all("0-10 tgt cmd 10-20 tgt cmd2");
        assert_eq!(ret, EINVAL);

        // embedded NUL truncates (C string semantics)
        let (ret, iv) = parse_all("0-10 tgt cmd;\0garbage");
        assert_eq!(ret, 0);
        assert_eq!(iv.len(), 1);

        // interval without commands is allowed
        let (ret, iv) = parse_all("0-10");
        assert_eq!(ret, 0);
        assert_eq!(iv.len(), 1);
        assert!(iv[0].commands.is_empty());
    }

    #[test]
    fn cmp_intervals_orders() {
        let mk = |start_ts, index| Interval {
            start_ts,
            index,
            ..Default::default()
        };
        assert_eq!(cmp_intervals(&mk(1, 0), &mk(2, 0)), -2);
        assert_eq!(cmp_intervals(&mk(2, 0), &mk(1, 0)), 2);
        assert_eq!(cmp_intervals(&mk(1, 0), &mk(1, 0)), 0);
        assert_eq!(cmp_intervals(&mk(1, 0), &mk(1, 1)), -1);
        assert_eq!(cmp_intervals(&mk(1, 1), &mk(1, 0)), 1);

        let mut v = vec![mk(30, 0), mk(10, 2), mk(10, 1), mk(20, 0)];
        v.sort_by(cmp_intervals_ordering);
        assert_eq!(v.iter().map(|i| (i.start_ts, i.index)).collect::<Vec<_>>(), vec![(10, 1), (10, 2), (20, 0), (30, 0)]);
    }

    #[test]
    fn ts2d_ts2t() {
        assert!(ts2d(AV_NOPTS_VALUE).is_nan());
        assert_eq!(ts2d(42), 42.0);
        assert!(ts2t(AV_NOPTS_VALUE, AV_TIME_BASE_Q).is_nan());
        assert_eq!(ts2t(1_000_000, AV_TIME_BASE_Q), 1.0);
        assert_eq!(ts2t(1, AVRational::new(1, 25)), 0.04);
    }

    #[test]
    fn init_drives() {
        // commands option
        let ctx = sendcmd_context(true);
        assert_eq!(sendcmd_init_str(&ctx, "commands=0-10 tgt cmd"), 0);
        let s = sendcmd_read(&ctx, |s| s.intervals.clone());
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].start_ts, 0);
        assert_eq!(s[0].end_ts, 10_000_000);

        // short option name
        let ctx = sendcmd_context(true);
        assert_eq!(sendcmd_init_str(&ctx, "c=0-10 tgt cmd"), 0);

        // positional shorthand
        let ctx = sendcmd_context(true);
        assert_eq!(sendcmd_init_str(&ctx, "0-10 tgt cmd"), 0);

        // neither / both
        let ctx = sendcmd_context(true);
        assert_eq!(init(&ctx), EINVAL);
        let ctx = sendcmd_context(true);
        assert_eq!(
            sendcmd_init_str(&ctx, "commands=0-10 a b:filename=/nonexistent"),
            EINVAL
        );

        // no commands
        let ctx = sendcmd_context(true);
        assert_eq!(sendcmd_init_str(&ctx, "commands="), EINVAL);

        // unknown option (init runs first, then the option is reported)
        let ctx = sendcmd_context(true);
        assert_eq!(
            sendcmd_init_str(&ctx, "commands=0-10 a b:bogus=1"),
            AVERROR_OPTION_NOT_FOUND
        );

        // sort by start_ts then index
        let ctx = sendcmd_context(true);
        assert_eq!(
            sendcmd_init_str(&ctx, "20-30 a b;10-20 c d;10-15 e f"),
            0
        );
        let s = sendcmd_read(&ctx, |s| s.intervals.clone());
        assert_eq!(
            s.iter().map(|i| (i.start_ts, i.end_ts, i.index)).collect::<Vec<_>>(),
            vec![(10_000_000, 20_000_000, 1), (10_000_000, 15_000_000, 2), (20_000_000, 30_000_000, 0)]
        );

        // audio variant
        let ctx = sendcmd_context(false);
        assert_eq!(sendcmd_init_str(&ctx, "commands=0-10 a b"), 0);
    }

    #[test]
    fn metadata() {
        let vf = ff_vf_sendcmd();
        assert_eq!(vf.name, "sendcmd");
        assert_eq!(vf.description, Some("Send commands to filters."));
        assert_eq!(vf.flags, AVFILTER_FLAG_METADATA_ONLY);
        assert_eq!(vf.flags_internal, FF_FILTER_FLAG_DYNAMIC_FRAME_PARAMS);
        assert_eq!(vf.inputs.len(), 1);
        assert_eq!(vf.outputs.len(), 1);
        assert_eq!(vf.inputs[0].name.as_deref(), Some("default"));
        assert_eq!(vf.inputs[0].type_, AVMEDIA_TYPE_VIDEO);
        assert_eq!(vf.outputs[0].type_, AVMEDIA_TYPE_VIDEO);
        assert!(vf.inputs[0].filter_frame.is_some());
        assert_eq!(vf.priv_size, core::mem::size_of::<SendCmdContext>());

        let af = ff_af_asendcmd();
        assert_eq!(af.name, "asendcmd");
        assert_eq!(af.flags_internal, 0);
        assert_eq!(af.inputs[0].type_, AVMEDIA_TYPE_AUDIO);
        assert_eq!(af.outputs[0].type_, AVMEDIA_TYPE_AUDIO);

        let class = sendcmd_class();
        assert_eq!(class.class_name, "(a)sendcmd");
        assert_eq!(class.option.len(), 4);
        assert_eq!(class.option[0].name, "commands");
        assert_eq!(class.option[1].name, "c");
        assert_eq!(class.option[2].name, "filename");
        assert_eq!(class.option[3].name, "f");
        assert_eq!(class.category, 7);
    }
}
