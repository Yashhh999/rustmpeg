//! SBaGen (SBG) script demuxer - port of `libavformat/sbgdec.c`
//! (FFmpeg release/9.1).
//!
//! SBG files are binaural-beat scripts. The demuxer parses the script,
//! expands the scheduled tone-sets into events, converts the events and their
//! transitions into a list of sine/noise intervals and stores that list in
//! the codecpar extradata (the `ffwavesynth` decoder consumes it). Packets
//! are 12-byte little-endian pairs `{ int64_t ts; uint32_t duration; }`; the
//! actual samples are synthesised by `libavcodec/ffwavesynth.c`, not here.
//!
//! Traps carried over from C:
//! - `str_to_time()` requires `hh:mm` (or `hh:mm:ss[.frac]`); the seconds
//!   part is parsed with `strtod` after a second `':'`;
//! - the `is_space()` used by the lexer is only `' '`, `'\t'`, `'\r'` - a
//!   newline is significant and ends lines/words;
//! - `parse_script()` first parses an option section (lines starting with
//!   `'-'`, blank lines and `#` comments); once a line is neither an option
//!   nor a line end, definitions (`name: ...` / `name: { ... }`) and time
//!   sequences are parsed until the end of the script;
//! - `parse_timestamp()` uses `AV_TIME_BASE` microseconds and the event loop
//!   adds a whole `DAY_TS` (24 hours) whenever timestamps go backwards;
//! - mixed absolute/relative timestamps (neither all `NOW` nor an explicit
//!   `-S`/`-T`) use the current local time as `NOW`. The port uses the UTC
//!   time-of-day (std has no `localtime_r`); deterministic tests pass `-S` or
//!   `-T`;
//! - `expand_tseq()` detects recursion with a post-incremented `lock`; the
//!   `lock` is only decremented on the success path;
//! - `generate_intervals()` treats the event sequence as cyclic with a
//!   24-hour period and generates a pseudo-event `ev0` before the first one;
//!   updates to `ev2->ts_int` in the second loop are observed by the next
//!   iteration (the loops are not independent);
//! - sine intervals carry 44 bytes of extradata, noise intervals 32, after a
//!   leading 32-bit interval count;
//! - `sbg_read_packet()` does not advance `cur_dts` itself in C; the generic
//!   libavformat packet path does (`av_add_stable`). The port advances the
//!   demuxer's own `cur_dts` by the packet duration;
//! - the `AV_PKT_FLAG_KEY` flag is set by the generic demux path
//!   (`ff_is_intra_only()`), not by `sbg_read_packet`; the port sets it so
//!   packets match ffprobe.
//!
//! Documented limits:
//! - `AVOption` tables are not modelled by this crate; the options live as
//!   public fields ([`SbgDemuxer::sample_rate`], [`SbgDemuxer::frame_size`],
//!   [`SbgDemuxer::max_file_size`]) with the upstream defaults;
//! - log messages are not emitted (there is no log callback in this crate);
//! - `STREAM` probe_packets = 0 and `FF_INFMT_FLAG_INIT_CLEANUP` are
//!   registry flags, not fields of the local `AVStream`.
//! - unsupported script features (`-i`, `-p`, `waveNN:` definitions, `mix`
//!   channels) return the same errors as C (`AVERROR_PATCHWELCOME`).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_FFWAVESYNTH, AVMEDIA_TYPE_AUDIO};
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AV_TIME_BASE_Q, AVFormatContext, InputFormat};
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_PATCHWELCOME, averror, mktag};
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVPacket, av_rescale, av_rescale_q,
    av_sat_add64, av_sat_sub64,
};

use crate::text::set_pts_info;

/// `SBG_SCALE`.
const SBG_SCALE: f64 = 65536.0;
/// `DAY` (seconds).
const DAY: i64 = 24 * 60 * 60;
/// `DAY_TS` (microseconds).
const DAY_TS: i64 = DAY * AV_TIME_BASE;
/// `SBG_MAX_CHANNELS`.
const SBG_MAX_CHANNELS: usize = 16;
/// `AV_TIME_BASE`.
const AV_TIME_BASE: i64 = 1_000_000;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(ENOMEM)`.
const AVERROR_ENOMEM: i32 = averror(12);
/// `AVERROR(EFBIG)`.
const AVERROR_EFBIG: i32 = averror(27);
/// `AVERROR(EDOM)`.
const AVERROR_EDOM: i32 = averror(33);
/// `AVERROR(ERANGE)`.
const AVERROR_ERANGE: i32 = averror(34);

/// `WS_SINE = MKTAG('S','I','N','E')`.
const WS_SINE: i32 = mktag(b'S', b'I', b'N', b'E');
/// `WS_NOISE = MKTAG('N','O','I','S')`.
const WS_NOISE: i32 = mktag(b'N', b'O', b'I', b'S');

/// `enum sbg_fade_type`.
const SBG_FADE_SILENCE: i8 = 0;
const SBG_FADE_SAME: i8 = 1;
const SBG_FADE_ADAPT: i8 = 3;

// ---------------------------------------------------------------------------
// C runtime helpers (strtol / strtod)
// ---------------------------------------------------------------------------

/// C `isspace` (used by `strtol`/`strtod`).
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

/// C `strtol(s + from, &end, 10)` on a platform with 32-bit `long` (the
/// Windows oracle): returns `(value, end_index)`. No conversion leaves
/// `end_index == from`.
fn c_strtol10(s: &[u8], from: usize) -> (i32, usize) {
    let len = s.len();
    let mut i = from;
    while i < len && c_isspace(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < len && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut mag: u64 = 0;
    while i < len && s[i].is_ascii_digit() {
        let d = u64::from(s[i] - b'0');
        mag = mag.saturating_mul(10).saturating_add(d);
        i += 1;
    }
    if i == digits_start {
        return (0, from);
    }
    let value = if neg {
        if mag >= 2148_483_648 {
            i32::MIN
        } else {
            #[allow(clippy::cast_possible_wrap)] // checked above
            let v = mag as i32;
            -v
        }
    } else if mag > 2147_483_647 {
        i32::MAX
    } else {
        #[allow(clippy::cast_possible_truncation)] // checked above
        let v = mag as i32;
        v
    };
    (value, i)
}

fn starts_with_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len()
        && haystack[..needle.len()]
            .iter()
            .zip(needle)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

fn hex_digit(c: u8) -> Option<u32> {
    match c {
        b'0'..=b'9' => Some(u32::from(c - b'0')),
        b'a'..=b'f' => Some(u32::from(c - b'a' + 10)),
        b'A'..=b'F' => Some(u32::from(c - b'A' + 10)),
        _ => None,
    }
}

/// C `strtod(s + from, &end)` (decimal, `inf`/`infinity`/`nan`, hex floats).
/// Returns `(value, end_index)`; `end_index == from` when no conversion
/// happened.
fn c_strtod(s: &[u8], from: usize) -> (f64, usize) {
    let len = s.len();
    let mut i = from;
    while i < len && c_isspace(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < len && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }

    // inf / infinity
    if starts_with_ci(&s[i..], b"inf") {
        let mut j = i + 3;
        if starts_with_ci(&s[j..], b"inity") {
            j += 5;
        }
        let v = if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        return (v, j);
    }
    // nan / nan(n-char-sequence)
    if starts_with_ci(&s[i..], b"nan") {
        let mut j = i + 3;
        if s.get(j) == Some(&b'(') {
            let mut k = j + 1;
            while k < len && (s[k].is_ascii_alphanumeric() || s[k] == b'_') {
                k += 1;
            }
            if s.get(k) == Some(&b')') {
                j = k + 1;
            }
        }
        return (f64::NAN, j);
    }

    // Hexadecimal float
    if s.get(i) == Some(&b'0') && matches!(s.get(i + 1), Some(b'x' | b'X')) {
        let mut j = i + 2;
        let mut mant = 0.0f64;
        let mut exp2: i32 = 0;
        let mut any = false;
        while j < len {
            if let Some(d) = hex_digit(s[j]) {
                mant = mant * 16.0 + f64::from(d);
                any = true;
                j += 1;
            } else {
                break;
            }
        }
        if s.get(j) == Some(&b'.') {
            j += 1;
            while j < len {
                if let Some(d) = hex_digit(s[j]) {
                    mant = mant * 16.0 + f64::from(d);
                    exp2 = exp2.saturating_sub(4);
                    any = true;
                    j += 1;
                } else {
                    break;
                }
            }
        }
        if any {
            if matches!(s.get(j), Some(b'p' | b'P')) {
                let mut k = j + 1;
                if matches!(s.get(k), Some(b'+' | b'-')) {
                    k += 1;
                }
                let dstart = k;
                while k < len && s[k].is_ascii_digit() {
                    k += 1;
                }
                if k > dstart {
                    let text = core::str::from_utf8(&s[j + 1..k]).unwrap_or("0");
                    exp2 = exp2.saturating_add(text.parse::<i32>().unwrap_or(0));
                    j = k;
                }
            }
            let mut v = mant * 2f64.powi(exp2);
            if neg {
                v = -v;
            }
            return (v, j);
        }
        // No hex digits: strtod falls back to parsing the leading "0".
    }

    let int_start = i;
    while i < len && s[i].is_ascii_digit() {
        i += 1;
    }
    let int_end = i;
    let mut dot = false;
    let mut frac_start = i;
    let mut frac_end = i;
    if s.get(i) == Some(&b'.') {
        dot = true;
        i += 1;
        frac_start = i;
        while i < len && s[i].is_ascii_digit() {
            i += 1;
        }
        frac_end = i;
    }
    if int_end == int_start && frac_end == frac_start {
        return (0.0, from);
    }
    let mut end = i;
    if matches!(s.get(i), Some(b'e' | b'E')) {
        let mut k = i + 1;
        if matches!(s.get(k), Some(b'+' | b'-')) {
            k += 1;
        }
        if s.get(k).is_some_and(u8::is_ascii_digit) {
            while k < len && s[k].is_ascii_digit() {
                k += 1;
            }
            end = k;
        }
    }

    let mut t = String::new();
    if neg {
        t.push('-');
    }
    if int_end == int_start {
        t.push('0');
    } else {
        t.push_str(core::str::from_utf8(&s[int_start..int_end]).unwrap_or("0"));
    }
    if dot {
        t.push('.');
        if frac_end == frac_start {
            t.push('0');
        } else {
            t.push_str(core::str::from_utf8(&s[frac_start..frac_end]).unwrap_or("0"));
        }
    }
    if end > i {
        t.push_str(core::str::from_utf8(&s[i..end]).unwrap_or(""));
    }
    let v = match t.parse::<f64>() {
        Ok(v) => v,
        Err(_) => {
            // Rust's parser rejects a few C-valid spellings/overflows; the
            // normalized input above always has digits, so only overflow
            // can get here in practice.
            if t.starts_with('-') {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        }
    };
    (v, end)
}

/// `str_to_time()`: returns `(bytes consumed, timestamp in microseconds)`.
/// `0` consumed means no match.
#[allow(clippy::cast_possible_truncation)]
fn str_to_time(s: &[u8], from: usize) -> (usize, i64) {
    let at = |i: usize| s.get(i).copied().unwrap_or(0);
    if !at(from).is_ascii_digit() {
        return (0, 0);
    }
    let (hours, end) = c_strtol10(s, from);
    if end == from || at(end) != b':' || !at(end + 1).is_ascii_digit() {
        return (0, 0);
    }
    let cur = end + 1;
    let (minutes, end) = c_strtol10(s, cur);
    if end == cur {
        return (0, 0);
    }
    let mut cur = end;
    let mut ts: i64 = 0;
    if at(end) == b':' {
        let (seconds, end2) = c_strtod(s, cur + 1);
        if end2 > cur + 1 {
            cur = end2;
        }
        let clipped = av_clipd(
            seconds * AV_TIME_BASE as f64,
            i64::MIN as f64 / 2.0,
            i64::MAX as f64 / 2.0,
        );
        ts = clipped as i64;
    }
    let secs = i64::from(hours)
        .wrapping_mul(3600)
        .wrapping_add(i64::from(minutes).wrapping_mul(60));
    let rtime = av_sat_add64(secs.wrapping_mul(AV_TIME_BASE), ts);
    (cur - from, rtime)
}

/// `av_clipd`: NaN passes through (the C comparisons are false).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// ---------------------------------------------------------------------------
// Script data model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct Fade {
    in_: i8,
    out: i8,
    slide: i8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SynthType {
    #[default]
    None,
    Sine,
    Noise,
    Bell,
    Mix,
    Spin,
}

/// `struct sbg_script_synth`.
#[derive(Debug, Clone, Copy, Default)]
struct Synth {
    carrier: i32,
    beat: i32,
    vol: i32,
    type_: SynthType,
    ref_l: i32,
    ref_r: i32,
}

/// `struct sbg_timestamp`.
#[derive(Debug, Clone, Copy, Default)]
struct Timestamp {
    t: i64,
    type_: u8,
}

/// `struct sbg_script_definition`.
#[derive(Debug, Clone, Copy)]
struct Definition<'a> {
    name: &'a [u8],
    elements: usize,
    nb_elements: usize,
    type_: u8,
}

/// `struct sbg_script_tseq`.
#[derive(Debug, Clone, Copy)]
struct TSeq<'a> {
    ts: Timestamp,
    name: &'a [u8],
    lock: i32,
    fade: Fade,
}

/// `struct sbg_script_event`.
#[derive(Debug, Clone, Copy, Default)]
struct Event {
    ts: i64,
    ts_int: i64,
    ts_trans: i64,
    ts_next: i64,
    elements: usize,
    nb_elements: usize,
    fade: Fade,
}

/// `struct ws_interval`.
#[derive(Debug, Clone, Copy, Default)]
struct Interval {
    ts1: i64,
    ts2: i64,
    type_: i32,
    channels: u32,
    f1: i32,
    f2: i32,
    a1: i32,
    a2: i32,
    phi: u32,
}

/// `struct sbg_script`.
#[derive(Debug)]
struct Script<'a> {
    def: Vec<Definition<'a>>,
    synth: Vec<Synth>,
    tseq: Vec<TSeq<'a>>,
    block_tseq: Vec<TSeq<'a>>,
    events: Vec<Event>,
    start_ts: i64,
    end_ts: i64,
    opt_fade_time: i64,
    opt_duration: i64,
    opt_mix: Option<&'a [u8]>,
    sample_rate: i32,
    opt_start_at_first: bool,
    opt_end_at_last: bool,
}

impl<'a> Script<'a> {
    fn new() -> Self {
        Self {
            def: Vec::new(),
            synth: Vec::new(),
            tseq: Vec::new(),
            block_tseq: Vec::new(),
            events: Vec::new(),
            start_ts: AV_NOPTS_VALUE,
            end_ts: 0,
            opt_fade_time: 60 * AV_TIME_BASE,
            opt_duration: 0,
            opt_mix: None,
            sample_rate: 44100,
            opt_start_at_first: false,
            opt_end_at_last: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Lexer / parser
// ---------------------------------------------------------------------------

struct Parser<'a> {
    script: &'a [u8],
    cursor: usize,
    line_no: i32,
    scs: Script<'a>,
    current_time: Timestamp,
}

impl<'a> Parser<'a> {
    fn new(script: &'a [u8]) -> Self {
        Self {
            script,
            cursor: 0,
            line_no: 1,
            scs: Script::new(),
            current_time: Timestamp::default(),
        }
    }

    fn end(&self) -> usize {
        self.script.len()
    }

    /// `is_space()` in sbgdec.c: space, tab, CR only.
    fn is_space(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\r')
    }

    /// `lex_space()`: returns true if at least one byte was consumed.
    fn lex_space(&mut self) -> bool {
        let start = self.cursor;
        while self.cursor < self.end() && Self::is_space(self.script[self.cursor]) {
            self.cursor += 1;
        }
        self.cursor > start
    }

    /// `lex_char()`.
    fn lex_char(&mut self, c: u8) -> bool {
        if self.cursor < self.end() && self.script[self.cursor] == c {
            self.cursor += 1;
            true
        } else {
            false
        }
    }

    /// `lex_double()`.
    fn lex_double(&mut self) -> Option<f64> {
        if self.cursor == self.end() {
            return None;
        }
        let c = self.script[self.cursor];
        if Self::is_space(c) || c == b'\n' {
            return None;
        }
        let (d, end) = c_strtod(self.script, self.cursor);
        if end > self.cursor {
            self.cursor = end;
            Some(d)
        } else {
            None
        }
    }

    /// `lex_fixed()`.
    fn lex_fixed(&mut self, t: &[u8]) -> bool {
        if self.end() - self.cursor < t.len() {
            return false;
        }
        if &self.script[self.cursor..self.cursor + t.len()] != t {
            return false;
        }
        self.cursor += t.len();
        true
    }

    /// `lex_line_end()`.
    fn lex_line_end(&mut self) -> bool {
        if self.cursor < self.end() && self.script[self.cursor] == b'#' {
            self.cursor += 1;
            while self.cursor < self.end() && self.script[self.cursor] != b'\n' {
                self.cursor += 1;
            }
        }
        if self.cursor == self.end() {
            return true;
        }
        if self.script[self.cursor] != b'\n' {
            return false;
        }
        self.cursor += 1;
        self.line_no += 1;
        self.lex_space();
        true
    }

    /// `lex_wsword()`: returns the `(start, end)` range of the word.
    fn lex_wsword(&mut self) -> Option<(usize, usize)> {
        let s = self.cursor;
        if s == self.end() || self.script[s] == b'\n' {
            return None;
        }
        let mut c = s;
        while c < self.end() && self.script[c] != b'\n' && !Self::is_space(self.script[c]) {
            c += 1;
        }
        self.cursor = c;
        self.lex_space();
        Some((s, c))
    }

    /// `lex_name()`: `[A-Za-z0-9_-]+`.
    fn lex_name(&mut self) -> Option<(usize, usize)> {
        let s = self.cursor;
        let mut c = s;
        while c < self.end() {
            let b = self.script[c];
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                c += 1;
            } else {
                break;
            }
        }
        if c == s {
            return None;
        }
        self.cursor = c;
        Some((s, c))
    }

    /// `lex_time()`.
    fn lex_time(&mut self) -> Option<i64> {
        let (r, t) = str_to_time(self.script, self.cursor);
        self.cursor += r;
        if r > 0 { Some(t) } else { None }
    }

    fn parse_optarg(&mut self) -> Result<(usize, usize), i32> {
        self.lex_wsword().ok_or(AVERROR_INVALIDDATA)
    }

    /// `parse_options()`: returns 1 when an option line was parsed, 0 when
    /// the current line is not an option line.
    fn parse_options(&mut self) -> Result<i32, i32> {
        if self.cursor == self.end() || self.script[self.cursor] != b'-' {
            return Ok(0);
        }
        let mut mode: u8 = 0;
        while self.lex_char(b'-') {
            let Some((ostr_s, ostr_e)) = self.lex_wsword() else {
                break;
            };
            for &opt in &self.script[ostr_s..ostr_e] {
                match opt {
                    b'S' => self.scs.opt_start_at_first = true,
                    b'E' => self.scs.opt_end_at_last = true,
                    b'i' => mode = b'i',
                    b'p' => mode = b'p',
                    b'F' => {
                        let (s, e) = self.parse_optarg()?;
                        let (v, tptr) = c_strtod(self.script, s);
                        if tptr != e {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.scs.opt_fade_time = (v * AV_TIME_BASE as f64 / 1000.0) as i64;
                    }
                    b'L' => {
                        let (s, e) = self.parse_optarg()?;
                        let (r, t) = str_to_time(self.script, s);
                        if e != s + r || t < 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.scs.opt_duration = t;
                    }
                    b'T' => {
                        let (s, e) = self.parse_optarg()?;
                        let (r, t) = str_to_time(self.script, s);
                        if e != s + r {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        self.scs.start_ts = t;
                    }
                    b'm' => {
                        let (s, e) = self.parse_optarg()?;
                        self.scs.opt_mix = Some(&self.script[s..e]);
                    }
                    b'q' => {
                        let (s, e) = self.parse_optarg()?;
                        let (v, tptr) = c_strtod(self.script, s);
                        if tptr != e {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if v != 1.0 {
                            return Err(AVERROR_PATCHWELCOME);
                        }
                    }
                    b'r' => {
                        let (s, e) = self.parse_optarg()?;
                        let (r, tptr) = c_strtol10(self.script, s);
                        if tptr != e {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        if r < 40 {
                            return Err(AVERROR_PATCHWELCOME);
                        }
                        self.scs.sample_rate = r;
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
            }
        }
        match mode {
            b'i' | b'p' => Err(AVERROR_PATCHWELCOME),
            0 => {
                if !self.lex_line_end() {
                    return Err(AVERROR_INVALIDDATA);
                }
                Ok(1)
            }
            _ => Err(AVERROR_BUG),
        }
    }

    /// `parse_timestamp()`: returns `Some((timestamp, relative part))`,
    /// `None` when no timestamp starts here.
    fn parse_timestamp(&mut self) -> Result<Option<(Timestamp, i64)>, i32> {
        let mut abs: i64 = 0;
        let mut rel: i64 = 0;
        let mut type_: u8 = 0;
        let mut r: i32;
        if self.lex_fixed(b"NOW") {
            type_ = b'N';
            r = 1;
        } else if let Some(t) = self.lex_time() {
            abs = t;
            type_ = b'T';
            r = 1;
        } else {
            r = 0;
        }
        while self.lex_char(b'+') {
            let Some(dt) = self.lex_time() else {
                return Err(AVERROR_INVALIDDATA);
            };
            if av_sat_add64(rel, dt) != rel.wrapping_add(dt) {
                return Err(AVERROR_INVALIDDATA);
            }
            rel = rel.wrapping_add(dt);
            r = 1;
        }
        if r != 0 {
            if !self.lex_space() {
                return Err(AVERROR_INVALIDDATA);
            }
            Ok(Some((Timestamp { t: abs, type_ }, rel)))
        } else {
            Ok(None)
        }
    }

    /// `parse_fade()`: returns 0 when no fade prefix is present, 1 when one
    /// was parsed, or a negative error.
    fn parse_fade(&mut self, fr: &mut Fade) -> i32 {
        let mut f = Fade::default();
        if self.lex_char(b'<') {
            f.in_ = SBG_FADE_SILENCE;
        } else if self.lex_char(b'-') {
            f.in_ = SBG_FADE_SAME;
        } else if self.lex_char(b'=') {
            f.in_ = SBG_FADE_ADAPT;
        } else {
            return 0;
        }
        if self.lex_char(b'>') {
            f.out = SBG_FADE_SILENCE;
        } else if self.lex_char(b'-') {
            f.out = SBG_FADE_SAME;
        } else if self.lex_char(b'=') {
            f.out = SBG_FADE_ADAPT;
        } else {
            return AVERROR_INVALIDDATA;
        }
        *fr = f;
        1
    }

    /// `parse_time_sequence()`.
    fn parse_time_sequence(&mut self, inblock: bool) -> Result<i32, i32> {
        let Some((mut ts, rel_ts)) = self.parse_timestamp()? else {
            return Ok(0);
        };
        if ts.type_ != 0 {
            if inblock {
                return Err(AVERROR_INVALIDDATA);
            }
            self.current_time.type_ = ts.type_;
            self.current_time.t = ts.t;
        } else if !inblock && self.current_time.type_ == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ts.type_ = self.current_time.type_;
        if av_sat_add64(self.current_time.t, rel_ts) != self.current_time.t.wrapping_add(rel_ts) {
            return Err(AVERROR_INVALIDDATA);
        }
        ts.t = if inblock {
            rel_ts
        } else {
            self.current_time.t.wrapping_add(rel_ts)
        };

        let mut fade = Fade {
            in_: SBG_FADE_SAME,
            out: SBG_FADE_SAME,
            slide: 0,
        };
        let r = self.parse_fade(&mut fade);
        if r < 0 {
            return Err(r);
        }
        self.lex_space();
        let Some((name_s, name_e)) = self.lex_name() else {
            return Err(AVERROR_INVALIDDATA);
        };
        self.lex_space();
        if self.lex_fixed(b"->") {
            fade.slide = SBG_FADE_ADAPT;
            self.lex_space();
        }
        if !self.lex_line_end() {
            return Err(AVERROR_INVALIDDATA);
        }
        let tseq = TSeq {
            ts,
            name: &self.script[name_s..name_e],
            lock: 0,
            fade,
        };
        if inblock {
            self.scs.block_tseq.push(tseq);
        } else {
            self.scs.tseq.push(tseq);
        }
        Ok(1)
    }

    /// `parse_synth_channel()`: appends one synth (and pops it on failure).
    fn parse_synth_channel(&mut self) -> Result<i32, i32> {
        self.scs.synth.push(Synth::default());
        let idx = self.scs.synth.len() - 1;
        let mut r = i32::from(self.lex_char(b'-'));
        if r == 0 {
            r = self.parse_synth_channel_pink(idx);
        }
        if r == 0 {
            r = self.parse_synth_channel_bell(idx);
        }
        if r == 0 {
            r = self.parse_synth_channel_mix(idx);
        }
        if r == 0 {
            r = self.parse_synth_channel_spin(idx);
        }
        if r == 0 {
            r = self.parse_synth_channel_sine(idx);
        }
        if r <= 0 {
            self.scs.synth.pop();
        }
        if r < 0 { Err(r) } else { Ok(r) }
    }

    fn parse_synth_channel_sine(&mut self, idx: usize) -> i32 {
        let Some(carrierf) = self.lex_double() else {
            return 0;
        };
        let beatf = self.lex_double().unwrap_or(0.0);
        let vol = match self.parse_volume_forward() {
            Ok(v) => v,
            Err(e) => return e,
        };
        let Some(carrier) = scale_double(carrierf, 1.0) else {
            return AVERROR_EDOM;
        };
        let Some(beat) = scale_double(beatf, 1.0) else {
            return AVERROR_EDOM;
        };
        let synth = &mut self.scs.synth[idx];
        synth.type_ = SynthType::Sine;
        synth.carrier = carrier;
        synth.beat = beat;
        synth.vol = vol;
        1
    }

    fn parse_synth_channel_pink(&mut self, idx: usize) -> i32 {
        if !self.lex_fixed(b"pink") {
            return 0;
        }
        let vol = match self.parse_volume_forward() {
            Ok(v) => v,
            Err(e) => return e,
        };
        let synth = &mut self.scs.synth[idx];
        synth.type_ = SynthType::Noise;
        synth.vol = vol;
        1
    }

    fn parse_synth_channel_bell(&mut self, idx: usize) -> i32 {
        if !self.lex_fixed(b"bell") {
            return 0;
        }
        let Some(carrierf) = self.lex_double() else {
            return AVERROR_INVALIDDATA;
        };
        let vol = match self.parse_volume_forward() {
            Ok(v) => v,
            Err(e) => return e,
        };
        let Some(carrier) = scale_double(carrierf, 1.0) else {
            return AVERROR_EDOM;
        };
        let synth = &mut self.scs.synth[idx];
        synth.type_ = SynthType::Bell;
        synth.carrier = carrier;
        synth.vol = vol;
        1
    }

    fn parse_synth_channel_mix(&mut self, idx: usize) -> i32 {
        if !self.lex_fixed(b"mix") {
            return 0;
        }
        let vol = match self.parse_volume_forward() {
            Ok(v) => v,
            Err(e) => return e,
        };
        let synth = &mut self.scs.synth[idx];
        synth.type_ = SynthType::Mix;
        synth.vol = vol;
        1
    }

    fn parse_synth_channel_spin(&mut self, idx: usize) -> i32 {
        if !self.lex_fixed(b"spin:") {
            return 0;
        }
        let Some(carrierf) = self.lex_double() else {
            return AVERROR_INVALIDDATA;
        };
        let Some(beatf) = self.lex_double() else {
            return AVERROR_INVALIDDATA;
        };
        let vol = match self.parse_volume_forward() {
            Ok(v) => v,
            Err(e) => return e,
        };
        let Some(carrier) = scale_double(carrierf, 1.0) else {
            return AVERROR_EDOM;
        };
        let Some(beat) = scale_double(beatf, 1.0) else {
            return AVERROR_EDOM;
        };
        let synth = &mut self.scs.synth[idx];
        synth.type_ = SynthType::Spin;
        synth.carrier = carrier;
        synth.beat = beat;
        synth.vol = vol;
        1
    }

    /// `parse_volume()` with the `FORWARD_ERROR` macro: a missing `/` or an
    /// unparsable value returns `AVERROR_INVALIDDATA`, scale failures map to
    /// `AVERROR(ERANGE)`.
    fn parse_volume_forward(&mut self) -> Result<i32, i32> {
        if !self.lex_char(b'/') {
            return Err(AVERROR_INVALIDDATA);
        }
        let Some(v) = self.lex_double() else {
            return Err(AVERROR_INVALIDDATA);
        };
        scale_double(v, 0.01).ok_or(AVERROR_ERANGE)
    }

    /// `parse_synth_def()`.
    fn parse_synth_def(&mut self, def: &mut Definition<'a>) -> Result<(), i32> {
        let synth_start = self.scs.synth.len();
        loop {
            let r = self.parse_synth_channel()?;
            if r == 0 || !self.lex_space() {
                break;
            }
        }
        self.lex_space();
        if synth_start == self.scs.synth.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.scs.synth.len() - synth_start > SBG_MAX_CHANNELS {
            return Err(AVERROR_INVALIDDATA);
        }
        if !self.lex_line_end() {
            return Err(AVERROR_INVALIDDATA);
        }
        def.type_ = b'S';
        def.elements = synth_start;
        def.nb_elements = self.scs.synth.len() - synth_start;
        Ok(())
    }

    /// `parse_block_def()`.
    fn parse_block_def(&mut self, def: &mut Definition<'a>) -> Result<(), i32> {
        self.lex_space();
        if !self.lex_line_end() {
            return Err(AVERROR_INVALIDDATA);
        }
        let tseq_start = self.scs.block_tseq.len();
        loop {
            let r = self.parse_time_sequence(true)?;
            if r == 0 {
                break;
            }
        }
        if !self.lex_char(b'}') {
            return Err(AVERROR_INVALIDDATA);
        }
        self.lex_space();
        if !self.lex_line_end() {
            return Err(AVERROR_INVALIDDATA);
        }
        def.type_ = b'B';
        def.elements = tseq_start;
        def.nb_elements = self.scs.block_tseq.len() - tseq_start;
        if def.nb_elements == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `parse_named_def()`: returns 1 when a definition was parsed, 0 when
    /// the line is not a definition.
    fn parse_named_def(&mut self) -> Result<i32, i32> {
        let cursor_save = self.cursor;
        let Some((name_s, name_e)) = self.lex_name() else {
            self.cursor = cursor_save;
            return Ok(0);
        };
        if !self.lex_char(b':') || !self.lex_space() {
            self.cursor = cursor_save;
            return Ok(0);
        }
        let name = &self.script[name_s..name_e];
        if name.len() == 6
            && &name[..4] == b"wave"
            && name[4].is_ascii_digit()
            && name[5].is_ascii_digit()
        {
            // parse_wave_def(): waveform definitions not yet implemented.
            return Err(AVERROR_PATCHWELCOME);
        }
        let mut def = Definition {
            name,
            elements: 0,
            nb_elements: 0,
            type_: 0,
        };
        if self.lex_char(b'{') {
            self.parse_block_def(&mut def)?;
        } else {
            self.parse_synth_def(&mut def)?;
        }
        self.scs.def.push(def);
        Ok(1)
    }
}

/// `scale_double()`: multiply `d * m * SBG_SCALE`, reject NaN or values
/// outside the signed int range (`INT_MIN` inclusive, `INT_MAX` exclusive).
fn scale_double(d: f64, m: f64) -> Option<i32> {
    let m = m * d * SBG_SCALE;
    if m.is_nan() || m < f64::from(i32::MIN) || m >= f64::from(i32::MAX) {
        return None;
    }
    // In range, so the truncating conversion matches the C assignment.
    #[allow(clippy::cast_possible_truncation)]
    let r = m as i32;
    Some(r)
}

/// `parse_script()`.
fn parse_script(script: &[u8]) -> Result<Script<'_>, i32> {
    let mut p = Parser::new(script);

    p.lex_space();
    while p.cursor < p.end() {
        let r = p.parse_options()?;
        if r == 0 && !p.lex_line_end() {
            break;
        }
    }
    while p.cursor < p.end() {
        let mut r = p.parse_named_def()?;
        if r == 0 {
            r = p.parse_time_sequence(false)?;
        }
        if r == 0 {
            if !p.lex_line_end() {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }
    Ok(p.scs)
}

/// `sbg_read_probe()`: `33` when the script parses and defines at least one
/// tone-set and one time sequence, else `0`.
#[must_use]
pub fn sbg_probe(data: &[u8]) -> i32 {
    match parse_script(data) {
        Ok(script) => {
            if script.def.is_empty() || script.tseq.is_empty() {
                0
            } else {
                100 / 3
            }
        }
        Err(_) => 0,
    }
}

// ---------------------------------------------------------------------------
// Script expansion
// ---------------------------------------------------------------------------

/// `expand_timestamps()`.
fn expand_timestamps(s: &mut Script<'_>) -> Result<(), i32> {
    let nb_tseq = s.tseq.len();
    let nb_rel = s.tseq.iter().filter(|t| t.ts.type_ == b'N').count() as i32;
    let mut now: i64;
    if nb_rel == nb_tseq as i32 {
        // All ts are relative to NOW: consider NOW = 0.
        now = 0;
    } else if (nb_rel == 0 && s.start_ts != AV_NOPTS_VALUE) || s.opt_start_at_first {
        // All ts are absolute and start time is specified.
        if s.start_ts == AV_NOPTS_VALUE {
            s.start_ts = s.tseq.first().map_or(AV_NOPTS_VALUE, |t| t.ts.t);
        }
        now = s.start_ts;
    } else {
        // Mixed relative/absolute: C uses localtime(&now0). Use the UTC
        // time-of-day from SystemTime (std has no localtime_r).
        now = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => (d.as_secs() % DAY as u64) as i64,
            Err(_) => 0,
        };
        now *= AV_TIME_BASE;
        for t in &mut s.tseq {
            if t.ts.type_ == b'N' {
                t.ts.t = t.ts.t.wrapping_add(now);
                t.ts.type_ = b'T';
            }
        }
    }
    if s.start_ts == AV_NOPTS_VALUE {
        s.start_ts = if s.opt_start_at_first && !s.tseq.is_empty() {
            s.tseq[0].ts.t
        } else {
            now
        };
    }
    if s.start_ts > i64::MAX - s.opt_duration {
        return Err(AVERROR_INVALIDDATA);
    }
    s.end_ts = if s.opt_duration != 0 {
        s.start_ts + s.opt_duration
    } else {
        AV_NOPTS_VALUE
    };

    let mut cur_ts = now;
    let mut delta: i64 = 0;
    for t in &mut s.tseq {
        if av_sat_add64(t.ts.t, delta) != t.ts.t.wrapping_add(delta) {
            return Err(AVERROR_INVALIDDATA);
        }
        if t.ts.t.wrapping_add(delta) < cur_ts {
            delta += DAY_TS;
        }
        t.ts.t = t.ts.t.wrapping_add(delta);
        cur_ts = t.ts.t;
    }
    Ok(())
}

/// `expand_tseq()`: `in_block` selects `block_tseq` (true) or `tseq`.
fn expand_tseq(
    s: &mut Script<'_>,
    max_events: i64,
    t0: i64,
    in_block: bool,
    idx: usize,
) -> Result<(), i32> {
    let (ts_t, name, fade) = {
        let t = if in_block {
            &s.block_tseq[idx]
        } else {
            &s.tseq[idx]
        };
        (t.ts.t, t.name, t.fade)
    };
    {
        let t = if in_block {
            &mut s.block_tseq[idx]
        } else {
            &mut s.tseq[idx]
        };
        let old = t.lock;
        t.lock = old.wrapping_add(1);
        if old != 0 {
            return Err(AVERROR_EINVAL);
        }
    }
    if t0.wrapping_add(ts_t) != av_sat_add64(t0, ts_t) {
        return Err(AVERROR_EINVAL);
    }
    let t0 = t0.wrapping_add(ts_t);

    let Some(def_idx) = s.def.iter().position(|d| d.name == name) else {
        return Err(AVERROR_EINVAL);
    };
    let def_type = s.def[def_idx].type_;
    let def_elements = s.def[def_idx].elements;
    let def_nb_elements = s.def[def_idx].nb_elements;
    if def_type == b'B' {
        for i in 0..def_nb_elements {
            expand_tseq(s, max_events, t0, true, def_elements + i)?;
        }
    } else {
        if s.events.len() as i64 >= max_events {
            return Err(AVERROR_INVALIDDATA);
        }
        s.events.push(Event {
            ts: t0,
            ts_int: 0,
            ts_trans: 0,
            ts_next: 0,
            elements: def_elements,
            nb_elements: def_nb_elements,
            fade,
        });
    }
    {
        let t = if in_block {
            &mut s.block_tseq[idx]
        } else {
            &mut s.tseq[idx]
        };
        t.lock -= 1;
    }
    Ok(())
}

/// `expand_script()`.
fn expand_script(s: &mut Script<'_>, max_events: i64) -> Result<(), i32> {
    expand_timestamps(s)?;
    for i in 0..s.tseq.len() {
        expand_tseq(s, max_events, 0, false, i)?;
    }
    if s.events.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    if s.opt_end_at_last {
        s.end_ts = s.events[s.events.len() - 1].ts;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Interval generation
// ---------------------------------------------------------------------------

/// `add_interval()`: returns the interval index (always >= 0 on success).
#[allow(clippy::too_many_arguments)]
fn add_interval(
    inter: &mut Vec<Interval>,
    type_: i32,
    channels: u32,
    reference: i32,
    ts1: i64,
    f1: i32,
    a1: i32,
    ts2: i64,
    f2: i32,
    a2: i32,
) -> i32 {
    if reference >= 0 {
        if let Some(ri) = inter.get_mut(reference as usize) {
            if ri.type_ == type_
                && ri.channels == channels
                && ri.f1 == ri.f2
                && ri.f2 == f1
                && f1 == f2
                && ri.a1 == ri.a2
                && ri.a2 == a1
                && a1 == a2
                && ri.ts2 == ts1
            {
                ri.ts2 = ts2;
                return reference;
            }
        }
    }
    let idx = inter.len();
    inter.push(Interval {
        ts1,
        ts2,
        type_,
        channels,
        f1,
        f2,
        a1,
        a2,
        phi: if reference >= 0 {
            (reference as u32) | 0x8000_0000
        } else {
            0
        },
    });
    // The C `int` index cannot overflow for any input that fits in memory.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let r = idx as i32;
    r
}

/// `add_bell()`.
fn add_bell(
    sample_rate: i32,
    inter: &mut Vec<Interval>,
    ts1: i64,
    ts2: i64,
    f: i32,
    a_in: i32,
) -> Result<(), i32> {
    let mut a = a_in;
    let cpoints: [(i64, i32); 7] = [
        (2, a),
        (4, a - a / 4),
        (8, a / 2),
        (16, a / 4),
        (25, a / 10),
        (50, a / 80),
        (75, 0),
    ];
    let dt = i64::from(sample_rate / 20);
    let mut ts3 = ts1;
    for &(cp_ts, cp_a) in &cpoints {
        let ts4 = ts2.min(ts1.wrapping_add(cp_ts.wrapping_mul(dt)));
        add_interval(inter, WS_SINE, 3, -1, ts3, f, a, ts4, f, cp_a);
        ts3 = ts4;
        a = cp_a;
    }
    Ok(())
}

/// `generate_interval()`: takes `s1`/`s2` by value and returns the updated
/// `s2` (its `ref_l`/`ref_r` may be modified).
#[allow(clippy::too_many_arguments)]
fn generate_interval(
    sample_rate: i32,
    inter: &mut Vec<Interval>,
    ts1: i64,
    ts2: i64,
    s1: Synth,
    mut s2: Synth,
    transition: i32,
) -> Result<Synth, i32> {
    if ts2 <= ts1 || (s1.vol == 0 && s2.vol == 0) {
        return Ok(s2);
    }
    match s1.type_ {
        SynthType::None => {}
        SynthType::Sine => {
            if s1.beat == 0 && s2.beat == 0 {
                let r = add_interval(
                    inter, WS_SINE, 3, s1.ref_l, ts1, s1.carrier, s1.vol, ts2, s2.carrier, s2.vol,
                );
                s2.ref_l = r;
                s2.ref_r = r;
            } else {
                let r = add_interval(
                    inter,
                    WS_SINE,
                    1,
                    s1.ref_l,
                    ts1,
                    s1.carrier.wrapping_add(s1.beat / 2),
                    s1.vol,
                    ts2,
                    s2.carrier.wrapping_add(s2.beat / 2),
                    s2.vol,
                );
                s2.ref_l = r;
                let r = add_interval(
                    inter,
                    WS_SINE,
                    2,
                    s1.ref_r,
                    ts1,
                    s1.carrier.wrapping_sub(s1.beat / 2),
                    s1.vol,
                    ts2,
                    s2.carrier.wrapping_sub(s2.beat / 2),
                    s2.vol,
                );
                s2.ref_r = r;
            }
        }
        SynthType::Bell => {
            if transition == 2 {
                add_bell(sample_rate, inter, ts1, ts2, s1.carrier, s2.vol)?;
            }
        }
        SynthType::Spin | SynthType::Noise => {
            let r = add_interval(
                inter,
                WS_NOISE,
                3,
                s1.ref_l,
                ts1,
                0,
                s1.vol - s1.vol / 4,
                ts2,
                0,
                s2.vol - s2.vol / 4,
            );
            s2.ref_l = r;
            s2.ref_r = r;
        }
        SynthType::Mix => {
            return Err(AVERROR_PATCHWELCOME);
        }
    }
    Ok(s2)
}

/// `generate_plateau()`: updates the synth's refs in place.
fn generate_plateau(s: &mut Script<'_>, inter: &mut Vec<Interval>, ev1: &Event) -> Result<(), i32> {
    let ts1 = ev1.ts_int;
    let ts2 = ev1.ts_trans;
    let sample_rate = s.sample_rate;
    for i in 0..ev1.nb_elements {
        let idx = ev1.elements + i;
        let s1 = s.synth[idx];
        let out = generate_interval(sample_rate, inter, ts1, ts2, s1, s1, 0)?;
        s.synth[idx].ref_l = out.ref_l;
        s.synth[idx].ref_r = out.ref_r;
    }
    Ok(())
}

/// `generate_transition()`.
fn generate_transition(
    s: &mut Script<'_>,
    inter: &mut Vec<Interval>,
    ev1: &Event,
    ev2: &Event,
) -> Result<(), i32> {
    let ts1 = ev1.ts_trans;
    let ts2 = ev1.ts_next;
    // (ts1 + ts2) / 2 without overflow
    let tsmid = (ts1 >> 1) + (ts2 >> 1) + (ts1 & ts2 & 1);
    let type_ = i32::from(ev1.fade.slide) | (i32::from(ev1.fade.out) & i32::from(ev2.fade.in_));
    let nb_elements = ev1.nb_elements.max(ev2.nb_elements);
    let sample_rate = s.sample_rate;

    for pass in 0..2 {
        for i in 0..nb_elements {
            let s1_actual = if i < ev1.nb_elements {
                Some(ev1.elements + i)
            } else {
                None
            };
            let s2_actual = if i < ev2.nb_elements {
                Some(ev2.elements + i)
            } else {
                None
            };
            let mut s1mod = match s1_actual {
                Some(idx) => s.synth[idx],
                None => Synth::default(),
            };
            let mut s2mod = match s2_actual {
                Some(idx) => s.synth[idx],
                None => Synth::default(),
            };

            if ev1.fade.slide != 0 {
                // For slides, and only for slides, silence ("-") is
                // equivalent to anything with volume 0.
                if s1mod.type_ == SynthType::None {
                    s1mod = s2mod;
                    s1mod.vol = 0;
                } else if s2mod.type_ == SynthType::None {
                    s2mod = s1mod;
                    s2mod.vol = 0;
                }
            }

            let compatible = s1mod.type_ == s2mod.type_
                && s1mod.type_ != SynthType::Bell
                && (type_ == i32::from(SBG_FADE_ADAPT)
                    || (s1mod.carrier == s2mod.carrier && s1mod.beat == s2mod.beat));
            if compatible {
                if pass == 0 {
                    let out = generate_interval(sample_rate, inter, ts1, ts2, s1mod, s2mod, 3)?;
                    if let Some(idx) = s2_actual {
                        s.synth[idx].ref_l = out.ref_l;
                        s.synth[idx].ref_r = out.ref_r;
                    }
                }
            } else if pass == 0 {
                let mut smid = s1mod;
                smid.vol = 0;
                let _ = generate_interval(sample_rate, inter, ts1, tsmid, s1mod, smid, 1)?;
            } else {
                let mut smid = s2mod;
                smid.vol = 0;
                let out = generate_interval(sample_rate, inter, tsmid, ts2, smid, s2mod, 2)?;
                if let Some(idx) = s2_actual {
                    s.synth[idx].ref_l = out.ref_l;
                    s.synth[idx].ref_r = out.ref_r;
                }
            }
        }
    }
    Ok(())
}

/// `generate_intervals()`.
fn generate_intervals(s: &mut Script<'_>, sample_rate: i32) -> Result<Vec<Interval>, i32> {
    let trans_time = s.opt_fade_time / 2;
    let nb = s.events.len();

    // period = events[last].ts - (uint64_t)events[0].ts;
    let mut period = s.events[nb - 1].ts.wrapping_sub(s.events[0].ts);
    if period < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    period = period
        .wrapping_add(DAY_TS - 1)
        .wrapping_div(DAY_TS)
        .wrapping_mul(DAY_TS);
    period = period.max(DAY_TS);

    // Prepare timestamps for transitions.
    for i in 0..nb {
        let ev2_idx = (i + 1) % nb;
        let forward = i != nb - 1;
        let slide = s.events[i].fade.slide;
        let ev1_ts = s.events[i].ts;
        let ev2_ts = s.events[ev2_idx].ts;
        s.events[i].ts_int = ev1_ts;
        if slide == 0 && !forward && ev2_ts > i64::MAX - period {
            return Err(AVERROR_INVALIDDATA);
        }
        s.events[i].ts_trans = if slide != 0 {
            ev1_ts
        } else {
            ev2_ts.wrapping_add(if forward { 0 } else { period })
        };
    }
    for i in 0..nb {
        let ev2_idx = (i + 1) % nb;
        let forward = i != nb - 1;
        let slide = s.events[i].fade.slide;
        if slide == 0 {
            let ts_int = s.events[i].ts_int;
            let ts_trans = s.events[i].ts_trans;
            s.events[i].ts_trans = ts_int.max(ts_trans.wrapping_sub(trans_time));
            let ev2_trans = s.events[ev2_idx].ts_trans;
            let ev2_int = s.events[ev2_idx].ts_int;
            s.events[ev2_idx].ts_int = ev2_trans.min(ev2_int.wrapping_add(trans_time));
        }
        let ev2_int = s.events[ev2_idx].ts_int;
        s.events[i].ts_next = ev2_int.wrapping_add(if forward { 0 } else { period });
    }

    // Pseudo event before the first one.
    let mut ev0 = s.events[nb - 1];
    if av_sat_sub64(ev0.ts_int, period) != ev0.ts_int.wrapping_sub(period) {
        return Err(AVERROR_INVALIDDATA);
    }
    ev0.ts_int = ev0.ts_int.wrapping_sub(period);
    ev0.ts_trans = ev0.ts_trans.wrapping_sub(period);
    ev0.ts_next = ev0.ts_next.wrapping_sub(period);

    // Convert timestamps.
    let sr = i64::from(sample_rate);
    ev0.ts_int = av_rescale(ev0.ts_int, sr, AV_TIME_BASE);
    ev0.ts_trans = av_rescale(ev0.ts_trans, sr, AV_TIME_BASE);
    ev0.ts_next = av_rescale(ev0.ts_next, sr, AV_TIME_BASE);
    for ev in &mut s.events {
        ev.ts_int = av_rescale(ev.ts_int, sr, AV_TIME_BASE);
        ev.ts_trans = av_rescale(ev.ts_trans, sr, AV_TIME_BASE);
        ev.ts_next = av_rescale(ev.ts_next, sr, AV_TIME_BASE);
    }

    // Generate intervals.
    for synth in &mut s.synth {
        synth.ref_l = -1;
        synth.ref_r = -1;
    }
    let mut inter: Vec<Interval> = Vec::new();
    for i in -1..nb as i64 {
        let ev1 = if i < 0 {
            ev0
        } else {
            s.events[usize::try_from(i).unwrap_or(0)]
        };
        let next = (i + 1).rem_euclid(nb as i64);
        let ev2 = s.events[usize::try_from(next).unwrap_or(0)];
        generate_plateau(s, &mut inter, &ev1)?;
        generate_transition(s, &mut inter, &ev1, &ev2)?;
    }
    Ok(inter)
}

/// `encode_intervals()`: fills codecpar extradata.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn encode_intervals_with(
    intervals: &[Interval],
    par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters,
) -> Result<(), i32> {
    let mut edata_size: i64 = 4;
    for i in intervals {
        edata_size += match i.type_ {
            WS_SINE => 44,
            WS_NOISE => 32,
            _ => 0,
        };
    }
    if edata_size > i64::from(i32::MAX) {
        return Err(AVERROR_ENOMEM);
    }
    let mut edata: Vec<u8> = Vec::with_capacity(edata_size as usize);
    let add32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
    let add64 = |v: &mut Vec<u8>, x: i64| v.extend_from_slice(&x.to_le_bytes());
    add32(&mut edata, intervals.len() as u32);
    for i in intervals {
        add64(&mut edata, i.ts1);
        add64(&mut edata, i.ts2);
        add32(&mut edata, i.type_ as u32);
        add32(&mut edata, i.channels);
        match i.type_ {
            WS_SINE => {
                add32(&mut edata, i.f1 as u32);
                add32(&mut edata, i.f2 as u32);
                add32(&mut edata, i.a1 as u32);
                add32(&mut edata, i.a2 as u32);
                add32(&mut edata, i.phi);
            }
            WS_NOISE => {
                add32(&mut edata, i.a1 as u32);
                add32(&mut edata, i.a2 as u32);
            }
            _ => {}
        }
    }
    par.extradata = edata;
    Ok(())
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// SBG demuxer (`sbg_read_header` / `sbg_read_packet` / seek).
#[derive(Debug, Clone)]
pub struct SbgDemuxer {
    /// `sample_rate` AVOption (default 0 = use the script's rate, 44100).
    pub sample_rate: i32,
    /// `frame_size` AVOption (default 0 = `av_clip(sample_rate / 10, 1, 19200)`).
    pub frame_size: i32,
    /// `max_file_size` AVOption (default 5,000,000).
    pub max_file_size: i32,
    cur_dts: i64,
}

impl Default for SbgDemuxer {
    fn default() -> Self {
        Self {
            sample_rate: 0,
            frame_size: 0,
            max_file_size: 5_000_000,
            cur_dts: 0,
        }
    }
}

impl SbgDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `read_whole_file()`: reads up to `max_size` bytes and requires that
    /// the stream reached EOF (matching the upstream `!io->eof_reached`
    /// check; a file whose size equals `max_size` therefore yields
    /// `AVERROR(EFBIG)`, exactly like C).
    fn read_whole_file(io: &mut dyn AvioRead, max_size: i32) -> Result<Vec<u8>, i32> {
        let max = usize::try_from(max_size).unwrap_or(0);
        let mut out = Vec::new();
        let mut buf = [0u8; 1024];
        let mut remaining = max;
        while remaining > 0 {
            let want = remaining.min(buf.len());
            match io.avio_read(&mut buf[..want]) {
                Ok(0) => return Ok(out),
                Ok(ret) => {
                    out.extend_from_slice(&buf[..ret]);
                    remaining -= ret;
                }
                // avio_read_to_bprint() maps AVERROR_EOF to 0.
                Err(e) if e == AVERROR_EOF => return Ok(out),
                Err(e) => return Err(e),
            }
        }
        // avio_read_to_bprint stopped exactly at max_size without seeing EOF.
        Err(AVERROR_EFBIG)
    }

    /// `sbg_read_seek2(avf, stream_index, min_ts, ts, max_ts, flags)`.
    /// `stream_index < 0` rescales `ts` from `AV_TIME_BASE_Q` to the stream
    /// time base, exactly like C.
    pub fn read_seek2(
        &mut self,
        ctx: &mut AVFormatContext,
        stream_index: i32,
        _min_ts: i64,
        ts: i64,
        _max_ts: i64,
        flags: i32,
    ) -> Result<(), i32> {
        if flags != 0 || stream_index > 0 || ctx.streams.is_empty() {
            return Err(AVERROR_EINVAL);
        }
        let ts = if stream_index < 0 {
            av_rescale_q(ts, AV_TIME_BASE_Q, ctx.streams[0].time_base)
        } else {
            ts
        };
        self.cur_dts = ts;
        Ok(())
    }
}

impl InputFormat for SbgDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        sbg_probe(data)
    }

    fn name(&self) -> &'static str {
        "sbg"
    }

    fn long_name(&self) -> &'static str {
        "SBaGen binaural beats script"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let buf = Self::read_whole_file(io, self.max_file_size)?;
        let mut script = parse_script(&buf)?;
        if self.sample_rate == 0 {
            self.sample_rate = script.sample_rate;
        } else {
            script.sample_rate = self.sample_rate;
        }
        if self.frame_size == 0 {
            self.frame_size = av_clip(self.sample_rate / 10, 1, 19_200);
        }
        // if (script.opt_mix) warn "Mix feature not implemented"
        let max_events = 4 * (buf.len() as i64) + 16384;
        expand_script(&mut script, max_events)?;
        let intervals = generate_intervals(&mut script, self.sample_rate)?;

        if script.end_ts != AV_NOPTS_VALUE && script.end_ts < script.start_ts {
            return Err(AVERROR_INVALIDDATA);
        }

        ctx.new_stream();
        let st = &mut ctx.streams[0];
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_FFWAVESYNTH;
        // AV_CHANNEL_LAYOUT_STEREO
        st.codecpar.ch_layout = ChannelLayout::from_mask(3);
        st.codecpar.sample_rate = self.sample_rate;
        st.codecpar.frame_size = self.frame_size;
        set_pts_info(&mut st.time_base, 1, self.sample_rate as u32);
        st.pts_wrap_bits = 64;
        st.start_time = av_rescale(script.start_ts, i64::from(self.sample_rate), AV_TIME_BASE);
        st.duration = if script.end_ts == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else {
            av_rescale(
                script.end_ts.wrapping_sub(script.start_ts),
                i64::from(self.sample_rate),
                AV_TIME_BASE,
            )
        };
        if st.duration != AV_NOPTS_VALUE
            && (st.duration < 0 || st.start_time > i64::MAX - st.duration)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.cur_dts = st.start_time;
        encode_intervals_with(&intervals, &mut st.codecpar)?;

        ctx.format_name = "sbg".to_string();
        ctx.format_long_name = "SBaGen binaural beats script".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        let ts = self.cur_dts;
        let mut end_ts = av_sat_add64(ts, i64::from(ctx.streams[0].codecpar.frame_size));
        if ctx.streams[0].duration != AV_NOPTS_VALUE {
            end_ts = end_ts.min(
                ctx.streams[0]
                    .start_time
                    .wrapping_add(ctx.streams[0].duration),
            );
        }
        if end_ts <= ts {
            return Err(AVERROR_EOF);
        }
        let duration = end_ts - ts;
        let mut data = Vec::with_capacity(12);
        data.extend_from_slice(&ts.to_le_bytes());
        data.extend_from_slice(&(duration as u32).to_le_bytes());
        let mut pkt = AVPacket::new(&data);
        pkt.dts = ts;
        pkt.pts = ts;
        pkt.duration = duration;
        pkt.flags |= rustmpeg_util::pkt_flag::KEY;
        self.cur_dts = end_ts;
        Ok(pkt)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        // C: return sbg_read_seek2(avf, stream_index, ts, ts, ts, 0);
        // the legacy read_seek callback ignores its `flags` argument.
        self.read_seek2(ctx, 0, ts, ts, ts, 0)
    }
}

/// `av_clip()` for `i32`.
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::pkt_flag;

    const BASIC: &[u8] = b"-r 8000 -S -L 0:00:01\nS: 440/50\n0:00:01 S\n";
    const EVENTS: &[u8] = b"-r 8000 -S -L 0:00:02\nA: 440/50\nB: 880/50\n0:00:00 A\n0:00:01 B\n";

    fn demux(
        data: &[u8],
        configure: impl FnOnce(&mut SbgDemuxer),
    ) -> (SbgDemuxer, AVFormatContext, MemoryIo) {
        let mut d = SbgDemuxer::new();
        configure(&mut d);
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io).unwrap();
        (d, ctx, io)
    }

    #[test]
    fn probe_scores() {
        assert_eq!(sbg_probe(BASIC), 33);
        assert_eq!(sbg_probe(EVENTS), 33);
        // Missing definition / sequence -> 0.
        assert_eq!(sbg_probe(b"0:00:01 S\n"), 0);
        assert_eq!(sbg_probe(b"S: 440/50\n"), 0);
        // Syntax error -> 0.
        assert_eq!(sbg_probe(b"-S 0:00:01 S\n"), 0);
        assert_eq!(sbg_probe(b""), 0);
    }

    #[test]
    fn c_runtime_helpers() {
        assert_eq!(str_to_time(b"0:00:01", 0), (7, 1_000_000));
        assert_eq!(str_to_time(b"1:02:03.5", 0), (9, 3_723_500_000));
        assert_eq!(str_to_time(b"12:34", 0), (5, 45_240_000_000));
        assert_eq!(str_to_time(b"1", 0), (0, 0));
        assert_eq!(str_to_time(b"1:", 0), (0, 0));
        assert_eq!(str_to_time(b"1:2x", 0), (3, 3_720_000_000));
        assert_eq!(str_to_time(b"1:2:abc", 0), (3, 3_720_000_000));

        assert_eq!(c_strtol10(b"  -42x", 0), (-42, 5));
        assert_eq!(c_strtol10(b"x", 0), (0, 0));
        assert_eq!(c_strtol10(b"99999999999", 0), (i32::MAX, 11));
        assert_eq!(c_strtol10(b"-99999999999", 0), (i32::MIN, 12));

        assert_eq!(c_strtod(b"1.5x", 0), (1.5, 3));
        assert_eq!(c_strtod(b".5x", 0), (0.5, 2));
        assert_eq!(c_strtod(b"1e3x", 0), (1000.0, 3));
        assert_eq!(c_strtod(b"x", 0), (0.0, 0));
        assert_eq!(c_strtod(b"0x1p4", 0), (16.0, 5));
        assert_eq!(c_strtod(b"inf", 0), (f64::INFINITY, 3));
    }

    #[test]
    fn basic_header_extradata_and_packets() {
        let (mut d, mut ctx, mut io) = demux(BASIC, |_| {});
        assert_eq!(ctx.format_name, "sbg");
        assert_eq!(ctx.format_long_name, "SBaGen binaural beats script");
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE);
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_FFWAVESYNTH);
        assert_eq!(st.codecpar.sample_rate, 8000);
        assert_eq!(st.codecpar.frame_size, 800);
        assert_eq!(st.codecpar.ch_layout.mask, 3);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 8000));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.start_time, 8000);
        assert_eq!(st.duration, 8000);
        let expected_extradata: &[u8] = &[
            0x01, 0x00, 0x00, 0x00, 0xc0, 0xe8, 0xd0, 0xd6, 0xff, 0xff, 0xff, 0xff, 0xc0, 0xa8,
            0x36, 0x29, 0x00, 0x00, 0x00, 0x00, 0x53, 0x49, 0x4e, 0x45, 0x03, 0x00, 0x00, 0x00,
            0x00, 0x00, 0xb8, 0x01, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ];
        assert_eq!(st.codecpar.extradata, expected_extradata);

        for i in 0..10u32 {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            let ts = 8000 + i64::from(i) * 800;
            assert_eq!(p.size(), 12);
            assert_eq!(p.pts, ts);
            assert_eq!(p.dts, ts);
            assert_eq!(p.duration, 800);
            assert_eq!(p.pos, -1);
            assert_eq!(p.flags, pkt_flag::KEY);
            assert_eq!(&p.data()[..8], &ts.to_le_bytes());
            assert_eq!(&p.data()[8..], &800u32.to_le_bytes());
        }
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn options_override_sample_rate_and_frame_size() {
        let (mut d, mut ctx, mut io) = demux(BASIC, |d| {
            d.sample_rate = 16_000;
            d.frame_size = 1000;
        });
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.sample_rate, 16_000);
        assert_eq!(st.codecpar.frame_size, 1000);
        assert_eq!(st.time_base, rustmpeg_util::AVRational::new(1, 16_000));
        assert_eq!(st.start_time, 16_000);
        assert_eq!(st.duration, 16_000);
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 16_000);
        assert_eq!(p.duration, 1000);
        assert_eq!(&p.data()[8..], &1000u32.to_le_bytes());
    }

    #[test]
    fn empty_duration_and_frame_size_clip() {
        // -E with a single event: end_ts == start_ts -> duration 0, no
        // packets (end_ts <= ts in read_packet).
        let (mut d, mut ctx, mut io) = demux(b"-r 8000 -S -E\nS: 440/50\n0:00:01 S\n", |_| {});
        assert_eq!(ctx.streams[0].duration, 0);
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);

        // -L 0:00:00 is falsy in C: end_ts stays AV_NOPTS_VALUE.
        let (_, ctx, _) = demux(b"-r 8000 -S -L 0:00:00\nS: 440/50\n0:00:01 S\n", |_| {});
        assert_eq!(ctx.streams[0].duration, AV_NOPTS_VALUE);

        // Very low sample rate: frame_size = av_clip(rate / 10, 1, 19200).
        let (_, ctx, _) = demux(BASIC, |d| d.sample_rate = 5);
        assert_eq!(ctx.streams[0].codecpar.frame_size, 1);
    }

    #[test]
    fn max_file_size_boundary_matches_c_eof_check() {
        // File size == max_file_size: C's eof_reached is not set -> EFBIG.
        let mut d = SbgDemuxer::new();
        d.max_file_size = BASIC.len() as i32;
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(BASIC);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_EFBIG);

        // File larger than max_file_size -> EFBIG.
        let mut d = SbgDemuxer::new();
        d.max_file_size = BASIC.len() as i32 - 1;
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(BASIC);
        assert_eq!(d.read_header(&mut ctx, &mut io).unwrap_err(), AVERROR_EFBIG);

        // One byte larger than the file: the EOF read happens -> ok.
        let mut d = SbgDemuxer::new();
        d.max_file_size = BASIC.len() as i32 + 1;
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(BASIC);
        d.read_header(&mut ctx, &mut io).unwrap();
    }

    #[test]
    fn seek_sets_cur_dts() {
        let (mut d, mut ctx, mut io) = demux(BASIC, |_| {});
        d.read_seek(&mut ctx, &mut io, 12_000, false).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 12_000);
        // sbg_read_seek() calls sbg_read_seek2(..., 0) and ignores its own
        // `flags` argument, so a byte-flagged seek still succeeds upstream.
        d.read_seek(&mut ctx, &mut io, 0, true).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 0);

        // stream_index < 0 rescales from AV_TIME_BASE_Q: 0.5 s -> 4000.
        d.read_seek2(&mut ctx, -1, 0, 500_000, 0, 0).unwrap();
        let p = d.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, 4000);
        // Non-zero flags or stream_index > 0 -> EINVAL.
        assert_eq!(
            d.read_seek2(&mut ctx, 0, 0, 4000, 0, 2).unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            d.read_seek2(&mut ctx, 1, 0, 4000, 0, 0).unwrap_err(),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn silent_script_has_empty_interval_table() {
        let (mut d, mut ctx, mut io) = demux(b"-r 8000 -S -L 0:00:01\nS: -\n0:00:01 S\n", |_| {});
        assert_eq!(ctx.streams[0].codecpar.extradata, [0, 0, 0, 0]);
        for i in 0..10u32 {
            let p = d.read_packet(&mut ctx, &mut io).unwrap();
            assert_eq!(p.pts, 8000 + i64::from(i) * 800);
        }
        assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn mix_channel_is_patchwelcome() {
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("m.sbg");
        let mut io = MemoryIo::from_slice(b"-S -L 0:00:01\nS: mix/50\n0:00:01 S\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn script_errors_match_c() {
        // Undefined tone-set -> EINVAL.
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"-S\n0:00:01 Missing\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EINVAL
        );

        // Recursion loop -> EINVAL.
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"-S\nA: {\n+0:00 A\n}\n0:00:01 A\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_EINVAL
        );

        // No events -> INVALIDDATA.
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"S: 440/50\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // -i / -p unsupported -> PATCHWELCOME.
        for script in [b"-i\n".as_slice(), b"-p\n"] {
            let mut d = SbgDemuxer::new();
            let mut ctx = AVFormatContext::new("t.sbg");
            let mut io = MemoryIo::from_slice(script);
            assert_eq!(
                d.read_header(&mut ctx, &mut io).unwrap_err(),
                AVERROR_PATCHWELCOME
            );
        }

        // -q other than 1 -> PATCHWELCOME; -r < 40 -> PATCHWELCOME.
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"-q 2\nS: 440/50\n0:00:01 S\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"-r 20\nS: 440/50\n0:00:01 S\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );

        // More than 16 channels in a tone-set -> INVALIDDATA.
        let mut script = b"-S\nS:".to_vec();
        for _ in 0..17 {
            script.extend_from_slice(b" 440/50");
        }
        script.extend_from_slice(b"\n0:00:01 S\n");
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(&script);
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        // waveNN definition -> PATCHWELCOME.
        let mut d = SbgDemuxer::new();
        let mut ctx = AVFormatContext::new("t.sbg");
        let mut io = MemoryIo::from_slice(b"wave01: 1\n");
        assert_eq!(
            d.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_PATCHWELCOME
        );
    }

    #[test]
    fn now_and_blocks() {
        // NOW-relative timestamps: NOW is treated as 0, -S starts at the
        // first event.
        let script = b"-r 8000 -S -L 0:00:01\nNOW A\n+0:00:01 B\nA: 440/50\nB: 880/50\n";
        // Definitions must appear before sequences, so use them first.
        let _ = script;
        let script = b"-r 8000 -S -L 0:00:01\nA: 440/50\nB: 880/50\nNOW A\n+0:00:01 B\n";
        let (d, ctx, _) = demux(script, |_| {});
        assert_eq!(ctx.streams[0].start_time, 0);
        assert_eq!(ctx.streams[0].duration, 8000);
        drop(d);

        // Block definition expands into one event per contained sequence.
        let (mut d, mut ctx, mut io) = demux(EVENTS, |_| {});
        let mut count = 0;
        while d.read_packet(&mut ctx, &mut io).is_ok() {
            count += 1;
        }
        assert_eq!(count, 20);
    }
}
