//! `FFmetadata` demuxer - port of `libavformat/ffmetadec.c`
//! (`ff_ffmetadata_demuxer`, `FFmpeg` release/9.1) with the shared constants
//! from `libavformat/ffmeta.h`.
//!
//! The `FFmetadata` format is a line-oriented text container that carries only
//! format/stream/chapter metadata (no packets):
//!
//! ```text
//! ;FFMETADATA1              <- probe signature (ID_STRING), first 11 bytes
//! key=value                 <- format metadata (av_dict_set semantics)
//! ;comment / #comment       <- skipped (only when the FIRST byte matches)
//! [STREAM]                  <- opens a DATA/FFMETADATA stream, tags follow it
//! [CHAPTER]                 <- opens a chapter block:
//! TIMEBASE=num/den          <- optional, default 1/1000000000
//! START=<int64>             <- optional, inherits the previous chapter end
//! END=<int64>               <- optional, AV_NOPTS_VALUE when missing
//! title=...                 <- chapter metadata
//! ```
//!
//! # Literal-port notes / traps
//!
//! * **Two different line readers.** The main loop uses
//!   [`read_line_to_bprint_escaped`] + [`get_bprint_line`] (unbounded
//!   `AVBPrint`, stops at `\r`, `\n` or NUL, backslash escapes the terminator,
//!   CRLF collapsed). [`read_chapter`] instead uses [`get_line`]: a fixed
//!   256-byte buffer that stops only at `\n` (or NUL/EOF), keeps `\r`, truncates
//!   at 255 bytes and also skips `;`/`#`/empty lines. A lone `\r` therefore
//!   terminates a metadata line but is an ordinary character inside a chapter
//!   line.
//! * **Escape handling.** A backslash escapes the *next* byte in both readers
//!   (so `\\`, `\=`, `\<newline>`, `\<cr>` are data). [`unescape`] drops the
//!   backslash when the tag is stored; a trailing backslash consumes the C
//!   string's NUL terminator (the value ends there).
//! * **`read_tag`** splits at the first *unescaped* `=`; the key is everything
//!   before it, the value everything after (further `=` are data). A line with
//!   no unescaped `=` is silently dropped.
//! * **`sscanf` subset.** `TIMEBASE=%d/%d` is truthy when at least the
//!   numerator converts (a missing `/den` leaves `den` at 1e9); `START=` /
//!   `END=` use `%lld`. Literals match byte-exactly (no whitespace skipping),
//!   while `%d` skips leading whitespace and accepts a sign. Decimal only
//!   (`0x10` parses as 0). Overflow is undefined in C; this port saturates.
//! * **Chapters.** `avpriv_new_chapter` is ported literally, including the
//!   monotonic-id dedup (`id` is always `nb_chapters` here, so dedup never
//! * triggers) and the `start > end` -> NULL path, which makes `read_header`
//!   fail with `AVERROR(ENOMEM)` (observable as ffprobe "Cannot allocate
//!   memory"). A missing `END` stores `AV_NOPTS_VALUE`; `demux.c`'s
//!   `compute_chapters_end` (not ported here) later normalises it for
//!   ffprobe. `s->duration` is the last chapter end rescaled to `AV_TIME_BASE`
//!   (only when chapters exist); `s->start_time` is always 0.
//! * **Metadata targets.** Tags go to the format dictionary until a `[STREAM]`
//!   or `[CHAPTER]` line retargets them; `[STREAM]`/`[CHAPTER]` compare the
//!   whole line (trailing spaces defeat the match). Overwrites are
//!   case-insensitive and shuffle entries exactly like `av_dict_set` (the
//!   matched slot is replaced by the last entry and the new pair is appended).
//! * **`read_packet`** always returns `AVERROR_EOF`: the demuxer owns no
//!   packets, so ffprobe reports none.
//!
//! # Crate conventions / documented limits
//!
//! * `AVFormatContext.metadata` is the crate's `Option<AVDictionary>`;
//!   `AVStream`/`AVChapter` metadata use the `Vec<(String, String)>`
//!   stand-in, driven through the same `av_dict_set` entry shuffling.
//! * Keys/values are raw bytes upstream; they are stored with
//!   `String::from_utf8_lossy` (ffprobe itself replaces invalid UTF-8 the
//!   same way).
//! * `avformat_new_stream` sets `id = -1` upstream (ffprobe prints `id=N/A`);
//!   the crate's `AVStream::new` models `id = index`. The demuxer never
//!   touches `id`.
//! * `avio_feof`'s C "clear and refill" retry is modelled positionally (the
//!   crate's `AvioRead` sources are seekable slices/files, where a refill at
//!   EOF always stays at EOF).
//! * The `AVIOContext.error` field is tracked so the literal
//!   `read_line_to_bprint_escaped` error paths exist; its return value is
//!   ignored by `get_bprint_line` exactly like upstream.
//! * `avformat_new_stream`/`av_malloc` failures cannot occur in Rust; the
//!   `nomem` label is only reachable through the chapter `start > end` path.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_DATA, AV_CODEC_ID_FFMETADATA};
use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::bprint::{AVBPrint, AV_BPRINT_SIZE_UNLIMITED};
use rustmpeg_util::log::{AV_LOG_ERROR, av_log};
use rustmpeg_util::opt::{
    AV_DICT_DONT_STRDUP_KEY, AV_DICT_DONT_STRDUP_VAL, av_dict_set,
};
use rustmpeg_util::{AVERROR_EOF, AVPacket, AVRational, AV_NOPTS_VALUE, av_rescale_q};

/// `AVPROBE_SCORE_MAX` (avformat.h).
const AVPROBE_SCORE_MAX: i32 = 100;
/// `AVERROR(ENOMEM)` (errno.h).
const AVERROR_ENOMEM: i32 = -12;
/// `AV_TIME_BASE_Q` (avutil/mathematics.h).
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

/// `ID_STRING` (ffmeta.h): the probe signature.
const ID_STRING: &[u8] = b";FFMETADATA";
/// `ID_STREAM` (ffmeta.h).
const ID_STREAM: &[u8] = b"[STREAM]";
/// `ID_CHAPTER` (ffmeta.h).
const ID_CHAPTER: &[u8] = b"[CHAPTER]";

/// `probe()` (ffmetadec.c): `AVPROBE_SCORE_MAX` when the buffer starts with
/// `;FFMETADATA`, else 0. `memcmp` only ever matches a real prefix (the probe
/// padding is zeroed, so a short buffer cannot match).
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    if data.starts_with(ID_STRING) {
        AVPROBE_SCORE_MAX
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// AVIO helpers (libavformat/aviobuf.c)
// ---------------------------------------------------------------------------

/// `AVIOContext.eof_reached` + `.error`: sticky flags cleared only by a
/// successful seek. `fill_buffer` sets both when `read_packet` fails; a short
/// read models the EOF case (`read_packet` returned 0).
struct EofErrorTracked<'a> {
    io: &'a mut dyn AvioRead,
    eof: &'a mut bool,
    error: &'a mut i32,
}

impl<'a> EofErrorTracked<'a> {
    fn new(io: &'a mut dyn AvioRead, eof: &'a mut bool, error: &'a mut i32) -> Self {
        Self { io, eof, error }
    }

    /// The C `s->error` field.
    fn error(&self) -> i32 {
        *self.error
    }
}

impl AvioRead for EofErrorTracked<'_> {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        match self.io.avio_read(buf) {
            Ok(n) => {
                if n < buf.len() {
                    *self.eof = true;
                }
                Ok(n)
            }
            Err(e) => {
                // fill_buffer: len < 0 (and not AVERROR_EOF) sets both.
                *self.eof = true;
                *self.error = e;
                Err(e)
            }
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        self.io.avio_read_line(buf)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let ret = self.io.avio_seek(offset, whence);
        if ret.is_ok() {
            *self.eof = false;
        }
        ret
    }

    fn avio_tell(&mut self) -> i64 {
        self.io.avio_tell()
    }

    fn avio_size(&self) -> i64 {
        self.io.avio_size()
    }

    fn avio_eof(&self) -> bool {
        *self.eof
    }
}

/// `avio_r8`: returns 0 at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

/// `avio_skip`: seek when possible, otherwise read and discard.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)] // literal aviobuf.c helper (offset > 0 in the read fallback)
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// Length of the C string in `data` (up to the first NUL, else all bytes).
fn c_str(data: &[u8]) -> &[u8] {
    match data.iter().position(|&b| b == 0) {
        Some(i) => &data[..i],
        None => data,
    }
}

/// C `isspace()` in the C locale.
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

// ---------------------------------------------------------------------------
// sscanf subset (libc sscanf, the three conversions ffmetadec.c uses)
// ---------------------------------------------------------------------------

/// One `%d`/`%lld` conversion: skip leading whitespace, optional sign, then
/// decimal digits. Returns the value and advances `pos` past the digits.
/// `None` means no digit was converted (a C matching failure). Overflow is
/// undefined in C; this port saturates like libc's ERANGE handling.
#[allow(clippy::many_single_char_names)] // literal sscanf conversion
fn scan_int(s: &[u8], pos: &mut usize) -> Option<i64> {
    let mut i = *pos;
    while i < s.len() && c_isspace(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    if i >= s.len() || !s[i].is_ascii_digit() {
        return None;
    }
    let mut v: i64 = 0;
    let mut overflow = false;
    while i < s.len() && s[i].is_ascii_digit() {
        let d = i64::from(s[i] - b'0');
        match v.checked_mul(10).and_then(|x| x.checked_add(d)) {
            Some(x) => v = x,
            None => overflow = true,
        }
        i += 1;
    }
    *pos = i;
    if overflow {
        return Some(if neg { i64::MIN } else { i64::MAX });
    }
    Some(if neg { -v } else { v })
}

/// C `sscanf(line, "TIMEBASE=%d/%d", &num, &den)`: returns the C truthiness
/// of the return value (at least one assignment). `den` is only written when
/// the `/` literal *and* the second `%d` both match; a partial match leaves it
/// untouched (the caller initialised it to 1e9).
#[allow(clippy::cast_possible_truncation)] // C %d stores into int
fn sscanf_timebase(line: &[u8], num: &mut i32, den: &mut i32) -> bool {
    const PREFIX: &[u8] = b"TIMEBASE=";
    if !line.starts_with(PREFIX) {
        return false;
    }
    let mut pos = PREFIX.len();
    let Some(n) = scan_int(line, &mut pos) else {
        return false;
    };
    *num = n as i32;
    if line.get(pos) != Some(&b'/') {
        // ret == 1: the '/' literal did not match.
        return true;
    }
    pos += 1;
    if let Some(d) = scan_int(line, &mut pos) {
        *den = d as i32;
    }
    // ret == 2 (both) or ret == 1 (den failed after '/').
    true
}

/// C `sscanf(line, "PREFIX=%"SCNd64, &v)`: `Some` when the number converted
/// (ret == 1); `None` for ret <= 0 (matching failure or input failure).
fn sscanf_i64(line: &[u8], prefix: &[u8]) -> Option<i64> {
    if !line.starts_with(prefix) {
        return None;
    }
    let mut pos = prefix.len();
    scan_int(line, &mut pos)
}

// ---------------------------------------------------------------------------
// unescape / read_tag (ffmetadec.c)
// ---------------------------------------------------------------------------

/// `unescape()` (ffmetadec.c): drop every backslash, copying the escaped byte.
/// A trailing backslash steps onto the C string's NUL terminator (reads past
/// the slice yield 0), so the output ends there.
fn unescape(buf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len() + 1);
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] == b'\\' {
            i += 1;
        }
        out.push(buf.get(i).copied().unwrap_or(0));
        i += 1;
    }
    out
}

/// `read_tag()` (ffmetadec.c): find the first unescaped `=` and split the
/// C-string line into key/value byte strings. `None` when no unescaped `=`
/// exists (the C returns 0).
fn read_tag(line: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let bytes = c_str(line);
    let mut p = 0usize;
    loop {
        if bytes.get(p) == Some(&b'=') {
            break;
        } else if bytes.get(p) == Some(&b'\\') {
            p += 1;
        }
        let c = bytes.get(p).copied().unwrap_or(0);
        p += 1;
        if c != 0 {
            continue;
        }
        return None;
    }
    // p points at the first unescaped '='.
    let key = unescape(&bytes[..p]);
    let value = unescape(&bytes[p + 1..]);
    Some((key, value))
}

// ---------------------------------------------------------------------------
// AVDictionary stand-ins (libavutil/dict.c)
// ---------------------------------------------------------------------------

/// The C `AVDictionary **m` target of `read_header`: format, stream or
/// chapter metadata.
#[derive(Clone, Copy)]
enum MetaTarget {
    Format,
    Stream(usize),
    Chapter(usize),
}

/// `av_dict_set(m, key, value, 0)` on the crate's `Vec<(String, String)>`
/// metadata stand-in, with the exact dict.c entry shuffling: an overwrite
/// replaces the matched slot with the *last* entry and appends the new pair.
/// `None` removes the entry (the C `av_free(tag->value)` + pop path).
fn dict_set_list(meta: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    let tag = meta
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key));
    match (tag, value) {
        (Some(idx), Some(v)) => {
            let last = meta.pop().unwrap();
            if idx < meta.len() {
                meta[idx] = last;
            }
            meta.push((key.to_string(), v.to_string()));
        }
        (Some(idx), None) => {
            let last = meta.pop().unwrap();
            if idx < meta.len() {
                meta[idx] = last;
            }
        }
        (None, Some(v)) => meta.push((key.to_string(), v.to_string())),
        (None, None) => {}
    }
}

/// `read_tag()` + the metadata-target dispatch of `read_header`: parse one
/// line and store the key/value in the current target. The C return value
/// (0 / AVERROR(ENOMEM)) is ignored by the caller; allocation cannot fail here.
fn read_tag_line(line: &[u8], ctx: &mut AVFormatContext, target: MetaTarget) {
    let Some((key, value)) = read_tag(line) else {
        return;
    };
    let key = String::from_utf8_lossy(c_str(&key)).into_owned();
    let value = String::from_utf8_lossy(c_str(&value)).into_owned();
    match target {
        MetaTarget::Format => {
            av_dict_set(
                &mut ctx.metadata,
                Some(&key),
                Some(&value),
                AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
            );
        }
        MetaTarget::Stream(idx) => {
            dict_set_list(&mut ctx.streams[idx].metadata, &key, Some(&value));
        }
        MetaTarget::Chapter(idx) => {
            dict_set_list(&mut ctx.chapters[idx].metadata, &key, Some(&value));
        }
    }
}

// ---------------------------------------------------------------------------
// Line readers (ffmetadec.c)
// ---------------------------------------------------------------------------

/// `get_line()` (ffmetadec.c): the fixed-buffer reader used by `read_chapter`.
/// Stops only at `\n` (kept out), NUL or EOF; `\r` is ordinary data; a
/// backslash escapes the next byte (which is appended even when it is `\n` or
/// NUL); the buffer truncates at `size - 1` bytes. Skips `;`/`#`/empty lines
/// while not at EOF.
#[allow(clippy::cast_possible_truncation)] // avio_r8 returns 0..=255
fn get_line(io: &mut EofErrorTracked<'_>, buf: &mut [u8]) {
    let size = buf.len();
    loop {
        let mut i = 0usize;
        loop {
            let c = avio_r8(io);
            if c == 0 {
                break;
            }
            if c == u32::from(b'\\') {
                if i < size - 1 {
                    buf[i] = c as u8;
                    i += 1;
                }
                let c = avio_r8(io);
                if i < size - 1 {
                    buf[i] = c as u8;
                    i += 1;
                }
            } else if c == u32::from(b'\n') {
                break;
            } else if i < size - 1 {
                buf[i] = c as u8;
                i += 1;
            }
        }
        buf[i] = 0;
        // do { ... } while (!avio_feof(s) && (buf[0] == ';' || '#' || 0));
        if io.avio_eof() {
            break;
        }
        let first = buf.first().copied().unwrap_or(0);
        if first != b';' && first != b'#' && first != 0 {
            break;
        }
    }
}

/// `read_line_to_bprint_escaped()` (ffmetadec.c): read one line into `bp`.
/// Stops at `\r`, `\n` or NUL unless the previous byte was a backslash; the
/// terminator is not appended. A trailing `\r` is collapsed with a following
/// `\n` (the lookahead byte is seeked back when it is neither). Returns the
/// number of bytes appended, `s->error`, or `AVERROR_EOF`; the caller
/// (`get_bprint_line`) ignores it exactly like upstream.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)] // avio_r8 returns 0..=255; line lengths are far below i64::MAX
fn read_line_to_bprint_escaped(
    io: &mut EofErrorTracked<'_>,
    bp: &mut AVBPrint,
) -> Result<i64, i32> {
    let mut read: i64 = 0;
    let mut prev: u32 = u32::from(b' ');
    // The C locals are uninitialised here; the inner loop always assigns
    // them before the post-loop reads.
    let mut c: u32;
    let mut end: bool;
    loop {
        let mut len = 0usize;
        let mut tmp = [0u8; 1024];
        loop {
            c = avio_r8(io);
            end = prev != u32::from(b'\\')
                && (c == u32::from(b'\r') || c == u32::from(b'\n') || c == 0);
            if !end {
                tmp[len] = c as u8;
                len += 1;
            }
            prev = c;
            if end || len >= 1024 {
                break;
            }
        }
        bp.av_bprint_append_data(&tmp[..len]);
        read += len as i64;
        if end {
            break;
        }
    }

    if c == u32::from(b'\r') && avio_r8(io) != u32::from(b'\n') && !io.avio_eof() {
        avio_skip(io, -1);
    }

    if c == 0 && io.error() != 0 {
        return Err(io.error());
    }
    if c == 0 && read == 0 && io.avio_eof() {
        return Err(AVERROR_EOF);
    }
    Ok(read)
}

/// `get_bprint_line()` (ffmetadec.c): read one non-comment, non-empty line
/// into `bp` (the `;`/`#`/empty test looks at the first byte only).
fn get_bprint_line(io: &mut EofErrorTracked<'_>, bp: &mut AVBPrint) {
    loop {
        bp.av_bprint_clear();
        let _ = read_line_to_bprint_escaped(io, bp);
        if io.avio_eof() {
            break;
        }
        let first = bp.as_bytes().first().copied().unwrap_or(0);
        if first != b';' && first != b'#' && first != 0 {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// avpriv_new_chapter / read_chapter (demux_utils.c, ffmetadec.c)
// ---------------------------------------------------------------------------

/// `avpriv_new_chapter()` (`libavformat/demux_utils.c`): append (or reuse by
/// monotonic-id dedup) the chapter with `id`. Returns its index, or `None`
/// when `start > end` (the C returns NULL, which `read_header` maps to
/// `AVERROR(ENOMEM)`). `title` is always NULL here, so the `av_dict_set`
/// call is a no-op on the fresh chapter.
#[allow(clippy::single_match_else)] // literal Some/None chapter lookup
fn avpriv_new_chapter(
    ctx: &mut AVFormatContext,
    chapter_ids_monotonic: &mut bool,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
) -> Option<usize> {
    if end != AV_NOPTS_VALUE && start > end {
        av_log(
            None,
            AV_LOG_ERROR,
            &format!("Chapter end time {end} before start {start}\n"),
        );
        return None;
    }

    let mut chapter: Option<usize> = None;
    if ctx.chapters.is_empty() {
        *chapter_ids_monotonic = true;
    } else if !*chapter_ids_monotonic || ctx.chapters[ctx.chapters.len() - 1].id >= id {
        // The C loop does not break: the last match wins.
        chapter = ctx.chapters.iter().rposition(|c| c.id == id);
        if chapter.is_none() {
            *chapter_ids_monotonic = false;
        }
    }

    let idx = match chapter {
        Some(i) => i,
        None => {
            ctx.chapters.push(AVChapter::default());
            ctx.chapters.len() - 1
        }
    };
    dict_set_list(&mut ctx.chapters[idx].metadata, "title", None);
    let ch = &mut ctx.chapters[idx];
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

/// `read_chapter()` (ffmetadec.c): read one `[CHAPTER]` block with the
/// fixed-buffer `get_line` reader. `id` is `s->nb_chapters` (the C call).
#[allow(clippy::single_match_else)] // literal sscanf ret <= 0 / else branches
fn read_chapter(
    ctx: &mut AVFormatContext,
    io: &mut EofErrorTracked<'_>,
    chapter_ids_monotonic: &mut bool,
    id: i64,
) -> Option<usize> {
    let mut line = [0u8; 256];
    let mut tb = AVRational::new(1, 1_000_000_000);

    get_line(io, &mut line);

    if sscanf_timebase(c_str(&line), &mut tb.num, &mut tb.den) {
        get_line(io, &mut line);
    }
    let start = match sscanf_i64(c_str(&line), b"START=") {
        Some(v) => {
            get_line(io, &mut line);
            v
        }
        None => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Expected chapter start timestamp, found {}.\n",
                    String::from_utf8_lossy(c_str(&line))
                ),
            );
            if !ctx.chapters.is_empty()
                && ctx.chapters[ctx.chapters.len() - 1].end != AV_NOPTS_VALUE
            {
                ctx.chapters[ctx.chapters.len() - 1].end
            } else {
                0
            }
        }
    };

    let end = match sscanf_i64(c_str(&line), b"END=") {
        Some(v) => v,
        None => {
            av_log(
                None,
                AV_LOG_ERROR,
                &format!(
                    "Expected chapter end timestamp, found {}.\n",
                    String::from_utf8_lossy(c_str(&line))
                ),
            );
            AV_NOPTS_VALUE
        }
    };

    avpriv_new_chapter(ctx, chapter_ids_monotonic, id, tb, start, end)
}

// ---------------------------------------------------------------------------
// FFmetadata demuxer
// ---------------------------------------------------------------------------

/// `ff_ffmetadata_demuxer` (ffmetadec.c).
#[derive(Debug, Default)]
pub struct FfmetaDemuxer {
    /// C `AVIOContext.eof_reached` (sticky until a successful seek).
    eof: bool,
    /// C `AVIOContext.error` (set by a failed read).
    error: i32,
    /// C `FormatContextInternal.chapter_ids_monotonic`.
    chapter_ids_monotonic: bool,
}

impl FfmetaDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::cast_possible_wrap, clippy::single_match_else)] // nb_chapters is small; literal Some/None
    fn read_header_impl(
        ctx: &mut AVFormatContext,
        io: &mut EofErrorTracked<'_>,
        chapter_ids_monotonic: &mut bool,
    ) -> Result<(), i32> {
        // avformat_open_input sets s->iformat before read_header; model that
        // by publishing the format identity up front.
        ctx.format_name = "ffmetadata".to_string();
        ctx.format_long_name = "FFmpeg metadata in text".to_string();

        let mut bp = AVBPrint::default();
        bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);

        let mut target = MetaTarget::Format;
        while !io.avio_eof() {
            get_bprint_line(io, &mut bp);

            let bytes = bp.as_bytes();
            if bytes == ID_STREAM {
                let st = ctx.new_stream();
                st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
                st.codecpar.codec_id = AV_CODEC_ID_FFMETADATA;
                target = MetaTarget::Stream(ctx.streams.len() - 1);
            } else if bytes == ID_CHAPTER {
                let id = ctx.chapters.len() as i64;
                match read_chapter(ctx, io, chapter_ids_monotonic, id) {
                    Some(idx) => target = MetaTarget::Chapter(idx),
                    None => {
                        bp.av_bprint_finalize(None);
                        return Err(AVERROR_ENOMEM);
                    }
                }
            } else {
                read_tag_line(bytes, ctx, target);
            }
        }

        bp.av_bprint_finalize(None);

        ctx.start_time = 0;
        if let Some(last) = ctx.chapters.last() {
            let (end, tb) = (last.end, last.time_base);
            ctx.duration = av_rescale_q(end, tb, AV_TIME_BASE_Q);
        }
        Ok(())
    }
}

impl InputFormat for FfmetaDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "ffmetadata"
    }

    fn long_name(&self) -> &'static str {
        "FFmpeg metadata in text"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        let mut eof = self.eof;
        let mut error = self.error;
        let mut monotonic = self.chapter_ids_monotonic;
        let res = {
            let mut pb = EofErrorTracked::new(io, &mut eof, &mut error);
            Self::read_header_impl(ctx, &mut pb, &mut monotonic)
        };
        self.eof = eof;
        self.error = error;
        self.chapter_ids_monotonic = monotonic;
        res
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ffmetadec.c: return AVERROR_EOF; the format owns no packets.
        Err(AVERROR_EOF)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn demux(data: &[u8]) -> (AVFormatContext, Result<(), i32>) {
        let mut ctx = AVFormatContext::new("in.ffmeta");
        let mut io = MemoryIo::from_slice(data);
        let mut demux = FfmetaDemuxer::new();
        let res = demux.read_header(&mut ctx, &mut io);
        (ctx, res)
    }

    #[test]
    fn probe_signature() {
        assert_eq!(probe_bytes(b";FFMETADATA1\n"), AVPROBE_SCORE_MAX);
        assert_eq!(probe_bytes(b";FFMETADATA"), AVPROBE_SCORE_MAX);
        assert_eq!(probe_bytes(b";FFMETADATA1title=x"), AVPROBE_SCORE_MAX);
        assert_eq!(probe_bytes(b";FFMETA"), 0);
        assert_eq!(probe_bytes(b""), 0);
        assert_eq!(probe_bytes(b"\xef\xbb\xbf;FFMETADATA1"), 0);
    }

    #[test]
    fn unescape_cases() {
        assert_eq!(unescape(b"abc"), b"abc");
        assert_eq!(unescape(b"a\\b"), b"ab");
        assert_eq!(unescape(b"a\\\\b"), b"a\\b");
        assert_eq!(unescape(b"a\\"), b"a\0");
        assert_eq!(unescape(b""), b"");
        assert_eq!(unescape(b"\\\\"), b"\\");
    }

    #[test]
    fn read_tag_cases() {
        assert_eq!(
            read_tag(b"a=b").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"a".to_vec(), b"b".to_vec()))
        );
        // first unescaped '=' splits; later '=' are data
        assert_eq!(
            read_tag(b"a=b=c").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"a".to_vec(), b"b=c".to_vec()))
        );
        // escaped '=' does not split
        assert_eq!(
            read_tag(b"a\\=b=c").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"a=b".to_vec(), b"c".to_vec()))
        );
        assert_eq!(read_tag(b"noequals"), None);
        assert_eq!(read_tag(b""), None);
        assert_eq!(
            read_tag(b"=v").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"".to_vec(), b"v".to_vec()))
        );
        assert_eq!(
            read_tag(b"k=").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"k".to_vec(), b"".to_vec()))
        );
        // trailing backslash: the escaped NUL terminates the value
        assert_eq!(
            read_tag(b"a=b\\").map(|(k, v)| (c_str(&k).to_vec(), c_str(&v).to_vec())),
            Some((b"a".to_vec(), b"b".to_vec()))
        );
    }

    #[test]
    fn sscanf_timebase_cases() {
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(sscanf_timebase(b"TIMEBASE=1/1000", &mut num, &mut den));
        assert_eq!((num, den), (1, 1000));
        // partial: numerator only, den untouched
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(sscanf_timebase(b"TIMEBASE=5", &mut num, &mut den));
        assert_eq!((num, den), (5, 1_000_000_000));
        // trailing slash: numerator only
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(sscanf_timebase(b"TIMEBASE=5/", &mut num, &mut den));
        assert_eq!((num, den), (5, 1_000_000_000));
        // no numerator: false, both untouched
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(!sscanf_timebase(b"TIMEBASE=/5", &mut num, &mut den));
        assert_eq!((num, den), (1, 1_000_000_000));
        // literal must match byte-exactly (no leading whitespace)
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(!sscanf_timebase(b" TIMEBASE=1/1000", &mut num, &mut den));
        // %d skips whitespace, literals do not
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(sscanf_timebase(b"TIMEBASE= 1 / 1000", &mut num, &mut den));
        assert_eq!((num, den), (1, 1_000_000_000));
        // signs and trailing garbage
        let mut num = 1i32;
        let mut den = 1_000_000_000i32;
        assert!(sscanf_timebase(b"TIMEBASE=-1/1000x", &mut num, &mut den));
        assert_eq!((num, den), (-1, 1000));
    }

    #[test]
    fn sscanf_i64_cases() {
        assert_eq!(sscanf_i64(b"START=0", b"START="), Some(0));
        assert_eq!(sscanf_i64(b"START=-100", b"START="), Some(-100));
        assert_eq!(sscanf_i64(b"START=+50", b"START="), Some(50));
        assert_eq!(sscanf_i64(b"START=  50  ", b"START="), Some(50));
        assert_eq!(sscanf_i64(b"START=0x10", b"START="), Some(0));
        assert_eq!(sscanf_i64(b"START=0abc", b"START="), Some(0));
        assert_eq!(sscanf_i64(b"START=", b"START="), None);
        assert_eq!(sscanf_i64(b"START=abc", b"START="), None);
        assert_eq!(sscanf_i64(b"END=100", b"START="), None);
        assert_eq!(sscanf_i64(b"", b"START="), None);
    }

    #[test]
    fn get_line_fixed_buffer() {
        // stops at '\n' only: '\r' is data
        let data = b"TIMEBASE=1/1000\r\nSTART=0\r\n";
        let mut io = MemoryIo::from_slice(data);
        let mut eof = false;
        let mut error = 0;
        let mut line = [0u8; 256];
        {
            let mut pb = EofErrorTracked::new(&mut io, &mut eof, &mut error);
            get_line(&mut pb, &mut line);
            assert_eq!(c_str(&line), b"TIMEBASE=1/1000\r");
            get_line(&mut pb, &mut line);
            assert_eq!(c_str(&line), b"START=0\r");
        }
        // comment/empty lines are skipped
        let data = b";comment\n#hash\n\nSTART=0\n";
        let mut io = MemoryIo::from_slice(data);
        let mut eof = false;
        let mut error = 0;
        let mut line = [0u8; 256];
        {
            let mut pb = EofErrorTracked::new(&mut io, &mut eof, &mut error);
            get_line(&mut pb, &mut line);
            assert_eq!(c_str(&line), b"START=0");
        }
        // truncation at 255 bytes
        let mut data = b"START=".to_vec();
        data.extend(std::iter::repeat_n(b' ', 300));
        data.extend_from_slice(b"7\n");
        let mut io = MemoryIo::from_slice(&data);
        let mut eof = false;
        let mut error = 0;
        let mut line = [0u8; 256];
        {
            let mut pb = EofErrorTracked::new(&mut io, &mut eof, &mut error);
            get_line(&mut pb, &mut line);
            assert_eq!(line.len(), 256);
            assert_eq!(c_str(&line).len(), 255);
            assert!(c_str(&line).starts_with(b"START="));
        }
        // escaped newline is data
        let data = b"a\\\nb\n";
        let mut io = MemoryIo::from_slice(data);
        let mut eof = false;
        let mut error = 0;
        let mut line = [0u8; 256];
        {
            let mut pb = EofErrorTracked::new(&mut io, &mut eof, &mut error);
            get_line(&mut pb, &mut line);
            assert_eq!(c_str(&line), b"a\\\nb");
        }
    }

    #[test]
    fn read_line_to_bprint_escaped_cases() {
        fn read(data: &[u8]) -> (Vec<u8>, bool) {
            let mut io = MemoryIo::from_slice(data);
            let mut eof = false;
            let mut error = 0;
            let mut bp = AVBPrint::default();
            bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
            let res = {
                let mut pb = EofErrorTracked::new(&mut io, &mut eof, &mut error);
                read_line_to_bprint_escaped(&mut pb, &mut bp)
            };
            let _ = res;
            (bp.as_bytes().to_vec(), eof)
        }
        assert_eq!(read(b"abc\n").0, b"abc");
        assert_eq!(read(b"abc\r\n").0, b"abc");
        assert_eq!(read(b"abc\r").0, b"abc");
        assert_eq!(read(b"abc").0, b"abc");
        // escaped terminator is data
        assert_eq!(read(b"a\\\nb\n").0, b"a\\\nb");
        // CRLF lookahead is seeked back
        assert_eq!(read(b"a\rb\n").0, b"a");
        // NUL terminates the line
        assert_eq!(read(b"a\0b\n").0, b"a");
        // long line > 1024 bytes is chunked
        let long = vec![b'x'; 3000];
        let mut data = long.clone();
        data.push(b'\n');
        assert_eq!(read(&data).0, long);
    }

    #[test]
    fn dict_set_list_overwrite_order() {
        let mut meta: Vec<(String, String)> = Vec::new();
        for (k, v) in [("a", "1"), ("b", "2"), ("A", "3"), ("c", "4"), ("b", "5")] {
            dict_set_list(&mut meta, k, Some(v));
        }
        assert_eq!(
            meta,
            vec![
                ("c".to_string(), "4".to_string()),
                ("A".to_string(), "3".to_string()),
                ("b".to_string(), "5".to_string()),
            ]
        );
        // removal
        dict_set_list(&mut meta, "A", None);
        assert_eq!(
            meta,
            vec![
                ("c".to_string(), "4".to_string()),
                ("b".to_string(), "5".to_string()),
            ]
        );
    }

    #[test]
    fn demuxer_basic() {
        let data = b";FFMETADATA1\ntitle=Hello\n[STREAM]\nid=0\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=500\ntitle=C1\n";
        let (ctx, res) = demux(data);
        res.unwrap();
        assert_eq!(ctx.format_name, "ffmetadata");
        assert_eq!(ctx.format_long_name, "FFmpeg metadata in text");
        assert_eq!(ctx.start_time, 0);
        assert_eq!(ctx.duration, 500_000);
        assert_eq!(ctx.streams.len(), 1);
        assert_eq!(ctx.streams[0].codecpar.codec_type, AVMEDIA_TYPE_DATA);
        assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_FFMETADATA);
        assert_eq!(ctx.streams[0].metadata, vec![("id".to_string(), "0".to_string())]);
        assert_eq!(ctx.chapters.len(), 1);
        let ch = &ctx.chapters[0];
        assert_eq!(ch.id, 0);
        assert_eq!(ch.time_base, AVRational::new(1, 1000));
        assert_eq!(ch.start, 0);
        assert_eq!(ch.end, 500);
        assert_eq!(ch.metadata, vec![("title".to_string(), "C1".to_string())]);
        // format metadata
        let fmt = ctx.metadata.as_ref().unwrap();
        assert_eq!(fmt.entries()[0].key, "title");
        assert_eq!(fmt.entries()[0].value.as_deref(), Some("Hello"));
    }

    #[test]
    fn demuxer_no_packets() {
        let (mut ctx, res) = demux(b";FFMETADATA1\n");
        res.unwrap();
        let mut io = MemoryIo::from_slice(b";FFMETADATA1\n");
        let mut demux = FfmetaDemuxer::new();
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn demuxer_start_after_end_is_enomem() {
        let data = b";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=500\nEND=100\n";
        let (ctx, res) = demux(data);
        assert_eq!(res, Err(AVERROR_ENOMEM));
        assert_eq!(ctx.chapters.len(), 0);
    }

    #[test]
    fn demuxer_missing_end_is_nopts() {
        let data = b";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\n";
        let (ctx, res) = demux(data);
        res.unwrap();
        assert_eq!(ctx.chapters.len(), 1);
        assert_eq!(ctx.chapters[0].end, AV_NOPTS_VALUE);
        // duration = av_rescale_q(NOPTS, 1/1000, 1/1e6) overflows to NOPTS
        assert_eq!(ctx.duration, AV_NOPTS_VALUE);
    }
}
