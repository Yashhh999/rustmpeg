#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::manual_range_contains)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::must_use_candidate)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::ptr_arg)]
#![allow(clippy::unreadable_literal)]
#![allow(clippy::uninlined_format_args)]
//! Per-frame QP-offset file parser: literal port of
//! `libavcodec/qpfile_parser.c` (FFmpeg master, commit `90b56f64`,
//! "avcodec/libaomenc: add a qpfile option", 2026-11-08).
//!
//! # Source note
//!
//! The task names release/9.1, but `libavcodec/qpfile_parser.c` does **not**
//! exist on that branch (verified against the GitHub contents and commits
//! APIs: the path has no commits reachable from `release/9.1`). The file was
//! added to `master` after the 9.1 branch and this port tracks the single
//! upstream revision of it (the file has exactly one commit on master).
//!
//! # Format
//!
//! ASCII text, one logical record per frame:
//!
//! ```text
//! <frame_idx> <I|P|B> <baseline_qp>
//! <delta_0_0> <delta_0_1> ... <delta_0_(bw-1)>
//! ...
//! ```
//!
//! Lines are read with `fgetc()`, not POSIX `getline()`. Frame indices are
//! 0-based, strictly increasing, at most `UINT_MAX`; a file holds at most
//! `1 << 20` records. Each header is followed by zero or more rows of
//! whitespace-separated integer offsets (one line per 16x16 block row),
//! clipped to -12..12 and stored as `int8_t`. Blank lines, lines starting
//! with `#`, trailing blanks and CRLF line ends are accepted; a NUL byte, a
//! line longer than 1 MiB, or text after the last value of a line is
//! refused.
//!
//! # Rust model
//!
//! * `FFQpFile`/`FFQpFrame` mirror the C structs. `block_offsets` is
//!   `Option<Vec<i8>>` (`None` models the C `NULL` "cleared map" state).
//! * `FFQpFile::frames` keeps the C allocation shape: `frames.len()` is the
//!   allocated capacity (initially 16, doubled on demand) and is always
//!   `>= frame_count`; entries at index `>= frame_count` are zeroed and must
//!   be ignored, exactly like the unused tail of the C `av_calloc` array.
//! * Allocation failure is modelled with `Vec::try_reserve_exact`, returning
//!   `AVERROR(ENOMEM)` exactly where C returns it (`av_calloc`,
//!   `av_realloc_array`, `av_memdup`, `av_realloc`).
//! * `void *log_ctx` is `Option<&OptObject>`; `av_log()` receives an
//!   already-formatted message (Rust has no C varargs).
//! * `strtoll(s, &end, 10)` is ported by hand (see [`parse_int64`]).
//!
//! # Documented limits
//!
//! * The C null checks (`!path`, `!out`, `!qpf`, `!qf`) are unreachable:
//!   Rust references cannot be null. `ff_qpfile_load` documents the C
//!   `memset(out, 0, ...)` as `*out = FFQpFile::default()` (which drops any
//!   previous contents instead of leaking them).
//! * `ff_qpfile_load` maps `File::open` errors through [`os_error_to_errno`]
//!   (the UCRT Win32-code → errno remapping, so `AVERROR(errno ? errno :
//!   ENOENT)` is bit-exact on Windows; on non-Windows the raw OS error
//!   already is the errno). Codes outside the UCRT table fall through
//!   unchanged, and UCRT-internal filename validation (e.g. an empty path)
//!   can still differ from `_wfopen`.
//! * `qpfile_histogram` ignores values outside -12..12 instead of writing
//!   out of bounds (C undefined behaviour; the public contract requires
//!   in-range values, and the parser only produces in-range values).
//! * `ff_qpfile_palette`/`ff_qpfile_segment_lut`/`ff_qpfile_segment_values`
//!   require `seg_values`/`lut` to hold at least `max_segments`/25/`n`
//!   elements and `vals` at least `n` elements (C reads past the end
//!   otherwise); a violated precondition panics via slice indexing.
//! * `ff_qpfile_nearest_segment` uses wrapping arithmetic for the
//!   `FFABS(v - seg_values[i])` difference (C signed overflow is UB; the
//!   practical two's-complement result is reproduced).
//! * `av_err2str` text comes from `rustmpeg-util`'s POSIX table, which
//!   matches the C `strerror` on the Windows UCRT (the local oracle) for
//!   every errno this parser can produce. On glibc the ERANGE string differs
//!   ("Numerical result out of range" vs "Result too large"); this only
//!   affects `av_log` text, never return codes or parsed data.

use std::fs::File;
use std::io::{BufReader, Read};

use rustmpeg_util::av_clip64;
use rustmpeg_util::error::{av_err2str, averror};
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::opt::OptObject;

/// `QPFILE_MAX_FRAMES` (`1u << 20`): maximum number of frame records.
const QPFILE_MAX_FRAMES: u32 = 1 << 20;
/// `QPFILE_MAX_BLOCKS_PER_DIM` (`1u << 14`): maximum tokens per row / rows.
const QPFILE_MAX_BLOCKS_PER_DIM: u32 = 1 << 14;
/// `QPFILE_MAX_LINE_BYTES` (`1u << 20`): maximum line length in bytes.
const QPFILE_MAX_LINE_BYTES: usize = 1 << 20;

/// `QPFILE_DELTA_MIN` (`-12`): minimum clamped QP delta.
pub const QPFILE_DELTA_MIN: i32 = -12;
/// `QPFILE_DELTA_MAX` (`12`): maximum clamped QP delta.
pub const QPFILE_DELTA_MAX: i32 = 12;
/// `QPFILE_LUT_SIZE` (`QPFILE_DELTA_MAX - QPFILE_DELTA_MIN + 1` = 25).
pub const QPFILE_LUT_SIZE: usize = (QPFILE_DELTA_MAX - QPFILE_DELTA_MIN + 1) as usize;

// POSIX errno values (identical on Linux and the Windows UCRT).
const EINVAL: i32 = 22;
const ENOENT: i32 = 2;
const ERANGE: i32 = 34;
const ENOMEM: i32 = 12;
const EIO: i32 = 5;

/// `FFQpFrame`: one frame record. Mirrors the C struct field for field.
///
/// `block_offsets` is `None` when the record carries no offset map (header
/// only, or a "clearing" record), which is the C `NULL` pointer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FFQpFrame {
    /// `unsigned int frame_index`
    pub frame_index: u32,
    /// `int8_t *block_offsets` (`NULL` when there is no map).
    pub block_offsets: Option<Vec<i8>>,
    /// `unsigned int block_cols`
    pub block_cols: u32,
    /// `unsigned int block_rows`
    pub block_rows: u32,
}

/// `FFQpFile`: the parsed QP-offset file. Mirrors the C struct.
///
/// `frames.len()` is the allocated capacity (the C `av_calloc` array size,
/// initially 16 and doubled on demand) and is always `>= frame_count`;
/// entries at index `>= frame_count` are zeroed and must be ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FFQpFile {
    /// `FFQpFrame *frames`
    pub frames: Vec<FFQpFrame>,
    /// `unsigned int frame_count`
    pub frame_count: u32,
    /// `unsigned int block_cols`
    pub block_cols: u32,
    /// `unsigned int block_rows`
    pub block_rows: u32,
}

/// `*p` for a C `const char *` over `s`: the byte at `i`, or `0` (the C NUL
/// terminator) when `i` is past the end of the slice.
#[inline]
fn byte_at(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

/// `av_isdigit(c)` from `libavutil/avstring.h` (`c >= '0' && c <= '9'`).
/// Equivalent to the C macro for every byte value: only ASCII digits match.
#[inline]
fn av_isdigit(c: u8) -> bool {
    c >= b'0' && c <= b'9'
}

/// Parse a base-10 64-bit integer from a string, returning 0 or an error
/// code. Port of `parse_int64()` + `strtoll(s, end, 10)`.
///
/// `s` is the whole line and `start` the offset of the substring (C passes
/// `s` directly). On success `*end_out` receives the offset just past the
/// last digit and `*val` the parsed value. On failure the C code leaves
/// `*out` untouched, which is reproduced here.
///
/// `strtoll` semantics reproduced bit-exactly (verified against the C UCRT
/// and glibc): leading C-locale whitespace (`' '`, `\t`, `\n`, `\v`, `\f`,
/// `\r`) is skipped, an optional `+`/`-` sign is consumed, and the digits
/// are accumulated. With no digits, `*end_out` is reset to `start` (C stores
/// the original `nptr`) and `AVERROR(EINVAL)` is returned. On magnitude
/// overflow the value saturates to `i64::MIN`/`i64::MAX` and
/// `AVERROR(ERANGE)` is returned; `-9223372036854775808` is exact (no
/// ERANGE).
fn parse_int64(s: &[u8], start: usize, end_out: &mut usize, val: &mut i64) -> i32 {
    let mut i = start;
    // strtoll: skip leading whitespace (C isspace, C locale).
    while matches!(byte_at(s, i), b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if matches!(byte_at(s, i), b'+' | b'-') {
        neg = byte_at(s, i) == b'-';
        i += 1;
    }
    let digits_start = i;
    let mut mag: u64 = 0;
    let mut overflow = false;
    while av_isdigit(byte_at(s, i)) {
        let d = u64::from(byte_at(s, i) - b'0');
        if !overflow {
            match mag.checked_mul(10).and_then(|m| m.checked_add(d)) {
                Some(m) => mag = m,
                None => overflow = true,
            }
        }
        i += 1;
    }
    if i == digits_start {
        // No conversion: strtoll stores nptr (the original start) in *end.
        *end_out = start;
        return averror(EINVAL);
    }
    *end_out = i;
    // strtoll saturates to the i64 range and sets ERANGE on overflow.
    let (v, erange) = if overflow {
        (if neg { i64::MIN } else { i64::MAX }, true)
    } else if neg {
        if mag > (i64::MAX as u64) + 1 {
            (i64::MIN, true)
        } else {
            ((mag as i64).wrapping_neg(), false)
        }
    } else if mag > i64::MAX as u64 {
        (i64::MAX, true)
    } else {
        (mag as i64, false)
    };
    if erange {
        return averror(ERANGE);
    }
    *val = v;
    0
}

/// Clamp a QP delta value to the allowed range, returning the clamped value.
fn clamp_offset(v: i64) -> i32 {
    av_clip64(v, i64::from(QPFILE_DELTA_MIN), i64::from(QPFILE_DELTA_MAX)) as i32
}

/// Skip spaces and tabs, returning the first other character's offset.
fn skip_blank(s: &[u8], start: usize) -> usize {
    let mut p = start;
    while byte_at(s, p) == b' ' || byte_at(s, p) == b'\t' {
        p += 1;
    }
    p
}

/// Test whether c is a frame type letter (I, P or B, any case).
fn is_frame_type(c: u8) -> bool {
    c != 0 && matches!(c, b'I' | b'P' | b'B' | b'i' | b'p' | b'b')
}

/// Test whether a line matches the frame header format.
fn looks_like_header(line: &[u8]) -> bool {
    let mut p = skip_blank(line, 0);

    if !av_isdigit(byte_at(line, p)) {
        return false;
    }
    while av_isdigit(byte_at(line, p)) {
        p += 1;
    }
    is_frame_type(byte_at(line, skip_blank(line, p)))
}

/// Return true if `s[start..]` contains only whitespace (`' '`, `\t`, `\r`,
/// `\n`) up to the C NUL terminator.
fn only_space(s: &[u8], start: usize) -> bool {
    let mut p = start;
    loop {
        let c = byte_at(s, p);
        if c == 0 {
            return true;
        }
        if c != b' ' && c != b'\t' && c != b'\r' && c != b'\n' {
            return false;
        }
        p += 1;
    }
}

/// Parse a frame header line into an FFQpFrame, returning 0 or an error code.
fn parse_header(line: &[u8], f: &mut FFQpFrame) -> i32 {
    let mut p = 0usize;
    let mut idx = 0i64;
    let mut qp = 0i64;

    let err = parse_int64(line, 0, &mut p, &mut idx);
    if err < 0 {
        return err;
    }
    if idx < 0 || idx > u32::MAX as i64 {
        return averror(EINVAL);
    }
    let cur = skip_blank(line, p);
    if !is_frame_type(byte_at(line, cur)) {
        return averror(EINVAL);
    }
    let err = parse_int64(line, skip_blank(line, cur + 1), &mut p, &mut qp);
    if err < 0 {
        return err;
    }
    if qp < 0 || qp > 63 || !only_space(line, p) {
        return averror(EINVAL);
    }

    f.frame_index = idx as u32;
    f.block_offsets = None;
    f.block_cols = 0;
    f.block_rows = 0;
    0
}

/// Count whitespace-separated tokens on a line, returning the token count.
fn count_tokens(line: &[u8]) -> u32 {
    let mut n = 0u32;
    let mut in_tok = false;
    for &c in line {
        if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
            in_tok = false;
        } else if !in_tok {
            in_tok = true;
            n += 1;
            if n > QPFILE_MAX_BLOCKS_PER_DIM {
                return n;
            }
        }
    }
    n
}

/// Parse a row of clamped block QP deltas, returning 0 or a negative error.
fn parse_row(line: &[u8], row_out: &mut [i8], bw: usize) -> i32 {
    let mut cur = 0usize;
    for i in 0..bw {
        let mut p = cur;
        let mut v = 0i64;
        let err = parse_int64(line, cur, &mut p, &mut v);
        if err < 0 {
            return err;
        }
        row_out[i] = clamp_offset(v) as i8;
        cur = p;
        while byte_at(line, cur) == b' ' || byte_at(line, cur) == b'\t' {
            cur += 1;
        }
    }
    if !only_space(line, cur) {
        return averror(EINVAL);
    }
    0
}

/// Allocate the first line buffer, returning 0 or an error code.
fn qpfile_line_alloc(buf: &mut Vec<u8>, cap: &mut usize) -> i32 {
    if *cap != 0 && !buf.is_empty() {
        return 0;
    }
    *cap = 4096;
    // av_realloc(NULL, 4096); Vec::try_reserve_exact models the failure.
    if buf.try_reserve_exact(*cap).is_err() {
        return averror(ENOMEM);
    }
    buf.resize(*cap, 0);
    0
}

/// Grow the line buffer to fit one more byte and the terminator, returning
/// 0 or an error code.
fn qpfile_line_grow(buf: &mut Vec<u8>, cap: &mut usize, pos: usize) -> i32 {
    if pos + 1 < *cap {
        return 0;
    }
    // FFMIN((*cap) * 2u, (size_t)QPFILE_MAX_LINE_BYTES + 1). *cap is at most
    // QPFILE_MAX_LINE_BYTES + 1, so the doubling cannot overflow usize.
    let nc = (*cap * 2).min(QPFILE_MAX_LINE_BYTES + 1);
    // av_realloc(*buf, nc); the new bytes need not be zeroed (C realloc
    // leaves them uninitialized and they are always written before read).
    if nc > buf.len() {
        if buf.try_reserve_exact(nc - buf.len()).is_err() {
            return averror(ENOMEM);
        }
        buf.resize(nc, 0);
    }
    *cap = nc;
    0
}

/// End the line at end of file, setting out_len to -1 when nothing was read.
///
/// `ferror` is the C `ferror(fp)` state: the caller distinguishes a true EOF
/// from a read error, which C reports as `AVERROR(EIO)`.
fn qpfile_line_eof(buf: &mut Vec<u8>, pos: usize, out_len: &mut i64, ferror: bool) -> i32 {
    if ferror {
        return averror(EIO);
    }
    if pos == 0 {
        *out_len = -1;
        return 0;
    }
    buf[pos] = 0;
    *out_len = pos as i64;
    0
}

/// Portable line reader (no POSIX getline dependency).
fn qpfile_getline(
    buf: &mut Vec<u8>,
    cap: &mut usize,
    fp: &mut BufReader<File>,
    out_len: &mut i64,
) -> i32 {
    let mut pos = 0usize;
    let ret = qpfile_line_alloc(buf, cap);

    if ret < 0 {
        return ret;
    }
    loop {
        let ret = qpfile_line_grow(buf, cap, pos);
        if ret < 0 {
            return ret;
        }
        // fgetc(fp): Ok(Some(b)) is a byte 0..255 (including NUL),
        // Ok(None) is EOF, Err is EOF with ferror(fp) set.
        let mut byte = [0u8; 1];
        let c = match fp.read(&mut byte) {
            Ok(0) => return qpfile_line_eof(buf, pos, out_len, false),
            Ok(_) => byte[0],
            Err(_) => return qpfile_line_eof(buf, pos, out_len, true),
        };
        if c == 0 || pos >= QPFILE_MAX_LINE_BYTES {
            return averror(EINVAL);
        }
        buf[pos] = c;
        pos += 1;
        if c == b'\n' {
            buf[pos] = 0;
            *out_len = pos as i64;
            return 0;
        }
    }
}

/// `QpLoadState`: per-load parser state. `cur_frame` is the index of
/// `st.cur_frame` into `FFQpFile::frames` (`None` models the C `NULL`).
struct QpLoadState<'a> {
    log_ctx: Option<&'a OptObject>,
    bw: u32,
    bh: u32,
    cap_frames: u32,
    row_count: u32,
    line_number: u32,
    row_buf: Vec<i8>,
    cur_frame: Option<usize>,
}

/// Finalise the current frame's block buffer, returning 0 or an error code.
fn qpfile_finish_frame(out: &mut FFQpFile, st: &mut QpLoadState) -> i32 {
    let Some(fi) = st.cur_frame else {
        return 0;
    };
    if st.row_count > 0 {
        if st.bw == 0 {
            st.bw = out.frames[fi].block_cols;
            st.bh = st.row_count;
        } else if st.row_count != st.bh {
            return averror(EINVAL);
        }
        // av_memdup(st->row_buf, (size_t)st->bh * st->bw * sizeof(*st->row_buf)).
        // Invariant: st.row_buf.len() == st.row_count * this_bw == bh * bw
        // (every row was written since the last realloc), so the slice is
        // always in bounds.
        let size = st.bh as usize * st.bw as usize;
        let mut offs: Vec<i8> = Vec::new();
        if offs.try_reserve_exact(size).is_err() {
            return averror(ENOMEM);
        }
        offs.extend_from_slice(&st.row_buf[..size]);
        let f = &mut out.frames[fi];
        f.block_offsets = Some(offs);
        f.block_rows = st.bh;
        f.block_cols = st.bw;
    }
    0
}

/// Append a new frame from a header line, returning 0 or a negative error.
fn qpfile_add_header(out: &mut FFQpFile, st: &mut QpLoadState, line: &[u8]) -> i32 {
    let ret = qpfile_finish_frame(out, st);

    if ret < 0 {
        return ret;
    }
    if out.frame_count == st.cap_frames {
        let nc = st.cap_frames * 2;
        if nc > QPFILE_MAX_FRAMES {
            return averror(EINVAL);
        }
        // av_realloc_array(out->frames, nc, sizeof(*nf)) +
        // memset(nf + st->cap_frames, 0, (nc - st->cap_frames) * sizeof(*nf)).
        if out
            .frames
            .try_reserve_exact((nc - out.frames.len() as u32) as usize)
            .is_err()
        {
            return averror(ENOMEM);
        }
        out.frames.resize(nc as usize, FFQpFrame::default());
        st.cap_frames = nc;
    }
    let fi = out.frame_count as usize;
    st.cur_frame = Some(fi);
    let ret = parse_header(line, &mut out.frames[fi]);
    if ret < 0 {
        return ret;
    }
    if out.frame_count > 0 {
        let previous = out.frames[out.frame_count as usize - 1].frame_index;
        let current = out.frames[fi].frame_index;
        if current <= previous {
            av_log(
                st.log_ctx,
                AV_LOG_ERROR,
                &format!(
                    "qpfile: line {} frame index {} is not greater than previous index {}\n",
                    st.line_number, current, previous
                ),
            );
            return averror(EINVAL);
        }
    }
    out.frame_count += 1;
    st.row_count = 0;
    0
}

/// Set or check the frame's row width, returning 0 or an error code.
fn qpfile_set_row_width(out: &mut FFQpFile, st: &mut QpLoadState, tokens: u32) -> i32 {
    let fi = st.cur_frame.expect("cur_frame checked by caller");
    if tokens > QPFILE_MAX_BLOCKS_PER_DIM {
        return averror(EINVAL);
    }
    let f = &mut out.frames[fi];
    if f.block_cols == 0 {
        f.block_cols = tokens;
        if st.bw != 0 && tokens != st.bw {
            return averror(EINVAL);
        }
    } else if tokens != f.block_cols {
        return averror(EINVAL);
    }
    0
}

/// Parse and append a block delta row to the frame, returning 0 or an error.
fn qpfile_add_row(out: &mut FFQpFile, st: &mut QpLoadState, line: &[u8]) -> i32 {
    if st.cur_frame.is_none() {
        return averror(EINVAL);
    }
    let tokens = count_tokens(line);
    if tokens == 0 {
        return 0;
    }
    let ret = qpfile_set_row_width(out, st, tokens);
    if ret < 0 {
        return ret;
    }
    let fi = st.cur_frame.expect("cur_frame checked above");
    let this_bw = out.frames[fi].block_cols;
    let needed = (st.row_count + 1) as usize * this_bw as usize;
    // av_realloc_array(st->row_buf, needed, sizeof(*st->row_buf)): grows or
    // shrinks (a new frame restarts at row 0, so needed can shrink; the
    // discarded tail is never read back before being rewritten).
    if needed > st.row_buf.len() && st.row_buf.try_reserve_exact(needed - st.row_buf.len()).is_err()
    {
        return averror(ENOMEM);
    }
    st.row_buf.resize(needed, 0);
    let start = st.row_count as usize * this_bw as usize;
    let ret = parse_row(line, &mut st.row_buf[start..], this_bw as usize);
    if ret < 0 {
        return ret;
    }
    st.row_count += 1;
    if st.row_count > QPFILE_MAX_BLOCKS_PER_DIM {
        return averror(EINVAL);
    }
    0
}

/// Log a line-level parser failure and return the error code.
fn qpfile_line_error(st: &QpLoadState, fmt_kind: &str, line: u32, err: i32) -> i32 {
    av_log(
        st.log_ctx,
        AV_LOG_ERROR,
        &format!("qpfile: {} line {}: {}\n", fmt_kind, line, av_err2str(err)),
    );
    err
}

/// Parse every frame header and row line in a file, returning 0 or an error.
fn qpfile_read_frames(
    fp: &mut BufReader<File>,
    out: &mut FFQpFile,
    st: &mut QpLoadState,
    line: &mut Vec<u8>,
    line_cap: &mut usize,
) -> i32 {
    let mut got = 0i64;

    loop {
        let ret = qpfile_getline(line, line_cap, fp, &mut got);
        if ret < 0 {
            return qpfile_line_error(st, "error reading", st.line_number + 1, ret);
        }
        if got < 0 {
            break;
        }
        st.line_number += 1;
        let l = &line[..got as usize];
        if only_space(l, 0) || byte_at(l, 0) == b'#' {
            continue;
        }
        let ret = if looks_like_header(l) {
            qpfile_add_header(out, st, l)
        } else {
            qpfile_add_row(out, st, l)
        };
        if ret < 0 {
            return qpfile_line_error(st, "invalid", st.line_number, ret);
        }
    }
    let ret = qpfile_finish_frame(out, st);
    if ret < 0 {
        return qpfile_line_error(st, "invalid last record ending at", st.line_number, ret);
    }
    0
}

/// Map an OS error code to the errno value the C `avpriv_fopen_utf8` /
/// `_wfopen` path would leave in `errno`, so `AVERROR(errno ? errno : ENOENT)`
/// is bit-exact across platforms.
///
/// On non-Windows, `io::Error::raw_os_error()` already *is* the POSIX errno
/// (identity). On Windows it is the raw Win32 error code, which the UCRT
/// remaps to an errno; this reproduces that remapping (the common cases were
/// verified against a C oracle built with the same UCRT). Codes not in the
/// UCRT table fall through unchanged.
fn os_error_to_errno(code: i32) -> i32 {
    if cfg!(windows) {
        match code {
            // ENOENT (2)
            1 | 2 | 3 | 15 => 2,
            // EACCES (13)
            5 | 16 | 32 | 33 => 13,
            // EBADF (9)
            6 => 9,
            // ENOMEM (12)
            8 => 12,
            // EROFS (30)
            19 => 30,
            // ENODEV (19)
            21 => 19,
            // ESPIPE (29)
            25 => 29,
            // EIO (5)
            29..=31 => 5,
            // EINVAL (22)
            87 | 123 => 22,
            // ENAMETOOLONG (36)
            111 | 206 => 36,
            // ENOSPC (28)
            112 => 28,
            // ENOTDIR (20)
            267 => 20,
            _ => code,
        }
    } else {
        code
    }
}

/// Load and parse a QP-offset file from disk into out.
///
/// C: `int ff_qpfile_load(void *log_ctx, const char *path, FFQpFile *out)`.
/// The C `!path`/`!out` null checks are unreachable (Rust references are
/// never null). The C `memset(out, 0, sizeof(*out))` is modelled as
/// `*out = FFQpFile::default()`; unlike C this drops (rather than leaks) any
/// previous contents of `*out`.
///
/// On success `out.frame_count`, `out.frames`, `out.block_cols` and
/// `out.block_rows` are populated. On failure `out` is reset by
/// [`ff_qpfile_free`] and the negative AVERROR code is returned.
pub fn ff_qpfile_load(log_ctx: Option<&OptObject>, path: &str, out: &mut FFQpFile) -> i32 {
    *out = FFQpFile::default();
    let mut st = QpLoadState {
        log_ctx,
        bw: 0,
        bh: 0,
        cap_frames: 16,
        row_count: 0,
        line_number: 0,
        row_buf: Vec::new(),
        cur_frame: None,
    };
    let mut line: Vec<u8> = Vec::new();
    let mut line_cap = 0usize;

    // avpriv_fopen_utf8(path, "rb"): Rust's File::open takes the UTF-8 path
    // directly (Windows wide-char open under the hood).
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            // C: AVERROR(errno ? errno : ENOENT).
            let errno = os_error_to_errno(e.raw_os_error().unwrap_or(0));
            let errno = if errno != 0 { errno } else { ENOENT };
            return averror(errno);
        }
    };
    let mut fp = BufReader::new(file);

    // av_calloc(st.cap_frames, sizeof(*out->frames)).
    let ret = {
        let mut frames: Vec<FFQpFrame> = Vec::new();
        if frames.try_reserve_exact(st.cap_frames as usize).is_err() {
            averror(ENOMEM)
        } else {
            frames.resize(st.cap_frames as usize, FFQpFrame::default());
            out.frames = frames;
            qpfile_read_frames(&mut fp, out, &mut st, &mut line, &mut line_cap)
        }
    };
    // av_freep(&st.row_buf) and av_free(line) happen at scope end.
    let mut ret = ret;
    if ret >= 0 {
        out.block_cols = st.bw;
        out.block_rows = st.bh;
        if out.frame_count == 0 {
            av_log(
                log_ctx,
                AV_LOG_ERROR,
                &format!("qpfile: {} holds no frame record.\n", path),
            );
            ret = averror(EINVAL);
        }
    }
    // fclose(fp) happens at scope end.
    if ret < 0 {
        ff_qpfile_free(out);
    }
    ret
}

/// Verify that the QP file grid matches the video macroblock dimensions.
///
/// C: `int ff_qpfile_check_grid(void *log_ctx, const char *encoder,
/// const FFQpFile *qf, int width, int height)`.
pub fn ff_qpfile_check_grid(
    log_ctx: Option<&OptObject>,
    encoder: &str,
    qf: &FFQpFile,
    width: i32,
    height: i32,
) -> i32 {
    // C: (unsigned)((width + 15) / 16) — signed division truncating toward
    // zero, then converted to unsigned. wrapping_add models the C int
    // overflow (UB, practically two's complement).
    let mbx = width.wrapping_add(15) / 16;
    let mby = height.wrapping_add(15) / 16;

    if qf.block_cols == 0 && qf.block_rows == 0 {
        return 0;
    }

    if qf.block_cols != mbx as u32 || qf.block_rows != mby as u32 {
        av_log(
            log_ctx,
            AV_LOG_ERROR,
            &format!(
                "{}: the qpfile has {}x{} blocks per frame, the {}x{} video has {}x{} macroblocks.\n",
                encoder, qf.block_cols, qf.block_rows, width, height, mbx, mby
            ),
        );
        return averror(EINVAL);
    }
    0
}

/// Free every frame's offset map and the frame array, and reset the counters.
///
/// C: `void ff_qpfile_free(FFQpFile *qpf)` (the `!qpf` check is unreachable).
pub fn ff_qpfile_free(qpf: &mut FFQpFile) {
    for f in qpf.frames.iter_mut().take(qpf.frame_count as usize) {
        f.block_offsets = None; // av_freep(&qpf->frames[i].block_offsets)
    }
    qpf.frames.clear(); // av_freep(&qpf->frames)
    qpf.frame_count = 0;
    qpf.block_cols = 0;
    qpf.block_rows = 0;
}

/// Look up the QP frame record matching or preceding the given frame index.
///
/// C: `const FFQpFrame *ff_qpfile_frame_for_index(const FFQpFile *qf,
/// unsigned frame_index)` — returns `None` for the C `NULL` (no record
/// with `frame_index <= target`).
pub fn ff_qpfile_frame_for_index(qf: &FFQpFile, frame_index: u32) -> Option<&FFQpFrame> {
    if qf.frame_count == 0 {
        return None;
    }
    let mut low = 0u32;
    let mut high = qf.frame_count;

    while low < high {
        let mid = low + (high - low) / 2;

        if qf.frames[mid as usize].frame_index <= frame_index {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    if low != 0 {
        Some(&qf.frames[low as usize - 1])
    } else {
        None
    }
}

/// Scan distinct offsets, their minimum, and their maximum into seen.
fn qpfile_histogram(
    vals: &[i8],
    n: usize,
    seen: &mut [u8; QPFILE_LUT_SIZE],
    min_off: &mut i32,
    max_off: &mut i32,
    distinct: &mut u32,
) {
    for &v in vals.iter().take(n) {
        let idx = v as i32 - QPFILE_DELTA_MIN;
        // C writes seen[vals[i] - QPFILE_DELTA_MIN] unconditionally (out of
        // bounds for out-of-range values, which is UB). The contract
        // requires in-range values; out-of-range ones are ignored here.
        if (0..QPFILE_LUT_SIZE as i32).contains(&idx) {
            seen[idx as usize] = 1;
        }
    }
    for v in QPFILE_DELTA_MIN..=QPFILE_DELTA_MAX {
        if seen[(v - QPFILE_DELTA_MIN) as usize] == 0 {
            continue;
        }
        *min_off = if v < *min_off { v } else { *min_off }; // FFMIN
        *max_off = v;
        *distinct += 1;
    }
}

/// Select a representative palette of up to max_segments QP offsets.
///
/// C: `unsigned ff_qpfile_palette(const int8_t *vals, size_t n,
/// int *seg_values, unsigned max_segments)`. `seg_values` must hold at least
/// `max_segments` elements. Values outside -12..12 are ignored (see
/// [`qpfile_histogram`]).
pub fn ff_qpfile_palette(
    vals: &[i8],
    n: usize,
    seg_values: &mut [i32],
    max_segments: u32,
) -> u32 {
    let mut seen = [0u8; QPFILE_LUT_SIZE];
    let mut min_off = QPFILE_DELTA_MAX;
    let mut max_off = QPFILE_DELTA_MIN;
    let mut distinct = 0u32;

    if n == 0 || max_segments < 2 {
        return 0;
    }
    qpfile_histogram(vals, n, &mut seen, &mut min_off, &mut max_off, &mut distinct);
    if distinct <= max_segments {
        let mut k = 0u32;

        for v in min_off..=max_off {
            if seen[(v - QPFILE_DELTA_MIN) as usize] != 0 {
                seg_values[k as usize] = v;
                k += 1;
            }
        }
        return k;
    }
    for i in 0..max_segments {
        // min_off + (int)((unsigned)(max_off - min_off) * i / (max_segments - 1u))
        // — the multiply is unsigned 32-bit and wraps exactly like C.
        let span = (max_off - min_off) as u32;
        seg_values[i as usize] =
            min_off + (span.wrapping_mul(i) / (max_segments - 1)) as i32;
    }
    max_segments
}

/// Fill seg_values with the palette of the frame's block offsets.
///
/// C: `unsigned ff_qpfile_segment_values(const FFQpFrame *qf,
/// int *seg_values, unsigned max_segments)` — 0 without offsets.
pub fn ff_qpfile_segment_values(
    qf: &FFQpFrame,
    seg_values: &mut [i32],
    max_segments: u32,
) -> u32 {
    let Some(offs) = &qf.block_offsets else {
        return 0;
    };
    if qf.block_cols == 0 || qf.block_rows == 0 {
        return 0;
    }
    ff_qpfile_palette(
        offs,
        qf.block_rows as usize * qf.block_cols as usize,
        seg_values,
        max_segments,
    )
}

/// Return the index of the segment value nearest v, the first one on a tie.
///
/// C: `unsigned ff_qpfile_nearest_segment(int v, const int *seg_values,
/// unsigned n_seg)` — iterates the first `n_seg` elements of `seg_values`.
pub fn ff_qpfile_nearest_segment(v: i32, seg_values: &[i32], n_seg: u32) -> u32 {
    let mut best_idx = 0u32;
    let mut best_dist = i32::MAX;

    for (i, &s) in seg_values.iter().take(n_seg as usize).enumerate() {
        // FFABS(v - seg_values[i]) with C signed-overflow UB replaced by
        // the practical two's-complement wrapping result.
        let d = v.wrapping_sub(s).wrapping_abs();

        if d < best_dist {
            best_dist = d;
            best_idx = i as u32;
        }
    }
    best_idx
}

/// Fill lut with the nearest segment index for each valid offset.
///
/// C: `void ff_qpfile_segment_lut(uint8_t *lut, const int *seg_values,
/// unsigned n_seg)` — `lut` must hold at least `QPFILE_LUT_SIZE` (25)
/// elements.
pub fn ff_qpfile_segment_lut(lut: &mut [u8], seg_values: &[i32], n_seg: u32) {
    for (i, v) in (QPFILE_DELTA_MIN..=QPFILE_DELTA_MAX).enumerate() {
        lut[i] = ff_qpfile_nearest_segment(v, seg_values, n_seg) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `parse_int64(s, 0, ...)` convenience wrapper: (ret, end, val).
    fn parse(s: &[u8]) -> (i32, usize, i64) {
        let mut end = 0usize;
        let mut val = 0i64;
        let ret = parse_int64(s, 0, &mut end, &mut val);
        (ret, end, val)
    }

    #[test]
    fn parse_int64_spot_checks() {
        // Plain digits; end past the last digit.
        assert_eq!(parse(b"123"), (0, 3, 123));
        // Leading C-locale whitespace skipped.
        assert_eq!(parse(b"  123"), (0, 5, 123));
        assert_eq!(parse(b"\t\n\x0B\x0C\r123"), (0, 8, 123));
        // Signs.
        assert_eq!(parse(b"-5"), (0, 2, -5));
        assert_eq!(parse(b"+5"), (0, 2, 5));
        // Trailing junk: end stops at the first non-digit.
        assert_eq!(parse(b"5abc"), (0, 1, 5));
        // Base 10: no hex or octal interpretation.
        assert_eq!(parse(b"0x10"), (0, 1, 0));
        assert_eq!(parse(b"010"), (0, 3, 10));
        // No conversion: end reset to the original start, EINVAL, val untouched.
        assert_eq!(parse(b""), (-22, 0, 0));
        assert_eq!(parse(b"   "), (-22, 0, 0));
        assert_eq!(parse(b"  abc"), (-22, 0, 0));
        assert_eq!(parse(b"-"), (-22, 0, 0));
        assert_eq!(parse(b"+"), (-22, 0, 0));
        assert_eq!(parse(b"  -  5"), (-22, 0, 0));
        // i64 boundaries (the magnitude 2^63 is exact for the negative case).
        assert_eq!(parse(b"9223372036854775807"), (0, 19, i64::MAX));
        assert_eq!(parse(b"-9223372036854775808"), (0, 20, i64::MIN));
        // Overflow: ERANGE, saturated value not written, end past all digits.
        assert_eq!(parse(b"9223372036854775808"), (-34, 19, 0));
        assert_eq!(parse(b"-9223372036854775809"), (-34, 20, 0));
        assert_eq!(parse(b"99999999999999999999999999"), (-34, 26, 0));
        assert_eq!(parse(b"-99999999999999999999999999"), (-34, 27, 0));
    }

    #[test]
    fn count_tokens_spot_checks() {
        assert_eq!(count_tokens(b""), 0);
        assert_eq!(count_tokens(b"   \t\r\n"), 0);
        assert_eq!(count_tokens(b"1 2 3\n"), 3);
        assert_eq!(count_tokens(b"1\t2\r3\n"), 3);
        // \v and \f are NOT token separators (only ' ', '\t', '\r', '\n').
        assert_eq!(count_tokens(b"1\x0B2"), 1);
        // Early return once n exceeds QPFILE_MAX_BLOCKS_PER_DIM.
        let many = b"1 ".repeat(QPFILE_MAX_BLOCKS_PER_DIM as usize + 1);
        assert_eq!(count_tokens(&many), QPFILE_MAX_BLOCKS_PER_DIM + 1);
    }

    #[test]
    fn looks_like_header_spot_checks() {
        assert!(looks_like_header(b"0 I 26"));
        assert!(looks_like_header(b"  4294967295 p 63"));
        assert!(looks_like_header(b"123\tb\t0"));
        assert!(!looks_like_header(b"0 X 26"));
        assert!(!looks_like_header(b"0 26"));
        assert!(!looks_like_header(b"I 26"));
        assert!(!looks_like_header(b""));
        assert!(!looks_like_header(b"   "));
        assert!(!looks_like_header(b"# comment"));
        // A row of numbers is not a header (no frame type letter).
        assert!(!looks_like_header(b"1 2"));
    }

    #[test]
    fn only_space_skip_blank_byte_at() {
        assert!(only_space(b"", 0));
        assert!(only_space(b"   \t\r\n", 0));
        assert!(!only_space(b"  x", 0));
        assert!(only_space(b"1 2   ", 3));
        assert_eq!(skip_blank(b"  \tabc", 0), 3);
        assert_eq!(skip_blank(b"abc", 0), 0);
        assert_eq!(skip_blank(b"", 0), 0);
        assert_eq!(byte_at(b"abc", 0), b'a');
        // Past the end models the C NUL terminator.
        assert_eq!(byte_at(b"abc", 3), 0);
        assert_eq!(byte_at(b"", 0), 0);
    }

    #[test]
    fn clamp_offset_and_frame_type() {
        assert_eq!(clamp_offset(-100), -12);
        assert_eq!(clamp_offset(100), 12);
        assert_eq!(clamp_offset(-12), -12);
        assert_eq!(clamp_offset(12), 12);
        assert_eq!(clamp_offset(0), 0);
        assert_eq!(clamp_offset(i64::MIN), -12);
        assert_eq!(clamp_offset(i64::MAX), 12);
        for &c in b"IPBipb" {
            assert!(is_frame_type(c));
        }
        for c in [0u8, b'X', b'1', b' ', 0x80] {
            assert!(!is_frame_type(c));
        }
        assert!(av_isdigit(b'0'));
        assert!(av_isdigit(b'9'));
        assert!(!av_isdigit(b'/'));
        assert!(!av_isdigit(b':'));
        assert!(!av_isdigit(0x80));
    }

    #[test]
    fn os_error_to_errno_mapping() {
        if cfg!(windows) {
            // UCRT Win32-code -> errno remapping (verified vs the C oracle).
            assert_eq!(os_error_to_errno(2), 2); // FILE_NOT_FOUND -> ENOENT
            assert_eq!(os_error_to_errno(3), 2); // PATH_NOT_FOUND -> ENOENT
            assert_eq!(os_error_to_errno(15), 2); // INVALID_DRIVE -> ENOENT
            assert_eq!(os_error_to_errno(5), 13); // ACCESS_DENIED -> EACCES
            assert_eq!(os_error_to_errno(32), 13); // SHARING_VIOLATION -> EACCES
            assert_eq!(os_error_to_errno(123), 22); // INVALID_NAME -> EINVAL
            assert_eq!(os_error_to_errno(267), 20); // DIRECTORY -> ENOTDIR
            assert_eq!(os_error_to_errno(29), 5); // WRITE_FAULT -> EIO
            assert_eq!(os_error_to_errno(8), 12); // NOT_ENOUGH_MEMORY -> ENOMEM
            assert_eq!(os_error_to_errno(9999), 9999); // fallthrough
        } else {
            // On non-Windows the raw OS error already is the errno.
            for code in [0, 2, 3, 5, 13, 22, 34, 9999] {
                assert_eq!(os_error_to_errno(code), code);
            }
        }
    }
}
