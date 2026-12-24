//! `libavformat/subfile.c` - the `subfile` protocol (`FFmpeg` release/9.1),
//! plus the `subfile,<sep>key<sep>val...<sep>:<url>` option-string parser
//! from `url_alloc_for_protocol()` (`libavformat/avio.c`).
//!
//! The `subfile` protocol exposes a byte range `[start, end)` of a slave
//! URL as if it were a standalone, seekable stream. It is the protocol that
//! makes subtitle/stream extraction like
//! `subfile,,start,153391104,end,268142592,,:/path/VIDEO_TS/VTS_03_1.VOB`
//! work. `end == 0` means "until the end of the slave".
//!
//! Ported literally:
//! - `SubfileContext` -> [`SubfileContext`] (`h`, `start`, `end`, `pos`);
//! - `subfile_options[]` -> [`subfile_option_class`] (`start`/`end`, both
//!   `AV_OPT_TYPE_INT64`, default 0, range `[0, INT64_MAX]`, decoding flag);
//! - `url_alloc_for_protocol()`'s `priv_data_class` option-string parsing ->
//!   [`parse_subfile_url`];
//! - `slave_seek()` -> [`slave_seek`];
//! - `subfile_open()` -> [`subfile_open`] / [`subfile_open_with_whitelist`];
//! - `subfile_close()` -> [`subfile_close`];
//! - `subfile_read()` -> [`subfile_read`];
//! - `subfile_seek()` -> [`subfile_seek`].
//!
//! # Rust model
//!
//! * `URLContext` private data in `rustmpeg-format-core` is the closed
//!   `URLPrivData` enum (no `SubfileContext` variant), so the protocol cannot
//!   be plugged into `url::UrlProtocolRegistry` and is not exposed as a
//!   `URLProtocol` table entry (the same limit documented by
//!   `rustmpeg-format-core::data_uri`). The protocol state lives in
//!   [`SubfileContext`], whose slave is a real `rustmpeg-format-core`
//!   [`URLContext`] opened through `ffurl_open_whitelist()`; it implements
//!   [`AvioRead`] so it can be fed directly to every demuxer in this crate.
//! * `SubfileContext.slave` is a `RefCell<Option<URLContext>>` because
//!   [`AvioRead::avio_size`] takes `&self` while the C `ffurl_seek` call
//!   needs `&mut URLContext`.
//! * The `AVOption` string values are parsed by the ported `av_opt_set()`
//!   (rustmpeg-util/src/opt.rs), so expressions and `0x` prefixes behave
//!   exactly like the C option parser. Unknown keys, out-of-range values,
//!   malformed option strings and `end <= start` all return
//!   `AVERROR(EINVAL)`.
//! * `av_log()` diagnostics (`"end before start"`, `"Key '%s' not found."`,
//!   `"Error parsing options string %s"`, `"Impossible to seek in file"`)
//!   are not emitted: this crate has no log context.
//! * `subfile_seek()`'s `default: av_assert0(0)` would abort the process;
//!   the port returns `AVERROR(EINVAL)` instead.
//! * Out-of-bounds C reads in the option parser (only reachable with a
//!   truncated `"subfile,"` URL whose separator is the terminating NUL) are
//!   modeled deterministically as "not found" and return `AVERROR(EINVAL)`.

use std::cell::RefCell;
use std::sync::Arc;

use rustmpeg_format_core::avio::{AVIO_FLAG_WRITE, AVSEEK_FORCE, AVSEEK_SIZE, AvioRead};
use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};
use rustmpeg_format_core::url::{
    URLContext, UrlProtocolRegistry, ffurl_close, ffurl_open_whitelist, ffurl_read2, ffurl_seek2,
};
use rustmpeg_util::avstring::av_match_list;
use rustmpeg_util::char::av_clip64;
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_EOF, AVERROR_OPTION_NOT_FOUND, averror};
use rustmpeg_util::opt::{AVClass, AVOption, AV_OPT_FLAG_DECODING_PARAM, OptObject, av_opt_set};

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = averror(22);
/// `AVERROR(EIO)`.
const AVERROR_EIO: i32 = averror(5);
/// `AVERROR(EBADF)`.
const AVERROR_EBADF: i32 = averror(9);
/// `ff_subfile_protocol.name`.
pub const SUBFILE_PROTOCOL_NAME: &str = "subfile";
/// `ff_subfile_protocol.default_whitelist`.
pub const SUBFILE_DEFAULT_WHITELIST: &str = "file";
/// Offset of `SubfileContext.start` inside the option object.
const SUBFILE_OPTION_OFFSET_START: usize = 0;
/// Offset of `SubfileContext.end` inside the option object.
const SUBFILE_OPTION_OFFSET_END: usize = 8;
/// `sizeof` the two `int64_t` option fields.
const SUBFILE_OPTIONS_SIZE: usize = 16;
/// `INT64_MAX` converted to `double`, the AVOption maximum of C option table.
const INT64_MAX_AS_F64: f64 = 9_223_372_036_854_775_808.0;

/// The `subfile` private options (`SubfileContext.start`/`.end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubfileOptions {
    /// `start`: start offset (default 0).
    pub start: i64,
    /// `end`: end offset (default 0 = until EOF).
    pub end: i64,
}

/// `subfile_options[]` (`AVClass` "subfile").
///
/// Both options are `AV_OPT_TYPE_INT64` with default 0, range
/// `[0, INT64_MAX]` and `AV_OPT_FLAG_DECODING_PARAM`.
#[must_use]
pub fn subfile_option_class() -> AVClass {
    AVClass::with_options(
        "subfile",
        vec![
            AVOption::int64("start", "start offset", SUBFILE_OPTION_OFFSET_START, 0)
                .range(0.0, INT64_MAX_AS_F64)
                .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
            AVOption::int64("end", "end offset", SUBFILE_OPTION_OFFSET_END, 0)
                .range(0.0, INT64_MAX_AS_F64)
                .flags_bits(AV_OPT_FLAG_DECODING_PARAM),
        ],
    )
}

/// C `strchr(p, c)` on a NUL-terminated byte buffer `buf` whose first NUL is
/// at `c_len`.
///
/// Returns the absolute index of the match, or `None` when not found.
fn c_strchr(buf: &[u8], c_len: usize, from: usize, c: u8) -> Option<usize> {
    if c == 0 {
        // strchr(p, '\0') finds the terminating NUL.
        return if from <= c_len { Some(c_len) } else { None };
    }
    if from > c_len {
        return None;
    }
    buf[from..c_len]
        .iter()
        .position(|&b| b == c)
        .map(|i| from + i)
}

/// `url_alloc_for_protocol()`'s option-string parser for a `subfile` URL.
///
/// Parses the leading `subfile,<sep>key<sep>value<sep>...<sep>:rest`
/// options into [`SubfileOptions`] and returns the resulting
/// `URLContext.filename` after the C `memmove(start, key + 1, strlen(key))`
/// (the `"subfile:"` prefix is still present; `subfile_open()` strips it).
///
/// The separator `<sep>` is the character immediately after the first comma
/// (normally another comma: `subfile,,start,10,end,20,,:file.srt`). Every
/// key/value pair is set through the ported `av_opt_set()`; an unknown key,
/// an invalid/out-of-range value, or a malformed options string returns
/// `AVERROR(EINVAL)` (the C code logs the corresponding messages).
///
/// A URL that does not start with `"subfile,"` is left untouched and yields
/// the default options `{ start: 0, end: 0 }`.
///
/// # Errors
///
/// Returns `AVERROR(EINVAL)` when an option key is unknown, an option value is
/// invalid or out of range, or the option string is malformed.
pub fn parse_subfile_url(filename: &str) -> Result<(SubfileOptions, String), i32> {
    // Model the C string: everything up to the first NUL is content.
    let raw = filename.as_bytes();
    let c_len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let mut buf: Vec<u8> = raw[..c_len].to_vec();
    buf.push(0);

    let mut options_obj = OptObject::with_size(Arc::new(subfile_option_class()), SUBFILE_OPTIONS_SIZE);

    // av_strstart(uc->filename, up->name, &start) && *start == ','
    if c_len > SUBFILE_PROTOCOL_NAME.len()
        && &buf[..SUBFILE_PROTOCOL_NAME.len()] == SUBFILE_PROTOCOL_NAME.as_bytes()
        && buf[SUBFILE_PROTOCOL_NAME.len()] == b','
    {
        let start_idx = SUBFILE_PROTOCOL_NAME.len();
        let mut ret: i32 = 0;
        // char *p = start; char sep = *++p; char *key, *val; p++;
        let mut p = start_idx + 1;
        let sep = buf.get(p).copied().unwrap_or(0);
        p += 1;

        let mut last_key: Option<usize> = None;
        while ret >= 0 {
            let Some(key) = c_strchr(&buf, c_len, p, sep) else {
                last_key = None;
                break;
            };
            last_key = Some(key);
            if p >= key {
                break;
            }
            let Some(val) = c_strchr(&buf, c_len, key + 1, sep) else {
                break;
            };
            // *val = *key = 0; av_opt_set(priv_data, p, key + 1, 0);
            let key_str = String::from_utf8_lossy(&buf[p..key]).into_owned();
            let val_str = String::from_utf8_lossy(&buf[key + 1..val]).into_owned();
            ret = av_opt_set(&mut options_obj, &key_str, Some(&val_str), 0);
            if ret == AVERROR_OPTION_NOT_FOUND {
                // av_log(uc, AV_LOG_ERROR, "Key '%s' not found.\n", p);
            }
            // *val = *key = sep; p = val + 1;
            p = val + 1;
        }

        if ret < 0 || last_key != Some(p) {
            return Err(AVERROR_EINVAL);
        }

        // memmove(start, key + 1, strlen(key)); the source includes the
        // terminator, so the result is buf[..start] + buf[key + 1..c_len].
        let key = last_key.unwrap_or(p);
        let mut new_buf: Vec<u8> = Vec::with_capacity(start_idx + c_len.saturating_sub(key));
        new_buf.extend_from_slice(&buf[..start_idx]);
        if key < c_len {
            new_buf.extend_from_slice(&buf[key + 1..c_len]);
        }
        new_buf.push(0);
        buf = new_buf;
    }

    let data = options_obj.data();
    let mut start_bytes = [0u8; 8];
    let mut end_bytes = [0u8; 8];
    start_bytes.copy_from_slice(&data[SUBFILE_OPTION_OFFSET_START..SUBFILE_OPTION_OFFSET_START + 8]);
    end_bytes.copy_from_slice(&data[SUBFILE_OPTION_OFFSET_END..SUBFILE_OPTION_OFFSET_END + 8]);
    let options = SubfileOptions {
        start: i64::from_le_bytes(start_bytes),
        end: i64::from_le_bytes(end_bytes),
    };

    let modified_len = buf.len().saturating_sub(1);
    let modified = String::from_utf8_lossy(&buf[..modified_len]).into_owned();
    Ok((options, modified))
}

/// `av_strstart(filename, "subfile:", &filename)`: strip a leading
/// `"subfile:"`, leaving the string unchanged otherwise.
#[must_use]
pub fn strip_subfile_prefix(filename: &str) -> &str {
    filename.strip_prefix("subfile:").unwrap_or(filename)
}

/// `SubfileContext`: a byte window `[start, end)` of a slave `URLContext`.
#[derive(Debug)]
pub struct SubfileContext {
    /// `h`: the underlying `URLContext` (None once closed/failed).
    slave: RefCell<Option<URLContext>>,
    /// `start`: first byte of the window.
    start: i64,
    /// `end`: one past the last byte (`INT64_MAX` = until EOF).
    end: i64,
    /// `pos`: absolute position in the slave.
    pos: i64,
}

impl SubfileContext {
    /// The configured `start` offset.
    #[must_use]
    pub fn start(&self) -> i64 {
        self.start
    }

    /// The effective `end` offset (`i64::MAX` when the URL said `end=0`).
    #[must_use]
    pub fn end(&self) -> i64 {
        self.end
    }

    /// The absolute position of the next byte in the slave.
    #[must_use]
    pub fn pos(&self) -> i64 {
        self.pos
    }

    /// Whether the slave connection is open.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.slave.borrow().is_some()
    }

    /// `subfile_open()` with the protocol's default whitelist (`"file"`).
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` code produced by option parsing
    /// (`EINVAL`), the protocol flag check (`EIO`), the slave open (e.g.
    /// `ENOENT`) or the initial slave seek.
    pub fn open(
        url: &str,
        flags: i32,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        Self::open_with_whitelist(url, flags, None, None, registry)
    }

    /// `subfile_open()` with explicit parent protocol whitelist/blacklist.
    ///
    /// `whitelist` is the `URLContext.protocol_whitelist` of the subfile
    /// context: when `None`, `ffurl_connect()` installs the protocol's
    /// `default_whitelist` (`"file"`) before calling `subfile_open()`, which
    /// passes it on to the slave `ffurl_open_whitelist()`.
    ///
    /// # Errors
    ///
    /// Returns the negative `AVERROR` code produced by option parsing
    /// (`EINVAL`), the protocol flag check (`EIO`), whitelist/blacklist
    /// rejection (`EINVAL`), the slave open or the initial slave seek.
    pub fn open_with_whitelist(
        url: &str,
        flags: i32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        registry: &UrlProtocolRegistry,
    ) -> Result<Self, i32> {
        // url_alloc_for_protocol(): subfile has url_read but no url_write.
        if flags & AVIO_FLAG_WRITE != 0 {
            return Err(AVERROR_EIO);
        }

        // ffurl_alloc(): private options are parsed when the URL starts with
        // "subfile,".
        let (options, filename) = parse_subfile_url(url)?;

        // ffurl_connect(): check the caller-provided whitelist/blacklist
        // against "subfile" BEFORE installing the default whitelist.
        if let Some(wl) = whitelist
            && !av_match_list(SUBFILE_PROTOCOL_NAME, wl, b',')
        {
            return Err(AVERROR_EINVAL);
        }
        if let Some(bl) = blacklist
            && av_match_list(SUBFILE_PROTOCOL_NAME, bl, b',')
        {
            return Err(AVERROR_EINVAL);
        }
        let slave_whitelist = whitelist.unwrap_or(SUBFILE_DEFAULT_WHITELIST);

        // subfile_open(): if (!c->end) c->end = INT64_MAX;
        let mut end = options.end;
        if end == 0 {
            end = i64::MAX;
        }
        // if (c->end <= c->start) return AVERROR(EINVAL);
        if end <= options.start {
            return Err(AVERROR_EINVAL);
        }
        // av_strstart(filename, "subfile:", &filename);
        let inner = strip_subfile_prefix(&filename);
        let slave =
            ffurl_open_whitelist(inner, flags, Some(slave_whitelist), blacklist, registry)?;

        let mut ctx = Self {
            slave: RefCell::new(Some(slave)),
            start: options.start,
            end,
            pos: options.start,
        };
        // c->pos = c->start; if ((ret = slave_seek(h)) < 0) {
        // ffurl_closep(&c->h); return ret; }
        let ret = slave_seek(&mut ctx);
        if ret < 0 {
            let _ = subfile_close(&mut ctx);
            return Err(ret);
        }
        Ok(ctx)
    }

    /// `subfile_read()`: read at most `buf.len()` bytes, never crossing `end`.
    /// Returns `AVERROR_EOF` once the window is exhausted.
    pub fn read(&mut self, buf: &mut [u8]) -> i32 {
        subfile_read(self, buf)
    }

    /// `subfile_seek()`: seek inside the window.
    pub fn seek(&mut self, pos: i64, whence: i32) -> i64 {
        subfile_seek(self, pos, whence)
    }

    /// `subfile_close()`: close the slave connection.
    pub fn close(&mut self) -> i32 {
        subfile_close(self)
    }
}

/// `slave_seek()`: seek the slave to `c->pos`, returning 0 on success or the
/// C error (a non-negative but mismatching result becomes `AVERROR_BUG`).
#[allow(clippy::cast_possible_truncation)]
pub fn slave_seek(c: &mut SubfileContext) -> i32 {
    let ret = match c.slave.borrow_mut().as_mut() {
        Some(h) => ffurl_seek2(h, c.pos, SEEK_SET),
        None => i64::from(AVERROR_EBADF),
    };
    if ret != c.pos {
        return if ret >= 0 { AVERROR_BUG } else { ret as i32 };
    }
    0
}

/// `subfile_open()` over an explicit `rustmpeg-format-core` registry.
///
/// # Errors
///
/// Propagates the errors of [`SubfileContext::open`].
pub fn subfile_open(
    url: &str,
    flags: i32,
    registry: &UrlProtocolRegistry,
) -> Result<SubfileContext, i32> {
    SubfileContext::open(url, flags, registry)
}

/// `subfile_open()` with explicit protocol whitelist/blacklist.
///
/// # Errors
///
/// Propagates the errors of [`SubfileContext::open_with_whitelist`].
pub fn subfile_open_with_whitelist(
    url: &str,
    flags: i32,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
    registry: &UrlProtocolRegistry,
) -> Result<SubfileContext, i32> {
    SubfileContext::open_with_whitelist(url, flags, whitelist, blacklist, registry)
}

/// `subfile_read()`: reads at most `size` bytes, clipped so `pos` never
/// passes `end`, and advances `pos` by the number of bytes read.
pub fn subfile_read(c: &mut SubfileContext, buf: &mut [u8]) -> i32 {
    let rest = c.end - c.pos;
    if rest <= 0 {
        return AVERROR_EOF;
    }
    let max_size = buf.len().min(i32::MAX as usize);
    let size = usize::try_from(rest).map_or(max_size, |rest| max_size.min(rest));
    if size == 0 {
        // C would call ffurl_read(..., 0) which its retry loop never
        // completes; avio_never asks for 0 bytes.
        return 0;
    }
    let n = match c.slave.borrow_mut().as_mut() {
        Some(h) => ffurl_read2(h, &mut buf[..size]),
        None => AVERROR_EIO,
    };
    if n >= 0 {
        c.pos += i64::from(n);
    }
    n
}

/// `subfile_seek()`: the protocol seek callback.
///
/// * `AVSEEK_SIZE` returns `end - start`; when `end == INT64_MAX` the slave
///   size is queried with `AVSEEK_SIZE` first and its error is propagated.
/// * `SEEK_SET`/`SEEK_CUR`/`SEEK_END` clamp the target with `av_clip64()`
///   exactly like C (`new_pos` is always inside `[start, end]`; the
///   `new_pos < start` check is kept for parity).
/// * After moving `pos`, the slave is seeked to `pos`. On slave seek failure
///   `pos` stays at the new value and the error is returned.
/// * The return value is the new position relative to `start`.
pub fn subfile_seek(c: &mut SubfileContext, pos: i64, whence: i32) -> i64 {
    let mut end = c.end;
    if end == i64::MAX {
        end = match c.slave.borrow_mut().as_mut() {
            Some(h) => ffurl_seek2(h, 0, AVSEEK_SIZE),
            None => i64::from(AVERROR_EBADF),
        };
        if end < 0 {
            return end;
        }
    }
    let end = end.max(c.start);

    let new_pos = match whence {
        AVSEEK_SIZE => return end - c.start,
        SEEK_SET => c.start + av_clip64(pos, 0, end - c.start),
        SEEK_CUR => c.pos + av_clip64(pos, -(c.pos - c.start), end - c.pos),
        SEEK_END => end + av_clip64(pos, -(end - c.start), 0),
        // C: av_assert0(0);
        _ => return i64::from(AVERROR_EINVAL),
    };
    if new_pos < c.start {
        return i64::from(AVERROR_EINVAL);
    }
    c.pos = new_pos;
    let ret = slave_seek(c);
    if ret < 0 {
        return i64::from(ret);
    }
    c.pos - c.start
}

/// `subfile_close()`: close (drop) the slave connection.
pub fn subfile_close(c: &mut SubfileContext) -> i32 {
    match c.slave.borrow_mut().take() {
        Some(h) => ffurl_close(h),
        None => 0,
    }
}

impl AvioRead for SubfileContext {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let ret = subfile_read(self, buf);
        if ret == AVERROR_EOF {
            Ok(0)
        } else if ret < 0 {
            Err(ret)
        } else {
            Ok(ret.unsigned_abs() as usize)
        }
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0usize;
        while n < buf.len() {
            let mut b = [0u8; 1];
            match self.avio_read(&mut b) {
                Ok(0) => break,
                Ok(_) => {
                    buf[n] = b[0];
                    n += 1;
                    if b[0] == b'\n' {
                        break;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(n)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        // ffurl_seek2() masks AVSEEK_FORCE before calling the protocol.
        let ret = subfile_seek(self, offset, whence & !AVSEEK_FORCE);
        if ret < 0 { Err(ret as i32) } else { Ok(ret) }
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos - self.start
    }

    fn avio_size(&self) -> i64 {
        let mut end = self.end;
        if end == i64::MAX {
            end = match self.slave.borrow_mut().as_mut() {
                Some(h) => ffurl_seek2(h, 0, AVSEEK_SIZE),
                None => i64::from(AVERROR_EBADF),
            };
            if end < 0 {
                return end;
            }
        }
        let end = end.max(self.start);
        end - self.start
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::{AVIO_FLAG_READ, AVSEEK_SIZE};
    use rustmpeg_format_core::url::{MEM_PROTOCOL, UrlProtocolRegistry};
    use rustmpeg_format_core::aviobuf::{SEEK_CUR, SEEK_END, SEEK_SET};

    const SAMPLE: &[u8] = b"0123456789abcdefghij";

    fn hex(data: &[u8]) -> String {
        let mut s = String::new();
        for b in data {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn mem_registry() -> UrlProtocolRegistry {
        let mut r = UrlProtocolRegistry::new();
        r.register(&MEM_PROTOCOL);
        r
    }

    fn open_mem(url: &str) -> Result<SubfileContext, i32> {
        SubfileContext::open_with_whitelist(
            url,
            AVIO_FLAG_READ,
            Some("subfile,mem"),
            None,
            &mem_registry(),
        )
    }

    fn sample_mem_url(opts: &str) -> String {
        format!("subfile,,{opts},,:mem:{}", hex(SAMPLE))
    }

    #[test]
    fn option_string_parsing() {
        let (o, f) = parse_subfile_url("subfile,,start,10,end,20,,:file.srt").unwrap();
        assert_eq!(o, SubfileOptions { start: 10, end: 20 });
        assert_eq!(f, "subfile:file.srt");

        // Reversed pair order and 0x/expression values (av_opt_set semantics).
        let (o, f) = parse_subfile_url("subfile,,end,0x14,start,10+0,,:file.srt").unwrap();
        assert_eq!(o, SubfileOptions { start: 10, end: 20 });
        assert_eq!(f, "subfile:file.srt");

        // Defaults when no options / no comma after subfile.
        let (o, f) = parse_subfile_url("subfile:file.srt").unwrap();
        assert_eq!(o, SubfileOptions { start: 0, end: 0 });
        assert_eq!(f, "subfile:file.srt");

        // `end=0` and `start=0` are the defaults and accepted.
        let (o, f) = parse_subfile_url("subfile,,start,0,end,0,,:file.srt").unwrap();
        assert_eq!(o, SubfileOptions { start: 0, end: 0 });
        assert_eq!(f, "subfile:file.srt");

        // Non-subfile string is untouched.
        let (o, f) = parse_subfile_url("plain.srt").unwrap();
        assert_eq!(o, SubfileOptions::default());
        assert_eq!(f, "plain.srt");
    }

    #[test]
    fn option_string_errors() {
        assert_eq!(
            parse_subfile_url("subfile,,start,-1,,:file.srt").unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            parse_subfile_url("subfile,,bogus,1,,:file.srt").unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            parse_subfile_url("subfile,,start,,:file.srt").unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            parse_subfile_url("subfile,,start,1,junk,,:file.srt").unwrap_err(),
            AVERROR_EINVAL
        );
        // No separator pair at all.
        assert_eq!(
            parse_subfile_url("subfile,,start,10:,:file.srt").unwrap_err(),
            AVERROR_EINVAL
        );
        // Trailing extra comma pair is accepted; the filename is shifted like
        // the C memmove.
        let (o, f) = parse_subfile_url("subfile,,,start,10,,:file.srt").unwrap();
        assert_eq!(o, SubfileOptions { start: 0, end: 0 });
        assert_eq!(f, "subfilestart,10,,:file.srt");
    }

    #[test]
    fn open_errors() {
        let reg = mem_registry();
        // end <= start -> EINVAL (checked before the slave is opened).
        assert_eq!(
            SubfileContext::open_with_whitelist(
                "subfile,,start,100,end,50,,:mem:",
                AVIO_FLAG_READ,
                Some("subfile,mem"),
                None,
                &reg,
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        assert_eq!(
            SubfileContext::open_with_whitelist(
                "subfile,,start,10,end,10,,:mem:",
                AVIO_FLAG_READ,
                Some("subfile,mem"),
                None,
                &reg,
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
        // Write flag rejected: subfile has no url_write.
        assert_eq!(
            SubfileContext::open_with_whitelist(
                &sample_mem_url("start,0,end,5"),
                AVIO_FLAG_WRITE,
                Some("subfile,mem"),
                None,
                &reg,
            )
            .unwrap_err(),
            AVERROR_EIO
        );
        // Default whitelist is "file", so opening a mem slave without an
        // explicit whitelist fails (mem is not on "file").
        assert_eq!(
            SubfileContext::open(&sample_mem_url("start,0,end,5"), AVIO_FLAG_READ, &reg)
                .unwrap_err(),
            AVERROR_EINVAL
        );
        // Whitelist that excludes subfile itself is rejected.
        assert_eq!(
            SubfileContext::open_with_whitelist(
                &sample_mem_url("start,0,end,5"),
                AVIO_FLAG_READ,
                Some("subfile,mem"),
                Some("subfile"),
                &reg,
            )
            .unwrap_err(),
            AVERROR_EINVAL
        );
    }

    #[test]
    fn read_and_eof_clipping() {
        let mut c = open_mem(&sample_mem_url("start,3,end,8")).unwrap();
        assert_eq!(c.start(), 3);
        assert_eq!(c.end(), 8);
        assert_eq!(c.pos(), 3);
        assert_eq!(AvioRead::avio_tell(&mut c), 0);
        assert_eq!(AvioRead::avio_size(&c), 5);

        let mut buf = [0u8; 2];
        assert_eq!(c.read(&mut buf), 2);
        assert_eq!(&buf, b"34");
        assert_eq!(c.pos(), 5);
        // Asking for more than the window returns only the window remainder.
        let mut buf = [0u8; 16];
        assert_eq!(c.read(&mut buf), 3);
        assert_eq!(&buf[..3], b"567");
        assert_eq!(c.pos(), 8);
        // Window exhausted: AVERROR_EOF, pos unchanged.
        assert_eq!(c.read(&mut buf), AVERROR_EOF);
        assert_eq!(c.pos(), 8);
        assert_eq!(AvioRead::avio_read(&mut c, &mut buf), Ok(0));
        assert!(AvioRead::avio_eof(&c));
        assert_eq!(c.close(), 0);
        assert!(!c.is_open());
    }

    #[test]
    fn seek_set_cur_end_size_and_clipping() {
        let mut c = open_mem(&sample_mem_url("start,3,end,8")).unwrap();
        assert_eq!(c.seek(0, AVSEEK_SIZE), 5);
        // SEEK_SET clamps to [start, end].
        assert_eq!(c.seek(0, SEEK_SET), 0);
        assert_eq!(c.pos(), 3);
        assert_eq!(c.seek(99, SEEK_SET), 5);
        assert_eq!(c.pos(), 8);
        assert_eq!(c.seek(-99, SEEK_SET), 0);
        assert_eq!(c.pos(), 3);
        // SEEK_CUR clamps to the window.
        assert_eq!(c.seek(2, SEEK_CUR), 2);
        assert_eq!(c.pos(), 5);
        assert_eq!(c.seek(99, SEEK_CUR), 5);
        assert_eq!(c.seek(-99, SEEK_CUR), 0);
        // SEEK_END clamps to [-size, 0].
        assert_eq!(c.seek(0, SEEK_END), 5);
        assert_eq!(c.seek(-2, SEEK_END), 3);
        assert_eq!(c.seek(99, SEEK_END), 5);
        assert_eq!(c.seek(-99, SEEK_END), 0);
        // The slave really moved: reading at offset 0 gives '3'.
        let mut b = [0u8; 1];
        assert_eq!(c.read(&mut b), 1);
        assert_eq!(b[0], b'3');
        // Invalid whence maps the C av_assert0(0) to EINVAL.
        assert_eq!(c.seek(0, 12345), i64::from(AVERROR_EINVAL));
    }

    #[test]
    fn seek_with_open_end_queries_slave_size() {
        // end omitted (end=0) -> end=INT64_MAX; AVSEEK_SIZE comes from the
        // slave (MEM_PROTOCOL reports the whole mem payload).
        let url = sample_mem_url("start,4");
        let mut c = open_mem(&url).unwrap();
        assert_eq!(c.end(), i64::MAX);
        assert_eq!(c.seek(0, AVSEEK_SIZE), 16);
        assert_eq!(AvioRead::avio_size(&c), 16);
        let mut buf = Vec::new();
        let mut chunk = [0u8; 5];
        loop {
            let n = c.read(&mut chunk);
            if n <= 0 {
                assert_eq!(n, AVERROR_EOF);
                break;
            }
            buf.extend_from_slice(&chunk[..n.unsigned_abs() as usize]);
        }
        assert_eq!(buf, b"456789abcdefghij");
    }

    #[test]
    fn avio_read_line_walks_window() {
        let mut c = open_mem(&sample_mem_url("start,2,end,7")).unwrap();
        let mut buf = [0u8; 4];
        assert_eq!(AvioRead::avio_read_line(&mut c, &mut buf), Ok(4));
        assert_eq!(&buf, b"2345");
        let mut buf = [0u8; 4];
        assert_eq!(AvioRead::avio_read_line(&mut c, &mut buf), Ok(1));
        assert_eq!(&buf[..1], b"6");
    }

    #[test]
    fn subfile_option_class_shape() {
        let class = subfile_option_class();
        assert_eq!(class.class_name, "subfile");
        assert_eq!(class.option.len(), 2);
        assert_eq!(class.option[0].name, "start");
        assert_eq!(class.option[0].offset, SUBFILE_OPTION_OFFSET_START);
        assert_eq!(class.option[1].name, "end");
        assert_eq!(class.option[1].offset, SUBFILE_OPTION_OFFSET_END);
        assert_eq!(class.option[0].default_val.as_i64(), 0);
        assert_eq!(class.option[1].default_val.as_i64(), 0);
        assert_eq!(class.option[0].min, 0.0);
        assert_eq!(class.option[0].max, INT64_MAX_AS_F64);
    }
}
