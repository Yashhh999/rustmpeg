//! MPEG-DASH URL template substitution — literal port of
//! `libavformat/dash.c` (FFmpeg release/9.1) and the `DASHTmplId` enum from
//! `libavformat/dash.h`.
//!
//! Upstream, `dash.c` is the small shared file between the DASH demuxer
//! (`dashdec.c`) and muxer (`dashenc.c`).  It contains exactly two functions:
//!
//! * [`dash_read_tmpl_id`] (upstream `static`): classify a `$...$` identifier
//!   at the start of a byte string and, for the ones that accept a printf
//!   style format-tag, synthesise the C format string (`"%d"`, `"%0Xd"`,
//!   `"%lld"`, `"%0Xlld"`) into a caller-supplied buffer.  The `DASHTmplId`
//!   discriminants are the C enum values (`UNDEFINED = -1`).
//! * [`ff_dash_fill_tmpl_params`]: expand a DASH URL template, substituting
//!   `$RepresentationID$`, `$Number...$`, `$Bandwidth...$`, `$Time...$` and
//!   the `$$` escape, into a fixed-size NUL-terminated buffer.
//!
//! # Bit-exactness notes
//!
//! The port reproduces the C control flow exactly, including the parts that
//! are easy to get wrong:
//!
//! * `av_strlcpy` is the crate's [`rustmpeg_util::av_strlcpy`] (same return
//!   value and truncation), and the C `snprintf` return value is emulated by
//!   [`snprintf_int`]: it is the number of characters that *would* have been
//!   written (excluding the NUL), which may exceed the remaining buffer.  The
//!   caller then advances by `FFMIN(n, buffer_size - dst_pos - 1)`, so a
//!   truncated write still consumes the full would-be length.
//! * The C `int dst_pos` / `size_t buffer_size` mixed arithmetic is modelled
//!   with `usize` throughout (the C code only ever has `0 <= dst_pos <
//!   buffer_size` at the points where the unsigned conversion happens).
//! * `$Time` uses `PRId64`, which the upstream comment documents as `"lld"`
//!   (the format-tag buffer is only 7 bytes: `"%0Xlld"` is the longest tag
//!   that fits).  The port therefore formats `time` as a plain decimal `i64`.
//!   This matches the reference FFmpeg 9.1 build (verified with a
//!   width-qualified `$Time%05d$` template).
//! * The identifier prefix checks are byte-wise (`$$` before
//!   `$RepresentationID$`, then `$Number` / `$Bandwidth` / `$Time`), so
//!   e.g. `$NumberX` matches `$Number` and then fails format-tag parsing and
//!   falls back to copying the `$` literally.
//!
//! # Rust model
//!
//! C strings are modelled as byte slices: [`ff_dash_fill_tmpl_params`] and
//! [`dash_read_tmpl_id`] treat the first NUL byte as the end of the string
//! (a template/identifier with an embedded NUL is therefore truncated, exactly
//! like the C `char *` API).  The destination is a `&mut [u8]` whose `len()`
//! is the C `buffer_size`; bytes past the written NUL are left untouched, so
//! callers can detect over-writes by pre-filling the buffer with a sentinel.
//!
//! # Documented limits
//!
//! * The upstream `av_log(NULL, AV_LOG_WARNING, ...)` for an unparseable
//!   format-tag is forwarded to [`rustmpeg_util::av_log`].  The `%s` argument
//!   is the remaining identifier bytes; for non-UTF-8 input the message is
//!   rendered lossily (`String::from_utf8_lossy`).  This only affects the log
//!   text, never the returned buffer.
//! * `dash_read_tmpl_id` is `pub` here (upstream it is file-static) so the
//!   format-tag synthesis can be unit-tested directly; its signature returns
//!   the C `*ptr` offset through `&mut usize` and only writes it when the
//!   returned id is not [`DASHTmplId::Undefined`] (mirroring the C code, which
//!   leaves `*ptr` untouched in that case).

use rustmpeg_util::{av_strlcpy, av_log, AV_LOG_WARNING};

/// `enum DASHTmplId` (dash.h): the kind of `$...$` identifier parsed by
/// [`dash_read_tmpl_id`].  The discriminants are the C enum values.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DASHTmplId {
    /// `DASH_TMPL_ID_UNDEFINED = -1`: not a recognised identifier.
    Undefined = -1,
    /// `DASH_TMPL_ID_ESCAPE = 0`: `$$`.
    Escape = 0,
    /// `DASH_TMPL_ID_REP_ID = 1`: `$RepresentationID$`.
    RepId = 1,
    /// `DASH_TMPL_ID_NUMBER = 2`: `$Number$` / `$Number%0Xd$`.
    Number = 2,
    /// `DASH_TMPL_ID_BANDWIDTH = 3`: `$Bandwidth$` / `$Bandwidth%0Xd$`.
    Bandwidth = 3,
    /// `DASH_TMPL_ID_TIME = 4`: `$Time$` / `$Time%0Xd$`.
    Time = 4,
}

impl DASHTmplId {
    /// The C enum value (`(int)id_type`).
    #[inline]
    #[must_use]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Inverse of [`DASHTmplId::as_i32`].
    #[inline]
    #[must_use]
    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            -1 => Some(Self::Undefined),
            0 => Some(Self::Escape),
            1 => Some(Self::RepId),
            2 => Some(Self::Number),
            3 => Some(Self::Bandwidth),
            4 => Some(Self::Time),
            _ => None,
        }
    }
}

/// C-string length: the offset of the first NUL byte, or `s.len()`.
#[inline]
fn cstr_len(s: &[u8]) -> usize {
    s.iter().position(|&b| b == 0).unwrap_or(s.len())
}

/// Byte-wise `av_strstart`: `Some(pfx.len())` (the C `*ptr` offset past the
/// prefix) when `pfx` is a prefix of `s`.  `s` must already be NUL-truncated.
#[inline]
fn strstart_bytes(s: &[u8], pfx: &[u8]) -> Option<usize> {
    s.starts_with(pfx).then_some(pfx.len())
}

/// `snprintf(dst, size, format_tag, value)` for the only format tags
/// [`dash_read_tmpl_id`] synthesises: `%d`, `%0Xd`, `%lld`, `%0Xlld`.
///
/// `dst.len()` is the C `size`.  Returns the C `snprintf` return value (the
/// would-be length, excluding the NUL), which may be larger than `dst.len()`.
/// The write is truncated to `dst.len() - 1` bytes plus a NUL, exactly like
/// C.  Zero-padding places the zeros after a leading `-`, matching printf.
fn snprintf_int(dst: &mut [u8], format_tag: &[u8], value: i64) -> usize {
    // Parse the optional zero-padded single-digit width: "%d" / "%lld" have
    // width 0; "%0Xd" / "%0Xlld" have width X.  Anything else falls back to
    // width 0 (the C code never produces such a tag).
    let mut width = 0usize;
    if format_tag.len() >= 3 && format_tag[1] == b'0' && format_tag[2].is_ascii_digit() {
        width = usize::from(format_tag[2] - b'0');
    }
    // The trailing "d" / "lld" both format the same decimal value.
    let s = value.to_string();
    let padded = if width > s.len() {
        let pad = width - s.len();
        let mut out = String::with_capacity(width);
        if let Some(rest) = s.strip_prefix('-') {
            out.push('-');
            out.push_str(&"0".repeat(pad));
            out.push_str(rest);
        } else {
            out.push_str(&"0".repeat(pad));
            out.push_str(&s);
        }
        out
    } else {
        s
    };
    let would_be = padded.len();
    if !dst.is_empty() {
        let n = would_be.min(dst.len() - 1);
        dst[..n].copy_from_slice(&padded.as_bytes()[..n]);
        dst[n] = 0;
    }
    would_be
}

/// `static DASHTmplId dash_read_tmpl_id(const char *identifier,
/// char *format_tag, size_t format_tag_size, const char **ptr)` (dash.c).
///
/// `identifier` is the C string starting at a `$` (NUL-truncated).  On a
/// recognised identifier, `*ptr` receives the byte offset just past it and
/// `format_tag` (whose `len()` is the C `format_tag_size`) receives the
/// synthesised printf format tag.  When [`DASHTmplId::Undefined`] is returned,
/// `*ptr` is left untouched (the C code does not write it either).
// The C name is `dash_read_tmpl_id`; keep it verbatim for the port.
#[allow(clippy::module_name_repetitions)]
#[must_use]
pub fn dash_read_tmpl_id(identifier: &[u8], format_tag: &mut [u8], ptr: &mut usize) -> DASHTmplId {
    let identifier = &identifier[..cstr_len(identifier)];
    // The C code initialises id_type to UNDEFINED and then overwrites it in
    // every branch; deferred initialisation keeps the same control flow
    // without an unread initial value.
    let mut id_type;

    if let Some(off) = strstart_bytes(identifier, b"$$") {
        id_type = DASHTmplId::Escape;
        *ptr = off;
    } else if let Some(off) = strstart_bytes(identifier, b"$RepresentationID$") {
        id_type = DASHTmplId::RepId;
        // default to basic format, as $RepresentationID$ identifiers
        // are not allowed to have custom format-tags.
        av_strlcpy(format_tag, b"%d");
        *ptr = off;
    } else {
        // the following identifiers may have an explicit format_tag
        let next_ptr;
        if let Some(off) = strstart_bytes(identifier, b"$Number") {
            id_type = DASHTmplId::Number;
            next_ptr = off;
        } else if let Some(off) = strstart_bytes(identifier, b"$Bandwidth") {
            id_type = DASHTmplId::Bandwidth;
            next_ptr = off;
        } else if let Some(off) = strstart_bytes(identifier, b"$Time") {
            id_type = DASHTmplId::Time;
            next_ptr = off;
        } else {
            id_type = DASHTmplId::Undefined;
            next_ptr = 0;
        }

        // next parse the dash format-tag and generate a c-string format tag
        // (next_ptr now points at the first '%' at the beginning of the format-tag)
        if id_type != DASHTmplId::Undefined {
            let number_format: &[u8] = if id_type == DASHTmplId::Time {
                b"lld"
            } else {
                b"d"
            };
            if identifier.get(next_ptr).copied().unwrap_or(0) == b'$' {
                // no dash format-tag
                let mut tag = Vec::with_capacity(1 + number_format.len());
                tag.push(b'%');
                tag.extend_from_slice(number_format);
                av_strlcpy(format_tag, &tag);
                *ptr = next_ptr + 1;
            } else {
                // only tolerate single-digit width-field (i.e. up to 9-digit width)
                if let Some(width_rel) = strstart_bytes(&identifier[next_ptr..], b"%0") {
                    let width_ptr = next_ptr + width_rel;
                    if identifier.get(width_ptr).copied().unwrap_or(0).is_ascii_digit()
                        && strstart_bytes(&identifier[width_ptr + 1..], b"d$").is_some()
                    {
                        // yes, we're using a format tag to build format_tag.
                        let mut tag = Vec::with_capacity(3 + number_format.len());
                        tag.extend_from_slice(b"%0");
                        tag.push(identifier[width_ptr]);
                        tag.extend_from_slice(number_format);
                        av_strlcpy(format_tag, &tag);
                        *ptr = width_ptr + 3; // past the "d$"
                    } else {
                        av_log(
                            None,
                            AV_LOG_WARNING,
                            &format!(
                                "Failed to parse format-tag beginning with {}. Expected either a closing '$' character or a format-string like '%0[width]d', where width must be a single digit\n",
                                String::from_utf8_lossy(&identifier[next_ptr..])
                            ),
                        );
                        id_type = DASHTmplId::Undefined;
                    }
                } else {
                    av_log(
                        None,
                        AV_LOG_WARNING,
                        &format!(
                            "Failed to parse format-tag beginning with {}. Expected either a closing '$' character or a format-string like '%0[width]d', where width must be a single digit\n",
                            String::from_utf8_lossy(&identifier[next_ptr..])
                        ),
                    );
                    id_type = DASHTmplId::Undefined;
                }
            }
        }
    }
    id_type
}

/// `void ff_dash_fill_tmpl_params(char *dst, size_t buffer_size,
/// const char *template, int rep_id, int number, int bit_rate, int64_t time)`
/// (dash.c).
///
/// Expands `template` into `dst` (a NUL-terminated C string whose `len()` is
/// `buffer_size`).  Bytes past the written NUL are left untouched.  A
/// `buffer_size` of 0 returns immediately without writing.
pub fn ff_dash_fill_tmpl_params(
    dst: &mut [u8],
    template: &[u8],
    rep_id: i32,
    number: i32,
    bit_rate: i32,
    time: i64,
) {
    let buffer_size = dst.len();
    if buffer_size == 0 {
        return;
    }
    let tmpl = &template[..cstr_len(template)];
    let mut dst_pos = 0usize;
    let mut t_cur = 0usize;
    while dst_pos < buffer_size - 1 && t_cur < tmpl.len() {
        let mut format_tag = [0u8; 7]; // May be "%d", "%0Xd", or "%0Xlld" (for $Time$), where X is in [0-9]
        // Every switch arm assigns n (the C code initialises it to 0).
        let n;
        // const char *t_next = strchr(t_cur, '$'); // copy over everything up to the first '$' character
        match tmpl[t_cur..].iter().position(|&b| b == b'$') {
            Some(rel) => {
                let t_next_abs = t_cur + rel;
                let num_copy_bytes = (t_next_abs - t_cur).min(buffer_size - dst_pos - 1);
                av_strlcpy(&mut dst[dst_pos..dst_pos + num_copy_bytes + 1], &tmpl[t_cur..]);
                // advance
                dst_pos += num_copy_bytes;
                t_cur = t_next_abs;
            }
            None => {
                // no more DASH identifiers to substitute - just copy the rest over and break
                av_strlcpy(&mut dst[dst_pos..], &tmpl[t_cur..]);
                break;
            }
        }

        if dst_pos >= buffer_size - 1 || t_cur >= tmpl.len() {
            break;
        }

        // t_cur is now pointing to a '$' character
        let mut id_next = 0usize;
        let id_type = dash_read_tmpl_id(&tmpl[t_cur..], &mut format_tag, &mut id_next);
        // t_next points just past the processed identifier; the C caller
        // overwrites t_next itself in the UNDEFINED case.
        let t_next_abs = if id_type == DASHTmplId::Undefined {
            t_cur + 1
        } else {
            t_cur + id_next
        };
        match id_type {
            DASHTmplId::Escape => {
                av_strlcpy(&mut dst[dst_pos..dst_pos + 2], b"$");
                n = 1;
            }
            DASHTmplId::RepId => {
                n = snprintf_int(&mut dst[dst_pos..], &format_tag, i64::from(rep_id));
            }
            DASHTmplId::Number => {
                n = snprintf_int(&mut dst[dst_pos..], &format_tag, i64::from(number));
            }
            DASHTmplId::Bandwidth => {
                n = snprintf_int(&mut dst[dst_pos..], &format_tag, i64::from(bit_rate));
            }
            DASHTmplId::Time => {
                n = snprintf_int(&mut dst[dst_pos..], &format_tag, time);
            }
            DASHTmplId::Undefined => {
                // copy over one byte and advance
                av_strlcpy(&mut dst[dst_pos..dst_pos + 2], &tmpl[t_cur..]);
                n = 1;
            }
        }
        // n is the number of bytes that were attempted to be written to dst
        // (may have failed to write all because buffer_size).
        // advance
        dst_pos += n.min(buffer_size - dst_pos - 1);
        t_cur = t_next_abs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::{av_log_set_level, AV_LOG_QUIET};

    /// The fixtures deliberately feed unparseable format-tags to exercise the
    /// C `av_log(AV_LOG_WARNING, ...)` path; silence the expected chatter.
    fn quiet() {
        av_log_set_level(AV_LOG_QUIET);
    }

    fn fill(template: &str, rep_id: i32, number: i32, bit_rate: i32, time: i64, size: usize) -> Vec<u8> {
        let mut dst = vec![0xAAu8; size];
        ff_dash_fill_tmpl_params(&mut dst, template.as_bytes(), rep_id, number, bit_rate, time);
        dst
    }

    fn cstr(buf: &[u8]) -> &[u8] {
        let end = cstr_len(buf);
        &buf[..end]
    }

    #[test]
    fn enum_discriminants_match_c() {
        assert_eq!(DASHTmplId::Undefined.as_i32(), -1);
        assert_eq!(DASHTmplId::Escape.as_i32(), 0);
        assert_eq!(DASHTmplId::RepId.as_i32(), 1);
        assert_eq!(DASHTmplId::Number.as_i32(), 2);
        assert_eq!(DASHTmplId::Bandwidth.as_i32(), 3);
        assert_eq!(DASHTmplId::Time.as_i32(), 4);
        for v in -1..=4 {
            assert_eq!(DASHTmplId::from_i32(v).unwrap().as_i32(), v);
        }
        assert_eq!(DASHTmplId::from_i32(5), None);
        assert_eq!(DASHTmplId::from_i32(-2), None);
    }

    #[test]
    fn basic_substitutions() {
        assert_eq!(
            cstr(&fill("init-stream$RepresentationID$.m4s", 3, 0, 0, 0, 64)),
            b"init-stream3.m4s"
        );
        assert_eq!(
            cstr(&fill("chunk-$Number%05d$.m4s", 0, 42, 0, 0, 64)),
            b"chunk-00042.m4s"
        );
        assert_eq!(cstr(&fill("$Bandwidth$", 0, 0, 100000, 0, 64)), b"100000");
        assert_eq!(cstr(&fill("$Time$", 0, 0, 0, 5120, 64)), b"5120");
        assert_eq!(cstr(&fill("$$RepresentationID$$", 0, 0, 0, 0, 64)), b"$RepresentationID$");
    }

    #[test]
    fn truncation_and_sentinel() {
        // buffer_size == 0: nothing written.
        let mut dst: [u8; 0] = [];
        ff_dash_fill_tmpl_params(&mut dst, b"$Number$", 0, 1, 0, 0);
        // buffer_size == 1: loop never runs, sentinel preserved.
        assert_eq!(fill("$Number$", 0, 1, 0, 0, 1), vec![0xAA]);
        // Exact fit: "00001" + NUL == 6 bytes.
        assert_eq!(
            fill("$Number%05d$", 0, 1, 0, 0, 6),
            b"00001\0".to_vec()
        );
        // One byte too small: truncated, NUL at the last slot.
        assert_eq!(
            fill("$Number%05d$", 0, 1, 0, 0, 5),
            b"0000\0".to_vec()
        );
    }

    #[test]
    fn negative_and_wide_values() {
        quiet();
        assert_eq!(cstr(&fill("$Number%05d$", 0, -1, 0, 0, 64)), b"-0001");
        assert_eq!(
            cstr(&fill("$Time$", 0, 0, 0, i64::MIN, 64)),
            b"-9223372036854775808"
        );
        assert_eq!(
            cstr(&fill("$Time%020d$", 0, 0, 0, 42, 64)),
            b"$Time%020d$" // two-digit width is rejected -> literal
        );
    }

    #[test]
    fn read_tmpl_id_format_tags() {
        quiet();
        let mut tag = [0xAAu8; 7];
        let mut ptr = 0usize;
        assert_eq!(
            dash_read_tmpl_id(b"$Number%05d$", &mut tag, &mut ptr),
            DASHTmplId::Number
        );
        assert_eq!(ptr, 12);
        assert_eq!(&tag[..5], b"%05d\0");

        let mut tag = [0xAAu8; 7];
        let mut ptr = 0usize;
        assert_eq!(
            dash_read_tmpl_id(b"$Time%05d$", &mut tag, &mut ptr),
            DASHTmplId::Time
        );
        assert_eq!(ptr, 10);
        assert_eq!(&tag[..7], b"%05lld\0");

        let mut tag = [0xAAu8; 7];
        let mut ptr = 99usize;
        assert_eq!(
            dash_read_tmpl_id(b"$Number%05x$", &mut tag, &mut ptr),
            DASHTmplId::Undefined
        );
        assert_eq!(ptr, 99, "UNDEFINED must not write *ptr");
    }
}
