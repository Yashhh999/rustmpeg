//! `libavformat/httpcookie.c` -- HTTP cookie parsing and binding
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_http_parse_date`] (`ff_http_parse_date`, RFC 6265 5.1.1
//!   cookie-date parser, which also accepts every HTTP-date format)
//! - [`ff_http_parse_set_cookie`] (`ff_http_parse_set_cookie`)
//! - [`ff_http_host_is_ip_literal`] (`ff_http_host_is_ip_literal`)
//! - [`ff_http_cookie_domain`] (`ff_http_cookie_domain`)
//! - [`ff_http_cookie_expiry`] (`ff_http_cookie_expiry`)
//! - [`ff_http_bind_cookies_to_host`] (`ff_http_bind_cookies_to_host`)
//! - the static helpers `is_date_delimiter`, `parse_digits`, `parse_time`,
//!   `parse_month`, `trim`, `has_control_char`, `is_delta_seconds`
//!
//! # Rust model
//!
//! * `struct tm *buf` is [`rustmpeg_util::parseutils::Tm`] (zeroed =
//!   [`Tm::default`]).
//! * `AVDictionary **cookie` / `AVDictionary **attributes` are
//!   `&mut Option<AVDictionary>` (the representation used by
//!   [`crate::metadata`]); `const AVDictionary *` is `Option<&AVDictionary>`.
//! * `const char *` inputs are `&str`, matching the rest of the crate.
//! * `ff_http_cookie_domain()` returns a borrow into the dictionary
//!   (`Option<&str>`).
//! * `ff_http_host_is_ip_literal()` returns `bool` for the C `int` 0/1.
//! * `ff_http_bind_cookies_to_host(char **cookies, ...)` is
//!   `ff_http_bind_cookies_to_host(&mut String, &str)`; the old string is
//!   dropped and replaced like `av_free(*cookies); *cookies = bound;`.
//!
//! # Documented skips
//!
//! * `av_strdup()` / `av_free()` allocations and their `AVERROR(ENOMEM)`
//!   paths are not modellable (`Vec`/`String` abort on OOM); the `ENOMEM`
//!   checks are kept in the literal control flow.
//! * No `av_log()` calls exist in `httpcookie.c`.
//!
//! # Limits
//!
//! * `ff_http_cookie_expiry()` calls `time(NULL)` in C. The wall-clock read is
//!   isolated in `unix_time_now()` and the literal body is exposed as
//!   [`ff_http_cookie_expiry_at`] so tests can pin `now`.
//!
//! # Traps
//!
//! * `ff_http_parse_set_cookie()` first trims the whole string (so a trailing
//!   `\r` is removed before the control-character check), and only then
//!   rejects control characters other than HTAB anywhere in the line.
//! * The whole line is trimmed before the `=` test, so `"=secret"` and
//!   `" =secret"` (which trims to `"=secret"`) are rejected: the cookie name
//!   before the first `=` can never be empty. Attribute names that trim to
//!   empty are silently skipped.
//! * Invalid `Max-Age`, `Expires` and empty `Domain` attributes are ignored
//!   (the previously stored value, if any, stays).
//! * Attributes are stored in an [`AVDictionary`], so a repeated attribute
//!   overwrites the first one case-insensitively.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate
)]

use rustmpeg_util::av_sat_add64;
use rustmpeg_util::avstring::av_strtok;
use rustmpeg_util::bprint::{AV_BPRINT_SIZE_UNLIMITED, AVBPrint};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set, av_strcasecmp, av_strncasecmp};
use rustmpeg_util::parseutils::{Tm, av_timegm};

use crate::errno::{EINVAL, ENOMEM};

/// `WHITESPACES` (`" \n\t\r"`).
fn is_whitespace(c: u8) -> bool {
    matches!(c, b' ' | b'\n' | b'\t' | b'\r')
}

/// `static int is_date_delimiter(uint8_t c)`.
#[must_use]
pub fn is_date_delimiter(c: u8) -> bool {
    c == 0x09
        || (0x20..=0x2F).contains(&c)
        || (0x3B..=0x40).contains(&c)
        || (0x5B..=0x60).contains(&c)
        || (0x7B..=0x7E).contains(&c)
}

/// `static int parse_digits(const char *str, int min, int max, int *val)`.
///
/// Parse min to max digits not followed by a digit, return their number or 0.
fn parse_digits(s: &str, min: i32, max: i32, val: &mut i32) -> i32 {
    let bytes = s.as_bytes();
    let mut n: i32 = 0;
    *val = 0;
    while n < max {
        let c = bytes.get(n as usize).copied().unwrap_or(0);
        if !c.is_ascii_digit() {
            break;
        }
        *val = *val * 10 + i32::from(c - b'0');
        n += 1;
    }
    let next = bytes.get(n as usize).copied().unwrap_or(0);
    if n >= min && !next.is_ascii_digit() {
        n
    } else {
        0
    }
}

/// `static int parse_time(const char *str, struct tm *tm)`.
fn parse_time(s: &str, tm: &mut Tm) -> i32 {
    let bytes = s.as_bytes();
    let n = parse_digits(s, 1, 2, &mut tm.tm_hour);
    if n == 0 {
        return 0;
    }
    let Some(&colon1) = bytes.get(n as usize) else {
        return 0;
    };
    if colon1 != b':' {
        return 0;
    }
    let rest = &s[(n + 1) as usize..];
    let m = parse_digits(rest, 1, 2, &mut tm.tm_min);
    if m == 0 {
        return 0;
    }
    let rest_bytes = rest.as_bytes();
    let Some(&colon2) = rest_bytes.get(m as usize) else {
        return 0;
    };
    if colon2 != b':' {
        return 0;
    }
    parse_digits(&rest[(m + 1) as usize..], 1, 2, &mut tm.tm_sec)
}

/// `static int parse_month(const char *str)`.
fn parse_month(s: &str) -> i32 {
    const MONTHS: &str = "janfebmaraprmayjunjulaugsepoctnovdec";
    for i in 0..12 {
        if av_strncasecmp(s, &MONTHS[3 * i..3 * i + 3], 3) == 0 {
            return i as i32;
        }
    }
    -1
}

/// `ff_http_parse_date()`: parse an RFC 6265 cookie-date (also accepts HTTP
/// date formats). Returns 0 on success, `AVERROR(EINVAL)` on failure.
pub fn ff_http_parse_date(date_str: &str, buf: &mut Tm) -> i32 {
    const MONTH_DAYS: [i32; 12] = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut found_time = false;
    let mut found_day = false;
    let mut found_month = false;
    let mut found_year = false;
    let mut year: i32 = 0;
    let mut tm = Tm::default();

    // cookie-date algorithm of RFC 6265 5.1.1, it accepts all HTTP-date formats too
    let bytes = date_str.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && is_date_delimiter(bytes[pos]) {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rest = &date_str[pos..];
        if !found_time && parse_time(rest, &mut tm) != 0 {
            found_time = true;
        } else if !found_day && parse_digits(rest, 1, 2, &mut tm.tm_mday) != 0 {
            found_day = true;
        } else if !found_month {
            let month = parse_month(rest);
            if month >= 0 {
                tm.tm_mon = month;
                found_month = true;
            } else if !found_year && parse_digits(rest, 2, 4, &mut year) != 0 {
                found_year = true;
            }
        } else if !found_year && parse_digits(rest, 2, 4, &mut year) != 0 {
            found_year = true;
        }
        while pos < bytes.len() && !is_date_delimiter(bytes[pos]) {
            pos += 1;
        }
    }

    if !found_time || !found_day || !found_month || !found_year {
        return averror(EINVAL);
    }
    year += if year < 70 {
        2000
    } else if year < 100 {
        1900
    } else {
        0
    };
    if year < 1601
        || tm.tm_hour > 23
        || tm.tm_min > 59
        || tm.tm_sec > 59
        || tm.tm_mday < 1
        || tm.tm_mday > MONTH_DAYS[tm.tm_mon as usize]
        || (tm.tm_mon == 1
            && tm.tm_mday == 29
            && (year % 4 != 0 || (year % 100 == 0 && year % 400 != 0)))
    {
        return averror(EINVAL);
    }
    tm.tm_year = year - 1900;
    *buf = tm;
    0
}

/// `static char *trim(char *str)`: strip leading/trailing `" \n\t\r"`.
fn trim(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() && is_whitespace(bytes[start]) {
        start += 1;
    }
    let mut end = bytes.len();
    while end > start && is_whitespace(bytes[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}

/// `static int has_control_char(const char *str)`.
fn has_control_char(s: &str) -> bool {
    s.bytes().any(|c| (c < 0x20 && c != b'\t') || c == 0x7f)
}

/// `static int is_delta_seconds(const char *str)`.
fn is_delta_seconds(s: &str) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `ff_http_parse_set_cookie()`: split a `Set-Cookie` value into the
/// cookie `cookie` name/value dictionary and the `attributes` dictionary.
///
/// Returns 0 on success, `AVERROR(INVALIDDATA)` when the line holds no
/// cookie, or `AVERROR(ENOMEM)` (never produced by the Rust allocation
/// model).
pub fn ff_http_parse_set_cookie(
    set_cookie: &str,
    cookie: &mut Option<AVDictionary>,
    attributes: &mut Option<AVDictionary>,
) -> i32 {
    // a line with control characters other than HTAB holds no cookie (RFC 6265bis 5.6)
    let param = trim(set_cookie);
    if has_control_char(param) {
        return AVERROR_INVALIDDATA;
    }

    // the name and value of the cookie come before the first ';'
    let (param, next_param) = match param.find(';') {
        Some(idx) => (&param[..idx], Some(&param[idx + 1..])),
        None => (param, None),
    };
    let Some(eql_idx) = param.find('=') else {
        return AVERROR_INVALIDDATA;
    };
    if eql_idx == 0 {
        return AVERROR_INVALIDDATA;
    }
    let mut ret = av_dict_set(
        cookie,
        Some(trim(&param[..eql_idx])),
        Some(trim(&param[eql_idx + 1..])),
        0,
    );

    let mut saveptr: Option<&[u8]> = None;
    let mut next_bytes: Option<&[u8]> = next_param.map(str::as_bytes);
    while ret >= 0 {
        let Some(tok) = av_strtok(next_bytes, b";", &mut saveptr) else {
            break;
        };
        next_bytes = None;
        // ';' is ASCII, so the token is still valid UTF-8.
        let tok = std::str::from_utf8(tok).unwrap_or("");
        let (raw_param, raw_value) = match tok.find('=') {
            Some(idx) => (&tok[..idx], Some(&tok[idx + 1..])),
            None => (tok, None),
        };
        let param = trim(raw_param);
        let value = raw_value.map(trim);

        // an invalid Max-Age is ignored (RFC 6265 5.2.2)
        if av_strcasecmp(param, "max-age") == 0 && value.is_none_or(|v| !is_delta_seconds(v)) {
            continue;
        }
        // an Expires without a valid date and an empty Domain are ignored (RFC 6265 5.2.1, 5.2.3)
        if av_strcasecmp(param, "expires") == 0
            && value.is_none_or(|v| {
                let mut tm = Tm::default();
                ff_http_parse_date(v, &mut tm) < 0
            })
        {
            continue;
        }
        if av_strcasecmp(param, "domain") == 0 && value.is_none_or(str::is_empty) {
            continue;
        }
        if !param.is_empty() {
            ret = av_dict_set(attributes, Some(param), Some(value.unwrap_or("")), 0);
        }
    }
    if ret < 0 { ret } else { 0 }
}

/// `ff_http_host_is_ip_literal()`.
#[must_use]
pub fn ff_http_host_is_ip_literal(host: &str) -> bool {
    let n = host
        .bytes()
        .take_while(|c| c.is_ascii_digit() || *c == b'.')
        .count();
    n == host.len() || host.contains(':')
}

/// `ff_http_cookie_domain()`: the `domain` attribute without a leading dot,
/// or `None` when absent/empty.
#[must_use]
pub fn ff_http_cookie_domain(cookie_params: Option<&AVDictionary>) -> Option<&str> {
    let e = av_dict_get(cookie_params, "domain", None, 0)?;
    let value = e.value.as_deref().unwrap_or("");
    let domain = value.strip_prefix('.').unwrap_or(value);
    if domain.is_empty() {
        None
    } else {
        Some(domain)
    }
}

/// C `strtoll(s, NULL, 10)` (clamping on overflow).
fn c_strtoll(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut acc: u64 = 0;
    let mut overflow = false;
    while i < b.len() && b[i].is_ascii_digit() {
        let d = u64::from(b[i] - b'0');
        if let Some(v) = acc.checked_mul(10).and_then(|v| v.checked_add(d)) {
            acc = v;
        } else {
            overflow = true;
        }
        i += 1;
    }
    if neg {
        if overflow || acc > i64::MAX as u64 {
            i64::MIN
        } else {
            -(acc as i64)
        }
    } else if overflow || acc > i64::MAX as u64 {
        i64::MAX
    } else {
        acc as i64
    }
}

/// `time(NULL)` (seconds since the Unix epoch).
fn unix_time_now() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
        Err(_) => -1,
    }
}

/// `ff_http_cookie_expiry()` with an explicit `time(NULL)` value.
///
/// `Max-Age` takes precedence over `Expires` (RFC 6265 5.3).
#[must_use]
pub fn ff_http_cookie_expiry_at(attributes: Option<&AVDictionary>, now: i64) -> i64 {
    let max_age = av_dict_get(attributes, "max-age", None, 0);
    let expires = av_dict_get(attributes, "expires", None, 0);
    let mut tm = Tm::default();

    // Max-Age takes precedence over Expires (RFC 6265 5.3)
    if let Some(max_age) = max_age {
        let delta = c_strtoll(max_age.value.as_deref().unwrap_or(""));
        return if delta > 0 {
            av_sat_add64(now, delta)
        } else {
            1
        };
    }
    if let Some(expires) = expires {
        if ff_http_parse_date(expires.value.as_deref().unwrap_or(""), &mut tm) == 0 {
            return av_timegm(&tm).max(1);
        }
    }
    0
}

/// `ff_http_cookie_expiry()`: expiry timestamp (Unix seconds) derived from the
/// cookie `attributes`, or 0 when there is no valid expiry.
#[must_use]
pub fn ff_http_cookie_expiry(attributes: Option<&AVDictionary>) -> i64 {
    ff_http_cookie_expiry_at(attributes, unix_time_now())
}

/// `ff_http_bind_cookies_to_host()`: append `; @hostonly=<host>` to every
/// newline-separated cookie that has no `Domain` (or `@hostonly`) attribute.
///
/// Returns 0 on success (negative error code on allocation failure, which the
/// Rust allocation model never produces).
pub fn ff_http_bind_cookies_to_host(cookies: &mut String, host: &str) -> i32 {
    let copy = cookies.clone();
    let mut next: Option<&[u8]> = Some(copy.as_bytes());
    let mut saveptr: Option<&[u8]> = None;
    let mut bp = AVBPrint::default();
    bp.av_bprint_init(0, AV_BPRINT_SIZE_UNLIMITED);
    let mut ret: i32 = 0;

    while let Some(tok) = av_strtok(next, b"\n", &mut saveptr) {
        next = None;
        let cookie = std::str::from_utf8(tok).unwrap_or("");
        let mut len = cookie.len();
        while len > 0 && is_whitespace(cookie.as_bytes()[len - 1]) {
            len -= 1;
        }
        let mut pair = None;
        let mut params = None;
        ret = ff_http_parse_set_cookie(cookie, &mut pair, &mut params);
        let host_only = ff_http_cookie_domain(params.as_ref()).is_none()
            && av_dict_get(params.as_ref(), "@hostonly", None, 0).is_none();
        if ret == averror(ENOMEM) {
            break;
        }
        ret = 0;
        bp.av_bprintf(format_args!(
            "{}{}{}\n",
            &cookie[..len],
            if host_only { "; @hostonly=" } else { "" },
            if host_only { host } else { "" }
        ));
    }
    if ret >= 0 && !bp.av_bprint_is_complete() {
        ret = averror(ENOMEM);
    }
    if ret < 0 {
        bp.av_bprint_finalize(None);
        return ret;
    }
    let mut bound: Option<String> = None;
    let finalize_ret = bp.av_bprint_finalize_string(Some(&mut bound));
    if finalize_ret < 0 {
        return finalize_ret;
    }
    *cookies = bound.unwrap_or_default();
    0
}
