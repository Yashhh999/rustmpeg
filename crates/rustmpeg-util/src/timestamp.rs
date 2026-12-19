//! `libavutil/timestamp.c` + `timestamp.h` (release/9.1) port: the debug
//! timestamp formatting helpers.
//!
//! The C API fills a caller-provided `char buf[AV_TS_MAX_STRING_SIZE]`; this
//! port keeps the exact 32-byte buffer semantics internally and returns the
//! resulting string.
//!
//! `av_ts_make_time_string2` is ported literally, including two upstream
//! quirks that must not be "fixed":
//! * the trim loop tests `buf[0] > '9'` (not `buf[last]`), and
//! * the trailing-zero trim runs on the `snprintf`-truncated 32-byte buffer,
//!   not on the full `%.*f` output.
//!
//! Together they make NaN format as `"n"` (`"nan"` trimmed down to its first
//! byte) while `inf` survives because the loop stops on the `'f'`.

use crate::error::AV_NOPTS_VALUE;
use crate::rational::AVRational;

/// `AV_TS_MAX_STRING_SIZE`: size of the buffer the C helpers write into
/// (including the trailing NUL).
pub const AV_TS_MAX_STRING_SIZE: usize = 32;

/// `av_ts_make_string()`: decimal timestamp, or `"NOPTS"` for
/// [`AV_NOPTS_VALUE`].
#[must_use]
pub fn av_ts_make_string(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        ts.to_string()
    }
}

/// C `snprintf("%.*f", precision, val)` for the finite/infinite/NaN cases the
/// timestamp helper can produce. Rust's float formatting rounds to nearest,
/// ties to even exactly like glibc's `printf`.
///
/// NaN is normalized to `"nan"`: C leaves its sign to the platform (glibc
/// prints `-nan` for the SSE indefinite NaN, UCRT `-nan(ind)`), and the rest
/// of this crate (`opt::format_f`) makes the same deterministic choice.
fn format_f(precision: i32, val: f64) -> String {
    if val.is_nan() {
        return "nan".to_string();
    }
    if val.is_infinite() {
        return if val < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    format!("{:.*}", precision.max(0) as usize, val)
}

/// `av_ts_make_time_string2()`: timestamp scaled by `tb` as a decimal
/// seconds string, with the upstream precision heuristic and trim loops.
#[must_use]
pub fn av_ts_make_time_string2(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = tb.q2d() * ts as f64;
    // fpclassify(val) == FP_ZERO also matches -0.0.
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        (-log + 5.0) as i32
    } else {
        6
    };

    // snprintf(buf, AV_TS_MAX_STRING_SIZE, "%.*f", precision, val) keeps at
    // most 31 bytes plus NUL, but returns the untruncated length.
    let full = format_f(precision, val);
    let written = full.len().min(AV_TS_MAX_STRING_SIZE - 1);
    let mut buf = [0u8; AV_TS_MAX_STRING_SIZE];
    buf[..written].copy_from_slice(&full.as_bytes()[..written]);

    let mut last = written as i32 - 1;
    while last > 0 && buf[last as usize] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last as usize] != b'f' && (buf[last as usize] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    buf[(last + 1) as usize] = 0;
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `av_ts_make_time_string()`: pointer flavour of
/// [`av_ts_make_time_string2`].
#[must_use]
pub fn av_ts_make_time_string(ts: i64, tb: &AVRational) -> String {
    av_ts_make_time_string2(ts, *tb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nopts_and_plain() {
        assert_eq!(av_ts_make_string(AV_NOPTS_VALUE), "NOPTS");
        assert_eq!(av_ts_make_string(123456789), "123456789");
        assert_eq!(
            av_ts_make_time_string2(AV_NOPTS_VALUE, AVRational::new(1, 1000)),
            "NOPTS"
        );
    }

    #[test]
    fn trims_trailing_zeros() {
        assert_eq!(
            av_ts_make_time_string2(90000, AVRational::new(1, 90000)),
            "1"
        );
        assert_eq!(
            av_ts_make_time_string2(123456789, AVRational::new(1, 1000000)),
            "123.456789"
        );
        assert_eq!(
            av_ts_make_time_string2(100, AVRational::new(100, 3)),
            "3333.333333"
        );
    }
}
