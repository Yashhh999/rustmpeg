//! `libavformat/hlsplaylist.c` + `libavformat/hlsplaylist.h` -- Apple HTTP
//! Live Streaming playlist writers (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`PLAYLIST_TYPE_NONE`], [`PLAYLIST_TYPE_EVENT`], [`PLAYLIST_TYPE_VOD`],
//!   [`PLAYLIST_TYPE_NB`]
//! - [`ff_hls_write_playlist_version`]
//! - [`ff_hls_write_audio_rendition`]
//! - [`ff_hls_write_subtitle_rendition`]
//! - [`ff_hls_write_stream_info`]
//! - [`ff_hls_write_playlist_header`]
//! - [`ff_hls_write_init_file`]
//! - [`ff_hls_write_file_entry`]
//! - [`ff_hls_write_end_list`]
//!
//! # Rust model
//!
//! * `AVIOContext *out` is `&mut dyn AvioWrite`; a non-NULL `out` is assumed
//!   (the C `if (!out) return;` guards have no Rust representation).
//! * Optional C string arguments (`const char *agroup`, `language`, `baseurl`,
//!   `codecs`, `ccgroup`, `sgroup`, `filename`, `sname`, ...) are
//!   `Option<&str>`; `None` models the C `NULL` pointer.
//! * `AVStream *st` is `Option<&AVStream>`; `st->codecpar->width/height` is
//!   read from [`crate::context::AVStream`]'s codec parameters.
//! * `double *prog_date_time` is `Option<&mut f64>`; when present the
//!   function writes the timestamp line and advances the value by `duration`.
//!
//! # Documented skips
//!
//! * `av_log(NULL, AV_LOG_WARNING,
//!   "Bandwidth info not available, set audio and video bitrates\n")` in
//!   `ff_hls_write_stream_info` (no log context in this crate).
//! * `av_log(NULL, AV_LOG_VERBOSE, "EXT-X-MEDIA-SEQUENCE:%lld\n", sequence)`
//!   in `ff_hls_write_playlist_header`.
//! * `av_log(NULL, AV_LOG_DEBUG, "strftime error in ff_hls_write_file_entry\n")`
//!   (the Rust formatting cannot fail).
//!
//! # Limits
//!
//! * `ff_hls_write_file_entry()`'s `prog_date_time` path uses `localtime_r()`
//!   and `strftime("%z")` in C. Rust's standard library has no local-time
//!   zone database, so the port formats the timestamp in UTC with the `+0000`
//!   offset. On systems whose local time zone is UTC this is identical to C;
//!   on other systems the printed time and offset differ from C's local time.
//!   The `mktime()` fallback for platforms whose `%z` is unusable is therefore
//!   not needed.
//! * `ff_hls_write_subtitle_rendition()` does not NULL-check `sgroup` in C
//!   (a NULL pointer would be passed to `%s`); the Rust parameter is a plain
//!   `&str` and callers must pass a valid group id.
//! * `lrint(duration)` is modelled with `f64::round_ties_even()` (the C
//!   default `FE_TONEAREST` rounding mode); `%f` is formatted with six
//!   fractional digits like C's default `double` precision.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::must_use_candidate,
    clippy::too_many_arguments
)]

use std::fmt;

use rustmpeg_util::error::{AVERROR_UNKNOWN, averror};

use crate::avio::AvioWrite;
use crate::context::AVStream;
use crate::errno::EINVAL;

/// `PlaylistType.NONE` (`PLAYLIST_TYPE_NONE`).
pub const PLAYLIST_TYPE_NONE: u32 = 0;
/// `PLAYLIST_TYPE_EVENT`.
pub const PLAYLIST_TYPE_EVENT: u32 = 1;
/// `PLAYLIST_TYPE_VOD`.
pub const PLAYLIST_TYPE_VOD: u32 = 2;
/// `PLAYLIST_TYPE_NB`.
pub const PLAYLIST_TYPE_NB: u32 = 3;

/// `avio_printf()` on the [`AvioWrite`] trait.
///
/// C's `avio_printf` returns the formatted length and latches write errors in
/// the `AVIOContext`; this helper returns the length written or a negative
/// error code from the sink. Callers that ignore the C return value ignore it
/// here too.
fn avio_printf(io: &mut dyn AvioWrite, args: fmt::Arguments<'_>) -> i32 {
    let text = format!("{args}");
    match io.avio_write(text.as_bytes()) {
        Ok(n) => n as i32,
        Err(e) => e,
    }
}

/// `ff_hls_write_playlist_version()`.
pub fn ff_hls_write_playlist_version(out: &mut dyn AvioWrite, version: i32) {
    let _ = avio_printf(out, format_args!("#EXTM3U\n"));
    let _ = avio_printf(out, format_args!("#EXT-X-VERSION:{version}\n"));
}

/// `ff_hls_write_audio_rendition()`.
pub fn ff_hls_write_audio_rendition(
    out: &mut dyn AvioWrite,
    agroup: Option<&str>,
    filename: Option<&str>,
    language: Option<&str>,
    name_id: i32,
    is_default: i32,
    nb_channels: i32,
) {
    let (Some(agroup), Some(filename)) = (agroup, filename) else {
        return;
    };

    let _ = avio_printf(
        out,
        format_args!("#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"group_{agroup}\""),
    );
    let _ = avio_printf(
        out,
        format_args!(
            ",NAME=\"audio_{name_id}\",DEFAULT={},",
            if is_default != 0 { "YES" } else { "NO" }
        ),
    );
    if let Some(language) = language {
        let _ = avio_printf(out, format_args!("LANGUAGE=\"{language}\","));
    }
    if nb_channels != 0 {
        let _ = avio_printf(out, format_args!("CHANNELS=\"{nb_channels}\","));
    }
    let _ = avio_printf(out, format_args!("URI=\"{filename}\"\n"));
}

/// `ff_hls_write_subtitle_rendition()`.
pub fn ff_hls_write_subtitle_rendition(
    out: &mut dyn AvioWrite,
    sgroup: &str,
    filename: Option<&str>,
    language: Option<&str>,
    sname: Option<&str>,
    name_id: i32,
    is_default: i32,
) {
    let Some(filename) = filename else {
        return;
    };

    let _ = avio_printf(
        out,
        format_args!("#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"{sgroup}\""),
    );
    if let Some(sname) = sname {
        let _ = avio_printf(out, format_args!(",NAME=\"{sname}\","));
    } else {
        let _ = avio_printf(out, format_args!(",NAME=\"subtitle_{name_id}\","));
    }
    let _ = avio_printf(
        out,
        format_args!("DEFAULT={},", if is_default != 0 { "YES" } else { "NO" }),
    );
    if let Some(language) = language {
        let _ = avio_printf(out, format_args!("LANGUAGE=\"{language}\","));
    }
    let _ = avio_printf(out, format_args!("URI=\"{filename}\"\n"));
}

/// `ff_hls_write_stream_info()`.
pub fn ff_hls_write_stream_info(
    st: Option<&AVStream>,
    out: &mut dyn AvioWrite,
    bandwidth: i32,
    avg_bandwidth: i32,
    filename: Option<&str>,
    agroup: Option<&str>,
    codecs: Option<&str>,
    ccgroup: Option<&str>,
    sgroup: Option<&str>,
) {
    let Some(filename) = filename else {
        return;
    };

    if bandwidth == 0 {
        // av_log(NULL, AV_LOG_WARNING,
        //         "Bandwidth info not available, set audio and video bitrates\n");
        return;
    }

    let _ = avio_printf(out, format_args!("#EXT-X-STREAM-INF:BANDWIDTH={bandwidth}"));
    if avg_bandwidth != 0 {
        let _ = avio_printf(out, format_args!(",AVERAGE-BANDWIDTH={avg_bandwidth}"));
    }
    if let Some(st) = st {
        if st.codecpar.width > 0 && st.codecpar.height > 0 {
            let _ = avio_printf(
                out,
                format_args!(",RESOLUTION={}x{}", st.codecpar.width, st.codecpar.height),
            );
        }
    }
    if let Some(codecs) = codecs {
        if !codecs.is_empty() {
            let _ = avio_printf(out, format_args!(",CODECS=\"{codecs}\""));
        }
    }
    if let Some(agroup) = agroup {
        if !agroup.is_empty() {
            let _ = avio_printf(out, format_args!(",AUDIO=\"group_{agroup}\""));
        }
    }
    if let Some(ccgroup) = ccgroup {
        if !ccgroup.is_empty() {
            let _ = avio_printf(out, format_args!(",CLOSED-CAPTIONS=\"{ccgroup}\""));
        }
    }
    if let Some(sgroup) = sgroup {
        if !sgroup.is_empty() {
            let _ = avio_printf(out, format_args!(",SUBTITLES=\"{sgroup}\""));
        }
    }
    let _ = avio_printf(out, format_args!("\n{filename}\n\n"));
}

/// `ff_hls_write_playlist_header()`.
pub fn ff_hls_write_playlist_header(
    out: &mut dyn AvioWrite,
    version: i32,
    allowcache: i32,
    target_duration: i32,
    sequence: i64,
    playlist_type: u32,
    iframe_mode: i32,
) {
    ff_hls_write_playlist_version(out, version);
    if allowcache == 0 || allowcache == 1 {
        let _ = avio_printf(
            out,
            format_args!(
                "#EXT-X-ALLOW-CACHE:{}\n",
                if allowcache == 0 { "NO" } else { "YES" }
            ),
        );
    }
    let _ = avio_printf(
        out,
        format_args!("#EXT-X-TARGETDURATION:{target_duration}\n"),
    );
    let _ = avio_printf(out, format_args!("#EXT-X-MEDIA-SEQUENCE:{sequence}\n"));
    // av_log(NULL, AV_LOG_VERBOSE, "EXT-X-MEDIA-SEQUENCE:%"PRId64"\n", sequence);

    if playlist_type == PLAYLIST_TYPE_EVENT {
        let _ = avio_printf(out, format_args!("#EXT-X-PLAYLIST-TYPE:EVENT\n"));
    } else if playlist_type == PLAYLIST_TYPE_VOD {
        let _ = avio_printf(out, format_args!("#EXT-X-PLAYLIST-TYPE:VOD\n"));
    }
    if iframe_mode != 0 {
        let _ = avio_printf(out, format_args!("#EXT-X-I-FRAMES-ONLY\n"));
    }
}

/// `ff_hls_write_init_file()`.
pub fn ff_hls_write_init_file(
    out: &mut dyn AvioWrite,
    filename: &str,
    byterange_mode: i32,
    size: i64,
    pos: i64,
) {
    let _ = avio_printf(out, format_args!("#EXT-X-MAP:URI=\"{filename}\""));
    if byterange_mode != 0 {
        let _ = avio_printf(out, format_args!(",BYTERANGE=\"{size}@{pos}\""));
    }
    let _ = avio_printf(out, format_args!("\n"));
}

/// `static (int64_t, u32, u32)` days-since-epoch to civil date.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// UTC broken-down time: `(year, month 1..=12, day, hour, min, sec)`.
fn utc_parts(tt: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = tt.div_euclid(86_400);
    let secs = tt.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    (
        y,
        m,
        d,
        (secs / 3600) as u32,
        ((secs % 3600) / 60) as u32,
        (secs % 60) as u32,
    )
}

/// `ff_hls_write_file_entry()`.
///
/// Returns 0 on success, `AVERROR(EINVAL)` when `filename` is NULL or
/// `AVERROR_UNKNOWN` when the C strftime call would fail.
pub fn ff_hls_write_file_entry(
    out: &mut dyn AvioWrite,
    insert_discont: i32,
    byterange_mode: i32,
    duration: f64,
    round_duration: i32,
    size: i64,
    pos: i64,
    baseurl: Option<&str>,
    filename: Option<&str>,
    prog_date_time: Option<&mut f64>,
    _iframe_mode: i32,
) -> i32 {
    let Some(filename) = filename else {
        return averror(EINVAL);
    };

    if insert_discont != 0 {
        let _ = avio_printf(out, format_args!("#EXT-X-DISCONTINUITY\n"));
    }
    if round_duration != 0 {
        // C: avio_printf(out, "#EXTINF:%ld,\n", lrint(duration));
        let rounded = duration.round_ties_even() as i64;
        let _ = avio_printf(out, format_args!("#EXTINF:{rounded},\n"));
    } else {
        // C: avio_printf(out, "#EXTINF:%f,\n", duration);
        let _ = avio_printf(out, format_args!("#EXTINF:{duration:.6},\n"));
    }
    if byterange_mode != 0 {
        let _ = avio_printf(out, format_args!("#EXT-X-BYTERANGE:{size}@{pos}\n"));
    }

    if let Some(prog_date_time) = prog_date_time {
        let tt = *prog_date_time as i64;
        let milli =
            ((1000.0 * (*prog_date_time - tt as f64)).round_ties_even() as i32).clamp(0, 999);
        let (year, month, day, hour, min, sec) = utc_parts(tt);
        // C: strftime(buf0, sizeof(buf0), "%Y-%m-%dT%H:%M:%S", tm)
        // and strftime(buf1, sizeof(buf1), "%z", tm).
        // Documented limit: Rust std has no localtime; UTC (+0000) is used.
        let buf0 = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}");
        let buf1 = "+0000";
        if buf0.is_empty() {
            // av_log(NULL, AV_LOG_DEBUG, "strftime error in ff_hls_write_file_entry\n");
            return AVERROR_UNKNOWN;
        }
        let _ = avio_printf(
            out,
            format_args!("#EXT-X-PROGRAM-DATE-TIME:{buf0}.{milli:03}{buf1}\n"),
        );
        *prog_date_time += duration;
    }
    if let Some(baseurl) = baseurl {
        let _ = avio_printf(out, format_args!("{baseurl}"));
    }
    let _ = avio_printf(out, format_args!("{filename}\n"));

    0
}

/// `ff_hls_write_end_list()`.
pub fn ff_hls_write_end_list(out: &mut dyn AvioWrite) {
    let _ = avio_printf(out, format_args!("#EXT-X-ENDLIST\n"));
}
