/*
 * Various muxing utility functions
 * Copyright (c) 2000, 2001, 2002 Fabrice Bellard
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavformat/mux_utils.c` -- pure mux utility helpers (FFmpeg 9.1).
//!
//! Ported literally:
//! - [`ff_parse_creation_time_metadata`] (dictionary + `av_parse_time`)
//! - [`ff_standardize_creation_time`] (dictionary normalization)
//!
//! # Documented skips
//!
//! The following `mux_utils.c` functions depend on AVOutputFormat codec-tag
//! tables, AVIO seek/write IO, or URL open/close plumbing and are not ported
//! here: `avformat_query_codec`, `ff_format_shift_data`,
//! `ff_format_output_open`.

use rustmpeg_util::opt::{av_dict_get, av_dict_set, AVDictionary, AV_DICT_IGNORE_SUFFIX};
use rustmpeg_util::parseutils::av_parse_time;

/// Port of `ff_parse_creation_time_metadata()`.
///
/// Returns:
/// - `Ok(Some(timestamp))` when `creation_time` exists and parses (C returns 1),
///   `timestamp` is in microseconds or seconds depending on `return_seconds`.
/// - `Ok(None)` when missing (C returns 0).
/// - `Err(ret)` on parse failure (C returns `ret`).
pub fn ff_parse_creation_time_metadata(
    metadata: Option<&AVDictionary>,
    return_seconds: bool,
) -> Result<Option<i64>, i32> {
    let Some(entry) = av_dict_get(metadata, "creation_time", None, AV_DICT_IGNORE_SUFFIX) else {
        return Ok(None);
    };
    let Some(value) = entry.value.as_deref() else {
        return Err(rustmpeg_util::error::AVERROR_INVALIDDATA);
    };
    let mut parsed_timestamp: i64 = 0;
    let ret = av_parse_time(&mut parsed_timestamp, value, false);
    if ret >= 0 {
        let ts = if return_seconds {
            parsed_timestamp / 1_000_000
        } else {
            parsed_timestamp
        };
        Ok(Some(ts))
    } else {
        Err(ret)
    }
}

/// Port of `ff_standardize_creation_time()`.
///
/// On success updates/sets `creation_time` to the canonical
/// `YYYY-MM-DDTHH:MM:SS.ffffffZ` form.
/// Returns `Ok(true)` when metadata was present and rewritten, `Ok(false)`
/// when absent, or `Err(ret)` on parse failure.
pub fn ff_standardize_creation_time(metadata: &mut Option<AVDictionary>) -> Result<bool, i32> {
    let Some(ts) = ff_parse_creation_time_metadata(metadata.as_ref(), false)? else {
        return Ok(false);
    };
    let s = format_timestamp_us(ts);
    av_dict_set(metadata, Some("creation_time"), Some(&s), 0);
    Ok(true)
}

fn format_timestamp_us(ts_us: i64) -> String {
    // Mirrors avpriv_dict_set_timestamp's UTC formatting.
    let mut t = ts_us;
    let neg = t < 0;
    if neg {
        t = -t;
    }
    let us = (t % 1_000_000) as i64;
    let secs = t / 1_000_000;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    let (year, month, day) = civil_from_days(days);
    let sign = if neg { "-" } else { "" };
    format!("{sign}{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{us:06}Z")
}

// Howard Hinnant civil_from_days, public domain.
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as i64, d as i64)
}

