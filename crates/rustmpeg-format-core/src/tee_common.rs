//! `libavformat/tee_common.c` -- common code for the tee muxer and protocol
//! (FFmpeg release/9.1).
//!
//! Ported literally:
//! - [`ff_tee_parse_slave_options`] (`ff_tee_parse_slave_options`)
//! - the static constants `slave_opt_open` (`"["`), `slave_opt_close`
//!   (`"]"`) and `slave_opt_delim` (`":]"`)
//!
//! # Rust model
//!
//! * `char *slave` is `&str`; `char **filename` is `&mut String` and receives
//!   the suffix pointer target (`*filename = p` / `p + 1`) as an owned copy.
//!   On failure `filename` is left untouched, like the C code.
//! * `AVDictionary **options` is `&mut Option<AVDictionary>` (the local
//!   dictionary representation).
//! * `void *log` is dropped: the two `av_log` error messages are not emitted.
//!
//! # Documented skips
//!
//! * `av_log(log, AV_LOG_ERROR, "No option found near \"%s\"\n", p)` and
//!   `av_log(log, AV_LOG_ERROR, "Unterminated slave options in \"%s\"\n",
//!   slave)` are not emitted (no log context is threaded through the port).
//! * `av_dict_free(options)` on failure is [`rustmpeg_util::opt::av_dict_free`],
//!   which clears the dictionary to `None` exactly like the C call.
//!
//! # Traps
//!
//! * Only a single leading `[` is skipped before parsing options: `[[a=b]]`
//!   starts option parsing at the second `[` and fails.
//! * `"[]name"` has no options (`strspn(slave + 1, "]") != 0`) and yields
//!   `"name"`, while a bare non-bracketed string is passed through unchanged.
//! * After the last option the remainder starts after exactly one `]`
//!   character; extra `]` characters stay part of the filename.
//! * On any parse error (including unterminated options) the whole dictionary
//!   is freed, discarding options parsed before the error.

#![allow(clippy::doc_markdown, clippy::must_use_candidate)]

use rustmpeg_util::opt::{
    AV_DICT_DONT_STRDUP_KEY, AV_DICT_DONT_STRDUP_VAL, AVDictionary, av_dict_free,
    av_dict_set, av_opt_get_key_value,
};

use crate::errno::EINVAL;

/// `slave_opt_open` (`tee_common.c`).
pub const SLAVE_OPT_OPEN: &str = "[";
/// `slave_opt_close` (`tee_common.c`).
pub const SLAVE_OPT_CLOSE: &str = "]";
/// `slave_opt_delim` (`tee_common.c`): must contain the close token too.
pub const SLAVE_OPT_DELIM: &str = ":]";

/// `strspn` on a slice starting at byte offset `start`: returns the number of
/// leading bytes that occur in `accept`.
fn strspn_from(bytes: &[u8], start: usize, accept: &str) -> usize {
    let accept = accept.as_bytes();
    bytes[start.min(bytes.len())..]
        .iter()
        .take_while(|b| accept.contains(b))
        .count()
}

/// `ff_tee_parse_slave_options(void *log, char *slave, AVDictionary **options,
/// char **filename)` (`tee_common.c`).
///
/// Parses an optional `[key=value:...]` prefix from `slave`, storing parsed
/// pairs into `options` and the remaining filename into `filename`. Returns
/// `0` on success or a negative `AVERROR` code on failure.
pub fn ff_tee_parse_slave_options(
    slave: &str,
    options: &mut Option<AVDictionary>,
    filename: &mut String,
) -> i32 {
    let bytes = slave.as_bytes();

    // if (!strspn(slave, slave_opt_open)) { *filename = slave; return 0; }
    if strspn_from(bytes, 0, SLAVE_OPT_OPEN) == 0 {
        *filename = slave.to_string();
        return 0;
    }
    // p = slave + 1;
    let mut p = 1usize;
    // if (strspn(p, slave_opt_close)) { *filename = (char *)p + 1; return 0; }
    if strspn_from(bytes, p, SLAVE_OPT_CLOSE) != 0 {
        *filename = slave.get(p + 1..).unwrap_or("").to_string();
        return 0;
    }
    loop {
        let mut key: Option<String> = None;
        let mut val = String::new();
        let ret = av_opt_get_key_value(
            slave,
            &mut p,
            "=",
            SLAVE_OPT_DELIM,
            0,
            &mut key,
            &mut val,
        );
        if ret < 0 {
            // av_log(log, AV_LOG_ERROR, "No option found near \"%s\"\n", p);
            return fail(options, ret);
        }
        let ret = av_dict_set(
            options,
            key.as_deref(),
            Some(val.as_str()),
            AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
        );
        if ret < 0 {
            return fail(options, ret);
        }
        // if (strspn(p, slave_opt_close)) break;
        if strspn_from(bytes, p, SLAVE_OPT_CLOSE) != 0 {
            break;
        }
        // if (!*p) { av_log(... "Unterminated slave options in \"%s\"\n", slave);
        //            ret = AVERROR(EINVAL); goto fail; }
        if bytes.get(p).copied().unwrap_or(0) == 0 {
            return fail(options, -EINVAL);
        }
        // p++;
        p += 1;
    }
    // *filename = (char *)p + 1;
    *filename = slave.get(p + 1..).unwrap_or("").to_string();
    0
}

/// The `fail:` label of `ff_tee_parse_slave_options`: `av_dict_free(options);
/// return ret;`.
fn fail(options: &mut Option<AVDictionary>, ret: i32) -> i32 {
    av_dict_free(options);
    ret
}
