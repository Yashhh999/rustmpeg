//! `ogm_chapter()` (`libavformat/oggparsevorbis.c`) and its two helpers
//! `avpriv_new_chapter()` (`libavformat/demux_utils.c`) and the
//! `av_dict_set()` overwrite behaviour, FFmpeg release/9.1.
//!
//! `ff_vorbis_comment()` runs every comment that is not an attached picture
//! through `ogm_chapter()`: `CHAPTERxxx=HH:MM:SS.mmm` creates an `AVChapter`
//! with `time_base` 1/1000 and `CHAPTERxxxNAME=title` renames it. Consumed
//! tags never become stream metadata.
//!
//! # Local model
//!
//! * `FormatContextInternal.chapter_ids_monotonic` (the cache inside
//!   `avpriv_new_chapter`) is not a field of the local `AVFormatContext`.
//!   Chapters are only ever appended or overwritten in place by id, so the
//!   cached flag always equals "the current chapter ids are strictly
//!   increasing"; [`new_chapter`] recomputes it instead of carrying state.
//!   (Once an id that is not larger than the last one is appended the list
//!   stays non-increasing forever, and a strictly increasing list can only
//!   come from monotonic appends.)
//! * `av_dict_set(&chapter->metadata, "title", ...)` runs on the crate-wide
//!   `Vec<(String, String)>` dictionary stand-in; [`dict_set`] reproduces the
//!   flat-array `AVDictionary` overwrite (the entry is removed by swapping
//!   the last entry into its slot, then the new one is appended).
//! * `sscanf()` conversions are ported by hand ([`scan_int`]): leading
//!   whitespace, optional sign, decimal digits, with the field width counting
//!   every consumed character (sign included). A failed conversion does not
//!   push the consumed sign back (unlike C); that is only observable for
//!   malformed keys. Accumulator overflow is undefined behaviour in C; the
//!   port wraps like a two's complement `int`.

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{AV_NOPTS_VALUE, AVRational};

/// `av_dict_set(metadata, key, value, 0)` over the crate's
/// `Vec<(String, String)>` stand-in, including the flat-array
/// `AVDictionary` behaviour: an overwritten entry is removed by swapping
/// the last entry into its slot, then the new entry is appended; a `None`
/// value only removes.
pub fn dict_set(metadata: &mut Vec<(String, String)>, key: &str, value: Option<&str>) {
    if let Some(pos) = metadata
        .iter()
        .position(|(k, _)| k.eq_ignore_ascii_case(key))
    {
        metadata.swap_remove(pos);
    }
    if let Some(v) = value {
        metadata.push((key.to_string(), v.to_string()));
    }
}

/// `avpriv_new_chapter()`: append a chapter, or update the existing chapter
/// with the same id (keeping its slot). Returns the chapter index, or `None`
/// where C returns `NULL` (end before start; allocation failure cannot
/// happen in Rust).
pub fn new_chapter(
    ctx: &mut AVFormatContext,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) -> Option<usize> {
    if end != AV_NOPTS_VALUE && start > end {
        return None;
    }

    // `chapter_ids_monotonic`: recomputed (see the module docs).
    let monotonic = ctx.chapters.windows(2).all(|w| w[0].id < w[1].id);
    let mut chapter: Option<usize> = None;
    if !ctx.chapters.is_empty() && (!monotonic || ctx.chapters[ctx.chapters.len() - 1].id >= id) {
        for (i, ch) in ctx.chapters.iter().enumerate() {
            if ch.id == id {
                chapter = Some(i);
            }
        }
    }

    let idx = match chapter {
        Some(i) => i,
        None => {
            ctx.chapters.push(AVChapter::default());
            ctx.chapters.len() - 1
        }
    };
    let ch = &mut ctx.chapters[idx];
    dict_set(&mut ch.metadata, "title", title);
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

/// C `isspace()` for the ASCII locale used by `sscanf`.
fn is_c_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// One `%<width>d` conversion of `sscanf`: leading whitespace (not counted
/// in the width), an optional sign, then decimal digits. Returns `None` when
/// no digit was consumed.
pub fn scan_int(s: &[u8], pos: &mut usize, width: usize) -> Option<i32> {
    let mut p = *pos;
    while p < s.len() && is_c_space(s[p]) {
        p += 1;
    }
    let mut consumed = 0usize;
    let mut sign = 1i64;
    if p < s.len() && consumed < width && (s[p] == b'-' || s[p] == b'+') {
        if s[p] == b'-' {
            sign = -1;
        }
        p += 1;
        consumed += 1;
    }
    let start = p;
    let mut v: i64 = 0;
    while p < s.len() && consumed < width && s[p].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add(i64::from(s[p] - b'0'));
        p += 1;
        consumed += 1;
    }
    if p == start {
        return None;
    }
    *pos = p;
    Some(sign.wrapping_mul(v) as i32)
}

fn expect_byte(s: &[u8], pos: &mut usize, c: u8) -> bool {
    if s.get(*pos) == Some(&c) {
        *pos += 1;
        true
    } else {
        false
    }
}

/// `sscanf(val, "%02d:%02d:%02d.%03d", &h, &m, &s, &ms) == 4`.
pub fn sscanf_chapter_time(val: &str) -> Option<(i32, i32, i32, i32)> {
    let s = val.as_bytes();
    let mut p = 0usize;
    let h = scan_int(s, &mut p, 2)?;
    if !expect_byte(s, &mut p, b':') {
        return None;
    }
    let m = scan_int(s, &mut p, 2)?;
    if !expect_byte(s, &mut p, b':') {
        return None;
    }
    let sec = scan_int(s, &mut p, 2)?;
    if !expect_byte(s, &mut p, b'.') {
        return None;
    }
    let ms = scan_int(s, &mut p, 3)?;
    Some((h, m, sec, ms))
}

/// `ogm_chapter()`: `CHAPTERxxx=HH:MM:SS.mmm` creates a millisecond chapter,
/// `CHAPTERxxxNAME=title` renames it. Returns whether the tag was consumed.
pub fn ogm_chapter(ctx: &mut AVFormatContext, key: &str, val: &str) -> bool {
    let keylen = key.len();
    let kb = key.as_bytes();
    if keylen < 9 || !kb[..7].eq_ignore_ascii_case(b"CHAPTER") {
        return false;
    }
    let mut p = 0usize;
    let Some(cnum) = scan_int(&kb[7..], &mut p, 3) else {
        return false;
    };
    if keylen <= 10 {
        let Some((h, m, s, ms)) = sscanf_chapter_time(val) else {
            return false;
        };
        // C computes the start in `int`; i64 keeps every real value exact.
        new_chapter(
            ctx,
            i64::from(cnum),
            AVRational::new(1, 1000),
            i64::from(ms) + 1000 * (i64::from(s) + 60 * (i64::from(m) + 60 * i64::from(h))),
            AV_NOPTS_VALUE,
            None,
        );
        true
    } else if kb[keylen - 4..].eq_ignore_ascii_case(b"NAME") {
        let Some(ch) = ctx.chapters.iter_mut().find(|c| c.id == i64::from(cnum)) else {
            return false;
        };
        dict_set(&mut ch.metadata, "title", Some(val));
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_tags_create_and_name() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(ogm_chapter(&mut ctx, "CHAPTER001", "00:00:01.500"));
        assert_eq!(ctx.chapters.len(), 1);
        assert_eq!(ctx.chapters[0].id, 1);
        assert_eq!(ctx.chapters[0].time_base, AVRational::new(1, 1000));
        assert_eq!(ctx.chapters[0].start, 1500);
        assert_eq!(ctx.chapters[0].end, AV_NOPTS_VALUE);

        assert!(ogm_chapter(&mut ctx, "CHAPTER001NAME", "Intro"));
        assert_eq!(
            ctx.chapters[0].metadata,
            vec![("title".into(), "Intro".into())]
        );
        // Replacing the title keeps a single entry (av_dict_set swap+append).
        assert!(ogm_chapter(&mut ctx, "chapter001name", "Other"));
        assert_eq!(
            ctx.chapters[0].metadata,
            vec![("title".into(), "Other".into())]
        );

        assert!(ogm_chapter(&mut ctx, "CHAPTER002", "00:01:02.250"));
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[1].id, 2);
        assert_eq!(ctx.chapters[1].start, 62_250);
    }

    #[test]
    fn non_chapter_and_malformed_tags_are_not_consumed() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(!ogm_chapter(&mut ctx, "TITLE", "x"));
        assert!(!ogm_chapter(&mut ctx, "CHAPTER", "00:00:00.000")); // keylen 7
        assert!(!ogm_chapter(&mut ctx, "CHAPTER001", "bogus"));
        assert!(!ogm_chapter(&mut ctx, "CHAPTER001NAME", "orphan"));
        assert!(!ogm_chapter(&mut ctx, "CHAPTER001FOO", "x"));
        assert!(ctx.chapters.is_empty());
    }

    #[test]
    fn timestamp_chapter_accepts_trailing_garbage() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(ogm_chapter(&mut ctx, "CHAPTER010", "00:00:02.500xyz"));
        assert_eq!(ctx.chapters[0].start, 2500);
    }

    #[test]
    fn duplicate_ids_update_in_place() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(ogm_chapter(&mut ctx, "CHAPTER001", "00:00:01.000"));
        assert!(ogm_chapter(&mut ctx, "CHAPTER002", "00:00:02.000"));
        // Non-monotonic: id 1 again updates the first chapter.
        assert!(ogm_chapter(&mut ctx, "CHAPTER001", "00:00:03.000"));
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].start, 3000);
        assert_eq!(ctx.chapters[1].start, 2000);
    }

    #[test]
    fn scan_int_matches_scanf_width_semantics() {
        let mut p = 0;
        assert_eq!(scan_int(b"001NAME", &mut p, 3), Some(1));
        assert_eq!(p, 3);
        let mut p = 0;
        assert_eq!(scan_int(b"-123", &mut p, 3), Some(-12));
        let mut p = 0;
        assert_eq!(scan_int(b"  7", &mut p, 3), Some(7));
        let mut p = 0;
        assert_eq!(scan_int(b"x", &mut p, 3), None);
        assert_eq!(sscanf_chapter_time("00:00:00.000"), Some((0, 0, 0, 0)));
        assert_eq!(sscanf_chapter_time("01:02:03.004"), Some((1, 2, 3, 4)));
        assert_eq!(sscanf_chapter_time("00:00:00"), None);
    }
}
