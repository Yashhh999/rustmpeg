//! FLAC metadata-block payload processing of `libavformat/flacdec.c`
//! (`flac_read_header`) and the helpers it calls.
//!
//! Ported literally:
//! * `flac_parse_block_header()` (`libavcodec/flac.h`).
//! * `ff_vorbis_comment()`, `vorbis_parse_single_comment()` and
//!   `ogm_chapter()` (`libavformat/oggparsevorbis.c`), including the
//!   base64 `METADATA_BLOCK_PICTURE` cover-art path and the
//!   native->generic `ff_metadata_conv()` direction of
//!   `libavformat/metadata.c`.
//! * The `FLAC_METADATA_TYPE_CUESHEET` branch of `flac_read_header()` and
//!   `avpriv_new_chapter()` (`libavformat/demux_utils.c`).
//! * The `FLAC_METADATA_TYPE_SEEKTABLE` branch via `ff_add_index_entry()`
//!   with `AVINDEX_KEYFRAME` (the index entry plumbing already lives in
//!   `rustmpeg-format-core::seek`).
//!
//! # Adaptations and limits
//!
//! * `AVDictionary` values are UTF-8 `String`s, so comment keys/values are
//!   decoded with `String::from_utf8_lossy` after truncation at the first
//!   NUL byte (C treats them as NUL-terminated byte strings). Well-formed
//!   Vorbis comments are UTF-8 and byte-identical.
//! * `av_dict_set()` with `AV_DICT_APPEND` is the `rustmpeg-util` port, so
//!   repeated tags keep upstream's `old;new` merging.
//! * `AVFormatContext.event_flags` (`AVFMT_EVENT_FLAG_METADATA_UPDATED`) has
//!   no local counterpart; the `updates` count returned by
//!   [`parse_vorbis_comment`] is exposed instead.
//! * Reads past a metadata block body behave like the
//!   `AV_INPUT_BUFFER_PADDING_SIZE` zero padding upstream allocates, never a
//!   panic (the CUESHEET index list is not bounds checked in C either).
//! * `sscanf()` patterns are emulated for the decimal conversions used here
//!   (width-limited `%d`, literal separators); embedded NUL bytes truncate
//!   the C strings exactly like `strlen`.

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_format_core::seek::{ff_add_index_entry, AVIndexEntry, AVINDEX_KEYFRAME};
use rustmpeg_util::opt::{
    av_dict_get, av_dict_set, c_strtol, AVDictionary, AV_DICT_APPEND, AV_DICT_DEDUP,
    AV_DICT_MULTIKEY,
};
use rustmpeg_util::{
    av_base64_decode, av_base64_decode_size, AVERROR_INVALIDDATA, AV_NOPTS_VALUE, AVRational,
};

use crate::picture::{parse_picture_with_options, PictureParseOptions};

/// `FLAC_METADATA_TYPE_STREAMINFO` (libavcodec/flac.h).
pub const FLAC_METADATA_TYPE_STREAMINFO: u8 = 0;
/// `FLAC_METADATA_TYPE_PADDING`.
pub const FLAC_METADATA_TYPE_PADDING: u8 = 1;
/// `FLAC_METADATA_TYPE_APPLICATION`.
pub const FLAC_METADATA_TYPE_APPLICATION: u8 = 2;
/// `FLAC_METADATA_TYPE_SEEKTABLE`.
pub const FLAC_METADATA_TYPE_SEEKTABLE: u8 = 3;
/// `FLAC_METADATA_TYPE_VORBIS_COMMENT`.
pub const FLAC_METADATA_TYPE_VORBIS_COMMENT: u8 = 4;
/// `FLAC_METADATA_TYPE_CUESHEET`.
pub const FLAC_METADATA_TYPE_CUESHEET: u8 = 5;
/// `FLAC_METADATA_TYPE_PICTURE`.
pub const FLAC_METADATA_TYPE_PICTURE: u8 = 6;
/// `FLAC_METADATA_TYPE_INVALID`.
pub const FLAC_METADATA_TYPE_INVALID: u8 = 127;

/// `SEEKPOINT_SIZE` (flacdec.c): one seek point is 18 bytes.
pub const SEEKPOINT_SIZE: usize = 18;

/// `ff_vorbiscomment_metadata_conv` as `(native, generic)` pairs.
pub const VORBISCOMMENT_METADATA_CONV: &[(&str, &str)] = &[
    ("ALBUMARTIST", "album_artist"),
    ("TRACKNUMBER", "track"),
    ("DISCNUMBER", "disc"),
    ("DISCSUBTITLE", "disc_subtitle"),
    ("DESCRIPTION", "comment"),
];

/// `flac_parse_block_header()`: `(last, type, size)` of a 4-byte metadata
/// block header.
#[must_use]
pub fn parse_block_header(header: &[u8; 4]) -> (bool, u8, usize) {
    let tmp = header[0];
    let last = tmp & 0x80 != 0;
    let typ = tmp & 0x7F;
    let size = ((header[1] as usize) << 16) | ((header[2] as usize) << 8) | header[3] as usize;
    (last, typ, size)
}

/// `fci->chapter_ids_monotonic` of `avpriv_new_chapter()`: the local
/// `AVFormatContext` does not carry the `FormatContextInternal` state, so the
/// demuxer owns it.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChapterIdState {
    /// Whether chapter ids have been monotonically increasing so far.
    pub monotonic: bool,
}

/// `avpriv_new_chapter()`: create (or, for a repeated id, reuse and
/// overwrite) a chapter, storing `title` in its metadata.
///
/// Returns the chapter index, or `None` for the C `NULL` returns (`start >
/// end` or allocation failure - the latter cannot happen in Rust).
pub fn new_chapter(
    ctx: &mut AVFormatContext,
    state: &mut ChapterIdState,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) -> Option<usize> {
    if end != AV_NOPTS_VALUE && start > end {
        return None;
    }

    let mut chapter: Option<usize> = None;
    if ctx.chapters.is_empty() {
        state.monotonic = true;
    } else if !state.monotonic
        || ctx
            .chapters
            .last()
            .is_some_and(|c| c.id >= id)
    {
        for (i, c) in ctx.chapters.iter().enumerate() {
            if c.id == id {
                chapter = Some(i);
            }
        }
        if chapter.is_none() {
            state.monotonic = false;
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
    crate::dict::set(&mut ch.metadata, "title", title);
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
    Some(idx)
}

/// Byte at `i`, or 0: upstream reads from an `av_mallocz(size + padding)`
/// buffer, so bytes past the block body are zeros.
fn rb(buf: &[u8], i: usize) -> u8 {
    buf.get(i).copied().unwrap_or(0)
}

fn rd_be64(buf: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    for _ in 0..8 {
        v = (v << 8) | u64::from(rb(buf, *pos));
        *pos += 1;
    }
    v
}

/// C string content of `b`: bytes up to the first NUL, lossily UTF-8.
fn c_string(b: &[u8]) -> String {
    let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// `ff_metadata_conv(m, NULL, conv)`: map native keys to their generic
/// spelling, rebuilding the dictionary with `AV_DICT_MULTIKEY |
/// AV_DICT_DEDUP` exactly like `av_dict_set(&dst, ...)` in the C loop.
pub fn metadata_conv_to_generic(m: &mut Option<AVDictionary>) {
    if m.is_none() {
        return;
    }
    let src: Vec<(String, Option<String>)> = m
        .as_ref()
        .expect("dictionary exists")
        .entries()
        .iter()
        .map(|e| (e.key.clone(), e.value.clone()))
        .collect();
    let mut dst: Option<AVDictionary> = None;
    for (key, value) in src {
        let mut k = key.as_str();
        for (native, generic) in VORBISCOMMENT_METADATA_CONV {
            if k.eq_ignore_ascii_case(native) {
                k = generic;
                break;
            }
        }
        av_dict_set(
            &mut dst,
            Some(k),
            value.as_deref(),
            AV_DICT_MULTIKEY | AV_DICT_DEDUP,
        );
    }
    *m = dst;
}

/// `ff_vorbis_comment()`: parse a VORBIS_COMMENT block into `m`, handling
/// `METADATA_BLOCK_PICTURE` comments and `CHAPTERxxx` tags. Returns the
/// number of dictionary entries added (`updates`), or the upstream error.
pub fn parse_vorbis_comment(
    ctx: &mut AVFormatContext,
    m: &mut Option<AVDictionary>,
    buf: &[u8],
    parse_picture: bool,
    pic_opts: PictureParseOptions,
    chapter_state: &mut ChapterIdState,
) -> Result<i32, i32> {
    let end = buf.len();
    let mut updates = 0i32;

    // must have vendor_length and user_comment_list_length
    if end < 8 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut p = 0usize;
    let rd_le32 = |p: &mut usize| -> u32 {
        let v = u32::from_le_bytes([
            rb(buf, *p),
            rb(buf, *p + 1),
            rb(buf, *p + 2),
            rb(buf, *p + 3),
        ]);
        *p += 4;
        v
    };

    let s = rd_le32(&mut p) as i32;
    if s < 0 || end - p - 4 < s as usize {
        return Err(AVERROR_INVALIDDATA);
    }
    p += s as usize;

    let mut n = rd_le32(&mut p);
    while end - p >= 4 && n > 0 {
        let s = rd_le32(&mut p) as i32;
        if s < 0 || end - p < s as usize {
            break;
        }
        vorbis_parse_single_comment(
            ctx,
            m,
            &buf[p..p + s as usize],
            &mut updates,
            parse_picture,
            pic_opts,
            chapter_state,
        );
        p += s as usize;
        n -= 1;
    }

    metadata_conv_to_generic(m);
    Ok(updates)
}

/// `vorbis_parse_single_comment()`: one `KEY=VALUE` comment.
fn vorbis_parse_single_comment(
    ctx: &mut AVFormatContext,
    m: &mut Option<AVDictionary>,
    buf: &[u8],
    updates: &mut i32,
    parse_picture: bool,
    pic_opts: PictureParseOptions,
    chapter_state: &mut ChapterIdState,
) {
    let Some(eq) = buf.iter().position(|&b| b == b'=') else {
        return;
    };
    let tl = eq;
    let vl = buf.len() - tl - 1;
    if tl == 0 || vl == 0 {
        return;
    }
    let key = c_string(&buf[..tl]);
    let value = c_string(&buf[tl + 1..]);

    if key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") && parse_picture {
        // The binary FLAC picture structure is base64 encoded in the tag.
        let len = av_base64_decode_size(vl);
        let mut pict = vec![0u8; len];
        let mut ret = av_base64_decode(&mut pict, &buf[tl + 1..]);
        if ret > 0 {
            ret = match parse_picture_with_options(ctx, &pict, ret as usize, pic_opts) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        // ret < 0: upstream logs "Failed to parse cover art block." only.
        let _ = ret;
    } else if !ogm_chapter(ctx, &key, &value, chapter_state) {
        *updates += 1;
        if av_dict_get(m.as_ref(), &key, None, 0).is_some() {
            av_dict_set(m, Some(&key), Some(";"), AV_DICT_APPEND);
        }
        av_dict_set(m, Some(&key), Some(&value), AV_DICT_APPEND);
    }
}

/// C `isspace()` for the ASCII locale used by `sscanf`.
fn is_c_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// One `%<width>d` conversion of `sscanf` (leading whitespace, optional sign,
/// at most `width` characters of the conversion - the sign counts toward the
/// field width, as in C). Returns `None` when no digit was consumed.
fn scan_int(s: &[u8], pos: &mut usize, width: usize) -> Option<i32> {
    while *pos < s.len() && is_c_space(s[*pos]) {
        *pos += 1;
    }
    let mut remaining = width;
    let mut sign = 1i64;
    if *pos < s.len() && (s[*pos] == b'-' || s[*pos] == b'+') {
        if s[*pos] == b'-' {
            sign = -1;
        }
        *pos += 1;
        remaining = remaining.saturating_sub(1);
    }
    let start = *pos;
    let mut v: i64 = 0;
    while *pos < s.len() && s[*pos].is_ascii_digit() && *pos - start < remaining {
        v = v.wrapping_mul(10).wrapping_add(i64::from(s[*pos] - b'0'));
        *pos += 1;
    }
    if *pos == start {
        return None;
    }
    Some((sign.wrapping_mul(v)) as i32)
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
fn sscanf_chapter_time(val: &str) -> Option<(i32, i32, i32, i32)> {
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
fn ogm_chapter(
    ctx: &mut AVFormatContext,
    key: &str,
    val: &str,
    chapter_state: &mut ChapterIdState,
) -> bool {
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
        new_chapter(
            ctx,
            chapter_state,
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
        crate::dict::set(&mut ch.metadata, "title", Some(val));
        true
    } else {
        false
    }
}

/// `FLAC_METADATA_TYPE_CUESHEET` branch of `flac_read_header()`: one chapter
/// per track except the lead-out track, titled with the track ISRC.
pub fn parse_cuesheet(
    ctx: &mut AVFormatContext,
    state: &mut ChapterIdState,
    buf: &[u8],
    time_base: AVRational,
) -> Result<(), i32> {
    if buf.len() < 431 {
        return Err(AVERROR_INVALIDDATA);
    }
    // 128 media catalog + 8 lead-in + 1 flags + 258 reserved.
    let mut off = 395usize;
    let chapters = i32::from(rb(buf, off)).wrapping_sub(1);
    off += 1;
    if chapters <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    for _ in 0..chapters {
        if off + 36 > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = rd_be64(buf, &mut off);
        let track = rb(buf, off);
        off += 1;
        let isrc = c_string(&buf_span(buf, off, 12));
        off += 12;
        off += 14; // flags + 13 reserved
        let ti = rb(buf, off);
        off += 1;
        if ti == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        off += usize::from(ti) * 12;
        new_chapter(
            ctx,
            state,
            i64::from(track),
            time_base,
            start as i64,
            AV_NOPTS_VALUE,
            Some(&isrc),
        );
    }
    Ok(())
}

/// 12 bytes at `off` with the zero-padding semantics of [`rb`].
fn buf_span(buf: &[u8], off: usize, n: usize) -> Vec<u8> {
    (0..n).map(|i| rb(buf, off.wrapping_add(i))).collect()
}

/// `FLAC_METADATA_TYPE_SEEKTABLE` branch of `flac_read_header()`: every
/// 18-byte seek point becomes a keyframe index entry (only call this when
/// `AVFMT_FLAG_FAST_SEEK` is set, like upstream).
pub fn parse_seektable(
    entries: &mut Vec<AVIndexEntry>,
    nb_entries: &mut i32,
    allocated_size: &mut u32,
    buf: &[u8],
) {
    let seek_point_count = buf.len() / SEEKPOINT_SIZE;
    for i in 0..seek_point_count {
        let mut p = i * SEEKPOINT_SIZE;
        let timestamp = rd_be64(buf, &mut p) as i64;
        let pos = rd_be64(buf, &mut p) as i64;
        // skip number of samples
        ff_add_index_entry(
            entries,
            nb_entries,
            allocated_size,
            pos,
            timestamp,
            0,
            0,
            AVINDEX_KEYFRAME,
        );
    }
}

/// `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` post-processing of `flac_read_header`:
/// a valid mask replaces stream 0's channel layout and the tag is removed.
/// An invalid mask logs a warning upstream and stays in the metadata.
pub fn apply_channel_mask(ctx: &mut AVFormatContext) {
    const KEY: &str = "WAVEFORMATEXTENSIBLE_CHANNEL_MASK";
    let Some(value) = ctx
        .metadata
        .as_ref()
        .and_then(|m| m.get(KEY, None, 0))
        .and_then(|e| e.value.clone())
    else {
        return;
    };
    let (mask_long, _) = c_strtol(&value, 0);
    let mask = mask_long as u64;
    if mask == 0 || mask & !0x3ffffu64 != 0 {
        return;
    }
    if let Some(st) = ctx.streams.first_mut() {
        st.codecpar.ch_layout = rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(mask);
    }
    av_dict_set(&mut ctx.metadata, Some(KEY), None, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::seek::ff_index_search_timestamp;
    use rustmpeg_util::opt::AV_DICT_APPEND;

    fn dict(entries: &[(&str, &str)]) -> Option<AVDictionary> {
        let mut d = None;
        for (k, v) in entries {
            av_dict_set(&mut d, Some(k), Some(v), 0);
        }
        d
    }

    fn vorbis_block(vendor: &[u8], comments: &[&[u8]]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        b.extend_from_slice(vendor);
        b.extend_from_slice(&(comments.len() as u32).to_le_bytes());
        for c in comments {
            b.extend_from_slice(&(c.len() as u32).to_le_bytes());
            b.extend_from_slice(c);
        }
        b
    }

    #[test]
    fn block_header_fields() {
        let (last, typ, size) = parse_block_header(&[0x04, 0x00, 0x12, 0x34]);
        assert!(!last);
        assert_eq!(typ, 4);
        assert_eq!(size, 0x1234);
        let (last, typ, size) = parse_block_header(&[0x86, 0x01, 0x00, 0x00]);
        assert!(last);
        assert_eq!(typ, 6);
        assert_eq!(size, 0x10000);
    }

    #[test]
    fn vorbis_comment_tags_and_conv() {
        let mut ctx = AVFormatContext::new("t.flac");
        let mut state = ChapterIdState::default();
        let block = vorbis_block(
            b"vendor",
            &[
                b"ALBUMARTIST=AA",
                b"TRACKNUMBER=7",
                b"DESCRIPTION=Nice",
                b"artist=Alice",
                b"artist=Bob",
                b"NOEQUALS",
                b"EMPTY=",
            ],
        );
        let mut m = None;
        let updates = parse_vorbis_comment(
            &mut ctx,
            &mut m,
            &block,
            false,
            PictureParseOptions::default(),
            &mut state,
        )
        .unwrap();
        assert_eq!(updates, 5);
        let m = m.expect("dictionary");
        let get = |k: &str| {
            m.get(k, None, 0)
                .and_then(|e| e.value.as_deref())
                .map(str::to_string)
        };
        // Native keys were converted to the generic spelling.
        assert_eq!(get("album_artist"), Some("AA".into()));
        assert_eq!(get("track"), Some("7".into()));
        assert_eq!(get("comment"), Some("Nice".into()));
        assert_eq!(get("artist"), Some("Alice;Bob".into()));
        assert_eq!(get("NOEQUALS"), None);
    }

    #[test]
    fn vorbis_comment_malformed() {
        let mut ctx = AVFormatContext::new("t.flac");
        let mut state = ChapterIdState::default();
        let mut m = None;
        assert_eq!(
            parse_vorbis_comment(
                &mut ctx,
                &mut m,
                &[0; 7],
                false,
                PictureParseOptions::default(),
                &mut state
            ),
            Err(AVERROR_INVALIDDATA)
        );
        // vendor length beyond the block
        let mut b = 100u32.to_le_bytes().to_vec();
        b.extend_from_slice(&[0; 8]);
        assert_eq!(
            parse_vorbis_comment(
                &mut ctx,
                &mut m,
                &b,
                false,
                PictureParseOptions::default(),
                &mut state
            ),
            Err(AVERROR_INVALIDDATA)
        );
        // truncated comment list is tolerated (break)
        let mut b = 0u32.to_le_bytes().to_vec();
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&50u32.to_le_bytes());
        assert_eq!(
            parse_vorbis_comment(
                &mut ctx,
                &mut m,
                &b,
                false,
                PictureParseOptions::default(),
                &mut state
            ),
            Ok(0)
        );
    }

    #[test]
    fn sscanf_width_counts_the_sign() {
        // C sscanf("%2d", "-59") reads "-5" (the sign is one field byte).
        let mut p = 0;
        assert_eq!(scan_int(b"-59", &mut p, 2), Some(-5));
        assert_eq!(p, 2);
        // "%03d" on "-123" reads "-12".
        let mut p = 0;
        assert_eq!(scan_int(b"-123", &mut p, 3), Some(-12));
        assert_eq!(p, 3);
        // Leading whitespace does not count toward the width.
        let mut p = 0;
        assert_eq!(scan_int(b" 12", &mut p, 2), Some(12));
        assert_eq!(p, 3);
        // A sign without a digit is not a successful conversion.
        let mut p = 0;
        assert_eq!(scan_int(b"-", &mut p, 2), None);
    }

    #[test]
    fn ogm_chapters_create_and_name() {
        let mut ctx = AVFormatContext::new("t.flac");
        let mut state = ChapterIdState::default();
        assert!(ogm_chapter(&mut ctx, "CHAPTER001", "00:00:01.500", &mut state));
        assert!(ogm_chapter(&mut ctx, "CHAPTER001NAME", "Intro", &mut state));
        assert!(ogm_chapter(&mut ctx, "CHAPTER002", "00:01:02.250", &mut state));
        assert!(!ogm_chapter(&mut ctx, "CHAPTER002", "bogus", &mut state));
        assert!(!ogm_chapter(&mut ctx, "CHAPTER003NAME", "x", &mut state));
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].id, 1);
        assert_eq!(ctx.chapters[0].time_base, AVRational::new(1, 1000));
        assert_eq!(ctx.chapters[0].start, 1500);
        assert_eq!(
            ctx.chapters[0].metadata[0],
            ("title".to_string(), "Intro".to_string())
        );
        assert_eq!(ctx.chapters[1].start, 62250);
    }

    /// 431-byte header + one track of `indexes` index points.
    fn cuesheet(tracks: &[(u64, u8, &[u8; 12], u8)]) -> Vec<u8> {
        let mut b = vec![0u8; 395];
        b.push((tracks.len() + 1) as u8); // + lead-out
        for (start, number, isrc, indexes) in tracks {
            b.extend_from_slice(&start.to_be_bytes());
            b.push(*number);
            b.extend_from_slice(&isrc[..]);
            b.push(0); // flags
            b.extend_from_slice(&[0; 13]);
            b.push(*indexes);
            for _ in 0..*indexes {
                b.extend_from_slice(&[0; 12]);
            }
        }
        // lead-out track
        b.extend_from_slice(&0u64.to_be_bytes());
        b.push(170);
        b.extend_from_slice(&[0; 12]);
        b.push(0);
        b.extend_from_slice(&[0; 13]);
        b.push(0);
        b
    }

    #[test]
    fn cuesheet_chapters() {
        let mut ctx = AVFormatContext::new("t.flac");
        let mut state = ChapterIdState::default();
        let b = cuesheet(&[
            (0, 1, b"USRC17607839", 1),
            (1000, 2, b"USRC17607840", 1),
        ]);
        parse_cuesheet(&mut ctx, &mut state, &b, AVRational::new(1, 44100)).unwrap();
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].id, 1);
        assert_eq!(ctx.chapters[0].start, 0);
        assert_eq!(ctx.chapters[0].time_base, AVRational::new(1, 44100));
        assert_eq!(ctx.chapters[0].metadata[0].1, "USRC17607839");
        assert_eq!(ctx.chapters[1].start, 1000);
        assert_eq!(ctx.chapters[1].end, AV_NOPTS_VALUE);
        // Duplicate track number overwrites the same chapter.
        let b = cuesheet(&[(0, 1, b"AAAAAAAAAAAA", 1), (5, 1, b"BBBBBBBBBBBB", 1)]);
        parse_cuesheet(&mut ctx, &mut state, &b, AVRational::new(1, 44100)).unwrap();
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].metadata[0].1, "BBBBBBBBBBBB");
        assert_eq!(ctx.chapters[0].start, 5);
    }

    #[test]
    fn cuesheet_rejects_short_and_empty() {
        let mut ctx = AVFormatContext::new("t.flac");
        let mut state = ChapterIdState::default();
        assert_eq!(
            parse_cuesheet(&mut ctx, &mut state, &[0; 430], AVRational::new(1, 1)),
            Err(AVERROR_INVALIDDATA)
        );
        let b = cuesheet(&[]); // only the lead-out track -> 0 chapters
        assert_eq!(
            parse_cuesheet(&mut ctx, &mut state, &b, AVRational::new(1, 1)),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn seektable_entries_sorted_and_searched() {
        let mut b = Vec::new();
        for (ts, pos) in [(0u64, 100u64), (4096, 500), (8192, 900)] {
            b.extend_from_slice(&ts.to_be_bytes());
            b.extend_from_slice(&pos.to_be_bytes());
            b.extend_from_slice(&[0; 2]);
        }
        let mut entries = Vec::new();
        let mut nb = 0i32;
        let mut alloc = 0u32;
        parse_seektable(&mut entries, &mut nb, &mut alloc, &b);
        assert_eq!(nb, 3);
        assert_eq!(
            entries[..3].iter().map(|e| (e.timestamp, e.pos)).collect::<Vec<_>>(),
            vec![(0, 100), (4096, 500), (8192, 900)]
        );
        assert_eq!(
            ff_index_search_timestamp(&entries, nb, 4096, 0),
            1
        );
        assert_eq!(
            ff_index_search_timestamp(&entries, nb, 5000, 0),
            2
        );
        assert_eq!(
            ff_index_search_timestamp(&entries, nb, 5000, rustmpeg_format_core::avio::AVSEEK_FLAG_BACKWARD),
            1
        );
        // A placeholder (u64::MAX) is inserted at the front like upstream.
        let mut b2 = Vec::new();
        b2.extend_from_slice(&u64::MAX.to_be_bytes());
        b2.extend_from_slice(&0u64.to_be_bytes());
        b2.extend_from_slice(&0u16.to_be_bytes());
        parse_seektable(&mut entries, &mut nb, &mut alloc, &b2);
        assert_eq!(nb, 4);
        assert_eq!(entries[0].timestamp, -1);
    }

    #[test]
    fn channel_mask_applied_and_removed() {
        let mut ctx = AVFormatContext::new("t.flac");
        ctx.new_stream();
        let mut d = dict(&[
            ("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", "0xb"),
            ("artist", "A"),
        ]);
        ctx.metadata = d.take();
        apply_channel_mask(&mut ctx);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.mask, 0xb);
        assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 3);
        assert!(ctx.metadata.as_ref().unwrap().get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, 0).is_none());
        assert!(ctx.metadata.as_ref().unwrap().get("artist", None, 0).is_some());

        // Invalid masks are ignored (kept in metadata).
        for bad in ["0", "0x40000", "junk"] {
            let mut ctx = AVFormatContext::new("t.flac");
            ctx.new_stream();
            ctx.metadata = dict(&[("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", bad)]);
            apply_channel_mask(&mut ctx);
            assert!(ctx.metadata.as_ref().unwrap().get("WAVEFORMATEXTENSIBLE_CHANNEL_MASK", None, 0).is_some());
        }
    }

    #[test]
    fn append_flag_matches_util() {
        // Sanity: the parser's repeated-tag merge uses AV_DICT_APPEND.
        let mut d = dict(&[("k", "a")]);
        av_dict_set(&mut d, Some("k"), Some(";"), AV_DICT_APPEND);
        av_dict_set(&mut d, Some("k"), Some("b"), AV_DICT_APPEND);
        assert_eq!(d.unwrap().get("k", None, 0).unwrap().value.as_deref(), Some("a;b"));
    }
}
