//! Vorbis comment parsing (`libavformat/vorbiscomment.c` read path +
//! `ff_vorbis_comment` in `oggparsevorbis.c`) and writing
//! (`ff_vorbiscomment_write`).

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVRational, av_base64_decode_to_vec, av_rescale, av_rescale_q,
};

use crate::chapter::ogm_chapter;

/// `ff_vorbiscomment_metadata_conv`.
const METADATA_CONV: &[(&str, &str)] = &[
    ("ALBUMARTIST", "album_artist"),
    ("TRACKNUMBER", "track"),
    ("DISCNUMBER", "disc"),
    ("DISCSUBTITLE", "disc_subtitle"),
    ("DESCRIPTION", "comment"),
];

fn convert_key(key: &str) -> String {
    METADATA_CONV
        .iter()
        .find(|(from, _)| from.eq_ignore_ascii_case(key))
        .map_or_else(|| key.to_string(), |(_, to)| (*to).to_string())
}

/// Write-direction `ff_metadata_conv` with the VorbisComment table: the
/// generic key becomes the native Ogg spelling (`album_artist` ->
/// `ALBUMARTIST`, ...). `av_dict_get` matches case-insensitively unless
/// `AV_DICT_MATCH_CASE` is set, which the mux path does not.
fn convert_key_to_native(key: &str) -> &str {
    METADATA_CONV
        .iter()
        .find(|(_, generic)| generic.eq_ignore_ascii_case(key))
        .map_or(key, |(native, _)| *native)
}

/// `ff_vorbiscomment_write`'s chapter timestamp line:
/// `CHAPTER%03d=%02d:%02d:%02d.%03d`.
///
/// `s` and `ms` go through the C `int` locals: `av_rescale()` and
/// `av_rescale_q()` return `int64_t` which is truncated on assignment.
#[must_use]
pub fn chapter_time(i: usize, chp: &AVChapter) -> String {
    let s = av_rescale(
        chp.start,
        i64::from(chp.time_base.num),
        i64::from(chp.time_base.den),
    ) as i32;
    let h = s / 3600;
    let m = (s / 60) % 60;
    let ms = av_rescale_q(chp.start, chp.time_base, AVRational::new(1, 1000)) as i32 % 1000;
    let s = s % 60;
    format!("CHAPTER{i:03}={h:02}:{m:02}:{s:02}.{ms:03}")
}

/// `ff_vorbiscomment_write`'s `nb_chapters` cap: "Vorbis comment only
/// supports 1000 chapters".
fn capped_chapters(chapters: &[AVChapter]) -> &[AVChapter] {
    &chapters[..chapters.len().min(1000)]
}

/// Number of comment entries the chapter trailer contributes
/// (`cm_count`): one timestamp entry plus one per chapter metadata tag.
fn chapter_comment_count(chapters: &[AVChapter]) -> usize {
    capped_chapters(chapters)
        .iter()
        .map(|ch| ch.metadata.len() + 1)
        .sum()
}

/// Length of the VorbisComment payload `ff_vorbiscomment_length` computes
/// (`ffio_open_null_buf` + `ff_vorbiscomment_write`).
#[must_use]
pub fn comment_length(meta: &[(String, String)], vendor: &str, chapters: &[AVChapter]) -> usize {
    let mut len = 4 + vendor.len() + 4;
    for (key, value) in meta {
        len += 4 + convert_key_to_native(key).len() + 1 + value.len();
    }
    if !meta.is_empty() {
        for (i, chp) in capped_chapters(chapters).iter().enumerate() {
            let time = chapter_time(i, chp);
            len += 4 + time.len();
            for (key, value) in &chp.metadata {
                let key_len = if key == "title" { 4 } else { key.len() };
                len += 4 + 10 + key_len + 1 + value.len();
            }
        }
    }
    len
}

/// `ff_vorbiscomment_write`: vendor string, comment count, then each
/// `key=value` entry as `le32(len) key '=' value`, followed by the chapter
/// trailer.
///
/// The chapter trailer is only written when `meta` is non-empty: in C it is
/// inside `if (dict)`, and an empty `AVDictionary` is the NULL pointer.
pub fn write_comment(
    out: &mut Vec<u8>,
    meta: &[(String, String)],
    vendor: &str,
    chapters: &[AVChapter],
) {
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor.as_bytes());
    if meta.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return;
    }
    let count = meta.len() + chapter_comment_count(chapters);
    out.extend_from_slice(&(count as u32).to_le_bytes());
    for (key, value) in meta {
        let key = convert_key_to_native(key);
        out.extend_from_slice(&((key.len() + 1 + value.len()) as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        out.push(b'=');
        out.extend_from_slice(value.as_bytes());
    }
    for (i, chp) in capped_chapters(chapters).iter().enumerate() {
        let time = chapter_time(i, chp);
        out.extend_from_slice(&(time.len() as u32).to_le_bytes());
        out.extend_from_slice(time.as_bytes());
        // avio_write(pb, chapter_time, 10) is the "CHAPTERxxx" key prefix;
        // the trailing metadata tags are re-keyed with it.
        let prefix = &time.as_bytes()[..10];
        for (key, value) in &chp.metadata {
            let key_out: &[u8] = if key == "title" {
                b"NAME"
            } else {
                key.as_bytes()
            };
            out.extend_from_slice(&((10 + key_out.len() + 1 + value.len()) as u32).to_le_bytes());
            out.extend_from_slice(prefix);
            out.extend_from_slice(key_out);
            out.push(b'=');
            out.extend_from_slice(value.as_bytes());
        }
    }
}

/// `ff_vorbis_comment`: parse a Vorbis comment block into `meta`.
///
/// This is the `parse_picture = 0` form: `METADATA_BLOCK_PICTURE` is stored
/// as an ordinary tag. `CHAPTERxxx` tags are still consumed into
/// `ctx.chapters` (like every `ff_vorbis_comment` call). Returns the number
/// of metadata updates, or a negative AVERROR.
pub fn parse_comment(
    ctx: &mut AVFormatContext,
    buf: &[u8],
    meta: &mut Vec<(String, String)>,
) -> Result<i32, i32> {
    parse_comment_inner(ctx, buf, meta, None)
}

/// `ff_vorbis_comment(..., parse_picture = 1)` plus the picture streams:
/// `METADATA_BLOCK_PICTURE` entries are base64-decoded and handed to
/// [`crate::picture::parse_picture`] (a new attached-picture stream on
/// `ctx`), and are never stored as tags - exactly like
/// `vorbis_parse_single_comment`.
///
/// Parsing errors of the picture blocks are swallowed like the C warning
/// path (`goto end`), so the comment parse itself still succeeds.
pub fn parse_comment_pictures(
    ctx: &mut AVFormatContext,
    idx: usize,
    buf: &[u8],
) -> Result<i32, i32> {
    // The metadata dictionary of the stream is updated in place while `ctx`
    // is also passed to the picture parser, so move it out temporarily.
    let mut meta = std::mem::take(&mut ctx.streams[idx].metadata);
    let mut pictures = Vec::new();
    let ret = parse_comment_inner(ctx, buf, &mut meta, Some(&mut pictures));
    ctx.streams[idx].metadata = meta;
    for pic in pictures {
        // ff_flac_parse_picture's error is logged and ignored upstream.
        let _ = crate::picture::parse_picture(ctx, &pic);
    }
    ret
}

/// `ff_vorbis_comment` body. `pictures` is the `parse_picture` flag: when
/// `Some`, `METADATA_BLOCK_PICTURE` values are decoded and collected instead
/// of being added to `meta`.
fn parse_comment_inner(
    ctx: &mut AVFormatContext,
    buf: &[u8],
    meta: &mut Vec<(String, String)>,
    mut pictures: Option<&mut Vec<Vec<u8>>>,
) -> Result<i32, i32> {
    if buf.len() < 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut p = 0usize;
    let vendor_len = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
    p += 4;
    if vendor_len < 0 || (buf.len() - p) as i64 - 4 < i64::from(vendor_len) {
        return Err(AVERROR_INVALIDDATA);
    }
    p += vendor_len as usize;
    let mut n = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
    p += 4;

    let mut updates = 0i32;
    while buf.len().saturating_sub(p) >= 4 && n > 0 {
        let s = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
        p += 4;
        if s < 0 || (buf.len() - p) < s as usize {
            break;
        }
        let entry = &buf[p..p + s as usize];
        if let Some(eq) = entry.iter().position(|&b| b == b'=') {
            if eq > 0 && eq + 1 < entry.len() {
                let key = String::from_utf8_lossy(&entry[..eq]).to_string();
                let value = String::from_utf8_lossy(&entry[eq + 1..]).to_string();
                if let Some(pics) = pictures.as_deref_mut() {
                    if key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") {
                        // int len = AV_BASE64_DECODE_SIZE(vl);
                        // ret = av_base64_decode(pict, v, len);
                        // if (ret > 0) ret = ff_flac_parse_picture(as, ...);
                        if let Ok(decoded) = av_base64_decode_to_vec(&entry[eq + 1..]) {
                            if !decoded.is_empty() {
                                pics.push(decoded);
                            }
                        }
                        p += s as usize;
                        n -= 1;
                        continue;
                    }
                }
                if !ogm_chapter(ctx, &key, &value) {
                    let key = convert_key(&key);
                    if let Some(existing) = meta.iter_mut().find(|(k, _)| *k == key) {
                        existing.1.push(';');
                        existing.1.push_str(&value);
                    } else {
                        meta.push((key, value));
                    }
                    updates += 1;
                }
            }
        }
        p += s as usize;
        n -= 1;
    }
    Ok(updates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_comment_roundtrips_through_parser() {
        let meta = vec![
            ("album_artist".to_string(), "Artist".to_string()),
            ("title".to_string(), "T".to_string()),
        ];
        let mut out = Vec::new();
        write_comment(&mut out, &meta, "vendor", &[]);
        assert_eq!(out.len(), comment_length(&meta, "vendor", &[]));

        // Vendor and count as written by ff_vorbiscomment_write.
        assert_eq!(&out[0..4], &6u32.to_le_bytes());
        assert_eq!(&out[4..10], b"vendor");
        assert_eq!(&out[10..14], &2u32.to_le_bytes());
        // The generic key was converted to its native spelling.
        assert_eq!(&out[14..18], &(18u32).to_le_bytes());
        assert_eq!(&out[18..36], b"ALBUMARTIST=Artist");

        // The read path converts back to the generic key.
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut parsed = Vec::new();
        parse_comment(&mut ctx, &out, &mut parsed).unwrap();
        assert_eq!(
            parsed,
            vec![
                ("album_artist".to_string(), "Artist".to_string()),
                ("title".to_string(), "T".to_string())
            ]
        );
    }

    #[test]
    fn write_comment_without_metadata_is_vendor_and_zero_count() {
        let mut out = Vec::new();
        write_comment(&mut out, &[], "ffmpeg", &[]);
        assert_eq!(out, b"\x06\x00\x00\x00ffmpeg\x00\x00\x00\x00");
    }

    #[test]
    fn chapter_trailer_appended_after_tags() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(ogm_chapter(&mut ctx, "CHAPTER000", "00:00:01.500"));
        assert!(ogm_chapter(&mut ctx, "CHAPTER000NAME", "Intro"));
        let meta = vec![("title".to_string(), "T".to_string())];
        let mut out = Vec::new();
        write_comment(&mut out, &meta, "v", &ctx.chapters);
        assert_eq!(out.len(), comment_length(&meta, "v", &ctx.chapters));

        let text = String::from_utf8_lossy(&out);
        // av_rescale() rounds the seconds field while ms is exact: 1500 ms
        // is written as 00:00:02.500 (upstream quirk, AV_ROUND_NEAR_INF).
        assert!(text.contains("CHAPTER000=00:00:02.500"));
        assert!(text.contains("CHAPTER000NAME=Intro"));
        // One dict entry + timestamp + NAME.
        assert_eq!(&out[5..9], &3u32.to_le_bytes());
    }

    #[test]
    fn empty_metadata_drops_chapter_trailer() {
        let mut ctx = AVFormatContext::new("t.ogg");
        assert!(ogm_chapter(&mut ctx, "CHAPTER000", "00:00:01.500"));
        let mut out = Vec::new();
        write_comment(&mut out, &[], "v", &ctx.chapters);
        assert_eq!(out, b"\x01\x00\x00\x00v\x00\x00\x00\x00");
    }

    #[test]
    fn parsing_chapter_tags_fills_context() {
        let mut buf = Vec::new();
        write_comment(
            &mut buf,
            &[("title".to_string(), "T".to_string())],
            "v",
            &[AVChapter {
                id: 7,
                time_base: AVRational::new(1, 1000),
                // A whole second: av_rescale()'s rounding is exact here.
                start: 2000,
                end: 2500,
                metadata: vec![("title".to_string(), "Intro".to_string())],
            }],
        );
        let mut ctx = AVFormatContext::new("t.ogg");
        let mut meta = Vec::new();
        parse_comment(&mut ctx, &buf, &mut meta).unwrap();
        // The written key uses the chapter index, not its id.
        assert_eq!(ctx.chapters.len(), 1);
        assert_eq!(ctx.chapters[0].id, 0);
        assert_eq!(ctx.chapters[0].start, 2000);
        assert_eq!(
            ctx.chapters[0].metadata,
            vec![("title".into(), "Intro".into())]
        );
        assert_eq!(meta, vec![("title".to_string(), "T".to_string())]);
    }
}
