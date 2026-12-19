//! `cue ` / `adtl` chapters (`libavformat/wavdec.c`) and the local port of
//! `avpriv_new_chapter()` (`libavformat/demux_utils.c`).
//!
//! The `cue ` chunk creates one `AVChapter` per cue entry with
//! `time_base = 1/sample_rate`, `start` = the cue's sample offset and
//! `end = AV_NOPTS_VALUE`. A later `LIST`/`adtl` chunk attaches `labl` labels
//! to the chapters by cue id.

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::AVRational;

/// `FormatContextInternal.chapter_ids_monotonic` of `avpriv_new_chapter()`:
/// the local context does not carry the internal state, so the demuxer owns it.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChapterIdState {
    /// Whether chapter ids have been monotonically increasing so far.
    pub monotonic: bool,
}

/// `avio_rl32()` with the C `AVIOContext.eof_reached` latch: a short read sets
/// `*eof` and yields the zero-padded value (reading exactly four bytes does
/// not set it).
pub fn rl32_eof(io: &mut dyn AvioRead, eof: &mut bool) -> u32 {
    let mut b = [0u8; 4];
    match io.avio_read(&mut b) {
        Ok(4) => u32::from_le_bytes(b),
        Ok(n) => {
            *eof = true;
            let mut v = [0u8; 4];
            v[..n].copy_from_slice(&b[..n]);
            u32::from_le_bytes(v)
        }
        Err(_) => {
            *eof = true;
            0
        }
    }
}

/// `avio_r8()` with the eof latch (see [`rl32_eof`]).
fn r8_eof(io: &mut dyn AvioRead, eof: &mut bool) -> u8 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0],
        _ => {
            *eof = true;
            0
        }
    }
}

/// `avio_get_str()`: read at most `maxlen` bytes into `buf`, stopping after a
/// NUL; when `buf` fills first, drain the rest up to the next NUL or `maxlen`.
/// Returns the number of bytes consumed (or a negative `maxlen`). `eof` is the
/// caller's `AVIOContext.eof_reached` latch, set by every short read.
pub fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8], eof: &mut bool) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // reserve one byte for the terminating 0
    let buflen = ((buf.len() - 1) as i32).min(maxlen);
    let mut i: i32 = 0;
    while i < buflen {
        let c = r8_eof(io, eof);
        buf[i as usize] = c;
        if c == 0 {
            return i + 1;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    while i < maxlen {
        if r8_eof(io, eof) == 0 {
            return i + 1;
        }
        i += 1;
    }
    maxlen
}

/// `av_dict_set(&metadata, key, value, 0)` over the crate's
/// `Vec<(String, String)>` stand-in for `AVDictionary`, including the
/// flat-array AVDictionary behaviour: an overwritten entry is removed by
/// swapping the last entry into its slot, then the new entry is appended;
/// a `None` value only removes.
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
/// where C returns `NULL` (end before start; allocation failure cannot happen
/// in Rust).
pub fn new_chapter(
    ctx: &mut AVFormatContext,
    state: &mut ChapterIdState,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) -> Option<usize> {
    if end != rustmpeg_util::AV_NOPTS_VALUE && start > end {
        return None;
    }

    let mut chapter: Option<usize> = None;
    if ctx.chapters.is_empty() {
        state.monotonic = true;
    } else if !state.monotonic || ctx.chapters[ctx.chapters.len() - 1].id >= id {
        for (i, ch) in ctx.chapters.iter().enumerate() {
            if ch.id == id {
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
            ctx.chapters.push(Default::default());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_chapter_monotonic_ids_append() {
        let mut ctx = AVFormatContext::new("x.wav");
        let mut state = ChapterIdState::default();
        let tb = AVRational::new(1, 8000);
        assert_eq!(
            new_chapter(&mut ctx, &mut state, 1, tb, 10, i64::MIN, None),
            Some(0)
        );
        assert_eq!(
            new_chapter(&mut ctx, &mut state, 2, tb, 20, i64::MIN, None),
            Some(1)
        );
        assert!(state.monotonic);
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].start, 10);
        assert_eq!(ctx.chapters[0].end, i64::MIN);
    }

    #[test]
    fn new_chapter_duplicate_id_replaces_in_place() {
        let mut ctx = AVFormatContext::new("x.wav");
        let mut state = ChapterIdState::default();
        let tb = AVRational::new(1, 8000);
        new_chapter(&mut ctx, &mut state, 5, tb, 10, i64::MIN, Some("first"));
        new_chapter(&mut ctx, &mut state, 5, tb, 99, i64::MIN, None);
        assert_eq!(ctx.chapters.len(), 1);
        assert_eq!(ctx.chapters[0].start, 99);
        // title removed by av_dict_set(..., NULL, 0)
        assert!(ctx.chapters[0].metadata.is_empty());
    }

    #[test]
    fn new_chapter_non_monotonic_ids_search_existing() {
        let mut ctx = AVFormatContext::new("x.wav");
        let mut state = ChapterIdState::default();
        let tb = AVRational::new(1, 8000);
        new_chapter(&mut ctx, &mut state, 7, tb, 10, i64::MIN, None);
        new_chapter(&mut ctx, &mut state, 3, tb, 20, i64::MIN, None);
        assert!(!state.monotonic);
        // id 7 is no longer "the last id", but the search still finds it.
        new_chapter(&mut ctx, &mut state, 7, tb, 30, i64::MIN, Some("later"));
        assert_eq!(ctx.chapters.len(), 2);
        assert_eq!(ctx.chapters[0].start, 30);
        assert_eq!(
            ctx.chapters[0].metadata,
            vec![("title".to_string(), "later".to_string())]
        );
    }

    #[test]
    fn new_chapter_rejects_end_before_start() {
        let mut ctx = AVFormatContext::new("x.wav");
        let mut state = ChapterIdState::default();
        assert_eq!(
            new_chapter(&mut ctx, &mut state, 1, AVRational::new(1, 1), 10, 5, None),
            None
        );
        assert!(ctx.chapters.is_empty());
    }

    #[test]
    fn dict_set_moves_overwritten_entry_to_end() {
        let mut m = vec![
            ("a".to_string(), "1".to_string()),
            ("title".to_string(), "t".to_string()),
            ("b".to_string(), "2".to_string()),
        ];
        dict_set(&mut m, "title", Some("new"));
        // swap_remove of "title" pulled "b" into slot 1, then the new title was appended.
        assert_eq!(
            m,
            vec![
                ("a".to_string(), "1".to_string()),
                ("b".to_string(), "2".to_string()),
                ("title".to_string(), "new".to_string()),
            ]
        );
    }

    #[test]
    fn avio_get_str_stops_at_nul_and_drains() {
        let bytes = b"abc\0def\0";
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(bytes);
        let mut buf = [0u8; 8];
        let mut eof = false;
        assert_eq!(avio_get_str(&mut io, 7, &mut buf, &mut eof), 4);
        assert_eq!(&buf[..4], b"abc\0");
        // 3 bytes left: "def" plus its NUL inside a 7-byte maxlen.
        assert_eq!(avio_get_str(&mut io, 7, &mut buf, &mut eof), 4);
        assert_eq!(&buf[..4], b"def\0");
        assert!(!eof);
    }

    #[test]
    fn avio_get_str_truncated_sets_eof() {
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(b"ab");
        let mut buf = [0u8; 8];
        let mut eof = false;
        assert_eq!(avio_get_str(&mut io, 7, &mut buf, &mut eof), 3);
        assert_eq!(&buf[..3], b"ab\0");
        assert!(eof);
    }

    #[test]
    fn avio_get_str_full_buffer_drains_to_nul() {
        let bytes = b"abcdefgh\0";
        let mut io = rustmpeg_format_core::avio::MemoryIo::from_slice(bytes);
        let mut buf = [0u8; 5];
        let mut eof = false;
        assert_eq!(avio_get_str(&mut io, 100, &mut buf, &mut eof), 9);
        assert_eq!(&buf, b"abcd\0");
        assert!(!eof);
    }
}
