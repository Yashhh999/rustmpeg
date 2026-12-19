//! `APEv2` tag reader/writer — port of `libavformat/apetag.c` (release/9.1).
//!
//! `tta.c` calls `ff_ape_parse_tag()` after reading the seek table (upstream
//! only when the input is seekable) and `ttaenc.c` calls `ff_ape_write_tag()`
//! at the end of `write_trailer()`.  Text fields land in
//! `AVFormatContext::metadata` with `av_dict_set` semantics; the writer
//! serialises that dictionary as an `APEv2` tag (header + items + footer).
//!
//! Documented limits (no `todo!()`):
//! * Binary APE items (cover art, ...) are consumed but not materialised as
//!   attachment streams: upstream `ape_tag_read_field` creates a stream per
//!   binary field and either attaches a picture or stores extradata.  Text
//!   metadata is unaffected.
//! * `AVDictionary` values are Rust `String`s; the C code keeps raw bytes in
//!   the dictionary (`av_dict_set` stops at the first NUL either way).
//! * The local `AvioRead` trait has no seekability query, so the demuxer
//!   parses a tag whenever the loaded file ends with a valid APE footer
//!   (upstream gates the call on `pb->seekable & AVIO_SEEKABLE_NORMAL`).

use std::fmt::Write as _;

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::opt::{AVDictionary, av_dict_get, av_dict_set};
use rustmpeg_util::{AVERROR_INVALIDDATA, av_parse_time};

/// `APE_TAG_PREAMBLE`.
pub const APE_TAG_PREAMBLE: &[u8; 8] = b"APETAGEX";
/// `APE_TAG_VERSION`.
pub const APE_TAG_VERSION: u32 = 2000;
/// `APE_TAG_FOOTER_BYTES`.
pub const APE_TAG_FOOTER_BYTES: i64 = 32;
/// `APE_TAG_HEADER_BYTES`.
pub const APE_TAG_HEADER_BYTES: i64 = 32;

const APE_TAG_FLAG_CONTAINS_HEADER: u32 = 1 << 31;
const APE_TAG_FLAG_IS_HEADER: u32 = 1 << 29;
const APE_TAG_FLAG_IS_BINARY: u32 = 1 << 1;

const APE_TAG_MAX_SIZE: u32 = 1024 * 1024 * 16;
const APE_TAG_MAX_FIELDS: u32 = 65536;
const APE_TAG_KEY_MAX: usize = 1024;
/// `filename[1024]` in `ape_tag_read_field`.
const APE_TAG_FILENAME_MAX: usize = 1024;
/// `AV_INPUT_BUFFER_PADDING_SIZE` (libavcodec/defs.h, 9.1).
const AV_INPUT_BUFFER_PADDING_SIZE: i64 = 64;

/// Minimal reader over the fully loaded file bytes with `AVIOContext`
/// semantics: reads past EOF return short counts / zero bytes.
struct SliceIo<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceIo<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `avio_r8()`: 0 at EOF.
    fn r8(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let c = self.data[self.pos];
            self.pos += 1;
            c
        } else {
            0
        }
    }

    /// `avio_rl32()`.
    fn rl32(&mut self) -> u32 {
        u32::from(self.r8())
            | u32::from(self.r8()) << 8
            | u32::from(self.r8()) << 16
            | u32::from(self.r8()) << 24
    }

    /// `avio_read()`: may return a short count at EOF.
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let n = buf.len().min(self.data.len().saturating_sub(self.pos));
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }

    /// `avio_skip()`.
    fn skip(&mut self, n: u64) {
        let target = (self.pos as u64).saturating_add(n);
        self.pos = usize::try_from(target).unwrap_or(usize::MAX);
    }

    /// `avio_seek(..., SEEK_SET)`; seeking past EOF is allowed.
    fn seek(&mut self, pos: u64) {
        self.pos = usize::try_from(pos).unwrap_or(usize::MAX);
    }

    /// Bytes consumed by `avio_get_str(pb, maxlen, buf, buflen)`: it keeps
    /// reading until the NUL even past `buflen`, so consumption is
    /// `min(maxlen, buflen - 1)` unless a NUL is found earlier.
    fn get_str(&mut self, maxlen: usize) -> usize {
        let limit = maxlen.min(APE_TAG_FILENAME_MAX - 1);
        let mut i = 0usize;
        while i < limit {
            let c = self.r8();
            i += 1;
            if c == 0 {
                break;
            }
        }
        i
    }
}

/// Port of `ape_tag_read_field`.
///
/// Text fields are stored in `metadata` (`av_dict_set` semantics).  Binary
/// fields are consumed exactly like upstream but create no attachment
/// stream (documented limit).
fn ape_tag_read_field(r: &mut SliceIo<'_>, metadata: &mut Option<AVDictionary>) -> i32 {
    let size = i64::from(r.rl32()); // field size
    let flags = i64::from(r.rl32()); // field flags
    let mut key = String::new();
    let mut c = 0u8;
    for _ in 0..APE_TAG_KEY_MAX - 1 {
        c = r.r8();
        if !(0x20..=0x7e).contains(&c) {
            break;
        }
        key.push(c as char);
    }
    if c != 0 {
        return -1;
    }
    if size > i64::from(i32::MAX) - AV_INPUT_BUFFER_PADDING_SIZE {
        return AVERROR_INVALIDDATA;
    }
    let Ok(size_usize) = usize::try_from(size) else {
        return AVERROR_INVALIDDATA;
    };
    if flags & i64::from(APE_TAG_FLAG_IS_BINARY) != 0 {
        // Upstream reads the NUL-terminated filename, then either attaches
        // the picture or stores the remainder as stream extradata.  No
        // attachment streams in this port: consume exactly the same bytes.
        let ret = r.get_str(size_usize);
        if size_usize <= ret {
            return 0;
        }
        r.skip(u64::try_from(size_usize - ret).unwrap_or(u64::MAX));
    } else {
        let mut value = Vec::new();
        if value.try_reserve_exact(size_usize).is_err() {
            return -12; // AVERROR(ENOMEM)
        }
        value.resize(size_usize, 0);
        let n = r.read(&mut value);
        // C: value[c] = 0; av_dict_set(..., DONT_STRDUP_VAL) -> strlen.
        let end = value[..n].iter().position(|&b| b == 0).unwrap_or(n);
        let value = String::from_utf8_lossy(&value[..end]).into_owned();
        av_dict_set(metadata, Some(&key), Some(&value), 0);
    }
    0
}

/// Port of `ff_ape_parse_tag()` over the already loaded file bytes: parses
/// the trailing `APEv2` tag into `ctx.metadata` and returns the offset where
/// the tag starts (0 when there is no tag).
pub fn ape_parse_tag(data: &[u8], ctx: &mut AVFormatContext) -> i64 {
    let file_size = data.len() as i64;
    if file_size < APE_TAG_FOOTER_BYTES {
        return 0;
    }
    let mut r = SliceIo::new(data);
    r.seek((file_size - APE_TAG_FOOTER_BYTES) as u64);

    let mut buf = [0u8; 8];
    if r.read(&mut buf) != 8 {
        return 0;
    }
    if &buf != APE_TAG_PREAMBLE {
        return 0;
    }
    let val = r.rl32(); // APE tag version
    if val > APE_TAG_VERSION {
        return 0;
    }

    // C: tag_bytes - APE_TAG_FOOTER_BYTES is unsigned arithmetic.
    let mut tag_bytes = r.rl32(); // tag size
    if tag_bytes.wrapping_sub(APE_TAG_FOOTER_BYTES as u32) > APE_TAG_MAX_SIZE {
        return 0;
    }
    if i64::from(tag_bytes) > file_size - APE_TAG_FOOTER_BYTES {
        return 0;
    }

    let fields = r.rl32(); // number of fields
    if fields > APE_TAG_MAX_FIELDS {
        return 0;
    }

    let val = r.rl32(); // flags
    if val & APE_TAG_FLAG_IS_HEADER != 0 {
        return 0;
    }

    r.seek((file_size - i64::from(tag_bytes)) as u64);

    if val & APE_TAG_FLAG_CONTAINS_HEADER != 0 {
        tag_bytes = tag_bytes.wrapping_add(APE_TAG_HEADER_BYTES as u32);
    }

    let tag_start = file_size - i64::from(tag_bytes);

    for _ in 0..fields {
        if ape_tag_read_field(&mut r, &mut ctx.metadata) < 0 {
            break;
        }
    }

    tag_start
}

fn wl32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// `string_is_ascii()`.
fn string_is_ascii(s: &str) -> bool {
    s.bytes().all(|b| (0x20..=0x7e).contains(&b))
}

/// `strlen()` on a Rust string: stop at the first NUL, as the C string would.
fn c_str(s: &str) -> &str {
    &s[..s.find('\0').unwrap_or(s.len())]
}

/// Days since 1970-01-01 -> (year, month, day) (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// `gmtime_r()` fields for a Unix second count.
fn gmtime(seconds: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = seconds.div_euclid(86_400);
    let secs = seconds.rem_euclid(86_400);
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

/// Port of `ff_dict_set_timestamp()` (libavformat/utils.c): store
/// `%Y-%m-%dT%H:%M:%S.%06dZ` in UTC.
fn set_timestamp(metadata: &mut Option<AVDictionary>, key: &str, timestamp: i64) -> i32 {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let (y, mo, d, h, mi, s) = gmtime(seconds);
    let year = if y < 0 {
        format!("-{:04}", -y)
    } else {
        format!("{y:04}")
    };
    let mut text = format!("{year}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}");
    let usec = microsecs + i32::from(microsecs < 0) * 1_000_000;
    let _ = write!(text, ".{usec:06}Z");
    av_dict_set(metadata, Some(key), Some(&text), 0)
}

/// Port of `ff_standardize_creation_time()`: re-format an existing
/// `creation_time` value as ISO-8601.  Returns 0 when absent, the
/// `av_parse_time` error on a bad value, or the `av_dict_set` result.
fn standardize_creation_time(metadata: &mut Option<AVDictionary>) -> i32 {
    let Some(dict) = metadata.as_ref() else {
        return 0;
    };
    let Some(entry) = av_dict_get(Some(dict), "creation_time", None, 0) else {
        return 0;
    };
    let value = entry.value.clone().unwrap_or_default();
    let mut timestamp = 0i64;
    let ret = av_parse_time(&mut timestamp, &value, false);
    if ret < 0 {
        return ret;
    }
    set_timestamp(metadata, "creation_time", timestamp)
}

/// Port of `ff_ape_write_tag()`: serialise `ctx.metadata` as an `APEv2` tag
/// (header + items + footer) into `io`.  Writes nothing when the dictionary
/// is empty or every key is skipped as non-ASCII.
///
/// As in C, `creation_time` is first canonicalised in place.
///
/// # Errors
/// Returns the error code reported by `io` when writing the tag bytes fails.
pub fn ape_write_tag(ctx: &mut AVFormatContext, io: &mut dyn AvioWrite) -> Result<(), i32> {
    let _ = standardize_creation_time(&mut ctx.metadata);

    let mut items: Vec<u8> = Vec::new();
    let mut count = 0u32;
    if let Some(dict) = ctx.metadata.as_ref() {
        for e in dict.entries() {
            let key = c_str(&e.key);
            if !string_is_ascii(key) {
                continue;
            }
            let value = c_str(e.value.as_deref().unwrap_or(""));
            wl32(&mut items, value.len() as u32); // value length
            wl32(&mut items, 0); // item flags
            items.extend_from_slice(key.as_bytes());
            items.push(0); // avio_put_str
            items.extend_from_slice(value.as_bytes());
            count += 1;
        }
    }
    if count == 0 {
        return Ok(());
    }

    let size = items.len() as u32 + APE_TAG_FOOTER_BYTES as u32;
    // header
    io.avio_write(APE_TAG_PREAMBLE)?; // id
    io.avio_write(&APE_TAG_VERSION.to_le_bytes())?; // version
    io.avio_write(&size.to_le_bytes())?;
    io.avio_write(&count.to_le_bytes())?;
    // flags
    io.avio_write(&(APE_TAG_FLAG_CONTAINS_HEADER | APE_TAG_FLAG_IS_HEADER).to_le_bytes())?;
    io.avio_write(&[0u8; 8])?; // reserved

    io.avio_write(&items)?;

    // footer
    io.avio_write(APE_TAG_PREAMBLE)?; // id
    io.avio_write(&APE_TAG_VERSION.to_le_bytes())?; // version
    io.avio_write(&size.to_le_bytes())?; // size
    io.avio_write(&count.to_le_bytes())?; // tag count
    io.avio_write(&APE_TAG_FLAG_CONTAINS_HEADER.to_le_bytes())?; // flags
    io.avio_write(&[0u8; 8])?; // reserved
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_util::opt::av_dict_count;

    fn dict(pairs: &[(&str, &str)]) -> Option<AVDictionary> {
        let mut d = None;
        for (k, v) in pairs {
            av_dict_set(&mut d, Some(k), Some(v), 0);
        }
        d
    }

    fn entry_value(d: &Option<AVDictionary>, key: &str) -> Option<String> {
        av_dict_get(d.as_ref(), key, None, 0).and_then(|e| e.value.clone())
    }

    fn ctx_with_metadata(pairs: &[(&str, &str)]) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("t.tta");
        ctx.metadata = dict(pairs);
        ctx
    }

    #[test]
    fn write_empty_dictionary_is_no_op() {
        let mut ctx = AVFormatContext::new("o.tta");
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert!(io.into_bytes().is_empty());
    }

    #[test]
    fn write_skips_non_ascii_keys() {
        let mut ctx = ctx_with_metadata(&[("t\u{AD}tle", "x")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert!(io.into_bytes().is_empty());

        let mut ctx = ctx_with_metadata(&[("title", "x"), ("t\u{AD}tle", "y")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        // one item only: 4+4+5+1+1 = 15 item bytes + 64 header/footer
        assert_eq!(io.into_bytes().len(), 15 + 64);
    }

    #[test]
    fn write_uses_strlen_semantics() {
        let mut ctx = ctx_with_metadata(&[("title", "ab\0cd")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        let tag = io.into_bytes();
        // "ab" only
        assert_eq!(tag.len(), 4 + 4 + 5 + 1 + 2 + 64);
        // header(32) + item: size(4) flags(4) key+NUL(6) value
        assert_eq!(&tag[32 + 14..32 + 16], b"ab");
    }

    #[test]
    fn write_canonicalizes_creation_time() {
        let mut ctx = ctx_with_metadata(&[("creation_time", "2020-01-01T00:00:00Z")]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        assert_eq!(
            entry_value(&ctx.metadata, "creation_time").as_deref(),
            Some("2020-01-01T00:00:00.000000Z")
        );
        let tag = io.into_bytes();
        let needle = b"2020-01-01T00:00:00.000000Z";
        assert!(tag.windows(needle.len()).any(|w| w == needle));
    }

    #[test]
    fn write_keeps_creation_time_order_and_roundtrips() {
        let mut ctx = ctx_with_metadata(&[
            ("title", "Hello"),
            ("creation_time", "2020-01-01T00:00:00Z"),
        ]);
        let mut io = MemoryIo::new_writable();
        ape_write_tag(&mut ctx, &mut io).unwrap();
        let tag = io.into_bytes();
        let mut parsed = AVFormatContext::new("p.tta");
        assert_eq!(ape_parse_tag(&tag, &mut parsed), 0);
        assert_eq!(av_dict_count(parsed.metadata.as_ref()), 2);
        assert_eq!(
            entry_value(&parsed.metadata, "title").as_deref(),
            Some("Hello")
        );
        assert_eq!(
            entry_value(&parsed.metadata, "creation_time").as_deref(),
            Some("2020-01-01T00:00:00.000000Z")
        );
    }

    #[test]
    fn parse_rejects_garbage() {
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(b"", &mut ctx), 0);
        assert_eq!(ape_parse_tag(&[0u8; 64], &mut ctx), 0);
        assert!(ctx.metadata.is_none());
    }

    #[test]
    fn parse_handles_binary_fields_without_creating_streams() {
        // header + one binary item + one text item + footer
        let mut items = Vec::new();
        let filename = b"cover.png\0";
        let picture = b"\x89PNG\r\n";
        wl32(&mut items, (filename.len() + picture.len()) as u32);
        wl32(&mut items, APE_TAG_FLAG_IS_BINARY);
        items.extend_from_slice(b"Cover\0");
        items.extend_from_slice(filename);
        items.extend_from_slice(picture);
        wl32(&mut items, 2);
        wl32(&mut items, 0);
        items.extend_from_slice(b"title\0hi");
        let size = items.len() as u32 + 32;
        let mut tag = Vec::new();
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 2);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        tag.extend_from_slice(&items);
        tag.extend_from_slice(APE_TAG_PREAMBLE);
        wl32(&mut tag, APE_TAG_VERSION);
        wl32(&mut tag, size);
        wl32(&mut tag, 2);
        wl32(&mut tag, APE_TAG_FLAG_CONTAINS_HEADER);
        tag.extend_from_slice(&[0u8; 8]);
        let mut ctx = AVFormatContext::new("t.tta");
        assert_eq!(ape_parse_tag(&tag, &mut ctx), 0);
        assert_eq!(entry_value(&ctx.metadata, "title").as_deref(), Some("hi"));
        // Binary fields are consumed, not materialised as streams.
        assert!(ctx.streams.is_empty());
    }
}
