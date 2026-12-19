//! ID3v2 parser subset used by `timed_id3_update_metadata`: literal port of
//! `libavformat/id3v2.c` (FFmpeg release/9.1) for the frames that can affect
//! stream metadata.
//!
//! `mpegts.c` calls `ff_id3v2_read_dict()` + `ff_id3v2_parse_priv_dict()` on
//! every timed-ID3 PES payload and copies the resulting dictionary into the
//! stream metadata. Ported here: the tag/frame loop (`id3v2_parse`), text
//! frames (`read_ttag`), `COMM`/`USLT` (`read_lang_descr_tag`), `PRIV` extra
//! metadata (`read_priv`), the dictionary semantics (`av_dict_set` /
//! `av_dict_get` / `ff_metadata_conv`), the metadata conversion tables and
//! `merge_date`.
//!
//! Documented limits: `APIC`, `GEOB` and `CHAP` extra metadata is not
//! materialized (none of it reaches stream metadata), and the zlib
//! decompression path is not ported (`CONFIG_ZLIB` off, as for the reference
//! build's default without zlib). They are skipped exactly like upstream skips
//! unsupported frames.

// Bit-exact C port: the integer casts mirror the C conversions.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::AVERROR_INVALIDDATA;

pub const ID3V2_HEADER_SIZE: i32 = 10;

/// Default magic bytes for an `ID3v2` header.
pub const ID3V2_DEFAULT_MAGIC: &[u8; 3] = b"ID3";

pub const ID3V2_FLAG_DATALEN: u32 = 0x0001;
pub const ID3V2_FLAG_UNSYNCH: u32 = 0x0002;
pub const ID3V2_FLAG_ENCRYPTION: u32 = 0x0004;
pub const ID3V2_FLAG_COMPRESSION: u32 = 0x0008;

pub const ID3V2_PRIV_METADATA_PREFIX: &str = "id3v2_priv.";

/// `AVDictionary` analogue: insertion-ordered key/value pairs.
pub type Metadata = Vec<(String, String)>;

// ---------------------------------------------------------------------------
// AVDictionary (libavutil/dict.c)
// ---------------------------------------------------------------------------

pub const AV_DICT_MATCH_CASE: u32 = 1;
pub const AV_DICT_IGNORE_SUFFIX: u32 = 2;
pub const AV_DICT_DONT_OVERWRITE: u32 = 16;
pub const AV_DICT_MULTIKEY: u32 = 64;
pub const AV_DICT_DEDUP: u32 = 128;

/// `av_dict_get`: first entry whose key matches, case-insensitively unless
/// `AV_DICT_MATCH_CASE`, prefix-matched with `AV_DICT_IGNORE_SUFFIX`.
pub fn dict_get(m: &Metadata, key: &str, prev: Option<usize>, flags: u32) -> Option<usize> {
    let start = prev.map_or(0, |p| p + 1);
    let kb = key.as_bytes();
    let match_case = flags & AV_DICT_MATCH_CASE != 0;
    let ignore_suffix = flags & AV_DICT_IGNORE_SUFFIX != 0;
    (start..m.len()).find(|&i| {
        let sb = m[i].0.as_bytes();
        let prefix_ok = if match_case {
            sb.starts_with(kb)
        } else {
            sb.len() >= kb.len() && sb[..kb.len()].eq_ignore_ascii_case(kb)
        };
        prefix_ok && (ignore_suffix || sb.len() == kb.len())
    })
}

/// `av_dict_set`: a `None` value deletes; `AV_DICT_DONT_OVERWRITE` keeps the
/// first entry; otherwise an existing entry is removed with the C
/// `*tag = m->elems[--m->count]` swap and the new pair is appended.
pub fn dict_set(m: &mut Metadata, key: &str, value: Option<&str>, flags: u32) {
    let tag = if flags & AV_DICT_MULTIKEY == 0 {
        dict_get(m, key, None, flags)
    } else if flags & AV_DICT_DEDUP != 0 {
        let mut prev = None;
        loop {
            match dict_get(m, key, prev, flags) {
                Some(i) => {
                    if m[i].1 == value.unwrap_or("") {
                        return;
                    }
                    prev = Some(i);
                }
                None => break None,
            }
        }
    } else {
        None
    };
    if let Some(i) = tag {
        if flags & AV_DICT_DONT_OVERWRITE != 0 {
            return;
        }
        m.swap_remove(i);
    }
    if let Some(v) = value {
        m.push((key.to_string(), v.to_string()));
    }
}

/// `av_dict_set(&m, key, value, AV_DICT_MULTIKEY | AV_DICT_DEDUP)`.
fn dict_set_multi_dedup(m: &mut Metadata, key: &str, value: &str) {
    let mut prev = None;
    while let Some(i) = dict_get(m, key, prev, AV_DICT_MULTIKEY | AV_DICT_DEDUP) {
        if m[i].1 == value {
            return;
        }
        prev = Some(i);
    }
    m.push((key.to_string(), value.to_string()));
}

/// `ff_metadata_conv`: rebuild the dictionary mapping `s_conv` native keys to
/// generic ones first, then generic keys to `d_conv` native ones.
pub fn metadata_conv(
    m: &mut Metadata,
    d_conv: Option<&[(&str, &str)]>,
    s_conv: Option<&[(&str, &str)]>,
) {
    let same = match (d_conv, s_conv) {
        (Some(a), Some(b)) => std::ptr::eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if same {
        return;
    }
    let src = std::mem::take(m);
    let mut dst: Metadata = Vec::with_capacity(src.len());
    for (key, value) in &src {
        let mut k = key.as_str();
        if let Some(conv) = s_conv {
            for (native, generic) in conv {
                if k.eq_ignore_ascii_case(native) {
                    k = generic;
                    break;
                }
            }
        }
        if let Some(conv) = d_conv {
            for (native, generic) in conv {
                if k.eq_ignore_ascii_case(generic) {
                    k = native;
                    break;
                }
            }
        }
        dict_set_multi_dedup(&mut dst, k, value);
    }
    *m = dst;
}

// ---------------------------------------------------------------------------
// Metadata conversion tables (id3v2.c)
// ---------------------------------------------------------------------------

pub const ID3V2_34_METADATA_CONV: &[(&str, &str)] = &[
    ("COMM", "comment"),
    ("TALB", "album"),
    ("TCOM", "composer"),
    ("TCON", "genre"),
    ("TCOP", "copyright"),
    ("TENC", "encoded_by"),
    ("TIT2", "title"),
    ("TLAN", "language"),
    ("TPE1", "artist"),
    ("TPE2", "album_artist"),
    ("TPE3", "performer"),
    ("TPOS", "disc"),
    ("TPUB", "publisher"),
    ("TRCK", "track"),
    ("TSSE", "encoder"),
    ("USLT", "lyrics"),
];

pub const ID3V2_4_METADATA_CONV: &[(&str, &str)] = &[
    ("TCMP", "compilation"),
    ("TDRC", "date"),
    ("TDRL", "date"),
    ("TDEN", "creation_time"),
    ("TSOA", "album-sort"),
    ("TSOP", "artist-sort"),
    ("TSOT", "title-sort"),
    ("TSST", "disc_subtitle"),
    ("TIT1", "grouping"),
];

pub const ID3V2_2_METADATA_CONV: &[(&str, &str)] = &[
    ("TAL", "album"),
    ("TCO", "genre"),
    ("TCP", "compilation"),
    ("TT2", "title"),
    ("TEN", "encoded_by"),
    ("TP1", "artist"),
    ("TP2", "album_artist"),
    ("TP3", "performer"),
    ("TRK", "track"),
];

// ---------------------------------------------------------------------------
// AVIO read helpers (avio.h / aviobuf.c)
// ---------------------------------------------------------------------------

/// `avio_r8`: zero at EOF/error.
fn r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => u32::from(b[0]),
        _ => 0,
    }
}

fn rb16(io: &mut dyn AvioRead) -> u16 {
    let hi = r8(io);
    ((hi << 8) | r8(io)) as u16
}

fn rl16(io: &mut dyn AvioRead) -> u16 {
    let lo = r8(io);
    ((r8(io) << 8) | lo) as u16
}

fn rb24(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

fn rb32(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 24) | (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

/// `avio_read` returning the byte count (short at EOF, never an error here).
fn read(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    io.avio_read(buf).unwrap_or(0)
}

/// `avio_skip`.
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n > 0 {
        let _ = io.avio_seek(n, 1);
    }
}

/// C-string view of a decoded byte buffer (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn av_log2(v: u32) -> u32 {
    v.ilog2()
}

/// `PUT_UTF8`.
fn put_utf8(val: u32, out: &mut Vec<u8>) {
    if val < 0x80 {
        out.push(val as u8);
    } else {
        let bytes = av_log2(val).div_ceil(5);
        let mut shift = (bytes - 1) * 6;
        out.push((((256 - (256u32 >> bytes)) | (val >> shift)) & 0xff) as u8);
        while shift >= 6 {
            shift -= 6;
            out.push((0x80 | ((val >> shift) & 0x3f)) as u8);
        }
    }
}

// ---------------------------------------------------------------------------
// decode_str
// ---------------------------------------------------------------------------

fn get_be16(io: &mut dyn AvioRead) -> u16 {
    rb16(io)
}

fn get_le16(io: &mut dyn AvioRead) -> u16 {
    rl16(io)
}

/// `GET_UTF16` + `PUT_UTF8` loop of `decode_str` for the UTF-16 encodings.
fn decode_utf16(
    io: &mut dyn AvioRead,
    get: fn(&mut dyn AvioRead) -> u16,
    left: &mut i32,
    ch: &mut u32,
    out: &mut Vec<u8>,
) {
    while *left > 1 && *ch != 0 {
        // GET_UTF16(ch, ((left -= 2) >= 0 ? get(pb) : 0), break;)
        *left -= 2;
        let mut val = u32::from(if *left >= 0 { get(io) } else { 0 });
        let hi = val.wrapping_sub(0xD800);
        if hi < 0x800 {
            *left -= 2;
            let second = u32::from(if *left >= 0 { get(io) } else { 0 });
            val = second.wrapping_sub(0xDC00);
            if val > 0x3FF || hi > 0x3FF {
                *ch = val;
                break;
            }
            val = val.wrapping_add((hi << 10) + 0x10000);
        }
        *ch = val;
        put_utf8(*ch, out);
    }
    if *left < 0 {
        *left += 2;
    }
}

/// Port of `decode_str`: decode `*maxread` bytes from `io` in `encoding` to
/// UTF-8 (NUL terminated), updating `*maxread` to the bytes left unread.
fn decode_str(io: &mut dyn AvioRead, encoding: i32, maxread: &mut i32) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    let mut ch: u32 = 1;
    let mut left = *maxread;
    let mut get: fn(&mut dyn AvioRead) -> u16 = get_be16;

    if left == 0 {
        if ch != 0 {
            out.push(0);
        }
        *maxread = left;
        return Ok(out);
    }

    match encoding {
        0 => {
            while left != 0 && ch != 0 {
                ch = r8(io);
                put_utf8(ch, &mut out);
                left -= 1;
            }
        }
        1 => {
            left -= 2;
            if left < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let bom = rb16(io);
            match bom {
                0xfffe => get = get_le16,
                0xfeff => {}
                0 => {
                    if ch != 0 {
                        out.push(0);
                    }
                    *maxread = left;
                    return Ok(out);
                }
                _ => {
                    *maxread = left;
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            decode_utf16(io, get, &mut left, &mut ch, &mut out);
        }
        2 => {
            decode_utf16(io, get, &mut left, &mut ch, &mut out);
        }
        3 => {
            while left != 0 && ch != 0 {
                ch = r8(io);
                out.push(ch as u8);
                left -= 1;
            }
        }
        _ => {}
    }

    if ch != 0 {
        out.push(0);
    }
    *maxread = left;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Extra metadata
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaPriv {
    pub owner: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Id3v2ExtraMetaData {
    Priv(Id3v2ExtraMetaPriv),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMeta {
    pub tag: &'static str,
    pub data: Id3v2ExtraMetaData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtraMetaFunc {
    Priv,
}

/// `get_extra_meta_func`: compare the 3-char (v2.2) or 4-char frame id.
/// Only `PRIV` is materialized (the other extra frames never reach stream
/// metadata).
fn get_extra_meta_func(tag: [u8; 5], isv34: bool) -> Option<ExtraMetaFunc> {
    let needle: &[u8] = if isv34 { b"PRIV" } else { b"PRI" };
    let n = if isv34 { 4 } else { 3 };
    if tag[..n] == *needle {
        return Some(ExtraMetaFunc::Priv);
    }
    None
}

// ---------------------------------------------------------------------------
// Tag parsing
// ---------------------------------------------------------------------------

/// `ff_id3v2_match`.
#[must_use]
pub fn id3v2_match(buf: &[u8], magic: &[u8]) -> bool {
    buf.len() >= 10
        && magic.len() >= 3
        && buf[0] == magic[0]
        && buf[1] == magic[1]
        && buf[2] == magic[2]
        && buf[3] != 0xff
        && buf[4] != 0xff
        && (buf[6] & 0x80) == 0
        && (buf[7] & 0x80) == 0
        && (buf[8] & 0x80) == 0
        && (buf[9] & 0x80) == 0
}

/// `get_size`: read `len` syncsafe chunks.
fn get_size(io: &mut dyn AvioRead, len: i32) -> u32 {
    let mut v: u32 = 0;
    for _ in 0..len {
        v = (v << 7).wrapping_add(r8(io) & 0x7F);
    }
    v
}

fn is_syncsafe(size: u32) -> bool {
    size & (0x80 | (0x80 << 8) | (0x80 << 16) | (0x80 << 24)) == 0
}

fn size_to_syncsafe(size: u32) -> u32 {
    (size & 0x7f)
        + ((size & 0x7f00) >> 1)
        + ((size & 0x007f_0000) >> 2)
        + ((size & 0x7f00_0000) >> 3)
}

/// `is_tag`: only capital alphanumerics.
fn is_tag(buf: &[u8]) -> bool {
    !buf.is_empty()
        && buf
            .iter()
            .all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

/// `check_tag`: 1 if the candidate frame boundary is plausible, 0 if not,
/// -1 on seek/read error.
fn check_tag(io: &mut dyn AvioRead, offset: i64, rem: u32) -> i32 {
    if rem == 0 {
        return 1;
    }
    if io.avio_seek(offset, 0).is_err() {
        return -1;
    }
    if rem < 4 {
        for _ in 0..rem {
            if r8(io) != 0 {
                return 0;
            }
        }
        return 1;
    }
    let mut tag = [0u8; 4];
    if read(io, &mut tag) < 4 {
        return -1;
    }
    if u32::from_be_bytes(tag) == 0 {
        return 1;
    }
    if rem < ID3V2_HEADER_SIZE as u32 || !is_tag(&tag) {
        return 0;
    }
    let nsize = rb32(io);
    let nlen = if is_syncsafe(nsize) {
        size_to_syncsafe(nsize)
    } else {
        nsize
    };
    i32::from(nlen <= rem - ID3V2_HEADER_SIZE as u32)
}

/// Read a text frame (`read_ttag`).
fn read_ttag(io: &mut dyn AvioRead, mut taglen: i32, metadata: &mut Metadata, key: &str) {
    if taglen < 1 {
        return;
    }
    let encoding = r8(io) as i32;
    taglen -= 1;

    let Ok(mut dst) = decode_str(io, encoding, &mut taglen) else {
        return;
    };

    let mut key = key.to_string();
    let genre = sscanf_paren_int(&dst).or_else(|| sscanf_int(&dst));
    if (key == "TCON" || key == "TCO") && genre.is_some_and(|g| g <= ID3V1_GENRE_MAX as u32) {
        dst = id3v1_genre_str(genre.unwrap() as usize).as_bytes().to_vec();
    } else if key == "TXXX" || key == "TXX" {
        // dst now contains the key, need to get value
        key = cstr(&dst);
        dst = match decode_str(io, encoding, &mut taglen) {
            Ok(d) => d,
            Err(_) => return,
        };
    } else if dst.first().copied().unwrap_or(0) == 0 {
        return;
    }

    let value = cstr(&dst);
    dict_set(metadata, &key, Some(&value), AV_DICT_DONT_OVERWRITE);
}

/// C `sscanf(s, "(%d)", &genre) == 1` with `genre` an `unsigned` lvalue.
fn sscanf_paren_int(s: &[u8]) -> Option<u32> {
    if s.first() != Some(&b'(') {
        return None;
    }
    sscanf_int(&s[1..])
}

/// C `sscanf(s, "%d", &genre) == 1`; `%d` skips whitespace, accepts a sign,
/// and keeps parsing digits even when trailing garbage follows.
fn sscanf_int(s: &[u8]) -> Option<u32> {
    let mut i = 0;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut val: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    let v = if neg { -val } else { val };
    Some(v as i32 as u32)
}

/// `ff_convert_lang_to(lang, AV_LANG_ISO639_2_BIBL)` truthiness.
fn is_iso639_2_lang(lang: &str) -> bool {
    use rustmpeg_format_core::avlanguage::{ff_convert_lang_to, AV_LANG_ISO639_2_BIBL};
    ff_convert_lang_to(lang, AV_LANG_ISO639_2_BIBL).is_some()
}

/// Read a language/description frame (`read_lang_descr_tag`) for COMM/USLT.
fn read_lang_descr_tag(io: &mut dyn AvioRead, key: &str, mut taglen: i32, metadata: &mut Metadata) {
    if taglen < 4 {
        return;
    }
    let encoding = r8(io) as i32;
    let mut language = [0u8; 4];
    if read(io, &mut language[..3]) < 3 {
        return;
    }
    let mut lang = cstr(&language);
    lang.make_ascii_lowercase();
    // Some libraries set XXX for unknown language; by convention "und" is
    // represented as a key with no language.
    if lang == "xxx" || lang == "und" {
        lang.clear();
    }
    taglen -= 4;

    let descriptor = match decode_str(io, encoding, &mut taglen) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    let Ok(dst) = decode_str(io, encoding, &mut taglen) else {
        return;
    };

    let full_key = if !descriptor.is_empty() {
        let descr_len = descriptor.len();
        if !lang.is_empty() {
            format!("{key}-{descriptor}-{lang}")
        } else if (descr_len == 3 && is_iso639_2_lang(&descriptor))
            || (descr_len > 4
                && descriptor.as_bytes()[descr_len - 4] == b'-'
                && is_iso639_2_lang(&descriptor[descr_len - 3..]))
        {
            // Descriptor looks like a lang code: add trailing lang to keep
            // the key unambiguous on the write side.
            format!("{key}-{descriptor}-und")
        } else {
            format!("{key}-{descriptor}")
        }
    } else if lang.len() == 3 {
        format!("{key}-{lang}")
    } else {
        key.to_string()
    };

    let value = cstr(&dst);
    dict_set(metadata, &full_key, Some(&value), AV_DICT_DONT_OVERWRITE);
}

/// Read a PRIV frame (`read_priv`).
fn read_priv(io: &mut dyn AvioRead, mut taglen: i32, extra_meta: &mut Vec<Id3v2ExtraMeta>) {
    let owner = match decode_str(io, 0, &mut taglen) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    if taglen < 0 {
        return;
    }
    let mut data = vec![0u8; taglen as usize];
    if read(io, &mut data) != taglen as usize {
        return;
    }
    extra_meta.push(Id3v2ExtraMeta {
        tag: "PRIV",
        data: Id3v2ExtraMetaData::Priv(Id3v2ExtraMetaPriv { owner, data }),
    });
}

/// Parse one tag body after its 10-byte header (`id3v2_parse`).
#[allow(clippy::too_many_lines)] // literal port of the upstream frame loop
fn id3v2_parse(
    io: &mut dyn AvioRead,
    metadata: &mut Metadata,
    len: i32,
    version: u8,
    flags: u8,
) -> Vec<Id3v2ExtraMeta> {
    let mut extra_meta: Vec<Id3v2ExtraMeta> = Vec::new();
    let mut len = len;
    let isv34;
    let unsync;
    let mut tag = [0u8; 5];
    let mut end = io.avio_tell();
    let taghdrlen: i32;
    let comm_frame: &str;

    if end > i64::MAX - i64::from(len) - 10 {
        return extra_meta;
    }
    end += i64::from(len);

    'main: {
        match version {
            2 => {
                if flags & 0x40 != 0 {
                    // "compression" - the whole tag is skipped
                    break 'main;
                }
                isv34 = false;
                taghdrlen = 6;
                comm_frame = "COM";
            }
            3 | 4 => {
                isv34 = true;
                taghdrlen = 10;
                comm_frame = "COMM";
            }
            _ => {
                // unsupported version - the whole tag is skipped
                break 'main;
            }
        }

        unsync = flags & 0x80 != 0;

        if isv34 && flags & 0x40 != 0 {
            /* Extended header present, just skip over it */
            let mut extlen = get_size(io, 4) as i32;
            if version == 4 {
                /* In v2.4 the length includes the length field we just read. */
                extlen -= 4;
            }
            if extlen < 0 {
                break 'main;
            }
            skip(io, i64::from(extlen));
            len = len.wrapping_sub(extlen.wrapping_add(4));
            if len < 0 {
                break 'main;
            }
        }

        while len >= taghdrlen {
            let mut tflags: u32 = 0;
            let mut tunsync = false;

            let mut tlen: u32;
            if isv34 {
                if read(io, &mut tag[..4]) < 4 {
                    break;
                }
                tag[4] = 0;
                if version == 3 {
                    tlen = rb32(io);
                } else {
                    /* some encoders incorrectly use v3 sizes instead of
                     * syncsafe ones, so check the next tag to see which one
                     * to use */
                    tlen = rb32(io);
                    if tlen > 0x7f {
                        let rem = (len - taghdrlen) as u32;
                        if tlen <= rem {
                            let cur = io.avio_tell();
                            let ss_tlen = size_to_syncsafe(tlen);
                            if is_syncsafe(tlen)
                                && check_tag(io, cur + 2 + i64::from(ss_tlen), rem - ss_tlen) == 1
                            {
                                tlen = ss_tlen;
                            } else if check_tag(io, cur + 2 + i64::from(tlen), rem - tlen) != 1 {
                                break;
                            }
                            let _ = io.avio_seek(cur, 0);
                        } else if is_syncsafe(tlen) {
                            tlen = size_to_syncsafe(tlen);
                        }
                    }
                }
                tflags = u32::from(rb16(io));
                tunsync = tflags & ID3V2_FLAG_UNSYNCH != 0;
            } else {
                if read(io, &mut tag[..3]) < 3 {
                    break;
                }
                tag[3] = 0;
                tlen = rb24(io);
            }
            if tlen > (1 << 28) {
                break;
            }
            len = (len as u32).wrapping_sub(taghdrlen as u32 + tlen) as i32;
            if len < 0 {
                break;
            }

            let next = io.avio_tell() + i64::from(tlen);

            if tlen == 0 {
                continue;
            }

            if tflags & ID3V2_FLAG_DATALEN != 0 {
                if tlen < 4 {
                    break;
                }
                let _dlen = rb32(io);
                tlen -= 4;
            }

            let tcomp = tflags & ID3V2_FLAG_COMPRESSION != 0;
            let tencr = tflags & ID3V2_FLAG_ENCRYPTION != 0;

            let extra_func = get_extra_meta_func(tag, isv34);
            let tagstr = cstr(&tag);

            /* skip encrypted tags and, without zlib, compressed tags */
            if tencr || tcomp {
                skip(io, i64::from(tlen));
            } else if tag[0] == b'T'
                || tag[..4] == *b"USLT"
                || tagstr == comm_frame
                || extra_func.is_some()
            {
                let mut local: Option<SliceIo> = None;
                if unsync || tunsync {
                    let mut buffer = vec![0u8; tlen as usize];
                    if read(io, &mut buffer) != tlen as usize {
                        let _ = io.avio_seek(next, 0);
                        continue;
                    }
                    let buf_end = buffer.len();
                    let mut b = 0usize;
                    let mut t = 0usize;
                    while t != buf_end {
                        buffer[b] = buffer[t];
                        b += 1;
                        t += 1;
                        if t != buf_end && buffer[b - 1] == 0xff && buffer[t] == 0 {
                            t += 1;
                        }
                    }
                    buffer.truncate(b);
                    tlen = b as u32;
                    local = Some(SliceIo::new(buffer));
                }

                let pbx: &mut dyn AvioRead = match local.as_mut() {
                    Some(r) => r,
                    None => io,
                };

                if tag[0] == b'T' {
                    read_ttag(pbx, tlen as i32, metadata, &tagstr);
                } else if tag[..4] == *b"USLT" {
                    read_lang_descr_tag(pbx, "lyrics", tlen as i32, metadata);
                } else if tagstr == comm_frame {
                    read_lang_descr_tag(pbx, "comment", tlen as i32, metadata);
                } else if let Some(ExtraMetaFunc::Priv) = extra_func {
                    read_priv(pbx, tlen as i32, &mut extra_meta);
                }
            } else if tag[0] == 0 {
                skip(io, i64::from(tlen));
                break;
            }

            let _ = io.avio_seek(next, 0);
        }

        /* Footer preset, always 10 bytes, skip over it */
        if version == 4 && flags & 0x10 != 0 {
            end += 10;
        }
    }

    let _ = io.avio_seek(end, 0);
    extra_meta
}

/// In-memory read-only `AVIOContext` analogue for the unsynchronisation
/// buffer (`ffio_init_read_context` over a dyn buffer).
struct SliceIo {
    data: Vec<u8>,
    pos: usize,
}

impl SliceIo {
    fn new(data: Vec<u8>) -> Self {
        Self { data, pos: 0 }
    }
}

impl AvioRead for SliceIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0;
        while n < buf.len() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            buf[n] = b;
            n += 1;
            if b == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let base = match whence {
            0 => 0i64,
            1 => self.pos as i64,
            2 => self.data.len() as i64,
            _ => return Err(-22),
        };
        let target = base.checked_add(offset).ok_or(-22)?;
        if target < 0 {
            return Err(-22);
        }
        self.pos = target as usize;
        Ok(target)
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }

    fn avio_size(&self) -> i64 {
        self.data.len() as i64
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
}

// ---------------------------------------------------------------------------
// read_internal / public entry points
// ---------------------------------------------------------------------------

/// Result of [`id3v2_read_dict`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Id3v2ReadResult {
    pub metadata: Metadata,
    pub extra_meta: Vec<Id3v2ExtraMeta>,
}

/// `id3v2_read_internal`: parse all consecutive `ID3v2` tags at the current
/// position, apply the metadata conversions and merge the v2.3 date fields.
pub fn id3v2_read_internal(
    io: &mut dyn AvioRead,
    magic: &[u8],
    max_search_size: i64,
) -> Id3v2ReadResult {
    let mut metadata: Metadata = Vec::new();
    let mut extra_meta: Vec<Id3v2ExtraMeta> = Vec::new();

    if max_search_size != 0 && max_search_size < i64::from(ID3V2_HEADER_SIZE) {
        return Id3v2ReadResult {
            metadata,
            extra_meta,
        };
    }
    let start = io.avio_tell();
    loop {
        let off = io.avio_tell();
        if max_search_size != 0 && off - start >= max_search_size - i64::from(ID3V2_HEADER_SIZE) {
            let _ = io.avio_seek(off, 0);
            break;
        }
        let mut buf = [0u8; ID3V2_HEADER_SIZE as usize];
        let ret = read(io, &mut buf);
        if ret != ID3V2_HEADER_SIZE as usize {
            let _ = io.avio_seek(off, 0);
            break;
        }
        if id3v2_match(&buf, magic) {
            let len = ((i32::from(buf[6]) & 0x7f) << 21)
                | ((i32::from(buf[7]) & 0x7f) << 14)
                | ((i32::from(buf[8]) & 0x7f) << 7)
                | (i32::from(buf[9]) & 0x7f);
            let extras = id3v2_parse(io, &mut metadata, len, buf[3], buf[5]);
            extra_meta.extend(extras);
        } else {
            let _ = io.avio_seek(off, 0);
            break;
        }
    }
    metadata_conv(&mut metadata, None, Some(ID3V2_34_METADATA_CONV));
    metadata_conv(&mut metadata, None, Some(ID3V2_2_METADATA_CONV));
    metadata_conv(&mut metadata, None, Some(ID3V2_4_METADATA_CONV));
    merge_date(&mut metadata);
    Id3v2ReadResult {
        metadata,
        extra_meta,
    }
}

/// `ff_id3v2_read_dict`.
pub fn id3v2_read_dict(io: &mut dyn AvioRead, magic: &[u8]) -> Id3v2ReadResult {
    id3v2_read_internal(io, magic, 0)
}

/// `ID3V1_GENRE_MAX` (id3v1.c).
const ID3V1_GENRE_MAX: usize = 191;

/// `ID3v1GenreList` (id3v1.c).
const ID3V1_GENRE_STR: [&str; 192] = [
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychedelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
    "Folk",
    "Folk-Rock",
    "National Folk",
    "Swing",
    "Fast Fusion",
    "Bebop",
    "Latin",
    "Revival",
    "Celtic",
    "Bluegrass",
    "Avantgarde",
    "Gothic Rock",
    "Progressive Rock",
    "Psychedelic Rock",
    "Symphonic Rock",
    "Slow Rock",
    "Big Band",
    "Chorus",
    "Easy Listening",
    "Acoustic",
    "Humour",
    "Speech",
    "Chanson",
    "Opera",
    "Chamber Music",
    "Sonata",
    "Symphony",
    "Booty Bass",
    "Primus",
    "Porn Groove",
    "Satire",
    "Slow Jam",
    "Club",
    "Tango",
    "Samba",
    "Folklore",
    "Ballad",
    "Power Ballad",
    "Rhythmic Soul",
    "Freestyle",
    "Duet",
    "Punk Rock",
    "Drum Solo",
    "A Cappella",
    "Euro-House",
    "Dance Hall",
    "Goa",
    "Drum & Bass",
    "Club-House",
    "Hardcore Techno",
    "Terror",
    "Indie",
    "BritPop",
    "Negerpunk",
    "Polsk Punk",
    "Beat",
    "Christian Gangsta Rap",
    "Heavy Metal",
    "Black Metal",
    "Crossover",
    "Contemporary Christian",
    "Christian Rock",
    "Merengue",
    "Salsa",
    "Thrash Metal",
    "Anime",
    "Jpop",
    "Synthpop",
    "Abstract",
    "Art Rock",
    "Baroque",
    "Bhangra",
    "Big Beat",
    "Breakbeat",
    "Chillout",
    "Downtempo",
    "Dub",
    "EBM",
    "Eclectic",
    "Electro",
    "Electroclash",
    "Emo",
    "Experimental",
    "Garage",
    "Global",
    "IDM",
    "Illbient",
    "Industro-Goth",
    "Jam Band",
    "Krautrock",
    "Leftfield",
    "Lounge",
    "Math Rock",
    "New Romantic",
    "Nu-Breakz",
    "Post-Punk",
    "Post-Rock",
    "Psytrance",
    "Shoegaze",
    "Space Rock",
    "Trop Rock",
    "World Music",
    "Neoclassical",
    "Audiobook",
    "Audio Theatre",
    "Neue Deutsche Welle",
    "Podcast",
    "Indie Rock",
    "G-Funk",
    "Dubstep",
    "Garage Rock",
    "Psybient",
];

fn id3v1_genre_str(genre: usize) -> &'static str {
    ID3V1_GENRE_STR[genre]
}
/// `is_number`.
fn is_number(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit())
}

/// `get_date_tag`: exactly four digits.
fn get_date_tag(m: &Metadata, tag: &str) -> Option<String> {
    dict_get(m, tag, None, AV_DICT_MATCH_CASE)
        .map(|i| m[i].1.clone())
        .filter(|v| v.len() == 4 && is_number(v))
}

/// `merge_date`: TYER/TDAT/TIME (or the v2.2 TYE/TDA/TIM) become `date`.
pub fn merge_date(m: &mut Metadata) {
    let Some(year) = get_date_tag(m, "TYER").or_else(|| get_date_tag(m, "TYE")) else {
        return;
    };
    let mut date = year[..4.min(year.len())].to_string();
    dict_set(m, "TYER", None, 0);
    dict_set(m, "TYE", None, 0);

    let Some(dm) = get_date_tag(m, "TDAT").or_else(|| get_date_tag(m, "TDA")) else {
        if !date.is_empty() {
            let d = date.clone();
            dict_set(m, "date", Some(&d), 0);
        }
        return;
    };
    date.push('-');
    date.push_str(&dm[2.min(dm.len())..4.min(dm.len())]);
    date.push('-');
    date.push_str(&dm[..2.min(dm.len())]);
    dict_set(m, "TDAT", None, 0);
    dict_set(m, "TDA", None, 0);

    let Some(time) = get_date_tag(m, "TIME").or_else(|| get_date_tag(m, "TIM")) else {
        if !date.is_empty() {
            let d = date.clone();
            dict_set(m, "date", Some(&d), 0);
        }
        return;
    };
    date.push(' ');
    date.push_str(&time[..2.min(time.len())]);
    date.push(':');
    date.push_str(&time[2.min(time.len())..4.min(time.len())]);
    dict_set(m, "TIME", None, 0);
    dict_set(m, "TIM", None, 0);

    if !date.is_empty() {
        dict_set(m, "date", Some(&date), 0);
    }
}

/// `ff_id3v2_parse_priv_dict`: `PRIV` owner/data pairs become
/// `id3v2_priv.<owner>` metadata with non-printable bytes `\xXX` escaped.
pub fn id3v2_parse_priv_dict(metadata: &mut Metadata, extra_meta: &[Id3v2ExtraMeta]) {
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Priv(priv_) = &meta.data;
        let key = format!("{ID3V2_PRIV_METADATA_PREFIX}{}", priv_.owner);
        let mut escaped = String::new();
        for &b in &priv_.data {
            if !(32..=126).contains(&b) || b == b'\\' {
                use std::fmt::Write as _;
                let _ = write!(escaped, "\\x{b:02x}");
            } else {
                escaped.push(b as char);
            }
        }
        dict_set(metadata, &key, Some(&escaped), AV_DICT_DONT_OVERWRITE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    fn syncsafe(n: usize) -> [u8; 4] {
        [
            ((n >> 21) & 0x7f) as u8,
            ((n >> 14) & 0x7f) as u8,
            ((n >> 7) & 0x7f) as u8,
            (n & 0x7f) as u8,
        ]
    }

    /// ID3v2.4 tag from (frame id, body) pairs.
    fn tag24(frames: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, data) in frames {
            body.extend_from_slice(*id);
            body.extend_from_slice(&syncsafe(data.len()));
            body.extend_from_slice(&[0, 0]);
            body.extend_from_slice(data);
        }
        let mut tag = b"ID3\x04\x00\x00".to_vec();
        tag.extend_from_slice(&syncsafe(body.len()));
        tag.extend_from_slice(&body);
        tag
    }

    fn parse(data: &[u8]) -> Id3v2ReadResult {
        let mut io = MemoryIo::from_slice(data);
        id3v2_read_dict(&mut io, ID3V2_DEFAULT_MAGIC)
    }

    fn value<'a>(m: &'a Metadata, key: &str) -> Option<&'a str> {
        dict_get(m, key, None, 0).map(|i| m[i].1.as_str())
    }

    #[test]
    fn header_match() {
        assert!(id3v2_match(b"ID3\x04\x00\x00\x00\x00\x00\x05", b"ID3"));
        // size bytes must be syncsafe
        assert!(!id3v2_match(b"ID3\x04\x00\x00\x00\x00\x00\x85", b"ID3"));
        // version bytes 0xff are invalid
        assert!(!id3v2_match(b"ID3\xff\x00\x00\x00\x00\x00\x05", b"ID3"));
        assert!(!id3v2_match(b"ID", b"ID3"));
        assert!(!id3v2_match(b"RIFF\x04\x00\x00\x00\x00\x00\x05", b"ID3"));
    }

    #[test]
    fn dict_set_matches_av_dict_set() {
        let mut m: Metadata = Vec::new();
        dict_set(&mut m, "a", Some("1"), 0);
        dict_set(&mut m, "b", Some("2"), 0);
        dict_set(&mut m, "a", Some("3"), 0);
        // Overwrite: the old entry is swapped with the last one and the new
        // pair appended.
        assert_eq!(
            m,
            vec![
                ("b".to_string(), "2".to_string()),
                ("a".to_string(), "3".to_string())
            ]
        );
        // DONT_OVERWRITE keeps the first value.
        dict_set(&mut m, "a", Some("4"), AV_DICT_DONT_OVERWRITE);
        assert_eq!(value(&m, "a"), Some("3"));
        // Case-insensitive key match by default.
        dict_set(&mut m, "A", Some("5"), 0);
        assert_eq!(value(&m, "a"), Some("5"));
        assert_eq!(m.len(), 2);
        // None deletes.
        dict_set(&mut m, "a", None, 0);
        assert_eq!(value(&m, "a"), None);
    }

    #[test]
    fn text_and_priv_frames() {
        let tag = tag24(&[
            (b"TIT2", b"\x03Title".to_vec()),
            (b"TXXX", b"\x03desc\x00value".to_vec()),
            (b"PRIV", b"owner\x00\x01\x02".to_vec()),
        ]);
        let mut r = parse(&tag);
        assert_eq!(value(&r.metadata, "title"), Some("Title"));
        assert_eq!(value(&r.metadata, "desc"), Some("value"));
        assert_eq!(r.extra_meta.len(), 1);
        id3v2_parse_priv_dict(&mut r.metadata, &r.extra_meta);
        assert_eq!(
            value(&r.metadata, "id3v2_priv.owner"),
            Some("\\x01\\x02")
        );
    }

    #[test]
    fn v22_frames_and_genre() {
        // ID3v2.2: 3-byte frame ids, 3-byte big-endian sizes.
        let mut body = Vec::new();
        body.extend_from_slice(b"TT2");
        body.extend_from_slice(&[0, 0, 3]);
        body.extend_from_slice(b"\x00Hi");
        body.extend_from_slice(b"TCO");
        body.extend_from_slice(&[0, 0, 5]);
        body.extend_from_slice(b"\x00(17)");
        let mut tag = b"ID3\x02\x00\x00".to_vec();
        tag.extend_from_slice(&syncsafe(body.len()));
        tag.extend_from_slice(&body);
        let r = parse(&tag);
        assert_eq!(value(&r.metadata, "title"), Some("Hi"));
        assert_eq!(value(&r.metadata, "genre"), Some("Rock"));
    }

    #[test]
    fn unsynchronized_tag() {
        // Tag-level unsync flag: 0xFF 0x00 collapses to 0xFF.
        let frame = b"\x00A\xff\x00B".to_vec();
        let mut body = Vec::new();
        body.extend_from_slice(b"TIT2");
        body.extend_from_slice(&syncsafe(frame.len()));
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&frame);
        let mut tag = b"ID3\x04\x00\x80".to_vec();
        tag.extend_from_slice(&syncsafe(body.len()));
        tag.extend_from_slice(&body);
        let r = parse(&tag);
        assert_eq!(value(&r.metadata, "title"), Some("A\u{ff}B"));
    }

    #[test]
    fn extended_header_is_skipped() {
        // v2.3 extended header: 4-byte size field + extlen bytes of data.
        let mut tag = b"ID3\x03\x00\x40".to_vec();
        tag.extend_from_slice(&[0, 0, 0, 0]); // tag size, patched below
        tag.extend_from_slice(&[0, 0, 0, 6]); // extended header size (get_size)
        tag.extend_from_slice(&[0u8; 6]);
        // frame
        let mut body = b"TIT2".to_vec();
        body.extend_from_slice(&[0, 0, 0, 3]);
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(b"\x00Hi");
        tag.extend_from_slice(&body);
        // patch the total size (syncsafe) of the tag after the header
        let total = tag.len() - 10;
        tag[6..10].copy_from_slice(&syncsafe(total));
        let r = parse(&tag);
        assert_eq!(value(&r.metadata, "title"), Some("Hi"));
    }

    #[test]
    fn merge_date_fields() {
        let mut m: Metadata = Vec::new();
        dict_set(&mut m, "TYER", Some("1999"), 0);
        dict_set(&mut m, "TDAT", Some("3112"), 0);
        dict_set(&mut m, "TIME", Some("2359"), 0);
        merge_date(&mut m);
        assert_eq!(value(&m, "date"), Some("1999-12-31 23:59"));
        assert_eq!(value(&m, "TYER"), None);
    }
}