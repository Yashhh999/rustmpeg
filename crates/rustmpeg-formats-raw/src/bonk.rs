//! Bonk demuxer - port of `libavformat/bonk.c` (`ff_bonk_demuxer`, FFmpeg
//! release/9.1).
//!
//! Bonk is a raw audio container used by the "Bonk" ZX Spectrum / MSX
//! trackers. The file is a byte stream scanned for a `0x00 'B' 'O' 'N' 'K'`
//! magic; everything before it is skipped. An ID3v2 tag may precede the
//! magic, encoded as `0x00 0x20` followed by the tag itself (the scan loop
//! seeks back three bytes so the tag parser sees the `ID3` magic), plus an
//! 8-byte trailer that is skipped after the tag:
//!
//! ```text
//! [scan)   any bytes until 0x00 'B' 'O' 'N' 'K'
//!          or 0x00 0x20 <ID3v2 tag> <8 skipped bytes>   (repeatable)
//! [0..4)   0x00 'B' 'O' 'N' 'K'
//! [4..21)  extradata (17 bytes):
//!            +0   u8  version (0)
//!            +1   u32le sample count * channels (st->duration numerator)
//!            +5   u32le sample rate
//!            +9   u8  channels (must be != 0)
//!            +10  u8  lossless
//!            +11  u8  mid/side
//!            +12  u16le n_taps (1..=2048 for the probe)
//!            +14  u8  down_sampling (must be != 0 for the probe)
//!            +15  u16le samples_per_packet (must be != 0 for the probe)
//! [21..)   raw packets, split into `raw_packet_size` (default 1024)
//!          partial reads by `ff_raw_read_partial_packet`
//! ```
//!
//! The stream time base is `1/sample_rate` (`avpriv_set_pts_info(st, 64, 1,
//! sample_rate)`) and `st->duration = AV_RL32(extradata + 1) / channels`.
//! There is no Bonk muxer in FFmpeg 9.1.
//!
//! The demuxer flags are `AVFMT_NOBINSEARCH | AVFMT_NOGENSEARCH |
//! AVFMT_NO_BYTE_SEEK | AVFMT_NOTIMESTAMPS`; packets carry no timestamps.
//!
//! # ID3v2
//!
//! `bonk_read_header` calls `ff_id3v2_read(s, ID3V2_DEFAULT_MAGIC,
//! &extra_meta, 0)`, then `ff_id3v2_parse_apic` / `ff_id3v2_parse_priv`.
//! The needed subset of `libavformat/id3v2.c` (tag/frame parser, text /
//! USLT / COMM / APIC / PRIV / CHAP / GEOB frames, unsynchronisation,
//! metadata conversion tables, date merging) is ported here locally -
//! `rustmpeg-formats-raw` has no ID3 dependency and the workspace has no
//! shared ID3 crate (see `rustmpeg-formats-aiff`'s `id3v2.rs` for the same
//! port in another crate).
//!
//! # Documented limits
//!
//! * zlib-compressed ID3v2 frames (`ID3v2_FLAG_COMPRESSION`) are skipped,
//!   matching upstream built with `CONFIG_ZLIB=0`; the Gyan ffprobe 9.1
//!   build has zlib and would inflate them. Encrypted frames are skipped
//!   like upstream.
//! * `ffio_ensure_seekback()` is a no-op for the seekable inputs modelled
//!   here (it only fails on OOM or absurd sizes); the ID3v2 tag loop and the
//!   header scan therefore never fail on seekback.
//! * `avformat_new_stream()` cannot fail in this port (`AVERROR(ENOMEM)` is
//!   unreachable), so `ff_add_attached_pic`'s error path is not modelled.
//! * The generic `avformat_queue_attached_pictures()` packet queueing lives
//!   above the demuxer and is not modelled by `read_packet`; APIC pictures
//!   are exposed on `AVStream::attached_pic` only.
//! * `AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS` (`FF_API_OLD_ID3V2_COMMENT`) and the
//!   `AV_FDEBUG_ID3V2` logging path are not ported (deprecated / logging
//!   only).
//! * `av_log` diagnostics are omitted.

// Bit-exact C port: the integer casts mirror the C conversions.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::avlanguage::{ff_convert_lang_to, AV_LANG_ISO639_2_BIBL};
use rustmpeg_format_core::context::disposition;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_util::opt::{
    AV_DICT_DEDUP, AV_DICT_DONT_OVERWRITE, AV_DICT_DONT_STRDUP_KEY, AV_DICT_DONT_STRDUP_VAL,
    AV_DICT_MATCH_CASE, AV_DICT_MULTIKEY,
};
use rustmpeg_util::{
    av_dict_get, av_dict_set, av_reduce, mktag, pkt_flag, AVDictionary, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVPacket, AVRational,
};

/// `RAW_PACKET_SIZE` (libavformat/rawdec.c): default for the
/// `raw_packet_size` option.
pub const RAW_PACKET_SIZE: i32 = 1024;

/// `AVPROBE_SCORE_MAX`.
const AVPROBE_SCORE_MAX: i32 = 100;

/// `MKTAG('B','O','N','K')`.
const BONK_TAG: u32 = mktag(b'B', b'O', b'N', b'K') as u32;
/// `MKTAG(' ','I','D','3')`.
const ID3_TAG: u32 = mktag(b' ', b'I', b'D', b'3') as u32;

/// `ID3v2_HEADER_SIZE`.
pub const ID3V2_HEADER_SIZE: i32 = 10;

/// `ID3V2_DEFAULT_MAGIC`.
pub const ID3V2_DEFAULT_MAGIC: &[u8; 3] = b"ID3";

/// `ID3v2_FLAG_DATALEN`.
pub const ID3V2_FLAG_DATALEN: u32 = 0x0001;
/// `ID3v2_FLAG_UNSYNCH`.
pub const ID3V2_FLAG_UNSYNCH: u32 = 0x0002;
/// `ID3v2_FLAG_ENCRYPTION`.
pub const ID3V2_FLAG_ENCRYPTION: u32 = 0x0004;
/// `ID3v2_FLAG_COMPRESSION`.
pub const ID3V2_FLAG_COMPRESSION: u32 = 0x0008;

/// `ID3v2_PRIV_METADATA_PREFIX`.
pub const ID3V2_PRIV_METADATA_PREFIX: &str = "id3v2_priv.";

/// `PNGSIG` (`libavcodec/png.h`).
pub const PNGSIG: u64 = 0x8950_4e47_0d0a_1a0a;

// ---------------------------------------------------------------------------
// Metadata conversion tables (id3v2.c)
// ---------------------------------------------------------------------------

/// `ff_id3v2_34_metadata_conv`.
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

/// `ff_id3v2_4_metadata_conv`.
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

/// `id3v2_2_metadata_conv` (static in C).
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

/// `ff_id3v2_picture_types`.
pub const ID3V2_PICTURE_TYPES: [&str; 21] = [
    "Other",
    "32x32 pixels 'file icon'",
    "Other file icon",
    "Cover (front)",
    "Cover (back)",
    "Leaflet page",
    "Media (e.g. label side of CD)",
    "Lead artist/lead performer/soloist",
    "Artist/performer",
    "Conductor",
    "Band/Orchestra",
    "Composer",
    "Lyricist/text writer",
    "Recording Location",
    "During recording",
    "During performance",
    "Movie/video screen capture",
    "A bright coloured fish",
    "Illustration",
    "Band/artist logotype",
    "Publisher/Studio logotype",
];

/// `ff_id3v2_mime_tags`.
pub const ID3V2_MIME_TAGS: &[(&str, i32)] = &[
    ("image/gif", AV_CODEC_ID_GIF),
    ("image/jpeg", AV_CODEC_ID_MJPEG),
    ("image/jpg", AV_CODEC_ID_MJPEG),
    ("image/jxl", AV_CODEC_ID_JPEGXL),
    ("image/png", AV_CODEC_ID_PNG),
    ("image/tiff", AV_CODEC_ID_TIFF),
    ("image/bmp", AV_CODEC_ID_BMP),
    ("image/webp", AV_CODEC_ID_WEBP),
    ("JPG", AV_CODEC_ID_MJPEG), /* ID3v2.2 */
    ("PNG", AV_CODEC_ID_PNG),   /* ID3v2.2 */
];

// ---------------------------------------------------------------------------
// ID3v1 genres (id3v1.c), needed by read_ttag for TCON
// ---------------------------------------------------------------------------

/// `ID3v1_GENRE_MAX`.
pub const ID3V1_GENRE_MAX: usize = 191;

/// `ff_id3v1_genre_str`.
pub const ID3V1_GENRE_STR: [&str; 192] = [
    "Blues", "Classic Rock", "Country",
    "Dance", "Disco", "Funk",
    "Grunge", "Hip-Hop", "Jazz",
    "Metal", "New Age", "Oldies",
    "Other", "Pop", "R&B",
    "Rap", "Reggae", "Rock",
    "Techno", "Industrial", "Alternative",
    "Ska", "Death Metal", "Pranks",
    "Soundtrack", "Euro-Techno", "Ambient",
    "Trip-Hop", "Vocal", "Jazz+Funk",
    "Fusion", "Trance", "Classical",
    "Instrumental", "Acid", "House",
    "Game", "Sound Clip", "Gospel",
    "Noise", "AlternRock", "Bass",
    "Soul", "Punk", "Space",
    "Meditative", "Instrumental Pop", "Instrumental Rock",
    "Ethnic", "Gothic", "Darkwave",
    "Techno-Industrial", "Electronic", "Pop-Folk",
    "Eurodance", "Dream", "Southern Rock",
    "Comedy", "Cult", "Gangsta",
    "Top 40", "Christian Rap", "Pop/Funk",
    "Jungle", "Native American", "Cabaret",
    "New Wave", "Psychedelic", "Rave",
    "Showtunes", "Trailer", "Lo-Fi",
    "Tribal", "Acid Punk", "Acid Jazz",
    "Polka", "Retro", "Musical",
    "Rock & Roll", "Hard Rock", "Folk",
    "Folk-Rock", "National Folk", "Swing",
    "Fast Fusion", "Bebop", "Latin",
    "Revival", "Celtic", "Bluegrass",
    "Avantgarde", "Gothic Rock", "Progressive Rock",
    "Psychedelic Rock", "Symphonic Rock", "Slow Rock",
    "Big Band", "Chorus", "Easy Listening",
    "Acoustic", "Humour", "Speech",
    "Chanson", "Opera", "Chamber Music",
    "Sonata", "Symphony", "Booty Bass",
    "Primus", "Porn Groove", "Satire",
    "Slow Jam", "Club", "Tango",
    "Samba", "Folklore", "Ballad",
    "Power Ballad", "Rhythmic Soul", "Freestyle",
    "Duet", "Punk Rock", "Drum Solo",
    "A Cappella", "Euro-House", "Dance Hall",
    "Goa", "Drum & Bass", "Club-House",
    "Hardcore Techno", "Terror", "Indie",
    "BritPop", "Negerpunk", "Polsk Punk",
    "Beat", "Christian Gangsta Rap", "Heavy Metal",
    "Black Metal", "Crossover", "Contemporary Christian",
    "Christian Rock", "Merengue", "Salsa",
    "Thrash Metal", "Anime", "Jpop",
    "Synthpop", "Abstract", "Art Rock",
    "Baroque", "Bhangra", "Big Beat",
    "Breakbeat", "Chillout", "Downtempo",
    "Dub", "EBM", "Eclectic",
    "Electro", "Electroclash", "Emo",
    "Experimental", "Garage", "Global",
    "IDM", "Illbient", "Industro-Goth",
    "Jam Band", "Krautrock", "Leftfield",
    "Lounge", "Math Rock", "New Romantic",
    "Nu-Breakz", "Post-Punk", "Post-Rock",
    "Psytrance", "Shoegaze", "Space Rock",
    "Trop Rock", "World Music", "Neoclassical",
    "Audiobook", "Audio Theatre", "Neue Deutsche Welle",
    "Podcast", "Indie Rock", "G-Funk",
    "Dubstep", "Garage Rock", "Psybient",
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
    (hi << 8 | r8(io)) as u16
}

fn rl16(io: &mut dyn AvioRead) -> u16 {
    let lo = r8(io);
    (r8(io) << 8 | lo) as u16
}

fn rb24(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

fn rb32(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 24) | (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

/// `avio_r8`: zero at EOF/error.
fn avio_r8(io: &mut dyn AvioRead) -> u32 {
    r8(io)
}

/// `avio_rl32`.
fn avio_rl32(io: &mut dyn AvioRead) -> u32 {
    let lo = rl16(io);
    let hi = rl16(io);
    u32::from(lo) | (u32::from(hi) << 16)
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

/// `avio_skip`: seek when possible, otherwise read and discard.
fn avio_skip(io: &mut dyn AvioRead, offset: i64) {
    if io.avio_seek(offset, 1).is_ok() {
        return;
    }
    let mut left = offset;
    let mut buf = [0u8; 64];
    while left > 0 {
        let n = buf.len().min(left as usize);
        match io.avio_read(&mut buf[..n]) {
            Ok(0) | Err(_) => break,
            Ok(read) => left -= read as i64,
        }
    }
}

/// `avio_get_str`: read a NUL-terminated string of at most `maxlen` bytes
/// into `buf`, returning bytes consumed.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // reserve 1 byte for terminating 0
    let buflen = (buf.len() as i32 - 1).min(maxlen);
    let mut i = 0i32;
    while i < buflen {
        let c = r8(io) as u8;
        buf[i as usize] = c;
        if c == 0 {
            return i + 1;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    while i < maxlen {
        if r8(io) == 0 {
            return i + 1;
        }
        i += 1;
    }
    maxlen
}

/// C-string view of a decoded byte buffer (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `av_strncasecmp` on NUL-terminated byte strings.
fn strncasecmp(a: &str, b: &[u8], n: usize) -> i32 {
    let a = a.as_bytes();
    let mut i = 0;
    while i < n {
        let ca = a.get(i).copied().unwrap_or(0);
        let cb = b.get(i).copied().unwrap_or(0);
        let la = ca.to_ascii_lowercase();
        let lb = cb.to_ascii_lowercase();
        if la != lb {
            return i32::from(la) - i32::from(lb);
        }
        if ca == 0 {
            break;
        }
        i += 1;
    }
    0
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

/// `GET_UTF16` + `PUT_UTF8` loop of `decode_str`.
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
// Dictionary helpers
// ---------------------------------------------------------------------------

/// `ff_metadata_conv` over the port's `AVDictionary` (metadata.c).
fn metadata_conv(
    m: &mut Option<AVDictionary>,
    d_conv: Option<&[(&str, &str)]>,
    s_conv: Option<&[(&str, &str)]>,
) {
    let same = match (d_conv, s_conv) {
        (Some(a), Some(b)) => std::ptr::eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if same || m.is_none() {
        return;
    }
    let src = m.take().unwrap_or_default();
    let mut dst: Option<AVDictionary> = None;
    for e in src.entries() {
        let mut key = e.key.as_str();
        if let Some(conv) = s_conv {
            for (native, generic) in conv {
                if key.eq_ignore_ascii_case(native) {
                    key = generic;
                    break;
                }
            }
        }
        if let Some(conv) = d_conv {
            for (native, generic) in conv {
                if key.eq_ignore_ascii_case(generic) {
                    key = native;
                    break;
                }
            }
        }
        av_dict_set(
            &mut dst,
            Some(key),
            e.value.as_deref(),
            AV_DICT_MULTIKEY | AV_DICT_DEDUP,
        );
    }
    *m = dst;
}

/// `av_dict_set` over the port's `AVStream` `Vec` dictionary: an existing key
/// is removed with the C swap-with-last and the new pair is appended.
fn vec_dict_set(m: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(i) = m.iter().position(|(k, _)| k.eq_ignore_ascii_case(key)) {
        m.swap_remove(i);
    }
    m.push((key.to_string(), value.to_string()));
}

fn is_number(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit())
}

/// `get_date_tag`: exactly four digits.
fn get_date_tag(m: &Option<AVDictionary>, tag: &str) -> Option<String> {
    av_dict_get(m.as_ref(), tag, None, AV_DICT_MATCH_CASE)
        .and_then(|e| e.value.clone())
        .filter(|v| v.len() == 4 && is_number(v))
}

/// `merge_date`: TYER/TDAT/TIME (or the v2.2 TYE/TDA/TIM) become `date`.
fn merge_date(m: &mut Option<AVDictionary>) {
    let Some(year) = get_date_tag(m, "TYER").or_else(|| get_date_tag(m, "TYE")) else {
        return;
    };
    let mut date = year[..4.min(year.len())].to_string();
    av_dict_set(m, Some("TYER"), None, 0);
    av_dict_set(m, Some("TYE"), None, 0);

    let Some(dm) = get_date_tag(m, "TDAT").or_else(|| get_date_tag(m, "TDA")) else {
        if !date.is_empty() {
            av_dict_set(m, Some("date"), Some(&date), 0);
        }
        return;
    };
    // snprintf(date + 4, sizeof(date) - 4, "-%.2s-%.2s", t->value + 2, t->value);
    date.push('-');
    date.push_str(&dm[2.min(dm.len())..4.min(dm.len())]);
    date.push('-');
    date.push_str(&dm[..2.min(dm.len())]);
    av_dict_set(m, Some("TDAT"), None, 0);
    av_dict_set(m, Some("TDA"), None, 0);

    let Some(time) = get_date_tag(m, "TIME").or_else(|| get_date_tag(m, "TIM")) else {
        if !date.is_empty() {
            av_dict_set(m, Some("date"), Some(&date), 0);
        }
        return;
    };
    // snprintf(date + 10, sizeof(date) - 10, " %.2s:%.2s", t->value, t->value + 2);
    date.push(' ');
    date.push_str(&time[..2.min(time.len())]);
    date.push(':');
    date.push_str(&time[2.min(time.len())..4.min(time.len())]);
    av_dict_set(m, Some("TIME"), None, 0);
    av_dict_set(m, Some("TIM"), None, 0);

    if !date.is_empty() {
        av_dict_set(m, Some("date"), Some(&date), 0);
    }
}

// ---------------------------------------------------------------------------
// Extra metadata (APIC / CHAP / GEOB / PRIV)
// ---------------------------------------------------------------------------

/// `ID3v2ExtraMetaAPIC`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaApic {
    pub id: i32,
    pub picture_type: &'static str,
    pub description: String,
    pub data: Vec<u8>,
}

/// `ID3v2ExtraMetaCHAP` (metadata after `ff_metadata_conv`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaChap {
    pub element_id: String,
    pub start: u32,
    pub end: u32,
    pub meta: Vec<(String, String)>,
}

/// `ID3v2ExtraMetaGEOB`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaGeob {
    pub datasize: u32,
    pub mime_type: String,
    pub file_name: String,
    pub description: String,
    pub data: Vec<u8>,
}

/// `ID3v2ExtraMetaPRIV`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaPriv {
    pub owner: String,
    pub data: Vec<u8>,
}

/// The `ID3v2ExtraMeta::data` union.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Id3v2ExtraMetaData {
    Apic(Id3v2ExtraMetaApic),
    Chap(Id3v2ExtraMetaChap),
    Geob(Id3v2ExtraMetaGeob),
    Priv(Id3v2ExtraMetaPriv),
}

/// `ID3v2ExtraMeta`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMeta {
    pub tag: &'static str,
    pub data: Id3v2ExtraMetaData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtraMetaFunc {
    Geob,
    Apic,
    Chap,
    Priv,
}

/// `get_extra_meta_func`: match the 3-char (v2.2) or 4-char frame id.
fn get_extra_meta_func(tag: &[u8; 5], isv34: bool) -> Option<ExtraMetaFunc> {
    let table: [(&str, &str, ExtraMetaFunc); 4] = [
        ("GEO", "GEOB", ExtraMetaFunc::Geob),
        ("PIC", "APIC", ExtraMetaFunc::Apic),
        ("CHAP", "CHAP", ExtraMetaFunc::Chap),
        ("PRIV", "PRIV", ExtraMetaFunc::Priv),
    ];
    for (tag3, tag4, func) in table {
        let needle = if isv34 { tag4 } else { tag3 };
        let n = needle.as_bytes();
        let matches = if isv34 {
            tag[..4] == *n
        } else {
            tag[..3] == *n
        };
        if matches {
            return Some(func);
        }
    }
    None
}

/// `rstrip_spaces`.
fn rstrip_spaces(s: &mut String) {
    let trimmed = s.trim_end_matches(' ').len();
    s.truncate(trimmed);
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

/// `ff_id3v2_tag_len`.
#[must_use]
pub fn id3v2_tag_len(buf: &[u8]) -> i32 {
    if buf.len() < 10 {
        return 0;
    }
    let mut len = ((buf[6] as i32 & 0x7f) << 21)
        + ((buf[7] as i32 & 0x7f) << 14)
        + ((buf[8] as i32 & 0x7f) << 7)
        + (buf[9] as i32 & 0x7f)
        + ID3V2_HEADER_SIZE;
    if buf[5] & 0x10 != 0 {
        len += ID3V2_HEADER_SIZE;
    }
    len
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
fn read_ttag(io: &mut dyn AvioRead, mut taglen: i32, metadata: &mut Option<AVDictionary>, key: &str) {
    if taglen < 1 {
        return;
    }
    let encoding = r8(io) as i32;
    taglen -= 1;

    let Ok(mut dst) = decode_str(io, encoding, &mut taglen) else {
        return;
    };

    let mut key = key.to_string();
    if key == "TCON" || key == "TCO" {
        if let Some(g) = sscanf_paren_int(&dst).or_else(|| sscanf_int(&dst)) {
            if g <= ID3V1_GENRE_MAX as u32 {
                dst = ID3V1_GENRE_STR[g as usize].as_bytes().to_vec();
            }
        }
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
    av_dict_set(
        metadata,
        Some(&key),
        Some(&value),
        AV_DICT_DONT_OVERWRITE,
    );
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
        val = val.saturating_mul(10).saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    let v = if neg { -val } else { val };
    Some(v as i32 as u32)
}

/// Read a language/description frame (`read_lang_descr_tag`) for COMM/USLT.
fn read_lang_descr_tag(
    io: &mut dyn AvioRead,
    key: &str,
    mut taglen: i32,
    metadata: &mut Option<AVDictionary>,
) {
    if taglen < 4 {
        return;
    }
    let encoding = r8(io) as i32;
    let mut language = [0u8; 4];
    if read(io, &mut language[..3]) < 3 {
        return;
    }
    for p in language.iter_mut() {
        *p = p.to_ascii_lowercase();
    }
    // Some libraries set XXX for unknown language; by convention "und" is
    // represented as a key with no language.
    let lang = cstr(&language);
    let lang = if lang == "xxx" || lang == "und" {
        String::new()
    } else {
        lang
    };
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
        } else if (descr_len == 3
            && ff_convert_lang_to(&descriptor, AV_LANG_ISO639_2_BIBL).is_some())
            || (descr_len > 4
                && descriptor.as_bytes()[descr_len - 4] == b'-'
                && {
                    let suffix = &descriptor.as_bytes()[descr_len - 3..];
                    suffix.is_ascii()
                        && std::str::from_utf8(suffix)
                            .is_ok_and(|s| s.len() == 3 && ff_convert_lang_to(s, AV_LANG_ISO639_2_BIBL).is_some())
                })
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
    av_dict_set(
        metadata,
        Some(&full_key),
        Some(&value),
        AV_DICT_DONT_OVERWRITE,
    );
}

/// Read a GEOB frame (`read_geobtag`).
fn read_geobtag(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    _tag: &str,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
) {
    if taglen < 1 {
        return;
    }
    let encoding = r8(io) as i32;
    taglen -= 1;

    let mime_type = match decode_str(io, 0, &mut taglen) {
        Ok(d) if taglen > 0 => cstr(&d),
        _ => return,
    };
    let file_name = match decode_str(io, encoding, &mut taglen) {
        Ok(d) if taglen > 0 => cstr(&d),
        _ => return,
    };
    let description = match decode_str(io, encoding, &mut taglen) {
        Ok(d) if taglen >= 0 => cstr(&d),
        _ => return,
    };
    let mut data = Vec::new();
    if taglen > 0 {
        data.resize(taglen as usize, 0);
        let len = read(io, &mut data);
        data.truncate(len);
    }
    extra_meta.push(Id3v2ExtraMeta {
        tag: "GEOB",
        data: Id3v2ExtraMetaData::Geob(Id3v2ExtraMetaGeob {
            datasize: data.len() as u32,
            mime_type,
            file_name,
            description,
            data,
        }),
    });
}

/// Read an APIC frame (`read_apic`).
fn read_apic(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
    version: u8,
) {
    let end = io.avio_tell() + i64::from(taglen);
    if taglen <= 4 || (version == 2 && taglen <= 6) {
        let _ = io.avio_seek(end, 0);
        return;
    }
    let enc = r8(io) as i32;
    taglen -= 1;

    let mut mimetype = [0u8; 64];
    if version == 2 {
        if io.avio_read(&mut mimetype[..3]).is_err() {
            let _ = io.avio_seek(end, 0);
            return;
        }
        mimetype[3] = 0;
        taglen -= 3;
    } else {
        let ret = avio_get_str(io, taglen, &mut mimetype);
        if ret < 0 || ret >= taglen {
            let _ = io.avio_seek(end, 0);
            return;
        }
        taglen -= ret;
    }

    let mut id = AV_CODEC_ID_NONE;
    for (mime, codec) in ID3V2_MIME_TAGS {
        if strncasecmp(mime, &mimetype, 64) == 0 {
            id = *codec;
            break;
        }
    }
    if id == AV_CODEC_ID_NONE {
        let _ = io.avio_seek(end, 0);
        return;
    }

    let mut pic_type = r8(io) as i32;
    taglen -= 1;
    if !(0..ID3V2_PICTURE_TYPES.len() as i32).contains(&pic_type) {
        pic_type = 0;
    }
    let picture_type = ID3V2_PICTURE_TYPES[pic_type as usize];

    let Ok(description) = decode_str(io, enc, &mut taglen) else {
        let _ = io.avio_seek(end, 0);
        return;
    };
    let mut description = cstr(&description);

    if taglen <= 0 {
        let _ = io.avio_seek(end, 0);
        return;
    }
    let mut data = vec![0u8; taglen as usize];
    if read(io, &mut data) != taglen as usize {
        let _ = io.avio_seek(end, 0);
        return;
    }

    // The description must be unique, and some ID3v2 tag writers add spaces
    // to write several APIC entries with the same description.
    rstrip_spaces(&mut description);
    extra_meta.push(Id3v2ExtraMeta {
        tag: "APIC",
        data: Id3v2ExtraMetaData::Apic(Id3v2ExtraMetaApic {
            id,
            picture_type,
            description,
            data,
        }),
    });
}

/// Read a PRIV frame (`read_priv`).
fn read_priv(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
) {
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

/// Read a CHAP frame (`read_chapter`).
fn read_chapter(
    io: &mut dyn AvioRead,
    mut len: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
    version: u8,
) {
    let element_id = match decode_str(io, 0, &mut len) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    if len < 16 {
        return;
    }
    let start = rb32(io);
    let end = rb32(io);
    skip(io, 8);

    let mut meta: Option<AVDictionary> = None;
    len -= 16;
    while len > 10 {
        let mut tag = [0u8; 5];
        if read(io, &mut tag[..4]) < 4 {
            break;
        }
        /* Embedded frames use the same header as the surrounding tag.
         * 2.2 has no CHAP. 2.3 sizes are plain; 2.4 sizes are synchsafe. */
        let tlen = if version == 4 {
            get_size(io, 4)
        } else {
            rb32(io)
        };
        skip(io, 2);
        len -= 10;
        if tlen > len as u32 {
            break;
        }
        let fstart = io.avio_tell();
        let tagstr = cstr(&tag);
        if tag[0] == b'T' {
            read_ttag(io, tlen as i32, &mut meta, &tagstr);
        }
        let consumed = io.avio_tell() - fstart;
        if consumed < 0 || consumed > i64::from(tlen) {
            break;
        }
        if io.avio_seek(i64::from(tlen) - consumed, 1).is_err() {
            break;
        }
        len = (len as u32).wrapping_sub(tlen) as i32;
    }

    metadata_conv(&mut meta, None, Some(ID3V2_34_METADATA_CONV));
    metadata_conv(&mut meta, None, Some(ID3V2_4_METADATA_CONV));

    let mut meta_vec = Vec::new();
    if let Some(m) = &meta {
        for e in m.entries() {
            meta_vec.push((e.key.clone(), e.value.clone().unwrap_or_default()));
        }
    }
    extra_meta.push(Id3v2ExtraMeta {
        tag: "CHAP",
        data: Id3v2ExtraMetaData::Chap(Id3v2ExtraMetaChap {
            element_id,
            start,
            end,
            meta: meta_vec,
        }),
    });
}

/// Parse one tag body after its 10-byte header (`id3v2_parse`).
pub fn id3v2_parse(
    io: &mut dyn AvioRead,
    metadata: &mut Option<AVDictionary>,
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
            let dlen: u32;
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
            len = len.wrapping_sub(taghdrlen.wrapping_add(tlen as i32));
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
                dlen = rb32(io);
                tlen -= 4;
            } else {
                dlen = tlen;
            }
            // dlen is only consumed by the zlib branch (not ported, see the
            // module limits); the read above is kept for byte-exactness.
            let _ = dlen;

            let tcomp = tflags & ID3V2_FLAG_COMPRESSION != 0;
            let tencr = tflags & ID3V2_FLAG_ENCRYPTION != 0;

            let extra_func = get_extra_meta_func(&tag, isv34);
            let tagstr = cstr(&tag);

            /* skip encrypted tags and, if no zlib, compressed tags */
            if tencr || tcomp {
                skip(io, i64::from(tlen));
            } else if tag[0] == b'T'
                || tag[..4] == *b"USLT"
                || tagstr == comm_frame
                || extra_func.is_some()
            {
                let mut frame_data: Option<Vec<u8>> = None;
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
                    frame_data = Some(buffer);
                }

                let mut local = frame_data.map(SliceIo::new);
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
                } else if let Some(func) = extra_func {
                    match func {
                        ExtraMetaFunc::Geob => {
                            read_geobtag(pbx, tlen as i32, &tagstr, &mut extra_meta)
                        }
                        ExtraMetaFunc::Apic => read_apic(pbx, tlen as i32, &mut extra_meta, version),
                        ExtraMetaFunc::Chap => {
                            read_chapter(pbx, tlen as i32, &mut extra_meta, version)
                        }
                        ExtraMetaFunc::Priv => read_priv(pbx, tlen as i32, &mut extra_meta),
                    }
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
        let mut n = 0usize;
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
// id3v2_read (ff_id3v2_read / id3v2_read_internal)
// ---------------------------------------------------------------------------

/// `id3v2_read_internal`: parse all consecutive `ID3v2` tags at the current
/// position (bounded by `max_search_size`), apply the metadata conversions
/// and merge the v2.3 date fields. Metadata goes into `metadata` (upstream
/// `s->metadata`); the returned list is the extra meta (`APIC`/`CHAP`/...).
pub fn id3v2_read(
    io: &mut dyn AvioRead,
    magic: &[u8],
    metadata: &mut Option<AVDictionary>,
    max_search_size: i64,
) -> Vec<Id3v2ExtraMeta> {
    let mut extra_meta: Vec<Id3v2ExtraMeta> = Vec::new();

    if max_search_size != 0 && max_search_size < i64::from(ID3V2_HEADER_SIZE) {
        return extra_meta;
    }
    let start = io.avio_tell();
    loop {
        let off = io.avio_tell();
        if max_search_size != 0 && off - start >= max_search_size - i64::from(ID3V2_HEADER_SIZE)
        {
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
            let len = ((buf[6] as i32 & 0x7f) << 21)
                | ((buf[7] as i32 & 0x7f) << 14)
                | ((buf[8] as i32 & 0x7f) << 7)
                | (buf[9] as i32 & 0x7f);
            let extras = id3v2_parse(io, metadata, len, buf[3], buf[5]);
            extra_meta.extend(extras);
        } else {
            let _ = io.avio_seek(off, 0);
            break;
        }
    }
    metadata_conv(metadata, None, Some(ID3V2_34_METADATA_CONV));
    metadata_conv(metadata, None, Some(ID3V2_2_METADATA_CONV));
    metadata_conv(metadata, None, Some(ID3V2_4_METADATA_CONV));
    merge_date(metadata);
    extra_meta
}

// ---------------------------------------------------------------------------
// ff_id3v2_parse_apic / ff_id3v2_parse_priv
// ---------------------------------------------------------------------------

/// `ff_add_attached_pic(s, NULL, NULL, &apic->buf, 0)` + the `AVStream`
/// fields `ff_id3v2_parse_apic` sets.
///
/// # Errors
/// Never fails in this port (`avformat_new_stream` cannot fail); the
/// signature keeps upstream's `int` result shape.
pub fn parse_apic(
    ctx: &mut AVFormatContext,
    extra_meta: &[Id3v2ExtraMeta],
) -> Result<(), i32> {
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Apic(apic) = &meta.data else {
            continue;
        };
        let st = ctx.new_stream();
        st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
        st.disposition |= disposition::ATTACHED_PIC;
        let mut pkt = AVPacket::new(&apic.data);
        pkt.stream_index = st.index;
        pkt.flags |= pkt_flag::KEY;
        st.attached_pic = Some(pkt);
        st.codecpar.codec_id = apic.id;

        let sig = {
            let d = st.attached_pic.as_ref().map_or(&[][..], |p| p.data());
            let mut v = 0u64;
            for i in 0..8 {
                v = (v << 8) | u64::from(d.get(i).copied().unwrap_or(0));
            }
            v
        };
        if sig == PNGSIG {
            st.codecpar.codec_id = AV_CODEC_ID_PNG;
        }

        if !apic.description.is_empty() {
            vec_dict_set(&mut st.metadata, "title", &apic.description);
        }
        vec_dict_set(&mut st.metadata, "comment", apic.picture_type);
    }
    Ok(())
}

/// `ff_id3v2_parse_priv_dict` / `ff_id3v2_parse_priv`: every PRIV frame
/// becomes a `id3v2_priv.<owner>` metadata entry with non-printable bytes
/// escaped as `\xNN`.
///
/// # Errors
/// Never fails in this port; the signature keeps upstream's `int` result.
pub fn parse_priv(
    ctx: &mut AVFormatContext,
    extra_meta: &[Id3v2ExtraMeta],
) -> Result<(), i32> {
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Priv(priv_meta) = &meta.data else {
            continue;
        };
        let key = format!("{ID3V2_PRIV_METADATA_PREFIX}{}", priv_meta.owner);
        let mut escaped = String::new();
        for &b in &priv_meta.data {
            if b < 32 || b > 126 || b == b'\\' {
                escaped.push_str(&format!("\\x{b:02x}"));
            } else {
                escaped.push(char::from(b));
            }
        }
        av_dict_set(
            &mut ctx.metadata,
            Some(&key),
            Some(&escaped),
            AV_DICT_DONT_OVERWRITE | AV_DICT_DONT_STRDUP_KEY | AV_DICT_DONT_STRDUP_VAL,
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// bonk_probe / bonk_read_header / ff_raw_read_partial_packet
// ---------------------------------------------------------------------------

/// `bonk_probe`: scan for `0x00 'B' 'O' 'N' 'K'` and validate the 17-byte
/// extradata that follows it.
///
/// The C probe buffer is zero-padded, so reads past `data` see 0.
#[must_use]
pub fn probe_bytes(data: &[u8]) -> i32 {
    // C: for (int i = 0; i < p->buf_size - 22; i++)
    let n = data.len() as i64 - 22;
    if n <= 0 {
        return 0;
    }
    let b = |i: usize| data.get(i).copied().unwrap_or(0);
    let rl32 = |off: usize| {
        u32::from(b(off))
            | (u32::from(b(off + 1)) << 8)
            | (u32::from(b(off + 2)) << 16)
            | (u32::from(b(off + 3)) << 24)
    };
    let rl16 = |off: usize| u16::from(b(off)) | (u16::from(b(off + 1)) << 8);

    for i in 0..n as usize {
        if b(i) == 0 && rl32(i + 1) == BONK_TAG {
            if b(i + 5) != 0 {
                return 0;
            }
            if rl32(i + 6) == 0 {
                return 0;
            }
            if rl32(i + 10) == 0 {
                return 0;
            }
            if b(i + 14) == 0 {
                return 0;
            }
            let n_taps = rl16(i + 17);
            if n_taps == 0 || n_taps > 2048 {
                return 0;
            }
            if b(i + 19) == 0 {
                return 0;
            }
            if rl16(i + 20) == 0 {
                return 0;
            }
            return AVPROBE_SCORE_MAX;
        }
    }

    0
}

/// `ffio_read_size` (libavformat/aviobuf.c): read exactly `buf.len()` bytes.
/// EOF and short reads map to `AVERROR_INVALIDDATA`.
fn ffio_read_size(io: &mut dyn AvioRead, buf: &mut [u8]) -> Result<(), i32> {
    match io.avio_read(buf) {
        Ok(n) if n == buf.len() => Ok(()),
        Err(e) if e != AVERROR_EOF => Err(e),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

/// `avpriv_set_pts_info(st, 64, 1, sample_rate)`: the raw u32 rate is passed
/// to `av_reduce` exactly like C's `unsigned int` parameter (a rate with bit
/// 31 set must not be sign-extended).
fn set_pts_info(st: &mut rustmpeg_format_core::context::AVStream, rate: u32) {
    let (n, d, _exact) = av_reduce(1, i64::from(rate), i64::from(i32::MAX));
    if n > 0 && d > 0 {
        st.time_base = AVRational::new(n, d);
        st.pts_wrap_bits = 64;
    }
}

/// raw Bonk demuxer (`ff_bonk_demuxer`).
#[derive(Debug)]
pub struct BonkDemuxer {
    /// The `raw_packet_size` AVOption (rawdec.c, default 1024).
    pub raw_packet_size: i32,
}

impl Default for BonkDemuxer {
    fn default() -> Self {
        Self {
            raw_packet_size: RAW_PACKET_SIZE,
        }
    }
}

impl BonkDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl InputFormat for BonkDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "bonk"
    }

    fn long_name(&self) -> &'static str {
        "raw Bonk"
    }

    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {
        // C: while (!avio_feof(s->pb)) { b = avio_r8(pb); if (!b) { ... } }
        //
        // avio_feof() is C's sticky eof_reached flag; the positional
        // avio_eof() check is observationally equivalent here: the only way
        // the loop ends without break/return is a zero byte at EOF, which
        // the t != BONK/ID3 arm turns into AVERROR_INVALIDDATA (a read at
        // EOF yields 0 bytes, so no extradata can follow either).
        while !io.avio_eof() {
            let b = avio_r8(io);
            if b == 0 {
                // ffio_ensure_seekback(s->pb, 3): no-op for the seekable
                // inputs modelled here (see the module limits).
                let t = avio_rl32(io);
                if t == BONK_TAG {
                    break;
                } else if t == ID3_TAG {
                    let _ = io.avio_seek(-3, 1);
                    let extra_meta = id3v2_read(io, ID3V2_DEFAULT_MAGIC, &mut ctx.metadata, 0);
                    if !extra_meta.is_empty() {
                        parse_apic(ctx, &extra_meta)?;
                        parse_priv(ctx, &extra_meta)?;
                    }
                    avio_skip(io, 8);
                } else {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        let st = ctx.new_stream();
        // ff_get_extradata(s, st->codecpar, s->pb, 17).
        let mut extradata = [0u8; 17];
        ffio_read_size(io, &mut extradata)?;
        st.codecpar.extradata = extradata.to_vec();
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.codec_id = AV_CODEC_ID_BONK;
        let rate = u32::from_le_bytes([extradata[5], extradata[6], extradata[7], extradata[8]]);
        st.codecpar.sample_rate = rate as i32;
        st.codecpar.ch_layout.nb_channels = i32::from(extradata[9]);
        if st.codecpar.ch_layout.nb_channels == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // st->duration = AV_RL32(extradata + 1) / nb_channels (unsigned div).
        st.duration = i64::from(u32::from_le_bytes([
            extradata[1],
            extradata[2],
            extradata[3],
            extradata[4],
        ])) / i64::from(st.codecpar.ch_layout.nb_channels);
        // avpriv_set_pts_info(st, 64, 1, sample_rate).
        set_pts_info(st, rate);

        ctx.format_name = "bonk".to_string();
        ctx.format_long_name = "raw Bonk".to_string();
        Ok(())
    }

    fn read_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        // ff_raw_read_partial_packet (libavformat/rawdec.c).
        let size = self.raw_packet_size;
        if size < 0 {
            // av_new_packet(pkt, size) returns AVERROR(EINVAL).
            return Err(-22);
        }
        let pos = io.avio_tell();
        let mut data = vec![0u8; size as usize];
        let n = io.avio_read(&mut data)?;
        if n == 0 {
            if size == 0 && !io.avio_eof() {
                // avio_read_partial(size = 0) returns 0 (empty packet) when
                // not at EOF.
                return Ok(AVPacket::new(&[]));
            }
            // avio_read_partial() reports AVERROR_EOF when no byte is left.
            return Err(AVERROR_EOF);
        }
        data.truncate(n);
        let mut pkt = AVPacket::new(&data);
        pkt.pos = pos;
        pkt.stream_index = 0;
        Ok(pkt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// 17-byte extradata: version 0, duration, rate, channels, flags,
    /// n_taps, down_sampling, samples_per_packet.
    fn extradata(duration: u32, rate: u32, channels: u8, n_taps: u16) -> [u8; 17] {
        let mut e = [0u8; 17];
        e[1..5].copy_from_slice(&duration.to_le_bytes());
        e[5..9].copy_from_slice(&rate.to_le_bytes());
        e[9] = channels;
        e[10] = 1; // lossless
        e[12..14].copy_from_slice(&n_taps.to_le_bytes());
        e[14] = 1; // down_sampling
        e[15..17].copy_from_slice(&1024u16.to_le_bytes());
        e
    }

    fn bonk_file(payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0u8, b'B', b'O', b'N', b'K'];
        v.extend_from_slice(&extradata(48000, 44100, 2, 16));
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn probe_scores() {
        let data = bonk_file(&[0xAA; 64]);
        assert_eq!(probe_bytes(&data), 100);
        // magic not at offset 0
        let mut shifted = vec![0x55; 7];
        shifted.extend_from_slice(&data);
        assert_eq!(probe_bytes(&shifted), 100);
        // too short for the scan loop
        assert_eq!(probe_bytes(&data[..22]), 0);
        assert_eq!(probe_bytes(&data[..21]), 0);
        assert_eq!(probe_bytes(&[]), 0);
        // version != 0
        let mut v = data.clone();
        v[5] = 1;
        assert_eq!(probe_bytes(&v), 0);
        // duration == 0
        let mut v = data.clone();
        v[6..10].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        // sample rate == 0
        let mut v = data.clone();
        v[10..14].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        // channels == 0
        let mut v = data.clone();
        v[14] = 0;
        assert_eq!(probe_bytes(&v), 0);
        // n_taps == 0 / > 2048
        let mut v = data.clone();
        v[17..19].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        let mut v = data.clone();
        v[17..19].copy_from_slice(&2049u16.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        // down_sampling == 0
        let mut v = data.clone();
        v[19] = 0;
        assert_eq!(probe_bytes(&v), 0);
        // samples_per_packet == 0
        let mut v = data.clone();
        v[20..22].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(probe_bytes(&v), 0);
        // A failing check returns 0 immediately, even with a valid magic later.
        let mut both = data.clone();
        both[5] = 1; // first magic invalid
        both.extend_from_slice(&data); // second magic valid
        assert_eq!(probe_bytes(&both), 0);
    }

    #[test]
    fn header_basic() {
        let payload = (0..3000u32).map(|i| (i * 7 + 3) as u8).collect::<Vec<_>>();
        let data = bonk_file(&payload);
        let mut demux = BonkDemuxer::new();
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "bonk");
        assert_eq!(ctx.format_long_name, "raw Bonk");
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BONK);
        assert_eq!(st.codecpar.sample_rate, 44100);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 2);
        assert_eq!(st.duration, 24000);
        assert_eq!(st.time_base, AVRational::new(1, 44100));
        assert_eq!(st.pts_wrap_bits, 64);
        assert_eq!(st.codecpar.extradata, data[5..22]);
        assert_eq!(io.avio_tell(), 22);

        // ff_raw_read_partial_packet: 1024-byte reads.
        let p0 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p0.pos, p0.size()), (22, 1024));
        let p1 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p1.pos, p1.size()), (1046, 1024));
        let p2 = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!((p2.pos, p2.size()), (2070, 952));
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn header_id3_apic_priv() {
        // 0x00 0x20 + ID3v2.3 tag + 8 skipped bytes + BONK magic.
        let mut tag = b"ID3\x03\x00\x00".to_vec();
        let mut body = Vec::new();
        // TIT2 "Hello"
        let payload = b"\x00Hello\x00";
        body.extend_from_slice(b"TIT2");
        body.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(payload);
        // APIC PNG
        let mut apic = Vec::new();
        apic.push(0);
        apic.extend_from_slice(b"image/png\x00");
        apic.push(3);
        apic.push(b'd');
        apic.push(0);
        apic.extend_from_slice(b"\x89PNG\r\n\x1a\nDATA");
        body.extend_from_slice(b"APIC");
        body.extend_from_slice(&(apic.len() as u32).to_be_bytes());
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&apic);
        // PRIV
        let mut privf = Vec::new();
        privf.extend_from_slice(b"own\x00");
        privf.extend_from_slice(&[1, 2, 3]);
        body.extend_from_slice(b"PRIV");
        body.extend_from_slice(&(privf.len() as u32).to_be_bytes());
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(&privf);
        tag.extend_from_slice(&syncsafe(body.len() as u32));
        tag.extend_from_slice(&body);

        let mut data = vec![0u8, 0x20];
        data.extend_from_slice(&tag);
        data.extend_from_slice(&[0u8; 8]);
        data.extend_from_slice(&bonk_file(&[0xAA; 64]));

        let mut demux = BonkDemuxer::new();
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        // APIC stream
        let pic = &ctx.streams[0];
        assert_eq!(pic.codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(pic.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(
            pic.disposition & disposition::ATTACHED_PIC,
            disposition::ATTACHED_PIC
        );
        assert_eq!(pic.attached_pic.as_ref().unwrap().data(), b"\x89PNG\r\n\x1a\nDATA");
        assert_eq!(pic.metadata[0], ("title".to_string(), "d".to_string()));
        assert_eq!(
            pic.metadata[1],
            ("comment".to_string(), "Cover (front)".to_string())
        );
        // audio stream
        let st = &ctx.streams[1];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_BONK);
        assert_eq!(st.codecpar.sample_rate, 44100);
        // metadata
        let md = ctx.metadata.as_ref().unwrap();
        assert_eq!(
            av_dict_get(Some(md), "title", None, 0).unwrap().value.as_deref(),
            Some("Hello")
        );
        assert_eq!(
            av_dict_get(Some(md), "id3v2_priv.own", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("\\x01\\x02\\x03")
        );
        // payload starts right after the 8 skipped bytes + magic + extradata
        assert_eq!(io.avio_tell(), 2 + tag.len() as i64 + 8 + 22);
    }

    #[test]
    fn header_bad_magic() {
        let mut data = vec![0u8];
        data.extend_from_slice(b"AAAA");
        data.extend_from_slice(&[0xAA; 64]);
        let mut demux = BonkDemuxer::new();
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn header_zero_channels_and_short() {
        let mut data = bonk_file(&[0xAA; 64]);
        data[14] = 0; // channels
        let mut demux = BonkDemuxer::new();
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );

        let short = bonk_file(&[]);
        let mut io = MemoryIo::from_slice(&short[..10]);
        let mut ctx = AVFormatContext::new("t.bonk");
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn header_without_magic_at_eof() {
        // No BONK magic at all: the scan hits EOF and extradata read fails.
        let data = [0xAAu8; 64];
        let mut demux = BonkDemuxer::new();
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Empty input behaves the same.
        let mut io = MemoryIo::from_slice(&[]);
        let mut ctx = AVFormatContext::new("t.bonk");
        assert_eq!(
            demux.read_header(&mut ctx, &mut io).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn raw_packet_size_option() {
        let data = bonk_file(&[0xAA; 100]);
        let mut demux = BonkDemuxer {
            raw_packet_size: 10,
        };
        let mut ctx = AVFormatContext::new("t.bonk");
        let mut io = MemoryIo::from_slice(&data);
        demux.read_header(&mut ctx, &mut io).unwrap();
        let mut sizes = Vec::new();
        while let Ok(p) = demux.read_packet(&mut ctx, &mut io) {
            sizes.push(p.size());
        }
        assert_eq!(sizes, vec![10; 10]);

        let mut demux = BonkDemuxer {
            raw_packet_size: -1,
        };
        assert_eq!(
            demux.read_packet(&mut ctx, &mut io).unwrap_err(),
            -22
        );
    }

    #[test]
    fn set_pts_info_large_rate() {
        // A rate with bit 31 set must be passed to av_reduce as u32 (C's
        // unsigned int parameter), not sign-extended.
        let mut st = rustmpeg_format_core::context::AVStream::new(0);
        set_pts_info(&mut st, 0x8000_0000);
        assert_eq!(st.time_base, AVRational::new(1, i32::MAX));
        let mut st = rustmpeg_format_core::context::AVStream::new(0);
        set_pts_info(&mut st, 0);
        assert_eq!(st.time_base, AVRational::new(0, 1));
        assert_eq!(st.pts_wrap_bits, 33);
    }

    /// ID3v2.4 tag with one frame.
    fn tag_v4(frame_id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(frame_id);
        let sz = payload.len() as u32;
        body.extend_from_slice(&syncsafe(sz));
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(payload);
        let n = body.len() as u32;
        let mut out = b"ID3\x04\x00\x00".to_vec();
        out.extend_from_slice(&syncsafe(n));
        out.extend_from_slice(&body);
        out
    }

    fn syncsafe(n: u32) -> [u8; 4] {
        [
            ((n >> 21) & 0x7f) as u8,
            ((n >> 14) & 0x7f) as u8,
            ((n >> 7) & 0x7f) as u8,
            (n & 0x7f) as u8,
        ]
    }

    #[test]
    fn syncsafe_helpers() {
        assert!(is_syncsafe(0));
        assert!(is_syncsafe(0x7f));
        assert!(!is_syncsafe(0x80));
        assert_eq!(size_to_syncsafe(0x148), 0xc8);
        assert_eq!(size_to_syncsafe(0x7f7f_7f7f), 0x0fff_ffff);
    }

    #[test]
    fn match_and_tag_len() {
        let tag = tag_v4(b"TIT2", b"\x03hi\0");
        assert!(id3v2_match(&tag, ID3V2_DEFAULT_MAGIC));
        assert_eq!(id3v2_tag_len(&tag), tag.len() as i32);
        assert!(!id3v2_match(b"ID", ID3V2_DEFAULT_MAGIC));
        let mut footer = tag.clone();
        footer[5] = 0x10;
        assert_eq!(id3v2_tag_len(&footer), tag.len() as i32 + 10);
    }

    #[test]
    fn read_text_frame_and_conv() {
        let tag = tag_v4(b"TIT2", b"\x03hello\0");
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert!(extra.is_empty());
        let e = av_dict_get(md.as_ref(), "title", None, 0).unwrap();
        assert_eq!(e.value.as_deref(), Some("hello"));
        assert_eq!(io.avio_tell(), tag.len() as i64);
    }

    #[test]
    fn read_stops_at_search_limit() {
        let tag = tag_v4(b"TIT2", b"\x03hi\0");
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 10);
        assert!(extra.is_empty());
        assert!(md.is_none());
        assert_eq!(io.avio_tell(), 0);
    }

    #[test]
    fn comment_language_suffix() {
        // COMM: enc 0, lang "eng", empty descriptor, "hi"
        let mut body = Vec::new();
        body.push(0);
        body.extend_from_slice(b"eng");
        body.push(0);
        body.extend_from_slice(b"hi\0");
        let tag = tag_v4(b"COMM", &body);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        let e = av_dict_get(md.as_ref(), "comment-eng", None, 0).unwrap();
        assert_eq!(e.value.as_deref(), Some("hi"));
    }

    #[test]
    fn apic_creates_attached_pic_stream() {
        let mut body = Vec::new();
        body.push(0); // encoding ISO-8859
        body.extend_from_slice(b"image/png\0");
        body.push(3); // Cover (front)
        body.push(b'd');
        body.push(0);
        body.extend_from_slice(b"\x89PNG\r\n\x1a\nDATA");
        let tag = tag_v4(b"APIC", &body);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        let mut ctx = AVFormatContext::new("t.bonk");
        ctx.new_stream();
        parse_apic(&mut ctx, &extra).unwrap();
        assert_eq!(ctx.streams.len(), 2);
        let st = &ctx.streams[1];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(
            st.disposition & disposition::ATTACHED_PIC,
            disposition::ATTACHED_PIC
        );
        let pic = st.attached_pic.as_ref().unwrap();
        assert_eq!(pic.data(), b"\x89PNG\r\n\x1a\nDATA");
        assert_eq!(pic.stream_index, 1);
        assert_eq!(st.metadata[0], ("title".to_string(), "d".to_string()));
        assert_eq!(
            st.metadata[1],
            ("comment".to_string(), "Cover (front)".to_string())
        );
    }

    #[test]
    fn read_v22_tag() {
        // v2.2 frame: 3-byte id, 3-byte size, no flags.
        let mut body = Vec::new();
        body.extend_from_slice(b"TT2");
        body.extend_from_slice(&[0, 0, 3]);
        body.extend_from_slice(b"\x00hi");
        let mut tag = b"ID3\x02\x00\x00".to_vec();
        tag.extend_from_slice(&[0, 0, 0, body.len() as u8]);
        tag.extend_from_slice(&body);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert!(extra.is_empty());
        assert_eq!(
            av_dict_get(md.as_ref(), "title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("hi")
        );
    }

    #[test]
    fn unsynchronised_frame_data() {
        // Tag-level unsync flag; the 0xff 0x00 pair is de-unsynchronised.
        let payload = [0x00u8, b'a', 0xff, 0x00, b'b', 0x00];
        let mut tag = b"ID3\x03\x00\x80".to_vec();
        let n = 10 + payload.len() as u32;
        tag.extend_from_slice(&syncsafe(n));
        tag.extend_from_slice(b"TIT2");
        tag.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        tag.extend_from_slice(&[0, 0]);
        tag.extend_from_slice(&payload);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(
            av_dict_get(md.as_ref(), "title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("a\u{ff}b")
        );
    }

    #[test]
    fn chained_tags_merge() {
        let mut all = tag_v4(b"TIT2", b"\x03one\0");
        all.extend_from_slice(&tag_v4(b"TPE1", b"\x03art\0"));
        let mut io = MemoryIo::from_slice(&all);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(
            av_dict_get(md.as_ref(), "title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("one")
        );
        assert_eq!(
            av_dict_get(md.as_ref(), "artist", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("art")
        );
        assert_eq!(io.avio_tell(), all.len() as i64);
    }

    #[test]
    fn tcon_and_txxx() {
        let mut all = tag_v4(b"TCON", b"\x00(17)\0");
        let mut txxx = Vec::new();
        txxx.push(0);
        txxx.extend_from_slice(b"custom\0value\0");
        all.extend_from_slice(&tag_v4(b"TXXX", &txxx));
        let mut io = MemoryIo::from_slice(&all);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(
            av_dict_get(md.as_ref(), "genre", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("Rock")
        );
        assert_eq!(
            av_dict_get(md.as_ref(), "custom", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("value")
        );
    }

    #[test]
    fn footer_is_skipped() {
        let mut tag = tag_v4(b"TIT2", b"\x03hi\0");
        tag[5] = 0x10; // footer present
        tag.extend_from_slice(&[0u8; 10]); // footer
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(
            av_dict_get(md.as_ref(), "title", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("hi")
        );
        assert_eq!(io.avio_tell(), tag.len() as i64);
    }

    #[test]
    fn priv_and_geob_extra_meta() {
        let mut priv_body = Vec::new();
        priv_body.push(b'o');
        priv_body.extend_from_slice(b"wn\0");
        priv_body.extend_from_slice(&[1, 2, 3]);
        let tag = tag_v4(b"PRIV", &priv_body);

        let mut body = Vec::new();
        body.push(0);
        body.extend_from_slice(b"text/plain\0");
        body.extend_from_slice(b"f.txt\0");
        body.extend_from_slice(b"desc\0");
        body.extend_from_slice(b"xyz");
        let tag2 = tag_v4(b"GEOB", &body);

        let mut all = tag.clone();
        all.extend_from_slice(&tag2);
        let mut io = MemoryIo::from_slice(&all);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(extra.len(), 2);
        assert_eq!(extra[0].tag, "PRIV");
        let Id3v2ExtraMetaData::Priv(p) = &extra[0].data else {
            panic!()
        };
        assert_eq!(p.owner, "own");
        assert_eq!(p.data, vec![1, 2, 3]);
        let Id3v2ExtraMetaData::Geob(g) = &extra[1].data else {
            panic!()
        };
        assert_eq!(g.mime_type, "text/plain");
        assert_eq!(g.file_name, "f.txt");
        assert_eq!(g.description, "desc");
        assert_eq!(g.data, b"xyz");
    }

    #[test]
    fn priv_metadata_escaping() {
        let mut priv_body = Vec::new();
        priv_body.extend_from_slice(b"own\0");
        priv_body.extend_from_slice(&[0x01, b'a', b'\\', 0x7f, 0xfe]);
        let tag = tag_v4(b"PRIV", &priv_body);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        let mut ctx = AVFormatContext::new("t.bonk");
        parse_priv(&mut ctx, &extra).unwrap();
        // 0x01 -> \x01, 'a' -> a, '\\' (0x5c) -> \x5c, 0x7f -> \x7f, 0xfe -> \xfe
        assert_eq!(
            av_dict_get(ctx.metadata.as_ref(), "id3v2_priv.own", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("\\x01a\\x5c\\x7f\\xfe")
        );
    }

    #[test]
    fn merge_date_fields() {
        let mut all = tag_v4(b"TYER", b"\x002020\0");
        all.extend_from_slice(&tag_v4(b"TDAT", b"\x002103\0"));
        all.extend_from_slice(&tag_v4(b"TIME", b"\x001234\0"));
        let mut io = MemoryIo::from_slice(&all);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(
            av_dict_get(md.as_ref(), "date", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("2020-03-21 12:34")
        );
        // TYER/TDAT/TIME are removed by merge_date.
        assert!(av_dict_get(md.as_ref(), "TYER", None, AV_DICT_MATCH_CASE).is_none());
    }

    #[test]
    fn chap_creates_extra_meta() {
        let mut body = Vec::new();
        body.extend_from_slice(b"ch1\0");
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&1000u32.to_be_bytes());
        body.extend_from_slice(&[0u8; 8]);
        // nested TIT2 frame (v2.4 syncsafe size)
        body.extend_from_slice(b"TIT2");
        let payload = b"\x03Chapter\0";
        body.extend_from_slice(&syncsafe(payload.len() as u32));
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(payload);
        let tag = tag_v4(b"CHAP", &body);
        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        let extra = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        assert_eq!(extra.len(), 1);
        assert_eq!(extra[0].tag, "CHAP");
        let Id3v2ExtraMetaData::Chap(c) = &extra[0].data else {
            panic!()
        };
        assert_eq!(c.element_id, "ch1");
        assert_eq!(c.start, 0);
        assert_eq!(c.end, 1000);
        assert_eq!(c.meta, vec![("title".to_string(), "Chapter".to_string())]);
    }

    #[test]
    fn encrypted_and_compressed_frames_are_skipped() {
        // TIT2 with the ENCRYPTION flag, followed by a valid TPE1.
        let mut all = Vec::new();
        let enc_payload = b"\x03secret";
        all.extend_from_slice(b"TIT2");
        all.extend_from_slice(&syncsafe(enc_payload.len() as u32));
        all.extend_from_slice(&(ID3V2_FLAG_ENCRYPTION as u16).to_be_bytes());
        all.extend_from_slice(enc_payload);
        let tpe1 = tag_v4(b"TPE1", b"\x03art\0");
        all.extend_from_slice(&tpe1[10..]); // body only
        let mut tag = b"ID3\x04\x00\x00".to_vec();
        tag.extend_from_slice(&syncsafe(all.len() as u32));
        tag.extend_from_slice(&all);

        let mut io = MemoryIo::from_slice(&tag);
        let mut md: Option<AVDictionary> = None;
        id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, &mut md, 0);
        // The encrypted TIT2 is skipped, the TPE1 survives.
        assert!(av_dict_get(md.as_ref(), "title", None, 0).is_none());
        assert_eq!(
            av_dict_get(md.as_ref(), "artist", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("art")
        );
    }
}
