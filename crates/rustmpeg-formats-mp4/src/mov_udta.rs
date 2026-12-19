//! `libavformat/mov.c` metadata reading (FFmpeg release/9.1):
//! `mov_read_udta_string()`, `mov_read_keys()`, `mov_read_ilst()`,
//! `mov_read_meta()` and their helpers (`mov_read_mac_string()`,
//! `mov_metadata_*()`).
//!
//! The demuxer's box walker ([`parse_udta`]) mirrors `mov_read_default()` for
//! the `udta`/`meta`/`ilst`/`keys`/`hdlr` subtree: every child of `udta` or
//! `ilst` without a dedicated parser is a metadata tag handled by
//! [`mov_read_udta_string`], `meta` is scanned for its first `hdlr` exactly
//! like upstream, `ilst` switches the iTunes metadata mode on, and `keys`
//! populates the integer-indexed key table used by iTunes-style `ilst`
//! entries.
//!
//! Both the global (`AVFormatContext.metadata`) and per-track
//! (`AVStream.metadata`) dictionaries are filled; the `mov_metadata_int8*`,
//! `mov_metadata_gnre` and `mov_metadata_track_or_disc_number` helpers write
//! to the global dictionary even for track tags, reproducing an upstream
//! quirk.
//!
//! # Documented limits
//!
//! * `covr` cover art (`mov_read_covr`) is not stored (the demuxer has no
//!   attached-picture handling); the atom is skipped like an unknown tag.
//! * `loci`/`HMMT` (`mov_metadata_loci`/`mov_metadata_hmmt`) and the `----`
//!   custom atom (`mov_read_custom`, iTunSMPB padding) are not parsed.
//! * `XMP_` is only exported with `-export_xmp`, an option the demuxer does
//!   not expose.
//! * Values are decoded as UTF-8 with lossy replacement (the C code passes
//!   the bytes through unchecked).
//!
//! It also carries the two `mov.c` helpers added in wave 212:
//! [`mov_metadata_creation_time`] (`mvhd`/`mdhd` creation time with the
//! pre-1970 heuristic and `ff_dict_set_timestamp` formatting) and
//! [`mov_read_chpl`] (Nero chapter atom, including the
//! [`avpriv_new_chapter`] id-replacement semantics from `demux_utils.c`).

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_util::opt::{
    av_dict_get, av_dict_set, av_dict_set_int, AVDictionary, AV_DICT_APPEND, AV_DICT_DONT_OVERWRITE,
};
use rustmpeg_util::{AVRational, AV_NOPTS_VALUE};

use crate::isom::ff_mov_lang_to_iso639;

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

/// `MKTAG()` of four file bytes (the u32 value `avio_rl32` would return).
#[must_use]
pub fn mktag(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

/// `av_fourcc_make_string()` (libavutil/utils.c): printable ASCII kept,
/// everything else rendered as `[%d]` (decimal).
#[must_use]
pub fn av_fourcc_make_string(fourcc: u32) -> String {
    let mut out = String::new();
    let mut v = fourcc;
    for _ in 0..4 {
        let c = (v & 0xff) as u8;
        let print_chr = c.is_ascii_alphanumeric() || (c != 0 && b". -_".contains(&c));
        if print_chr {
            out.push(c as char);
        } else {
            out.push_str(&format!("[{c}]"));
        }
        v >>= 8;
    }
    out
}

/// The MacRoman -> Unicode table from `mov_read_mac_string()`.
const MAC_TO_UNICODE: [u32; 128] = [
    0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1, 0x00E0, 0x00E2, 0x00E4, 0x00E3,
    0x00E5, 0x00E7, 0x00E9, 0x00E8, 0x00EA, 0x00EB, 0x00ED, 0x00EC, 0x00EE, 0x00EF, 0x00F1, 0x00F3,
    0x00F2, 0x00F4, 0x00F6, 0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC, 0x2020, 0x00B0, 0x00A2, 0x00A3,
    0x00A7, 0x2022, 0x00B6, 0x00DF, 0x00AE, 0x00A9, 0x2122, 0x00B4, 0x00A8, 0x2260, 0x00C6, 0x00D8,
    0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x00B5, 0x2202, 0x2211, 0x220F, 0x03C0, 0x222B, 0x00AA,
    0x00BA, 0x03A9, 0x00E6, 0x00F8, 0x00BF, 0x00A1, 0x00AC, 0x221A, 0x0192, 0x2248, 0x2206, 0x00AB,
    0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3, 0x00D5, 0x0152, 0x0153, 0x2013, 0x2014, 0x201C, 0x201D,
    0x2018, 0x2019, 0x00F7, 0x25CA, 0x00FF, 0x0178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02,
    0x2021, 0x00B7, 0x201A, 0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1, 0x00CB, 0x00C8, 0x00CD, 0x00CE,
    0x00CF, 0x00CC, 0x00D3, 0x00D4, 0xF8FF, 0x00D2, 0x00DA, 0x00DB, 0x00D9, 0x0131, 0x02C6, 0x02DC,
    0x00AF, 0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD, 0x02DB, 0x02C7,
];

/// `ff_id3v1_genre_str` (libavformat/id3v1.c); `ID3v1_GENRE_MAX` is 191.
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
    "Alternative Rock",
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
    "Hardcore",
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

/// State of `MOVContext` used by the metadata parsers.
#[derive(Debug, Default, Clone)]
pub struct UdtaState {
    /// `itunes_metadata` (set while walking an `ilst`).
    pub itunes_metadata: bool,
    /// `found_hdlr_mdta` (a global `meta/hdlr` with subtype `mdta`).
    pub found_hdlr_mdta: bool,
    /// `meta_keys` (index 0 is always `NULL`).
    pub meta_keys: Vec<Option<String>>,
    /// `meta_keys_count`.
    pub meta_keys_count: usize,
    /// `FormatContextInternal.chapter_ids_monotonic` (demux_utils.c), kept
    /// here because chapters are created while walking `udta`.
    pub chapter_ids_monotonic: bool,
}

/// Bounded big-endian reader over one atom payload. Reads past the end
/// return 0 without advancing, like `AVIOContext` at EOF.
struct Cur<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(d: &'a [u8], p: usize) -> Self {
        Self { d, p }
    }
    fn r8(&mut self) -> u8 {
        match self.d.get(self.p) {
            Some(&v) => {
                self.p += 1;
                v
            }
            None => 0,
        }
    }
    fn rb16(&mut self) -> u16 {
        u16::from_be_bytes([self.r8(), self.r8()])
    }
    fn rb24(&mut self) -> u32 {
        ((self.r8() as u32) << 16) | ((self.r8() as u32) << 8) | self.r8() as u32
    }
    fn rb32(&mut self) -> u32 {
        u32::from_be_bytes([self.r8(), self.r8(), self.r8(), self.r8()])
    }
    fn rb64(&mut self) -> u64 {
        u64::from_be_bytes([
            self.r8(),
            self.r8(),
            self.r8(),
            self.r8(),
            self.r8(),
            self.r8(),
            self.r8(),
            self.r8(),
        ])
    }
    fn rl32(&mut self) -> u32 {
        u32::from_le_bytes([self.r8(), self.r8(), self.r8(), self.r8()])
    }
    fn remaining(&self) -> usize {
        self.d.len().saturating_sub(self.p)
    }
}

/// `PUT_UTF8()`: append one code point, never writing past `end`.
fn put_utf8(out: &mut Vec<u8>, val: u32, end: usize) {
    let mut put = |b: u8| {
        if out.len() < end {
            out.push(b);
        }
    };
    if val < 0x80 {
        put(val as u8);
    } else if val < 0x800 {
        put(0xC0 | (val >> 6) as u8);
        put(0x80 | (val & 0x3F) as u8);
    } else if val < 0x10000 {
        put(0xE0 | (val >> 12) as u8);
        put(0x80 | ((val >> 6) & 0x3F) as u8);
        put(0x80 | (val & 0x3F) as u8);
    } else {
        put(0xF0 | (val >> 18) as u8);
        put(0x80 | ((val >> 12) & 0x3F) as u8);
        put(0x80 | ((val >> 6) & 0x3F) as u8);
        put(0x80 | (val & 0x3F) as u8);
    }
}

/// `mov_read_mac_string()`: MacRoman bytes -> UTF-8, truncated to
/// `dstlen - 1` bytes.
fn mov_read_mac_string(cur: &mut Cur, len: usize, dstlen: usize) -> String {
    let end = dstlen.saturating_sub(1);
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..len {
        let c = cur.r8();
        if out.len() >= end {
            continue;
        }
        if c < 0x80 {
            out.push(c);
        } else {
            put_utf8(&mut out, MAC_TO_UNICODE[(c - 0x80) as usize], end);
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn mov_metadata_track_or_disc_number(
    cur: &mut Cur,
    len: u64,
    key: &str,
    global: &mut Option<AVDictionary>,
) {
    cur.rb16(); // unknown
    let current = cur.rb16() as i16;
    let mut total = 0i16;
    if len >= 6 {
        total = cur.rb16() as i16;
    }
    let buf = if total == 0 {
        format!("{current}")
    } else {
        format!("{current}/{total}")
    };
    av_dict_set(global, Some(key), Some(&buf), 0);
}

fn mov_metadata_int8_bypass_padding(cur: &mut Cur, key: &str, global: &mut Option<AVDictionary>) {
    cur.r8();
    cur.r8();
    cur.r8();
    let v = cur.r8();
    av_dict_set_int(global, Some(key), i64::from(v), 0);
}

fn mov_metadata_int8_no_padding(cur: &mut Cur, key: &str, global: &mut Option<AVDictionary>) {
    let v = cur.r8();
    av_dict_set_int(global, Some(key), i64::from(v), 0);
}

fn mov_metadata_gnre(cur: &mut Cur, key: &str, global: &mut Option<AVDictionary>) {
    cur.r8(); // unknown
    let genre = cur.r8();
    if !(1..=192).contains(&genre) {
        return;
    }
    av_dict_set(
        global,
        Some(key),
        Some(ID3V1_GENRE_STR[(genre - 1) as usize]),
        0,
    );
}

/// `ff_dict_set_timestamp()` (libavformat/utils.c): UTC
/// `%Y-%m-%dT%H:%M:%S.%06dZ`.
fn ff_dict_set_timestamp(metadata: &mut Option<AVDictionary>, key: &str, timestamp: i64) {
    let microsecs = (timestamp % 1_000_000) as i32;
    let seconds = timestamp / 1_000_000 - i64::from(microsecs < 0);
    let buf = format_iso8601(seconds, microsecs + i32::from(microsecs < 0) * 1_000_000);
    av_dict_set(metadata, Some(key), Some(&buf), 0);
}

/// `gmtime_r()` + `strftime("%Y-%m-%dT%H:%M:%S")` for a Unix second count
/// (proleptic Gregorian calendar, days computed by the civil-from-days
/// algorithm so years outside `time_t`'s common range also work).
fn format_iso8601(seconds: i64, microsecs: i32) -> String {
    let days = seconds.div_euclid(86_400);
    let rem = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{microsecs:06}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60,
    )
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 -> (y, m, d).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (y + i64::from(m <= 2), m as u32, d as u32)
}

/// `mov_metadata_creation_time()` (mov.c 9.1): parse the 32/64-bit creation
/// time of an `mvhd`/`mdhd` box at `pos` and store it as `creation_time`.
/// Seconds are 1904-based (QuickTime epoch); version 0 values that look like
/// Unix timestamps are shifted by the 1904/1970 offset first.
pub fn mov_metadata_creation_time(
    metadata: &mut Option<AVDictionary>,
    data: &[u8],
    pos: usize,
    version: u8,
) {
    let mut cur = Cur::new(data, pos);
    let mut time: i64;
    if version == 1 {
        time = cur.rb64() as i64;
        cur.rb64(); // modification time
        if time < 0 {
            return;
        }
    } else {
        time = i64::from(cur.rb32());
        cur.rb32(); // modification time
        if time > 0 && time < 2_082_844_800 {
            // Detected creation time before 1970, parsing as unix timestamp.
            time += 2_082_844_800;
        }
    }
    if time != 0 {
        time -= 2_082_844_800; // seconds between 1904-01-01 and Epoch
        if time.wrapping_mul(1_000_000) / 1_000_000 != time {
            return;
        }
        ff_dict_set_timestamp(metadata, "creation_time", time * 1_000_000);
    }
}

/// `avpriv_new_chapter()` (libavformat/demux_utils.c): append a chapter, or
/// replace the existing one with the same id (the replacement keeps its slot
/// in the array, as upstream).
pub fn avpriv_new_chapter(
    chapters: &mut Vec<AVChapter>,
    chapter_ids_monotonic: &mut bool,
    id: i64,
    time_base: AVRational,
    start: i64,
    end: i64,
    title: Option<&str>,
) {
    if end != AV_NOPTS_VALUE && start > end {
        return;
    }

    let mut chapter: Option<usize> = None;
    if chapters.is_empty() {
        *chapter_ids_monotonic = true;
    } else if !*chapter_ids_monotonic || chapters[chapters.len() - 1].id >= id {
        for (i, ch) in chapters.iter().enumerate() {
            if ch.id == id {
                chapter = Some(i);
            }
        }
        if chapter.is_none() {
            *chapter_ids_monotonic = false;
        }
    }

    let idx = match chapter {
        Some(i) => {
            // av_dict_free(&chapter->metadata)
            chapters[i].metadata.clear();
            i
        }
        None => {
            chapters.push(AVChapter::default());
            chapters.len() - 1
        }
    };
    let ch = &mut chapters[idx];
    set_title(&mut ch.metadata, title);
    ch.id = id;
    ch.time_base = time_base;
    ch.start = start;
    ch.end = end;
}

/// `av_dict_set(&chapter->metadata, "title", title, 0)` over the crate's
/// `Vec<(String, String)>` metadata representation: an existing entry keeps
/// its slot and only its value changes; `None` deletes it.
fn set_title(metadata: &mut Vec<(String, String)>, title: Option<&str>) {
    let pos = metadata.iter().position(|(k, _)| k == "title");
    match (pos, title) {
        (Some(i), Some(t)) => metadata[i].1 = t.to_string(),
        (Some(i), None) => {
            metadata.remove(i);
        }
        (None, Some(t)) => metadata.push(("title".to_string(), t.to_string())),
        (None, None) => {}
    }
}

/// `mov_read_chpl()`: Nero chapter atom. `payload` is the box body
/// (version/flags included).
pub fn mov_read_chpl(state: &mut UdtaState, chapters: &mut Vec<AVChapter>, payload: &[u8]) {
    // c->ignore_chapters is not modelled (no demuxer option).
    if payload.len() < 5 {
        return;
    }
    let mut atom_size = payload.len() as i64 - 5;
    let mut cur = Cur::new(payload, 0);
    let version = cur.r8();
    cur.rb24();
    if version != 0 {
        cur.rb32(); // ???
    }
    let nb_chapters = cur.r8();
    for i in 0..nb_chapters {
        if atom_size < 9 {
            return;
        }
        let start = cur.rb64() as i64;
        let str_len = i64::from(cur.r8());
        atom_size -= 9 + str_len;
        if atom_size < 0 {
            return;
        }
        let n = str_len as usize;
        if cur.remaining() < n {
            return; // ffio_read_size() failed
        }
        let title = String::from_utf8_lossy(&payload[cur.p..cur.p + n]).into_owned();
        cur.p += n;
        avpriv_new_chapter(
            chapters,
            &mut state.chapter_ids_monotonic,
            i64::from(i),
            AVRational::new(1, 10_000_000),
            start,
            AV_NOPTS_VALUE,
            Some(&title),
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Parse {
    None,
    Int8NoPadding,
    Int8BypassPadding,
    TrackOrDisc,
    Gnre,
}

/// The `switch (atom.type)` key table of `mov_read_udta_string()`:
/// `(key, parse, raw)`.
fn udta_key(atom_type: [u8; 4]) -> Option<(&'static str, Parse, bool)> {
    use Parse::*;
    let (key, parse, raw) = match atom_type {
        [b'@', b'P', b'R', b'M'] => ("premiere_version", None, true),
        [b'@', b'P', b'R', b'Q'] => ("quicktime_version", None, true),
        // XMP_ is only exported when c->export_xmp is set (no such option).
        [b'X', b'M', b'P', b'_'] => return Option::None,
        [b'a', b'A', b'R', b'T'] => ("album_artist", None, false),
        [b'a', b'k', b'I', b'D'] => ("account_type", Int8NoPadding, false),
        [b'a', b'p', b'I', b'D'] => ("account_id", None, false),
        [b'c', b'a', b't', b'g'] => ("category", None, false),
        [b'c', b'p', b'i', b'l'] => ("compilation", Int8NoPadding, false),
        [b'c', b'p', b'r', b't'] => ("copyright", None, false),
        [b'd', b'e', b's', b'c'] => ("description", None, false),
        [b'd', b'i', b's', b'k'] => ("disc", TrackOrDisc, false),
        [b'e', b'g', b'i', b'd'] => ("episode_uid", Int8NoPadding, false),
        [b'F', b'I', b'R', b'M'] => ("firmware", None, true),
        [b'g', b'n', b'r', b'e'] => ("genre", Gnre, false),
        [b'h', b'd', b'v', b'd'] => ("hd_video", Int8NoPadding, false),
        // HMMT -> mov_metadata_hmmt (not parsed).
        [b'H', b'M', b'M', b'T'] => return Option::None,
        [b'k', b'e', b'y', b'w'] => ("keywords", None, false),
        [b'l', b'd', b'e', b's'] => ("synopsis", None, false),
        // loci -> mov_metadata_loci (not parsed).
        [b'l', b'o', b'c', b'i'] => return Option::None,
        [b'm', b'a', b'n', b'u'] => ("make", None, false),
        [b'm', b'o', b'd', b'l'] => ("model", None, false),
        [b'n', b'a', b'm', b'e'] => ("name", None, false),
        [b'p', b'c', b's', b't'] => ("podcast", Int8NoPadding, false),
        [b'p', b'g', b'a', b'p'] => ("gapless_playback", Int8NoPadding, false),
        [b'p', b'u', b'r', b'd'] => ("purchase_date", None, false),
        [b'r', b't', b'n', b'g'] => ("rating", Int8NoPadding, false),
        [b's', b'o', b'a', b'a'] => ("sort_album_artist", None, false),
        [b's', b'o', b'a', b'l'] => ("sort_album", None, false),
        [b's', b'o', b'a', b'r'] => ("sort_artist", None, false),
        [b's', b'o', b'c', b'o'] => ("sort_composer", None, false),
        [b's', b'o', b'n', b'm'] => ("sort_name", None, false),
        [b's', b'o', b's', b'n'] => ("sort_show", None, false),
        [b's', b't', b'i', b'k'] => ("media_type", Int8NoPadding, false),
        [b't', b'r', b'k', b'n'] => ("track", TrackOrDisc, false),
        [b't', b'v', b'e', b'n'] => ("episode_id", None, false),
        [b't', b'v', b'e', b's'] => ("episode_sort", Int8BypassPadding, false),
        [b't', b'v', b'n', b'n'] => ("network", None, false),
        [b't', b'v', b's', b'h'] => ("show", None, false),
        [b't', b'v', b's', b'n'] => ("season_number", Int8BypassPadding, false),
        [0xa9, b'A', b'R', b'T'] => ("artist", None, false),
        [0xa9, b'P', b'R', b'D'] => ("producer", None, false),
        [0xa9, b'a', b'l', b'b'] => ("album", None, false),
        [0xa9, b'a', b'u', b't'] => ("artist", None, false),
        [0xa9, b'c', b'h', b'p'] => ("chapter", None, false),
        [0xa9, b'c', b'm', b't'] => ("comment", None, false),
        [0xa9, b'c', b'o', b'm'] => ("composer", None, false),
        [0xa9, b'c', b'p', b'y'] => ("copyright", None, false),
        [0xa9, b'd', b'a', b'y'] => ("date", None, false),
        [0xa9, b'd', b'i', b'r'] => ("director", None, false),
        [0xa9, b'd', b'i', b's'] => ("disclaimer", None, false),
        [0xa9, b'e', b'd', b'1'] => ("edit_date", None, false),
        [0xa9, b'e', b'n', b'c'] => ("encoder", None, false),
        [0xa9, b'f', b'm', b't'] => ("original_format", None, false),
        [0xa9, b'g', b'e', b'n'] => ("genre", None, false),
        [0xa9, b'g', b'r', b'p'] => ("grouping", None, false),
        [0xa9, b'h', b's', b't'] => ("host_computer", None, false),
        [0xa9, b'i', b'n', b'f'] => ("comment", None, false),
        [0xa9, b'l', b'y', b'r'] => ("lyrics", None, false),
        [0xa9, b'm', b'a', b'k'] => ("make", None, false),
        [0xa9, b'm', b'o', b'd'] => ("model", None, false),
        [0xa9, b'n', b'a', b'm'] => ("title", None, false),
        [0xa9, b'o', b'p', b'e'] => ("original_artist", None, false),
        [0xa9, b'p', b'r', b'd'] => ("producer", None, false),
        [0xa9, b'p', b'r', b'f'] => ("performers", None, false),
        [0xa9, b'r', b'e', b'q'] => ("playback_requirements", None, false),
        [0xa9, b's', b'r', b'c'] => ("original_source", None, false),
        [0xa9, b's', b't', b'3'] => ("subtitle", None, false),
        [0xa9, b's', b'w', b'r'] => ("encoder", None, false),
        [0xa9, b't', b'o', b'o'] => ("encoder", None, false),
        [0xa9, b't', b'r', b'k'] => ("track", None, false),
        [0xa9, b'u', b'r', b'l'] => ("URL", None, false),
        [0xa9, b'w', b'r', b'n'] => ("warning", None, false),
        [0xa9, b'w', b'r', b't'] => ("composer", None, false),
        [0xa9, b'x', b'y', b'z'] => ("location", None, false),
        _ => return Option::None,
    };
    Some((key, parse, raw))
}

/// `mov_read_udta_string()`: parse one metadata tag payload and set the
/// resulting dictionary entries.
///
/// `global` is `AVFormatContext.metadata`, `stream` the current track's
/// `AVStream.metadata` (used when `trak_index >= 0`).
pub fn mov_read_udta_string(
    state: &mut UdtaState,
    atom_type: [u8; 4],
    payload: &[u8],
    global: &mut Option<AVDictionary>,
    stream: &mut Option<AVDictionary>,
    trak_index: i32,
) {
    let (mut key, parse, mut raw): (Option<&str>, Parse, bool) = match udta_key(atom_type) {
        Some((k, p, r)) => (Some(k), p, r),
        None => (None, Parse::None, false),
    };
    let mut langcode: u16 = 0;
    let mut language = [0u8; 4];
    let mut cur = Cur::new(payload, 0);
    let mut atom_size = payload.len() as i64;

    // C: `retry:` label. Re-entered after a failed length probe and after
    // each data atom of a multi-valued iTunes tag.
    'retry: loop {
        let mut data_type: u32 = 0;
        let str_size: u64;
        if state.itunes_metadata && atom_size > 8 {
            let data_size = cur.rb32() as i32;
            let tag = cur.rl32();
            if tag == mktag(b"data") && i64::from(data_size) <= atom_size && data_size >= 16 {
                data_type = cur.rb32(); // type
                cur.rb32(); // unknown
                str_size = (i64::from(data_size) - 16) as u64;
                atom_size -= 16;

                if key.is_none() && state.found_hdlr_mdta && !state.meta_keys.is_empty() {
                    // The BE number has been read as LE.
                    let index = u32::from_be_bytes(atom_type);
                    if (index as usize) < state.meta_keys_count && index > 0 {
                        key = state.meta_keys[index as usize].as_deref();
                    }
                }
                if atom_type == *b"covr" || key == Some("com.apple.quicktime.artwork") {
                    // mov_read_covr is not ported (see module docs).
                    atom_size -= str_size as i64;
                    if atom_size > 8 {
                        continue 'retry;
                    }
                    return;
                }
            } else {
                return;
            }
        } else if atom_size > 4 && key.is_some() && !state.itunes_metadata && !raw {
            let probe = u64::from(cur.rb16()); // string length
            if probe > atom_size as u64 {
                raw = true;
                cur.p = cur.p.saturating_sub(2);
                continue 'retry;
            }
            str_size = probe;
            langcode = cur.rb16();
            ff_mov_lang_to_iso639(u32::from(langcode), &mut language);
            atom_size -= 4;
        } else {
            str_size = atom_size as u64;
        }

        let Some(key) = key else { return };
        if atom_size < 0 || str_size >= i32::MAX as u64 / 2 {
            return;
        }
        let metadata: &mut Option<AVDictionary> = if trak_index >= 0 { stream } else { global };

        if parse != Parse::None {
            match parse {
                Parse::Int8NoPadding => mov_metadata_int8_no_padding(&mut cur, key, global),
                Parse::Int8BypassPadding => {
                    mov_metadata_int8_bypass_padding(&mut cur, key, global);
                }
                Parse::TrackOrDisc => {
                    mov_metadata_track_or_disc_number(&mut cur, str_size, key, global);
                }
                Parse::Gnre => mov_metadata_gnre(&mut cur, key, global),
                Parse::None => {}
            }
            return;
        }

        let num = (21..=23).contains(&data_type);
        let str_size_alloc = if num {
            512usize
        } else if raw {
            str_size as usize
        } else {
            (str_size as usize).saturating_mul(2)
        } + 1;

        let value: String = if !raw
            && (data_type == 3 || (data_type == 0 && (langcode < 0x400 || langcode == 0x7fff)))
        {
            // MAC Encoded
            mov_read_mac_string(&mut cur, str_size as usize, str_size_alloc)
        } else if data_type == 21 {
            // BE signed integer, variable size
            let mut val: i32 = 0;
            match str_size {
                1 => val = cur.r8() as i8 as i32,
                2 => val = cur.rb16() as i16 as i32,
                3 => val = ((cur.rb24() << 8) as i32) >> 8,
                4 => val = cur.rb32() as i32,
                _ => {}
            }
            format!("{val}")
        } else if data_type == 22 {
            // BE unsigned integer, variable size
            let mut val: u32 = 0;
            match str_size {
                1 => val = u32::from(cur.r8()),
                2 => val = u32::from(cur.rb16()),
                3 => val = cur.rb24(),
                4 => val = cur.rb32(),
                _ => {}
            }
            format!("{val}")
        } else if data_type == 23 && str_size >= 4 {
            // BE float32
            format!("{:.6}", f32::from_bits(cur.rb32()))
        } else if data_type > 1 && data_type != 4 {
            return;
        } else {
            let n = (str_size as usize).min(cur.remaining());
            if n < str_size as usize {
                return; // ffio_read_size failed
            }
            let bytes = &payload[cur.p..cur.p + n];
            cur.p += n;
            String::from_utf8_lossy(bytes).into_owned()
        };

        if state.itunes_metadata && av_dict_get(metadata.as_ref(), key, None, 0).is_some() {
            av_dict_set(metadata, Some(key), Some(";"), AV_DICT_APPEND);
        }
        av_dict_set(
            metadata,
            Some(key),
            Some(&value),
            if state.itunes_metadata {
                AV_DICT_APPEND
            } else {
                0
            },
        );
        let lang = language.iter().position(|&b| b == 0).unwrap_or(4);
        let lang_str = std::str::from_utf8(&language[..lang]).unwrap_or("");
        if !lang_str.is_empty() && lang_str != "und" {
            let key2 = format!("{key}-{lang_str}");
            av_dict_set(metadata, Some(&key2), Some(&value), 0);
        }

        atom_size -= str_size as i64;
        if state.itunes_metadata && atom_size > 8 {
            continue; // goto retry
        }
        return;
    }
}

/// `mov_read_keys()`: fill `meta_keys` from a `keys` atom. Returns
/// `AVERROR_INVALIDDATA` on the upstream error paths.
pub fn mov_read_keys(state: &mut UdtaState, payload: &[u8]) -> Result<(), i32> {
    if payload.len() < 8 {
        return Ok(());
    }
    let mut cur = Cur::new(payload, 0);
    cur.rb32(); // skip
    let count = cur.rb32();
    let mut atom_size = payload.len() as i64 - 8;
    if i64::from(count) > atom_size / 8 || i64::from(count) >= i64::from(u32::MAX) / 8 {
        return Err(rustmpeg_util::AVERROR_INVALIDDATA);
    }
    state.meta_keys = vec![None; count as usize + 1];
    state.meta_keys_count = 1;
    for i in 1..=count as usize {
        let key_size = cur.rb32();
        let typ = cur.rl32();
        state.meta_keys[i] = None;
        state.meta_keys_count = i + 1;
        if key_size < 8 || i64::from(key_size) > atom_size {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        atom_size -= i64::from(key_size);
        let key_size = key_size - 8;
        if typ != mktag(b"mdta") {
            cur.p = (cur.p + key_size as usize).min(payload.len());
            continue;
        }
        if (key_size as usize) > cur.remaining() {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        let s = String::from_utf8_lossy(&payload[cur.p..cur.p + key_size as usize]).into_owned();
        cur.p += key_size as usize;
        state.meta_keys[i] = Some(s);
    }
    Ok(())
}

/// `mov_read_hdlr()` metadata side effects (`handler_name`, and the
/// `found_hdlr_mdta` flag for a global `meta/hdlr`).
pub fn mov_read_hdlr(
    data: &[u8],
    start: usize,
    end: usize,
    state: &mut UdtaState,
    stream: &mut Option<AVDictionary>,
    trak_index: i32,
    isom: bool,
) {
    let limit = end.min(data.len());
    let mut cur = Cur::new(&data[..limit], start);
    cur.r8(); // version
    cur.rb24(); // flags
    let _ctype = cur.rl32();
    let subtype = cur.rl32();

    if trak_index < 0 {
        // meta not inside a trak
        if subtype == mktag(b"mdta") {
            state.found_hdlr_mdta = true;
        }
        return;
    }

    let title_size = end.saturating_sub(start) as i64 - 24;
    if title_size <= 0 {
        return;
    }
    let title_start = start + 24;
    if title_start + title_size as usize > limit {
        return;
    }
    let title = &data[title_start..title_start + title_size as usize];
    if title[0] == 0 {
        return;
    }
    // `off = (!c->isom && title_str[0] == title_size - 1)` where
    // title_str[0] is a (signed) char.
    let off = usize::from(!isom && i64::from(title[0] as i8) == title_size - 1);
    let rest = &title[off..];
    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    let name = String::from_utf8_lossy(&rest[..nul]).into_owned();
    av_dict_set(
        stream,
        Some("handler_name"),
        Some(&name),
        AV_DICT_DONT_OVERWRITE,
    );
}

/// A walker over the `udta`/`meta`/`ilst` subtree, mirroring
/// `mov_read_default()` (see module docs).
struct Walker<'a> {
    data: &'a [u8],
    state: &'a mut UdtaState,
    global: &'a mut Option<AVDictionary>,
    stream: &'a mut Option<AVDictionary>,
    chapters: &'a mut Vec<AVChapter>,
    trak_index: i32,
    isom: bool,
}

impl Walker<'_> {
    fn walk(&mut self, start: usize, end: usize, parent: [u8; 4]) -> Result<(), i32> {
        let mut p = start;
        while p + 8 <= end && p + 8 <= self.data.len() {
            let size = be32(self.data, p) as usize;
            if size < 8 {
                break;
            }
            let typ: [u8; 4] = self.data[p + 4..p + 8].try_into().unwrap();
            let box_end = (p + size).min(end).min(self.data.len());
            let body = p + 8;
            let is_udta_child = parent == *b"udta";
            let is_ilst_child = parent == *b"ilst";
            let mut handled = false;

            if typ == *b"udta" {
                self.walk(body, box_end, *b"udta")?;
                handled = true;
            } else if typ == *b"meta" {
                self.parse_meta(body, box_end)?;
                handled = true;
            } else if typ == *b"ilst" {
                let old = self.state.itunes_metadata;
                self.state.itunes_metadata = true;
                self.walk(body, box_end, *b"ilst")?;
                self.state.itunes_metadata = old;
                handled = true;
            } else if typ == *b"hdlr" {
                mov_read_hdlr(
                    self.data,
                    body,
                    box_end,
                    self.state,
                    self.stream,
                    self.trak_index,
                    self.isom,
                );
                handled = true;
            } else if typ == *b"keys"
                && parent == *b"meta"
                && self.state.found_hdlr_mdta
                && self.state.meta_keys_count == 0
            {
                mov_read_keys(self.state, &self.data[body..box_end])?;
                handled = true;
            } else if typ == *b"chpl" {
                mov_read_chpl(self.state, self.chapters, &self.data[body..box_end]);
                handled = true;
            }

            if !handled && (is_udta_child || is_ilst_child) {
                mov_read_udta_string(
                    self.state,
                    typ,
                    &self.data[body..box_end],
                    self.global,
                    self.stream,
                    self.trak_index,
                );
            }
            p = box_end;
        }
        Ok(())
    }

    /// `mov_read_meta()`: scan for the first `hdlr` fourcc and parse the
    /// remaining boxes from the size field preceding it.
    fn parse_meta(&mut self, start: usize, end: usize) -> Result<(), i32> {
        let mut p = start;
        while end.saturating_sub(p) > 8 {
            if p + 4 > end {
                break;
            }
            let tag = &self.data[p..p + 4];
            p += 4;
            if tag == b"hdlr" {
                return self.walk(p - 8, end, *b"meta");
            }
        }
        Ok(())
    }
}

/// Parse an `udta` subtree.
///
/// `stream` is the metadata dictionary of the track being parsed when
/// called from a `trak`; `trak_index < 0` means global metadata.
/// `chapters` receives `chpl` chapter entries.
#[allow(clippy::too_many_arguments)]
pub fn parse_udta(
    data: &[u8],
    start: usize,
    end: usize,
    state: &mut UdtaState,
    global: &mut Option<AVDictionary>,
    stream: &mut Option<AVDictionary>,
    chapters: &mut Vec<AVChapter>,
    trak_index: i32,
    isom: bool,
) -> Result<(), i32> {
    let mut w = Walker {
        data,
        state,
        global,
        stream,
        chapters,
        trak_index,
        isom,
    };
    w.walk(start, end, *b"udta")
}

/// Parse a `meta` box payload (version/flags followed by boxes) at any level.
#[allow(clippy::too_many_arguments)]
pub fn parse_meta(
    data: &[u8],
    start: usize,
    end: usize,
    state: &mut UdtaState,
    global: &mut Option<AVDictionary>,
    stream: &mut Option<AVDictionary>,
    chapters: &mut Vec<AVChapter>,
    trak_index: i32,
    isom: bool,
) -> Result<(), i32> {
    let mut w = Walker {
        data,
        state,
        global,
        stream,
        chapters,
        trak_index,
        isom,
    };
    w.parse_meta(start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_formatting() {
        assert_eq!(av_fourcc_make_string(0), "[0][0][0][0]");
        assert_eq!(av_fourcc_make_string(u32::from_le_bytes(*b"avc1")), "avc1");
        assert_eq!(
            av_fourcc_make_string(u32::from_le_bytes([b'm', b'p', b'4', b'a'])),
            "mp4a"
        );
        assert_eq!(av_fourcc_make_string(0x0102_0304), "[4][3][2][1]");
    }

    #[test]
    fn mac_string_conversion() {
        // ASCII passes through, 0x80 is the first MacRoman entry (Ä).
        let mut cur = Cur::new(b"A\x80Z", 0);
        let s = mov_read_mac_string(&mut cur, 3, 64);
        assert_eq!(s, "A\u{00C4}Z");
    }

    #[test]
    fn genre_table_bounds() {
        assert_eq!(ID3V1_GENRE_STR.len(), 192);
        assert_eq!(ID3V1_GENRE_STR[0], "Blues");
        assert_eq!(ID3V1_GENRE_STR[191], "Psybient");
        let mut g: Option<AVDictionary> = None;
        let mut cur = Cur::new(&[0, 9], 0); // genre 9 -> Jazz
        mov_metadata_gnre(&mut cur, "genre", &mut g);
        assert_eq!(
            g.as_ref()
                .unwrap()
                .get("genre", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("Jazz")
        );
    }

    #[test]
    fn track_number_formatting() {
        let mut g: Option<AVDictionary> = None;
        let mut cur = Cur::new(&[0, 0, 0, 3, 0, 7], 0);
        mov_metadata_track_or_disc_number(&mut cur, 6, "track", &mut g);
        assert_eq!(
            g.as_ref()
                .unwrap()
                .get("track", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("3/7")
        );
    }

    #[test]
    fn keys_parse() {
        let mut state = UdtaState::default();
        let mut payload = vec![0u8; 4]; // version/flags
        payload.extend_from_slice(&2u32.to_be_bytes());
        for k in [&b"title"[..], &b"artist"[..]] {
            payload.extend_from_slice(&((8 + k.len()) as u32).to_be_bytes());
            payload.extend_from_slice(b"mdta");
            payload.extend_from_slice(k);
        }
        mov_read_keys(&mut state, &payload).unwrap();
        assert_eq!(state.meta_keys_count, 3);
        assert_eq!(state.meta_keys[1].as_deref(), Some("title"));
        assert_eq!(state.meta_keys[2].as_deref(), Some("artist"));
    }

    #[test]
    fn track_udta_targets_stream_metadata() {
        // udta { ©nam (2-byte length, 2-byte lang, "Hi") }
        let mut tag = vec![0u8, 2, 0, 0];
        tag.extend_from_slice(b"Hi");
        let mut data = Vec::new();
        data.extend_from_slice(&((8 + tag.len()) as u32).to_be_bytes());
        data.extend_from_slice(&[0xa9, b'n', b'a', b'm']);
        data.extend_from_slice(&tag);

        let mut state = UdtaState::default();
        let mut global = None;
        let mut stream = None;
        let mut chapters = Vec::new();
        parse_udta(
            &data,
            0,
            data.len(),
            &mut state,
            &mut global,
            &mut stream,
            &mut chapters,
            0, // inside a trak
            true,
        )
        .unwrap();
        assert!(global.is_none());
        let stream = stream.unwrap();
        assert_eq!(
            stream.get("title", None, 0).unwrap().value.as_deref(),
            Some("Hi")
        );
    }

    /// One `data` atom: type, flags, value.
    fn data_atom(data_type: u32, value: &[u8]) -> Vec<u8> {
        let size = 16 + value.len();
        let mut out = Vec::new();
        out.extend_from_slice(&(size as u32).to_be_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_type.to_be_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(value);
        out
    }

    fn keyed_state() -> UdtaState {
        UdtaState {
            itunes_metadata: true,
            found_hdlr_mdta: true,
            meta_keys: vec![None, Some("artist".to_string())],
            meta_keys_count: 2,
            ..Default::default()
        }
    }

    #[test]
    fn itunes_multi_value_appends() {
        let mut state = keyed_state();
        let mut payload = data_atom(1, b"A");
        payload.extend_from_slice(&data_atom(1, b"B"));
        let mut global = None;
        let mut stream = None;
        mov_read_udta_string(
            &mut state,
            [0, 0, 0, 1],
            &payload,
            &mut global,
            &mut stream,
            -1,
        );
        assert_eq!(
            global
                .unwrap()
                .get("artist", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("A;B")
        );
    }

    #[test]
    fn itunes_numeric_data_types() {
        // data_type 22 (BE unsigned int) and 23 (BE float32).
        let mut state = keyed_state();
        let mut global = None;
        let mut stream = None;
        mov_read_udta_string(
            &mut state,
            [0, 0, 0, 1],
            &data_atom(22, &[0, 0, 1, 2]),
            &mut global,
            &mut stream,
            -1,
        );
        assert_eq!(
            global
                .as_ref()
                .unwrap()
                .get("artist", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("258")
        );
        global = None;
        mov_read_udta_string(
            &mut state,
            [0, 0, 0, 1],
            &data_atom(23, &1.5f32.to_bits().to_be_bytes()),
            &mut global,
            &mut stream,
            -1,
        );
        assert_eq!(
            global
                .unwrap()
                .get("artist", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("1.500000")
        );
    }

    #[test]
    fn raw_fallback_when_length_exceeds_atom() {
        // 2-byte length 0x1000 > atom size 4 -> retry as raw bytes.
        let mut state = UdtaState::default();
        let mut global = None;
        let mut stream = None;
        mov_read_udta_string(
            &mut state,
            [0xa9, b'c', b'm', b't'],
            &[0x10, 0x00, b'h', b'i'],
            &mut global,
            &mut stream,
            -1,
        );
        assert_eq!(
            global
                .unwrap()
                .get("comment", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("\u{10}\u{0}hi")
        );
    }

    /// Build a `chpl` payload: version, optional reserved word, chapters.
    fn chpl_payload(version: u8, chapters: &[(u64, &[u8])]) -> Vec<u8> {
        let mut out = vec![version, 0, 0, 0];
        if version != 0 {
            out.extend_from_slice(&[0; 4]);
        }
        out.push(chapters.len() as u8);
        for &(start, title) in chapters {
            out.extend_from_slice(&start.to_be_bytes());
            out.push(title.len() as u8);
            out.extend_from_slice(title);
        }
        out
    }

    #[test]
    fn chpl_creates_chapters() {
        let mut state = UdtaState::default();
        let mut chapters = Vec::new();
        let payload = chpl_payload(1, &[(0, b"Intro"), (15_000_000, b"Second")]);
        mov_read_chpl(&mut state, &mut chapters, &payload);
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].id, 0);
        assert_eq!(chapters[0].time_base, AVRational::new(1, 10_000_000));
        assert_eq!(chapters[0].start, 0);
        assert_eq!(chapters[0].end, AV_NOPTS_VALUE);
        assert_eq!(chapters[0].metadata[0].1, "Intro");
        assert_eq!(chapters[1].id, 1);
        assert_eq!(chapters[1].start, 15_000_000);
        assert_eq!(chapters[1].metadata[0].1, "Second");
    }

    #[test]
    fn chpl_duplicate_ids_replace() {
        let mut state = UdtaState::default();
        let mut chapters = Vec::new();
        mov_read_chpl(&mut state, &mut chapters, &chpl_payload(0, &[(0, b"A")]));
        assert!(state.chapter_ids_monotonic);
        // A second chpl with id 0 replaces the first in place.
        mov_read_chpl(&mut state, &mut chapters, &chpl_payload(0, &[(7, b"B")]));
        assert_eq!(chapters.len(), 1);
        assert_eq!(chapters[0].start, 7);
        assert_eq!(chapters[0].metadata[0].1, "B");
        // A higher id is appended while the ids stay monotonic.
        avpriv_new_chapter(
            &mut chapters,
            &mut state.chapter_ids_monotonic,
            2,
            AVRational::new(1, 10_000_000),
            9,
            AV_NOPTS_VALUE,
            Some("C"),
        );
        assert_eq!(chapters.len(), 2);
        assert!(state.chapter_ids_monotonic);
        // A lower id that is missing flips the flag and appends.
        avpriv_new_chapter(
            &mut chapters,
            &mut state.chapter_ids_monotonic,
            1,
            AVRational::new(1, 10_000_000),
            11,
            AV_NOPTS_VALUE,
            Some("D"),
        );
        assert_eq!(chapters.len(), 3);
        assert!(!state.chapter_ids_monotonic);
        assert_eq!(chapters[2].id, 1);
    }

    #[test]
    fn chpl_truncated_is_ignored() {
        let mut state = UdtaState::default();
        let mut chapters = Vec::new();
        // Two chapters declared, the second entry is cut before its start.
        let mut payload = chpl_payload(0, &[(0, b"x")]);
        payload[4] = 2; // nb_chapters
        payload.extend_from_slice(&[0; 8]);
        mov_read_chpl(&mut state, &mut chapters, &payload);
        assert_eq!(chapters.len(), 1);

        // version != 0: atom.size does not account for the extra 4 header
        // bytes, so the size check can pass while ffio_read_size() fails.
        let mut v1 = vec![1, 0, 0, 0, 0, 0, 0, 0, 1];
        v1.extend_from_slice(&0u64.to_be_bytes());
        v1.push(5); // title length
        v1.extend_from_slice(b"ab");
        let mut chapters2 = Vec::new();
        mov_read_chpl(&mut state, &mut chapters2, &v1);
        assert!(chapters2.is_empty());

        // Shorter than version+flags+count.
        mov_read_chpl(&mut state, &mut chapters, &[0, 0]);
        assert_eq!(chapters.len(), 1);
    }

    #[test]
    fn creation_time_formats_and_heuristics() {
        let mut md: Option<AVDictionary> = None;
        // 2021-03-04T05:06:07Z = 1614834367 Unix seconds; + 2082844800 for
        // the 1904-based QuickTime epoch.
        let qt = 1_614_834_367u64 + 2_082_844_800;
        let mut boxv = Vec::new();
        boxv.extend_from_slice(&(qt as u32).to_be_bytes());
        boxv.extend_from_slice(&0u32.to_be_bytes()); // modification time
        mov_metadata_creation_time(&mut md, &boxv, 0, 0);
        assert_eq!(
            md.as_ref()
                .unwrap()
                .get("creation_time", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("2021-03-04T05:06:07.000000Z")
        );

        // Pre-1970 heuristic: a small value is assumed to be a Unix timestamp.
        let mut unixish = Vec::new();
        unixish.extend_from_slice(&1_000_000u32.to_be_bytes());
        unixish.extend_from_slice(&0u32.to_be_bytes());
        let mut md2: Option<AVDictionary> = None;
        mov_metadata_creation_time(&mut md2, &unixish, 0, 0);
        assert_eq!(
            md2.as_ref()
                .unwrap()
                .get("creation_time", None, 0)
                .unwrap()
                .value
                .as_deref(),
            Some("1970-01-12T13:46:40.000000Z")
        );

        // Version 1: 64-bit seconds, negative rejected, modification skipped.
        let mut v1 = Vec::new();
        v1.extend_from_slice(&(2_082_844_800u64 + 86_400).to_be_bytes());
        v1.extend_from_slice(&0u64.to_be_bytes());
        v1.extend_from_slice(&[0; 16]);
        let mut md3: Option<AVDictionary> = None;
        mov_metadata_creation_time(&mut md3, &v1, 0, 1);
        assert_eq!(
            md3.unwrap().get("creation_time", None, 0).unwrap().value.as_deref(),
            Some("1970-01-02T00:00:00.000000Z")
        );
        let mut neg = (-1i64).to_be_bytes().to_vec();
        neg.extend_from_slice(&[0; 8]);
        let mut md4: Option<AVDictionary> = None;
        mov_metadata_creation_time(&mut md4, &neg, 0, 1);
        assert!(md4.is_none());

        // Zero time writes nothing.
        let mut zero = Vec::new();
        zero.extend_from_slice(&0u32.to_be_bytes());
        zero.extend_from_slice(&0u32.to_be_bytes());
        let mut md5: Option<AVDictionary> = None;
        mov_metadata_creation_time(&mut md5, &zero, 0, 0);
        assert!(md5.is_none());
    }
}
