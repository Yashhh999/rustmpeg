//! ID3v1 tag reader — port of `libavformat/id3v1.c` (release/9.1).
//!
//! `tta.c` calls `ff_id3v1_read()` at the very start of `tta_read_header()`,
//! before the TTA header is even validated.  The tag (if any) lives in the
//! last 128 bytes of the file; fields are `title/artist/album/date/comment`
//! (trailing spaces trimmed by `get_string`), an optional `track` and the
//! `genre` name from the upstream table.  Metadata set here is later
//! overwritten by same-key APEv2 fields, because `tta_read_header` parses the
//! APE tag afterwards and `av_dict_set` replaces existing entries.
//!
//! Limit: C stores the raw ID3v1 bytes in the dictionary; Rust strings are
//! UTF-8, so bytes are mapped 1:1 as Latin-1 (`u8 as char`) and invalid
//! sequences are therefore not byte-preserved.  The C reader requires a
//! seekable `AVIOContext`; `TtaDemuxer::seekable` carries that flag
//! (`TtaDemuxer::set_seekable`) and gates the call in
//! `TtaDemuxer::read_header` (same convention as the APEv2 parser).

use rustmpeg_util::opt::{av_dict_set, av_dict_set_int, AVDictionary};

/// `ID3v1_TAG_SIZE`.
pub const ID3V1_TAG_SIZE: usize = 128;
/// `ID3v1_GENRE_MAX`.
pub const ID3V1_GENRE_MAX: usize = 191;

/// `ff_id3v1_genre_str` (id3v1.c, release/9.1).
pub const ID3V1_GENRES: [&str; ID3V1_GENRE_MAX + 1] = [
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

/// `get_string()`: copy up to 511 bytes, stop at NUL, drop the trailing run of
/// spaces (from the first space of the run), and store non-empty results.
fn get_string(metadata: &mut Option<AVDictionary>, key: &str, buf: &[u8]) {
    let mut s = String::new();
    let mut first_free_space: Option<usize> = None;
    for &c in buf {
        if c == 0 {
            break;
        }
        if s.len() >= 511 {
            break;
        }
        if c == b' ' {
            if first_free_space.is_none() {
                first_free_space = Some(s.len());
            }
        } else {
            first_free_space = None;
        }
        s.push(c as char);
    }
    if let Some(i) = first_free_space {
        s.truncate(i);
    }
    if !s.is_empty() {
        av_dict_set(metadata, Some(key), Some(&s), 0);
    }
}

/// `parse_tag()`: returns false when `buf` does not start with `TAG`.
pub fn id3v1_parse_tag(buf: &[u8], metadata: &mut Option<AVDictionary>) -> bool {
    if buf.len() < ID3V1_TAG_SIZE || &buf[0..3] != b"TAG" {
        return false;
    }
    get_string(metadata, "title", &buf[3..33]);
    get_string(metadata, "artist", &buf[33..63]);
    get_string(metadata, "album", &buf[63..93]);
    get_string(metadata, "date", &buf[93..97]);
    get_string(metadata, "comment", &buf[97..127]);
    if buf[125] == 0 && buf[126] != 0 {
        av_dict_set_int(metadata, Some("track"), i64::from(buf[126]), 0);
    }
    let genre = buf[127] as usize;
    if genre <= ID3V1_GENRE_MAX {
        av_dict_set(metadata, Some("genre"), Some(ID3V1_GENRES[genre]), 0);
    }
    true
}

/// `ff_id3v1_read()` over the loaded file bytes: the tag is the last 128
/// bytes, read only when the file is larger than the tag itself
/// (`filesize > 128` in C).
pub fn id3v1_read(data: &[u8], metadata: &mut Option<AVDictionary>) {
    if data.len() > ID3V1_TAG_SIZE {
        let start = data.len() - ID3V1_TAG_SIZE;
        id3v1_parse_tag(&data[start..], metadata);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::opt::{av_dict_count, av_dict_get};

    fn tag() -> Vec<u8> {
        let mut t = vec![0u8; ID3V1_TAG_SIZE];
        t[0..3].copy_from_slice(b"TAG");
        t[3..13].copy_from_slice(b"Test Title");
        t[33..44].copy_from_slice(b"Test Artist");
        t[63..72].copy_from_slice(b"TestAlbum");
        t[93..97].copy_from_slice(b"2026");
        t[97..104].copy_from_slice(b"Comment");
        t[125] = 0;
        t[126] = 7;
        t[127] = 17; // Rock
        t
    }

    fn value(d: &Option<AVDictionary>, key: &str) -> Option<String> {
        av_dict_get(d.as_ref(), key, None, 0).and_then(|e| e.value.clone())
    }

    #[test]
    fn parse_all_fields() {
        let mut d = None;
        assert!(id3v1_parse_tag(&tag(), &mut d));
        assert_eq!(av_dict_count(d.as_ref()), 7);
        assert_eq!(value(&d, "title").as_deref(), Some("Test Title"));
        assert_eq!(value(&d, "artist").as_deref(), Some("Test Artist"));
        assert_eq!(value(&d, "album").as_deref(), Some("TestAlbum"));
        assert_eq!(value(&d, "date").as_deref(), Some("2026"));
        assert_eq!(value(&d, "comment").as_deref(), Some("Comment"));
        assert_eq!(value(&d, "track").as_deref(), Some("7"));
        assert_eq!(value(&d, "genre").as_deref(), Some("Rock"));
    }

    #[test]
    fn rejects_non_tag() {
        let mut d = None;
        assert!(!id3v1_parse_tag(&[0u8; 128], &mut d));
        assert!(d.is_none());
    }

    #[test]
    fn trims_trailing_spaces_only() {
        let mut d = None;
        let mut t = tag();
        t[3..33].fill(b' ');
        t[3..8].copy_from_slice(b" A B ");
        assert!(id3v1_parse_tag(&t, &mut d));
        assert_eq!(value(&d, "title").as_deref(), Some(" A B"));
    }

    #[test]
    fn track_requires_zero_byte_125() {
        let mut d = None;
        let mut t = tag();
        t[125] = b'x';
        assert!(id3v1_parse_tag(&t, &mut d));
        assert_eq!(value(&d, "track"), None);
    }

    #[test]
    fn unknown_genre_is_not_stored() {
        let mut d = None;
        let mut t = tag();
        t[127] = 192;
        assert!(id3v1_parse_tag(&t, &mut d));
        assert_eq!(value(&d, "genre"), None);
        let mut t = tag();
        t[127] = 191;
        assert!(id3v1_parse_tag(&t, &mut d));
        assert_eq!(value(&d, "genre").as_deref(), Some("Psybient"));
    }

    #[test]
    fn read_requires_more_than_128_bytes() {
        let mut d = None;
        id3v1_read(&tag(), &mut d);
        assert!(d.is_none());
        let mut file = vec![0u8; 10];
        file.extend_from_slice(&tag());
        id3v1_read(&file, &mut d);
        assert_eq!(value(&d, "artist").as_deref(), Some("Test Artist"));
    }

    #[test]
    fn latin1_bytes_map_to_chars() {
        let mut d = None;
        let mut t = tag();
        t[3..33].fill(0);
        t[3] = 0xE9; // é in Latin-1
        assert!(id3v1_parse_tag(&t, &mut d));
        assert_eq!(value(&d, "title").as_deref(), Some("\u{e9}"));
    }
}
