/*
 * ID3v1 header parser
 * Copyright (c) 2003 Fabrice Bellard
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

//! `libavformat/id3v1.c` -- ID3v1 tag parsing and genre table.
//!
//! Ported:
//! - [`ID3V1_TAG_SIZE`], [`ID3V1_GENRE_MAX`]
//! - [`FF_ID3V1_GENRE_STR`] (`ff_id3v1_genre_str`)
//! - [`parse_id3v1_tag`] (pure equivalent of `parse_tag` + `get_string`)
//!
//! # Scope
//!
//! `ff_id3v1_read()` takes an `AVFormatContext`/`AVIOContext` and writes into
//! the metadata dict; that integration is not ported. [`parse_id3v1_tag`]
//! exposes the pure parsing logic on a 128-byte buffer.

#![allow(clippy::doc_markdown)]

/// `ID3v1_TAG_SIZE` (libavformat/id3v1.h).
pub const ID3V1_TAG_SIZE: usize = 128;

/// `ID3v1_GENRE_MAX` (libavformat/id3v1.h).
pub const ID3V1_GENRE_MAX: usize = 191;

/// `ff_id3v1_genre_str[ID3v1_GENRE_MAX + 1]` (libavformat/id3v1.c).
///
/// Index is the ID3v1 genre byte; values 0..=191 are defined.
pub static FF_ID3V1_GENRE_STR: [&str; ID3V1_GENRE_MAX + 1] = [
    /* 0 */ "Blues",
    /* 1 */ "Classic Rock",
    /* 2 */ "Country",
    /* 3 */ "Dance",
    /* 4 */ "Disco",
    /* 5 */ "Funk",
    /* 6 */ "Grunge",
    /* 7 */ "Hip-Hop",
    /* 8 */ "Jazz",
    /* 9 */ "Metal",
    /* 10 */ "New Age",
    /* 11 */ "Oldies",
    /* 12 */ "Other",
    /* 13 */ "Pop",
    /* 14 */ "R&B",
    /* 15 */ "Rap",
    /* 16 */ "Reggae",
    /* 17 */ "Rock",
    /* 18 */ "Techno",
    /* 19 */ "Industrial",
    /* 20 */ "Alternative",
    /* 21 */ "Ska",
    /* 22 */ "Death Metal",
    /* 23 */ "Pranks",
    /* 24 */ "Soundtrack",
    /* 25 */ "Euro-Techno",
    /* 26 */ "Ambient",
    /* 27 */ "Trip-Hop",
    /* 28 */ "Vocal",
    /* 29 */ "Jazz+Funk",
    /* 30 */ "Fusion",
    /* 31 */ "Trance",
    /* 32 */ "Classical",
    /* 33 */ "Instrumental",
    /* 34 */ "Acid",
    /* 35 */ "House",
    /* 36 */ "Game",
    /* 37 */ "Sound Clip",
    /* 38 */ "Gospel",
    /* 39 */ "Noise",
    /* 40 */ "AlternRock",
    /* 41 */ "Bass",
    /* 42 */ "Soul",
    /* 43 */ "Punk",
    /* 44 */ "Space",
    /* 45 */ "Meditative",
    /* 46 */ "Instrumental Pop",
    /* 47 */ "Instrumental Rock",
    /* 48 */ "Ethnic",
    /* 49 */ "Gothic",
    /* 50 */ "Darkwave",
    /* 51 */ "Techno-Industrial",
    /* 52 */ "Electronic",
    /* 53 */ "Pop-Folk",
    /* 54 */ "Eurodance",
    /* 55 */ "Dream",
    /* 56 */ "Southern Rock",
    /* 57 */ "Comedy",
    /* 58 */ "Cult",
    /* 59 */ "Gangsta",
    /* 60 */ "Top 40",
    /* 61 */ "Christian Rap",
    /* 62 */ "Pop/Funk",
    /* 63 */ "Jungle",
    /* 64 */ "Native American",
    /* 65 */ "Cabaret",
    /* 66 */ "New Wave",
    /* 67 */ "Psychedelic",
    /* 68 */ "Rave",
    /* 69 */ "Showtunes",
    /* 70 */ "Trailer",
    /* 71 */ "Lo-Fi",
    /* 72 */ "Tribal",
    /* 73 */ "Acid Punk",
    /* 74 */ "Acid Jazz",
    /* 75 */ "Polka",
    /* 76 */ "Retro",
    /* 77 */ "Musical",
    /* 78 */ "Rock & Roll",
    /* 79 */ "Hard Rock",
    /* 80 */ "Folk",
    /* 81 */ "Folk-Rock",
    /* 82 */ "National Folk",
    /* 83 */ "Swing",
    /* 84 */ "Fast Fusion",
    /* 85 */ "Bebop",
    /* 86 */ "Latin",
    /* 87 */ "Revival",
    /* 88 */ "Celtic",
    /* 89 */ "Bluegrass",
    /* 90 */ "Avantgarde",
    /* 91 */ "Gothic Rock",
    /* 92 */ "Progressive Rock",
    /* 93 */ "Psychedelic Rock",
    /* 94 */ "Symphonic Rock",
    /* 95 */ "Slow Rock",
    /* 96 */ "Big Band",
    /* 97 */ "Chorus",
    /* 98 */ "Easy Listening",
    /* 99 */ "Acoustic",
    /* 100 */ "Humour",
    /* 101 */ "Speech",
    /* 102 */ "Chanson",
    /* 103 */ "Opera",
    /* 104 */ "Chamber Music",
    /* 105 */ "Sonata",
    /* 106 */ "Symphony",
    /* 107 */ "Booty Bass",
    /* 108 */ "Primus",
    /* 109 */ "Porn Groove",
    /* 110 */ "Satire",
    /* 111 */ "Slow Jam",
    /* 112 */ "Club",
    /* 113 */ "Tango",
    /* 114 */ "Samba",
    /* 115 */ "Folklore",
    /* 116 */ "Ballad",
    /* 117 */ "Power Ballad",
    /* 118 */ "Rhythmic Soul",
    /* 119 */ "Freestyle",
    /* 120 */ "Duet",
    /* 121 */ "Punk Rock",
    /* 122 */ "Drum Solo",
    /* 123 */ "A Cappella",
    /* 124 */ "Euro-House",
    /* 125 */ "Dance Hall",
    /* 126 */ "Goa",
    /* 127 */ "Drum & Bass",
    /* 128 */ "Club-House",
    /* 129 */ "Hardcore Techno",
    /* 130 */ "Terror",
    /* 131 */ "Indie",
    /* 132 */ "BritPop",
    /* 133 */ "Negerpunk",
    /* 134 */ "Polsk Punk",
    /* 135 */ "Beat",
    /* 136 */ "Christian Gangsta Rap",
    /* 137 */ "Heavy Metal",
    /* 138 */ "Black Metal",
    /* 139 */ "Crossover",
    /* 140 */ "Contemporary Christian",
    /* 141 */ "Christian Rock",
    /* 142 */ "Merengue",
    /* 143 */ "Salsa",
    /* 144 */ "Thrash Metal",
    /* 145 */ "Anime",
    /* 146 */ "Jpop",
    /* 147 */ "Synthpop",
    /* 148 */ "Abstract",
    /* 149 */ "Art Rock",
    /* 150 */ "Baroque",
    /* 151 */ "Bhangra",
    /* 152 */ "Big Beat",
    /* 153 */ "Breakbeat",
    /* 154 */ "Chillout",
    /* 155 */ "Downtempo",
    /* 156 */ "Dub",
    /* 157 */ "EBM",
    /* 158 */ "Eclectic",
    /* 159 */ "Electro",
    /* 160 */ "Electroclash",
    /* 161 */ "Emo",
    /* 162 */ "Experimental",
    /* 163 */ "Garage",
    /* 164 */ "Global",
    /* 165 */ "IDM",
    /* 166 */ "Illbient",
    /* 167 */ "Industro-Goth",
    /* 168 */ "Jam Band",
    /* 169 */ "Krautrock",
    /* 170 */ "Leftfield",
    /* 171 */ "Lounge",
    /* 172 */ "Math Rock",
    /* 173 */ "New Romantic",
    /* 174 */ "Nu-Breakz",
    /* 175 */ "Post-Punk",
    /* 176 */ "Post-Rock",
    /* 177 */ "Psytrance",
    /* 178 */ "Shoegaze",
    /* 179 */ "Space Rock",
    /* 180 */ "Trop Rock",
    /* 181 */ "World Music",
    /* 182 */ "Neoclassical",
    /* 183 */ "Audiobook",
    /* 184 */ "Audio Theatre",
    /* 185 */ "Neue Deutsche Welle",
    /* 186 */ "Podcast",
    /* 187 */ "Indie Rock",
    /* 188 */ "G-Funk",
    /* 189 */ "Dubstep",
    /* 190 */ "Garage Rock",
    /* 191 */ "Psybient",
];

/// Parsed ID3v1 tag (pure result of [`parse_id3v1_tag`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Id3v1Tag {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub date: Option<String>,
    pub comment: Option<String>,
    pub track: Option<u8>,
    pub genre: Option<&'static str>,
}

/// `get_string()` from libavformat/id3v1.c.
///
/// Extracts a string from `buf[..buf_size]`: stops at NUL, limits to 511 bytes
/// like C (`sizeof(str) - 1`), trims trailing spaces (only the last run of
/// spaces becomes the cut point, matching C's `first_free_space` logic).
/// Returns `None` if the result is empty.
#[must_use]
pub fn get_string(buf: &[u8], buf_size: usize) -> Option<String> {
    let n = buf_size.min(buf.len());
    let mut out: Vec<u8> = Vec::new();
    let mut first_free_space: Option<usize> = None;
    for &c in &buf[..n] {
        if c == 0 {
            break;
        }
        if out.len() >= 511 {
            break;
        }
        if c == b' ' {
            if first_free_space.is_none() {
                first_free_space = Some(out.len());
            }
        } else {
            first_free_space = None;
        }
        out.push(c);
    }
    if let Some(pos) = first_free_space {
        out.truncate(pos);
    }
    // C also does *q = '\0' after loop; truncation already done.
    if out.is_empty() {
        None
    } else {
        Some(String::from_utf8_lossy(&out).into_owned())
    }
}

/// Pure equivalent of `parse_tag()` from libavformat/id3v1.c.
///
/// Returns `None` if the buffer does not start with `"TAG"` or is too short.
#[must_use]
pub fn parse_id3v1_tag(buf: &[u8]) -> Option<Id3v1Tag> {
    if buf.len() < ID3V1_TAG_SIZE {
        return None;
    }
    if !(buf[0] == b'T' && buf[1] == b'A' && buf[2] == b'G') {
        return None;
    }
    let mut tag = Id3v1Tag::default();
    tag.title = get_string(&buf[3..], 30);
    tag.artist = get_string(&buf[33..], 30);
    tag.album = get_string(&buf[63..], 30);
    tag.date = get_string(&buf[93..], 4);
    tag.comment = get_string(&buf[97..], 30);
    // ID3v1.1: if comment[28] == 0 and comment[29] != 0, track = comment[29]
    if buf[125] == 0 && buf[126] != 0 {
        tag.track = Some(buf[126]);
    }
    let genre = buf[127] as usize;
    if genre <= ID3V1_GENRE_MAX {
        tag.genre = Some(FF_ID3V1_GENRE_STR[genre]);
    }
    Some(tag)
}
