//! ISO 639 language-code conversion: a mechanical port of
//! `libavformat/avlanguage.c` (`ff_convert_lang_to`, release/9.1),
//! used by the Matroska tag muxer to turn a metadata key suffix such
//! as `comment-en` into `TagLanguage=eng`.
//!
//! The table is generated verbatim from the C source: 484 ISO 639-2/B
//! entries, 20 ISO 639-2/T entries and 190 ISO 639-1 entries; each
//! entry stores the index of its next equivalent spelling.

/// `AV_LANG_ISO639_2_BIBL` (index into the codespace arrays).
pub const AV_LANG_ISO639_2_BIBL: usize = 0;
/// `AV_LANG_ISO639_2_TERM`.
pub const AV_LANG_ISO639_2_TERM: usize = 1;
/// `AV_LANG_ISO639_1`.
pub const AV_LANG_ISO639_1: usize = 2;

/// One `LangEntry`: a 3-character (or 2-character) code plus the index
/// of the next equivalent entry in [`LANG_TABLE`].
struct LangEntry {
    str: &'static str,
    next_equivalent: u16,
}

const LANG_TABLE_COUNTS: [u16; 3] = [484, 20, 190];
const LANG_TABLE_OFFSETS: [u16; 3] = [0, 484, 504];

/// `lang_table` (694 entries, then the C terminator is dropped).
const LANG_TABLE: [LangEntry; 694] = [
    // ----- AV_LANG_ISO639_2_BIBL entries (484) -----
    LangEntry {
        str: "aar",
        next_equivalent: 504,
    },
    LangEntry {
        str: "abk",
        next_equivalent: 505,
    },
    LangEntry {
        str: "ace",
        next_equivalent: 2,
    },
    LangEntry {
        str: "ach",
        next_equivalent: 3,
    },
    LangEntry {
        str: "ada",
        next_equivalent: 4,
    },
    LangEntry {
        str: "ady",
        next_equivalent: 5,
    },
    LangEntry {
        str: "afa",
        next_equivalent: 6,
    },
    LangEntry {
        str: "afh",
        next_equivalent: 7,
    },
    LangEntry {
        str: "afr",
        next_equivalent: 507,
    },
    LangEntry {
        str: "ain",
        next_equivalent: 9,
    },
    LangEntry {
        str: "aka",
        next_equivalent: 508,
    },
    LangEntry {
        str: "akk",
        next_equivalent: 11,
    },
    LangEntry {
        str: "alb",
        next_equivalent: 502,
    },
    LangEntry {
        str: "ale",
        next_equivalent: 13,
    },
    LangEntry {
        str: "alg",
        next_equivalent: 14,
    },
    LangEntry {
        str: "alt",
        next_equivalent: 15,
    },
    LangEntry {
        str: "amh",
        next_equivalent: 509,
    },
    LangEntry {
        str: "ang",
        next_equivalent: 17,
    },
    LangEntry {
        str: "anp",
        next_equivalent: 18,
    },
    LangEntry {
        str: "apa",
        next_equivalent: 19,
    },
    LangEntry {
        str: "ara",
        next_equivalent: 511,
    },
    LangEntry {
        str: "arc",
        next_equivalent: 21,
    },
    LangEntry {
        str: "arg",
        next_equivalent: 510,
    },
    LangEntry {
        str: "arm",
        next_equivalent: 492,
    },
    LangEntry {
        str: "arn",
        next_equivalent: 24,
    },
    LangEntry {
        str: "arp",
        next_equivalent: 25,
    },
    LangEntry {
        str: "art",
        next_equivalent: 26,
    },
    LangEntry {
        str: "arw",
        next_equivalent: 27,
    },
    LangEntry {
        str: "asm",
        next_equivalent: 512,
    },
    LangEntry {
        str: "ast",
        next_equivalent: 29,
    },
    LangEntry {
        str: "ath",
        next_equivalent: 30,
    },
    LangEntry {
        str: "aus",
        next_equivalent: 31,
    },
    LangEntry {
        str: "ava",
        next_equivalent: 513,
    },
    LangEntry {
        str: "ave",
        next_equivalent: 506,
    },
    LangEntry {
        str: "awa",
        next_equivalent: 34,
    },
    LangEntry {
        str: "aym",
        next_equivalent: 514,
    },
    LangEntry {
        str: "aze",
        next_equivalent: 515,
    },
    LangEntry {
        str: "bad",
        next_equivalent: 37,
    },
    LangEntry {
        str: "bai",
        next_equivalent: 38,
    },
    LangEntry {
        str: "bak",
        next_equivalent: 516,
    },
    LangEntry {
        str: "bal",
        next_equivalent: 40,
    },
    LangEntry {
        str: "bam",
        next_equivalent: 521,
    },
    LangEntry {
        str: "ban",
        next_equivalent: 42,
    },
    LangEntry {
        str: "baq",
        next_equivalent: 489,
    },
    LangEntry {
        str: "bas",
        next_equivalent: 44,
    },
    LangEntry {
        str: "bat",
        next_equivalent: 45,
    },
    LangEntry {
        str: "bej",
        next_equivalent: 46,
    },
    LangEntry {
        str: "bel",
        next_equivalent: 517,
    },
    LangEntry {
        str: "bem",
        next_equivalent: 48,
    },
    LangEntry {
        str: "ben",
        next_equivalent: 522,
    },
    LangEntry {
        str: "ber",
        next_equivalent: 50,
    },
    LangEntry {
        str: "bho",
        next_equivalent: 51,
    },
    LangEntry {
        str: "bih",
        next_equivalent: 519,
    },
    LangEntry {
        str: "bik",
        next_equivalent: 53,
    },
    LangEntry {
        str: "bin",
        next_equivalent: 54,
    },
    LangEntry {
        str: "bis",
        next_equivalent: 520,
    },
    LangEntry {
        str: "bla",
        next_equivalent: 56,
    },
    LangEntry {
        str: "bnt",
        next_equivalent: 57,
    },
    LangEntry {
        str: "bos",
        next_equivalent: 525,
    },
    LangEntry {
        str: "bra",
        next_equivalent: 59,
    },
    LangEntry {
        str: "bre",
        next_equivalent: 524,
    },
    LangEntry {
        str: "btk",
        next_equivalent: 61,
    },
    LangEntry {
        str: "bua",
        next_equivalent: 62,
    },
    LangEntry {
        str: "bug",
        next_equivalent: 63,
    },
    LangEntry {
        str: "bul",
        next_equivalent: 518,
    },
    LangEntry {
        str: "bur",
        next_equivalent: 498,
    },
    LangEntry {
        str: "byn",
        next_equivalent: 66,
    },
    LangEntry {
        str: "cad",
        next_equivalent: 67,
    },
    LangEntry {
        str: "cai",
        next_equivalent: 68,
    },
    LangEntry {
        str: "car",
        next_equivalent: 69,
    },
    LangEntry {
        str: "cat",
        next_equivalent: 526,
    },
    LangEntry {
        str: "cau",
        next_equivalent: 71,
    },
    LangEntry {
        str: "ceb",
        next_equivalent: 72,
    },
    LangEntry {
        str: "cel",
        next_equivalent: 73,
    },
    LangEntry {
        str: "cha",
        next_equivalent: 528,
    },
    LangEntry {
        str: "chb",
        next_equivalent: 75,
    },
    LangEntry {
        str: "che",
        next_equivalent: 527,
    },
    LangEntry {
        str: "chg",
        next_equivalent: 77,
    },
    LangEntry {
        str: "chi",
        next_equivalent: 503,
    },
    LangEntry {
        str: "chk",
        next_equivalent: 79,
    },
    LangEntry {
        str: "chm",
        next_equivalent: 80,
    },
    LangEntry {
        str: "chn",
        next_equivalent: 81,
    },
    LangEntry {
        str: "cho",
        next_equivalent: 82,
    },
    LangEntry {
        str: "chp",
        next_equivalent: 83,
    },
    LangEntry {
        str: "chr",
        next_equivalent: 84,
    },
    LangEntry {
        str: "chu",
        next_equivalent: 532,
    },
    LangEntry {
        str: "chv",
        next_equivalent: 533,
    },
    LangEntry {
        str: "chy",
        next_equivalent: 87,
    },
    LangEntry {
        str: "cmc",
        next_equivalent: 88,
    },
    LangEntry {
        str: "cop",
        next_equivalent: 89,
    },
    LangEntry {
        str: "cor",
        next_equivalent: 593,
    },
    LangEntry {
        str: "cos",
        next_equivalent: 529,
    },
    LangEntry {
        str: "cpe",
        next_equivalent: 92,
    },
    LangEntry {
        str: "cpf",
        next_equivalent: 93,
    },
    LangEntry {
        str: "cpp",
        next_equivalent: 94,
    },
    LangEntry {
        str: "cre",
        next_equivalent: 530,
    },
    LangEntry {
        str: "crh",
        next_equivalent: 96,
    },
    LangEntry {
        str: "crp",
        next_equivalent: 97,
    },
    LangEntry {
        str: "csb",
        next_equivalent: 98,
    },
    LangEntry {
        str: "cus",
        next_equivalent: 99,
    },
    LangEntry {
        str: "cze",
        next_equivalent: 485,
    },
    LangEntry {
        str: "dak",
        next_equivalent: 101,
    },
    LangEntry {
        str: "dan",
        next_equivalent: 535,
    },
    LangEntry {
        str: "dar",
        next_equivalent: 103,
    },
    LangEntry {
        str: "day",
        next_equivalent: 104,
    },
    LangEntry {
        str: "del",
        next_equivalent: 105,
    },
    LangEntry {
        str: "den",
        next_equivalent: 106,
    },
    LangEntry {
        str: "dgr",
        next_equivalent: 107,
    },
    LangEntry {
        str: "din",
        next_equivalent: 108,
    },
    LangEntry {
        str: "div",
        next_equivalent: 537,
    },
    LangEntry {
        str: "doi",
        next_equivalent: 110,
    },
    LangEntry {
        str: "dra",
        next_equivalent: 111,
    },
    LangEntry {
        str: "dsb",
        next_equivalent: 112,
    },
    LangEntry {
        str: "dua",
        next_equivalent: 113,
    },
    LangEntry {
        str: "dum",
        next_equivalent: 114,
    },
    LangEntry {
        str: "dut",
        next_equivalent: 499,
    },
    LangEntry {
        str: "dyu",
        next_equivalent: 116,
    },
    LangEntry {
        str: "dzo",
        next_equivalent: 538,
    },
    LangEntry {
        str: "efi",
        next_equivalent: 118,
    },
    LangEntry {
        str: "egy",
        next_equivalent: 119,
    },
    LangEntry {
        str: "eka",
        next_equivalent: 120,
    },
    LangEntry {
        str: "elx",
        next_equivalent: 121,
    },
    LangEntry {
        str: "eng",
        next_equivalent: 541,
    },
    LangEntry {
        str: "enm",
        next_equivalent: 123,
    },
    LangEntry {
        str: "epo",
        next_equivalent: 542,
    },
    LangEntry {
        str: "est",
        next_equivalent: 544,
    },
    LangEntry {
        str: "ewe",
        next_equivalent: 539,
    },
    LangEntry {
        str: "ewo",
        next_equivalent: 127,
    },
    LangEntry {
        str: "fan",
        next_equivalent: 128,
    },
    LangEntry {
        str: "fao",
        next_equivalent: 550,
    },
    LangEntry {
        str: "fat",
        next_equivalent: 130,
    },
    LangEntry {
        str: "fij",
        next_equivalent: 549,
    },
    LangEntry {
        str: "fil",
        next_equivalent: 132,
    },
    LangEntry {
        str: "fin",
        next_equivalent: 548,
    },
    LangEntry {
        str: "fiu",
        next_equivalent: 134,
    },
    LangEntry {
        str: "fon",
        next_equivalent: 135,
    },
    LangEntry {
        str: "fre",
        next_equivalent: 491,
    },
    LangEntry {
        str: "frm",
        next_equivalent: 137,
    },
    LangEntry {
        str: "fro",
        next_equivalent: 138,
    },
    LangEntry {
        str: "frr",
        next_equivalent: 139,
    },
    LangEntry {
        str: "frs",
        next_equivalent: 140,
    },
    LangEntry {
        str: "fry",
        next_equivalent: 552,
    },
    LangEntry {
        str: "ful",
        next_equivalent: 547,
    },
    LangEntry {
        str: "fur",
        next_equivalent: 143,
    },
    LangEntry {
        str: "gaa",
        next_equivalent: 144,
    },
    LangEntry {
        str: "gay",
        next_equivalent: 145,
    },
    LangEntry {
        str: "gba",
        next_equivalent: 146,
    },
    LangEntry {
        str: "gem",
        next_equivalent: 147,
    },
    LangEntry {
        str: "geo",
        next_equivalent: 494,
    },
    LangEntry {
        str: "ger",
        next_equivalent: 487,
    },
    LangEntry {
        str: "gez",
        next_equivalent: 150,
    },
    LangEntry {
        str: "gil",
        next_equivalent: 151,
    },
    LangEntry {
        str: "gla",
        next_equivalent: 554,
    },
    LangEntry {
        str: "gle",
        next_equivalent: 553,
    },
    LangEntry {
        str: "glg",
        next_equivalent: 555,
    },
    LangEntry {
        str: "glv",
        next_equivalent: 558,
    },
    LangEntry {
        str: "gmh",
        next_equivalent: 156,
    },
    LangEntry {
        str: "goh",
        next_equivalent: 157,
    },
    LangEntry {
        str: "gon",
        next_equivalent: 158,
    },
    LangEntry {
        str: "gor",
        next_equivalent: 159,
    },
    LangEntry {
        str: "got",
        next_equivalent: 160,
    },
    LangEntry {
        str: "grb",
        next_equivalent: 161,
    },
    LangEntry {
        str: "grc",
        next_equivalent: 162,
    },
    LangEntry {
        str: "gre",
        next_equivalent: 488,
    },
    LangEntry {
        str: "grn",
        next_equivalent: 556,
    },
    LangEntry {
        str: "gsw",
        next_equivalent: 165,
    },
    LangEntry {
        str: "guj",
        next_equivalent: 557,
    },
    LangEntry {
        str: "gwi",
        next_equivalent: 167,
    },
    LangEntry {
        str: "hai",
        next_equivalent: 168,
    },
    LangEntry {
        str: "hat",
        next_equivalent: 564,
    },
    LangEntry {
        str: "hau",
        next_equivalent: 559,
    },
    LangEntry {
        str: "haw",
        next_equivalent: 171,
    },
    LangEntry {
        str: "heb",
        next_equivalent: 560,
    },
    LangEntry {
        str: "her",
        next_equivalent: 567,
    },
    LangEntry {
        str: "hil",
        next_equivalent: 174,
    },
    LangEntry {
        str: "him",
        next_equivalent: 175,
    },
    LangEntry {
        str: "hin",
        next_equivalent: 561,
    },
    LangEntry {
        str: "hit",
        next_equivalent: 177,
    },
    LangEntry {
        str: "hmn",
        next_equivalent: 178,
    },
    LangEntry {
        str: "hmo",
        next_equivalent: 562,
    },
    LangEntry {
        str: "hrv",
        next_equivalent: 563,
    },
    LangEntry {
        str: "hsb",
        next_equivalent: 181,
    },
    LangEntry {
        str: "hun",
        next_equivalent: 565,
    },
    LangEntry {
        str: "hup",
        next_equivalent: 183,
    },
    LangEntry {
        str: "iba",
        next_equivalent: 184,
    },
    LangEntry {
        str: "ibo",
        next_equivalent: 571,
    },
    LangEntry {
        str: "ice",
        next_equivalent: 493,
    },
    LangEntry {
        str: "ido",
        next_equivalent: 574,
    },
    LangEntry {
        str: "iii",
        next_equivalent: 572,
    },
    LangEntry {
        str: "ijo",
        next_equivalent: 189,
    },
    LangEntry {
        str: "iku",
        next_equivalent: 577,
    },
    LangEntry {
        str: "ile",
        next_equivalent: 570,
    },
    LangEntry {
        str: "ilo",
        next_equivalent: 192,
    },
    LangEntry {
        str: "ina",
        next_equivalent: 568,
    },
    LangEntry {
        str: "inc",
        next_equivalent: 194,
    },
    LangEntry {
        str: "ind",
        next_equivalent: 569,
    },
    LangEntry {
        str: "ine",
        next_equivalent: 196,
    },
    LangEntry {
        str: "inh",
        next_equivalent: 197,
    },
    LangEntry {
        str: "ipk",
        next_equivalent: 573,
    },
    LangEntry {
        str: "ira",
        next_equivalent: 199,
    },
    LangEntry {
        str: "iro",
        next_equivalent: 200,
    },
    LangEntry {
        str: "ita",
        next_equivalent: 576,
    },
    LangEntry {
        str: "jav",
        next_equivalent: 579,
    },
    LangEntry {
        str: "jbo",
        next_equivalent: 203,
    },
    LangEntry {
        str: "jpn",
        next_equivalent: 578,
    },
    LangEntry {
        str: "jpr",
        next_equivalent: 205,
    },
    LangEntry {
        str: "jrb",
        next_equivalent: 206,
    },
    LangEntry {
        str: "kaa",
        next_equivalent: 207,
    },
    LangEntry {
        str: "kab",
        next_equivalent: 208,
    },
    LangEntry {
        str: "kac",
        next_equivalent: 209,
    },
    LangEntry {
        str: "kal",
        next_equivalent: 585,
    },
    LangEntry {
        str: "kam",
        next_equivalent: 211,
    },
    LangEntry {
        str: "kan",
        next_equivalent: 587,
    },
    LangEntry {
        str: "kar",
        next_equivalent: 213,
    },
    LangEntry {
        str: "kas",
        next_equivalent: 590,
    },
    LangEntry {
        str: "kau",
        next_equivalent: 589,
    },
    LangEntry {
        str: "kaw",
        next_equivalent: 216,
    },
    LangEntry {
        str: "kaz",
        next_equivalent: 584,
    },
    LangEntry {
        str: "kbd",
        next_equivalent: 218,
    },
    LangEntry {
        str: "kha",
        next_equivalent: 219,
    },
    LangEntry {
        str: "khi",
        next_equivalent: 220,
    },
    LangEntry {
        str: "khm",
        next_equivalent: 586,
    },
    LangEntry {
        str: "kho",
        next_equivalent: 222,
    },
    LangEntry {
        str: "kik",
        next_equivalent: 582,
    },
    LangEntry {
        str: "kin",
        next_equivalent: 640,
    },
    LangEntry {
        str: "kir",
        next_equivalent: 594,
    },
    LangEntry {
        str: "kmb",
        next_equivalent: 226,
    },
    LangEntry {
        str: "kok",
        next_equivalent: 227,
    },
    LangEntry {
        str: "kom",
        next_equivalent: 592,
    },
    LangEntry {
        str: "kon",
        next_equivalent: 581,
    },
    LangEntry {
        str: "kor",
        next_equivalent: 588,
    },
    LangEntry {
        str: "kos",
        next_equivalent: 231,
    },
    LangEntry {
        str: "kpe",
        next_equivalent: 232,
    },
    LangEntry {
        str: "krc",
        next_equivalent: 233,
    },
    LangEntry {
        str: "krl",
        next_equivalent: 234,
    },
    LangEntry {
        str: "kro",
        next_equivalent: 235,
    },
    LangEntry {
        str: "kru",
        next_equivalent: 236,
    },
    LangEntry {
        str: "kua",
        next_equivalent: 583,
    },
    LangEntry {
        str: "kum",
        next_equivalent: 238,
    },
    LangEntry {
        str: "kur",
        next_equivalent: 591,
    },
    LangEntry {
        str: "kut",
        next_equivalent: 240,
    },
    LangEntry {
        str: "lad",
        next_equivalent: 241,
    },
    LangEntry {
        str: "lah",
        next_equivalent: 242,
    },
    LangEntry {
        str: "lam",
        next_equivalent: 243,
    },
    LangEntry {
        str: "lao",
        next_equivalent: 600,
    },
    LangEntry {
        str: "lat",
        next_equivalent: 595,
    },
    LangEntry {
        str: "lav",
        next_equivalent: 603,
    },
    LangEntry {
        str: "lez",
        next_equivalent: 247,
    },
    LangEntry {
        str: "lim",
        next_equivalent: 598,
    },
    LangEntry {
        str: "lin",
        next_equivalent: 599,
    },
    LangEntry {
        str: "lit",
        next_equivalent: 601,
    },
    LangEntry {
        str: "lol",
        next_equivalent: 251,
    },
    LangEntry {
        str: "loz",
        next_equivalent: 252,
    },
    LangEntry {
        str: "ltz",
        next_equivalent: 596,
    },
    LangEntry {
        str: "lua",
        next_equivalent: 254,
    },
    LangEntry {
        str: "lub",
        next_equivalent: 602,
    },
    LangEntry {
        str: "lug",
        next_equivalent: 597,
    },
    LangEntry {
        str: "lui",
        next_equivalent: 257,
    },
    LangEntry {
        str: "lun",
        next_equivalent: 258,
    },
    LangEntry {
        str: "luo",
        next_equivalent: 259,
    },
    LangEntry {
        str: "lus",
        next_equivalent: 260,
    },
    LangEntry {
        str: "mac",
        next_equivalent: 495,
    },
    LangEntry {
        str: "mad",
        next_equivalent: 262,
    },
    LangEntry {
        str: "mag",
        next_equivalent: 263,
    },
    LangEntry {
        str: "mah",
        next_equivalent: 605,
    },
    LangEntry {
        str: "mai",
        next_equivalent: 265,
    },
    LangEntry {
        str: "mak",
        next_equivalent: 266,
    },
    LangEntry {
        str: "mal",
        next_equivalent: 608,
    },
    LangEntry {
        str: "man",
        next_equivalent: 268,
    },
    LangEntry {
        str: "mao",
        next_equivalent: 496,
    },
    LangEntry {
        str: "map",
        next_equivalent: 270,
    },
    LangEntry {
        str: "mar",
        next_equivalent: 610,
    },
    LangEntry {
        str: "mas",
        next_equivalent: 272,
    },
    LangEntry {
        str: "may",
        next_equivalent: 497,
    },
    LangEntry {
        str: "mdf",
        next_equivalent: 274,
    },
    LangEntry {
        str: "mdr",
        next_equivalent: 275,
    },
    LangEntry {
        str: "men",
        next_equivalent: 276,
    },
    LangEntry {
        str: "mga",
        next_equivalent: 277,
    },
    LangEntry {
        str: "mic",
        next_equivalent: 278,
    },
    LangEntry {
        str: "min",
        next_equivalent: 279,
    },
    LangEntry {
        str: "mis",
        next_equivalent: 280,
    },
    LangEntry {
        str: "mkh",
        next_equivalent: 281,
    },
    LangEntry {
        str: "mlg",
        next_equivalent: 604,
    },
    LangEntry {
        str: "mlt",
        next_equivalent: 612,
    },
    LangEntry {
        str: "mnc",
        next_equivalent: 284,
    },
    LangEntry {
        str: "mni",
        next_equivalent: 285,
    },
    LangEntry {
        str: "mno",
        next_equivalent: 286,
    },
    LangEntry {
        str: "moh",
        next_equivalent: 287,
    },
    LangEntry {
        str: "mon",
        next_equivalent: 609,
    },
    LangEntry {
        str: "mos",
        next_equivalent: 289,
    },
    LangEntry {
        str: "mul",
        next_equivalent: 290,
    },
    LangEntry {
        str: "mun",
        next_equivalent: 291,
    },
    LangEntry {
        str: "mus",
        next_equivalent: 292,
    },
    LangEntry {
        str: "mwl",
        next_equivalent: 293,
    },
    LangEntry {
        str: "mwr",
        next_equivalent: 294,
    },
    LangEntry {
        str: "myn",
        next_equivalent: 295,
    },
    LangEntry {
        str: "myv",
        next_equivalent: 296,
    },
    LangEntry {
        str: "nah",
        next_equivalent: 297,
    },
    LangEntry {
        str: "nai",
        next_equivalent: 298,
    },
    LangEntry {
        str: "nap",
        next_equivalent: 299,
    },
    LangEntry {
        str: "nau",
        next_equivalent: 614,
    },
    LangEntry {
        str: "nav",
        next_equivalent: 623,
    },
    LangEntry {
        str: "nbl",
        next_equivalent: 622,
    },
    LangEntry {
        str: "nde",
        next_equivalent: 616,
    },
    LangEntry {
        str: "ndo",
        next_equivalent: 618,
    },
    LangEntry {
        str: "nds",
        next_equivalent: 305,
    },
    LangEntry {
        str: "nep",
        next_equivalent: 617,
    },
    LangEntry {
        str: "new",
        next_equivalent: 307,
    },
    LangEntry {
        str: "nia",
        next_equivalent: 308,
    },
    LangEntry {
        str: "nic",
        next_equivalent: 309,
    },
    LangEntry {
        str: "niu",
        next_equivalent: 310,
    },
    LangEntry {
        str: "nno",
        next_equivalent: 620,
    },
    LangEntry {
        str: "nob",
        next_equivalent: 615,
    },
    LangEntry {
        str: "nog",
        next_equivalent: 313,
    },
    LangEntry {
        str: "non",
        next_equivalent: 314,
    },
    LangEntry {
        str: "nor",
        next_equivalent: 621,
    },
    LangEntry {
        str: "nqo",
        next_equivalent: 316,
    },
    LangEntry {
        str: "nso",
        next_equivalent: 317,
    },
    LangEntry {
        str: "nub",
        next_equivalent: 318,
    },
    LangEntry {
        str: "nwc",
        next_equivalent: 319,
    },
    LangEntry {
        str: "nya",
        next_equivalent: 624,
    },
    LangEntry {
        str: "nym",
        next_equivalent: 321,
    },
    LangEntry {
        str: "nyn",
        next_equivalent: 322,
    },
    LangEntry {
        str: "nyo",
        next_equivalent: 323,
    },
    LangEntry {
        str: "nzi",
        next_equivalent: 324,
    },
    LangEntry {
        str: "oci",
        next_equivalent: 625,
    },
    LangEntry {
        str: "oji",
        next_equivalent: 626,
    },
    LangEntry {
        str: "ori",
        next_equivalent: 628,
    },
    LangEntry {
        str: "orm",
        next_equivalent: 627,
    },
    LangEntry {
        str: "osa",
        next_equivalent: 329,
    },
    LangEntry {
        str: "oss",
        next_equivalent: 629,
    },
    LangEntry {
        str: "ota",
        next_equivalent: 331,
    },
    LangEntry {
        str: "oto",
        next_equivalent: 332,
    },
    LangEntry {
        str: "paa",
        next_equivalent: 333,
    },
    LangEntry {
        str: "pag",
        next_equivalent: 334,
    },
    LangEntry {
        str: "pal",
        next_equivalent: 335,
    },
    LangEntry {
        str: "pam",
        next_equivalent: 336,
    },
    LangEntry {
        str: "pan",
        next_equivalent: 630,
    },
    LangEntry {
        str: "pap",
        next_equivalent: 338,
    },
    LangEntry {
        str: "pau",
        next_equivalent: 339,
    },
    LangEntry {
        str: "peo",
        next_equivalent: 340,
    },
    LangEntry {
        str: "per",
        next_equivalent: 490,
    },
    LangEntry {
        str: "phi",
        next_equivalent: 342,
    },
    LangEntry {
        str: "phn",
        next_equivalent: 343,
    },
    LangEntry {
        str: "pli",
        next_equivalent: 631,
    },
    LangEntry {
        str: "pol",
        next_equivalent: 632,
    },
    LangEntry {
        str: "pon",
        next_equivalent: 346,
    },
    LangEntry {
        str: "por",
        next_equivalent: 634,
    },
    LangEntry {
        str: "pra",
        next_equivalent: 348,
    },
    LangEntry {
        str: "pro",
        next_equivalent: 349,
    },
    LangEntry {
        str: "pus",
        next_equivalent: 633,
    },
    LangEntry {
        str: "que",
        next_equivalent: 635,
    },
    LangEntry {
        str: "raj",
        next_equivalent: 352,
    },
    LangEntry {
        str: "rap",
        next_equivalent: 353,
    },
    LangEntry {
        str: "rar",
        next_equivalent: 354,
    },
    LangEntry {
        str: "roa",
        next_equivalent: 355,
    },
    LangEntry {
        str: "roh",
        next_equivalent: 636,
    },
    LangEntry {
        str: "rom",
        next_equivalent: 357,
    },
    LangEntry {
        str: "rum",
        next_equivalent: 500,
    },
    LangEntry {
        str: "run",
        next_equivalent: 637,
    },
    LangEntry {
        str: "rup",
        next_equivalent: 360,
    },
    LangEntry {
        str: "rus",
        next_equivalent: 639,
    },
    LangEntry {
        str: "sad",
        next_equivalent: 362,
    },
    LangEntry {
        str: "sag",
        next_equivalent: 645,
    },
    LangEntry {
        str: "sah",
        next_equivalent: 364,
    },
    LangEntry {
        str: "sai",
        next_equivalent: 365,
    },
    LangEntry {
        str: "sal",
        next_equivalent: 366,
    },
    LangEntry {
        str: "sam",
        next_equivalent: 367,
    },
    LangEntry {
        str: "san",
        next_equivalent: 641,
    },
    LangEntry {
        str: "sas",
        next_equivalent: 369,
    },
    LangEntry {
        str: "sat",
        next_equivalent: 370,
    },
    LangEntry {
        str: "scn",
        next_equivalent: 371,
    },
    LangEntry {
        str: "sco",
        next_equivalent: 372,
    },
    LangEntry {
        str: "sel",
        next_equivalent: 373,
    },
    LangEntry {
        str: "sem",
        next_equivalent: 374,
    },
    LangEntry {
        str: "sga",
        next_equivalent: 375,
    },
    LangEntry {
        str: "sgn",
        next_equivalent: 376,
    },
    LangEntry {
        str: "shn",
        next_equivalent: 377,
    },
    LangEntry {
        str: "sid",
        next_equivalent: 378,
    },
    LangEntry {
        str: "sin",
        next_equivalent: 646,
    },
    LangEntry {
        str: "sio",
        next_equivalent: 380,
    },
    LangEntry {
        str: "sit",
        next_equivalent: 381,
    },
    LangEntry {
        str: "sla",
        next_equivalent: 382,
    },
    LangEntry {
        str: "slo",
        next_equivalent: 501,
    },
    LangEntry {
        str: "slv",
        next_equivalent: 648,
    },
    LangEntry {
        str: "sma",
        next_equivalent: 385,
    },
    LangEntry {
        str: "sme",
        next_equivalent: 644,
    },
    LangEntry {
        str: "smi",
        next_equivalent: 387,
    },
    LangEntry {
        str: "smj",
        next_equivalent: 388,
    },
    LangEntry {
        str: "smn",
        next_equivalent: 389,
    },
    LangEntry {
        str: "smo",
        next_equivalent: 649,
    },
    LangEntry {
        str: "sms",
        next_equivalent: 391,
    },
    LangEntry {
        str: "sna",
        next_equivalent: 650,
    },
    LangEntry {
        str: "snd",
        next_equivalent: 643,
    },
    LangEntry {
        str: "snk",
        next_equivalent: 394,
    },
    LangEntry {
        str: "sog",
        next_equivalent: 395,
    },
    LangEntry {
        str: "som",
        next_equivalent: 651,
    },
    LangEntry {
        str: "son",
        next_equivalent: 397,
    },
    LangEntry {
        str: "sot",
        next_equivalent: 655,
    },
    LangEntry {
        str: "spa",
        next_equivalent: 543,
    },
    LangEntry {
        str: "srd",
        next_equivalent: 642,
    },
    LangEntry {
        str: "srn",
        next_equivalent: 401,
    },
    LangEntry {
        str: "srp",
        next_equivalent: 653,
    },
    LangEntry {
        str: "srr",
        next_equivalent: 403,
    },
    LangEntry {
        str: "ssa",
        next_equivalent: 404,
    },
    LangEntry {
        str: "ssw",
        next_equivalent: 654,
    },
    LangEntry {
        str: "suk",
        next_equivalent: 406,
    },
    LangEntry {
        str: "sun",
        next_equivalent: 656,
    },
    LangEntry {
        str: "sus",
        next_equivalent: 408,
    },
    LangEntry {
        str: "sux",
        next_equivalent: 409,
    },
    LangEntry {
        str: "swa",
        next_equivalent: 658,
    },
    LangEntry {
        str: "swe",
        next_equivalent: 657,
    },
    LangEntry {
        str: "syc",
        next_equivalent: 412,
    },
    LangEntry {
        str: "syr",
        next_equivalent: 413,
    },
    LangEntry {
        str: "tah",
        next_equivalent: 672,
    },
    LangEntry {
        str: "tai",
        next_equivalent: 415,
    },
    LangEntry {
        str: "tam",
        next_equivalent: 659,
    },
    LangEntry {
        str: "tat",
        next_equivalent: 670,
    },
    LangEntry {
        str: "tel",
        next_equivalent: 660,
    },
    LangEntry {
        str: "tem",
        next_equivalent: 419,
    },
    LangEntry {
        str: "ter",
        next_equivalent: 420,
    },
    LangEntry {
        str: "tet",
        next_equivalent: 421,
    },
    LangEntry {
        str: "tgk",
        next_equivalent: 661,
    },
    LangEntry {
        str: "tgl",
        next_equivalent: 665,
    },
    LangEntry {
        str: "tha",
        next_equivalent: 662,
    },
    LangEntry {
        str: "tib",
        next_equivalent: 484,
    },
    LangEntry {
        str: "tig",
        next_equivalent: 426,
    },
    LangEntry {
        str: "tir",
        next_equivalent: 663,
    },
    LangEntry {
        str: "tiv",
        next_equivalent: 428,
    },
    LangEntry {
        str: "tkl",
        next_equivalent: 429,
    },
    LangEntry {
        str: "tlh",
        next_equivalent: 430,
    },
    LangEntry {
        str: "tli",
        next_equivalent: 431,
    },
    LangEntry {
        str: "tmh",
        next_equivalent: 432,
    },
    LangEntry {
        str: "tog",
        next_equivalent: 433,
    },
    LangEntry {
        str: "ton",
        next_equivalent: 667,
    },
    LangEntry {
        str: "tpi",
        next_equivalent: 435,
    },
    LangEntry {
        str: "tsi",
        next_equivalent: 436,
    },
    LangEntry {
        str: "tsn",
        next_equivalent: 666,
    },
    LangEntry {
        str: "tso",
        next_equivalent: 669,
    },
    LangEntry {
        str: "tuk",
        next_equivalent: 664,
    },
    LangEntry {
        str: "tum",
        next_equivalent: 440,
    },
    LangEntry {
        str: "tup",
        next_equivalent: 441,
    },
    LangEntry {
        str: "tur",
        next_equivalent: 668,
    },
    LangEntry {
        str: "tut",
        next_equivalent: 443,
    },
    LangEntry {
        str: "tvl",
        next_equivalent: 444,
    },
    LangEntry {
        str: "twi",
        next_equivalent: 671,
    },
    LangEntry {
        str: "tyv",
        next_equivalent: 446,
    },
    LangEntry {
        str: "udm",
        next_equivalent: 447,
    },
    LangEntry {
        str: "uga",
        next_equivalent: 448,
    },
    LangEntry {
        str: "uig",
        next_equivalent: 673,
    },
    LangEntry {
        str: "ukr",
        next_equivalent: 674,
    },
    LangEntry {
        str: "umb",
        next_equivalent: 451,
    },
    LangEntry {
        str: "und",
        next_equivalent: 452,
    },
    LangEntry {
        str: "urd",
        next_equivalent: 675,
    },
    LangEntry {
        str: "uzb",
        next_equivalent: 676,
    },
    LangEntry {
        str: "vai",
        next_equivalent: 455,
    },
    LangEntry {
        str: "ven",
        next_equivalent: 677,
    },
    LangEntry {
        str: "vie",
        next_equivalent: 678,
    },
    LangEntry {
        str: "vol",
        next_equivalent: 679,
    },
    LangEntry {
        str: "vot",
        next_equivalent: 459,
    },
    LangEntry {
        str: "wak",
        next_equivalent: 460,
    },
    LangEntry {
        str: "wal",
        next_equivalent: 461,
    },
    LangEntry {
        str: "war",
        next_equivalent: 462,
    },
    LangEntry {
        str: "was",
        next_equivalent: 463,
    },
    LangEntry {
        str: "wel",
        next_equivalent: 486,
    },
    LangEntry {
        str: "wen",
        next_equivalent: 465,
    },
    LangEntry {
        str: "wln",
        next_equivalent: 680,
    },
    LangEntry {
        str: "wol",
        next_equivalent: 681,
    },
    LangEntry {
        str: "xal",
        next_equivalent: 468,
    },
    LangEntry {
        str: "xho",
        next_equivalent: 682,
    },
    LangEntry {
        str: "yao",
        next_equivalent: 470,
    },
    LangEntry {
        str: "yap",
        next_equivalent: 471,
    },
    LangEntry {
        str: "yid",
        next_equivalent: 683,
    },
    LangEntry {
        str: "yor",
        next_equivalent: 684,
    },
    LangEntry {
        str: "ypk",
        next_equivalent: 474,
    },
    LangEntry {
        str: "zap",
        next_equivalent: 475,
    },
    LangEntry {
        str: "zbl",
        next_equivalent: 476,
    },
    LangEntry {
        str: "zen",
        next_equivalent: 477,
    },
    LangEntry {
        str: "zha",
        next_equivalent: 685,
    },
    LangEntry {
        str: "znd",
        next_equivalent: 479,
    },
    LangEntry {
        str: "zul",
        next_equivalent: 687,
    },
    LangEntry {
        str: "zun",
        next_equivalent: 481,
    },
    LangEntry {
        str: "zxx",
        next_equivalent: 482,
    },
    LangEntry {
        str: "zza",
        next_equivalent: 483,
    },
    // ----- AV_LANG_ISO639_2_TERM entries (20) -----
    LangEntry {
        str: "bod",
        next_equivalent: 523,
    },
    LangEntry {
        str: "ces",
        next_equivalent: 531,
    },
    LangEntry {
        str: "cym",
        next_equivalent: 534,
    },
    LangEntry {
        str: "deu",
        next_equivalent: 536,
    },
    LangEntry {
        str: "ell",
        next_equivalent: 540,
    },
    LangEntry {
        str: "eus",
        next_equivalent: 545,
    },
    LangEntry {
        str: "fas",
        next_equivalent: 546,
    },
    LangEntry {
        str: "fra",
        next_equivalent: 551,
    },
    LangEntry {
        str: "hye",
        next_equivalent: 566,
    },
    LangEntry {
        str: "isl",
        next_equivalent: 575,
    },
    LangEntry {
        str: "kat",
        next_equivalent: 580,
    },
    LangEntry {
        str: "mkd",
        next_equivalent: 607,
    },
    LangEntry {
        str: "mri",
        next_equivalent: 606,
    },
    LangEntry {
        str: "msa",
        next_equivalent: 611,
    },
    LangEntry {
        str: "mya",
        next_equivalent: 613,
    },
    LangEntry {
        str: "nld",
        next_equivalent: 619,
    },
    LangEntry {
        str: "ron",
        next_equivalent: 638,
    },
    LangEntry {
        str: "slk",
        next_equivalent: 647,
    },
    LangEntry {
        str: "sqi",
        next_equivalent: 652,
    },
    LangEntry {
        str: "zho",
        next_equivalent: 686,
    },
    // ----- AV_LANG_ISO639_1 entries (190) -----
    LangEntry {
        str: "aa",
        next_equivalent: 0,
    },
    LangEntry {
        str: "ab",
        next_equivalent: 1,
    },
    LangEntry {
        str: "ae",
        next_equivalent: 33,
    },
    LangEntry {
        str: "af",
        next_equivalent: 8,
    },
    LangEntry {
        str: "ak",
        next_equivalent: 10,
    },
    LangEntry {
        str: "am",
        next_equivalent: 16,
    },
    LangEntry {
        str: "an",
        next_equivalent: 22,
    },
    LangEntry {
        str: "ar",
        next_equivalent: 20,
    },
    LangEntry {
        str: "as",
        next_equivalent: 28,
    },
    LangEntry {
        str: "av",
        next_equivalent: 32,
    },
    LangEntry {
        str: "ay",
        next_equivalent: 35,
    },
    LangEntry {
        str: "az",
        next_equivalent: 36,
    },
    LangEntry {
        str: "ba",
        next_equivalent: 39,
    },
    LangEntry {
        str: "be",
        next_equivalent: 47,
    },
    LangEntry {
        str: "bg",
        next_equivalent: 64,
    },
    LangEntry {
        str: "bh",
        next_equivalent: 52,
    },
    LangEntry {
        str: "bi",
        next_equivalent: 55,
    },
    LangEntry {
        str: "bm",
        next_equivalent: 41,
    },
    LangEntry {
        str: "bn",
        next_equivalent: 49,
    },
    LangEntry {
        str: "bo",
        next_equivalent: 425,
    },
    LangEntry {
        str: "br",
        next_equivalent: 60,
    },
    LangEntry {
        str: "bs",
        next_equivalent: 58,
    },
    LangEntry {
        str: "ca",
        next_equivalent: 70,
    },
    LangEntry {
        str: "ce",
        next_equivalent: 76,
    },
    LangEntry {
        str: "ch",
        next_equivalent: 74,
    },
    LangEntry {
        str: "co",
        next_equivalent: 91,
    },
    LangEntry {
        str: "cr",
        next_equivalent: 95,
    },
    LangEntry {
        str: "cs",
        next_equivalent: 100,
    },
    LangEntry {
        str: "cu",
        next_equivalent: 85,
    },
    LangEntry {
        str: "cv",
        next_equivalent: 86,
    },
    LangEntry {
        str: "cy",
        next_equivalent: 464,
    },
    LangEntry {
        str: "da",
        next_equivalent: 102,
    },
    LangEntry {
        str: "de",
        next_equivalent: 149,
    },
    LangEntry {
        str: "dv",
        next_equivalent: 109,
    },
    LangEntry {
        str: "dz",
        next_equivalent: 117,
    },
    LangEntry {
        str: "ee",
        next_equivalent: 126,
    },
    LangEntry {
        str: "el",
        next_equivalent: 163,
    },
    LangEntry {
        str: "en",
        next_equivalent: 122,
    },
    LangEntry {
        str: "eo",
        next_equivalent: 124,
    },
    LangEntry {
        str: "es",
        next_equivalent: 399,
    },
    LangEntry {
        str: "et",
        next_equivalent: 125,
    },
    LangEntry {
        str: "eu",
        next_equivalent: 43,
    },
    LangEntry {
        str: "fa",
        next_equivalent: 341,
    },
    LangEntry {
        str: "ff",
        next_equivalent: 142,
    },
    LangEntry {
        str: "fi",
        next_equivalent: 133,
    },
    LangEntry {
        str: "fj",
        next_equivalent: 131,
    },
    LangEntry {
        str: "fo",
        next_equivalent: 129,
    },
    LangEntry {
        str: "fr",
        next_equivalent: 136,
    },
    LangEntry {
        str: "fy",
        next_equivalent: 141,
    },
    LangEntry {
        str: "ga",
        next_equivalent: 153,
    },
    LangEntry {
        str: "gd",
        next_equivalent: 152,
    },
    LangEntry {
        str: "gl",
        next_equivalent: 154,
    },
    LangEntry {
        str: "gn",
        next_equivalent: 164,
    },
    LangEntry {
        str: "gu",
        next_equivalent: 166,
    },
    LangEntry {
        str: "gv",
        next_equivalent: 155,
    },
    LangEntry {
        str: "ha",
        next_equivalent: 170,
    },
    LangEntry {
        str: "he",
        next_equivalent: 172,
    },
    LangEntry {
        str: "hi",
        next_equivalent: 176,
    },
    LangEntry {
        str: "ho",
        next_equivalent: 179,
    },
    LangEntry {
        str: "hr",
        next_equivalent: 180,
    },
    LangEntry {
        str: "ht",
        next_equivalent: 169,
    },
    LangEntry {
        str: "hu",
        next_equivalent: 182,
    },
    LangEntry {
        str: "hy",
        next_equivalent: 23,
    },
    LangEntry {
        str: "hz",
        next_equivalent: 173,
    },
    LangEntry {
        str: "ia",
        next_equivalent: 193,
    },
    LangEntry {
        str: "id",
        next_equivalent: 195,
    },
    LangEntry {
        str: "ie",
        next_equivalent: 191,
    },
    LangEntry {
        str: "ig",
        next_equivalent: 185,
    },
    LangEntry {
        str: "ii",
        next_equivalent: 188,
    },
    LangEntry {
        str: "ik",
        next_equivalent: 198,
    },
    LangEntry {
        str: "io",
        next_equivalent: 187,
    },
    LangEntry {
        str: "is",
        next_equivalent: 186,
    },
    LangEntry {
        str: "it",
        next_equivalent: 201,
    },
    LangEntry {
        str: "iu",
        next_equivalent: 190,
    },
    LangEntry {
        str: "ja",
        next_equivalent: 204,
    },
    LangEntry {
        str: "jv",
        next_equivalent: 202,
    },
    LangEntry {
        str: "ka",
        next_equivalent: 148,
    },
    LangEntry {
        str: "kg",
        next_equivalent: 229,
    },
    LangEntry {
        str: "ki",
        next_equivalent: 223,
    },
    LangEntry {
        str: "kj",
        next_equivalent: 237,
    },
    LangEntry {
        str: "kk",
        next_equivalent: 217,
    },
    LangEntry {
        str: "kl",
        next_equivalent: 210,
    },
    LangEntry {
        str: "km",
        next_equivalent: 221,
    },
    LangEntry {
        str: "kn",
        next_equivalent: 212,
    },
    LangEntry {
        str: "ko",
        next_equivalent: 230,
    },
    LangEntry {
        str: "kr",
        next_equivalent: 215,
    },
    LangEntry {
        str: "ks",
        next_equivalent: 214,
    },
    LangEntry {
        str: "ku",
        next_equivalent: 239,
    },
    LangEntry {
        str: "kv",
        next_equivalent: 228,
    },
    LangEntry {
        str: "kw",
        next_equivalent: 90,
    },
    LangEntry {
        str: "ky",
        next_equivalent: 225,
    },
    LangEntry {
        str: "la",
        next_equivalent: 245,
    },
    LangEntry {
        str: "lb",
        next_equivalent: 253,
    },
    LangEntry {
        str: "lg",
        next_equivalent: 256,
    },
    LangEntry {
        str: "li",
        next_equivalent: 248,
    },
    LangEntry {
        str: "ln",
        next_equivalent: 249,
    },
    LangEntry {
        str: "lo",
        next_equivalent: 244,
    },
    LangEntry {
        str: "lt",
        next_equivalent: 250,
    },
    LangEntry {
        str: "lu",
        next_equivalent: 255,
    },
    LangEntry {
        str: "lv",
        next_equivalent: 246,
    },
    LangEntry {
        str: "mg",
        next_equivalent: 282,
    },
    LangEntry {
        str: "mh",
        next_equivalent: 264,
    },
    LangEntry {
        str: "mi",
        next_equivalent: 269,
    },
    LangEntry {
        str: "mk",
        next_equivalent: 261,
    },
    LangEntry {
        str: "ml",
        next_equivalent: 267,
    },
    LangEntry {
        str: "mn",
        next_equivalent: 288,
    },
    LangEntry {
        str: "mr",
        next_equivalent: 271,
    },
    LangEntry {
        str: "ms",
        next_equivalent: 273,
    },
    LangEntry {
        str: "mt",
        next_equivalent: 283,
    },
    LangEntry {
        str: "my",
        next_equivalent: 65,
    },
    LangEntry {
        str: "na",
        next_equivalent: 300,
    },
    LangEntry {
        str: "nb",
        next_equivalent: 312,
    },
    LangEntry {
        str: "nd",
        next_equivalent: 303,
    },
    LangEntry {
        str: "ne",
        next_equivalent: 306,
    },
    LangEntry {
        str: "ng",
        next_equivalent: 304,
    },
    LangEntry {
        str: "nl",
        next_equivalent: 115,
    },
    LangEntry {
        str: "nn",
        next_equivalent: 311,
    },
    LangEntry {
        str: "no",
        next_equivalent: 315,
    },
    LangEntry {
        str: "nr",
        next_equivalent: 302,
    },
    LangEntry {
        str: "nv",
        next_equivalent: 301,
    },
    LangEntry {
        str: "ny",
        next_equivalent: 320,
    },
    LangEntry {
        str: "oc",
        next_equivalent: 325,
    },
    LangEntry {
        str: "oj",
        next_equivalent: 326,
    },
    LangEntry {
        str: "om",
        next_equivalent: 328,
    },
    LangEntry {
        str: "or",
        next_equivalent: 327,
    },
    LangEntry {
        str: "os",
        next_equivalent: 330,
    },
    LangEntry {
        str: "pa",
        next_equivalent: 337,
    },
    LangEntry {
        str: "pi",
        next_equivalent: 344,
    },
    LangEntry {
        str: "pl",
        next_equivalent: 345,
    },
    LangEntry {
        str: "ps",
        next_equivalent: 350,
    },
    LangEntry {
        str: "pt",
        next_equivalent: 347,
    },
    LangEntry {
        str: "qu",
        next_equivalent: 351,
    },
    LangEntry {
        str: "rm",
        next_equivalent: 356,
    },
    LangEntry {
        str: "rn",
        next_equivalent: 359,
    },
    LangEntry {
        str: "ro",
        next_equivalent: 358,
    },
    LangEntry {
        str: "ru",
        next_equivalent: 361,
    },
    LangEntry {
        str: "rw",
        next_equivalent: 224,
    },
    LangEntry {
        str: "sa",
        next_equivalent: 368,
    },
    LangEntry {
        str: "sc",
        next_equivalent: 400,
    },
    LangEntry {
        str: "sd",
        next_equivalent: 393,
    },
    LangEntry {
        str: "se",
        next_equivalent: 386,
    },
    LangEntry {
        str: "sg",
        next_equivalent: 363,
    },
    LangEntry {
        str: "si",
        next_equivalent: 379,
    },
    LangEntry {
        str: "sk",
        next_equivalent: 383,
    },
    LangEntry {
        str: "sl",
        next_equivalent: 384,
    },
    LangEntry {
        str: "sm",
        next_equivalent: 390,
    },
    LangEntry {
        str: "sn",
        next_equivalent: 392,
    },
    LangEntry {
        str: "so",
        next_equivalent: 396,
    },
    LangEntry {
        str: "sq",
        next_equivalent: 12,
    },
    LangEntry {
        str: "sr",
        next_equivalent: 402,
    },
    LangEntry {
        str: "ss",
        next_equivalent: 405,
    },
    LangEntry {
        str: "st",
        next_equivalent: 398,
    },
    LangEntry {
        str: "su",
        next_equivalent: 407,
    },
    LangEntry {
        str: "sv",
        next_equivalent: 411,
    },
    LangEntry {
        str: "sw",
        next_equivalent: 410,
    },
    LangEntry {
        str: "ta",
        next_equivalent: 416,
    },
    LangEntry {
        str: "te",
        next_equivalent: 418,
    },
    LangEntry {
        str: "tg",
        next_equivalent: 422,
    },
    LangEntry {
        str: "th",
        next_equivalent: 424,
    },
    LangEntry {
        str: "ti",
        next_equivalent: 427,
    },
    LangEntry {
        str: "tk",
        next_equivalent: 439,
    },
    LangEntry {
        str: "tl",
        next_equivalent: 423,
    },
    LangEntry {
        str: "tn",
        next_equivalent: 437,
    },
    LangEntry {
        str: "to",
        next_equivalent: 434,
    },
    LangEntry {
        str: "tr",
        next_equivalent: 442,
    },
    LangEntry {
        str: "ts",
        next_equivalent: 438,
    },
    LangEntry {
        str: "tt",
        next_equivalent: 417,
    },
    LangEntry {
        str: "tw",
        next_equivalent: 445,
    },
    LangEntry {
        str: "ty",
        next_equivalent: 414,
    },
    LangEntry {
        str: "ug",
        next_equivalent: 449,
    },
    LangEntry {
        str: "uk",
        next_equivalent: 450,
    },
    LangEntry {
        str: "ur",
        next_equivalent: 453,
    },
    LangEntry {
        str: "uz",
        next_equivalent: 454,
    },
    LangEntry {
        str: "ve",
        next_equivalent: 456,
    },
    LangEntry {
        str: "vi",
        next_equivalent: 457,
    },
    LangEntry {
        str: "vo",
        next_equivalent: 458,
    },
    LangEntry {
        str: "wa",
        next_equivalent: 466,
    },
    LangEntry {
        str: "wo",
        next_equivalent: 467,
    },
    LangEntry {
        str: "xh",
        next_equivalent: 469,
    },
    LangEntry {
        str: "yi",
        next_equivalent: 472,
    },
    LangEntry {
        str: "yo",
        next_equivalent: 473,
    },
    LangEntry {
        str: "za",
        next_equivalent: 478,
    },
    LangEntry {
        str: "zh",
        next_equivalent: 78,
    },
    LangEntry {
        str: "zu",
        next_equivalent: 480,
    },
    LangEntry {
        str: "in",
        next_equivalent: 195,
    },
    LangEntry {
        str: "iw",
        next_equivalent: 172,
    },
    LangEntry {
        str: "ji",
        next_equivalent: 472,
    },
    LangEntry {
        str: "jw",
        next_equivalent: 202,
    },
    LangEntry {
        str: "mo",
        next_equivalent: 358,
    },
    LangEntry {
        str: "sh",
        next_equivalent: 693,
    },
];

/// C `strcmp(lhs, entry->str)` ordering: byte-lexicographic on the
/// UTF-8/ASCII code, positive when `lhs` sorts after `rhs`.
fn lang_table_compare(lhs: &str, rhs: &LangEntry) -> i32 {
    match lhs.as_bytes().cmp(rhs.str.as_bytes()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

/// `bsearch()` over one codespace section of [`LANG_TABLE`].
fn bsearch_section(lang: &str, section: usize) -> Option<usize> {
    let base = LANG_TABLE_OFFSETS[section] as usize;
    let mut n = LANG_TABLE_COUNTS[section] as usize;
    let mut lo = 0usize;
    while n > 0 {
        let half = n / 2;
        let mid = lo + half;
        let cmp = lang_table_compare(lang, &LANG_TABLE[base + mid]);
        if cmp == 0 {
            return Some(base + mid);
        }
        if cmp > 0 {
            lo = mid + 1;
            n -= half + 1;
        } else {
            n = half;
        }
    }
    None
}

/// `ff_convert_lang_to()`: find `lang` and walk at most three
/// `next_equivalent` links until the entry lies in the target codespace.
/// ISO 639-2/T falls back to ISO 639-2/B.
#[must_use]
pub fn ff_convert_lang_to(lang: &str, target_codespace: usize) -> Option<&'static str> {
    let nb_codespaces = LANG_TABLE_COUNTS.len();
    if target_codespace >= nb_codespaces {
        return None;
    }
    let mut entry: Option<usize> = None;
    for i in 0..nb_codespaces {
        if entry.is_none() {
            entry = bsearch_section(lang, i);
        }
    }
    let mut idx = entry?;
    for _ in 0..nb_codespaces {
        let start = LANG_TABLE_OFFSETS[target_codespace] as usize;
        let end = start + LANG_TABLE_COUNTS[target_codespace] as usize;
        if idx >= start && idx < end {
            return Some(LANG_TABLE[idx].str);
        }
        idx = LANG_TABLE[idx].next_equivalent as usize;
    }
    if target_codespace == AV_LANG_ISO639_2_TERM {
        return ff_convert_lang_to(lang, AV_LANG_ISO639_2_BIBL);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso639_roundtrips() {
        // ISO 639-1 -> bibliographic code, already-bibliographic stays.
        assert_eq!(ff_convert_lang_to("en", AV_LANG_ISO639_2_BIBL), Some("eng"));
        assert_eq!(ff_convert_lang_to("fr", AV_LANG_ISO639_2_BIBL), Some("fre"));
        assert_eq!(
            ff_convert_lang_to("eng", AV_LANG_ISO639_2_BIBL),
            Some("eng")
        );
        // Terminology code for French, with the BIBL fallback path.
        assert_eq!(
            ff_convert_lang_to("fre", AV_LANG_ISO639_2_TERM),
            Some("fra")
        );
        assert_eq!(ff_convert_lang_to("fr", AV_LANG_ISO639_2_TERM), Some("fra"));
        // Unknown / invalid input.
        assert_eq!(ff_convert_lang_to("zz", AV_LANG_ISO639_2_BIBL), None);
        assert_eq!(ff_convert_lang_to("", AV_LANG_ISO639_2_BIBL), None);
        assert_eq!(ff_convert_lang_to("en", 3), None);
    }
}
