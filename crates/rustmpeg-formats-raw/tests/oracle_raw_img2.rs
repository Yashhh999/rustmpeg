//! Differential oracle tests for [`rustmpeg_formats_raw::img2`] — the
//! extension -> AVCodecID tag table and lookup helpers ported 1:1 from
//! upstream `libavformat/img2.c` (FFmpeg release/9.1, commit 08fe207).
//!
//! # Oracle
//!
//! `tests/img2/img2_oracle.c` compiles the *verbatim* release/9.1
//! `libavformat/img2.c` (FFmpeg source tree `/home/vscode/ffmpeg9`,
//! `RELEASE` = 9.1, `FFMPEG_VERSION` = "08fe207") with
//! `gcc -O2 -fwrapv` and links the static `libavutil` for
//! `av_strcasecmp`. It dumps, deterministically:
//!
//! * `TAG <id> <str>` — every row of `ff_img_tags[]` in source order,
//! * `TERM <id> <str>` — the terminating `{ AV_CODEC_ID_NONE, "" }` row,
//! * `GUESS <hex> <id>` — `ff_guess_image2_codec()` over 214 filenames:
//!   every extension in the table, case variants, structural edge cases
//!   (no dot, leading/trailing/repeated dots, dots inside directory
//!   parts), non-ASCII bytes, a 200-byte name, 11/12-char extensions and
//!   duplicate-extension precedence,
//! * `SC <hexa> <hexb> <r>` — `av_strcasecmp()` over 45 byte pairs:
//!   ASCII case folding, prefix/suffix relations, embedded NULs (C-string
//!   stop) and high bytes (`>= 0x80` compare by value).
//!
//! The captured stdout is committed as `tests/img2/img2_oracle.txt`; this
//! test only replays it — no C compiler or ffmpeg is invoked at test time.
//!
//! # Upstream traps covered
//!
//! * `strrchr(str, '.')` takes the *last* dot of the whole path, so
//!   `dir.d/file` looks up the extension `d/file` (no match) while
//!   `dir.d/file.png` matches `png`.
//! * `av_strcasecmp` folds only ASCII `A`..`Z` (`c ^= 0x20`); bytes
//!   `>= 0x80` compare by value, so `\xc0` != `\xe0` and `\xff` != `A`.
//! * Duplicate extensions resolve to the *first* table row: `pic` is
//!   `AV_CODEC_ID_QDRAW` (58), never `AV_CODEC_ID_PICTOR` (140).
//! * The `{ AV_CODEC_ID_NONE, "" }` terminator is never compared
//!   (`while (tags->id)`), so an empty extension matches nothing.
//! * `av_strcasecmp` is a C-string compare: an embedded NUL stops the
//!   scan (`"a\0b"` equals `"a"`), and the result is `uint8_t`
//!   subtraction widened to `int`.
//!
//! # Limits
//!
//! * `ff_guess_image2_codec` receives `const char *` upstream, so the C
//!   oracle cannot exercise filenames with embedded NULs; the Rust
//!   C-string truncation is pinned by a separate (non-oracle) test.
//! * The upstream `LENGTH_CHECK` static_assert is compile-time only; the
//!   Rust port mirrors it with a const assertion in `img2.rs`, so a tag
//!   longer than `char str[12]` fails to build rather than to test.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_panics_doc,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

/// The compiled-C transcript (`TAG` / `TERM` / `GUESS` / `SC` records).
const ORACLE: &str = include_str!(concat!("img2/img2_oracle.txt"));

/// Rows dumped before the `{ AV_CODEC_ID_NONE, "" }` terminator.
const TAG_ROWS: usize = 70;
/// `ff_guess_image2_codec` cases in the transcript.
const GUESS_CASES: usize = 214;
/// `av_strcasecmp` cases in the transcript.
const SC_CASES: usize = 45;

/// One parsed transcript record.
enum Record {
    /// `TAG <id> <str>`: one `ff_img_tags[]` row, in source order.
    Tag { id: i32, s: String },
    /// `TERM <id> <str>`: the terminating row.
    Term { id: i32, s: String },
    /// `GUESS <hex-filename> <id>`.
    Guess { filename: Vec<u8>, id: i32 },
    /// `SC <hex-a> <hex-b> <result>`.
    Sc { a: Vec<u8>, b: Vec<u8>, r: i32 },
}

fn hex_to_bytes(hex: &str) -> Vec<u8> {
    if hex.is_empty() {
        return Vec::new();
    }
    assert_eq!(hex.len() % 2, 0, "odd hex length: {hex:?}");
    (0..hex.len() / 2)
        .map(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
                .unwrap_or_else(|e| panic!("{hex:?}: {e}"))
        })
        .collect()
}

fn parse_oracle() -> Vec<Record> {
    ORACLE
        .lines()
        .enumerate()
        .map(|(lineno, line)| {
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.is_empty() {
                panic!("line {lineno}: empty record");
            }
            match fields[0] {
                "TAG" | "TERM" => {
                    assert_eq!(fields.len(), 3, "line {lineno}: {line:?}");
                    let id: i32 = fields[1]
                        .parse()
                        .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
                    let s = fields[2].to_string();
                    if fields[0] == "TAG" {
                        Record::Tag { id, s }
                    } else {
                        Record::Term { id, s }
                    }
                }
                "GUESS" => {
                    assert_eq!(fields.len(), 3, "line {lineno}: {line:?}");
                    let id: i32 = fields[2]
                        .parse()
                        .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
                    Record::Guess {
                        filename: hex_to_bytes(fields[1]),
                        id,
                    }
                }
                "SC" => {
                    assert_eq!(fields.len(), 4, "line {lineno}: {line:?}");
                    let r: i32 = fields[3]
                        .parse()
                        .unwrap_or_else(|e| panic!("line {lineno}: {e}"));
                    Record::Sc {
                        a: hex_to_bytes(fields[1]),
                        b: hex_to_bytes(fields[2]),
                        r,
                    }
                }
                other => panic!("line {lineno}: unknown record type {other:?}"),
            }
        })
        .collect()
}

/// Every `ff_img_tags[]` row (id + string, source order) plus the
/// `{ AV_CODEC_ID_NONE, "" }` terminator must match the verbatim C dump.
#[test]
fn oracle_ff_img_tags_matches_c() {
    let records = parse_oracle();
    let tags = rustmpeg_formats_raw::img2::FF_IMG_TAGS;
    let mut n = 0usize;
    let mut terminator = false;
    for rec in &records {
        match rec {
            Record::Tag { id, s } => {
                let row = tags
                    .get(n)
                    .unwrap_or_else(|| panic!("row {n}: Rust table shorter than C"));
                assert_eq!(row.id, *id, "row {n} ({s})");
                assert_eq!(row.str, s.as_str(), "row {n}");
                n += 1;
            }
            Record::Term { id, s } => {
                assert!(!terminator, "duplicate TERM record");
                assert_eq!(*id, 0, "terminator id must be AV_CODEC_ID_NONE");
                assert_eq!(s.as_str(), "", "terminator str must be empty");
                let row = tags
                    .get(n)
                    .unwrap_or_else(|| panic!("row {n}: missing terminator row"));
                assert_eq!(row.id, 0, "row {n}");
                assert_eq!(row.str, "", "row {n}");
                assert_eq!(tags.len(), n + 1, "Rust table must end at the terminator");
                terminator = true;
            }
            Record::Guess { .. } | Record::Sc { .. } => {}
        }
    }
    assert!(terminator, "no TERM record in transcript");
    assert_eq!(n, TAG_ROWS, "TAG row count");
}

/// `ff_guess_image2_codec` must reproduce the C results for all 214
/// filenames (hex-encoded in the transcript).
#[test]
fn oracle_ff_guess_image2_codec_matches_c() {
    let records = parse_oracle();
    let mut n = 0usize;
    let mut nonzero = 0usize;
    for rec in &records {
        if let Record::Guess { filename, id } = rec {
            let got = rustmpeg_formats_raw::img2::ff_guess_image2_codec(filename);
            assert_eq!(got, *id, "filename {:02x?}", filename);
            if *id != 0 {
                nonzero += 1;
            }
            n += 1;
        }
    }
    assert_eq!(n, GUESS_CASES, "GUESS case count");
    // The corpus must actually exercise the table, otherwise an
    // always-NONE port would pass.
    assert!(nonzero > 100, "only {nonzero} non-NONE guesses");
}

/// `av_strcasecmp` must reproduce the C results for all 45 byte pairs.
#[test]
fn oracle_av_strcasecmp_matches_c() {
    let records = parse_oracle();
    let mut n = 0usize;
    for rec in &records {
        if let Record::Sc { a, b, r } = rec {
            let got = rustmpeg_formats_raw::img2::av_strcasecmp(a, b);
            assert_eq!(got, *r, "av_strcasecmp({a:02x?}, {b:02x?})");
            n += 1;
        }
    }
    assert_eq!(n, SC_CASES, "SC case count");
}

/// C-string semantics of the ported API (not oracle-replayable: C cannot
/// pass an embedded NUL through a `const char *` argument). The
/// expectations follow from the ported algorithms and upstream C
/// semantics.
#[test]
fn nul_terminates_filename_and_strcasecmp() {
    // ff_guess_image2_codec: the first NUL terminates the filename.
    assert_eq!(
        rustmpeg_formats_raw::img2::ff_guess_image2_codec(b"file.png\0junk"),
        61, // AV_CODEC_ID_PNG
    );
    assert_eq!(
        rustmpeg_formats_raw::img2::ff_guess_image2_codec(b"file\0.png"),
        0, // AV_CODEC_ID_NONE: no dot before the NUL
    );
    // av_strcasecmp: an embedded NUL stops the scan in either string.
    assert_eq!(rustmpeg_formats_raw::img2::av_strcasecmp(b"a\0b", b"a"), 0);
    assert_eq!(rustmpeg_formats_raw::img2::av_strcasecmp(b"a", b"a\0b"), 0);
    assert_eq!(
        rustmpeg_formats_raw::img2::av_strcasecmp(b"a\0b", b"ab"),
        -98
    );
    assert_eq!(
        rustmpeg_formats_raw::img2::av_strcasecmp(b"ab", b"a\0b"),
        98
    );
}
