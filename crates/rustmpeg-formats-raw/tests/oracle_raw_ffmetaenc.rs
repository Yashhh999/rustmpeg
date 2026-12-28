//! Byte-exact oracle test for the FFmetadata muxer (`ffmetaenc.c`,
//! `FFmpeg` release/9.1).
//!
//! # Oracle
//!
//! The reference bytes were produced by a `gcc -O2 -fwrapv` build of the
//! *verbatim* `libavformat/ffmetaenc.c` against minimal stub headers
//! (`tests/ffmetaenc/harness/`), driven by `harness.c`, which hand-builds
//! the `AVFormatContext` state and dumps the exact output of
//! `ff_ffmetadata_muxer.write_header` / `write_packet` / `write_trailer`
//! plus the three return codes:
//!
//! ```text
//! cd tests/ffmetaenc/harness
//! gcc -O2 -fwrapv -I. ffmetaenc.c harness.c -o harness
//! ./harness ..
//! ```
//!
//! `tests/ffmetaenc/<name>.ffmeta` is the raw muxer output and
//! `tests/ffmetaenc/retcodes.txt` holds `<name> <header> <packet> <trailer>
//! <len>` per scenario.
//!
//! The stub harness was cross-validated two ways against real FFmpeg 9.1:
//!
//! * a second harness linked against the release/9.1 static libraries
//!   (`/home/vscode/ffmpeg9-inst/lib/libavformat.a`) drives the muxer through
//!   the public API (`avformat_alloc_output_context2` +
//!   `avformat_write_header` + `av_write_trailer`, with
//!   `AVFMT_FLAG_BITEXACT` to suppress init_muxer's `encoder=Lavf...` tag).
//!   All seven scenarios it can express (everything except the embedded-NUL
//!   one, which `av_dict_set`'s `av_strdup` cannot represent) are
//!   byte-identical to the stub harness;
//! * the live ffmpeg 9.1 CLI (`ffmpeg -f lavfi -i sine -metadata ... -f
//!   ffmetadata` and a ffmetadata -> ffmetadata remux) matches the
//!   format/chapter paths (it adds its own `encoder` tag and never emits
//!   `[STREAM]` sections for `AVFMT_NOSTREAMS` muxers).
//!
//! This test replays every scenario through
//! [`rustmpeg_formats_raw::ffmetaenc::FfmetaMuxer`] and compares the bytes
//! and return codes.  Tests never invoke C or ffmpeg.
//!
//! # Coverage
//!
//! * Empty context (header only).
//! * Format metadata: every escapable byte (`#`, `;`, `=`, `\`, `\n`),
//!   non-escapable controls (`\r`, `\t`), empty key/value, multi-byte UTF-8,
//!   leading/trailing spaces.
//! * Streams: `NULL` metadata, empty dictionary, populated dictionary.
//! * Chapters: `time_base` extremes (`1/1000`, `1/1000000000`, `-1/2`,
//!   `0/0`, `1001/30000`), `start`/`end` at `INT64_MIN`/`INT64_MAX` and
//!   `AV_NOPTS_VALUE`, empty/populated metadata.
//! * Everything at once (streams are written before chapters).
//! * `write_packet` between header and trailer (no-op).
//! * Embedded NUL bytes in keys/values (C-string truncation).
//! * Multi-byte UTF-8 keys/values (byte-wise passthrough).

use rustmpeg_format_core::avformat::AVChapter;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_raw::ffmetaenc::{
    FfmetaMuxer, write_escape_str, write_tags, write_tags_pairs,
};
use rustmpeg_formats_raw::ffmetadec::FfmetaDemuxer;
use rustmpeg_util::{AVDictionary, AVPacket, AVRational, av_dict_set};

// ---------------------------------------------------------------------------
// Scenario builders (mirror harness.c exactly)
// ---------------------------------------------------------------------------

/// 0: completely empty context.
fn build_empty(_ctx: &mut AVFormatContext) {}

/// 1: format metadata exercising every escapable character and friends.
fn build_fmt_tags(ctx: &mut AVFormatContext) {
    let mut d: Option<AVDictionary> = None;
    for (k, v) in [
        ("title", "Hello World"),
        ("artist", "a#b;c=d\\e\nf"),
        ("empty", ""),
        ("", "v"),
        ("utf8", "h\u{e9}llo\u{2014}w\u{f6}rld \u{2713}"),
        ("cr", "a\rb"),
        ("tab", "a\tb"),
        ("backslash", "\\\\"),
        ("semi", ";"),
        ("hash", "#"),
        ("eq", "="),
        ("nl", "\n"),
        ("spaces", "  leading and trailing  "),
    ] {
        av_dict_set(&mut d, Some(k), Some(v), 0);
    }
    ctx.metadata = d;
}

/// 2: streams: no metadata / empty dictionary / populated dictionary.
fn build_streams(ctx: &mut AVFormatContext) {
    ctx.new_stream(); // no metadata (NULL)
    ctx.new_stream(); // empty dictionary
    let st = ctx.new_stream();
    st.metadata.push(("id".to_string(), "1".to_string()));
    st.metadata.push(("language".to_string(), "eng".to_string()));
    st.metadata.push(("title".to_string(), "stream #3".to_string()));
}

/// 3: chapters: time_base/start/end extremes and metadata.
fn build_chapters(ctx: &mut AVFormatContext) {
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(1, 1000),
        start: 0,
        end: 500,
        metadata: vec![("title".to_string(), "Chapter 1".to_string())],
        ..Default::default()
    });
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(1, 1_000_000_000),
        start: -100,
        end: i64::MAX,
        ..Default::default()
    });
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(-1, 2),
        start: i64::MIN,
        end: 0,
        ..Default::default()
    });
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(0, 0),
        start: 0,
        end: i64::MIN, // AV_NOPTS_VALUE
        metadata: vec![("a".to_string(), "b".to_string())],
        ..Default::default()
    });
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(1001, 30000),
        start: 123456789012345,
        end: -987654321098765,
        ..Default::default()
    });
}

/// 4: everything at once (streams are written before chapters).
fn build_all(ctx: &mut AVFormatContext) {
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("title"), Some("All"), 0);
    av_dict_set(&mut d, Some("comment"), Some("x#y;z=w\\v\nu"), 0);
    ctx.metadata = d;

    let st = ctx.new_stream();
    st.metadata.push(("id".to_string(), "0".to_string()));
    ctx.new_stream();

    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(1, 1000),
        start: 0,
        end: 1000,
        metadata: vec![("title".to_string(), "C1".to_string())],
        ..Default::default()
    });
    ctx.chapters.push(AVChapter {
        time_base: AVRational::new(1001, 30000),
        start: -5,
        end: 123456789,
        ..Default::default()
    });
}

/// 5: write_packet is called between header and trailer.
fn build_packet(ctx: &mut AVFormatContext) {
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("title"), Some("packet"), 0);
    ctx.metadata = d;
}

/// 6: embedded NUL bytes in keys/values (C strings stop at the NUL).
fn build_nul(ctx: &mut AVFormatContext) {
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("k\0y"), Some("v"), 0);
    av_dict_set(&mut d, Some("n"), Some("a\0b"), 0);
    av_dict_set(&mut d, Some("after"), Some("z"), 0);
    ctx.metadata = d;
}

/// 7: multi-byte UTF-8 (every byte >= 0x80 passes through unescaped).
fn build_utf8(ctx: &mut AVFormatContext) {
    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("\u{1f600}"), Some("emoji key"), 0);
    av_dict_set(&mut d, Some("key"), Some("\u{e9}\u{20ac}\u{2028}"), 0);
    av_dict_set(&mut d, Some("\u{e9}"), Some("\u{e9}"), 0);
    ctx.metadata = d;
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    /// Raw expected muxer output.
    fixture: &'static str,
    /// Builds the AVFormatContext state (mirrors harness.c).
    build: fn(&mut AVFormatContext),
    /// Whether `write_packet` is called between header and trailer.
    with_packet: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "empty",
        fixture: "tests/ffmetaenc/empty.ffmeta",
        build: build_empty,
        with_packet: false,
    },
    Fixture {
        name: "fmt_tags",
        fixture: "tests/ffmetaenc/fmt_tags.ffmeta",
        build: build_fmt_tags,
        with_packet: false,
    },
    Fixture {
        name: "streams",
        fixture: "tests/ffmetaenc/streams.ffmeta",
        build: build_streams,
        with_packet: false,
    },
    Fixture {
        name: "chapters",
        fixture: "tests/ffmetaenc/chapters.ffmeta",
        build: build_chapters,
        with_packet: false,
    },
    Fixture {
        name: "all",
        fixture: "tests/ffmetaenc/all.ffmeta",
        build: build_all,
        with_packet: false,
    },
    Fixture {
        name: "packet",
        fixture: "tests/ffmetaenc/packet.ffmeta",
        build: build_packet,
        with_packet: true,
    },
    Fixture {
        name: "nul",
        fixture: "tests/ffmetaenc/nul.ffmeta",
        build: build_nul,
        with_packet: false,
    },
    Fixture {
        name: "utf8",
        fixture: "tests/ffmetaenc/utf8.ffmeta",
        build: build_utf8,
        with_packet: false,
    },
];

/// Parse `retcodes.txt`: `<name> <header> <packet> <trailer> <len>`.
fn load_retcodes(path: &str) -> Vec<(String, i32, i32, i32, usize)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let name = it.next().unwrap_or_else(|| panic!("{path}: empty line"));
        let rh = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing header rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let rp = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing packet rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let rt = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing trailer rc"))
            .parse::<i32>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        let len = it.next().unwrap_or_else(|| panic!("{path}: {name}: missing len"))
            .parse::<usize>().unwrap_or_else(|e| panic!("{path}: {name}: {e}"));
        out.push((name.to_string(), rh, rp, rt, len));
    }
    out
}

/// Run one scenario through the Rust muxer, returning the output bytes and
/// the three return codes as `i32` (0 on success).
fn run_muxer(f: &Fixture) -> (Vec<u8>, i32, i32, i32) {
    let mut ctx = AVFormatContext::new(f.name);
    (f.build)(&mut ctx);

    let mut mux = FfmetaMuxer::new();
    let mut out = MemoryIo::new_writable();
    let rh = match mux.write_header(&mut ctx, &mut out) {
        Ok(()) => 0,
        Err(e) => e,
    };
    let rp = if f.with_packet {
        match mux.write_packet(&mut ctx, &mut out, &AVPacket::new(&[])) {
            Ok(()) => 0,
            Err(e) => e,
        }
    } else {
        0
    };
    let rt = match mux.write_trailer(&mut ctx, &mut out) {
        Ok(()) => 0,
        Err(e) => e,
    };
    (out.into_bytes(), rh, rp, rt)
}

#[test]
fn oracle_ffmetaenc_byte_identical() {
    let retcodes = load_retcodes("tests/ffmetaenc/retcodes.txt");
    for f in FIXTURES {
        let (bytes, rh, rp, rt) = run_muxer(f);

        let expected =
            std::fs::read(f.fixture).unwrap_or_else(|e| panic!("{}: {e}", f.fixture));
        assert_eq!(bytes, expected, "{}: mux output", f.name);

        let (_, rh_exp, rp_exp, rt_exp, len) = retcodes
            .iter()
            .find(|(name, ..)| name == f.name)
            .unwrap_or_else(|| panic!("{}: missing from retcodes.txt", f.name));
        assert_eq!((rh, rp, rt), (*rh_exp, *rp_exp, *rt_exp), "{}: return codes", f.name);
        assert_eq!(bytes.len(), *len, "{}: fixture length", f.name);
    }
}

/// The muxer descriptor fields (`ff_ffmetadata_muxer.p`).
#[test]
fn ffmetaenc_descriptor() {
    let mux = FfmetaMuxer::new();
    assert_eq!(mux.name(), "ffmetadata");
    assert_eq!(mux.long_name(), "FFmpeg metadata in text");
}

/// `write_header` writes `ID_STRING` + `'1'` + `'\n'` and nothing else.
#[test]
fn ffmetaenc_header_only() {
    let mut ctx = AVFormatContext::new("hdr");
    let mut mux = FfmetaMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    assert_eq!(out.as_bytes(), b";FFMETADATA1\n");
    assert_eq!(ctx.format_name, "ffmetadata");
    assert_eq!(ctx.format_long_name, "FFmpeg metadata in text");
}

/// `write_escape_str` escapes exactly `#`, `;`, `=`, `\` and `\n`.
#[test]
fn ffmetaenc_escape_str() {
    let mut out = MemoryIo::new_writable();
    write_escape_str(&mut out, "a#b;c=d\\e\nf").unwrap();
    assert_eq!(out.as_bytes(), b"a\\#b\\;c\\=d\\\\e\\\nf");

    // \r, \t and other control bytes are NOT escaped.
    let mut out = MemoryIo::new_writable();
    write_escape_str(&mut out, "a\rb\tc\x01d").unwrap();
    assert_eq!(out.as_bytes(), b"a\rb\tc\x01d");

    // C-string semantics: an embedded NUL truncates the output.
    let mut out = MemoryIo::new_writable();
    write_escape_str(&mut out, "a\0b").unwrap();
    assert_eq!(out.as_bytes(), b"a");

    // Empty string writes nothing.
    let mut out = MemoryIo::new_writable();
    write_escape_str(&mut out, "").unwrap();
    assert!(out.as_bytes().is_empty());
}

/// `write_tags` over an `AVDictionary` (insertion order, escaping).
#[test]
fn ffmetaenc_write_tags_dict() {
    let mut out = MemoryIo::new_writable();
    write_tags(&mut out, None).unwrap();
    assert!(out.as_bytes().is_empty());

    // A non-NULL but empty dictionary also writes nothing.
    let empty = AVDictionary::default();
    write_tags(&mut out, Some(&empty)).unwrap();
    assert!(out.as_bytes().is_empty());

    let mut d: Option<AVDictionary> = None;
    av_dict_set(&mut d, Some("b"), Some("2"), 0);
    av_dict_set(&mut d, Some("a"), Some("1#1"), 0);
    av_dict_set(&mut d, Some("c"), Some(""), 0);
    write_tags(&mut out, d.as_ref()).unwrap();
    assert_eq!(out.as_bytes(), b"b=2\na=1\\#1\nc=\n");
}

/// `write_tags_pairs` over the `Vec<(String, String)>` stand-in.
#[test]
fn ffmetaenc_write_tags_pairs() {
    let mut out = MemoryIo::new_writable();
    write_tags_pairs(&mut out, &[]).unwrap();
    assert!(out.as_bytes().is_empty());

    let tags = vec![
        ("k".to_string(), "v\nw".to_string()),
        ("".to_string(), "".to_string()),
    ];
    write_tags_pairs(&mut out, &tags).unwrap();
    assert_eq!(out.as_bytes(), b"k=v\\\nw\n=\n");
}

/// Mux -> demux round-trip: the escaping is symmetric, so the metadata and
/// chapters written by [`FfmetaMuxer`] parse back identically.
#[test]
fn ffmetaenc_roundtrip_through_demuxer() {
    let mut ctx = AVFormatContext::new("all");
    build_all(&mut ctx);
    let mut mux = FfmetaMuxer::new();
    let mut out = MemoryIo::new_writable();
    mux.write_header(&mut ctx, &mut out).unwrap();
    mux.write_trailer(&mut ctx, &mut out).unwrap();
    let bytes = out.into_bytes();

    let mut demux = FfmetaDemuxer::new();
    let mut ictx = AVFormatContext::new("all");
    let mut io = MemoryIo::from_slice(&bytes);
    demux.read_header(&mut ictx, &mut io).unwrap();

    let fmt: Vec<(String, String)> = ictx
        .metadata
        .as_ref()
        .map(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(
        fmt,
        vec![
            ("title".to_string(), "All".to_string()),
            ("comment".to_string(), "x#y;z=w\\v\nu".to_string()),
        ]
    );

    assert_eq!(ictx.streams.len(), 2);
    assert_eq!(
        ictx.streams[0].metadata,
        vec![("id".to_string(), "0".to_string())]
    );
    assert!(ictx.streams[1].metadata.is_empty());

    assert_eq!(ictx.chapters.len(), 2);
    let c0 = &ictx.chapters[0];
    assert_eq!(c0.time_base, AVRational::new(1, 1000));
    assert_eq!(c0.start, 0);
    assert_eq!(c0.end, 1000);
    assert_eq!(
        c0.metadata,
        vec![("title".to_string(), "C1".to_string())]
    );
    let c1 = &ictx.chapters[1];
    assert_eq!(c1.time_base, AVRational::new(1001, 30000));
    assert_eq!(c1.start, -5);
    assert_eq!(c1.end, 123456789);
    assert!(c1.metadata.is_empty());
}
