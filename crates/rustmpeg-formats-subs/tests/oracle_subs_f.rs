//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the STL subtitle demuxer and the TTML subtitle muxer.
//!
//! Fixture bytes are embedded as hex under `tests/stl` and `tests/ttml`.
//! STL inputs were hand-written and their packets taken from:
//!
//! ```text
//! ffprobe -v error -f stl -show_streams -show_packets -show_data in.stl
//! ```
//!
//! (`-f stl` because a plain STL timestamp line also probes as VPlayer;
//! the registry tie is not a property of `stl_probe` itself, whose score is
//! asserted directly).
//!
//! TTML is mux-only upstream, so its fixtures are oracle *outputs*:
//!
//! ```text
//! ffmpeg -i in.srt -c:s ttml -f ttml out.ttml
//! ffmpeg -i in.srt -c:s ttml -metadata:s:s:0 "language=en&<>" -f ttml lang.ttml
//! ffmpeg -i in2.srt -c:s ttml -f mp4 out2.mp4
//! ffmpeg -i out2.mp4 -c copy -f ttml document.ttml   (document input)
//! ```
//!
//! The paragraph packets below are exactly the packet payloads/timestamps the
//! oracle muxer received (recovered from its `<p>` elements), and the
//! extradata is the oracle header split at the `xml:lang`/`<body>` markers;
//! the mux assertions require our output to be byte-identical to the oracle
//! file.
//!
//! `start_time` is asserted to be `AV_NOPTS_VALUE` because `stl_read_header`
//! does not set `AVStream.start_time`; ffprobe's `start_time` is derived
//! later by `avformat_find_stream_info` and is quoted per fixture.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_subs::stl::StlDemuxer;
use rustmpeg_formats_subs::ttml::{
    TtmlMuxer, TTMLENC_EXTRADATA_SIGNATURE, TTML_DEFAULT_NAMESPACING,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

/// One expected ffprobe packet.
struct Pkt {
    pts: i64,
    duration: i64,
    pos: i64,
    data: &'static [u8],
}

const fn pkt(pts: i64, duration: i64, pos: i64, data: &'static [u8]) -> Pkt {
    Pkt {
        pts,
        duration,
        pos,
        data,
    }
}

struct StlFixture {
    name: &'static str,
    hex: &'static str,
    probe: i32,
    packets: &'static [Pkt],
}

// ---------------------------------------------------------------------------
// STL (time base 1/100)
// ---------------------------------------------------------------------------

const STL: &[StlFixture] = &[
    // Unparsable lines are skipped. ffprobe start_time: 1.000000.
    StlFixture {
        name: "stl_basic.stl",
        hex: "tests/stl/basic.stl.hex",
        probe: 100,
        packets: &[
            pkt(100, 200, 22, b"Hello first"),
            pkt(350, 175, 62, b"Second line"),
            pkt(700, 299, 118, b"Third"),
        ],
    },
    // UTF-8 BOM and $/// comment lines are skipped by the probe (the BOM
    // stays in the first line for read_header, which just ignores it).
    // ffprobe start_time: 1.000000.
    StlFixture {
        name: "stl_bom_comments.stl",
        hex: "tests/stl/bom_comments.stl.hex",
        probe: 100,
        packets: &[pkt(100, 200, 33, b"With BOM")],
    },
    // CRLF, no final newline: a timestamp line without the trailing " , "
    // is rejected; a timestamp-only line queues an empty packet; the
    // duplicate event is dropped by finalize. ffprobe start_time: 1.000000.
    StlFixture {
        name: "stl_crlf_noeol.stl",
        hex: "tests/stl/crlf_noeol.stl.hex",
        probe: 100,
        packets: &[
            pkt(100, 150, 0, b"First"),
            pkt(250, 150, 35, b"Second"),
            pkt(700, 100, 98, b""),
            pkt(900, 100, 128, b"Last"),
            pkt(1100, 100, 162, b"Dup"),
        ],
    },
    // %2d accepts a sign: hh = -1 gives pts -360000. ffprobe start_time:
    // -3600.000000.
    StlFixture {
        name: "stl_negative.stl",
        hex: "tests/stl/negative.stl.hex",
        probe: 100,
        packets: &[
            pkt(-360_000, 360_100, 0, b"Negative"),
            pkt(200, 100, 37, b"Normal"),
        ],
    },
    // An embedded NUL ends the current line; the following "tail" line is
    // ignored and parsing resumes. ffprobe start_time: 1.000000.
    StlFixture {
        name: "stl_nul_midline.stl",
        hex: "tests/stl/nul_midline.stl.hex",
        probe: 100,
        packets: &[pkt(100, 100, 0, b"A"), pkt(300, 100, 35, b"B")],
    },
    // No timestamp at all: probe 0, no packets.
    StlFixture {
        name: "stl_plain.stl",
        hex: "tests/stl/plain.stl.hex",
        probe: 0,
        packets: &[],
    },
];

// ---------------------------------------------------------------------------
// TTML muxer
// ---------------------------------------------------------------------------

const TT_PARAMS: &str = concat!(
    "  xmlns=\"http://www.w3.org/ns/ttml\"\n",
    "  xmlns:ttm=\"http://www.w3.org/ns/ttml#metadata\"\n",
    "  xmlns:tts=\"http://www.w3.org/ns/ttml#styling\"\n",
    "  xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\"\n",
    "  ttp:cellResolution=\"384 288\"\n",
);

const PRE_BODY: &str = concat!(
    "  <head>\n",
    "    <layout>\n",
    "      <region xml:id=\"Default\"\n",
    "        tts:origin=\"3% 0%\"\n",
    "        tts:extent=\"97% 97%\"\n",
    "        tts:displayAlign=\"after\"\n",
    "        tts:textAlign=\"center\"\n",
    "        tts:fontSize=\"16c\"\n",
    "        tts:fontFamily=\"Arial\"\n",
    "        tts:overflow=\"visible\" />\n",
    "    </layout>\n",
    "  </head>\n",
);

fn paragraph_extradata() -> Vec<u8> {
    let mut ed = Vec::new();
    ed.extend_from_slice(TTMLENC_EXTRADATA_SIGNATURE);
    ed.extend_from_slice(TT_PARAMS.as_bytes());
    ed.push(0);
    ed.extend_from_slice(PRE_BODY.as_bytes());
    ed.push(0);
    ed
}

const PARAGRAPH_PACKETS: &[(i64, i64, &[u8])] = &[
    (
        1000,
        2000,
        b"<span region=\"Default\">Hello</span>",
    ),
    (
        4500,
        1750,
        b"<span region=\"Default\">Second &amp; line</span>",
    ),
];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

fn check_stl(f: &StlFixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut demux = StlDemuxer::new();

    assert_eq!(demux.probe(&data), f.probe, "{} probe", f.name);
    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.streams.len(), 1, "{} stream count", f.name);
    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_STL, "{} codec", f.name);
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE,
            "{} type",
            f.name
        );
        assert_eq!(st.time_base, AVRational::new(1, 100), "{} time_base", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start_time", f.name);
        assert!(st.codecpar.extradata.is_empty(), "{} extradata", f.name);
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} container start", f.name);
        assert_eq!(ctx.format_name, "stl", "{} format name", f.name);
    }

    for (i, exp) in f.packets.iter().enumerate() {
        let p = demux
            .read_packet(&mut ctx, &mut io)
            .unwrap_or_else(|e| panic!("{} pkt {i}: {e}", f.name));
        assert_eq!(p.size(), exp.data.len(), "{} pkt {i} size", f.name);
        assert_eq!(p.data(), exp.data, "{} pkt {i} data", f.name);
        assert_eq!(p.pts, exp.pts, "{} pkt {i} pts", f.name);
        assert_eq!(p.dts, exp.pts, "{} pkt {i} dts", f.name);
        assert_eq!(p.duration, exp.duration, "{} pkt {i} duration", f.name);
        assert_eq!(p.pos, exp.pos, "{} pkt {i} pos", f.name);
        assert_eq!(p.stream_index, 0, "{} pkt {i} stream", f.name);
        assert_eq!(p.flags, pkt_flag::KEY, "{} pkt {i} flags", f.name);
        assert_eq!(
            p.time_base,
            AVRational::new(0, 1),
            "{} pkt {i} time_base (never set)",
            f.name
        );
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    if let Some(first) = f.packets.first() {
        demux
            .read_seek(&mut ctx, &mut io, first.pts, false)
            .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, first.pts, "{} seek pts", f.name);
    }
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(),
        -38,
        "{} byte seek",
        f.name
    );
}

fn mux_ttml(extradata: &[u8], language: Option<&str>, packets: &[(i64, i64, &[u8])]) -> Vec<u8> {
    let mut muxer = TtmlMuxer::new();
    let mut ctx = AVFormatContext::new("out.ttml");
    let st = ctx.new_stream();
    st.codecpar = AVCodecParameters {
        codec_id: AV_CODEC_ID_TTML,
        extradata: extradata.to_vec(),
        ..Default::default()
    };
    if let Some(lang) = language {
        st.metadata.push(("language".to_string(), lang.to_string()));
    }
    let mut io = MemoryIo::new_writable();
    muxer.write_header(&mut ctx, &mut io).unwrap();
    assert_eq!(
        ctx.streams[0].time_base,
        AVRational::new(1, 1000),
        "time_base after header"
    );
    for &(pts, duration, data) in packets {
        let mut p = AVPacket::new(data);
        p.pts = pts;
        p.duration = duration;
        muxer.write_packet(&mut ctx, &mut io, &p).unwrap();
    }
    muxer.write_trailer(&mut ctx, &mut io).unwrap();
    io.into_bytes()
}

#[test]
fn oracle_stl_basic() {
    check_stl(&STL[0]);
}

#[test]
fn oracle_stl_bom_comments() {
    check_stl(&STL[1]);
}

#[test]
fn oracle_stl_crlf_noeol() {
    check_stl(&STL[2]);
}

#[test]
fn oracle_stl_negative() {
    check_stl(&STL[3]);
}

#[test]
fn oracle_stl_nul_midline() {
    check_stl(&STL[4]);
}

#[test]
fn oracle_stl_plain() {
    check_stl(&STL[5]);
}

#[test]
fn oracle_ttml_paragraph() {
    let oracle = load_hex("tests/ttml/paragraph.ttml.hex");
    let out = mux_ttml(&paragraph_extradata(), None, PARAGRAPH_PACKETS);
    assert_eq!(out, oracle);
}

#[test]
fn oracle_ttml_language_escape() {
    let oracle = load_hex("tests/ttml/lang.ttml.hex");
    let out = mux_ttml(&paragraph_extradata(), Some("en&<>"), PARAGRAPH_PACKETS);
    assert_eq!(out, oracle);
}

#[test]
fn oracle_ttml_document() {
    // Document input: the packet is the whole TTML document and extradata
    // does not carry the lavc signature (mp4 stpp extradata here).
    let document = load_hex("tests/ttml/document.ttml.hex");
    let out = mux_ttml(
        b"http://www.w3.org/ns/ttml",
        None,
        &[(0, 0, document.as_slice())],
    );
    assert_eq!(out, document);
}

/// Default namespacing is used when extradata has no additional data.
#[test]
fn ttml_default_namespacing() {
    let ed = TTMLENC_EXTRADATA_SIGNATURE.to_vec();
    let out = mux_ttml(&ed, None, &[]);
    let s = String::from_utf8(out).unwrap();
    assert!(s.starts_with("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<tt\n"));
    assert!(s.contains(TTML_DEFAULT_NAMESPACING));
    assert!(s.ends_with("    </div>\n  </body>\n</tt>\n"));
}

/// The embedded matrix must be reachable through the tables.
#[test]
fn fixture_matrix_complete() {
    assert_eq!(STL.len(), 6);
    for f in STL {
        let data = load_hex(f.hex);
        assert!(!data.is_empty(), "{}", f.name);
    }
    for path in [
        "tests/ttml/paragraph.ttml.hex",
        "tests/ttml/lang.ttml.hex",
        "tests/ttml/document.ttml.hex",
    ] {
        assert!(!load_hex(path).is_empty(), "{path}");
    }
}
