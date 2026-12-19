//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for three
//! small demuxers ported from release/9.1: lmlm4 (Linux Media Labs MPEG-4),
//! luodat (CCTV DAT) and mvr (MVR CCTV).
//!
//! Fixture bytes are embedded as hex under `tests/lmlm4`, `tests/luodat` and
//! `tests/mvr`; the matching `*.ffprobe.txt` files are real ffprobe 9.1
//! output captured at dev time by each directory's `gen_fixtures.py`
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5`,
//! with `-fflags noparse` for lmlm4/mvr so the packet list is the demuxer's
//! raw output rather than the MPEG-4/H.264 parser's, and `-f <fmt>` when the
//! probe cannot identify a negative fixture). Every fixture is demuxed by the
//! Rust port and compared field by field against that reference: stream
//! fields, packet list, packet positions, flags and payload md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * lmlm4 sets no packet timestamps or duration. ffprobe prints
//!   `pts/dts/duration` for the video packets only because
//!   `compute_pkt_fields()` fills them from the stream time base; the Rust
//!   demuxer's raw values stay at the AVPacket defaults.
//! * luodat and mvr set `pts` themselves (compared exactly); `dts` is filled
//!   downstream as `pts`, and packet duration is computed downstream.
//! * `r_frame_rate`, `avg_frame_rate`, the MP2 stream time base (1/90000) and
//!   H.264's default 1/90000 time base are produced by
//!   `avformat_find_stream_info()`, not by these demuxers; the references
//!   keep them for the record and the Rust streams assert the demuxer's
//!   untouched defaults.
//!
//! None of the three formats has a muxer in FFmpeg 9.1, so there is no
//! byte-identical mux check.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_MP2, AV_CODEC_ID_MPEG4, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::{Lmlm4Demuxer, LuodatDemuxer, MvrDemuxer};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = Vec::new();
    for tok in text.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok}: {e}")));
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn parse_rational(s: &str) -> AVRational {
    let (n, d) = s.split_once('/').unwrap_or_else(|| panic!("rational {s}"));
    AVRational::new(n.parse().unwrap(), d.parse().unwrap())
}

fn codec_id_from_name(name: &str) -> i32 {
    match name {
        "mpeg4" => AV_CODEC_ID_MPEG4,
        "mp2" => AV_CODEC_ID_MP2,
        "h264" => AV_CODEC_ID_H264,
        other => panic!("unmapped codec name {other}"),
    }
}

// ---------------------------------------------------------------------------
// ffprobe reference parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
struct RefPacket {
    stream_index: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    pos: Option<i64>,
    flags: String,
    data_hash: Option<String>,
}

#[derive(Debug, Default)]
struct Reference {
    packets: Vec<RefPacket>,
    streams: Vec<Vec<(String, String)>>,
    format: Vec<(String, String)>,
    stderr: String,
    rc: i32,
}

fn parse_num(v: &str) -> Option<i64> {
    if v == "N/A" {
        None
    } else {
        Some(v.parse().unwrap_or_else(|e| panic!("{v}: {e}")))
    }
}

fn parse_reference(path: &str) -> Reference {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut r = Reference::default();
    #[derive(PartialEq)]
    enum Mode {
        None,
        Packet,
        Stream,
        Format,
        Stderr,
    }
    let mut mode = Mode::None;
    let mut pkt = RefPacket::default();
    let mut stream: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        match line {
            "[PACKET]" => {
                pkt = RefPacket::default();
                mode = Mode::Packet;
            }
            "[/PACKET]" => {
                r.packets.push(std::mem::take(&mut pkt));
                mode = Mode::None;
            }
            "[STREAM]" => {
                stream.clear();
                mode = Mode::Stream;
            }
            "[/STREAM]" => {
                r.streams.push(std::mem::take(&mut stream));
                mode = Mode::None;
            }
            "[FORMAT]" => mode = Mode::Format,
            "[/FORMAT]" => mode = Mode::None,
            "[stderr]" => mode = Mode::Stderr,
            _ if line.starts_with("[rc=") => {
                r.rc = line[4..line.len() - 1].parse().unwrap();
            }
            _ => {
                if let Some((k, v)) = line.split_once('=') {
                    match mode {
                        Mode::Packet => match k {
                            "stream_index" => pkt.stream_index = v.parse().unwrap(),
                            "pts" => pkt.pts = parse_num(v),
                            "dts" => pkt.dts = parse_num(v),
                            "duration" => pkt.duration = parse_num(v),
                            "size" => pkt.size = v.parse().unwrap(),
                            "pos" => pkt.pos = parse_num(v),
                            "flags" => pkt.flags = v.to_string(),
                            "data_hash" => {
                                pkt.data_hash = v.strip_prefix("MD5:").map(str::to_string);
                            }
                            _ => {}
                        },
                        Mode::Stream => stream.push((k.to_string(), v.to_string())),
                        Mode::Format => r.format.push((k.to_string(), v.to_string())),
                        Mode::None | Mode::Stderr => {}
                    }
                } else if mode == Mode::Stderr {
                    r.stderr.push_str(line);
                    r.stderr.push('\n');
                }
            }
        }
    }
    r
}

impl Reference {
    fn stream_field(&self, idx: usize, key: &str) -> Option<&str> {
        self.streams
            .get(idx)?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn stream_field_i64(&self, idx: usize, key: &str) -> Option<i64> {
        self.stream_field(idx, key).and_then(parse_num)
    }

    fn format_field(&self, key: &str) -> Option<&str> {
        self.format
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

// ---------------------------------------------------------------------------
// Fixture harness
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    input: &'static str,
    reference: &'static str,
    probe: i32,
    /// ffprobe was invoked with `-f`, so `probe_score` is 0 in the reference
    /// and not comparable with the read_probe result.
    forced: bool,
    /// read_header error (None = the header parses).
    header_error: Option<i32>,
    /// Error of the first read_packet after the last returned packet.
    end: i32,
    /// ffprobe's exit code (find_stream_info can fail after a good header).
    reference_rc: i32,
}

/// One demuxer fixture: embedded input + captured ffprobe reference, every
/// demuxer-owned field cross-checked.
fn run_fixtures(
    fixtures: &[Fixture],
    make: fn() -> Box<dyn InputFormat>,
    format_name: &str,
    format_long_name: &str,
    verify_streams: fn(&str, &AVFormatContext, &Reference),
    demuxer_sets_pts: bool,
) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = make();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        match demux.read_header(&mut ctx, &mut io) {
            Err(e) => {
                assert_eq!(Some(e), f.header_error, "{}: header error", f.name);
                assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);
                continue;
            }
            Ok(()) => assert_eq!(
                f.header_error, None,
                "{}: unexpected header success",
                f.name
            ),
        }

        assert_eq!(ctx.format_name, format_name, "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, format_long_name,
            "{}: format long name",
            f.name
        );
        if let Some(name) = r.format_field("format_name") {
            assert_eq!(name, format_name, "{}: ffprobe format name", f.name);
        }
        if !f.forced && f.probe > 0 {
            if let Some(score) = r.format_field("probe_score") {
                assert_eq!(
                    score.parse::<i32>().unwrap(),
                    f.probe,
                    "{}: ffprobe probe score",
                    f.name
                );
            }
        }

        let mut packets = Vec::new();
        let end = loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => packets.push(p),
                Err(e) => break e,
            }
        };
        assert_eq!(end, f.end, "{}: end of stream", f.name);
        assert_eq!(r.rc, f.reference_rc, "{}: ffprobe rc", f.name);

        // Streams of a demuxer that sets AVFMTCTX_NOHEADER (luodat) only
        // exist after the first packets were read.
        verify_streams(f.name, &ctx, &r);

        assert_eq!(packets.len(), r.packets.len(), "{}: packet count", f.name);
        for (idx, (p, rp)) in packets.iter().zip(&r.packets).enumerate() {
            assert_eq!(
                p.stream_index, rp.stream_index,
                "{}: pkt {idx} stream index",
                f.name
            );
            assert_eq!(p.size(), rp.size, "{}: pkt {idx} size", f.name);
            match rp.pos {
                Some(pos) => assert_eq!(p.pos, pos, "{}: pkt {idx} pos", f.name),
                None => assert_eq!(p.pos, -1, "{}: pkt {idx} pos (ffprobe N/A)", f.name),
            }
            if let Some(hash) = &rp.data_hash {
                assert_eq!(md5_hex(p.data()), *hash, "{}: pkt {idx} md5", f.name);
            }
            // KEY can also be added downstream by compute_pkt_fields() for
            // intra-only codecs (e.g. MP2), so only check the demuxer's
            // direction: a demuxer KEY must be visible in ffprobe.
            if p.flags & pkt_flag::KEY != 0 {
                assert!(
                    rp.flags.contains('K'),
                    "{}: pkt {idx} demuxer key flag missing in ffprobe ({})",
                    f.name,
                    rp.flags
                );
            }
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 0, "{}: pkt {idx} duration default", f.name);
            assert_eq!(
                p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT),
                0,
                "{}: pkt {idx} only KEY/CORRUPT can be set",
                f.name
            );
            if demuxer_sets_pts {
                assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
            } else {
                assert_eq!(p.pts, AV_NOPTS_VALUE, "{}: pkt {idx} pts default", f.name);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// lmlm4
// ---------------------------------------------------------------------------

const LMLM4_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        input: "tests/lmlm4/basic.lmlm4.hex",
        reference: "tests/lmlm4/basic.lmlm4.ffprobe.txt",
        probe: 20,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "invalid_type",
        input: "tests/lmlm4/invalid_type.lmlm4.hex",
        reference: "tests/lmlm4/invalid_type.lmlm4.ffprobe.txt",
        probe: 20,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "big_size",
        input: "tests/lmlm4/big_size.lmlm4.hex",
        reference: "tests/lmlm4/big_size.lmlm4.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "small_size",
        input: "tests/lmlm4/small_size.lmlm4.hex",
        reference: "tests/lmlm4/small_size.lmlm4.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "trunc",
        input: "tests/lmlm4/trunc.lmlm4.hex",
        reference: "tests/lmlm4/trunc.lmlm4.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "hdr_only",
        input: "tests/lmlm4/hdr_only.lmlm4.hex",
        reference: "tests/lmlm4/hdr_only.lmlm4.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "audio_probe",
        input: "tests/lmlm4/audio_probe.lmlm4.hex",
        reference: "tests/lmlm4/audio_probe.lmlm4.ffprobe.txt",
        probe: 33,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "video_probe",
        input: "tests/lmlm4/video_probe.lmlm4.hex",
        reference: "tests/lmlm4/video_probe.lmlm4.ffprobe.txt",
        probe: 20,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
];

fn verify_lmlm4_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), 2, "{name}: stream count");
    assert_eq!(r.streams.len(), 2, "{name}: ffprobe stream count");

    let v = &ctx.streams[0];
    assert_eq!(v.id, 0, "{name}: video stream id");
    assert_eq!(
        v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
        "{name}: video type"
    );
    assert_eq!(
        v.codecpar.codec_id,
        codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
        "{name}: video id"
    );
    assert_eq!(
        v.time_base,
        AVRational::new(1001, 30000),
        "{name}: video tb"
    );
    assert_eq!(v.pts_wrap_bits, 64, "{name}: video wrap bits");
    assert_eq!(v.start_time, AV_NOPTS_VALUE, "{name}: video start");
    assert_eq!(v.duration, AV_NOPTS_VALUE, "{name}: video duration");
    assert_eq!(v.codecpar.width, 0, "{name}: video width");
    assert_eq!(v.codecpar.height, 0, "{name}: video height");
    assert_eq!(v.codecpar.codec_tag, 0, "{name}: video codec tag");
    assert!(v.codecpar.extradata.is_empty(), "{name}: video extradata");
    assert_eq!(
        r.stream_field(0, "codec_name"),
        Some("mpeg4"),
        "{name}: ffprobe video codec"
    );
    assert_eq!(
        r.stream_field(0, "codec_type"),
        Some("video"),
        "{name}: ffprobe video type"
    );
    assert_eq!(
        parse_rational(r.stream_field(0, "time_base").unwrap()),
        v.time_base,
        "{name}: ffprobe video tb"
    );

    let a = &ctx.streams[1];
    assert_eq!(a.id, 1, "{name}: audio stream id");
    assert_eq!(
        a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
        "{name}: audio type"
    );
    assert_eq!(
        a.codecpar.codec_id,
        codec_id_from_name(r.stream_field(1, "codec_name").unwrap()),
        "{name}: audio id"
    );
    // The demuxer never calls avpriv_set_pts_info() for audio: the stream
    // keeps the 0/1 default. ffprobe shows 1/90000 because
    // avformat_find_stream_info() opens the MP2 decoder.
    assert_eq!(
        a.time_base,
        AVRational::new(0, 1),
        "{name}: audio tb default"
    );
    assert_eq!(a.pts_wrap_bits, 33, "{name}: audio wrap bits default");
    assert_eq!(a.start_time, AV_NOPTS_VALUE, "{name}: audio start");
    assert_eq!(a.duration, AV_NOPTS_VALUE, "{name}: audio duration");
    assert_eq!(a.codecpar.sample_rate, 0, "{name}: audio sample rate");
    assert_eq!(
        a.codecpar.ch_layout.nb_channels, 0,
        "{name}: audio channels"
    );
    assert_eq!(a.codecpar.codec_tag, 0, "{name}: audio codec tag");
    assert!(a.codecpar.extradata.is_empty(), "{name}: audio extradata");
    assert_eq!(
        r.stream_field(1, "codec_name"),
        Some("mp2"),
        "{name}: ffprobe audio codec"
    );
    assert_eq!(
        r.stream_field(1, "codec_type"),
        Some("audio"),
        "{name}: ffprobe audio type"
    );
}

#[test]
fn oracle_lmlm4_demux() {
    run_fixtures(
        LMLM4_FIXTURES,
        || Box::new(Lmlm4Demuxer::new()),
        "lmlm4",
        "raw lmlm4",
        verify_lmlm4_streams,
        false,
    );
}

// ---------------------------------------------------------------------------
// luodat
// ---------------------------------------------------------------------------

const LUODAT_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        input: "tests/luodat/basic.dat.hex",
        reference: "tests/luodat/basic.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "bad_tag",
        input: "tests/luodat/bad_tag.dat.hex",
        reference: "tests/luodat/bad_tag.dat.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 1,
    },
    Fixture {
        name: "size0",
        input: "tests/luodat/size0.dat.hex",
        reference: "tests/luodat/size0.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 1,
    },
    Fixture {
        name: "trunc",
        input: "tests/luodat/trunc.dat.hex",
        reference: "tests/luodat/trunc.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "same_stream",
        input: "tests/luodat/same_stream.dat.hex",
        reference: "tests/luodat/same_stream.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "index_oob",
        input: "tests/luodat/index_oob.dat.hex",
        reference: "tests/luodat/index_oob.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
    Fixture {
        name: "fps0",
        input: "tests/luodat/fps0.dat.hex",
        reference: "tests/luodat/fps0.dat.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 0,
    },
];

fn verify_luodat_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), r.streams.len(), "{name}: stream count");
    // AVStream.id carries the file's stream id from the first packet of each
    // stream (ffprobe prints id=N/A; it is not a displayed field).
    let expected_ids: &[i32] = match name {
        "basic" => &[1, 2],
        "same_stream" => &[7],
        "bad_tag" | "size0" => &[],
        _ => &[1],
    };
    assert_eq!(ctx.streams.len(), expected_ids.len(), "{name}: id count");
    for (i, st) in ctx.streams.iter().enumerate() {
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO,
            "{name}: stream {i} type"
        );
        assert_eq!(
            st.codecpar.codec_id, AV_CODEC_ID_H264,
            "{name}: stream {i} id"
        );
        assert_eq!(st.id, expected_ids[i], "{name}: stream {i} id field");
        assert_eq!(st.pts_wrap_bits, 64, "{name}: stream {i} wrap bits");
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: stream {i} start");
        assert_eq!(st.duration, AV_NOPTS_VALUE, "{name}: stream {i} duration");
        assert_eq!(st.codecpar.codec_tag, 0, "{name}: stream {i} codec tag");
        assert_eq!(st.codecpar.sample_rate, 0, "{name}: stream {i} sample rate");
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, 0,
            "{name}: stream {i} channels"
        );
        assert!(
            st.codecpar.extradata.is_empty(),
            "{name}: stream {i} extradata"
        );
        assert_eq!(
            r.stream_field(i, "codec_name"),
            Some("h264"),
            "{name}: ffprobe stream {i} codec"
        );
        if let Some(w) = r.stream_field_i64(i, "width") {
            assert_eq!(i64::from(st.codecpar.width), w, "{name}: stream {i} width");
        }
        if let Some(h) = r.stream_field_i64(i, "height") {
            assert_eq!(
                i64::from(st.codecpar.height),
                h,
                "{name}: stream {i} height"
            );
        }
        // The demuxer sets 1/fps when fps is valid. For fps 0
        // avpriv_set_pts_info() ignores the invalid time base and the stream
        // keeps 0/1; ffprobe then shows the H.264 default 1/90000.
        if st.time_base.num != 0 {
            assert_eq!(
                parse_rational(r.stream_field(i, "time_base").unwrap()),
                st.time_base,
                "{name}: stream {i} tb"
            );
        } else {
            assert_eq!(st.time_base, AVRational::new(0, 1), "{name}: stream {i} tb");
            assert_eq!(
                r.stream_field(i, "time_base"),
                Some("1/90000"),
                "{name}: ffprobe stream {i} default tb"
            );
        }
    }
}

#[test]
fn oracle_luodat_demux() {
    run_fixtures(
        LUODAT_FIXTURES,
        || Box::new(LuodatDemuxer::new()),
        "luodat",
        "Video CCTV DAT",
        verify_luodat_streams,
        true,
    );
}

// ---------------------------------------------------------------------------
// mvr
// ---------------------------------------------------------------------------

const MVR_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        input: "tests/mvr/basic.mvr.hex",
        reference: "tests/mvr/basic.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "no_index",
        input: "tests/mvr/no_index.mvr.hex",
        reference: "tests/mvr/no_index.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "bad_index_size",
        input: "tests/mvr/bad_index_size.mvr.hex",
        reference: "tests/mvr/bad_index_size.mvr.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "offset_before_data",
        input: "tests/mvr/offset_before_data.mvr.hex",
        reference: "tests/mvr/offset_before_data.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "tiny_chunk",
        input: "tests/mvr/tiny_chunk.mvr.hex",
        reference: "tests/mvr/tiny_chunk.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "trunc_file",
        input: "tests/mvr/trunc_file.mvr.hex",
        reference: "tests/mvr/trunc_file.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: Some(AVERROR_INVALIDDATA),
        end: 0,
        reference_rc: 1,
    },
    Fixture {
        name: "one_byte",
        input: "tests/mvr/one_byte.mvr.hex",
        reference: "tests/mvr/one_byte.mvr.ffprobe.txt",
        probe: 52,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
];

fn metadata_get(ctx: &AVFormatContext, key: &str) -> Option<String> {
    rustmpeg_util::opt::av_dict_get(ctx.metadata.as_ref(), key, None, 0)
        .and_then(|e| e.value.clone())
}

fn verify_mvr_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), 1, "{name}: stream count");
    assert_eq!(r.streams.len(), 1, "{name}: ffprobe stream count");
    let st = &ctx.streams[0];
    assert_eq!(st.id, 0, "{name}: stream id");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name}: type");
    assert_eq!(
        st.codecpar.codec_id,
        codec_id_from_name(r.stream_field(0, "codec_name").unwrap()),
        "{name}: id"
    );
    assert_eq!(st.time_base, AVRational::new(1, 1000), "{name}: tb");
    assert_eq!(st.pts_wrap_bits, 64, "{name}: wrap bits");
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: start");
    assert_eq!(st.duration, 1234, "{name}: duration");
    assert_eq!(st.codecpar.codec_tag, 0, "{name}: codec tag");
    assert!(st.codecpar.extradata.is_empty(), "{name}: extradata");
    assert_eq!(
        r.stream_field(0, "codec_name"),
        Some("h264"),
        "{name}: ffprobe codec"
    );
    assert_eq!(
        r.stream_field_i64(0, "duration_ts"),
        Some(1234),
        "{name}: ffprobe duration_ts"
    );
    if let Some(w) = r.stream_field_i64(0, "width") {
        assert_eq!(i64::from(st.codecpar.width), w, "{name}: width");
    }
    if let Some(h) = r.stream_field_i64(0, "height") {
        assert_eq!(i64::from(st.codecpar.height), h, "{name}: height");
    }
    assert_eq!(
        parse_rational(r.stream_field(0, "time_base").unwrap()),
        st.time_base,
        "{name}: ffprobe tb"
    );
    // ff_dict_set_timestamp(&s->metadata, "creation_time", ms * 1000)
    let creation = metadata_get(ctx, "creation_time");
    assert_eq!(
        creation.as_deref(),
        Some("2023-11-14T22:13:20.123000Z"),
        "{name}: creation_time"
    );
    assert_eq!(
        r.format_field("TAG:creation_time"),
        creation.as_deref(),
        "{name}: ffprobe creation_time"
    );
}

#[test]
fn oracle_mvr_demux() {
    run_fixtures(
        MVR_FIXTURES,
        || Box::new(MvrDemuxer::new()),
        "mvr",
        "MVR CCTV",
        verify_mvr_streams,
        true,
    );
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

fn lmlm4_block(frame_type: u16, payload: &[u8]) -> Vec<u8> {
    let size = 8 + payload.len() as u32;
    let mut v = Vec::new();
    v.extend_from_slice(&0u16.to_be_bytes());
    v.extend_from_slice(&frame_type.to_be_bytes());
    v.extend_from_slice(&size.to_be_bytes());
    v.extend_from_slice(payload);
    v.resize((v.len() + 511) / 512 * 512, 0);
    v
}

#[test]
fn lmlm4_probe_heuristics() {
    let probe = |data: &[u8]| Lmlm4Demuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    // PES signal for a video frame
    assert_eq!(probe(&lmlm4_block(0, b"\x00\x00\x01\xb6payload")), 20);
    // MPEG audio sync word
    assert_eq!(probe(&lmlm4_block(4, b"\xff\xfc\x00\x00rest")), 33);
    // audio frame with a sync word: 0xfffd & 0xfffe == 0xfffc
    assert_eq!(probe(&lmlm4_block(4, b"\xff\xfd\x00\x00rest")), 33);
    // audio frame without the sync word
    assert_eq!(probe(&lmlm4_block(4, b"\xff\xfe\x00\x00rest")), 0);
    // video frame without the PES start code
    assert_eq!(probe(&lmlm4_block(0, b"\x12\x34\x56\x78")), 0);
    // invalid frame type
    assert_eq!(probe(&lmlm4_block(3, b"\x00\x00\x01\xb6")), 0);
    // non-zero channel
    let mut v = lmlm4_block(0, b"\x00\x00\x01\xb6payload");
    v[0] = 1;
    assert_eq!(probe(&v), 0);
    // zero packet size
    assert_eq!(probe(&[0u8; 16]), 0);
}

fn luodat_probe_header(
    tag: &[u8; 4],
    start: &[u8; 4],
    stream_id: u32,
    marker: &[u8; 4],
) -> Vec<u8> {
    let mut v = vec![0u8; 0x2080];
    v[0..4].copy_from_slice(start);
    v[0x1ffc..0x2000].copy_from_slice(b" oul");
    v[0x2000..0x2004].copy_from_slice(tag);
    v[0x2004..0x2008].copy_from_slice(&stream_id.to_le_bytes());
    v[0x207c..0x2080].copy_from_slice(marker);
    v
}

#[test]
fn luodat_probe_heuristics() {
    let probe = |data: &[u8]| LuodatDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    let ok = luodat_probe_header(b"liu ", b"luo ", 1, b" uil");
    assert_eq!(probe(&ok), 100);
    // too short (probe needs 0x2080 bytes)
    assert_eq!(probe(&ok[..0x207f]), 0);
    // missing file-start magic
    assert_eq!(probe(&luodat_probe_header(b"liu ", b"xxx ", 1, b" uil")), 0);
    // missing 0x1ffc magic
    let mut bad = ok.clone();
    bad[0x1ffc] = b'x';
    assert_eq!(probe(&bad), 0);
    // zero stream id
    assert_eq!(probe(&luodat_probe_header(b"liu ", b"luo ", 0, b" uil")), 0);
    // missing tail marker
    assert_eq!(probe(&luodat_probe_header(b"liu ", b"luo ", 1, b" xxx")), 0);
}

fn mvr_header(
    width: u32,
    height: u32,
    index_table_size: u32,
    index_capacity: u32,
    index_count: u32,
) -> Vec<u8> {
    let mut h = vec![0u8; 512];
    h[0..4].copy_from_slice(&4u32.to_le_bytes());
    h[4..8].copy_from_slice(&width.to_le_bytes());
    h[8..12].copy_from_slice(&height.to_le_bytes());
    h[0x34..0x38].copy_from_slice(&index_table_size.to_le_bytes());
    h[0x38..0x3c].copy_from_slice(&index_capacity.to_le_bytes());
    h[0x3c..0x40].copy_from_slice(&index_count.to_le_bytes());
    h
}

#[test]
fn mvr_probe_heuristics() {
    let probe = |data: &[u8]| MvrDemuxer::new().probe(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&mvr_header(640, 360, 16, 2, 2)), 52);
    // magic must be 4
    let mut bad = mvr_header(640, 360, 16, 2, 2);
    bad[0] = 5;
    assert_eq!(probe(&bad), 0);
    // zero or oversized dimensions
    assert_eq!(probe(&mvr_header(0, 360, 16, 2, 2)), 0);
    assert_eq!(probe(&mvr_header(8193, 360, 16, 2, 2)), 0);
    assert_eq!(probe(&mvr_header(640, 0, 16, 2, 2)), 0);
    assert_eq!(probe(&mvr_header(640, 8193, 16, 2, 2)), 0);
    // capacity 0
    assert_eq!(probe(&mvr_header(640, 360, 0, 0, 0)), 0);
    // table size must be capacity * 8
    assert_eq!(probe(&mvr_header(640, 360, 17, 2, 2)), 0);
    // count must not exceed capacity
    assert_eq!(probe(&mvr_header(640, 360, 16, 2, 3)), 0);
    // capacity * 8 overflowing u32
    assert_eq!(probe(&mvr_header(640, 360, 8, 0x2000_0000, 1)), 0);
}
