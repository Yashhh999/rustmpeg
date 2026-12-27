//! Differential oracle tests against FFmpeg 9.1 (Gyan full build) for the
//! dhav (Dahua Video DAV) demuxer ported from release/9.1 `libavformat/dhav.c`.
//!
//! Fixture bytes are embedded as hex under `tests/dhav`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output captured at dev time by
//! `tests/dhav/gen_fixtures.py` (`ffprobe -show_format -show_streams
//! -show_packets -show_data_hash md5 -fflags noparse`, with `-f dhav` when the
//! probe cannot identify a negative fixture). Every fixture is demuxed by the
//! Rust port and compared field by field against that reference: stream
//! fields, packet list, packet positions, flags and payload md5.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * dhav sets `pts` (packed date in ms + timestamp delta), `duration = 1`,
//!   `pos` and the KEY flag (every type except 0xfc); `dts` is left unset
//!   (demux.c fills it). `av_get_packet` sets CORRUPT on a short read.
//! * `r_frame_rate`, the stream `start_time` and the audio `avg_frame_rate`
//!   0/0 are produced by `avformat_find_stream_info()`, not by the demuxer;
//!   the Rust streams assert the demuxer's untouched defaults.
//!
//! There is no DHAV muxer in FFmpeg 9.1, so there is no byte-identical mux
//! check.

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H264, AV_CODEC_ID_NONE, AV_CODEC_ID_PCM_ALAW, AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::dhav::{DhavDemuxer, probe_bytes};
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
        "h264" => AV_CODEC_ID_H264,
        "pcm_alaw" => AV_CODEC_ID_PCM_ALAW,
        "unknown" => AV_CODEC_ID_NONE,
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

fn run_fixtures(fixtures: &[Fixture]) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = parse_reference(f.reference);
        let mut demux = DhavDemuxer::new();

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

        assert_eq!(ctx.format_name, "dhav", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "Video DAV",
            "{}: format long name",
            f.name
        );
        if let Some(name) = r.format_field("format_name") {
            assert_eq!(name, "dhav", "{}: ffprobe format name", f.name);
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
            assert_eq!(
                p.flags & pkt_flag::KEY != 0,
                rp.flags.contains('K'),
                "{}: pkt {idx} key flag (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(
                p.flags & pkt_flag::CORRUPT != 0,
                rp.flags.contains('C'),
                "{}: pkt {idx} corrupt flag (ffprobe {})",
                f.name,
                rp.flags
            );
            assert_eq!(p.dts, AV_NOPTS_VALUE, "{}: pkt {idx} dts default", f.name);
            assert_eq!(p.duration, 1, "{}: pkt {idx} duration", f.name);
            assert_eq!(
                p.flags & !(pkt_flag::KEY | pkt_flag::CORRUPT),
                0,
                "{}: pkt {idx} only KEY/CORRUPT can be set",
                f.name
            );
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
        }
    }
}

fn verify_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(
        ctx.streams.len(),
        r.streams.len(),
        "{name}: stream count"
    );
    for (i, st) in ctx.streams.iter().enumerate() {
        let codec_name = r.stream_field(i, "codec_name").unwrap();
        assert_eq!(
            st.codecpar.codec_id,
            codec_id_from_name(codec_name),
            "{name}: stream {i} codec"
        );
        assert_eq!(
            st.time_base,
            AVRational::new(1, 1000),
            "{name}: stream {i} tb"
        );
        assert_eq!(st.pts_wrap_bits, 64, "{name}: stream {i} wrap bits");
        assert_eq!(
            st.start_time,
            AV_NOPTS_VALUE,
            "{name}: stream {i} start"
        );
        assert_eq!(
            st.codecpar.codec_tag,
            0,
            "{name}: stream {i} codec tag"
        );
        assert!(
            st.codecpar.extradata.is_empty(),
            "{name}: stream {i} extradata"
        );
        // st->duration = get_duration(): the ffprobe duration_ts is the same
        // value (0 when the first/last chunk dates match).
        assert_eq!(
            st.duration,
            r.stream_field_i64(i, "duration_ts").unwrap_or(AV_NOPTS_VALUE),
            "{name}: stream {i} duration"
        );
        // r_frame_rate is a find_stream_info deduction; the demuxer leaves 0/1.
        assert_eq!(
            st.r_frame_rate,
            AVRational::new(0, 1),
            "{name}: stream {i} r_frame_rate default"
        );

        let codec_type = r.stream_field(i, "codec_type").unwrap();
        if codec_type == "video" {
            assert_eq!(
                st.codecpar.codec_type,
                AVMEDIA_TYPE_VIDEO,
                "{name}: stream {i} type"
            );
            if let Some(w) = r.stream_field_i64(i, "width") {
                assert_eq!(
                    i64::from(st.codecpar.width),
                    w,
                    "{name}: stream {i} width"
                );
            }
            if let Some(h) = r.stream_field_i64(i, "height") {
                assert_eq!(
                    i64::from(st.codecpar.height),
                    h,
                    "{name}: stream {i} height"
                );
            }
            // avg_frame_rate is set by the demuxer (frame_rate / 1).
            assert_eq!(
                st.avg_frame_rate,
                parse_rational(r.stream_field(i, "avg_frame_rate").unwrap()),
                "{name}: stream {i} avg_frame_rate"
            );
        } else {
            assert_eq!(
                st.codecpar.codec_type,
                AVMEDIA_TYPE_AUDIO,
                "{name}: stream {i} type"
            );
            if let Some(sr) = r.stream_field_i64(i, "sample_rate") {
                assert_eq!(
                    st.codecpar.sample_rate,
                    sr as i32,
                    "{name}: stream {i} sample_rate"
                );
            }
            if let Some(ch) = r.stream_field_i64(i, "channels") {
                assert_eq!(
                    st.codecpar.ch_layout.nb_channels,
                    ch as i32,
                    "{name}: stream {i} channels"
                );
            }
            // The demuxer never sets the audio avg_frame_rate: the stream keeps
            // the 0/1 default (ffprobe prints 0/0 from find_stream_info).
            assert_eq!(
                st.avg_frame_rate,
                AVRational::new(0, 1),
                "{name}: stream {i} avg_frame_rate default"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const DHAV_FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        input: "tests/dhav/basic.dav.hex",
        reference: "tests/dhav/basic.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "dahua",
        input: "tests/dhav/dahua.dav.hex",
        reference: "tests/dhav/dahua.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "f1_skip",
        input: "tests/dhav/f1_skip.dav.hex",
        reference: "tests/dhav/f1_skip.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "trunc",
        input: "tests/dhav/trunc.dav.hex",
        reference: "tests/dhav/trunc.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "trunc_payload",
        input: "tests/dhav/trunc_payload.dav.hex",
        reference: "tests/dhav/trunc_payload.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "small_framelen",
        input: "tests/dhav/small_framelen.dav.hex",
        reference: "tests/dhav/small_framelen.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_INVALIDDATA,
        reference_rc: 1,
    },
    Fixture {
        name: "unknown_ext",
        input: "tests/dhav/unknown_ext.dav.hex",
        reference: "tests/dhav/unknown_ext.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "audio_only",
        input: "tests/dhav/audio_only.dav.hex",
        reference: "tests/dhav/audio_only.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "unknown_vcodec",
        input: "tests/dhav/unknown_vcodec.dav.hex",
        reference: "tests/dhav/unknown_vcodec.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "unknown_acodec",
        input: "tests/dhav/unknown_acodec.dav.hex",
        reference: "tests/dhav/unknown_acodec.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "bad_srate_idx",
        input: "tests/dhav/bad_srate_idx.dav.hex",
        reference: "tests/dhav/bad_srate_idx.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "garbage_prefix",
        input: "tests/dhav/garbage_prefix.dav.hex",
        reference: "tests/dhav/garbage_prefix.dav.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "index_walk",
        input: "tests/dhav/index_walk.dav.hex",
        reference: "tests/dhav/index_walk.dav.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "probe_f0",
        input: "tests/dhav/probe_f0.dav.hex",
        reference: "tests/dhav/probe_f0.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "probe_f1",
        input: "tests/dhav/probe_f1.dav.hex",
        reference: "tests/dhav/probe_f1.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 1,
    },
    Fixture {
        name: "probe_fc",
        input: "tests/dhav/probe_fc.dav.hex",
        reference: "tests/dhav/probe_fc.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 1,
    },
    Fixture {
        name: "probe_bad",
        input: "tests/dhav/probe_bad.dav.hex",
        reference: "tests/dhav/probe_bad.dav.ffprobe.txt",
        probe: 0,
        forced: true,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 1,
    },
    Fixture {
        name: "ext_80",
        input: "tests/dhav/ext_80.dav.hex",
        reference: "tests/dhav/ext_80.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "ext_8c",
        input: "tests/dhav/ext_8c.dav.hex",
        reference: "tests/dhav/ext_8c.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "ext_skip",
        input: "tests/dhav/ext_skip.dav.hex",
        reference: "tests/dhav/ext_skip.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    Fixture {
        name: "duration",
        input: "tests/dhav/duration.dav.hex",
        reference: "tests/dhav/duration.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    // timestamp wraps past 65535: diff = 5 - 65530 + 65535 = 10 ms
    Fixture {
        name: "pts_wrap",
        input: "tests/dhav/pts_wrap.dav.hex",
        reference: "tests/dhav/pts_wrap.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
    // zero timestamp delta: falls back to the frame number (25 @ 25 fps -> 1000)
    Fixture {
        name: "pts_framenum",
        input: "tests/dhav/pts_framenum.dav.hex",
        reference: "tests/dhav/pts_framenum.dav.ffprobe.txt",
        probe: 100,
        forced: false,
        header_error: None,
        end: AVERROR_EOF,
        reference_rc: 0,
    },
];

#[test]
fn oracle_dhav_demux() {
    run_fixtures(DHAV_FIXTURES);
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

#[test]
fn dhav_probe_heuristics() {
    let probe = |data: &[u8]| probe_bytes(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(b"XXXX"), 0);
    // "DHAV" with no type byte: the zero padding is not a valid type
    assert_eq!(probe(b"DHAV"), 0);
    assert_eq!(probe(b"DHAV\x00"), 0);
    assert_eq!(probe(b"DHAV\x01"), 0);
    // the four probe type bytes
    assert_eq!(probe(b"DHAV\xf0"), 100);
    assert_eq!(probe(b"DHAV\xf1"), 100);
    assert_eq!(probe(b"DHAV\xfc"), 100);
    assert_eq!(probe(b"DHAV\xfd"), 100);
    // "DAHUA" file header wins over the DHAV branch
    assert_eq!(probe(b"DAHUA"), 100);
    assert_eq!(probe(b"DAHUA\x00rest"), 100);
    // "DAHU" is not enough
    assert_eq!(probe(b"DAHU"), 0);
}
