//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the SubViewer / SubViewer v1 / VPlayer subtitle demuxers.
//!
//! Fixture bytes are embedded as hex under `tests/subviewer`,
//! `tests/subviewer1` and `tests/vplayer` and were produced at dev time
//! from hand-written inputs:
//!
//! ```text
//! ffprobe -v error -show_streams -show_packets -show_data in.<ext>
//! ```
//!
//! All three formats are demux-only upstream (`subviewerdec.c`,
//! `subviewer1dec.c`, `vplayerdec.c`; there is no encoder), so there is no
//! mux half to compare byte-exactly. Packet expectations
//! (size/pts/dts/duration/pos/data) are the ffprobe 9.1 values.
//!
//! `start_time` is asserted to be `AV_NOPTS_VALUE` because none of these
//! demuxers sets `AVStream.start_time`; ffprobe's `start_time` is derived
//! later by `avformat_find_stream_info` from the first packet and is
//! quoted in the per-fixture comments for reference.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_subs::{
    subviewer::SubViewerDemuxer, subviewer1::SubViewer1Demuxer, vplayer::VPlayerDemuxer,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    SubViewer,
    SubViewer1,
    VPlayer,
}

/// One expected ffprobe packet.
struct Pkt {
    pts: i64,
    duration: i64,
    pos: i64,
    data: &'static [u8],
}

struct Fixture {
    name: &'static str,
    kind: Kind,
    hex: &'static str,
    probe: i32,
    codec_id: i32,
    time_base: AVRational,
    extradata: &'static [u8],
    metadata: &'static [(&'static str, &'static str)],
    packets: &'static [Pkt],
}

const fn pkt(pts: i64, duration: i64, pos: i64, data: &'static [u8]) -> Pkt {
    Pkt {
        pts,
        duration,
        pos,
        data,
    }
}

// ---------------------------------------------------------------------------
// SubViewer (time base 1/1000)
// ---------------------------------------------------------------------------

const SUBVIEWER: &[Fixture] = &[
    // Header block -> extradata (finalised by [END INFORMATION]); [TITLE] and
    // [AUTHOR] also land in the container metadata. Three events, the first
    // merging three payload lines with '\n'. ffprobe start_time: N/A.
    // Note pos=0: subviewerdec.c resets `pos` every loop iteration.
    Fixture {
        name: "sample.sub",
        kind: Kind::SubViewer,
        hex: "tests/subviewer/sample.sub.hex",
        probe: 33, // AVPROBE_SCORE_MAX/3 via the [INFORMATION] prefix
        codec_id: AV_CODEC_ID_SUBVIEWER,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"[INFORMATION]\n[TITLE]Sample\n[AUTHOR]Tester\n[END INFORMATION]\n",
        metadata: &[("title", "Sample"), ("author", "Tester")],
        packets: &[
            pkt(
                1000,
                2500,
                0,
                b"Hello world\nSecond[br]line\n[br]break line",
            ),
            pkt(4000, 2250, 0, b"Another cue"),
            pkt(7500, 625, 0, b"Short ms"),
        ],
    },
    // No header: the file starts with a timestamp, so probe is the extension
    // score 50. `[br]line two` is payload and merges onto the previous line.
    // The one-digit milliseconds field scales by 100. ffprobe start_time:
    // 2.000000 (start_pts 2000).
    Fixture {
        name: "plain.sub",
        kind: Kind::SubViewer,
        hex: "tests/subviewer/plain.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_SUBVIEWER,
        time_base: AVRational { num: 1, den: 1000 },
        extradata: b"",
        metadata: &[],
        packets: &[
            pkt(2000, 2000, 0, b"Line one\n[br]line two"),
            pkt(5000, 1000, 0, b"Next"),
        ],
    },
];

// ---------------------------------------------------------------------------
// SubViewer v1 (time base 1/1)
// ---------------------------------------------------------------------------

const SUBVIEWER1: &[Fixture] = &[
    // [DELAY] 2 shifts every timestamp by two seconds; the empty line after
    // [00:00:04] closes the first event (duration 4+2-3 = 3). Payloads carry
    // the line terminator overwritten with NUL: size 6 for "First".
    // ffprobe start_time: 3.000000 (start_pts 3).
    Fixture {
        name: "sample.sub",
        kind: Kind::SubViewer1,
        hex: "tests/subviewer1/sample.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_SUBVIEWER1,
        time_base: AVRational { num: 1, den: 1 },
        extradata: b"",
        metadata: &[],
        packets: &[pkt(3, 3, 52, b"First\0"), pkt(10, -1, 81, b"Third\0")],
    },
    // CRLF input: ff_get_line keeps the '\r', strcspn zeroes it, so the
    // payload is "Hello\0" (size 6). ffprobe start_time: 2.000000.
    Fixture {
        name: "crlf.sub",
        kind: Kind::SubViewer1,
        hex: "tests/subviewer1/crlf.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_SUBVIEWER1,
        time_base: AVRational { num: 1, den: 1 },
        extradata: b"",
        metadata: &[],
        packets: &[pkt(2, 3, 44, b"Hello\0")],
    },
];

// ---------------------------------------------------------------------------
// VPlayer (time base 1/100)
// ---------------------------------------------------------------------------

const VPLAYER: &[Fixture] = &[
    // Five events covering every separator (':', ' ', '='), the optional
    // milliseconds field and a non-matching trailing line. Missing
    // durations are filled from the next event's pts; the last stays -1.
    // ffprobe start_time: 1.000000 (start_pts 100).
    Fixture {
        name: "sample.txt",
        kind: Kind::VPlayer,
        hex: "tests/vplayer/sample.txt.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_VPLAYER,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"",
        metadata: &[],
        packets: &[
            pkt(100, 250, 0, b"Hello world"),
            pkt(350, 150, 24, b"Second line"),
            pkt(500, 200, 48, b"= Spaced separator"),
            pkt(700, 225, 75, b"No milliseconds"),
            pkt(925, -1, 100, b"Equals"),
        ],
    },
];

const ALL: &[&[Fixture]] = &[SUBVIEWER, SUBVIEWER1, VPLAYER];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

enum Demux {
    Sub(SubViewerDemuxer),
    Sub1(SubViewer1Demuxer),
    VPlayer(VPlayerDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::SubViewer => Demux::Sub(SubViewerDemuxer::new()),
            Kind::SubViewer1 => Demux::Sub1(SubViewer1Demuxer::new()),
            Kind::VPlayer => Demux::VPlayer(VPlayerDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::Sub(d) => d,
            Demux::Sub1(d) => d,
            Demux::VPlayer(d) => d,
        }
    }
}

fn check(f: &Fixture) {
    let data = load_hex(f.hex);
    let mut ctx = AVFormatContext::new(f.name);
    let mut io = MemoryIo::from_slice(&data);
    let mut d = Demux::new(f.kind);
    let demux = d.inner();

    assert_eq!(demux.probe(&data), f.probe, "{} probe", f.name);
    // Cross-format probe scores: only the owning demuxer claims the file.
    for kind in [Kind::SubViewer, Kind::SubViewer1, Kind::VPlayer] {
        if kind != f.kind {
            let mut other = Demux::new(kind);
            assert_eq!(other.inner().probe(&data), 0, "{} cross-probe", f.name);
        }
    }

    demux
        .read_header(&mut ctx, &mut io)
        .unwrap_or_else(|e| panic!("{} header: {e}", f.name));

    assert_eq!(ctx.streams.len(), 1, "{} stream count", f.name);
    {
        let st = &ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, f.codec_id, "{} codec", f.name);
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_SUBTITLE,
            "{} type",
            f.name
        );
        assert_eq!(st.time_base, f.time_base, "{} tb", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start", f.name);
        assert_eq!(st.codecpar.extradata, f.extradata, "{} extradata", f.name);
    }
    match ctx.metadata.as_ref() {
        Some(meta) => {
            let got: Vec<(String, Option<String>)> = meta
                .entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone()))
                .collect();
            let want: Vec<(String, Option<String>)> = f
                .metadata
                .iter()
                .map(|(k, v)| ((*k).to_string(), Some((*v).to_string())))
                .collect();
            assert_eq!(got, want, "{} metadata", f.name);
        }
        None => assert!(f.metadata.is_empty(), "{} metadata", f.name),
    }

    // Packet-by-packet parity with ffprobe (dts == pts for the queue).
    let mut packets: Vec<AVPacket> = Vec::new();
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
        assert!(p.side_data.is_empty(), "{} pkt {i} side data", f.name);
        // ff_subtitles_queue_read_packet only copies the queue packet, so
        // AVPacket.time_base keeps its 0/1 default.
        assert_eq!(p.time_base, AVRational::new(0, 1), "{} pkt {i} tb", f.name);
        packets.push(p);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // Seek checks (ff_subtitles_queue_seek).
    if packets.len() > 1 {
        let unique_pts = packets.windows(2).all(|w| w[0].pts < w[1].pts);
        let first = &f.packets[0];
        demux
            .read_seek(&mut ctx, &mut io, first.pts, false)
            .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert_eq!(p.pts, first.pts, "{} seek pts", f.name);
        if unique_pts {
            assert_eq!(p.data(), first.data, "{} seek data", f.name);
        }
        // A seek to the last packet's exact PTS uses the full
        // INT64_MIN..INT64_MAX window (av_seek_frame semantics); when two
        // entries are adjacent, search_sub_ts() returns the earlier one, so
        // the demuxer can land on an earlier packet. That is upstream-exact.
        let target = f.packets.last().unwrap();
        demux
            .read_seek(&mut ctx, &mut io, target.pts, false)
            .unwrap_or_else(|e| panic!("{} last-seek: {e}", f.name));
        let p = demux.read_packet(&mut ctx, &mut io).unwrap();
        assert!(p.pts <= target.pts, "{} last-seek pts", f.name);
        if p.pts == target.pts && unique_pts {
            assert_eq!(p.data(), target.data, "{} last-seek data", f.name);
        }
        // AVSEEK_FLAG_BYTE -> AVERROR(ENOSYS).
        assert_eq!(
            demux.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(),
            -38
        );
    }
}

#[test]
fn oracle_subviewer_header_metadata_and_events() {
    check(&SUBVIEWER[0]);
}

#[test]
fn oracle_subviewer_plain_merge_and_ms_scale() {
    check(&SUBVIEWER[1]);
}

#[test]
fn oracle_subviewer1_delay_and_empty_line_close() {
    check(&SUBVIEWER1[0]);
}

#[test]
fn oracle_subviewer1_crlf_terminator_in_payload() {
    check(&SUBVIEWER1[1]);
}

#[test]
fn oracle_vplayer_separators_and_optional_ms() {
    check(&VPLAYER[0]);
}

/// The whole embedded matrix must be reachable through the tables.
#[test]
fn fixture_matrix_complete() {
    assert_eq!(ALL.iter().map(|g| g.len()).sum::<usize>(), 5);
    for group in ALL {
        for f in *group {
            assert!(!load_hex(f.hex).is_empty(), "{}", f.name);
        }
    }
}
