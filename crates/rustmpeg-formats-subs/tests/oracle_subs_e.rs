//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the MPSUB / AQTitle subtitle demuxers.
//!
//! Fixture bytes are embedded as hex under `tests/mpsub` and
//! `tests/aqtitle` and were produced at dev time from hand-written inputs:
//!
//! ```text
//! ffprobe -v error -show_streams -show_packets -show_data in.sub
//! ffprobe -v error -show_streams -show_packets -show_data in.aqt
//! ffprobe -v error -f aqtitle -show_packets -show_data in.aqt   (no marker)
//! ```
//!
//! Both formats are demux-only upstream (`mpsubdec.c`, `aqtitledec.c`), so
//! there is no mux half to compare byte-exactly. Packet expectations
//! (size/pts/dts/duration/pos/data) are the ffprobe 9.1 values.
//!
//! `start_time` is asserted to be `AV_NOPTS_VALUE` because neither demuxer
//! sets `AVStream.start_time`; ffprobe's `start_time` is derived later by
//! `avformat_find_stream_info` from the first packet and is quoted per
//! fixture for reference.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_subs::{aqtitle::AqTitleDemuxer, mpsub::MpSubDemuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    MpSub,
    AqTitle,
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
// MPSUB (time base TSBASE = 1/10000000, reduced by the common factor)
// ---------------------------------------------------------------------------

const MPSUB: &[Fixture] = &[
    // Event 2 swallows the following "10.5 1.25" timestamp because there is
    // no blank line separator; the trailing line break is trimmed. The
    // common factor 5000000 reduces the time base to 1/2 and every
    // pts/duration along with it. ffprobe start_time: 0.000000.
    Fixture {
        name: "mpsub_basic.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/basic.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 2 },
        packets: &[
            pkt(0, 7, 22, b"First line\nSecond line"),
            pkt(15, 4, 56, b"Next cue\n10.5 1.25\nFraction test"),
        ],
    },
    // FORMAT=25: pts_info = 250000000/1; gcd with the timestamps is
    // 50000000, so the time base becomes 1/5. The second timestamp is part
    // of the first chunk. ffprobe start_time: 0.000000.
    Fixture {
        name: "mpsub_frames.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/frames.sub.hex",
        probe: 16, // AVPROBE_SCORE_EXTENSION / 3 for FORMAT=<non-TIME>
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 5 },
        packets: &[pkt(0, 2, 19, b"At 25 fps\n25.0 5.0\nSecond")],
    },
    // Negative start: -15000000 with a 20000000 duration; the common
    // factor 5000000 gives time base 1/2 and pts -3. ffprobe start_time:
    // -1.500000.
    Fixture {
        name: "mpsub_negative.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/negative.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 2 },
        packets: &[pkt(-3, 4, 21, b"Negative start")],
    },
    // A 9-digit fraction is divided twice to the 7-digit fixed point:
    // 1.123456789 -> 11234567. No common factor. ffprobe start_time:
    // 1.123457.
    Fixture {
        name: "mpsub_fraction.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/fraction.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational {
            num: 1,
            den: 10_000_000,
        },
        packets: &[pkt(11_234_567, 20_000_000, 28, b"Long fraction")],
    },
    // CRLF input: the chunk reader keeps the CR of the first line break
    // ("A\r\nB"), positions count both bytes, and the common factor is
    // 10000000 -> time base 1/1, pts 0 then 2. ffprobe start_time: 0.000000.
    Fixture {
        name: "mpsub_crlf.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/crlf.sub.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 1 },
        packets: &[
            pkt(0, 1, 24, b"A\r\nB"),
            pkt(2, 1, 43, b"C"),
        ],
    },
    // FORMAT=2 is out of the 4..99 range: it falls through to parse_line and
    // is skipped. ffprobe start_time: 0.000000.
    Fixture {
        name: "mpsub_format_odd.sub",
        kind: Kind::MpSub,
        hex: "tests/mpsub/format_odd.sub.hex",
        probe: 16,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 1 },
        packets: &[pkt(0, 1, 17, b"Odd fps")],
    },
];

// ---------------------------------------------------------------------------
// AQTitle (time base 1/25 from the default subfps)
// ---------------------------------------------------------------------------

const AQTITLE: &[Fixture] = &[
    // Text lines merge into one packet; the next marker closes the previous
    // duration; the last event keeps -1. ffprobe start_time: 1.000000.
    Fixture {
        name: "aqtitle_basic.aqt",
        kind: Kind::AqTitle,
        hex: "tests/aqtitle/basic.aqt.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 25 },
        packets: &[
            pkt(25, 25, 8, b"Hello\nWorld"),
            pkt(50, 50, 29, b"Second line"),
            pkt(100, -1, 50, b"Third"),
        ],
    },
    // CRLF: positions count the CRs and the merged newline is a single LF.
    // ffprobe start_time: 0.400000.
    Fixture {
        name: "aqtitle_crlf.aqt",
        kind: Kind::AqTitle,
        hex: "tests/aqtitle/crlf.aqt.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 25 },
        packets: &[
            pkt(10, 10, 9, b"One\nTwo"),
            pkt(20, -1, 28, b"Three"),
        ],
    },
    // A decreasing marker sets no duration; finalize sorts by pts and fills
    // C's duration from A\nB. ffprobe start_time: 2.000000.
    Fixture {
        name: "aqtitle_decrease.aqt",
        kind: Kind::AqTitle,
        hex: "tests/aqtitle/decrease.aqt.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 25 },
        packets: &[
            pkt(50, 50, 21, b"C"),
            pkt(100, -1, 9, b"A\nB"),
        ],
    },
    // No marker at all: pts stays AV_NOPTS_VALUE, duration -1, pos 0.
    // The file does not probe (0), so ffprobe needs -f aqtitle; its
    // start_time is absent.
    Fixture {
        name: "aqtitle_noevent.aqt",
        kind: Kind::AqTitle,
        hex: "tests/aqtitle/noevent.aqt.hex",
        probe: 0,
        codec_id: AV_CODEC_ID_TEXT,
        time_base: AVRational { num: 1, den: 25 },
        packets: &[pkt(AV_NOPTS_VALUE, -1, 0, b"Just text\nMore text")],
    },
];

const ALL: &[&[Fixture]] = &[MPSUB, AQTITLE];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

enum Demux {
    MpSub(MpSubDemuxer),
    AqTitle(AqTitleDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::MpSub => Demux::MpSub(MpSubDemuxer::new()),
            Kind::AqTitle => Demux::AqTitle(AqTitleDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::MpSub(d) => d,
            Demux::AqTitle(d) => d,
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
        assert_eq!(st.time_base, f.time_base, "{} time_base", f.name);
        assert_eq!(st.start_time, AV_NOPTS_VALUE, "{} start_time", f.name);
        assert!(st.codecpar.extradata.is_empty(), "{} extradata", f.name);
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} container start", f.name);
        assert_eq!(
            ctx.format_name,
            match f.kind {
                Kind::MpSub => "mpsub",
                Kind::AqTitle => "aqtitle",
            },
            "{} format name",
            f.name
        );
    }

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
        assert_eq!(
            p.time_base,
            AVRational::new(0, 1),
            "{} pkt {i} time_base (never set by these demuxers)",
            f.name
        );
        packets.push(p);
    }
    assert_eq!(
        demux.read_packet(&mut ctx, &mut io).unwrap_err(),
        AVERROR_EOF,
        "{} eof",
        f.name
    );

    // ff_subtitles_queue_seek: seeking to the first pts lands on it.
    let first = &f.packets[0];
    demux
        .read_seek(&mut ctx, &mut io, first.pts, false)
        .unwrap_or_else(|e| panic!("{} seek: {e}", f.name));
    let p = demux.read_packet(&mut ctx, &mut io).unwrap();
    assert_eq!(p.pts, first.pts, "{} seek pts", f.name);

    // search_sub_ts() returns the entry before an exact target when the two
    // are adjacent, so a last-pts seek may land on an earlier packet; both
    // outcomes are upstream-exact (the window check may also reject it).
    let target = f.packets.last().unwrap();
    match demux.read_seek(&mut ctx, &mut io, target.pts, false) {
        Ok(()) => {
            let p = demux.read_packet(&mut ctx, &mut io).unwrap();
            assert!(p.pts <= target.pts, "{} last-seek pts", f.name);
        }
        Err(e) => assert_eq!(e, -34, "{} last-seek error", f.name),
    }
    assert_eq!(
        demux.read_seek(&mut ctx, &mut io, 0, true).unwrap_err(),
        -38,
        "{} byte seek",
        f.name
    );
    let _ = &packets;
}

#[test]
fn oracle_mpsub_basic() {
    check(&MPSUB[0]);
}

#[test]
fn oracle_mpsub_frames() {
    check(&MPSUB[1]);
}

#[test]
fn oracle_mpsub_negative() {
    check(&MPSUB[2]);
}

#[test]
fn oracle_mpsub_fraction() {
    check(&MPSUB[3]);
}

#[test]
fn oracle_mpsub_crlf() {
    check(&MPSUB[4]);
}

#[test]
fn oracle_mpsub_format_odd() {
    check(&MPSUB[5]);
}

#[test]
fn oracle_aqtitle_basic() {
    check(&AQTITLE[0]);
}

#[test]
fn oracle_aqtitle_crlf() {
    check(&AQTITLE[1]);
}

#[test]
fn oracle_aqtitle_decrease() {
    check(&AQTITLE[2]);
}

#[test]
fn oracle_aqtitle_noevent() {
    check(&AQTITLE[3]);
}

/// The whole embedded matrix must be reachable through the tables.
#[test]
fn fixture_matrix_complete() {
    assert_eq!(ALL.iter().map(|g| g.len()).sum::<usize>(), 10);
    for group in ALL {
        for f in *group {
            assert!(!load_hex(f.hex).is_empty(), "{}", f.name);
        }
    }
}
