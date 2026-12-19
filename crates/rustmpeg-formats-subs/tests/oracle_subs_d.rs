//! Differential oracle tests against system FFmpeg 9.1 (Gyan full build)
//! for the MPL2 / PJS / RealText subtitle formats.
//!
//! Fixture bytes are embedded as hex under `tests/mpl2`, `tests/pjs` and
//! `tests/realtext` and were produced at dev time from hand-written inputs:
//!
//! ```text
//! ffprobe -v error -show_streams -show_packets -show_data -of json in.<ext>
//! ffprobe -v error -f mpl2 -show_packets -of json in.txt   (MPL2 with BOM)
//! ```
//!
//! None of the three formats has a muxer upstream (`mpl2dec.c`, `pjsdec.c`,
//! `realtextdec.c` are demux-only), so there is no byte-identical remux check
//! here; packet expectations (size/pts/dts/duration/pos/data) are the
//! ffprobe 9.1 values. The MPL2 BOM fixture is probed as `lrc` by ffprobe
//! (the lrc demuxer also claims the BOM), so its packets were taken with
//! `-f mpl2`; our `mpl2_probe` score is asserted directly.
//!
//! `start_time` is asserted to be `AV_NOPTS_VALUE` because none of these
//! demuxers sets `AVStream.start_time`; ffprobe's `start_time` is derived
//! later by `avformat_find_stream_info` from the first packet and is quoted
//! per fixture for reference.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_subs::{mpl2::Mpl2Demuxer, pjs::PjsDemuxer, realtext::RealTextDemuxer};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket, AVRational, pkt_flag};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Mpl2,
    Pjs,
    RealText,
}

/// One expected ffprobe packet. `duration` is 0 and `pos` -1 where ffprobe
/// omits the field (AVPacket defaults that the demuxer never overwrites).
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
// MPL2 (time base 1/10)
// ---------------------------------------------------------------------------

const MPL2: &[Fixture] = &[
    // [10][25] explicit duration; [30][] filled from the next pts; a
    // backwards span [60][55] stays -1 until finalize fills it from 70;
    // the unparsable line is skipped. ffprobe start_time: 1.000000.
    Fixture {
        name: "mpl2_basic.txt",
        kind: Kind::Mpl2,
        hex: "tests/mpl2/basic.txt.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MPL2,
        time_base: AVRational { num: 1, den: 10 },
        extradata: b"",
        packets: &[
            pkt(10, 15, 0, b"Hello|World"),
            pkt(30, 10, 20, b"Single line"),
            pkt(40, 10, 38, b"Third"),
            pkt(60, 10, 52, b"Backwards"),
            pkt(70, 10, 81, b"Last"),
        ],
    },
    // UTF-8 BOM: consumed by read_header (rb24 + seek back), so packet
    // positions start at 3. Last [150][] keeps duration -1.
    // ffprobe start_time: 10.000000.
    Fixture {
        name: "mpl2_bom.txt",
        kind: Kind::Mpl2,
        hex: "tests/mpl2/bom.txt.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_MPL2,
        time_base: AVRational { num: 1, den: 10 },
        extradata: b"",
        packets: &[
            pkt(100, 20, 3, b"With BOM"),
            pkt(130, 10, 22, b"Second"),
            pkt(150, -1, 39, b"Third"),
        ],
    },
];

// ---------------------------------------------------------------------------
// PJS (time base 1/10)
// ---------------------------------------------------------------------------

const PJS: &[Fixture] = &[
    // A valid timestamp line without a quote queues an empty packet; a
    // backwards span is rejected. ffprobe start_time: 10.000000.
    Fixture {
        name: "pjs_basic.pjs",
        kind: Kind::Pjs,
        hex: "tests/pjs/basic.pjs.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_PJS,
        time_base: AVRational { num: 1, den: 10 },
        extradata: b"",
        packets: &[
            pkt(100, 100, 0, b"First line"),
            pkt(300, 50, 21, b"Second"),
            pkt(500, 100, 58, b""),
        ],
    },
    // Empty quoted payload: the payload pointer lands on the closing quote
    // and truncates to "".
    Fixture {
        name: "pjs_empty.pjs",
        kind: Kind::Pjs,
        hex: "tests/pjs/empty.pjs.hex",
        probe: 100,
        codec_id: AV_CODEC_ID_PJS,
        time_base: AVRational { num: 1, den: 10 },
        extradata: b"",
        packets: &[pkt(100, 100, 0, b""), pkt(200, 50, 11, b"Ok")],
    },
];

// ---------------------------------------------------------------------------
// RealText (demux only, time base 1/100)
// ---------------------------------------------------------------------------

const REALTEXT: &[Fixture] = &[
    // The text chunk after <window> starts a packet with the AVPacket
    // defaults (pts 0, duration 0, pos -1); every later non-<time> chunk
    // merges into the previous event. Extradata is NUL-terminated.
    // ffprobe start_time: 0.000000.
    Fixture {
        name: "realtext_basic.rt",
        kind: Kind::RealText,
        hex: "tests/realtext/basic.rt.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_REALTEXT,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"<window duration=\"10\">\0",
        packets: &[
            pkt(0, 0, -1, b"\n"),
            pkt(100, 200, 23, b"<time begin=\"1\" end=\"3\">Hello\n"),
            pkt(
                500,
                1000,
                53,
                b"<time begin=\"5\">World\n<br>\nTail\n</window>",
            ),
        ],
    },
    // ss.ms / hh:mm:ss.ms parsing plus the window `duration` default for
    // the event without an `end` attribute. ffprobe start_time: 0.000000.
    Fixture {
        name: "realtext_time.rt",
        kind: Kind::RealText,
        hex: "tests/realtext/time.rt.hex",
        probe: 50,
        codec_id: AV_CODEC_ID_REALTEXT,
        time_base: AVRational { num: 1, den: 100 },
        extradata: b"<window duration=\"1:02.3\">\0",
        packets: &[
            pkt(0, 0, -1, b"\n"),
            pkt(
                150,
                250,
                27,
                b"<time begin=\"0:01.50\" end=\"0:04\">Alpha\n",
            ),
            pkt(6500, 6203, 66, b"<time begin=\"65\">Beta\n</window>"),
        ],
    },
];

const ALL: &[&[Fixture]] = &[MPL2, PJS, REALTEXT];

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

enum Demux {
    Mpl2(Mpl2Demuxer),
    Pjs(PjsDemuxer),
    RealText(RealTextDemuxer),
}

impl Demux {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::Mpl2 => Demux::Mpl2(Mpl2Demuxer::new()),
            Kind::Pjs => Demux::Pjs(PjsDemuxer::new()),
            Kind::RealText => Demux::RealText(RealTextDemuxer::new()),
        }
    }

    fn inner(&mut self) -> &mut dyn InputFormat {
        match self {
            Demux::Mpl2(d) => d,
            Demux::Pjs(d) => d,
            Demux::RealText(d) => d,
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
        assert_eq!(st.codecpar.extradata, f.extradata, "{} extradata", f.name);
        assert_eq!(ctx.start_time, AV_NOPTS_VALUE, "{} container start", f.name);
        assert_eq!(
            ctx.format_name,
            match f.kind {
                Kind::Mpl2 => "mpl2",
                Kind::Pjs => "pjs",
                Kind::RealText => "realtext",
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
fn oracle_mpl2_basic() {
    check(&MPL2[0]);
}

#[test]
fn oracle_mpl2_utf8_bom() {
    check(&MPL2[1]);
}

#[test]
fn oracle_pjs_empty_payload() {
    check(&PJS[0]);
}

#[test]
fn oracle_pjs_quoted_empty() {
    check(&PJS[1]);
}

#[test]
fn oracle_realtext_basic() {
    check(&REALTEXT[0]);
}

#[test]
fn oracle_realtext_time_attributes() {
    check(&REALTEXT[1]);
}

/// The whole embedded matrix must be reachable through the tables.
#[test]
fn fixture_matrix_complete() {
    assert_eq!(ALL.iter().map(|g| g.len()).sum::<usize>(), 6);
    for group in ALL {
        for f in *group {
            assert!(!load_hex(f.hex).is_empty(), "{}", f.name);
        }
    }
}
