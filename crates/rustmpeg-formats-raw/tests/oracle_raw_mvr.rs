//! Differential oracle test against FFmpeg 9.1 (Gyan full build) for the MVR
//! CCTV demuxer ported from release/9.1 (`libavformat/mvrdec.c`,
//! `ff_mvr_demuxer`) into `rustmpeg-formats-raw/src/mvrdec.rs`.
//!
//! Fixture bytes are embedded as hex under `tests/mvr/`; the matching
//! `*.ffprobe.txt` files are real ffprobe 9.1 output
//! (`ffprobe -show_format -show_streams -show_packets -show_data_hash md5
//! -fflags noparse`, with `-f mvr` for the negative fixture whose probe
//! fails) captured by `tests/mvr/gen_fixtures.py`. MVR has no muxer in
//! FFmpeg 9.1, so there is no byte-identical mux check.
//!
//! What the demuxer owns vs. what demux.c adds:
//! * The demuxer sets `pts` itself (compared exactly); `dts` is filled
//!   downstream as `pts`, and packet duration is computed downstream, so the
//!   Rust packets keep `dts = AV_NOPTS_VALUE` and `duration = 0`.
//! * `r_frame_rate`, `avg_frame_rate` and the H.264 default 1/90000 time base
//!   are produced by `avformat_find_stream_info()`, not by the demuxer; the
//!   Rust stream asserts the demuxer's 1/1000 time base.
//! * `extradata` is filled from the first packet's SPS by the parser /
//!   find_stream_info; the demuxer leaves it empty.

mod common;

use common::{Reference, load_hex};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AVMEDIA_TYPE_VIDEO};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::mvrdec::{MvrDemuxer, probe_bytes};
use rustmpeg_util::hashes::AvMd5;
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVERROR_INVALIDDATA, AVRational, pkt_flag};

fn md5_hex(data: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = AvMd5::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn metadata_get(ctx: &AVFormatContext, key: &str) -> Option<String> {
    rustmpeg_util::opt::av_dict_get(ctx.metadata.as_ref(), key, None, 0)
        .and_then(|e| e.value.clone())
}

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

const FIXTURES: &[Fixture] = &[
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

fn verify_streams(name: &str, ctx: &AVFormatContext, r: &Reference) {
    assert_eq!(ctx.streams.len(), 1, "{name}: stream count");
    assert_eq!(r.streams.len(), 1, "{name}: ffprobe stream count");
    let st = &ctx.streams[0];
    assert_eq!(st.id, 0, "{name}: stream id");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO, "{name}: type");
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_H264, "{name}: codec id");
    assert_eq!(
        r.stream_field(0, "codec_name"),
        Some("h264"),
        "{name}: ffprobe codec"
    );
    assert_eq!(st.time_base, AVRational::new(1, 1000), "{name}: tb");
    assert_eq!(r.time_base(0), st.time_base, "{name}: ffprobe tb");
    assert_eq!(st.pts_wrap_bits, 64, "{name}: wrap bits");
    assert_eq!(st.start_time, AV_NOPTS_VALUE, "{name}: start");
    assert_eq!(st.duration, 1234, "{name}: duration");
    assert_eq!(
        r.stream_i64(0, "duration_ts"),
        Some(1234),
        "{name}: ffprobe duration_ts"
    );
    assert_eq!(st.codecpar.codec_tag, 0, "{name}: codec tag");
    assert!(st.codecpar.extradata.is_empty(), "{name}: extradata");
    assert_eq!(st.codecpar.width, 640, "{name}: width");
    assert_eq!(st.codecpar.height, 360, "{name}: height");
    assert_eq!(r.stream_i64(0, "width"), Some(640), "{name}: ffprobe width");
    assert_eq!(r.stream_i64(0, "height"), Some(360), "{name}: ffprobe height");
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

fn run_fixtures(fixtures: &[Fixture]) {
    for f in fixtures {
        let data = load_hex(f.input);
        let r = Reference::parse(f.reference);
        let mut demux = MvrDemuxer::new();

        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);
        assert_eq!(demux.name(), "mvr", "{}: name", f.name);
        assert_eq!(demux.long_name(), "MVR CCTV", "{}: long_name", f.name);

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

        assert_eq!(ctx.format_name, "mvr", "{}: format name", f.name);
        assert_eq!(
            ctx.format_long_name, "MVR CCTV",
            "{}: format long name", f.name
        );
        if let Some(name) = r.format_field("format_name") {
            assert_eq!(name, "mvr", "{}: ffprobe format name", f.name);
        }
        if let Some(name) = r.format_field("format_long_name") {
            assert_eq!(name, "MVR CCTV", "{}: ffprobe format long name", f.name);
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

        assert_eq!(
            packets.len(),
            r.packets.len(),
            "{}: packet count",
            f.name
        );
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
            // intra-only codecs, so only check the demuxer's direction: a
            // demuxer KEY must be visible in ffprobe.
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
            assert_eq!(Some(p.pts), rp.pts, "{}: pkt {idx} pts", f.name);
        }
    }
}

#[test]
fn oracle_mvr_demux() {
    run_fixtures(FIXTURES);
}

// ---------------------------------------------------------------------------
// Probe heuristics
// ---------------------------------------------------------------------------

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
    let probe = |data: &[u8]| probe_bytes(data);
    assert_eq!(probe(&[]), 0);
    assert_eq!(probe(&[0u8; 0x3f]), 0);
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
    // capacity * 8 overflowing u32: the u32 table size can never equal it
    assert_eq!(probe(&mvr_header(640, 360, 8, 0x2000_0000, 1)), 0);
}
