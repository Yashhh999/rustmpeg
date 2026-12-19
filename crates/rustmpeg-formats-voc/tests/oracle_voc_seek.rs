//! Differential oracle tests for VOC seeking through `av_seek_frame` /
//! `avformat_seek_file`, including the `seek_frame_generic()` fallback
//! (`FFmpeg` release/9.1), against the system `FFmpeg` 9.1 (Gyan full build).
//!
//! ffprobe's `-read_intervals <start>` performs exactly
//! `avformat_seek_file(fmt_ctx, -1, -INT64_MAX, target, INT64_MAX, 0)`
//! (`fftools/ffprobe.c`, release/9.1), with `target` in `AV_TIME_BASE`
//! (microsecond) units. [`VocDemuxer::read_seek_time`] is that call; the
//! expected packet lists below are ffprobe 9.1 `-show_packets` output
//! `(size, pts, pos)` after the seek, with the fixture index already built by
//! `avformat_find_stream_info` (here: demuxing the file to EOF first).
//!
//! Why this exercises `seek_frame_generic`: `voc_read_seek` only accepts an
//! index entry that is not the last one (`index < nb_index_entries - 1`);
//! otherwise it returns -1 and `av_seek_frame` falls back to
//! `seek_frame_generic`, which re-reads packets from the last indexed
//! position until a keyframe past the target shows up, then retries
//! `voc_read_seek`. The `0.5`/`0.6` targets on `s16_long.voc` (and `0.051`
//! on `u8_44k.voc`) land on the last index entry: ffprobe reports no packets
//! and no error, i.e. the generic path succeeded by re-seeking to that entry.
//!
//! Fixtures are the ones already embedded for the demuxer/muxer tests:
//! `tests/fixtures/s16_long.voc.hex` (8000 Hz s16 mono, four packets at
//! pts 0/1024/2048/3072) and `tests/voc_extra/u8_44k.voc.hex` (43478 Hz u8
//! mono, three packets at pts 0/1024/2048; index timestamps 0/1024/2048/2205).

use rustmpeg_format_core::avio::{AVSEEK_FLAG_BACKWARD, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_voc::VocDemuxer;
use rustmpeg_util::AVERROR_EOF;

/// (size, pts, pos) of one packet.
type Pkt = (usize, i64, i64);

fn load_hex(path: &str) -> Vec<u8> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.split_whitespace()
        .map(|tok| u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{path}: {tok:?}: {e}")))
        .collect()
}

/// Open a fixture, demux everything (the `avformat_find_stream_info` index),
/// seek with `read_seek_time` and read the remaining packets.
fn seek_and_read(path: &str, ts_us: i64) -> Vec<Pkt> {
    let data = load_hex(path);
    let mut ctx = AVFormatContext::new(path);
    let mut io = MemoryIo::from_slice(&data);
    let mut d = VocDemuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }

    d.read_seek_time(&mut ctx, &mut io, ts_us)
        .unwrap_or_else(|e| panic!("{path} seek {ts_us}: {e}"));

    let mut out = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => out.push((p.data().len(), p.pts, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "{path} after seek {ts_us}");
                break;
            }
        }
    }
    out
}

/// ffprobe 9.1: `ffprobe -read_intervals <start> -show_packets s16_long.voc`
/// (8000 Hz s16 mono; packet pts/size/pos 0/2048/42, 1024/2048/2094,
/// 2048/2048/4146, 3072/1856/6198).
const S16_LONG_SEEKS: &[(i64, &[Pkt])] = &[
    (0, &[(2048, 0, 42), (2048, 1024, 2094), (2048, 2048, 4146), (1856, 3072, 6198)]),
    (50_000, &[(2048, 0, 42), (2048, 1024, 2094), (2048, 2048, 4146), (1856, 3072, 6198)]),
    (128_000, &[(2048, 1024, 2094), (2048, 2048, 4146), (1856, 3072, 6198)]),
    (200_000, &[(2048, 1024, 2094), (2048, 2048, 4146), (1856, 3072, 6198)]),
    (256_000, &[(2048, 2048, 4146), (1856, 3072, 6198)]),
    (300_000, &[(2048, 2048, 4146), (1856, 3072, 6198)]),
    (380_000, &[(2048, 2048, 4146), (1856, 3072, 6198)]),
    (400_000, &[(1856, 3072, 6198)]),
    (450_000, &[(1856, 3072, 6198)]),
    // Last index entry (4000): voc_read_seek returns -1, seek_frame_generic
    // scans to EOF and re-seeks to that entry - no packets, no error.
    (500_000, &[]),
    (600_000, &[]),
];

/// ffprobe 9.1: `ffprobe -read_intervals <start> -show_packets u8_44k.voc`
/// (43478 Hz u8 mono; packet pts/size/pos 0/1024/32, 1024/1024/1060,
/// 2048/157/2088).
const U8_44K_SEEKS: &[(i64, &[Pkt])] = &[
    (0, &[(1024, 0, 32), (1024, 1024, 1060), (157, 2048, 2088)]),
    (20_000, &[(1024, 0, 32), (1024, 1024, 1060), (157, 2048, 2088)]),
    (30_000, &[(1024, 1024, 1060), (157, 2048, 2088)]),
    (50_000, &[(157, 2048, 2088)]),
    // Target 2217 lands on the last index entry (2205).
    (51_000, &[]),
    (60_000, &[]),
];

#[test]
fn oracle_voc_seek_s16_long() {
    for &(ts, expected) in S16_LONG_SEEKS {
        assert_eq!(
            seek_and_read("tests/fixtures/s16_long.voc.hex", ts),
            expected,
            "s16_long seek {ts}"
        );
    }
}

#[test]
fn oracle_voc_seek_u8_44k() {
    for &(ts, expected) in U8_44K_SEEKS {
        assert_eq!(
            seek_and_read("tests/voc_extra/u8_44k.voc.hex", ts),
            expected,
            "u8_44k seek {ts}"
        );
    }
}

/// The raw `voc_read_seek` callback returns -1 where the full `av_seek_frame`
/// flow succeeds through `seek_frame_generic()`.
#[test]
fn oracle_voc_seek_generic_fallback_last_entry() {
    let data = load_hex("tests/fixtures/s16_long.voc.hex");
    let mut ctx = AVFormatContext::new("s16_long.voc");
    let mut io = MemoryIo::from_slice(&data);
    let mut d = VocDemuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    // Index timestamps: 0, 1024, 2048, 3072, 4000.
    let ts: Vec<i64> = d.index_entries().iter().map(|e| e.timestamp).collect();
    assert_eq!(ts, vec![0, 1024, 2048, 3072, 4000]);

    // Raw callback: the last entry is never selected.
    assert_eq!(
        d.read_seek_flags(&mut ctx, &mut io, 4000, AVSEEK_FLAG_BACKWARD)
            .unwrap_err(),
        -1
    );
    // Full av_seek_frame: generic fallback re-seeks to the last entry.
    d.read_seek_frame(&mut ctx, &mut io, 0, 4000, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF);
}

/// `seek_frame_generic` scans forward when the index is incomplete: after two
/// packets the index is [0, 1024], a backward seek to 1024 hits the last entry,
/// the generic path reads packets until dts > 1024 and then `voc_read_seek`
/// succeeds on the extended index.
#[test]
fn oracle_voc_seek_generic_forward_scan_partial_index() {
    let data = load_hex("tests/fixtures/s16_long.voc.hex");
    let mut ctx = AVFormatContext::new("s16_long.voc");
    let mut io = MemoryIo::from_slice(&data);
    let mut d = VocDemuxer::new();
    d.read_header(&mut ctx, &mut io).unwrap();
    d.read_packet(&mut ctx, &mut io).unwrap();
    d.read_packet(&mut ctx, &mut io).unwrap();
    let ts: Vec<i64> = d.index_entries().iter().map(|e| e.timestamp).collect();
    assert_eq!(ts, vec![0, 1024]);

    // 0.128 s -> timestamp 1024 in the 1/8000 time base.
    d.read_seek_time(&mut ctx, &mut io, 128_000).unwrap();
    // The scan read up to the first keyframe past 1024 and indexed it.
    let ts: Vec<i64> = d.index_entries().iter().map(|e| e.timestamp).collect();
    assert_eq!(ts, vec![0, 1024, 2048]);
    // The seek landed on the packet at 1024 (same as ffprobe with a full
    // index, see S16_LONG_SEEKS).
    let mut got = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => got.push((p.data().len(), p.pts, p.pos)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert_eq!(
        got,
        vec![(2048, 1024, 2094), (2048, 2048, 4146), (1856, 3072, 6198)]
    );
}

/// Error paths of the full seek flow.
#[test]
fn oracle_voc_seek_errors() {
    let data = load_hex("tests/fixtures/s16_long.voc.hex");
    let mut ctx = AVFormatContext::new("s16_long.voc");
    let mut io = MemoryIo::from_slice(&data);
    let mut d = VocDemuxer::new();
    // No stream yet: av_find_default_stream_index() -> -1.
    assert_eq!(d.read_seek_frame(&mut ctx, &mut io, -1, 0, 0).unwrap_err(), -1);
    // Explicit stream index is bounds-checked by av_seek_frame -> EINVAL.
    assert_eq!(d.read_seek_frame(&mut ctx, &mut io, 0, 0, 0).unwrap_err(), -22);

    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(d.data_offset(), 26);
    d.read_packet(&mut ctx, &mut io).unwrap();

    // Before the first index entry: seek_frame_generic gives up early.
    assert_eq!(
        d.read_seek_frame(&mut ctx, &mut io, 0, -8, AVSEEK_FLAG_BACKWARD)
            .unwrap_err(),
        -1
    );
    // Exact entry 0 with BACKWARD succeeds directly.
    d.read_seek_frame(&mut ctx, &mut io, 0, 0, AVSEEK_FLAG_BACKWARD)
        .unwrap();
    assert_eq!(d.read_packet(&mut ctx, &mut io).unwrap().pts, 0);
}
