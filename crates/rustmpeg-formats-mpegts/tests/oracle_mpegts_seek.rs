//! Differential tests for MPEG-TS timestamp seeking against FFmpeg 9.1.
//!
//! The oracle is `ffprobe -read_intervals <T>%`, i.e.
//! `avformat_seek_file(ctx, -1, -INT64_MAX, T_seconds, INT64_MAX, 0)` followed by
//! reading packets to EOF (see `ffprobe.c: read_interval_packets`). The
//! demuxer side is [`MpegTsDemuxer::read_seek_time`] over the literal
//! `libavformat/seek.c` port, with `mpegts_get_dts` as `read_timestamp`.
//!
//! ffprobe runs `avformat_find_stream_info()` before seeking; the test primes
//! the demuxer the same way (read packets from the start until EOF) so the
//! timestamp wrap reference and stream state match. Packet lines are compared
//! per stream (the cross-stream interleaving depends on the exact parser
//! delays, see `oracle_mpegts_demux.rs`).

#![allow(clippy::doc_markdown)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_mpegts::{MpegTsDemuxer, MpegTsRawDemuxer};
use rustmpeg_util::{av_md5_digest, pkt_flag, AVPacket, AV_NOPTS_VALUE, AVERROR_EOF};

fn fixture(name: &str) -> Vec<u8> {
    for dir in ["tests/demux", "tests/fixtures"] {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir).join(name);
        if p.exists() {
            return std::fs::read(&p)
                .unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()));
        }
    }
    panic!("fixture {name} not found")
}

fn fixture_dir_for(name: &str) -> PathBuf {
    for dir in ["tests/demux", "tests/fixtures"] {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
        if p.join(name).exists() {
            return p;
        }
    }
    panic!("fixture {name} not found")
}

/// True when `candidate` is a real FFmpeg ffprobe (not the workspace's own
/// `ffprobe` CLI that cargo puts on the test PATH).
fn is_oracle_binary(candidate: &Path) -> bool {
    if !candidate.exists() {
        return false;
    }
    match Command::new(candidate).arg("-version").output() {
        Ok(o) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            o.status.success()
                && text.contains("version")
                && text.contains("FFmpeg developers")
                && !text.contains("rustmpeg")
        }
        Err(_) => false,
    }
}

fn ffprobe_path() -> PathBuf {
    let exe = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(exe));
        }
        candidates.push(p);
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in std::env::split_paths(&paths) {
            candidates.push(dir.join(exe));
        }
    }
    candidates.push(
        PathBuf::from(r"C:\Users\gupta\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")
            .join(exe),
    );
    for c in &candidates {
        if is_oracle_binary(c) {
            return c.clone();
        }
    }
    PathBuf::from(exe)
}

fn ts_str(v: i64) -> String {
    if v == AV_NOPTS_VALUE {
        "N/A".to_string()
    } else {
        v.to_string()
    }
}

fn pos_str(v: i64) -> String {
    if v < 0 {
        "N/A".to_string()
    } else {
        v.to_string()
    }
}

fn flags_str(flags: i32) -> String {
    let mut s = String::new();
    s.push(if flags & pkt_flag::KEY != 0 { 'K' } else { '_' });
    s.push(if flags & pkt_flag::CORRUPT != 0 { 'C' } else { '_' });
    s.push(if flags & pkt_flag::DISCARD != 0 { 'D' } else { '_' });
    s
}

#[allow(clippy::format_collect)]
fn md5_hex(data: &[u8]) -> String {
    av_md5_digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn packet_line(p: &AVPacket) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}|{}",
        p.stream_index,
        ts_str(p.pts),
        ts_str(p.dts),
        p.size(),
        pos_str(p.pos),
        flags_str(p.flags),
        md5_hex(p.data())
    )
}

/// `ffprobe -read_intervals <intervals> -show_packets ...`, as packet lines.
///
/// The invocation is repeated and the most frequent output kept: this ffprobe
/// 9.1 build intermittently returns from `av_read_frame()` with an error right
/// after a seek (observed as a truncated packet list with exit code 0,
/// independent of this crate). The complete run is the modal result; ties are
/// broken by the longest output (a truncated run only loses lines).
fn oracle_packets(name: &str, intervals: &str) -> Vec<String> {
    const RUNS: usize = 7;
    let mut runs: Vec<Vec<String>> = (0..RUNS).map(|_| oracle_packets_once(name, intervals)).collect();
    // Modal output; ties broken by the longest (truncated runs only lose
    // lines).
    let mut best_idx = 0;
    let mut best_key = (0usize, 0usize);
    for (i, run) in runs.iter().enumerate() {
        let count = runs.iter().filter(|r| *r == run).count();
        let key = (count, run.len());
        if key > best_key {
            best_key = key;
            best_idx = i;
        }
    }
    runs.swap_remove(best_idx)
}

fn oracle_packets_once(name: &str, intervals: &str) -> Vec<String> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-read_intervals",
            intervals,
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags,data_hash",
            "-show_data_hash",
            "md5",
            "-of",
            "csv=p=0",
        ])
        .arg(fixture_dir_for(name).join(name))
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe ({}) failed: {}",
        ffprobe_path().display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 7, "unexpected ffprobe csv line: {l}");
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                f[0],
                f[1],
                f[2],
                f[3],
                f[4],
                f[5],
                f[6].strip_prefix("MD5:").unwrap_or(f[6])
            )
        })
        .collect()
}

/// Our side of the ffprobe pipeline: read_header, the find_stream_info
/// consumption (all packets), then for every target `read_seek_time` and
/// packets to EOF (the interval loop of ffprobe).
fn our_packets(name: &str, targets_us: &[i64]) -> Vec<String> {
    let data = fixture(name);
    let mut demux = MpegTsDemuxer::new();
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    // avformat_find_stream_info() consumes packets from the start; this
    // establishes the wrap reference exactly like ffprobe.
    while demux.read_packet(&mut ctx, &mut io).is_ok() {}
    let mut lines = Vec::new();
    for &target_us in targets_us {
        demux
            .read_seek_time(&mut ctx, &mut io, target_us)
            .expect("read_seek_time");
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => lines.push(packet_line(&p)),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "expected clean EOF after seek");
                    break;
                }
            }
        }
    }
    lines
}

/// `ffprobe -f mpegtsraw -compute_pcr 1 -read_intervals <intervals>
/// -show_entries packet=...`: the oracle for `MpegTsRawDemuxer::read_seek_time`
/// (`mpegts_get_dts` over `mpegts_raw_read_packet`).
fn oracle_raw_packets(name: &str, intervals: &str) -> Vec<String> {
    let mut runs: Vec<Vec<String>> = (0..7)
        .map(|_| oracle_raw_packets_once(name, intervals))
        .collect();
    let mut best_idx = 0;
    let mut best_key = (0usize, 0usize);
    for (i, run) in runs.iter().enumerate() {
        let count = runs.iter().filter(|r| *r == run).count();
        let key = (count, run.len());
        if key > best_key {
            best_key = key;
            best_idx = i;
        }
    }
    runs.swap_remove(best_idx)
}

fn oracle_raw_packets_once(name: &str, intervals: &str) -> Vec<String> {
    let out = Command::new(ffprobe_path())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "mpegtsraw",
            "-compute_pcr",
            "1",
            "-read_intervals",
            intervals,
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags,data_hash",
            "-show_data_hash",
            "md5",
            "-of",
            "csv=p=0",
        ])
        .arg(fixture_dir_for(name).join(name))
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe ({}) failed: {}",
        ffprobe_path().display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.trim().split(',').collect();
            assert!(f.len() >= 7, "unexpected ffprobe csv line: {l}");
            format!(
                "{}|{}|{}|{}|{}|{}|{}",
                f[0],
                f[1],
                f[2],
                f[3],
                f[4],
                f[5],
                f[6].strip_prefix("MD5:").unwrap_or(f[6])
            )
        })
        .collect()
}

/// Our side of the `mpegtsraw` seek: read_header, then for every target
/// `read_seek_time` and packets to EOF. `avformat_find_stream_info()` on
/// `mpegtsraw` reads no packets (the single DATA stream is complete after
/// `read_header`), so no priming read happens here either.
fn our_raw_packets(name: &str, targets_us: &[i64]) -> Vec<String> {
    let data = fixture(name);
    let mut demux = MpegTsRawDemuxer::new();
    demux.set_compute_pcr(true);
    let mut ctx = AVFormatContext::new(name);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("raw read_header");
    assert_eq!(ctx.streams.len(), 1);
    let mut lines = Vec::new();
    for &target_us in targets_us {
        demux
            .read_seek_time(&mut ctx, &mut io, target_us)
            .expect("raw read_seek_time");
        loop {
            match demux.read_packet(&mut ctx, &mut io) {
                Ok(p) => lines.push(packet_line(&p)),
                Err(e) => {
                    assert_eq!(e, AVERROR_EOF, "raw: expected clean EOF after seek");
                    break;
                }
            }
        }
    }
    lines
}

fn check_raw_seek(name: &str, label: &str, target_us: i64) {
    let ours = our_raw_packets(name, &[target_us]);
    let oracle = oracle_raw_packets(name, &format!("{label}%"));
    assert_eq!(
        ours.len(),
        oracle.len(),
        "{name} raw @ {label}s: packet count (ours {} vs oracle {})",
        ours.len(),
        oracle.len()
    );
    for (i, (x, y)) in ours.iter().zip(oracle.iter()).enumerate() {
        assert_eq!(x, y, "{name} raw @ {label}s: packet {i}");
    }
}

#[test]
fn raw_seek_before_first_dts_starts_at_packet_after_seek_point() {
    // Target before the first estimated raw DTS: ff_gen_search returns the
    // aligned position of the first packet and `mpegts_get_dts` leaves it at
    // pkt.pos, so reading starts at the second TS packet.
    check_raw_seek("oracle_mpeg2_mp2.ts", "-4", -4_000_000);
    check_raw_seek("raw_pcr.ts", "-1", -1_000_000);
}

#[test]
fn raw_seek_after_estimated_start_matches_oracle() {
    // The raw read path estimates PCRs sequentially; a candidate position
    // that is not reached by sequential reads sees the stale `cur_pcr`,
    // which is what upstream's interpolation compares (both sides end at
    // EOF with no packets here).
    check_raw_seek("oracle_mpeg2_mp2.ts", "0.5", 500_000);
    check_raw_seek("raw_pcr.ts", "0.2", 200_000);
}

fn group_by_stream(lines: &[String]) -> BTreeMap<i32, Vec<String>> {
    let mut map: BTreeMap<i32, Vec<String>> = BTreeMap::new();
    for l in lines {
        let stream: i32 = l
            .split('|')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("bad packet line: {l}"));
        map.entry(stream).or_default().push(l.clone());
    }
    map
}

fn check_seek(name: &str, label: &str, target_us: i64) {
    check_seek_targets(name, &format!("{label}%"), &[target_us], label);
}

fn check_seek_targets(name: &str, intervals: &str, targets_us: &[i64], label: &str) {
    let ours = our_packets(name, targets_us);
    let oracle = oracle_packets(name, intervals);
    let a = group_by_stream(&ours);
    let b = group_by_stream(&oracle);
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        b.keys().collect::<Vec<_>>(),
        "{name} @ {label}s: stream set differs\n  ours({} lines): {:?}\n  oracle({} lines): {:?}",
        ours.len(),
        ours.iter().take(3).collect::<Vec<_>>(),
        oracle.len(),
        oracle.iter().take(3).collect::<Vec<_>>()
    );
    for (stream, exp) in &b {
        let got = &a[stream];
        assert_eq!(
            got.len(),
            exp.len(),
            "{name} @ {label}s: stream {stream} packet count (ours {} vs oracle {})",
            got.len(),
            exp.len()
        );
        for (i, (x, y)) in got.iter().zip(exp.iter()).enumerate() {
            assert_eq!(x, y, "{name} @ {label}s: stream {stream} packet {i}");
        }
    }
    // Nothing was printed for the interval: both sides are empty.
    if oracle.is_empty() {
        assert!(ours.is_empty(), "{name} @ {label}s: oracle empty, ours not");
    }
}

#[test]
fn seek_mpeg2_mp2() {
    for (t, us) in [
        ("0", 0),
        ("0.05", 50_000),
        ("0.1", 100_000),
        ("0.15", 150_000),
        ("0.5", 500_000),
    ] {
        check_seek("mpeg2_mp2.ts", t, us);
    }
}

#[test]
fn seek_h264_aac() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000), ("0.15", 150_000)] {
        check_seek("h264_aac.ts", t, us);
    }
}

#[test]
fn seek_hevc_only() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000)] {
        check_seek("hevc_only.ts", t, us);
    }
}

#[test]
fn seek_ac3_only() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000)] {
        check_seek("ac3_only.ts", t, us);
    }
}

#[test]
fn seek_multi_stream() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000), ("0.15", 150_000)] {
        check_seek("multi_stream.ts", t, us);
    }
}

#[test]
fn seek_m2ts() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000)] {
        check_seek("mpeg2_ac3.m2ts", t, us);
    }
}

#[test]
fn seek_wrap_33bit() {
    for (t, us) in [("0.05", 50_000), ("0.1", 100_000), ("0.15", 150_000)] {
        check_seek("wrap_33bit.ts", t, us);
    }
}

#[test]
fn seek_raw_pcr() {
    for (t, us) in [("0.1", 100_000), ("0.2", 200_000), ("0.3", 300_000)] {
        check_seek("raw_pcr.ts", t, us);
    }
}

#[test]
fn seek_id3_meta() {
    check_seek("id3_meta.ts", "0.02", 20_000);
}

#[test]
fn seek_long_mpeg2_mp2() {
    for (t, us) in [
        ("1", 1_000_000),
        ("3.5", 3_500_000),
        ("7", 7_000_000),
        ("11", 11_000_000),
        ("20", 20_000_000),
    ] {
        check_seek("long_mpeg2_mp2.ts", t, us);
    }
}

#[test]
fn seek_oracle_fixtures() {
    for name in [
        "oracle_mpeg2_mp2.ts",
        "oracle_h264_ac3.ts",
        "oracle_h264_aac.ts",
    ] {
        for (t, us) in [("0.2", 200_000), ("0.5", 500_000), ("0.8", 800_000)] {
            check_seek(name, t, us);
        }
    }
}

#[test]
fn seek_twice_matches_multi_interval() {
    // `-read_intervals "A,B"` performs two seeks in one ffprobe process: the
    // index entries added by the first search stay in the AVStream (FFStream)
    // and bound the second search. `read_seek_file` keeps them in StreamState
    // the same way.
    check_seek_targets("mpeg2_mp2.ts", "0.05%,0.15%", &[50_000, 150_000], "0.05,0.15");
    check_seek_targets(
        "long_mpeg2_mp2.ts",
        "2%,6%,10%",
        &[2_000_000, 6_000_000, 10_000_000],
        "2,6,10",
    );
}
