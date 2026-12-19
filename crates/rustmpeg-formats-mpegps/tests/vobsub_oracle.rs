//! Differential tests for the VobSub demuxer (port of the vobsub half of
//! `libavformat/mpeg.c`) against the system FFmpeg 9.1 oracle.
//!
//! Fixtures:
//! - `tests/fixtures/oracle_vobsub.idx`: a VobSub index with one `en` stream,
//!   two timestamps (00:00:00:500, 00:00:02:000), an `alt:` title and
//!   `langidx: 0`.
//! - `tests/fixtures/oracle_vobsub.sub`: a tiny MPEG-PS whose `PRIVATE_STREAM_1`
//!   subtitle PES (substream 0x20) packets start at the index's `filepos`
//!   offsets (12 and 52).
//!
//! Compared against `ffprobe -show_packets -show_data_hash md5` on the .idx:
//! stream metadata (codec, time base, id), packet pts/dts/size/pos/flags and
//! the MD5 of every packet payload.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, disposition};
use rustmpeg_formats_mpegps::VobSubDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVRational, av_md5_digest};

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

fn oracle_bin(name: &str) -> PathBuf {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("FFMPEG_ORACLE") {
        let p = PathBuf::from(&v);
        if p.is_dir() {
            candidates.push(p.join(&exe));
        }
        if let Some(parent) = p.parent() {
            candidates.push(parent.join(&exe));
        }
        candidates.push(p);
    }
    if let Ok(paths) = std::env::var("PATH") {
        for dir in paths.split(';') {
            if !dir.is_empty() {
                candidates.push(Path::new(dir).join(&exe));
            }
        }
    }
    candidates.push(
        PathBuf::from(r"C:\Users\gupta\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")
            .join(&exe),
    );
    for c in &candidates {
        if is_oracle_binary(c) {
            return c.clone();
        }
    }
    candidates.pop().unwrap()
}

fn fixture(name: &str) -> Vec<u8> {
    let p = Path::new("tests/fixtures").join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    key: bool,
    data_hash: Option<String>,
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        s.parse().ok()
    }
}

fn oracle_packets(path: &Path) -> Vec<PktRec> {
    let out = Command::new(oracle_bin("ffprobe"))
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_packets",
            "-show_data_hash",
            "md5",
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags,data_hash",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.trim().split(',').collect();
            assert!(f.len() >= 7, "unexpected ffprobe csv line: {line}");
            PktRec {
                stream: f[0].parse().unwrap(),
                pts: parse_opt_i64(f[1]),
                dts: parse_opt_i64(f[2]),
                size: f[3].parse().unwrap(),
                pos: parse_opt_i64(f[4]),
                key: f[5].starts_with('K'),
                data_hash: Some(f[6].to_string()),
            }
        })
        .collect()
}

fn oracle_streams(path: &Path) -> (String, String, String, String) {
    let out = Command::new(oracle_bin("ffprobe"))
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type,time_base,id",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe streams failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.trim();
    let f: Vec<&str> = line.split(',').collect();
    assert_eq!(f.len(), 4, "unexpected stream csv line: {line}");
    // csv field order follows AVStream: codec_name,codec_type,id,time_base
    (
        f[0].to_string(),
        f[1].to_string(),
        f[3].to_string(),
        f[2].to_string(),
    )
}

fn our_demux(idx: &[u8]) -> (VobSubDemuxer, AVFormatContext, Vec<rustmpeg_util::AVPacket>) {
    let mut d = VobSubDemuxer::new();
    let mut ctx = AVFormatContext::new("tests/fixtures/oracle_vobsub.idx");
    let mut io = MemoryIo::from_slice(idx);
    d.read_header(&mut ctx, &mut io).expect("read_header");
    let mut pkts = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF, "expected clean EOF");
                break;
            }
        }
    }
    (d, ctx, pkts)
}

#[test]
fn vobsub_probe_score() {
    let idx = fixture("oracle_vobsub.idx");
    let d = VobSubDemuxer::new();
    assert_eq!(InputFormat::probe(&d, &idx), 100);
    assert_eq!(InputFormat::probe(&d, b"garbage"), 0);
}

#[test]
fn vobsub_header_matches_oracle() {
    let idx = fixture("oracle_vobsub.idx");
    let path = Path::new("tests/fixtures/oracle_vobsub.idx");
    let (_d, ctx, _pkts) = our_demux(&idx);

    assert_eq!(ctx.streams.len(), 1, "stream count");
    let st = &ctx.streams[0];
    assert_eq!(st.id, 0, "stream id from `index: 0`");
    assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_DVD_SUBTITLE);
    assert_eq!(
        st.codecpar.codec_type,
        rustmpeg_format_core::format::media_type::SUBTITLE
    );
    assert_eq!(st.time_base, AVRational::new(1, 1000));
    assert!(
        st.disposition & disposition::DEFAULT != 0,
        "langidx default"
    );
    assert!(
        st.metadata
            .contains(&("language".to_string(), "en".to_string()))
    );
    assert!(
        st.metadata
            .contains(&("title".to_string(), "English".to_string()))
    );
    // Header lines before the first id:/alt: line become the extradata.
    assert_eq!(st.codecpar.extradata, b"size: 16x16\n");

    let (name, ty, tb, id) = oracle_streams(path);
    assert_eq!(name, "dvd_subtitle");
    assert_eq!(ty, "subtitle");
    assert_eq!(tb, "1/1000");
    assert_eq!(id, format!("0x{:x}", st.id));
}

#[test]
fn vobsub_packets_match_oracle() {
    let idx = fixture("oracle_vobsub.idx");
    let path = Path::new("tests/fixtures/oracle_vobsub.idx");
    let (_d, _ctx, pkts) = our_demux(&idx);

    let ours: Vec<PktRec> = pkts
        .iter()
        .map(|p| {
            let md5 = av_md5_digest(p.data());
            PktRec {
                stream: p.stream_index,
                pts: (p.pts != rustmpeg_util::AV_NOPTS_VALUE).then_some(p.pts),
                dts: (p.dts != rustmpeg_util::AV_NOPTS_VALUE).then_some(p.dts),
                size: p.size(),
                pos: (p.pos >= 0).then_some(p.pos),
                key: p.flags & rustmpeg_util::pkt_flag::KEY != 0,
                data_hash: Some(format!(
                    "MD5:{}",
                    md5.iter().map(|b| format!("{b:02x}")).collect::<String>()
                )),
            }
        })
        .collect();

    let oracle = oracle_packets(path);
    assert_eq!(ours.len(), oracle.len(), "packet count");
    for (i, (a, b)) in ours.iter().zip(oracle.iter()).enumerate() {
        assert_eq!(a.stream, b.stream, "pkt {i} stream");
        assert_eq!(a.pts, b.pts, "pkt {i} pts");
        assert_eq!(a.dts, b.dts, "pkt {i} dts");
        assert_eq!(a.size, b.size, "pkt {i} size");
        assert_eq!(a.pos, b.pos, "pkt {i} pos");
        assert_eq!(a.key, b.key, "pkt {i} key flag");
        assert_eq!(a.data_hash, b.data_hash, "pkt {i} payload md5");
    }
    // The reassembled payloads are exactly the SPU events embedded in .sub.
    assert_eq!(pkts[0].data().len(), 20);
    assert_eq!(pkts[1].data().len(), 16);
    assert_eq!(&pkts[0].data()[..2], &[0x00, 0x14]);
    assert_eq!(&pkts[1].data()[..2], &[0x00, 0x10]);
}

#[test]
fn vobsub_seek_matches_queue_semantics() {
    let idx = fixture("oracle_vobsub.idx");
    let (mut d, mut ctx, pkts) = our_demux(&idx);
    assert_eq!(pkts.len(), 2);

    // Positional seek by timestamp window: the search picks the last entry
    // with pts <= ts (upstream search_sub_ts), which for two entries is the
    // first one; it must be inside [min_ts, max_ts].
    d.read_seek2(&ctx, 0, 0, 1000, i64::MAX, 0).unwrap();
    assert_eq!(d.q[0].current_sub_idx, 0);

    // A min_ts beyond every selected pts is ERANGE.
    assert_eq!(
        d.read_seek2(&ctx, 0, 5000, 5000, i64::MAX, 0).unwrap_err(),
        -34
    );

    // Frame-index seek selects the second event.
    d.read_seek2(&ctx, 0, 0, 1, i64::MAX, 8).unwrap();
    assert_eq!(d.q[0].current_sub_idx, 1);

    // Byte seek is not implemented by the queue.
    assert_eq!(d.read_seek2(&ctx, 0, 0, 0, i64::MAX, 2).unwrap_err(), -38);

    // trait read_seek: multi-stream (-1) path rescales AV_TIME_BASE ticks.
    // ts = 1_000_000 us -> 1000 in 1/1000 time base.
    d.read_seek(&mut ctx, &mut MemoryIo::from_slice(&idx), 1_000_000, false)
        .unwrap();
    assert_eq!(d.q[0].current_sub_idx, 0);
}
