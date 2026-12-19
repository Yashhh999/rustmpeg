//! Differential tests for the raw PCM demuxers/muxers (`pcm.c`,
//! `pcmdec.c`, `pcmenc.c` ports) against the system FFmpeg 9.1 oracle.
//!
//! Fixtures under `tests/fixtures/` were generated with:
//!
//! ```text
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.1 -ac 1 \
//!        -c:a pcm_<fmt> -f <fmt> pcm_sine_<fmt>.raw
//! ```
//!
//! Three comparisons per format:
//! - demuxer stream metadata vs `ffprobe -show_streams`
//! - raw packets (`-fflags +nofillin+noparse`) vs `ffprobe -show_packets`:
//!   exact port of `ff_pcm_read_packet` output (stream, pts/dts N/A, size,
//!   pos, flags)
//! - muxer output vs the fixture and vs `ffmpeg -c copy`, byte-identical
//!
//! Plus a seek check: `ff_pcm_read_seek(400 samples)` must land on byte 800
//! and the tail must equal `ffmpeg -ss 0.05`.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat, OutputFormat};
use rustmpeg_formats_mpegps::{
    AV_CHANNEL_LAYOUT_MONO, PcmAudioDemuxerContext, PcmDemuxer, PcmMuxer, ff_pcm_read_seek,
    find_demux_format, find_mux_format,
};
use rustmpeg_util::{AV_NOPTS_VALUE, AVERROR_EOF, AVPacket};

/// (raw format name, ffmpeg codec name, fixture file) — every `PCMDEF` entry.
const FORMATS: &[(&str, &str, &str)] = &[
    ("s16le", "pcm_s16le", "pcm_sine_s16le.raw"),
    ("s16be", "pcm_s16be", "pcm_sine_s16be.raw"),
    ("s24le", "pcm_s24le", "pcm_sine_s24le.raw"),
    ("s24be", "pcm_s24be", "pcm_sine_s24be.raw"),
    ("s32le", "pcm_s32le", "pcm_sine_s32le.raw"),
    ("s32be", "pcm_s32be", "pcm_sine_s32be.raw"),
    ("f32le", "pcm_f32le", "pcm_sine_f32le.raw"),
    ("f32be", "pcm_f32be", "pcm_sine_f32be.raw"),
    ("f64be", "pcm_f64be", "pcm_sine_f64be.raw"),
    ("f64le", "pcm_f64le", "pcm_sine_f64le.raw"),
    ("s8", "pcm_s8", "pcm_sine_s8.raw"),
    ("u8", "pcm_u8", "pcm_sine_u8.raw"),
    ("u16be", "pcm_u16be", "pcm_sine_u16be.raw"),
    ("u16le", "pcm_u16le", "pcm_sine_u16le.raw"),
    ("u24be", "pcm_u24be", "pcm_sine_u24be.raw"),
    ("u24le", "pcm_u24le", "pcm_sine_u24le.raw"),
    ("u32be", "pcm_u32be", "pcm_sine_u32be.raw"),
    ("u32le", "pcm_u32le", "pcm_sine_u32le.raw"),
    ("alaw", "pcm_alaw", "pcm_sine_alaw.raw"),
    ("mulaw", "pcm_mulaw", "pcm_sine_mulaw.raw"),
    ("vidc", "pcm_vidc", "pcm_sine_vidc.raw"),
];

const SAMPLE_RATE: i32 = 8000;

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

fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("rustmpeg_pcm_{}_{name}", std::process::id()))
}

fn demux_opts() -> PcmAudioDemuxerContext {
    PcmAudioDemuxerContext {
        sample_rate: SAMPLE_RATE,
        ch_layout: AV_CHANNEL_LAYOUT_MONO,
    }
}

fn our_demux(
    fmt: &'static rustmpeg_formats_mpegps::PcmFormat,
    data: &[u8],
) -> (AVFormatContext, Vec<AVPacket>) {
    let mut d = PcmDemuxer::new(fmt);
    d.opts = demux_opts();
    let mut ctx = AVFormatContext::new("t.raw");
    let mut io = MemoryIo::from_slice(data);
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
    (ctx, pkts)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    pos: Option<i64>,
    key: bool,
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "N/A" || s.is_empty() {
        None
    } else {
        s.parse().ok()
    }
}

fn oracle_packets(path: &Path, fmt: &str, opts: &[&str]) -> Vec<PktRec> {
    let mut cmd = Command::new(oracle_bin("ffprobe"));
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    cmd.args(["-fflags", "+nofillin+noparse", "-f", fmt]);
    cmd.args(opts);
    let out = cmd
        .args([
            "-show_entries",
            "packet=stream_index,pts,dts,size,pos,flags",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {fmt} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.trim().split(',').collect();
            assert!(f.len() >= 6, "unexpected ffprobe csv line: {line}");
            PktRec {
                stream: f[0].parse().unwrap(),
                pts: parse_opt_i64(f[1]),
                dts: parse_opt_i64(f[2]),
                size: f[3].parse().unwrap(),
                pos: parse_opt_i64(f[4]),
                key: f[5].starts_with('K'),
            }
        })
        .collect()
}

fn oracle_streams(path: &Path, fmt: &str, opts: &[&str]) -> (String, i32, i32, String) {
    let mut cmd = Command::new(oracle_bin("ffprobe"));
    cmd.args(["-hide_banner", "-loglevel", "error", "-f", fmt]);
    cmd.args(opts);
    let out = cmd
        .args([
            "-show_entries",
            "stream=codec_name,sample_rate,channels,time_base",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("run oracle ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {fmt} streams failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.trim();
    let f: Vec<&str> = line.split(',').collect();
    assert_eq!(f.len(), 4, "unexpected stream csv line: {line}");
    (
        f[0].to_string(),
        f[1].parse().unwrap(),
        f[2].parse().unwrap(),
        f[3].to_string(),
    )
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: (p.pts != AV_NOPTS_VALUE).then_some(p.pts),
        dts: (p.dts != AV_NOPTS_VALUE).then_some(p.dts),
        size: p.size(),
        pos: (p.pos >= 0).then_some(p.pos),
        key: p.flags & rustmpeg_util::pkt_flag::KEY != 0,
    }
}

#[test]
fn pcm_demuxers_match_oracle() {
    for (fmt, codec_name, file) in FORMATS {
        let data = fixture(file);
        let path = Path::new("tests/fixtures").join(file);
        let spec = find_demux_format(fmt).unwrap();
        let (ctx, pkts) = our_demux(spec, &data);

        // stream metadata
        assert_eq!(ctx.streams.len(), 1, "{fmt}: stream count");
        let st = &ctx.streams[0];
        assert_eq!(
            st.codecpar.codec_type,
            rustmpeg_format_core::format::media_type::AUDIO
        );
        assert_eq!(st.codecpar.sample_rate, SAMPLE_RATE);
        assert_eq!(st.codecpar.ch_layout.nb_channels, 1);
        let (oname, orate, och, otb) =
            oracle_streams(&path, fmt, &["-sample_rate", "8000", "-ch_layout", "mono"]);
        assert_eq!(oname, *codec_name, "{fmt}: oracle codec_name");
        assert_eq!(orate, st.codecpar.sample_rate, "{fmt}: sample_rate");
        assert_eq!(och, st.codecpar.ch_layout.nb_channels, "{fmt}: channels");
        assert_eq!(
            otb,
            format!("{}/{}", st.time_base.num, st.time_base.den),
            "{fmt}: time_base"
        );

        // packets
        let ours: Vec<PktRec> = pkts.iter().map(rec_of).collect();
        let oracle = oracle_packets(&path, fmt, &["-sample_rate", "8000", "-ch_layout", "mono"]);
        assert_eq!(ours, oracle, "{fmt}: packet list");

        // payload round-trips the fixture
        let payload: Vec<u8> = pkts.iter().flat_map(|p| p.data().to_vec()).collect();
        assert_eq!(payload, data, "{fmt}: demuxed payload");
    }
}

#[test]
fn sln_demuxer_matches_oracle() {
    let data = fixture("pcm_sine_s16le.raw");
    let path = Path::new("tests/fixtures").join("pcm_sine_s16le.raw");
    let mut d = PcmDemuxer::new_sln();
    let mut ctx = AVFormatContext::new("t.sln");
    let mut io = MemoryIo::from_slice(&data);
    d.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.streams[0].codecpar.sample_rate, 8000);
    assert_eq!(ctx.streams[0].codecpar.ch_layout.nb_channels, 1);
    assert_eq!(
        ctx.streams[0].time_base,
        rustmpeg_util::AVRational::new(1, 8000)
    );

    let mut ours = Vec::new();
    loop {
        match d.read_packet(&mut ctx, &mut io) {
            Ok(p) => ours.push(rec_of(&p)),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    let oracle = oracle_packets(&path, "sln", &[]);
    assert_eq!(ours, oracle, "sln: packet list");
}

#[test]
fn pcm_muxers_match_oracle() {
    let ffmpeg = oracle_bin("ffmpeg");
    for (fmt, _codec_name, file) in FORMATS {
        let data = fixture(file);
        let (ctx, pkts) = our_demux(find_demux_format(fmt).unwrap(), &data);

        let mut mux = PcmMuxer::new(find_mux_format(fmt).unwrap());
        let mut octx = AVFormatContext::new("out.raw");
        octx.streams = ctx.streams.clone();
        let mut wio = MemoryIo::new_writable();
        mux.write_header(&mut octx, &mut wio).unwrap();
        for p in &pkts {
            mux.write_packet(&mut octx, &mut wio, p).unwrap();
        }
        mux.write_trailer(&mut octx, &mut wio).unwrap();
        let ours = wio.into_bytes();
        assert_eq!(ours, data, "{fmt}: mux output != fixture");

        // Oracle: raw demux -> raw mux with stream copy.
        let out_path = tmp_path(&format!("mux_{fmt}.raw"));
        let out = Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-y", "-f", fmt])
            .args(["-sample_rate", "8000", "-ch_layout", "mono", "-i"])
            .arg(Path::new("tests/fixtures").join(file))
            .args(["-c", "copy", "-f", fmt])
            .arg(&out_path)
            .output()
            .expect("run oracle ffmpeg");
        assert!(
            out.status.success(),
            "{fmt}: oracle mux failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let oracle = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_file(&out_path);
        assert_eq!(ours, oracle, "{fmt}: mux output != oracle");
    }
}

#[test]
fn pcm_seek_matches_oracle() {
    let data = fixture("pcm_sine_s16le.raw");
    let path = Path::new("tests/fixtures").join("pcm_sine_s16le.raw");
    let (ctx, _pkts) = our_demux(find_demux_format("s16le").unwrap(), &data);
    let st: &AVStream = &ctx.streams[0];

    // 400 samples at 8000 Hz = 0.05 s = 800 bytes (block_align 2).
    let mut io = MemoryIo::from_slice(&data);
    let cur_dts = ff_pcm_read_seek(&mut io, st, 0, 0, 400, 0).unwrap();
    assert_eq!(cur_dts, 400, "recomputed cur_dts");
    assert_eq!(AvioRead::avio_tell(&mut io), 800, "seek position");
    let mut tail = vec![0u8; data.len() - 800];
    assert_eq!(io.avio_read(&mut tail).unwrap(), tail.len());
    assert_eq!(tail, data[800..], "tail after seek");

    // Oracle: -ss before -i performs the demuxer seek.
    let out_path = tmp_path("seek.raw");
    let out = Command::new(oracle_bin("ffmpeg"))
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "0.05",
            "-f",
            "s16le",
        ])
        .args(["-sample_rate", "8000", "-ch_layout", "mono", "-i"])
        .arg(&path)
        .args(["-c", "copy", "-f", "s16le"])
        .arg(&out_path)
        .output()
        .expect("run oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle seek failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let oracle = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(tail, oracle, "post-seek tail != oracle -ss output");
}
