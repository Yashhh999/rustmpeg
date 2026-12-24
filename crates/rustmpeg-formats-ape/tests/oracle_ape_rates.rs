//! Differential oracle for APE containers across sample rates, channels and
//! bit depths, against the system FFmpeg 9.1 (Gyan full build).
//!
//! `tests/ape_rates/oracle_ape_rates.txt` records:
//! * `PROBE`/`STREAM`/`FMTDURATION`/`PACKET` from
//!   `ffprobe -show_format -show_streams -show_data -show_packets`,
//! * `PCM`: FNV-1a 32 of `ffmpeg -f s16le` (16-bit) / `-f s32le` (24-bit)
//!   decoded bytes,
//! * `SEEK`: packet pts printed by `ffprobe -read_intervals <us>%` - the exact
//!   `avformat_seek_file(ctx, -1, -INT64_MAX, us, INT64_MAX, 0)` call
//!   [`rustmpeg_formats_ape::ApeDemuxer::read_seek_time`] makes.
//!
//! The fixtures are valid APEv2 containers based on the decodable frames of
//! `fixtures/multi4.ape` (mono 16-bit, 4 frames) and
//! `fixtures/v3990_stereo48k24.ape` (stereo 24-bit, 1 frame) with the
//! header sample rate set to the value in the name: FFmpeg has no APE
//! encoder, so these are the real containers its APE demuxer/decoder accept
//! (probe score 100, PCM compared against `ffmpeg`). Every oracle line was
//! produced by the system `ffprobe`/`ffmpeg` 9.1; the static file makes the
//! test runnable without FFmpeg installed, and `live_ffmpeg_decode_matches`
//! re-checks the PCM hashes against the system `ffmpeg` when present.

mod common;

use std::collections::BTreeMap;

use common::{demux_all, hex_bytes};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_APE};
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::ApeDecoder;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_ape::ApeDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVPacket};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct StreamOracle {
    codec: String,
    sample_rate: i32,
    channels: i32,
    bits: i32,
    time_base: String,
    start_pts: i64,
    duration_ts: i64,
    nb_frames: i64,
    extra_size: usize,
    extra: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PktRec {
    stream: i32,
    pts: i64,
    dts: i64,
    size: usize,
    duration: i64,
    key: bool,
}

#[derive(Debug, Clone, Default)]
struct Oracle {
    probe: i32,
    stream: StreamOracle,
    fmt_duration: i64,
    packets: Vec<PktRec>,
    pcm_hash: String,
    pcm_len: usize,
    seeks: Vec<(i64, Vec<i64>)>,
}

fn parse_pts_list(s: &str) -> Vec<i64> {
    if s.is_empty() {
        Vec::new()
    } else {
        s.split(',')
            .map(|v| v.parse().expect("pts"))
            .collect()
    }
}

fn load_oracle() -> BTreeMap<String, Oracle> {
    let text = include_str!("ape_rates/oracle_ape_rates.txt");
    let mut map = BTreeMap::new();
    let mut name = String::new();
    let mut cur = Oracle::default();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('|').collect();
        match f[0] {
            "FILE" => {
                name = f[1].to_string();
                cur = Oracle::default();
            }
            "PROBE" => cur.probe = f[1].parse().expect("probe"),
            "STREAM" => {
                cur.stream = StreamOracle {
                    codec: f[1].to_string(),
                    sample_rate: f[2].parse().expect("sample rate"),
                    channels: f[3].parse().expect("channels"),
                    bits: f[4].parse().expect("bits"),
                    time_base: f[5].to_string(),
                    start_pts: f[6].parse().expect("start pts"),
                    duration_ts: f[7].parse().expect("duration ts"),
                    nb_frames: f[8].parse().expect("nb frames"),
                    extra_size: f[9].parse().expect("extradata size"),
                    extra: hex_bytes(f[10]),
                };
            }
            "FMTDURATION" => cur.fmt_duration = f[1].parse().expect("format duration"),
            "PACKET" => cur.packets.push(PktRec {
                stream: f[1].parse().expect("stream"),
                pts: f[2].parse().expect("pts"),
                dts: f[3].parse().expect("dts"),
                size: f[4].parse().expect("size"),
                duration: f[5].parse().expect("duration"),
                key: f[6] == "K",
            }),
            "PCM" => {
                cur.pcm_hash = f[1].to_string();
                cur.pcm_len = f[2].parse().expect("pcm len");
            }
            "SEEK" => cur
                .seeks
                .push((f[1].parse().expect("seek target"), parse_pts_list(f[2]))),
            "END" => {
                map.insert(std::mem::take(&mut name), std::mem::take(&mut cur));
            }
            other => panic!("unknown oracle line kind {other}"),
        }
    }
    map
}

fn rate_fixture(name: &str) -> Vec<u8> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/ape_rates")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("read fixture {}: {e}", p.display()))
}

fn fnv1a32(data: &[u8]) -> String {
    let mut h: u32 = 0x811C_9DC5;
    for &b in data {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    format!("{h:08x}")
}

fn rec_of(p: &AVPacket) -> PktRec {
    PktRec {
        stream: p.stream_index,
        pts: p.pts,
        dts: p.dts,
        size: p.size(),
        duration: p.duration,
        key: p.is_key(),
    }
}

/// Decode all packets and return the packed little-endian PCM bytes
/// (interleaved channels, 2 bytes/sample for 16-bit APE, 4 bytes/sample for
/// 24-bit APE - matching `ffmpeg`'s pcm_s16le / pcm_s32le output).
fn decode_pcm(par: &rustmpeg_codec_core::codec_par::AVCodecParameters, packets: &[AVPacket]) -> Vec<u8> {
    let bps = if par.bits_per_coded_sample == 24 { 4 } else { 2 };
    let mut dec = ApeDecoder::new();
    dec.open(par).expect("open APE decoder");
    let mut out = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        dec.send_packet(Some(p))
            .unwrap_or_else(|e| panic!("send packet {i}: {e}"));
        while let Ok(frame) = dec.receive_frame() {
            let channels = frame.channels as usize;
            let n = frame.nb_samples as usize;
            for sample in 0..n {
                for ch in 0..channels {
                    let plane = frame.plane(ch);
                    let off = sample * bps;
                    out.extend_from_slice(&plane[off..off + bps]);
                }
            }
        }
    }
    out
}

#[test]
fn rate_fixtures_match_ffprobe_oracle() {
    let oracle = load_oracle();
    assert_eq!(oracle.len(), 15, "all rate fixtures are covered");
    for (name, o) in &oracle {
        let data = rate_fixture(name);
        assert_eq!(
            ApeDemuxer::probe_bytes(&data),
            o.probe,
            "{name}: probe score"
        );
        let d = demux_all(&data);
        assert_eq!(d.ctx.format_name, "ape", "{name}: format name");
        assert_eq!(
            d.ctx.format_long_name, "Monkey's Audio",
            "{name}: long name"
        );
        assert_eq!(d.ctx.streams.len(), 1, "{name}: stream count");
        let st = &d.ctx.streams[0];
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_APE, "{name}: codec id");
        assert_eq!(
            st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO,
            "{name}: codec type"
        );
        assert_eq!(st.codecpar.codec_tag, u32::from_le_bytes(*b"APE "), "{name}: codec tag");
        assert_eq!(o.stream.codec, "ape");
        assert_eq!(
            st.codecpar.sample_rate, o.stream.sample_rate,
            "{name}: sample rate"
        );
        assert_eq!(
            st.codecpar.ch_layout.nb_channels, o.stream.channels,
            "{name}: channels"
        );
        assert_eq!(
            st.codecpar.bits_per_coded_sample, o.stream.bits,
            "{name}: bits"
        );
        assert_eq!(
            format!("{}/{}", st.time_base.num, st.time_base.den),
            o.stream.time_base,
            "{name}: time base"
        );
        assert_eq!(st.start_time, o.stream.start_pts, "{name}: start pts");
        assert_eq!(st.duration, o.stream.duration_ts, "{name}: duration ts");
        assert_eq!(st.nb_frames, o.stream.nb_frames, "{name}: nb_frames");
        assert_eq!(st.codecpar.extradata, o.stream.extra, "{name}: extradata");
        assert_eq!(
            st.codecpar.extradata.len(),
            o.stream.extra_size,
            "{name}: extradata size"
        );
        assert_eq!(d.ctx.start_time, 0, "{name}: ctx start time");
        assert_eq!(d.ctx.duration, o.fmt_duration, "{name}: format duration");

        let ours: Vec<PktRec> = d.packets.iter().map(rec_of).collect();
        assert_eq!(ours, o.packets, "{name}: packet records");

        // The demuxed packets decode to the exact PCM ffmpeg 9.1 produces.
        let pcm = decode_pcm(&st.codecpar, &d.packets);
        assert_eq!(pcm.len(), o.pcm_len, "{name}: decoded PCM length");
        assert_eq!(fnv1a32(&pcm), o.pcm_hash, "{name}: decoded PCM FNV-1a");

        // read_seek_time == ffprobe -read_intervals <us>% (BACKWARD interval
        // seek through avformat_seek_file). Each target is followed by reading
        // the remaining packets.
        for (target_us, want_pts) in &o.seeks {
            let mut sdemux = ApeDemuxer::new();
            let mut sctx = AVFormatContext::new(name);
            let mut io = MemoryIo::from_slice(&data);
            sdemux
                .read_header(&mut sctx, &mut io)
                .unwrap_or_else(|e| panic!("{name}: read_header {e}"));
            sdemux
                .read_seek_time(&mut sctx, &mut io, *target_us)
                .unwrap_or_else(|e| panic!("{name}: seek {target_us}us: {e}"));
            let mut got = Vec::new();
            loop {
                match sdemux.read_packet(&mut sctx, &mut io) {
                    Ok(p) => got.push(p.pts),
                    Err(e) => {
                        assert_eq!(e, AVERROR_EOF, "{name}: clean EOF after seek {target_us}us");
                        break;
                    }
                }
            }
            assert_eq!(
                &got, want_pts,
                "{name}: pts after seek to {target_us}us"
            );
        }
    }
}

fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if !c.components().any(|x| x.as_os_str() == "target") && c.is_file() {
            return Some(c.into_os_string());
        }
    }
    None
}

#[test]
fn live_ffmpeg_decode_matches() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping live rate decode oracle");
        return;
    };
    let oracle = load_oracle();
    for (name, o) in &oracle {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/ape_rates")
            .join(name);
        let pcm_fmt = if o.stream.bits == 24 { "s32le" } else { "s16le" };
        let out = std::process::Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-i"])
            .arg(&path)
            .args(["-f", pcm_fmt, "-c:a", &format!("pcm_{pcm_fmt}"), "-"])
            .output()
            .expect("run ffmpeg");
        assert!(
            out.status.success(),
            "{name}: ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout.len(), o.pcm_len, "{name}: live PCM length");
        assert_eq!(fnv1a32(&out.stdout), o.pcm_hash, "{name}: live PCM FNV-1a");
    }
}

#[test]
fn seek_targets_are_monotonic_and_cover_every_frame() {
    // The oracle's SEEK targets are derived from sample positions
    // [0, 19, 20, 40, 60, 81]; the last one is past the end and must land on
    // the final frame purely because avformat_seek_file resolves to
    // AVSEEK_FLAG_BACKWARD.
    let oracle = load_oracle();
    for (name, o) in &oracle {
        assert_eq!(o.seeks.len(), 6, "{name}: six seek targets");
        let ts: Vec<i64> = o.seeks.iter().map(|(t, _)| *t).collect();
        assert!(
            ts.windows(2).all(|w| w[0] < w[1]),
            "{name}: targets strictly increasing: {ts:?}"
        );
        let last = o.seeks.last().unwrap();
        assert_eq!(
            last.1.last().copied(),
            o.packets.last().map(|p| p.pts),
            "{name}: final target lands on the last frame"
        );
        // Every frame timestamp appears as a landing point.
        let firsts: Vec<i64> = o
            .seeks
            .iter()
            .map(|(_, pts)| *pts.first().expect("non-empty seek output"))
            .collect();
        for p in &o.packets {
            assert!(
                firsts.contains(&p.pts),
                "{name}: frame pts {} covered by a seek target",
                p.pts
            );
        }
    }
}
