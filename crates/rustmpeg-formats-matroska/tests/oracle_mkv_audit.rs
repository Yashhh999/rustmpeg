//! Oracle differential for the release/9.1 Matroska demuxer port, covering
//! the fields added by the `matroskadec.c` audit: CodecPrivate extradata,
//! codec-delay padding, packet durations, packet positions and Cues-based
//! seeking.
//!
//! Fixtures under `tests/audit/` were produced by ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=0.5 \
//!        -f lavfi -i sine=frequency=440:sample_rate=48000:duration=0.5 \
//!        -c:v libx264 -preset ultrafast -c:a aac h264_aac.mkv
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=0.5 \
//!        -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.5 \
//!        -c:v libvpx-vp9 -c:a libopus vp9_opus.webm
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.5 \
//!        -c:a flac flac.mkv
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=0.5 \
//!        -c:v libx264 -preset ultrafast -cues_to_front 1 cues_front.mkv
//! ffmpeg -i h264_aac.mkv -i subs.srt -map 0 -map 1 -c copy -c:s srt subs.mkv
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10:duration=1 \
//!        -c:v libx264 -preset ultrafast -g 5 -cluster_time_limit 100 clusters.mkv
//! ```
//!
//! Header expectations are the matching ffprobe 9.1 output. Packet fields
//! are compared live against `ffprobe -show_packets` when a system ffprobe is
//! on PATH (the test is skipped otherwise).
//!
//! Limits compared to ffprobe: `dts` is not set by matroskadec (the generic
//! libavformat layer fills it, `compute_pkt_fields`), and post-parse values
//! such as `sample_aspect_ratio=1:1`, AAC `seek_preroll` or the H.264
//! `field_order` from the SPS come from `avformat_find_stream_info`, not
//! from this demuxer.

use std::collections::VecDeque;
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_matroska::demux::TrackState;
use rustmpeg_formats_matroska::MatroskaDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVRational, AVPacket};

fn read_header(path: &str) -> (MatroskaDemuxer, AVFormatContext, MemoryIo) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("fixture {path}: {e}"));
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new(path);
    let mut io = MemoryIo::from_slice(&data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    (demux, ctx, io)
}

fn demux_all(path: &str) -> (MatroskaDemuxer, AVFormatContext, Vec<AVPacket>) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("fixture {path}: {e}"));
    demux_all_bytes(&data)
}

fn demux_all_bytes(data: &[u8]) -> (MatroskaDemuxer, AVFormatContext, Vec<AVPacket>) {
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new("memory.mkv");
    let mut io = MemoryIo::from_slice(data);
    demux.read_header(&mut ctx, &mut io).expect("read_header");
    let mut packets = Vec::new();
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => packets.push(p),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    (demux, ctx, packets)
}

fn track<'a>(demux: &'a MatroskaDemuxer, number: u64) -> &'a TrackState {
    demux
        .tracks
        .iter()
        .find(|t| t.track_number == number as i64)
        .unwrap_or_else(|| panic!("track {number}"))
}

#[test]
fn h264_aac_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header("tests/audit/h264_aac.mkv");
    assert_eq!(ctx.duration, 521_000);
    assert_eq!(ctx.streams.len(), 2);

    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_H264);
    assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    assert_eq!((v.codecpar.width, v.codecpar.height), (64, 48));
    assert_eq!(v.codecpar.extradata.len(), 36, "avcC CodecPrivate");
    assert_eq!(v.time_base, AVRational::new(1, 1000));
    assert_eq!(v.avg_frame_rate, AVRational::new(10, 1));
    assert_eq!(v.r_frame_rate, AVRational::new(10, 1));
    assert_eq!(v.codecpar.field_order, rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE);
    assert_eq!(v.codecpar.color_range, 1); // tv

    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(a.codecpar.sample_rate, 48000);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(a.codecpar.extradata.len(), 5, "AudioSpecificConfig");
    assert_eq!(a.codecpar.initial_padding, 1024);
    // CodecDelay is written for AAC too; seek_preroll is not in the file
    // (ffprobe's 1024 comes from the AAC parser).
    assert_eq!(track(&demux, 2).codec_delay, 21_333_333);
    assert!(!demux.cues.is_empty());
}

#[test]
fn webm_opus_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header("tests/audit/vp9_opus.webm");
    assert_eq!(ctx.duration, 508_000);
    assert!(demux.is_webm);
    assert_eq!(ctx.format_name, "webm");
    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_VP9);
    // VP9 CodecPrivate is discarded (no extradata needed).
    assert!(v.codecpar.extradata.is_empty());
    assert_eq!(v.avg_frame_rate, AVRational::new(10, 1));
    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_OPUS);
    assert_eq!(a.codecpar.sample_rate, 48000);
    assert_eq!(a.codecpar.extradata.len(), 19, "OpusHead");
    assert_eq!(a.codecpar.initial_padding, 312);
    assert_eq!(a.codecpar.seek_preroll, 3840);
}

#[test]
fn flac_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header("tests/audit/flac.mkv");
    assert_eq!(ctx.duration, 500_000);
    let a = &ctx.streams[0];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_FLAC);
    assert_eq!(a.codecpar.sample_rate, 44100);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    // FLAC CodecPrivate: fLaC + STREAMINFO is kept, the rest is parsed.
    assert_eq!(a.codecpar.extradata.len(), 34);
    assert_eq!(track(&demux, 1).codec_priv.len(), 42);
}

#[test]
fn subtitle_blockgroup_duration() {
    let (_demux, ctx, packets) = demux_all("tests/audit/subs.mkv");
    assert_eq!(ctx.streams.len(), 3);
    assert_eq!(ctx.streams[2].codecpar.codec_id, AV_CODEC_ID_SUBRIP);
    let subs: Vec<&AVPacket> = packets.iter().filter(|p| p.stream_index == 2).collect();
    assert_eq!(subs.len(), 2);
    assert_eq!(subs[0].data(), b"Hello");
    assert_eq!(subs[1].data(), b"World");
    // BlockDuration 200 ms.
    assert_eq!(subs[0].duration, 200);
    assert_eq!(subs[1].duration, 200);
    assert!(subs[0].pts >= 0);
}

#[test]
fn packets_match_ffprobe() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping packet oracle");
        return;
    };
    for path in [
        "tests/audit/h264_aac.mkv",
        "tests/audit/vp9_opus.webm",
        "tests/audit/flac.mkv",
        "tests/audit/subs.mkv",
        "tests/audit/cues_front.mkv",
        "tests/audit/clusters.mkv",
    ] {
        let (_demux, _ctx, packets) = demux_all(path);
        let expected = ffprobe_packets(&ffprobe, path);
        assert_eq!(
            packets.len(),
            expected.len(),
            "{path}: packet count"
        );
        for (i, (got, want)) in packets.iter().zip(expected.iter()).enumerate() {
            let mut fields = Vec::new();
            fields.push(("stream_index", got.stream_index as i64, want.stream_index));
            fields.push(("pts", got.pts, want.pts));
            fields.push(("duration", got.duration, want.duration));
            fields.push(("size", got.size() as i64, want.size));
            fields.push(("pos", got.pos, want.pos));
            fields.push((
                "key",
                i64::from(got.flags & rustmpeg_util::pkt_flag::KEY != 0),
                i64::from(want.key),
            ));
            for (name, g, w) in fields {
                assert_eq!(g, w, "{path}: packet {i} {name}");
            }
        }
    }
}

#[test]
fn seek_with_cues_matches_linear_demux() {
    // clusters.mkv: cues at the key frames (0, 500 ms), clusters every
    // ~100 ms, key frames every 500 ms.
    let (_demux, _ctx, all) = demux_all("tests/audit/clusters.mkv");
    let (mut demux, mut ctx, mut io) = read_header("tests/audit/clusters.mkv");
    assert!(demux.cues.len() >= 2, "cues: {}", demux.cues.len());

    // Seek to 700 ms (AV_TIME_BASE units): the 500 ms cue is used.
    demux.read_seek(&mut ctx, &mut io, 700_000, false).expect("seek");
    let first = demux.read_packet(&mut ctx, &mut io).expect("packet");
    assert!(first.pts >= 500);
    assert!(first.flags & rustmpeg_util::pkt_flag::KEY != 0);
    assert_eq!(first.pts, 500);

    let index = all
        .iter()
        .position(|p| p.pts == first.pts && p.size() == first.size())
        .expect("seeked packet exists in the linear stream");
    demux
        .read_seek(&mut ctx, &mut io, 700_000, false)
        .expect("seek again");
    let mut tail: VecDeque<AVPacket> = VecDeque::from(all[index..].to_vec());
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                let want = tail.pop_front().expect("more packets than linear demux");
                assert_eq!((p.pts, p.size()), (want.pts, want.size()));
            }
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    assert!(tail.is_empty(), "seeked stream ended early");

    // Byte seeking: jump to byte 0 and resynchronise on the first Cluster.
    demux
        .read_seek(&mut ctx, &mut io, 0, true)
        .expect("byte seek");
    let p = demux.read_packet(&mut ctx, &mut io).expect("packet");
    assert_eq!((p.pts, p.size()), (all[0].pts, all[0].size()));
}

// ------------------------------------------------------------- ffprobe side

/// The first real FFmpeg `ffprobe` on PATH (cargo prepends `target/debug`,
/// where this workspace's own ffprobe may live).
fn system_ffprobe() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffprobe.exe", "ffprobe"] {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            let Ok(out) = Command::new(&candidate).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            if out.status.success() && text.starts_with("ffprobe version") && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[derive(Debug, Default)]
struct PacketInfo {
    stream_index: i64,
    pts: i64,
    duration: i64,
    size: i64,
    pos: i64,
    key: bool,
}

/// `ffprobe -show_packets` in compact form; `dts` is deliberately ignored.
fn ffprobe_packets(ffprobe: &std::path::Path, path: &str) -> Vec<PacketInfo> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "packet=stream_index,pts,duration,size,pos,flags",
            "-of",
            "compact=p=0:nk=0",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {path} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|line| {
            let mut info = PacketInfo::default();
            for field in line.split('|') {
                let Some((key, value)) = field.split_once('=') else {
                    continue;
                };
                match key {
                    "stream_index" => info.stream_index = value.parse().unwrap(),
                    "pts" => info.pts = value.parse().unwrap(),
                    "duration" => info.duration = value.parse().unwrap(),
                    "size" => info.size = value.parse().unwrap(),
                    "pos" => info.pos = value.parse().unwrap(),
                    "flags" => info.key = value.starts_with('K'),
                    _ => {}
                }
            }
            info
        })
        .collect()
}

#[test]
fn mux_demux_roundtrip_h264_aac_fixture() {
    // Copy the demuxed streams through our muxer: CodecPrivate must carry the
    // avcC / AudioSpecificConfig records and the packet payloads must survive.
    let (_, ctx, packets) = demux_all("tests/audit/h264_aac.mkv");
    let mut out_ctx = AVFormatContext::new("remux.mkv");
    for st in &ctx.streams {
        let ns = out_ctx.new_stream();
        ns.codecpar = st.codecpar.clone();
        ns.time_base = st.time_base;
        ns.disposition = st.disposition;
        ns.avg_frame_rate = st.avg_frame_rate;
    }
    let mut io = MemoryIo::new_writable();
    let mut mux = rustmpeg_formats_matroska::MatroskaMuxer::new();
    mux.write_header(&mut out_ctx, &mut io).expect("mux header");
    for p in &packets {
        mux.write_packet(&mut out_ctx, &mut io, p).expect("mux packet");
    }
    mux.write_trailer(&mut out_ctx, &mut io).expect("mux trailer");
    let mut bytes = io.into_bytes();
    rustmpeg_formats_matroska::mux::finish_buffer(&mut bytes, &mux, 521.0);

    let (_, ctx2, packets2) = demux_all_bytes(&bytes);
    assert_eq!(ctx2.streams.len(), 2);
    assert_eq!(ctx2.streams[0].codecpar.codec_id, AV_CODEC_ID_H264);
    assert_eq!(ctx2.streams[0].codecpar.extradata, ctx.streams[0].codecpar.extradata);
    assert_eq!(ctx2.streams[1].codecpar.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(ctx2.streams[1].codecpar.extradata, ctx.streams[1].codecpar.extradata);
    assert_eq!(ctx2.streams[1].codecpar.initial_padding, 1024);
    assert_eq!(packets2.len(), packets.len());
    for (a, b) in packets.iter().zip(packets2.iter()) {
        assert_eq!((a.stream_index, a.pts, a.size()), (b.stream_index, b.pts, b.size()));
        assert_eq!(a.data(), b.data());
    }

    // The oracle ffprobe must recognise the remuxed file as well.
    if let Some(ffprobe) = system_ffprobe() {
        let path = std::env::temp_dir()
            .join(format!("rustmpeg_mkv_audit_{}.mkv", std::process::id()));
        std::fs::write(&path, &bytes).expect("write remux");
        let out = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,extradata_size",
                "-of",
                "compact=p=0:nk=1",
            ])
            .arg(&path)
            .output()
            .expect("spawn ffprobe");
        let _ = std::fs::remove_file(&path);
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("h264|36"), "ffprobe: {text}");
        assert!(text.contains("aac|5"), "ffprobe: {text}");
    }
}

#[test]
fn rawvideo_header_matches_ffprobe() {
    // ffprobe av_oracle.mkv: codec_tag_string=I420, field_order=progressive,
    // avg_frame_rate=10/1, audio pcm_s16le 44100 Hz mono.
    let (_demux, ctx, _io) = read_header("tests/av_oracle.mkv");
    assert_eq!(ctx.duration, 500_000);
    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_RAWVIDEO);
    assert_eq!(v.codecpar.codec_tag, u32::from_le_bytes(*b"I420"));
    assert_eq!(v.codecpar.format, rustmpeg_util::AV_PIX_FMT_YUV420P);
    assert_eq!(
        v.codecpar.field_order,
        rustmpeg_codec_core::codec_par::field_order::PROGRESSIVE
    );
    assert_eq!(v.avg_frame_rate, AVRational::new(10, 1));
    let a = &ctx.streams[1];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    assert_eq!(a.codecpar.sample_rate, 44100);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(a.codecpar.bits_per_coded_sample, 16);
}
