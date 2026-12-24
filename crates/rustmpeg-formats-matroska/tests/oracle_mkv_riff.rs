//! Oracle differential for the Matroska demuxer's `V_MS/VFW/FOURCC` and
//! `A_MS/ACM` codec-private handling (`mkv_parse_video_codec()` /
//! `mka_parse_audio_codec()` + `ff_get_wav_header()`), ported from FFmpeg
//! release/9.1.
//!
//! Fixtures under `tests/riff/` were produced by ffmpeg 9.1:
//!
//! ```text
//! ffmpeg -f lavfi -i testsrc2=size=64x48:rate=5:duration=1 \
//!        -c:v msvideo1 -pix_fmt rgb555le vfw_msvideo1.mkv
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=8000:duration=1 \
//!        -c:a adpcm_ms -ac 1 acm_adpcm_ms.mkv
//! ffmpeg -f lavfi -i sine=frequency=440:sample_rate=44100:duration=1 \
//!        -c:a wmav2 -ac 2 acm_wmav2.mkv
//! ```
//!
//! Header expectations are the matching ffprobe 9.1 output. When a system
//! ffprobe is on PATH, the stream fields and packet fields are also compared
//! live against `ffprobe`.
//!
//! Limits compared to ffprobe: `matroska_parse_frame()` sets `dts` (not
//! `pts`) for VFW tracks (`track->ms_compat`), so the local VFW packets have
//! only `dts` set; the generic `compute_pkt_fields()` layer is not part of
//! this demuxer. `r_frame_rate` for the 5 fps VFW fixture is left 0/1
//! because `matroska_parse_video()` only copies `avg_frame_rate` when
//! `avg > 5 fps` (strict), whereas ffprobe derives 5/1 in
//! `avformat_find_stream_info()`. ffprobe's `bits_per_sample` prints
//! `av_get_bits_per_sample(codec_id)`, not WAVEFORMATEX `wBitsPerSample`.

use std::collections::HashMap;
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat, OutputFormat};
use rustmpeg_formats_matroska::demux::TrackState;
use rustmpeg_formats_matroska::mux::finish_buffer;
use rustmpeg_formats_matroska::{MatroskaDemuxer, MatroskaMuxer};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational, AVPacket};

const VFW_MSVIDEO1: &str = "tests/riff/vfw_msvideo1.mkv";
const ACM_ADPCM_MS: &str = "tests/riff/acm_adpcm_ms.mkv";
const ACM_WMAV2: &str = "tests/riff/acm_wmav2.mkv";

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
    let mut demux = MatroskaDemuxer::new();
    let mut ctx = AVFormatContext::new(path);
    let mut io = MemoryIo::from_slice(&data);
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
fn vfw_msvideo1_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header(VFW_MSVIDEO1);
    assert_eq!(ctx.duration, 1_000_000);
    assert_eq!(ctx.streams.len(), 1);
    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_MSVIDEO1);
    assert_eq!(v.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
    // ffprobe: codec_tag_string=MSVC, codec_tag=0x4356534d
    assert_eq!(v.codecpar.codec_tag, u32::from_le_bytes(*b"MSVC"));
    assert_eq!((v.codecpar.width, v.codecpar.height), (64, 48));
    assert_eq!(v.time_base, AVRational::new(1, 1000));
    assert_eq!(v.avg_frame_rate, AVRational::new(5, 1));
    // matroska_parse_video() only copies avg_frame_rate into r_frame_rate when
    // avg.num > avg.den * 5 (strict): 5/1 does not qualify, so the demuxer
    // leaves r_frame_rate 0/1. ffprobe's 5/1 comes from
    // avformat_find_stream_info().
    assert_eq!(v.r_frame_rate, AVRational::new(0, 1));
    // BITMAPINFOHEADER biBitCount at CodecPrivate + 14.
    assert_eq!(v.codecpar.bits_per_coded_sample, 16);
    // 40-byte BITMAPINFOHEADER: no bytes after the header.
    assert!(v.codecpar.extradata.is_empty());
    let tr = track(&demux, 1);
    assert_eq!(tr.codec_priv.len(), 40);
    assert!(tr.ms_compat, "VFW tracks set ms_compat");
}

#[test]
fn acm_adpcm_ms_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header(ACM_ADPCM_MS);
    assert_eq!(ctx.duration, 1_001_000);
    assert_eq!(ctx.streams.len(), 1);
    let a = &ctx.streams[0];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_ADPCM_MS);
    assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    // ffprobe: codec_tag=0x0002, sample_rate=8000, channels=1,
    // bits_per_sample=4, bit_rate=32184, extradata_size=32
    assert_eq!(a.codecpar.codec_tag, 0x0002);
    assert_eq!(a.codecpar.sample_rate, 8000);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(a.codecpar.ch_layout.mask, 0); // AV_CHANNEL_ORDER_UNSPEC
    assert_eq!(a.codecpar.bits_per_coded_sample, 4);
    assert_eq!(a.codecpar.block_align, 1024);
    assert_eq!(a.codecpar.bit_rate, 32_184);
    assert_eq!(a.codecpar.extradata.len(), 32);
    assert_eq!(
        a.codecpar.extradata,
        [
            0xf4, 0x07, 0x07, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0xff, 0x00, 0x00,
            0x00, 0x00, 0xc0, 0x00, 0x40, 0x00, 0xf0, 0x00, 0x00, 0x00, 0xcc, 0x01, 0x30, 0xff,
            0x88, 0x01, 0x18, 0xff,
        ]
    );
    let tr = track(&demux, 1);
    assert_eq!(tr.codec_priv.len(), 50);
    assert!(!tr.ms_compat);
}

#[test]
fn acm_wmav2_header_matches_ffprobe() {
    let (demux, ctx, _io) = read_header(ACM_WMAV2);
    assert_eq!(ctx.duration, 1_021_000);
    assert_eq!(ctx.streams.len(), 1);
    let a = &ctx.streams[0];
    assert_eq!(a.codecpar.codec_id, AV_CODEC_ID_WMAV2);
    assert_eq!(a.codecpar.codec_type, AVMEDIA_TYPE_AUDIO);
    // ffprobe: codec_tag=0x0161, sample_rate=44100, channels=2,
    // bit_rate=128000, extradata_size=10, initial_padding=2048
    assert_eq!(a.codecpar.codec_tag, 0x0161);
    assert_eq!(a.codecpar.sample_rate, 44100);
    assert_eq!(a.codecpar.ch_layout.nb_channels, 2);
    assert_eq!(a.codecpar.ch_layout.mask, 0); // AV_CHANNEL_ORDER_UNSPEC
    // WAVEFORMATEX fields (ffprobe's bits_per_sample prints
    // av_get_bits_per_sample(codec_id)=0, not wBitsPerSample).
    assert_eq!(a.codecpar.bits_per_coded_sample, 16);
    assert_eq!(a.codecpar.block_align, 743);
    assert_eq!(a.codecpar.bit_rate, 128_000);
    assert_eq!(a.codecpar.extradata.len(), 10);
    assert_eq!(a.codecpar.initial_padding, 2048);
    let tr = track(&demux, 1);
    assert_eq!(tr.codec_priv.len(), 28);
    assert!(!tr.ms_compat);

    // The WAVEFORMATEX tag 0x0161 is found in WAV_TAGS -> WMAV2.
    assert_eq!(
        rustmpeg_formats_matroska::riff::ff_wav_codec_get_id(0x0161, 16),
        AV_CODEC_ID_WMAV2
    );
}

#[test]
fn packets_match_ffprobe() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping packet oracle");
        return;
    };
    for path in [VFW_MSVIDEO1, ACM_ADPCM_MS, ACM_WMAV2] {
        let (demux, _ctx, packets) = demux_all(path);
        let expected = ffprobe_packets(&ffprobe, path);
        assert_eq!(packets.len(), expected.len(), "{path}: packet count");
        let ms_compat = track(&demux, 1).ms_compat;
        for (i, (got, want)) in packets.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got.stream_index as i64, want.stream_index, "{path}: packet {i} stream_index");
            assert_eq!(got.size() as i64, want.size, "{path}: packet {i} size");
            assert_eq!(got.duration, want.duration, "{path}: packet {i} duration");
            assert_eq!(got.pos, want.pos, "{path}: packet {i} pos");
            assert_eq!(
                i64::from(got.flags & rustmpeg_util::pkt_flag::KEY != 0),
                i64::from(want.key),
                "{path}: packet {i} key"
            );
            if ms_compat {
                // matroska_parse_frame(): VFW tracks set dts only; the
                // generic compute_pkt_fields() layer fills pts from dts.
                assert_eq!(got.dts, want.dts, "{path}: packet {i} dts");
                assert_eq!(got.pts, AV_NOPTS_VALUE, "{path}: packet {i} pts");
            } else {
                assert_eq!(got.pts, want.pts, "{path}: packet {i} pts");
                assert_eq!(got.dts, want.dts, "{path}: packet {i} dts");
            }
        }
    }
}

#[test]
fn stream_fields_match_live_ffprobe() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping stream oracle");
        return;
    };
    for path in [VFW_MSVIDEO1, ACM_ADPCM_MS, ACM_WMAV2] {
        let (demux, ctx, _io) = read_header(path);
        let want = ffprobe_stream(&ffprobe, path);
        let st = &ctx.streams[0];
        let par = &st.codecpar;
        assert_eq!(
            format!("0x{:04x}", par.codec_tag),
            want["codec_tag"],
            "{path}: codec_tag"
        );
        assert_eq!(
            format!("{}/{}", st.time_base.num, st.time_base.den),
            want["time_base"],
            "{path}: time_base"
        );
        if par.codec_type == AVMEDIA_TYPE_VIDEO {
            assert_eq!(par.width.to_string(), want["width"], "{path}: width");
            assert_eq!(par.height.to_string(), want["height"], "{path}: height");
            assert_eq!(
                format!("{}/{}", st.avg_frame_rate.num, st.avg_frame_rate.den),
                want["avg_frame_rate"],
                "{path}: avg_frame_rate"
            );
            // r_frame_rate is not compared: ffprobe derives 5/1 in
            // avformat_find_stream_info(), while matroska_parse_video() only
            // fills it when avg_frame_rate > 5 fps (strict).
            assert_eq!(
                par.extradata.len().to_string(),
                want.get("extradata_size").cloned().unwrap_or_else(|| "0".to_string()),
                "{path}: extradata_size"
            );
            assert_eq!(
                match par.codec_id {
                    AV_CODEC_ID_MSVIDEO1 => "msvideo1",
                    _ => "?",
                },
                want["codec_name"],
                "{path}: codec_name"
            );
            assert_eq!(demux.tracks[0].ms_compat, true);
        } else {
            assert_eq!(
                par.sample_rate.to_string(),
                want["sample_rate"],
                "{path}: sample_rate"
            );
            assert_eq!(
                par.ch_layout.nb_channels.to_string(),
                want["channels"],
                "{path}: channels"
            );
            assert_eq!(
                par.bit_rate.to_string(),
                want["bit_rate"],
                "{path}: bit_rate"
            );
            assert_eq!(
                par.extradata.len().to_string(),
                want["extradata_size"],
                "{path}: extradata_size"
            );
            let name = match par.codec_id {
                AV_CODEC_ID_ADPCM_MS => "adpcm_ms",
                AV_CODEC_ID_WMAV2 => "wmav2",
                _ => "?",
            };
            assert_eq!(name, want["codec_name"], "{path}: codec_name");
        }
    }
}

/// Re-mux a fixture's first stream (all packets included) through our
/// Matroska muxer, then demux the result back with our demuxer.
fn remux_fixture(path: &str) -> (Vec<u8>, MatroskaDemuxer, AVFormatContext) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("fixture {path}: {e}"));
    let mut src_demux = MatroskaDemuxer::new();
    let mut src_ctx = AVFormatContext::new(path);
    let mut src_io = MemoryIo::from_slice(&data);
    src_demux.read_header(&mut src_ctx, &mut src_io).expect("read_header");

    let src_st = &src_ctx.streams[0];
    let mut io = MemoryIo::new_writable();
    let mut mux = MatroskaMuxer::new();
    let mut ctx = AVFormatContext::new("remux.mkv");
    {
        let st = ctx.new_stream();
        st.codecpar = src_st.codecpar.clone();
        st.time_base = src_st.time_base;
        st.avg_frame_rate = src_st.avg_frame_rate;
        st.r_frame_rate = src_st.r_frame_rate;
    }
    mux.write_header(&mut ctx, &mut io).expect("mux header");
    loop {
        match src_demux.read_packet(&mut src_ctx, &mut src_io) {
            Ok(pkt) => mux.write_packet(&mut ctx, &mut io, &pkt).expect("mux packet"),
            Err(e) => {
                assert_eq!(e, AVERROR_EOF);
                break;
            }
        }
    }
    mux.write_trailer(&mut ctx, &mut io).expect("mux trailer");
    let mut bytes = io.into_bytes();
    finish_buffer(&mut bytes, &mux, 0.0);

    let mut demux = MatroskaDemuxer::new();
    let mut dctx = AVFormatContext::new("remux.mkv");
    let mut rio = MemoryIo::from_slice(&bytes);
    demux.read_header(&mut dctx, &mut rio).expect("read_header remux");
    (bytes, demux, dctx)
}

#[test]
fn mux_vfw_acm_codec_private_matches_ffmpeg_fixtures() {
    // (fixture, expected CodecID string)
    let cases = [
        (VFW_MSVIDEO1, "V_MS/VFW/FOURCC"),
        (ACM_ADPCM_MS, "A_MS/ACM"),
        (ACM_WMAV2, "A_MS/ACM"),
    ];
    for (path, expected_codec_id) in cases {
        let (src_demux, src_ctx, _io) = read_header(path);
        let expected_priv = src_demux.tracks[0].codec_priv.clone();
        let (_bytes, remux_demux, remux_ctx) = remux_fixture(path);

        assert_eq!(remux_demux.tracks.len(), 1, "{path}: tracks");
        assert_eq!(
            remux_demux.tracks[0].codec_id_str, expected_codec_id,
            "{path}: CodecID"
        );
        // Byte-identical CodecPrivate to the file produced by ffmpeg 9.1.
        assert_eq!(
            remux_demux.tracks[0].codec_priv, expected_priv,
            "{path}: CodecPrivate"
        );
        assert_eq!(
            remux_demux.tracks[0].ms_compat,
            src_demux.tracks[0].ms_compat,
            "{path}: ms_compat"
        );

        let a = &src_ctx.streams[0].codecpar;
        let b = &remux_ctx.streams[0].codecpar;
        assert_eq!(b.codec_id, a.codec_id, "{path}: codec_id");
        assert_eq!(b.codec_type, a.codec_type, "{path}: codec_type");
        assert_eq!(b.codec_tag, a.codec_tag, "{path}: codec_tag");
        assert_eq!(b.width, a.width, "{path}: width");
        assert_eq!(b.height, a.height, "{path}: height");
        assert_eq!(b.sample_rate, a.sample_rate, "{path}: sample_rate");
        assert_eq!(b.ch_layout, a.ch_layout, "{path}: ch_layout");
        assert_eq!(
            b.bits_per_coded_sample, a.bits_per_coded_sample,
            "{path}: bits_per_coded_sample"
        );
        assert_eq!(b.block_align, a.block_align, "{path}: block_align");
        assert_eq!(b.bit_rate, a.bit_rate, "{path}: bit_rate");
        assert_eq!(b.extradata, a.extradata, "{path}: extradata");
        assert_eq!(b.initial_padding, a.initial_padding, "{path}: initial_padding");
    }
}

#[test]
fn mux_vfw_acm_read_back_by_ffprobe() {
    let Some(ffprobe) = system_ffprobe() else {
        eprintln!("no system ffprobe on PATH: skipping mux read-back oracle");
        return;
    };
    let entries = "stream=codec_name,codec_type,codec_tag,width,height,sample_rate,channels,channel_layout,extradata_size,bit_rate,block_align,bits_per_raw_sample,initial_padding";
    for (i, path) in [VFW_MSVIDEO1, ACM_ADPCM_MS, ACM_WMAV2].iter().enumerate() {
        let (bytes, _demux, _ctx) = remux_fixture(path);
        let tmp = std::env::temp_dir().join(format!(
            "rustmpeg_mkv_riff_remux_{}_{i}.mkv",
            std::process::id()
        ));
        std::fs::write(&tmp, &bytes).expect("write temp mux");
        let ours = run_ffprobe_fields(&ffprobe, &tmp, entries);
        let theirs = run_ffprobe_fields(&ffprobe, std::path::Path::new(path), entries);
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(ours, theirs, "{path}: ffprobe stream fields after re-mux");
    }
}

fn run_ffprobe_fields(
    ffprobe: &std::path::Path,
    path: &std::path::Path,
    entries: &str,
) -> Vec<String> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            entries,
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_string)
        .collect()
}

// ------------------------------------------------------------- ffprobe side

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
    dts: i64,
    duration: i64,
    size: i64,
    pos: i64,
    key: bool,
}

fn ffprobe_packets(ffprobe: &std::path::Path, path: &str) -> Vec<PacketInfo> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "packet=stream_index,pts,dts,duration,size,pos,flags",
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
    String::from_utf8_lossy(&out.stdout)
        .lines()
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
                    "dts" => info.dts = value.parse().unwrap(),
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

fn ffprobe_stream(ffprobe: &std::path::Path, path: &str) -> HashMap<String, String> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type,codec_tag,sample_rate,channels,width,height,avg_frame_rate,r_frame_rate,time_base,bit_rate,extradata_size",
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
    let line = text.lines().next().expect("one stream");
    let mut map = HashMap::new();
    for field in line.split('|') {
        if let Some((k, v)) = field.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}
