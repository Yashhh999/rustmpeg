//! Oracle differential for the release/9.1 Matroska demuxer's QuickTime
//! (`V_QUICKTIME` / `A_QUICKTIME`, `get_qt_codec()` + `ff_get_qtpalette()`)
//! and LZO content encoding (`ContentCompAlgo` LZO +
//! `av_lzo1x_decode()`) paths.
//!
//! Fixtures:
//! - `tests/qt/v_quicktime_cinepak.mkv` was produced by system ffmpeg 9.1:
//!
//!   ```text
//!   ffmpeg -f lavfi -i testsrc2=size=64x48:rate=5:duration=0.4 \
//!          -c:v cinepak v_quicktime_cinepak.mkv
//!   ```
//!
//!   (the Matroska muxer writes `V_QUICKTIME` for Cinepak because it only has
//!   a `ff_codec_movvideo_tags` entry and no native MPEG tag).
//! - `tests/qt/a_quicktime.mkv`, `tests/qt/v_quicktime_palette.mkv` and
//!   `tests/lzo/lzo.mkv` are minimal Matroska files carrying the CodecPrivate
//!   layouts that the ffmpeg Matroska muxer cannot write (`A_QUICKTIME` audio
//!   sample descriptions, `V_QUICKTIME` palettes and matroska content
//!   encodings). They are decoded by system ffprobe 9.1, which is the oracle
//!   for the stream fields, extradata size, packet fields and the Palette
//!   side data.

use std::collections::HashMap;
use std::process::Command;

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_matroska::demux::{TrackState, AV_PKT_DATA_PALETTE};
use rustmpeg_formats_matroska::MatroskaDemuxer;
use rustmpeg_util::{AVERROR_EOF, AVPacket};

const V_QT_CINEPAK: &str = "tests/qt/v_quicktime_cinepak.mkv";
const V_QT_PALETTE: &str = "tests/qt/v_quicktime_palette.mkv";
const A_QT: &str = "tests/qt/a_quicktime.mkv";
const LZO_MKV: &str = "tests/lzo/lzo.mkv";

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

fn fourcc(s: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*s)
}

/// Asserts the local stream header against the fixture's ffprobe 9.1 output.
fn assert_stream_matches_ffprobe(
    ffprobe: &std::path::Path,
    path: &str,
    ctx: &AVFormatContext,
    expected_codec_names: &[&str],
) {
    let streams = ffprobe_streams(ffprobe, path);
    assert_eq!(
        streams.len(),
        ctx.streams.len(),
        "{path}: stream count"
    );
    for (i, (want, stream)) in streams.iter().zip(ctx.streams.iter()).enumerate() {
        assert_eq!(
            want.get("codec_name").map(String::as_str),
            Some(expected_codec_names[i]),
            "{path}: stream {i} codec_name"
        );
        assert_eq!(
            want.get("codec_type").map(String::as_str),
            Some(match stream.codecpar.codec_type {
                AVMEDIA_TYPE_VIDEO => "video",
                AVMEDIA_TYPE_AUDIO => "audio",
                _ => "other",
            }),
            "{path}: stream {i} codec_type"
        );
        let tag = stream.codecpar.codec_tag;
        let want_tag = u32::from_str_radix(
            want.get("codec_tag")
                .expect("codec_tag")
                .trim_start_matches("0x"),
            16,
        )
        .expect("codec_tag hex");
        assert_eq!(tag, want_tag, "{path}: stream {i} codec_tag");
        let want_size: usize = want
            .get("extradata_size")
            .map_or(0, |v| v.parse().expect("extradata_size"));
        assert_eq!(
            stream.codecpar.extradata.len(),
            want_size,
            "{path}: stream {i} extradata_size"
        );
        if let Some(w) = want.get("width") {
            assert_eq!(
                stream.codecpar.width.to_string(),
                *w,
                "{path}: stream {i} width"
            );
        }
        if let Some(h) = want.get("height") {
            assert_eq!(
                stream.codecpar.height.to_string(),
                *h,
                "{path}: stream {i} height"
            );
        }
        if let Some(sr) = want.get("sample_rate") {
            assert_eq!(
                stream.codecpar.sample_rate.to_string(),
                *sr,
                "{path}: stream {i} sample_rate"
            );
        }
        if let Some(ch) = want.get("channels") {
            assert_eq!(
                stream.codecpar.ch_layout.nb_channels.to_string(),
                *ch,
                "{path}: stream {i} channels"
            );
        }
        if let Some(tb) = want.get("time_base") {
            assert_eq!(
                format!("{}/{}", stream.time_base.num, stream.time_base.den),
                *tb,
                "{path}: stream {i} time_base"
            );
        }
    }
}

/// Asserts the local packets against `ffprobe -show_packets` (dts is ignored,
/// like the other Matroska oracle tests).
fn assert_packets_match_ffprobe(
    ffprobe: &std::path::Path,
    path: &str,
    packets: &[AVPacket],
) {
    let expected = ffprobe_packets(ffprobe, path);
    assert_eq!(packets.len(), expected.len(), "{path}: packet count");
    for (i, (got, want)) in packets.iter().zip(expected.iter()).enumerate() {
        assert_eq!(got.stream_index as i64, want.stream_index, "{path}: packet {i} stream_index");
        assert_eq!(got.pts, want.pts, "{path}: packet {i} pts");
        assert_eq!(got.size() as i64, want.size, "{path}: packet {i} size");
        assert_eq!(got.pos, want.pos, "{path}: packet {i} pos");
        assert_eq!(
            got.flags & rustmpeg_util::pkt_flag::KEY != 0,
            want.key,
            "{path}: packet {i} key"
        );
        assert_eq!(
            got.side_data.len(),
            want.side_data.len(),
            "{path}: packet {i} side_data count"
        );
        for (sd, want_sd) in got.side_data.iter().zip(want.side_data.iter()) {
            assert_eq!(sd.0, AV_PKT_DATA_PALETTE, "{path}: packet {i} side data type");
            assert_eq!(sd.1.len(), 1024, "{path}: packet {i} palette size");
            assert_eq!(want_sd, "Palette", "{path}: packet {i} side_data_type");
        }
    }
}

#[test]
fn v_quicktime_cinepak_fixture() {
    let (demux, ctx, _io) = read_header(V_QT_CINEPAK);
    assert_eq!(ctx.streams.len(), 1);
    let v = &ctx.streams[0];
    assert_eq!(v.codecpar.codec_id, AV_CODEC_ID_CINEPAK);
    assert_eq!(v.codecpar.codec_tag, fourcc(b"cvid"));
    assert_eq!((v.codecpar.width, v.codecpar.height), (64, 48));
    // The full 0x5a-byte sample description stays as extradata (offset 0).
    assert_eq!(v.codecpar.extradata.len(), 90);
    assert_eq!(v.codecpar.bits_per_coded_sample, 0);
    assert_eq!(v.time_base, rustmpeg_util::AVRational::new(1, 1000));
    let tr = track(&demux, 1);
    assert_eq!(tr.codec_priv.len(), 90);
    assert_eq!(&tr.codec_priv[4..8], b"cvid");
    assert!(!tr.has_palette);

    let (_demux, _ctx, packets) = demux_all(V_QT_CINEPAK);
    assert_eq!(packets.len(), 2);
    let sizes: Vec<usize> = packets.iter().map(AVPacket::size).collect();
    assert_eq!(sizes, vec![1306, 314]);

    if let Some(ffprobe) = system_ffprobe() {
        assert_stream_matches_ffprobe(&ffprobe, V_QT_CINEPAK, &ctx, &["cinepak"]);
        assert_packets_match_ffprobe(&ffprobe, V_QT_CINEPAK, &packets);
    }
}

#[test]
fn a_quicktime_tracks_and_normalization() {
    let (demux, ctx, _io) = read_header(A_QT);
    assert_eq!(ctx.streams.len(), 3);

    // Track 1: standard 36-byte sample description, fourcc 'sowt',
    // sample_size 16 -> PCM_S16LE.
    let s0 = &ctx.streams[0];
    assert_eq!(s0.codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    assert_eq!(s0.codecpar.codec_tag, fourcc(b"sowt"));
    assert_eq!(s0.codecpar.extradata.len(), 36);
    assert_eq!(s0.codecpar.sample_rate, 8000);
    assert_eq!(s0.codecpar.ch_layout.nb_channels, 1);
    assert_eq!(track(&demux, 1).codec_priv.len(), 36);

    // Track 2: noncompliant CodecPrivate starting with 'twos' was expanded
    // by 4 bytes with the big-endian size prefix; sample_size 8 -> PCM_S8.
    let s1 = &ctx.streams[1];
    assert_eq!(s1.codecpar.codec_id, AV_CODEC_ID_PCM_S8);
    assert_eq!(s1.codecpar.codec_tag, fourcc(b"twos"));
    assert_eq!(s1.codecpar.extradata.len(), 36);
    let tr2 = track(&demux, 2);
    assert_eq!(tr2.codec_priv.len(), 36);
    assert_eq!(&tr2.codec_priv[0..4], &36u32.to_be_bytes());
    assert_eq!(&tr2.codec_priv[4..8], b"twos");

    // Track 3: zero fourcc + sample_size 8 -> 'raw ' -> PCM_U8.
    let s2 = &ctx.streams[2];
    assert_eq!(s2.codecpar.codec_id, AV_CODEC_ID_PCM_U8);
    assert_eq!(s2.codecpar.codec_tag, fourcc(b"raw "));
    assert_eq!(s2.codecpar.extradata.len(), 36);
    assert_eq!(track(&demux, 3).codec_priv.len(), 36);

    let (_demux, _ctx, packets) = demux_all(A_QT);
    assert_eq!(packets.len(), 4);
    assert_eq!(packets[0].stream_index, 0);
    assert_eq!(packets[0].data(), &[1, 2, 3, 4]);
    assert_eq!(packets[1].pts, 40);
    assert_eq!(packets[1].data(), &[5, 6, 7, 8]);
    assert_eq!(packets[2].stream_index, 1);
    assert_eq!(packets[2].data(), &[0x11, 0x22]);
    assert_eq!(packets[3].stream_index, 2);
    assert_eq!(packets[3].data(), &[0x33, 0x44]);

    if let Some(ffprobe) = system_ffprobe() {
        assert_stream_matches_ffprobe(
            &ffprobe,
            A_QT,
            &ctx,
            &["pcm_s16le", "pcm_s8", "pcm_u8"],
        );
        assert_packets_match_ffprobe(&ffprobe, A_QT, &packets);
    }
}

#[test]
fn v_quicktime_palettes() {
    let (demux, ctx, _io) = read_header(V_QT_PALETTE);
    assert_eq!(ctx.streams.len(), 2);
    for (s, len) in ctx.streams.iter().zip([86usize, 110]) {
        assert_eq!(s.codecpar.codec_id, AV_CODEC_ID_CINEPAK);
        assert_eq!(s.codecpar.codec_tag, fourcc(b"cvid"));
        assert_eq!(s.codecpar.extradata.len(), len);
    }

    // Track 1: bit_depth 8, color_table_id 1 -> default Macintosh palette.
    let tr1 = track(&demux, 1);
    assert!(tr1.has_palette);
    assert_eq!(tr1.palette[0], 0xFFFF_FFFF);
    assert_eq!(tr1.palette[1], 0xFFFF_FFCC);
    assert_eq!(tr1.palette[2], 0xFFFF_FF99);
    assert_eq!(tr1.palette[255], 0xFF00_0000);
    assert_eq!(ctx.streams[0].codecpar.bits_per_coded_sample, 8);

    // Track 2: bit_depth 4, color_table_id 0 -> inline color table.
    let tr2 = track(&demux, 2);
    assert!(tr2.has_palette);
    assert_eq!(tr2.palette[0], 0xFF12_3456);
    assert_eq!(tr2.palette[1], 0xFFAB_CDEF);
    assert_eq!(tr2.palette[2], 0);
    assert_eq!(ctx.streams[1].codecpar.bits_per_coded_sample, 4);

    let (_demux, _ctx, packets) = demux_all(V_QT_PALETTE);
    assert_eq!(packets.len(), 2);
    // The palette is attached to the first delivered packet of each track
    // and cleared afterwards (matroska_deliver_packet()).
    for (p, idx) in packets.iter().zip([0usize, 1]) {
        let (sd_type, pal) = p
            .side_data
            .iter()
            .find(|(t, _)| *t == AV_PKT_DATA_PALETTE)
            .expect("palette side data");
        assert_eq!(*sd_type, AV_PKT_DATA_PALETTE);
        assert_eq!(pal.len(), 1024);
        let first = u32::from_le_bytes(pal[0..4].try_into().unwrap());
        if idx == 0 {
            assert_eq!(first, 0xFFFF_FFFF);
        } else {
            assert_eq!(first, 0xFF12_3456);
            let second = u32::from_le_bytes(pal[4..8].try_into().unwrap());
            assert_eq!(second, 0xFFAB_CDEF);
        }
    }

    if let Some(ffprobe) = system_ffprobe() {
        assert_stream_matches_ffprobe(&ffprobe, V_QT_PALETTE, &ctx, &["cinepak", "cinepak"]);
        assert_packets_match_ffprobe(&ffprobe, V_QT_PALETTE, &packets);
    }
}

#[test]
fn lzo_content_encodings() {
    let (demux, ctx, _io) = read_header(LZO_MKV);
    assert_eq!(ctx.streams.len(), 3);

    // Track 1 (scope 3): both CodecPrivate and block payloads are LZO.
    let tr1 = track(&demux, 1);
    assert_eq!(tr1.codec_priv, b"LZOPRIV!");
    assert!(tr1.needs_decoding);
    assert_eq!(ctx.streams[0].codecpar.codec_id, AV_CODEC_ID_PCM_S16LE);
    assert_eq!(ctx.streams[0].codecpar.extradata, b"LZOPRIV!");

    // Track 2 (scope 1): only block payloads are LZO.
    let tr2 = track(&demux, 2);
    assert_eq!(tr2.codec_priv, b"RAW!");
    assert!(tr2.needs_decoding);
    assert_eq!(ctx.streams[1].codecpar.extradata, b"RAW!");

    // Track 3 (scope 2): only CodecPrivate is LZO; packets stay raw.
    let tr3 = track(&demux, 3);
    assert_eq!(tr3.codec_priv, b"ONLYCP");
    assert!(!tr3.needs_decoding);
    assert_eq!(ctx.streams[2].codecpar.extradata, b"ONLYCP");

    let (_demux, _ctx, packets) = demux_all(LZO_MKV);
    assert_eq!(packets.len(), 4);
    assert_eq!(packets[0].stream_index, 0);
    assert_eq!(packets[0].data(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(packets[1].stream_index, 0);
    assert_eq!(packets[1].pts, 40);
    assert_eq!(
        packets[1].data(),
        &[
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc
        ]
    );
    assert_eq!(packets[2].stream_index, 1);
    assert_eq!(packets[2].data(), &[0xaa, 0xbb, 0xcc, 0xdd]);
    assert_eq!(packets[3].stream_index, 2);
    assert_eq!(packets[3].data(), &[0xde, 0xad, 0xbe, 0xef]);

    if let Some(ffprobe) = system_ffprobe() {
        assert_stream_matches_ffprobe(
            &ffprobe,
            LZO_MKV,
            &ctx,
            &["pcm_s16le", "pcm_s16le", "pcm_s16le"],
        );
        assert_packets_match_ffprobe(&ffprobe, LZO_MKV, &packets);
    }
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
    size: i64,
    pos: i64,
    key: bool,
    side_data: Vec<String>,
}

/// `ffprobe -show_packets`; the Palette side data type is collected from the
/// plain default format (`side_data_type=Palette` lines follow the packet).
fn ffprobe_packets(ffprobe: &std::path::Path, path: &str) -> Vec<PacketInfo> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "packet=stream_index,pts,size,pos,flags:packet_side_data=side_data_type",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .expect("spawn ffprobe");
    assert!(
        out.status.success(),
        "ffprobe {path} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut out_packets: Vec<PacketInfo> = Vec::new();
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "stream_index" => out_packets.push(PacketInfo {
                stream_index: value.parse().unwrap(),
                ..Default::default()
            }),
            "pts" => out_packets.last_mut().unwrap().pts = value.parse().unwrap(),
            "size" => out_packets.last_mut().unwrap().size = value.parse().unwrap(),
            "pos" => out_packets.last_mut().unwrap().pos = value.parse().unwrap(),
            "flags" => out_packets.last_mut().unwrap().key = value.starts_with('K'),
            "side_data_type" => out_packets
                .last_mut()
                .unwrap()
                .side_data
                .push(value.to_string()),
            _ => {}
        }
    }
    out_packets
}

fn ffprobe_streams(ffprobe: &std::path::Path, path: &str) -> Vec<HashMap<String, String>> {
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,codec_type,codec_tag,width,height,sample_rate,channels,extradata_size,time_base",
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
            let mut map = HashMap::new();
            for field in line.split('|') {
                if let Some((k, v)) = field.split_once('=') {
                    map.insert(k.to_string(), v.to_string());
                }
            }
            map
        })
        .collect()
}
