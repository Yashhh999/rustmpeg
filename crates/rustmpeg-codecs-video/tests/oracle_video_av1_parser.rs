//! AV1 parser (`libavcodec/av1_parser.c`, `FFmpeg` release/9.1) oracle tests.
//!
//! The parser never splits or buffers: every packet is passed through
//! unchanged and only the parser/codec context side info is extracted.
//!
//! Fixtures are the raw OBU packet streams under `tests/av1/` (the same
//! streams the AV1 decoder oracle uses), embedded as hex. The expected
//! parser output was captured from the system `FFmpeg` 9.1 build
//! (`ffprobe -show_streams -show_frames -show_packets` over an IVF
//! container built from the same packets; the IVF demuxer runs the AV1
//! parser with `AVSTREAM_PARSE_HEADERS`). When `ffprobe`/`ffmpeg` is on
//! `PATH` at test time the comparison is repeated against the live binary
//! (binaries whose `-version` mentions "rustmpeg" are skipped); otherwise
//! the embedded oracle is used.
//!
//! Covered: 8-bit 4:2:0 key frames (`kf`), inter frames (`g5`), odd
//! 66x50 dimensions (`odd`), 10-bit 4:2:0 (`10bit`), extradata
//! (`AV1CodecConfigurationRecord` v1), sequence-header-only packets,
//! synthetic timing-info framerate, garbage/truncation robustness.

// Casts mirror the C implicit conversions of the original code.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]

use rustmpeg_codec_core::avcodec::avcodec_alloc_context3;
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_AV1};
use rustmpeg_codec_core::parser::{
    av_parser_parse2, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codecs_video::av1_parser::{
    av1_parser_init, ff_av1_framerate, AV_PIX_FMT_GRAY10, AV_PIX_FMT_GRAY12,
    AV_PIX_FMT_GBRP12, AV_PIX_FMT_YUV420P10, AV_PIX_FMT_YUV420P12, AV_PIX_FMT_YUV422P10,
    AV_PIX_FMT_YUV422P12, AV_PIX_FMT_YUV444P10, AV_PIX_FMT_YUV444P12, AV_PICTURE_STRUCTURE_FRAME,
    AV_PICTURE_STRUCTURE_UNKNOWN,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::rational::AVRational;

// ============================================================================
// Fixtures and harness
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn records(text: &str) -> Vec<Vec<u8>> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(hex_bytes)
        .collect()
}

/// One `av_parser_parse2` call's observable output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Parsed {
    key_frame: i32,
    pict_type: i32,
    width: i32,
    height: i32,
    format: i32,
    picture_structure: i32,
    sar: AVRational,
    profile: i32,
    level: i32,
    colorspace: i32,
    color_primaries: i32,
    color_trc: i32,
    color_range: i32,
    framerate: AVRational,
}

/// Drive the full `av_parser_parse2` framework over the packets, one packet
/// per call (the IVF demuxer's `AVSTREAM_PARSE_HEADERS` path). Returns the
/// per-call parser/codec context snapshot.
fn run_parser(packets: &[Vec<u8>]) -> Vec<Parsed> {
    let mut s = av1_parser_init().expect("av1 parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AV1;
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;

    let mut out = Vec::new();
    for p in packets {
        let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, p, 0, 0, 0).expect("parse");
        assert_eq!(index, p.len() as i32, "parser must consume the whole packet");
        if let Some(pkt) = pkt {
            assert_eq!(pkt.data(), p.as_slice(), "packet passthrough");
        }
        out.push(Parsed {
            key_frame: s.key_frame,
            pict_type: s.pict_type,
            width: s.width,
            height: s.height,
            format: s.format,
            picture_structure: s.picture_structure,
            sar: avctx.sample_aspect_ratio(),
            profile: avctx.profile(),
            level: avctx.level(),
            colorspace: avctx.option_int("colorspace") as i32,
            color_primaries: avctx.option_int("color_primaries") as i32,
            color_trc: avctx.option_int("color_trc") as i32,
            color_range: avctx.option_int("color_range") as i32,
            framerate: avctx.framerate(),
        });
    }
    out
}

/// `AV_PICTURE_TYPE_*` (`libavutil/avutil.h`).
mod picture_type {
    pub const NONE: i32 = 0;
    pub const I: i32 = 1;
    pub const P: i32 = 2;
    pub const B: i32 = 3;
    pub const SP: i32 = 6;
}

/// `AVCOL_*` (`libavutil/avutil.h`).
mod csp {
    pub const RANGE_UNSPECIFIED: i32 = 0;
    pub const RANGE_MPEG: i32 = 1;
    pub const RANGE_JPEG: i32 = 2;
    pub const SPC_UNSPECIFIED: i32 = 2;
    pub const PRI_UNSPECIFIED: i32 = 2;
    pub const TRC_UNSPECIFIED: i32 = 2;
}

/// A fixture: raw OBU packets + the ffprobe 9.1 oracle for the stream and
/// every frame. `frames` is `(key_frame, pict_type)` per packet.
struct Fixture {
    name: &'static str,
    hex: &'static str,
    width: i32,
    height: i32,
    format: i32,
    frames: &'static [(i32, i32)],
}

const FIXTURES: [Fixture; 4] = [
    Fixture {
        name: "kf",
        hex: include_str!("av1/av1_kf_pkts.hex"),
        width: 64,
        height: 48,
        format: AV_PIX_FMT_YUV420P,
        frames: &[(1, picture_type::I), (1, picture_type::I), (1, picture_type::I), (1, picture_type::I), (1, picture_type::I)],
    },
    Fixture {
        name: "g5",
        hex: include_str!("av1/av1_g5_pkts.hex"),
        width: 64,
        height: 48,
        format: AV_PIX_FMT_YUV420P,
        frames: &[(1, picture_type::I), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P)],
    },
    Fixture {
        name: "odd",
        hex: include_str!("av1/av1_odd_pkts.hex"),
        width: 66,
        height: 50,
        format: AV_PIX_FMT_YUV420P,
        frames: &[(1, picture_type::I), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P)],
    },
    Fixture {
        name: "10bit",
        hex: include_str!("av1/av1_10bit_pkts.hex"),
        width: 64,
        height: 48,
        format: AV_PIX_FMT_YUV420P10,
        frames: &[(1, picture_type::I), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P), (0, picture_type::P)],
    },
];

/// The ffprobe 9.1 oracle every fixture shares: Main profile, level 0,
/// SAR 1:1, tv range, unspecified color space/primaries/transfer.
const ORACLE_PROFILE: i32 = 0;
const ORACLE_LEVEL: i32 = 0;
const ORACLE_SAR: (i32, i32) = (1, 1);

fn check_fixture(f: &Fixture) {
    let pkts = records(f.hex);
    assert_eq!(pkts.len(), f.frames.len(), "{}: packet count", f.name);
    let parsed = run_parser(&pkts);

    for (i, (p, (want_key, want_pt))) in parsed.iter().zip(f.frames).enumerate() {
        assert_eq!(p.key_frame, *want_key, "{} frame {i}: key_frame {:?}", f.name, p);
        assert_eq!(p.pict_type, *want_pt, "{} frame {i}: pict_type {:?}", f.name, p);
        assert_eq!(p.width, f.width, "{} frame {i}: width {:?}", f.name, p);
        assert_eq!(p.height, f.height, "{} frame {i}: height {:?}", f.name, p);
        assert_eq!(p.format, f.format, "{} frame {i}: format {:?}", f.name, p);
        assert_eq!(p.picture_structure, AV_PICTURE_STRUCTURE_FRAME, "{} frame {i}", f.name);
        assert_eq!((p.sar.num, p.sar.den), ORACLE_SAR, "{} frame {i}: SAR {:?}", f.name, p);
        assert_eq!(p.profile, ORACLE_PROFILE, "{} frame {i}: profile", f.name);
        assert_eq!(p.level, ORACLE_LEVEL, "{} frame {i}: level", f.name);
        assert_eq!(p.colorspace, csp::SPC_UNSPECIFIED, "{} frame {i}: colorspace", f.name);
        assert_eq!(p.color_primaries, csp::PRI_UNSPECIFIED, "{} frame {i}: primaries", f.name);
        assert_eq!(p.color_trc, csp::TRC_UNSPECIFIED, "{} frame {i}: trc", f.name);
        assert_eq!(p.color_range, csp::RANGE_MPEG, "{} frame {i}: range", f.name);
        // No timing_info in these streams: framerate stays 0/1.
        assert_eq!(p.framerate, AVRational::new(0, 1), "{} frame {i}: framerate", f.name);
    }
}

#[test]
fn oracle_keyframe_stream() {
    check_fixture(&FIXTURES[0]);
}

#[test]
fn oracle_inter_stream() {
    check_fixture(&FIXTURES[1]);
}

#[test]
fn oracle_odd_dimensions() {
    check_fixture(&FIXTURES[2]);
}

#[test]
fn oracle_10bit_stream() {
    check_fixture(&FIXTURES[3]);
}

// ============================================================================
// Live ffprobe / ffmpeg oracle (skipped when no genuine binary is on PATH)
// ============================================================================

/// Walk `PATH` looking for an executable named `name` (with `.exe` on
/// Windows). Runs `<bin> -version` and skips binaries whose output mentions
/// "rustmpeg" (this project's own CLI).
fn find_ffmpeg_tool(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    let mut exts: Vec<String> = vec![String::new()];
    if cfg!(windows) {
        exts.push(".exe".to_string());
        exts.push(".bat".to_string());
    }
    for dir in std::env::split_paths(&path) {
        for ext in &exts {
            let cand = dir.join(format!("{name}{ext}"));
            if !cand.is_file() {
                continue;
            }
            let Ok(out) = std::process::Command::new(&cand).arg("-version").output() else {
                continue;
            };
            let text = String::from_utf8_lossy(&out.stdout);
            let text2 = String::from_utf8_lossy(&out.stderr);
            let all = format!("{text}{text2}");
            if all.contains("rustmpeg") {
                continue;
            }
            if all.contains("ffmpeg") || all.contains("ffprobe") {
                return Some(cand);
            }
        }
    }
    None
}

/// Build a 32-byte-header IVF file from the raw OBU packets.
fn build_ivf(packets: &[Vec<u8>], width: u16, height: u16) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"DKIF");
    out.extend_from_slice(&0u16.to_le_bytes()); // version
    out.extend_from_slice(&32u16.to_le_bytes()); // header size
    out.extend_from_slice(b"AV01");
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&30u32.to_le_bytes()); // time_base.den
    out.extend_from_slice(&1u32.to_le_bytes()); // time_base.num
    out.extend_from_slice(&(packets.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // unused
    for (i, p) in packets.iter().enumerate() {
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(&(i as u64).to_le_bytes());
        out.extend_from_slice(p);
    }
    out
}

/// Parsed subset of `ffprobe -of default` output.
#[derive(Debug, Default)]
struct Ffprobe {
    stream: std::collections::HashMap<String, String>,
    frames: Vec<std::collections::HashMap<String, String>>,
    packets: Vec<std::collections::HashMap<String, String>>,
}

fn parse_ffprobe(text: &str) -> Ffprobe {
    let mut out = Ffprobe::default();
    let mut section: Option<(String, std::collections::HashMap<String, String>)> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            if let Some((k, m)) = section.take() {
                match k.as_str() {
                    "STREAM" => out.stream = m,
                    "FRAME" => out.frames.push(m),
                    "PACKET" => out.packets.push(m),
                    _ => {}
                }
            }
            section = Some((line[1..line.len() - 1].to_string(), std::collections::HashMap::new()));
        } else if let Some((_, m)) = section.as_mut() {
            if let Some((k, v)) = line.split_once('=') {
                m.insert(k.to_string(), v.to_string());
            }
        }
    }
    if let Some((k, m)) = section.take() {
        match k.as_str() {
            "STREAM" => out.stream = m,
            "FRAME" => out.frames.push(m),
            "PACKET" => out.packets.push(m),
            _ => {}
        }
    }
    out
}

fn ff_num(v: &str) -> Option<i32> {
    v.trim().parse::<i32>().ok()
}

/// `map.get(key)` as `&str` ("" when absent).
fn get<'a>(map: &'a std::collections::HashMap<String, String>, key: &str) -> &'a str {
    map.get(key).map_or("", String::as_str)
}

fn ff_profile(v: &str) -> Option<i32> {
    Some(match v.trim() {
        "Unknown" => -99,
        "Main" => 0,
        "High" => 1,
        "Professional" => 2,
        _ => return None,
    })
}

fn ff_pix_fmt(v: &str) -> Option<i32> {
    Some(match v.trim() {
        "yuv420p" => AV_PIX_FMT_YUV420P,
        "yuv422p" => 4,
        "yuv444p" => 5,
        "yuv420p10le" => AV_PIX_FMT_YUV420P10,
        "yuv422p10le" => AV_PIX_FMT_YUV422P10,
        "yuv444p10le" => AV_PIX_FMT_YUV444P10,
        "yuv420p12le" => AV_PIX_FMT_YUV420P12,
        "yuv422p12le" => AV_PIX_FMT_YUV422P12,
        "yuv444p12le" => AV_PIX_FMT_YUV444P12,
        "gray10le" => AV_PIX_FMT_GRAY10,
        "gray12le" => AV_PIX_FMT_GRAY12,
        "gbrp12le" => AV_PIX_FMT_GBRP12,
        _ => return None,
    })
}

fn ff_ratio(v: &str) -> Option<(i32, i32)> {
    let (n, d) = v.trim().split_once(':')?;
    Some((n.trim().parse().ok()?, d.trim().parse().ok()?))
}

fn ff_pict_type(v: &str) -> Option<i32> {
    Some(match v.trim() {
        "I" => picture_type::I,
        "P" => picture_type::P,
        "B" => picture_type::B,
        "S" => picture_type::SP,
        _ => return None,
    })
}

fn ff_color(v: &str, unspecified: i32) -> Option<i32> {
    Some(match v.trim() {
        "unknown" => unspecified,
        "tv" => csp::RANGE_MPEG,
        "pc" => csp::RANGE_JPEG,
        "bt709" => 1,
        "bt470bg" => 5,
        "smpte170m" => 6,
        "smpte240m" => 7,
        "bt2020ncl" => 9,
        "bt2020cl" => 10,
        "srgb" => 0,
        "iec61966-2-1" => 13,
        "smpte2084" => 16,
        "arib-std-b67" => 18,
        _ => return None,
    })
}

/// The live oracle: build an IVF from the fixture, run ffprobe 9.1, and
/// compare the parser-derived fields against it.
fn check_live_ffprobe(f: &Fixture) {
    let Some(ffprobe) = find_ffmpeg_tool("ffprobe") else {
        eprintln!("oracle_video_av1_parser: ffprobe not found on PATH, skipping live oracle");
        return;
    };
    let pkts = records(f.hex);
    let ivf = build_ivf(&pkts, f.width as u16, f.height as u16);

    let dir = std::env::temp_dir().join(format!("rustmpeg_av1_parser_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ivf_path = dir.join(format!("{}.ivf", f.name));
    std::fs::write(&ivf_path, &ivf).unwrap();

    let out = std::process::Command::new(&ffprobe)
        .args(["-v", "error", "-show_streams", "-show_frames", "-show_packets", "-of", "default"])
        .arg(&ivf_path)
        .output()
        .unwrap_or_else(|e| panic!("ffprobe failed: {e}"));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "ffprobe exited {:?}: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    let probe = parse_ffprobe(&text);

    let parsed = run_parser(&pkts);

    // Stream-level fields.
    let st = &probe.stream;
    assert_eq!(ff_profile(get(st, "profile")), Some(ORACLE_PROFILE), "{}: stream profile", f.name);
    assert_eq!(ff_num(get(st, "level")), Some(ORACLE_LEVEL), "{}: stream level", f.name);
    assert_eq!(ff_pix_fmt(get(st, "pix_fmt")), Some(f.format), "{}: stream pix_fmt", f.name);
    assert_eq!(ff_ratio(get(st, "sample_aspect_ratio")), Some(ORACLE_SAR), "{}: stream SAR", f.name);
    assert_eq!(ff_color(get(st, "color_range"), csp::RANGE_UNSPECIFIED), Some(csp::RANGE_MPEG), "{}: stream color_range", f.name);
    assert_eq!(ff_color(get(st, "color_space"), csp::SPC_UNSPECIFIED), Some(csp::SPC_UNSPECIFIED), "{}: stream color_space", f.name);
    assert_eq!(ff_color(get(st, "color_primaries"), csp::PRI_UNSPECIFIED), Some(csp::PRI_UNSPECIFIED), "{}: stream color_primaries", f.name);
    assert_eq!(ff_color(get(st, "color_transfer"), csp::TRC_UNSPECIFIED), Some(csp::TRC_UNSPECIFIED), "{}: stream color_transfer", f.name);

    // Frame-level fields.
    assert_eq!(probe.frames.len(), parsed.len(), "{}: frame count", f.name);
    for (i, (frame, p)) in probe.frames.iter().zip(parsed.iter()).enumerate() {
        assert_eq!(ff_num(get(frame, "key_frame")), Some(p.key_frame), "{} frame {i}: key_frame", f.name);
        assert_eq!(ff_pict_type(get(frame, "pict_type")), Some(p.pict_type), "{} frame {i}: pict_type", f.name);
        assert_eq!(ff_num(get(frame, "width")), Some(p.width), "{} frame {i}: width", f.name);
        assert_eq!(ff_num(get(frame, "height")), Some(p.height), "{} frame {i}: height", f.name);
        assert_eq!(ff_pix_fmt(get(frame, "pix_fmt")), Some(p.format), "{} frame {i}: pix_fmt", f.name);
        assert_eq!(ff_ratio(get(frame, "sample_aspect_ratio")), Some((p.sar.num, p.sar.den)), "{} frame {i}: SAR", f.name);
        assert_eq!(ff_color(get(frame, "color_range"), csp::RANGE_UNSPECIFIED), Some(p.color_range), "{} frame {i}: color_range", f.name);
        assert_eq!(ff_color(get(frame, "color_space"), csp::SPC_UNSPECIFIED), Some(p.colorspace), "{} frame {i}: color_space", f.name);
        assert_eq!(ff_color(get(frame, "color_primaries"), csp::PRI_UNSPECIFIED), Some(p.color_primaries), "{} frame {i}: color_primaries", f.name);
        assert_eq!(ff_color(get(frame, "color_transfer"), csp::TRC_UNSPECIFIED), Some(p.color_trc), "{} frame {i}: color_transfer", f.name);
    }

    // Packet-level key flags: purely parser-derived (parse_packet sets
    // AV_PKT_FLAG_KEY from parser->key_frame / pict_type).
    assert_eq!(probe.packets.len(), parsed.len(), "{}: packet count", f.name);
    for (i, (pkt, p)) in probe.packets.iter().zip(parsed.iter()).enumerate() {
        let flags = get(pkt, "flags");
        let want_key = p.key_frame == 1 || (p.key_frame == -1 && p.pict_type == picture_type::I);
        assert_eq!(flags.starts_with('K'), want_key, "{} packet {i}: flags={flags} key_frame={}", f.name, p.key_frame);
        assert_eq!(ff_num(get(pkt, "size")), Some(pkts[i].len() as i32), "{} packet {i}: size", f.name);
    }
}

#[test]
fn oracle_live_ffprobe() {
    for f in &FIXTURES {
        check_live_ffprobe(f);
    }
}

// ============================================================================
// Extradata, sequence-header-only, framerate, robustness
// ============================================================================

/// Extradata as `AV1CodecConfigurationRecord` v1 (MP4/Matroska): the
/// parser skips the 4-byte config record and parses the OBUs after it.
#[test]
fn extradata_config_record() {
    let kf = records(include_str!("av1/av1_kf_pkts.hex"));
    // Packet 0 = TD (2 bytes) + SEQ OBU (12 bytes) + FRAME OBU.
    let seq_obu = kf[0][2..14].to_vec();
    let mut extra = vec![0x81, 0x00, 0x00, 0x00];
    extra.extend_from_slice(&seq_obu);

    let mut s = av1_parser_init().expect("init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AV1;
    avctx.extradata = extra;
    avctx.extradata_size = 16;

    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &kf[0], 0, 0, 0).expect("parse");
    assert_eq!(index, kf[0].len() as i32);
    assert!(pkt.is_some());
    assert_eq!(s.width, 64);
    assert_eq!(s.height, 48);
    assert_eq!(s.key_frame, 1);
    assert_eq!(avctx.profile(), 0);

    // A second call must not re-parse the extradata (parsed_extradata set).
    let (index2, _) = av_parser_parse2(&mut s, &mut avctx, &kf[1], 0, 0, 0).expect("parse");
    assert_eq!(index2, kf[1].len() as i32);
    assert_eq!(s.width, 64);
}

/// A sequence-header-only packet still runs the format/profile block.
#[test]
fn sequence_header_only_packet() {
    let kf = records(include_str!("av1/av1_kf_pkts.hex"));
    let seq_obu = &kf[0][2..14];
    let mut s = av1_parser_init().expect("init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AV1;
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, seq_obu, 0, 0, 0).expect("parse");
    assert_eq!(index, seq_obu.len() as i32);
    assert!(pkt.is_some());
    assert_eq!(s.format, AV_PIX_FMT_YUV420P);
    assert_eq!(avctx.profile(), 0);
    assert_eq!(avctx.level(), 0);
    // No frame: dimensions/key_frame stay at their reset values.
    assert_eq!(s.width, 0);
    assert_eq!(s.height, 0);
    assert_eq!(s.key_frame, -1);
    assert_eq!(s.pict_type, picture_type::NONE);
    assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_UNKNOWN);
}

/// `ff_av1_framerate` (`libavcodec/av1_parse.c`) known-answer vectors.
#[test]
fn framerate_vectors() {
    let f = ff_av1_framerate;
    assert_eq!(f(1, 1, 30), AVRational::new(30, 1));
    assert_eq!(f(2, 1, 30), AVRational::new(15, 1));
    assert_eq!(f(1, 1001, 30000), AVRational::new(30000, 1001));
    assert_eq!(f(1, 1, 1), AVRational::new(1, 1));
    assert_eq!(f(0, 1, 30), AVRational::new(0, 1));
    assert_eq!(f(1, 0, 30), AVRational::new(0, 1));
    assert_eq!(f(1, 1, 0), AVRational::new(0, 1));
    // overflow guard: ticks_per_frame < INT64_MAX / units_per_tick
    assert_eq!(f(i64::MAX / 2, 2, 30), AVRational::new(0, 1));
    // passes the guard but the reduction is not exact within INT_MAX
    assert_eq!(f(i64::MAX / 2 - 1, 2, 30), AVRational::new(0, 1));
    assert_eq!(f(1, 1, 1 << 32), AVRational::new(0, 1));
    assert_eq!(f(1, 1, i64::from(i32::MAX)), AVRational::new(i32::MAX, 1));
}

/// Synthetic sequence header with `timing_info`: the parser publishes the
/// framerate even without any frame OBU.
#[test]
fn synthetic_timing_info_framerate() {
    let seq = synthetic_seq_header_timing();
    let mut s = av1_parser_init().expect("init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AV1;
    let (index, _pkt) = av_parser_parse2(&mut s, &mut avctx, &seq, 0, 0, 0).expect("parse");
    assert_eq!(index, seq.len() as i32);
    assert_eq!(avctx.framerate(), AVRational::new(30, 1));
    assert_eq!(s.format, AV_PIX_FMT_YUV420P);
    assert_eq!(avctx.sample_aspect_ratio(), AVRational::new(0, 1));
}

/// Build a `sequence_header_obu` payload (with timing info) + OBU header.
fn synthetic_seq_header_timing() -> Vec<u8> {
    fn put(bits: &mut Vec<bool>, v: u32, n: u32) {
        for i in (0..n).rev() {
            bits.push((v >> i) & 1 != 0);
        }
    }
    let mut bits: Vec<bool> = Vec::new();
    put(&mut bits, 0, 3); // seq_profile
    put(&mut bits, 0, 1); // still_picture
    put(&mut bits, 0, 1); // reduced_still_picture_header
    put(&mut bits, 1, 1); // timing_info_present_flag
    put(&mut bits, 1, 32); // num_units_in_display_tick
    put(&mut bits, 30, 32); // time_scale
    put(&mut bits, 1, 1); // equal_picture_interval
    put(&mut bits, 1, 1); // num_ticks_per_picture_minus_1 = uvlc(0)
    put(&mut bits, 0, 1); // decoder_model_info_present_flag
    put(&mut bits, 0, 1); // initial_display_delay_present_flag
    put(&mut bits, 0, 5); // operating_points_cnt_minus_1
    put(&mut bits, 0, 12); // operating_point_idc[0]
    put(&mut bits, 0, 5); // seq_level_idx[0]
    put(&mut bits, 5, 4); // frame_width_bits_minus_1 (6 bits)
    put(&mut bits, 5, 4); // frame_height_bits_minus_1
    put(&mut bits, 63, 6); // max_frame_width_minus_1 (64)
    put(&mut bits, 47, 6); // max_frame_height_minus_1 (48)
    put(&mut bits, 0, 1); // frame_id_numbers_present_flag
    put(&mut bits, 0, 1); // use_128x128_superblock
    put(&mut bits, 0, 1); // enable_filter_intra
    put(&mut bits, 0, 1); // enable_intra_edge_filter
    put(&mut bits, 0, 1); // enable_interintra_compound
    put(&mut bits, 0, 1); // enable_masked_compound
    put(&mut bits, 0, 1); // enable_warped_motion
    put(&mut bits, 0, 1); // enable_dual_filter
    put(&mut bits, 0, 1); // enable_order_hint
    put(&mut bits, 0, 1); // seq_choose_screen_content_tools
    put(&mut bits, 0, 1); // seq_force_screen_content_tools
    put(&mut bits, 0, 1); // enable_superres
    put(&mut bits, 0, 1); // enable_cdef
    put(&mut bits, 0, 1); // enable_restoration
    put(&mut bits, 0, 1); // high_bitdepth
    put(&mut bits, 0, 1); // mono_chrome
    put(&mut bits, 0, 1); // color_description_present_flag
    put(&mut bits, 0, 1); // color_range
    put(&mut bits, 0, 2); // chroma_sample_position
    put(&mut bits, 0, 1); // separate_uv_delta_q
    put(&mut bits, 0, 1); // film_grain_params_present
    put(&mut bits, 1, 1); // trailing_one_bit
    let pad = (8 - bits.len() % 8) % 8;
    bits.resize(bits.len() + pad, false);
    let mut payload = Vec::new();
    for chunk in bits.chunks(8) {
        let mut b = 0u8;
        for (i, bit) in chunk.iter().enumerate() {
            if *bit {
                b |= 1 << (7 - i);
            }
        }
        payload.push(b);
    }
    let mut obu = vec![0x0a, payload.len() as u8];
    obu.extend_from_slice(&payload);
    obu
}

/// Garbage and truncation must never panic; every call returns the input
/// size (the parser cannot fail).
#[test]
fn garbage_and_truncation_are_safe() {
    let mut s = av1_parser_init().expect("init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AV1;

    // Empty input: returns 0, no packet, resets the per-frame fields.
    let (index, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, 0).unwrap();
    assert_eq!(index, 0);
    assert!(pkt.is_none());
    assert_eq!(s.key_frame, -1);
    assert_eq!(s.pict_type, picture_type::NONE);
    assert_eq!(s.picture_structure, AV_PICTURE_STRUCTURE_UNKNOWN);

    let mut seed = 0x1234_5678u32;
    for len in [1usize, 2, 3, 5, 9, 17, 64, 257, 1024] {
        let mut data = vec![0u8; len];
        for b in &mut data {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 16) as u8;
        }
        let (index, _) = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0).unwrap();
        assert_eq!(index, len as i32);
    }

    // Truncations of a real keyframe packet.
    let kf = records(include_str!("av1/av1_kf_pkts.hex"));
    for cut in 0..kf[0].len() {
        let (index, _) = av_parser_parse2(&mut s, &mut avctx, &kf[0][..cut], 0, 0, 0).unwrap();
        assert_eq!(index, cut as i32);
    }
}

/// The pixel-format constants mirror `FFmpeg`'s native-endian aliases.
#[test]
fn pix_fmt_constant_values() {
    assert_eq!(AV_PIX_FMT_YUV420P, 0);
    assert_eq!(AV_PIX_FMT_YUV420P10, 62);
    assert_eq!(AV_PIX_FMT_YUV422P10, 64);
    assert_eq!(AV_PIX_FMT_YUV444P10, 68);
    assert_eq!(AV_PIX_FMT_YUV420P12, 123);
    assert_eq!(AV_PIX_FMT_YUV422P12, 127);
    assert_eq!(AV_PIX_FMT_YUV444P12, 131);
    assert_eq!(AV_PIX_FMT_GRAY10, 168);
    assert_eq!(AV_PIX_FMT_GRAY12, 166);
    assert_eq!(AV_PIX_FMT_GBRP12, 135);
}
