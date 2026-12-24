//! Oracle tests for the eighth wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `vpcc.c`, `codecstring.c` and `httpauth.c`
//! (FFmpeg release/9.1).
//!
//! Expected values come from the unmodified release/9.1 C sources
//! (`vpcc.c`, `codecstring.c`, `httpauth.c`, `lcevc.c`, `h2645_parse.c`)
//! compiled with gcc against minimal stubs, and from the installed FFmpeg 9.1
//! CLI:
//! * `vpcC` box payloads written by the system `ffmpeg` mp4 muxer are compared
//!   byte-for-byte with [`ff_isom_write_vpcc`];
//! * `CODECS` attributes written by the system `ffmpeg` HLS muxer are compared
//!   with [`ff_make_codec_str`];
//! * `Authorization` headers sent by the system `ffmpeg` HTTP client to a
//!   loopback server are compared with [`ff_http_auth_create_response`].

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::too_many_lines
)]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_AC3, AV_CODEC_ID_AV1, AV_CODEC_ID_EAC3, AV_CODEC_ID_FLAC,
    AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_LCEVC, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3,
    AV_CODEC_ID_MPEG4, AV_CODEC_ID_OPUS, AV_CODEC_ID_VORBIS, AV_CODEC_ID_VP8, AV_CODEC_ID_VP9,
    AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{
    AV_LEVEL_UNKNOWN, AV_PROFILE_UNKNOWN, AVCodecParameters, color,
};
use rustmpeg_codec_core::profiles::AV_PROFILE_VP9_1;
use rustmpeg_format_core::aviobuf::{avio_close_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::codecstring::{
    LCEVCDecoderConfigurationRecord, MKTAG_HVC1, av_mime_codec_str, ff_lcvec_parse_config_record,
    ff_make_codec_str,
};
use rustmpeg_format_core::httpauth::{
    HTTP_AUTH_BASIC, HTTP_AUTH_DIGEST, HTTP_AUTH_NONE, HTTPAuthState, ff_http_auth_create_response,
    ff_http_auth_handle_header, ff_parse_key_value, make_digest_auth_with_cnonce_words,
};
use rustmpeg_format_core::vpcc::{
    VP9_SYNCCODE, VPCC, ff_isom_get_vpcc_features, ff_isom_write_vpcc,
    vpx_chroma_subsampling,
};
use rustmpeg_util::AVRational;
use rustmpeg_util::bprint::AVBPrint;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

// ===========================================================================
// helpers
// ===========================================================================

/// Locate a system tool, skipping this workspace's own CLI shims.
fn system_tool(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(&exe);
        if !cand.is_file() {
            continue;
        }
        let Ok(out) = Command::new(&cand).arg("-version").output() else {
            continue;
        };
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains(&format!("{name} version")) && !text.contains("rustmpeg") {
            return Some(cand);
        }
    }
    None
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "rustmpeg_fmtcore8_{}_{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hex_bytes(s: &str) -> Vec<u8> {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    (0..compact.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&compact[i..i + 2], 16).unwrap())
        .collect()
}

fn bits_to_bytes(bits: &str) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, c) in bits.bytes().enumerate() {
        if c == b'1' {
            out[i >> 3] |= 1 << (7 - (i & 7));
        }
    }
    out
}

fn c_str(buf: &[u8]) -> String {
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

fn video_par(codec_id: i32) -> AVCodecParameters {
    AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, codec_id)
}

/// Extract a box payload by fourcc (validating the box size).
fn find_box_payload(
    data: &[u8],
    tag: &[u8; 4],
    validate: impl Fn(&[u8]) -> bool,
) -> Option<Vec<u8>> {
    let mut i = 4usize;
    while i + 4 <= data.len() {
        if &data[i..i + 4] == tag {
            let start = i - 4;
            let size =
                u32::from_be_bytes(data[start..start + 4].try_into().unwrap()) as usize;
            if size >= 8 && start + size <= data.len() {
                let payload = &data[i + 4..start + size];
                if validate(payload) {
                    return Some(payload.to_vec());
                }
            }
        }
        i += 1;
    }
    None
}

fn codec_str(par: &AVCodecParameters, frame_rate: Option<AVRational>) -> (i32, String) {
    let mut out = AVBPrint::default();
    let ret = ff_make_codec_str(par, frame_rate.as_ref(), &mut out);
    (ret, out.to_string_lossy())
}

// ===========================================================================
// vpcc.c
// ===========================================================================

#[test]
fn vpcc_features_match_c_harness() {
    // Expected values printed by gcc-compiled libavformat/vpcc.c.
    assert_eq!(VP9_SYNCCODE, 0x498342);
    assert_eq!(vpx_chroma_subsampling::SUBSAMPLING_420_VERTICAL, 0);
    assert_eq!(
        vpx_chroma_subsampling::SUBSAMPLING_420_COLLOCATED_WITH_LUMA,
        1
    );
    let mut p = video_par(0);
    p.profile = AV_PROFILE_UNKNOWN;
    p.level = AV_LEVEL_UNKNOWN;
    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    p.chroma_location = color::CHROMA_LOC_LEFT;
    p.width = 320;
    p.height = 240;
    p.color_range = color::RANGE_MPEG;
    p.color_primaries = 1;
    p.color_trc = 1;
    p.color_space = 1;

    let mut v = VPCC::default();
    let fr = AVRational::new(25, 1);
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr), &mut v), 0);
    assert_eq!(v, VPCC { profile: 0, level: 20, bitdepth: 8, chroma_subsampling: 0, full_range_flag: 0 });

    p.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr), &mut v), 0);
    assert_eq!(v, VPCC { profile: 0, level: 20, bitdepth: 8, chroma_subsampling: 1, full_range_flag: 0 });

    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
    p.width = 176;
    p.height = 144;
    p.color_range = color::RANGE_JPEG;
    let fr2997 = AVRational::new(30000, 1001);
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr2997), &mut v), 0);
    assert_eq!(v, VPCC { profile: 1, level: 10, bitdepth: 8, chroma_subsampling: 2, full_range_flag: 1 });

    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P;
    p.width = 1920;
    p.height = 1080;
    let fr60 = AVRational::new(60, 1);
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr60), &mut v), 0);
    assert_eq!(v, VPCC { profile: 1, level: 41, bitdepth: 8, chroma_subsampling: 3, full_range_flag: 1 });

    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE;
    p.width = 3840;
    p.height = 2160;
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr60), &mut v), 0);
    assert_eq!(v, VPCC { profile: 2, level: 51, bitdepth: 10, chroma_subsampling: 1, full_range_flag: 1 });

    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    p.width = 7680;
    p.height = 4320;
    let fr120 = AVRational::new(120, 1);
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr120), &mut v), 0);
    assert_eq!(v, VPCC { profile: 0, level: 62, bitdepth: 8, chroma_subsampling: 1, full_range_flag: 1 });

    // Unsupported pixel format: AVERROR_INVALIDDATA and vpcc untouched.
    p.format = 999;
    let sentinel = VPCC {
        profile: 0xAAAA_AAAAu32 as i32,
        level: 0xAAAA_AAAAu32 as i32,
        bitdepth: 0xAAAA_AAAAu32 as i32,
        chroma_subsampling: 0xAAAA_AAAAu32 as i32,
        full_range_flag: 0xAAAA_AAAAu32 as i32,
    };
    v = sentinel;
    assert_eq!(ff_isom_get_vpcc_features(&p, &[], Some(fr), &mut v), AVERROR_INVALIDDATA);
    assert_eq!(v, sentinel);

    // Bitstream parsing cases (1280x720, frame rate 120/1 -> level 41).
    let bs_cases: [(&str, &str, i32, i32); 9] = [
        // Concatenated bit strings from the gcc harness.
        ("10000010010010011000001101000010", "bs_p0_key_8", 0, 8),
        ("10100010010010011000001101000010", "bs_p1_key_8", 1, 8),
        ("100100100100100110000011010000100", "bs_p2_key_10", 2, 10),
        ("100100100100100110000011010000101", "bs_p2_key_12", 2, 12),
        ("1011000100100100110000011010000101", "bs_p3_key_12", 3, 12),
        ("1011100100100100110000011010000101", "bs_p4_key_12", 4, 12),
        ("100001001010010011000001101000010", "bs_p0_intraonly", 0, 8),
        ("1001010010100100110000011010000100", "bs_p2_intraonly", 2, 10),
        ("10000010010010011000001101000000", "bs_bad_sync", 0, 8),
    ];
    for (bits, name, profile, bitdepth) in bs_cases {
        let mut q = video_par(0);
        q.profile = AV_PROFILE_UNKNOWN;
        q.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
        q.width = 1280;
        q.height = 720;
        q.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
        q.color_range = color::RANGE_MPEG;
        let data = bits_to_bytes(bits);
        assert_eq!(data.len(), bits.len().div_ceil(8), "{name}");
        let mut out = VPCC::default();
        assert_eq!(ff_isom_get_vpcc_features(&q, &data, Some(fr120), &mut out), 0, "{name}");
        assert_eq!((out.profile, out.level, out.bitdepth), (profile, 41, bitdepth), "{name}");
    }

    // Invalid frame marker: parse_bitstream returns early, then profile is
    // inferred from pixel format (0).
    let mut q = video_par(0);
    q.profile = AV_PROFILE_UNKNOWN;
    q.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    q.width = 1280;
    q.height = 720;
    q.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    q.color_range = color::RANGE_MPEG;
    let mut out = VPCC::default();
    assert_eq!(ff_isom_get_vpcc_features(&q, &[0, 0], Some(fr120), &mut out), 0);
    assert_eq!((out.profile, out.level, out.bitdepth), (0, 41, 8));

    // Explicit profile/level and NULL frame_rate.
    let mut q = video_par(0);
    q.profile = 1;
    q.level = 51;
    q.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV422P;
    q.color_range = color::RANGE_JPEG;
    let mut out = VPCC::default();
    assert_eq!(ff_isom_get_vpcc_features(&q, &[], None, &mut out), 0);
    assert_eq!(out, VPCC { profile: 1, level: 51, bitdepth: 8, chroma_subsampling: 2, full_range_flag: 1 });

    // ff_isom_write_vpcc: 12-byte vpcC payload.
    let mut q = video_par(0);
    q.profile = 0;
    q.level = AV_LEVEL_UNKNOWN;
    q.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    q.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    q.width = 320;
    q.height = 240;
    q.color_range = color::RANGE_MPEG;
    q.color_primaries = 1;
    q.color_trc = 1;
    q.color_space = 1;
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_vpcc(&mut pb, &[], &q), 0);
    let (size, buf) = avio_close_dyn_buf(pb);
    assert_eq!(size, 12);
    assert_eq!(&buf[..size as usize], hex_bytes("010000000014820101010000").as_slice());

    // Write failure on unsupported pixel format produces no bytes.
    q.format = 999;
    let mut pb = avio_open_dyn_buf();
    assert_eq!(ff_isom_write_vpcc(&mut pb, &[], &q), AVERROR_INVALIDDATA);
    let (size, _) = avio_close_dyn_buf(pb);
    assert_eq!(size, 0);
}

#[test]
fn vpcc_cli_mp4_vpcc_matches_ffmpeg() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };
    let dir = temp_dir("vpcc_cli");

    // (output name, size, frame rate, color range, expected vpcC payload)
    let cases: [(&str, &str, &str, &str, &str); 2] = [
        (
            "a.mp4",
            "320x240",
            "25",
            "tv",
            "010000000014820202010000",
        ),
        (
            "b.mp4",
            "176x144",
            "30000/1001",
            "pc",
            "01000000000a830202010000",
        ),
    ];

    for (name, size, rate, range, expected) in cases {
        let out_path = dir.join(name);
        let status = Command::new(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc=size={size}:rate={rate}"),
                "-frames:v",
                "2",
                "-c:v",
                "libvpx-vp9",
                "-profile:v",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-color_range",
                range,
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-an",
            ])
            .arg(&out_path)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg failed for {name}");

        let data = std::fs::read(&out_path).unwrap();
        let payload = find_box_payload(&data, b"vpcC", |p| p.len() == 12)
            .unwrap_or_else(|| panic!("vpcC box not found in {name}"));
        assert_eq!(
            payload,
            hex_bytes(expected),
            "system ffmpeg vpcC payload for {name}"
        );

        let (w, h) = size.split_once('x').unwrap();
        let (num, den) = if let Some((n, d)) = rate.split_once('/') {
            (n.parse::<i32>().unwrap(), d.parse::<i32>().unwrap())
        } else {
            (rate.parse::<i32>().unwrap(), 1)
        };
        let mut par = video_par(AV_CODEC_ID_VP9);
        par.profile = 0;
        par.level = AV_LEVEL_UNKNOWN;
        par.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
        par.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
        par.width = w.parse().unwrap();
        par.height = h.parse().unwrap();
        par.color_range = if range == "pc" {
            color::RANGE_JPEG
        } else {
            color::RANGE_MPEG
        };
        // ffprobe reports color_primaries=unknown, color_transfer=unknown,
        // color_space=bt709 for these encodes.
        par.color_primaries = color::PRIM_UNSPECIFIED;
        par.color_trc = color::TRC_UNSPECIFIED;
        par.color_space = color::SPC_BT709;

        let mut vpcc = VPCC::default();
        assert_eq!(
            ff_isom_get_vpcc_features(
                &par,
                &[],
                Some(AVRational::new(num, den)),
                &mut vpcc
            ),
            0
        );
        let mut pb = avio_open_dyn_buf();
        assert_eq!(ff_isom_write_vpcc(&mut pb, &[], &par), 0);
        let (size, buf) = avio_close_dyn_buf(pb);
        assert_eq!(
            &buf[..size as usize],
            payload.as_slice(),
            "rustmpeg vpcC payload for {name}"
        );
    }
}

// ===========================================================================
// codecstring.c
// ===========================================================================

#[test]
fn codecstring_matches_c_harness() {
    let fr = AVRational::new(25, 1);

    // Simple codec ids.
    let simple: [(i32, &str); 9] = [
        (AV_CODEC_ID_VP8, "vp8"),
        (AV_CODEC_ID_VORBIS, "vorbis"),
        (AV_CODEC_ID_OPUS, "opus"),
        (AV_CODEC_ID_FLAC, "flac"),
        (AV_CODEC_ID_MPEG4, "mp4v.20"),
        (AV_CODEC_ID_MP2, "mp4a.40.33"),
        (AV_CODEC_ID_MP3, "mp4a.40.34"),
        (AV_CODEC_ID_AC3, "ac-3"),
        (AV_CODEC_ID_EAC3, "ec-3"),
    ];
    for (id, expected) in simple {
        let mut p = video_par(id);
        p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
        let (ret, s) = codec_str(&p, Some(fr));
        assert_eq!(ret, 0);
        assert_eq!(s, expected);
    }

    // Unknown codec id -> AVERROR(EINVAL).
    let p = video_par(999);
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!(ret, -22);
    assert!(s.is_empty());

    // AAC.
    let mut p = video_par(AV_CODEC_ID_AAC);
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "mp4a.40.2"));
    p.extradata = vec![0x12, 0x10];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "mp4a.40.2"));
    p.extradata = vec![0xf8, 0x00];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "mp4a.40.32"));
    p.extradata.clear();
    p.profile = 4;
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "mp4a.40.5"));

    // VP9.
    let mut p = video_par(AV_CODEC_ID_VP9);
    p.profile = AV_PROFILE_UNKNOWN;
    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    p.width = 176;
    p.height = 144;
    p.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    let (ret, s) = codec_str(&p, Some(AVRational::new(30000, 1001)));
    assert_eq!((ret, s.as_str()), (0, "vp09.00.10.08"));
    let (ret, s) = codec_str(&p, Some(AVRational::new(25, 1)));
    assert_eq!((ret, s.as_str()), (0, "vp09.00.10.08"));
    let (ret, s) = codec_str(&p, None);
    assert_eq!((ret, s.as_str()), (0, "vp09.00.10.08"));
    p.profile = 2;
    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE;
    p.width = 1920;
    p.height = 1080;
    let (ret, s) = codec_str(&p, Some(AVRational::new(60, 1)));
    assert_eq!((ret, s.as_str()), (0, "vp09.02.41.10"));
    p.format = 999;
    let (ret, s) = codec_str(&p, Some(AVRational::new(60, 1)));
    assert_eq!((ret, s.as_str()), (0, "vp9"));

    // H264.
    let mut p = video_par(AV_CODEC_ID_H264);
    p.extradata = vec![0x01, 0x42, 0xc0, 0x1e, 0xff, 0xe1, 0x00, 0x0a];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "avc1.42c01e"));
    p.extradata = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xc0, 0x1e];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "avc1.42c01e"));
    p.extradata = vec![0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x28];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "avc1.640028"));
    p.extradata.clear();
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));
    p.extradata = vec![0x02, 0x00, 0x00, 0x00];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));

    // HEVC (hvc1).
    let mut p = video_par(AV_CODEC_ID_HEVC);
    p.codec_tag = MKTAG_HVC1;
    let mut ed = vec![0u8; 40];
    ed[0..6].copy_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x42, 0x01]);
    let rbsp = [
        0x01u8, 0x02, 0x11, 0x22, 0x33, 0x44, 0xab, 0xcd, 0x00, 0x00, 0x00, 0x00, 0x1f,
    ];
    ed[6..6 + rbsp.len()].copy_from_slice(&rbsp);
    p.extradata = ed.clone();
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "hvc1.2.22cc4488.L31.ab.c"));
    ed[6 + 7] = 0x0f;
    p.extradata = ed.clone();
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "hvc1.2.22cc4488.L31.ab"));
    p.codec_tag = MKTAG_HVC1 ^ 0x0101_0101;
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));
    // Too short extradata (the C loop requires off + 19 < extradata_size).
    p.codec_tag = MKTAG_HVC1;
    p.extradata = ed[..19].to_vec();
    p.profile = 1;
    p.level = 120;
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));

    // LCEVC version-1 record.
    let mut p = video_par(AV_CODEC_ID_LCEVC);
    p.extradata = vec![1, 7, 5, 0, 0, 0, 0, 0x07, 0x80, 0, 0, 0x04, 0x38];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "lvc1.vprf7.vlev5"));
    p.extradata = vec![1, 7, 5, 0, 0];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (AVERROR_INVALIDDATA, ""));
    p.extradata.clear();
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));

    // AV1 av1C.
    let mut p = video_par(AV_CODEC_ID_AV1);
    p.extradata = vec![0x81, 0x08, 0x0c, 0x00];
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "av01.0.08M.08"));
    // A reduced-still-picture sequence header OBU with color description:
    // profile 0, level 8, 8-bit, mono 0, primaries 1, transfer 13, matrix 6,
    // full range, chroma 4:2:0 (fixed for Main), chroma_sample_position 0.
    let mut payload_bits = String::new();
    payload_bits.push_str("000"); // profile
    payload_bits.push_str("0"); // still_picture
    payload_bits.push_str("1"); // reduced_still_picture_header
    payload_bits.push_str("01000"); // level
    payload_bits.push_str("0000"); // frame_width_bits_minus_1
    payload_bits.push_str("0000"); // frame_height_bits_minus_1
    payload_bits.push_str("0"); // max_frame_width_minus_1 (1 bit)
    payload_bits.push_str("0"); // max_frame_height_minus_1 (1 bit)
    payload_bits.push_str("000"); // superblock / filter intra / intra edge
    payload_bits.push_str("000"); // superres / cdef / restoration
    payload_bits.push_str("0"); // high_bitdepth
    payload_bits.push_str("0"); // monochrome
    payload_bits.push_str("1"); // color_description_present_flag
    payload_bits.push_str("00000001"); // color_primaries = 1
    payload_bits.push_str("00001101"); // transfer_characteristics = 13
    payload_bits.push_str("00000110"); // matrix_coefficients = 6
    payload_bits.push_str("1"); // color_range
    payload_bits.push_str("00"); // chroma_sample_position
    payload_bits.push_str("0"); // separate_uv_delta_q
    payload_bits.push_str("0"); // film_grain_params_present
    payload_bits.push_str("1"); // trailing stop bit
    let mut obu_payload = bits_to_bytes(&payload_bits);
    // Pad to a full byte with trailing zero bits.
    while obu_payload.len() * 8 < payload_bits.len() {
        obu_payload.push(0);
    }
    let mut obu = vec![0x0a]; // OBU_SEQUENCE_HEADER, has_size_field=1
    obu.push(obu_payload.len() as u8);
    obu.extend_from_slice(&obu_payload);
    p.extradata = obu;
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (0, "av01.0.08M.08.0.110.01.13.06.1"));
    p.extradata.clear();
    let (ret, s) = codec_str(&p, Some(fr));
    assert_eq!((ret, s.as_str()), (-22, ""));

    // av_mime_codec_str wrapper.
    let mut p = video_par(AV_CODEC_ID_VP9);
    p.profile = AV_PROFILE_VP9_1;
    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    p.width = 176;
    p.height = 144;
    p.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    let mut out = AVBPrint::default();
    let ret = av_mime_codec_str(&p, AVRational::new(25, 1), &mut out);
    assert_eq!((ret, out.to_string_lossy().as_str()), (0, "vp09.01.10.08"));
}

#[test]
fn codecstring_cli_hls_codecs_match_ffmpeg() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };
    let dir = temp_dir("codecstring_cli");

    // --- H.264 + AAC HLS ---
    let hls_dir = dir.join("h264_hls");
    std::fs::create_dir_all(&hls_dir).unwrap();
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=176x144:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-level",
            "3.0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-f",
            "hls",
            "-hls_time",
            "100",
            "-hls_playlist_type",
            "vod",
            "-master_pl_name",
            "master.m3u8",
            "-hls_segment_filename",
        ])
        .arg(hls_dir.join("seg%03d.ts"))
        .arg(hls_dir.join("media.m3u8"))
        .status()
        .unwrap();
    assert!(status.success());
    let master = std::fs::read_to_string(hls_dir.join("master.m3u8")).unwrap();
    let codecs = master
        .lines()
        .find_map(|l| l.split("CODECS=\"").nth(1))
        .and_then(|l| l.split('"').next())
        .expect("CODECS attribute in HLS master playlist");
    assert_eq!(codecs, "avc1.42c01e,mp4a.40.2");

    // Raw H.264 elementary stream from the same encoder settings: starts with
    // 00 00 00 01 67 ... (the SPS read by codecstring.c).
    let h264_path = dir.join("video.h264");
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=176x144:rate=25",
            "-frames:v",
            "1",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-level",
            "3.0",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-f",
            "h264",
        ])
        .arg(&h264_path)
        .status()
        .unwrap();
    assert!(status.success());
    let h264 = std::fs::read(&h264_path).unwrap();
    let mut p = video_par(AV_CODEC_ID_H264);
    p.extradata = h264;
    let (ret, video_str) = codec_str(&p, Some(AVRational::new(25, 1)));
    assert_eq!(ret, 0);
    assert_eq!(video_str, "avc1.42c01e");
    let p = video_par(AV_CODEC_ID_AAC);
    let (ret, audio_str) = codec_str(&p, Some(AVRational::new(25, 1)));
    assert_eq!(ret, 0);
    assert_eq!(audio_str, "mp4a.40.2");
    assert_eq!(codecs, format!("{video_str},{audio_str}"));

    // --- VP9 + Opus fMP4 HLS ---
    let hls3 = dir.join("vp9_hls");
    std::fs::create_dir_all(&hls3).unwrap();
    let status = Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=176x144:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "1",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "100k",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            "-f",
            "hls",
            "-hls_segment_type",
            "fmp4",
            "-hls_time",
            "100",
            "-hls_playlist_type",
            "vod",
            "-master_pl_name",
            "master.m3u8",
            "-hls_fmp4_init_filename",
        ])
        .arg(hls3.join("init.mp4"))
        .args(["-hls_segment_filename"])
        .arg(hls3.join("seg%03d.m4s"))
        .arg(hls3.join("media.m3u8"))
        .status()
        .unwrap();
    assert!(status.success());
    let master = std::fs::read_to_string(hls3.join("master.m3u8")).unwrap();
    let codecs = master
        .lines()
        .find_map(|l| l.split("CODECS=\"").nth(1))
        .and_then(|l| l.split('"').next())
        .expect("CODECS attribute in VP9 HLS master playlist");
    assert_eq!(codecs, "vp09.01.10.08,opus");

    let mut p = video_par(AV_CODEC_ID_VP9);
    p.profile = AV_PROFILE_VP9_1;
    p.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    p.width = 176;
    p.height = 144;
    p.chroma_location = color::CHROMA_LOC_UNSPECIFIED;
    let (ret, video_str) = codec_str(&p, Some(AVRational::new(25, 1)));
    assert_eq!(ret, 0);
    assert_eq!(video_str, "vp09.01.10.08");
    let p = video_par(AV_CODEC_ID_OPUS);
    let (ret, audio_str) = codec_str(&p, Some(AVRational::new(25, 1)));
    assert_eq!(ret, 0);
    assert_eq!(audio_str, "opus");
    assert_eq!(codecs, format!("{video_str},{audio_str}"));
}

// ===========================================================================
// lcevc.c helper (used by codecstring.c)
// ===========================================================================

#[test]
fn lcevc_parse_config_record_v1_and_annexb() {
    // Version 1 ISO record (13 bytes).
    let rec = [
        1u8, 7, 5, 0, 0, 0, 0, 0x07, 0x80, 0, 0, 0x04, 0x38,
    ];
    let mut lvcc = LCEVCDecoderConfigurationRecord::default();
    assert_eq!(ff_lcvec_parse_config_record(&mut lvcc, &rec), 0);
    assert_eq!(lvcc.profile_idc, 7);
    assert_eq!(lvcc.level_idc, 5);
    assert_eq!(lvcc.pic_width_in_luma_samples, 1920);
    assert_eq!(lvcc.pic_height_in_luma_samples, 1080);
    // Short record -> AVERROR_INVALIDDATA.
    assert_eq!(
        ff_lcvec_parse_config_record(&mut lvcc, &rec[..12]),
        AVERROR_INVALIDDATA
    );
    assert_eq!(ff_lcvec_parse_config_record(&mut lvcc, &[]), AVERROR_INVALIDDATA);

    // Annex B: 00 00 00 01, NAL header 0x7a 0x00 (type 29 IDR), sequence
    // config block (profile 7, level 5) + global config block (resolution
    // type 4 -> 640x360, chroma 1, bit depth 1 -> 2), trailing 0x80.
    let annexb = [
        0x00, 0x00, 0x00, 0x01, 0x7a, 0x00, 0x40, 0x75, 0x00, 0x41, 0x08, 0x44, 0x80,
    ];
    let mut lvcc = LCEVCDecoderConfigurationRecord::default();
    assert_eq!(ff_lcvec_parse_config_record(&mut lvcc, &annexb), 0);
    assert_eq!(lvcc.profile_idc, 7);
    assert_eq!(lvcc.level_idc, 5);
    assert_eq!(lvcc.sublevel_idc, 0);
    assert_eq!(lvcc.chroma_format_idc, 1);
    assert_eq!(lvcc.bit_depth_luma_minus8, 2);
    assert_eq!(lvcc.bit_depth_chroma_minus8, 2);
    assert_eq!(lvcc.pic_width_in_luma_samples, 640);
    assert_eq!(lvcc.pic_height_in_luma_samples, 360);

    // No start code / no IDR -> AVERROR_INVALIDDATA.
    let no_idr = [0x00, 0x00, 0x00, 0x01, 0x40, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(
        ff_lcvec_parse_config_record(&mut lvcc, &no_idr),
        AVERROR_INVALIDDATA
    );
    let garbage = [0x40, 0x41, 0x42, 0x43, 0x44, 0x45];
    assert_eq!(
        ff_lcvec_parse_config_record(&mut lvcc, &garbage),
        AVERROR_INVALIDDATA
    );
    // Missing global config -> AVERROR_INVALIDDATA.
    let no_gc = [0x00, 0x00, 0x00, 0x01, 0x7a, 0x00, 0x40, 0x75, 0x00, 0x80];
    assert_eq!(
        ff_lcvec_parse_config_record(&mut lvcc, &no_gc),
        AVERROR_INVALIDDATA
    );
    // payload_size_type 6 -> AVERROR_PATCHWELCOME.
    let patch = [0x00, 0x00, 0x00, 0x01, 0x7a, 0x00, 0xc0, 0x00, 0x00, 0x00];
    assert_eq!(
        ff_lcvec_parse_config_record(&mut lvcc, &patch),
        rustmpeg_util::error::AVERROR_PATCHWELCOME
    );
}

// ===========================================================================
// httpauth.c
// ===========================================================================

#[test]
fn httpauth_parse_key_value_matches_c() {
    // C parser: keys include '=', quoted values unescape \" and \\, unquoted
    // values stop at whitespace or ',', commas/whitespace skipped between pairs.
    let kv = ff_parse_key_value(
        " realm=\"a\\\"b\\\\c\" , charset=UTF-8, empty=\"\", flag",
    );
    assert_eq!(kv.len(), 3);
    assert_eq!(kv[0].key, b"realm=");
    assert_eq!(kv[0].value, b"a\"b\\c");
    assert_eq!(kv[1].key, b"charset=");
    assert_eq!(kv[1].value, b"UTF-8");
    assert_eq!(kv[2].key, b"empty=");
    assert_eq!(kv[2].value, b"");
    // No whitespace skipping between '=' and an unquoted value: the first
    // value is empty, then the parser continues at the next pair.
    let kv = ff_parse_key_value("a= b=c");
    assert_eq!(kv.len(), 2);
    assert_eq!(kv[0].key, b"a=");
    assert_eq!(kv[0].value, b"");
    assert_eq!(kv[1].key, b"b=");
    assert_eq!(kv[1].value, b"c");

    let kv = ff_parse_key_value("realm=\"unterminated\\");
    assert_eq!(kv.len(), 1);
    assert_eq!(kv[0].value, b"unterminated");

    let kv = ff_parse_key_value("nokeyvalue");
    assert!(kv.is_empty());
}

#[test]
fn httpauth_state_and_response_match_c_harness() {
    let mut s = HTTPAuthState::default();
    assert_eq!(s.auth_type, HTTP_AUTH_NONE);
    assert_eq!(s.realm_str(), "");
    assert_eq!(ff_http_auth_create_response(&mut s, Some("user:pass"), "/p", "GET"), None);

    // Basic challenge.
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic realm=\"test realm\"");
    assert_eq!(s.auth_type, HTTP_AUTH_BASIC);
    assert_eq!(s.realm_str(), "test realm");
    assert_eq!(s.stale, 0);
    assert_eq!(
        ff_http_auth_create_response(&mut s, Some("user:pass"), "/p", "GET").as_deref(),
        Some("Authorization: Basic dXNlcjpwYXNz\r\n")
    );
    assert_eq!(
        ff_http_auth_create_response(&mut s, Some("us%65r:p%61ss%3B"), "/p", "GET").as_deref(),
        Some("Authorization: Basic dXNlcjpwYXNzOw==\r\n")
    );
    assert_eq!(ff_http_auth_create_response(&mut s, Some("nocolon"), "/p", "GET"), None);
    assert_eq!(ff_http_auth_create_response(&mut s, None, "/p", "GET"), None);
    s.stale = 1;
    assert_eq!(
        ff_http_auth_create_response(&mut s, Some("a:b"), "/p", "GET").as_deref(),
        Some("Authorization: Basic YTpi\r\n")
    );
    assert_eq!(s.stale, 0);

    // Case-insensitive key/prefix, escaped realm, extra params ignored.
    s.auth_type = HTTP_AUTH_NONE;
    s.stale = 0;
    s.realm[0] = 0;
    ff_http_auth_handle_header(
        &mut s,
        "www-authenticate",
        "basic realm=\"a\\\"b\\\\c\", charset=\"UTF-8\"",
    );
    assert_eq!(s.auth_type, HTTP_AUTH_BASIC);
    assert_eq!(s.realm_str(), "a\"b\\c");

    // Digest challenge + deterministic response (gcc harness cnonce words
    // 0x11223344, 0x55667788 -> "4433221188776655").
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(
        &mut s,
        "WWW-Authenticate",
        "Digest realm=\"testrealm\", nonce=\"abcdef1234567890\", algorithm=MD5, qop=\"auth\", opaque=\"opaque\"",
    );
    assert_eq!(s.auth_type, HTTP_AUTH_DIGEST);
    assert_eq!(s.realm_str(), "testrealm");
    assert_eq!(c_str(&s.digest_params.nonce), "abcdef1234567890");
    assert_eq!(c_str(&s.digest_params.algorithm), "MD5");
    assert_eq!(c_str(&s.digest_params.qop), "auth");
    assert_eq!(c_str(&s.digest_params.opaque), "opaque");
    assert_eq!(s.digest_params.nc, 0);
    let words = [0x1122_3344u32, 0x5566_7788u32];

    let r = make_digest_auth_with_cnonce_words(
        &mut s, "user", "pass", "/in.mp4", "GET", words,
    );
    assert_eq!(
        r.as_deref(),
        Some("Authorization: Digest username=\"user\", realm=\"testrealm\", nonce=\"abcdef1234567890\", uri=\"/in.mp4\", response=\"7c0a29b9d566cf6344f2104c98dac99a\", algorithm=\"MD5\", opaque=\"opaque\", qop=\"auth\", cnonce=\"4433221188776655\", nc=00000001\r\n")
    );
    assert_eq!(s.digest_params.nc, 1);
    let r = make_digest_auth_with_cnonce_words(
        &mut s, "user", "pass", "/in.mp4", "GET", words,
    );
    assert_eq!(
        r.as_deref(),
        Some("Authorization: Digest username=\"user\", realm=\"testrealm\", nonce=\"abcdef1234567890\", uri=\"/in.mp4\", response=\"dcd767d57dfa3a2b893988d55822df8b\", algorithm=\"MD5\", opaque=\"opaque\", qop=\"auth\", cnonce=\"4433221188776655\", nc=00000002\r\n")
    );
    assert_eq!(s.digest_params.nc, 2);
    let r = make_digest_auth_with_cnonce_words(
        &mut s, "user", "pass", "/x", "POST", words,
    );
    assert_eq!(
        r.as_deref(),
        Some("Authorization: Digest username=\"user\", realm=\"testrealm\", nonce=\"abcdef1234567890\", uri=\"/x\", response=\"e5ed31486184713a6381602615ceb12e\", algorithm=\"MD5\", opaque=\"opaque\", qop=\"auth\", cnonce=\"4433221188776655\", nc=00000003\r\n")
    );
    assert_eq!(s.digest_params.nc, 3);

    // CR/LF rejection in path or credentials.
    assert_eq!(
        ff_http_auth_create_response(&mut s, Some("user:pass"), "/bad\r\n", "GET"),
        None
    );
    assert_eq!(
        ff_http_auth_create_response(&mut s, Some("us\rer:pass"), "/ok", "GET"),
        None
    );

    // qop selection: strstr("auth") + whitespace/comma boundaries.
    let qop_cases: [(&str, &str); 7] = [
        ("auth", "auth"),
        ("auth-int", ""),
        ("auth,auth-int", "auth"),
        ("foo auth", "auth"),
        ("xauth", ""),
        ("", ""),
        ("\"\"auth", ""),
    ];
    for (qop_in, qop_after) in qop_cases {
        let mut s = HTTPAuthState::default();
        let hdr = format!(
            "Digest realm=\"r\", nonce=\"n\", algorithm=MD5, qop=\"{qop_in}\""
        );
        ff_http_auth_handle_header(&mut s, "WWW-Authenticate", &hdr);
        assert_eq!(c_str(&s.digest_params.qop), qop_after, "qop={qop_in}");
        let r = make_digest_auth_with_cnonce_words(&mut s, "u", "p", "/", "GET", words);
        if qop_after == "auth" {
            assert_eq!(
                r.as_deref(),
                Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"6ce2b27d0f91cdb84afe2f53fe7dc6d7\", algorithm=\"MD5\", qop=\"auth\", cnonce=\"4433221188776655\", nc=00000001\r\n")
            );
        } else {
            assert_eq!(
                r.as_deref(),
                Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"f23121ca97143c6b358da620220c83b4\", algorithm=\"MD5\"\r\n")
            );
        }
    }

    // Algorithm variants.
    let alg_cases: [(&str, Option<&str>); 9] = [
        (
            "",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"f23121ca97143c6b358da620220c83b4\"\r\n"),
        ),
        (
            "MD5",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"f23121ca97143c6b358da620220c83b4\", algorithm=\"MD5\"\r\n"),
        ),
        (
            "MD5-sess",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"c31fd677a1342889a1408d748fee6680\", algorithm=\"MD5-sess\"\r\n"),
        ),
        (
            "SHA-256",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"2543a936f96e723ee8500e9f9b02c068e91d314c4170b419da234eb029965532\", algorithm=\"SHA-256\"\r\n"),
        ),
        (
            "SHA-256-sess",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"c7e4916420f6b3632d425221e316138122764d7972515ba258e88f0f21fac8a7\", algorithm=\"SHA-256-sess\"\r\n"),
        ),
        (
            "SHA-512-256",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"508c0332e3f4d312b395822796e242586651a628ed69f90cc97b26a959e27de6\", algorithm=\"SHA-512-256\"\r\n"),
        ),
        (
            "SHA-512-256-sess",
            Some("Authorization: Digest username=\"u\", realm=\"r\", nonce=\"n\", uri=\"/\", response=\"f95c15a171794d1e35d605e127188f336fa8b46cf1c892bc29ba111258b56000\", algorithm=\"SHA-512-256-sess\"\r\n"),
        ),
        ("SHA-1", None),
        ("md5", None),
    ];
    for (alg, expected) in alg_cases {
        let mut s = HTTPAuthState::default();
        let hdr = format!("Digest realm=\"r\", nonce=\"n\", algorithm=\"{alg}\"");
        ff_http_auth_handle_header(&mut s, "WWW-Authenticate", &hdr);
        let r = make_digest_auth_with_cnonce_words(&mut s, "u", "p", "/", "GET", words);
        assert_eq!(r.as_deref(), expected, "algorithm={alg}");
    }

    // stale=true, Authentication-Info nextnonce, and Basic ignored after Digest.
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(
        &mut s,
        "Proxy-Authenticate",
        "Digest realm=\"r\", nonce=\"old\", stale=TRUE, qop=\"auth\"",
    );
    assert_eq!(s.auth_type, HTTP_AUTH_DIGEST);
    assert_eq!(c_str(&s.digest_params.stale), "TRUE");
    assert_eq!(s.stale, 1);
    ff_http_auth_handle_header(
        &mut s,
        "Authentication-Info",
        "nextnonce=\"new_nonce\", qop=auth",
    );
    assert_eq!(c_str(&s.digest_params.nonce), "new_nonce");
    assert_eq!(c_str(&s.digest_params.qop), "auth");
    assert_eq!(s.stale, 1);
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic realm=\"ignored\"");
    assert_eq!(s.auth_type, HTTP_AUTH_DIGEST);
    assert_eq!(s.realm_str(), "r");

    // realm truncation at 199 bytes (char realm[200]).
    let mut s = HTTPAuthState::default();
    let big = "A".repeat(250);
    let hdr = format!("Basic realm=\"{big}\"");
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", &hdr);
    assert_eq!(s.realm_str().len(), 199);
    assert_eq!(s.realm[199], 0);

    // Basic then Digest.
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic realm=\"r\"");
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Digest realm=\"r2\", nonce=\"n\"");
    assert_eq!(s.auth_type, HTTP_AUTH_DIGEST);
    assert_eq!(s.realm_str(), "r2");

    // C's strncmp(key, "realm=", key_len) where key_len includes the trailing
    // '=': a shorter key ending in '=' cannot match a prefix of "realm=" ("r="
    // vs "re="), and a longer key is rejected.
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic r=\"no\"");
    assert_eq!(s.realm_str(), "");
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic realmm=\"no\"");
    assert_eq!(s.realm_str(), "");
    let mut s = HTTPAuthState::default();
    ff_http_auth_handle_header(&mut s, "WWW-Authenticate", "Basic realm=\"yes\"");
    assert_eq!(s.realm_str(), "yes");
}

fn tiny_wav() -> Vec<u8> {
    let data = vec![0u8; 320];
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32 + data.len() as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&8000u32.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    wav
}

/// Run the system ffmpeg against a loopback server requiring `challenge`
/// (for Digest) or Basic auth; return the captured `Authorization` header
/// values in order.
fn run_ffmpeg_http(
    ffmpeg: &std::path::Path,
    challenge: Option<&str>,
    extra_args: &[&str],
) -> (bool, Vec<Option<String>>) {
    let body = Arc::new(tiny_wav());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let captured: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let challenge_owned = challenge.map(str::to_string);

    let handle = {
        let body = Arc::clone(&body);
        let stop = Arc::clone(&stop);
        let captured = Arc::clone(&captured);
        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if handle_http_client(
                            &mut stream,
                            challenge_owned.as_deref(),
                            &body,
                            &captured,
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        })
    };

    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error"]);
    cmd.args(extra_args);
    cmd.arg("-i");
    cmd.arg(format!("http://user:pass@127.0.0.1:{port}/in.wav"));
    cmd.args(["-f", "null", "-"]);
    let out = cmd.output().unwrap();
    stop.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    let auths = captured.lock().unwrap().clone();
    (out.status.success(), auths)
}

fn handle_http_client(
    stream: &mut TcpStream,
    challenge: Option<&str>,
    body: &[u8],
    captured: &Arc<Mutex<Vec<Option<String>>>>,
) -> std::io::Result<()> {
    // Windows accepts may inherit the listener's nonblocking mode; force
    // blocking so the request headers are read before responding.
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut req = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        let n = match stream.read(&mut tmp) {
            Ok(n) => n,
            Err(_) => 0,
        };
        if n == 0 {
            break;
        }
        req.extend_from_slice(&tmp[..n]);
        if req.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let text = String::from_utf8_lossy(&req).into_owned();
    let mut auth: Option<String> = None;
    for line in text.lines() {
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("Authorization") {
                auth = Some(value.trim().to_string());
            }
        }
    }
    captured.lock().unwrap().push(auth.clone());

    if auth.is_some() {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(body)?;
    } else {
        let ch = match challenge {
            Some(c) => c.to_string(),
            None => "Basic realm=\"test\"".to_string(),
        };
        let header = format!(
            "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: {ch}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(header.as_bytes())?;
    }
    stream.flush()?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

#[test]
fn httpauth_cli_ffmpeg_basic_and_digest() {
    let Some(ffmpeg) = system_tool("ffmpeg") else {
        eprintln!("system ffmpeg not found; skipping");
        return;
    };

    // Basic: ffmpeg sends the header pre-emptively with -auth_type basic.
    let (ok, auths) = run_ffmpeg_http(&ffmpeg, None, &["-auth_type", "basic"]);
    assert!(ok, "ffmpeg basic auth session failed");
    let first = auths
        .iter()
        .find_map(|a| a.clone())
        .expect("ffmpeg sent Authorization for Basic");
    let mut state = HTTPAuthState::default();
    state.auth_type = HTTP_AUTH_BASIC;
    let rust_auth = ff_http_auth_create_response(&mut state, Some("user:pass"), "/in.wav", "GET")
        .expect("basic response");
    assert_eq!(rust_auth.trim_end(), format!("Authorization: {first}"));
    assert_eq!(format!("Authorization: {first}"), "Authorization: Basic dXNlcjpwYXNz");

    // Digest: ffmpeg sends an unauthenticated request, parses the challenge,
    // and resends with a random cnonce. Recompute the exact response using
    // the captured cnonce words.
    let challenge = "Digest realm=\"testrealm\", nonce=\"abcdef1234567890\", algorithm=MD5, qop=\"auth\"";
    let (ok, auths) = run_ffmpeg_http(&ffmpeg, Some(challenge), &[]);
    assert!(ok, "ffmpeg digest auth session failed");
    assert!(auths.len() >= 2, "expected 401 then authorized request");
    assert!(auths[0].is_none(), "first digest request must be unauthenticated");
    let digest_header = auths
        .iter()
        .skip(1)
        .find_map(|a| a.clone())
        .expect("ffmpeg sent Digest Authorization");

    let field = |name: &str| -> String {
        let needle = format!("{name}=\"");
        let rest = digest_header.split_once(&needle).unwrap().1;
        rest.split('"').next().unwrap().to_string()
    };
    let cnonce = field("cnonce");
    assert_eq!(cnonce.len(), 16);
    let cnonce_bytes = hex_bytes(&cnonce);
    let words = [
        u32::from_ne_bytes(cnonce_bytes[0..4].try_into().unwrap()),
        u32::from_ne_bytes(cnonce_bytes[4..8].try_into().unwrap()),
    ];

    let mut state = HTTPAuthState::default();
    ff_http_auth_handle_header(&mut state, "WWW-Authenticate", challenge);
    assert_eq!(state.auth_type, HTTP_AUTH_DIGEST);
    let rust_auth = make_digest_auth_with_cnonce_words(
        &mut state, "user", "pass", "/in.wav", "GET", words,
    )
    .expect("digest response");
    assert_eq!(rust_auth.trim_end(), format!("Authorization: {digest_header}"));
    assert!(digest_header.starts_with("Digest username=\"user\", realm=\"testrealm\", nonce=\"abcdef1234567890\", uri=\"/in.wav\", response=\""));
}
