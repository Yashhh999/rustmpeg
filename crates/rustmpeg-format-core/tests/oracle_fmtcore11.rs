//! Oracle tests for the eleventh wave of `libavformat` core ports in
//! `rustmpeg-format-core`: `rtp.c`, `srtp.c` and `dvdclut.c`
//! (FFmpeg release/9.1).
//!
//! Expected values come from:
//! * the upstream `libavformat/tests/srtp.c` test vectors (the exact hex
//!   packets embedded in FFmpeg 9.1) plus a Python reference implementation
//!   of `srtp.c` using OpenSSL-compatible AES-ECB / HMAC-SHA1 (for the
//!   deterministic encrypt outputs and ROC rollover cases);
//! * C harnesses compiled with the system GCC that copy the `rtp.c` payload
//!   table and functions and the `dvdclut.c` / `colorspace.h` macros verbatim;
//! * the system ffmpeg/ffprobe 9.1 CLI: the SDP demuxer (`libavformat/rtsp.c`)
//!   calls `ff_rtp_codec_id()` while parsing `a=rtpmap:` lines and logs the
//!   resolved codec names, which exercises the payload table end-to-end.
//!
//! System ffmpeg is located by skipping the workspace's own CLI shims; if it
//! is not installed the CLI oracle test skips (the C-semantics tests still run).
//!
//! Out of scope: network/protocol servers (RTSP/RTP/SRTP/UDP protocol I/O).
//! The CLI oracle only parses a local SDP file with media ports set to 0, so
//! no sockets are opened.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::if_not_else,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_ADPCM_G722, AV_CODEC_ID_G723_1, AV_CODEC_ID_G728, AV_CODEC_ID_H261,
    AV_CODEC_ID_H263, AV_CODEC_ID_MJPEG, AV_CODEC_ID_MP2, AV_CODEC_ID_MP3,
    AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2TS, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_NONE,
    AV_CODEC_ID_PCM_ALAW, AV_CODEC_ID_PCM_MULAW, AV_CODEC_ID_PCM_S16BE, AV_CODEC_ID_QCELP,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_DATA, AVMEDIA_TYPE_UNKNOWN, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::dvdclut::{
    FF_DVDCLUT_CLUT_LEN, FF_DVDCLUT_CLUT_SIZE, FF_DVDCLUT_EXTRADATA_SIZE,
    ff_dvdclut_palette_extradata_cat, ff_dvdclut_yuv_to_rgb,
};
use rustmpeg_format_core::rtp::{
    RTP_MAX_SDES, RTP_PAYLOAD_TYPES, RTP_PT_PRIVATE, RTP_VERSION, RTP_XIPH_IDENT,
    RTCP_TX_RATIO_DEN, RTCP_TX_RATIO_NUM, RtpMuxerOptions, ff_rtp_codec_id, ff_rtp_enc_name,
    ff_rtp_get_codec_info, ff_rtp_get_payload_type, rtcp_type, rtp_pt_is_rtcp,
};
use rustmpeg_format_core::srtp::{
    SRTPContext, ff_srtp_decrypt, ff_srtp_encrypt, ff_srtp_free, ff_srtp_set_crypto,
};
use rustmpeg_util::aes::{av_aes_alloc, av_aes_crypt, av_aes_init};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, averror};
use rustmpeg_util::hmac::{AVHMACType, av_hmac_alloc, av_hmac_calc};

// ===========================================================================
// helpers
// ===========================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(clean.len() % 2, 0);
    (0..clean.len() / 2)
        .map(|i| u8::from_str_radix(&clean[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn hex_str(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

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
        "rustmpeg_fmtcore11_{}_{}",
        name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ===========================================================================
// rtp.c
// ===========================================================================

#[test]
fn rtp_constants_and_table_shape() {
    assert_eq!(RTP_PT_PRIVATE, 96);
    assert_eq!(RTP_VERSION, 2);
    assert_eq!(RTP_MAX_SDES, 256);
    assert_eq!(RTCP_TX_RATIO_NUM, 5);
    assert_eq!(RTCP_TX_RATIO_DEN, 1000);
    assert_eq!(RTP_XIPH_IDENT, 0xfecdba);

    // table + sentinel
    assert_eq!(RTP_PAYLOAD_TYPES.len(), 27);
    assert_eq!(RTP_PAYLOAD_TYPES[0].pt, 0);
    assert_eq!(RTP_PAYLOAD_TYPES[0].enc_name, "PCMU");
    assert_eq!(RTP_PAYLOAD_TYPES[0].codec_id, AV_CODEC_ID_PCM_MULAW);
    // duplicate PT 14: MP2 first, MP3 second
    assert_eq!(RTP_PAYLOAD_TYPES[12].pt, 14);
    assert_eq!(RTP_PAYLOAD_TYPES[12].codec_id, AV_CODEC_ID_MP2);
    assert_eq!(RTP_PAYLOAD_TYPES[13].pt, 14);
    assert_eq!(RTP_PAYLOAD_TYPES[13].codec_id, AV_CODEC_ID_MP3);
    // duplicate PT 32: MPEG1VIDEO first, MPEG2VIDEO second
    assert_eq!(RTP_PAYLOAD_TYPES[21].pt, 31);
    assert_eq!(RTP_PAYLOAD_TYPES[22].pt, 32);
    assert_eq!(RTP_PAYLOAD_TYPES[22].codec_id, AV_CODEC_ID_MPEG1VIDEO);
    assert_eq!(RTP_PAYLOAD_TYPES[23].pt, 32);
    assert_eq!(RTP_PAYLOAD_TYPES[23].codec_id, AV_CODEC_ID_MPEG2VIDEO);
    // PT 18 G729 has no codec_id in the table
    assert_eq!(RTP_PAYLOAD_TYPES[17].pt, 18);
    assert_eq!(RTP_PAYLOAD_TYPES[17].codec_id, AV_CODEC_ID_NONE);
    // sentinel
    let last = RTP_PAYLOAD_TYPES.last().unwrap();
    assert_eq!(last.pt, -1);
    assert_eq!(last.enc_name, "");
    assert_eq!(last.codec_type, AVMEDIA_TYPE_UNKNOWN);
    assert_eq!(last.codec_id, AV_CODEC_ID_NONE);
    assert_eq!(last.clock_rate, -1);
    assert_eq!(last.audio_channels, -1);
}

#[test]
fn rtp_rtcp_predicate_and_constants() {
    assert_eq!(rtcp_type::FIR, 192);
    assert_eq!(rtcp_type::NACK, 193);
    assert_eq!(rtcp_type::SMPTETC, 194);
    assert_eq!(rtcp_type::IJ, 195);
    assert_eq!(rtcp_type::SR, 200);
    assert_eq!(rtcp_type::RR, 201);
    assert_eq!(rtcp_type::SDES, 202);
    assert_eq!(rtcp_type::BYE, 203);
    assert_eq!(rtcp_type::APP, 204);
    assert_eq!(rtcp_type::RTPFB, 205);
    assert_eq!(rtcp_type::PSFB, 206);
    assert_eq!(rtcp_type::XR, 207);
    assert_eq!(rtcp_type::AVB, 208);
    assert_eq!(rtcp_type::RSI, 209);
    assert_eq!(rtcp_type::TOKEN, 210);

    for x in 0..=255 {
        let expected = (192..=195).contains(&x) || (200..=210).contains(&x);
        assert_eq!(rtp_pt_is_rtcp(x), expected, "x={x}");
    }
    for x in [-5, -1, 1000] {
        assert!(!rtp_pt_is_rtcp(x));
    }
}

#[test]
fn rtp_enc_name_matches_c() {
    let cases: &[(i32, &str)] = &[
        (-1, ""),
        (0, "PCMU"),
        (1, ""),
        (3, "GSM"),
        (4, "G723"),
        (5, "DVI4"),
        (6, "DVI4"),
        (7, "LPC"),
        (8, "PCMA"),
        (9, "G722"),
        (10, "L16"),
        (11, "L16"),
        (12, "QCELP"),
        (13, "CN"),
        (14, "MPA"),
        (15, "G728"),
        (16, "DVI4"),
        (17, "DVI4"),
        (18, "G729"),
        (25, "CelB"),
        (26, "JPEG"),
        (28, "nv"),
        (31, "H261"),
        (32, "MPV"),
        (33, "MP2T"),
        (34, "H263"),
        (35, ""),
        (95, ""),
        (96, ""),
        (127, ""),
    ];
    for &(pt, name) in cases {
        assert_eq!(ff_rtp_enc_name(pt), name, "pt={pt}");
    }
}

#[test]
fn rtp_codec_id_matches_c() {
    // Exact C harness outputs for ff_rtp_codec_id(name, codec_type).
    let names = [
        "PCMU", "pcmu", "PcMa", "GSM", "DVI4", "L16", "MPA", "MPV", "MP2T", "H263", "JPEG",
        "G722", "xyz", "",
    ];
    let types = [-1, 0, 1, 2];
    // Columns are codec_type = -1, 0 (VIDEO), 1 (AUDIO), 2 (DATA).
    let expected: &[[i32; 4]] = &[
        [0, 0, 284, 0],  // PCMU
        [0, 0, 284, 0],  // pcmu (case-insensitive)
        [0, 0, 285, 0],  // PcMa
        [0, 0, 0, 0],    // GSM (table codec_id NONE)
        [0, 0, 0, 0],    // DVI4
        [0, 0, 279, 0],  // L16
        [0, 0, 394, 0],  // MPA -> MP2 (first duplicate)
        [0, 1, 0, 0],    // MPV -> MPEG1VIDEO
        [0, 0, 0, 549],  // MP2T
        [0, 4, 0, 0],    // H263
        [0, 7, 0, 0],    // JPEG
        [0, 0, 345, 0],  // G722
        [0, 0, 0, 0],    // xyz
        [0, 0, 0, 0],    // empty
    ];
    for (ni, &name) in names.iter().enumerate() {
        for (ti, &ty) in types.iter().enumerate() {
            assert_eq!(
                ff_rtp_codec_id(name, ty),
                expected[ni][ti],
                "name={name:?} type={ty}"
            );
        }
    }
}

#[test]
fn rtp_get_codec_info_matches_c() {
    // Exact C harness output for pt = -1..=100:
    // (payload_type, return, codec_type, codec_id, sample_rate, nb_channels)
    // where -99 marks fields the C code leaves untouched.
    let table: &[(i32, i32, i32, i32, i32, i32)] = &[
        (-1, -1, -99, -99, 0, 0),
        (0, 0, 1, 284, 8000, 1),
        (1, -1, -99, -99, 0, 0),
        (2, -1, -99, -99, 0, 0),
        (3, -1, -99, -99, 0, 0),
        (4, 0, 1, 446, 8000, 1),
        (5, -1, -99, -99, 0, 0),
        (6, -1, -99, -99, 0, 0),
        (7, -1, -99, -99, 0, 0),
        (8, 0, 1, 285, 8000, 1),
        (9, 0, 1, 345, 8000, 1),
        (10, 0, 1, 279, 44100, 2),
        (11, 0, 1, 279, 44100, 1),
        (12, 0, 1, 418, 8000, 1),
        (13, -1, -99, -99, 0, 0),
        (14, 0, 1, 394, 0, 0),
        (15, 0, 1, 501, 8000, 1),
        (16, -1, -99, -99, 0, 0),
        (17, -1, -99, -99, 0, 0),
        (18, -1, -99, -99, 0, 0),
        (19, -1, -99, -99, 0, 0),
        (20, -1, -99, -99, 0, 0),
        (21, -1, -99, -99, 0, 0),
        (22, -1, -99, -99, 0, 0),
        (23, -1, -99, -99, 0, 0),
        (24, -1, -99, -99, 0, 0),
        (25, -1, -99, -99, 0, 0),
        (26, 0, 0, 7, 90000, 0),
        (27, -1, -99, -99, 0, 0),
        (28, -1, -99, -99, 0, 0),
        (29, -1, -99, -99, 0, 0),
        (30, -1, -99, -99, 0, 0),
        (31, 0, 0, 3, 90000, 0),
        (32, 0, 0, 1, 90000, 0),
        (33, 0, 2, 549, 90000, 0),
        (34, 0, 0, 4, 90000, 0),
        (35, -1, -99, -99, 0, 0),
        (36, -1, -99, -99, 0, 0),
        (37, -1, -99, -99, 0, 0),
        (38, -1, -99, -99, 0, 0),
        (39, -1, -99, -99, 0, 0),
        (40, -1, -99, -99, 0, 0),
        (41, -1, -99, -99, 0, 0),
        (42, -1, -99, -99, 0, 0),
        (43, -1, -99, -99, 0, 0),
        (44, -1, -99, -99, 0, 0),
        (45, -1, -99, -99, 0, 0),
        (46, -1, -99, -99, 0, 0),
        (47, -1, -99, -99, 0, 0),
        (48, -1, -99, -99, 0, 0),
        (49, -1, -99, -99, 0, 0),
        (50, -1, -99, -99, 0, 0),
        (51, -1, -99, -99, 0, 0),
        (52, -1, -99, -99, 0, 0),
        (53, -1, -99, -99, 0, 0),
        (54, -1, -99, -99, 0, 0),
        (55, -1, -99, -99, 0, 0),
        (56, -1, -99, -99, 0, 0),
        (57, -1, -99, -99, 0, 0),
        (58, -1, -99, -99, 0, 0),
        (59, -1, -99, -99, 0, 0),
        (60, -1, -99, -99, 0, 0),
        (61, -1, -99, -99, 0, 0),
        (62, -1, -99, -99, 0, 0),
        (63, -1, -99, -99, 0, 0),
        (64, -1, -99, -99, 0, 0),
        (65, -1, -99, -99, 0, 0),
        (66, -1, -99, -99, 0, 0),
        (67, -1, -99, -99, 0, 0),
        (68, -1, -99, -99, 0, 0),
        (69, -1, -99, -99, 0, 0),
        (70, -1, -99, -99, 0, 0),
        (71, -1, -99, -99, 0, 0),
        (72, -1, -99, -99, 0, 0),
        (73, -1, -99, -99, 0, 0),
        (74, -1, -99, -99, 0, 0),
        (75, -1, -99, -99, 0, 0),
        (76, -1, -99, -99, 0, 0),
        (77, -1, -99, -99, 0, 0),
        (78, -1, -99, -99, 0, 0),
        (79, -1, -99, -99, 0, 0),
        (80, -1, -99, -99, 0, 0),
        (81, -1, -99, -99, 0, 0),
        (82, -1, -99, -99, 0, 0),
        (83, -1, -99, -99, 0, 0),
        (84, -1, -99, -99, 0, 0),
        (85, -1, -99, -99, 0, 0),
        (86, -1, -99, -99, 0, 0),
        (87, -1, -99, -99, 0, 0),
        (88, -1, -99, -99, 0, 0),
        (89, -1, -99, -99, 0, 0),
        (90, -1, -99, -99, 0, 0),
        (91, -1, -99, -99, 0, 0),
        (92, -1, -99, -99, 0, 0),
        (93, -1, -99, -99, 0, 0),
        (94, -1, -99, -99, 0, 0),
        (95, -1, -99, -99, 0, 0),
        (96, -1, -99, -99, 0, 0),
        (97, -1, -99, -99, 0, 0),
        (98, -1, -99, -99, 0, 0),
        (99, -1, -99, -99, 0, 0),
        (100, -1, -99, -99, 0, 0),
    ];

    for &(pt, ret, ty, id, sr, ch) in table {
        // Pre-fill with sentinels so untouched fields are observable.
        let mut par = AVCodecParameters::new(77, 1234);
        par.sample_rate = 4321;
        par.ch_layout = ChannelLayout {
            mask: 0x1234,
            nb_channels: 55,
        };
        let got = ff_rtp_get_codec_info(&mut par, pt);
        assert_eq!(got, ret, "pt={pt} ret");
        if ret == 0 {
            assert_eq!(par.codec_type, ty, "pt={pt} codec_type");
            assert_eq!(par.codec_id, id, "pt={pt} codec_id");
            if ch != 0 {
                assert_eq!(par.ch_layout.nb_channels, ch, "pt={pt} channels");
                assert_eq!(par.ch_layout.mask, 0, "pt={pt} UNSPEC mask");
            } else {
                // not touched (sentinel remains)
                assert_eq!(par.ch_layout.nb_channels, 55, "pt={pt} ch untouched");
                assert_eq!(par.ch_layout.mask, 0x1234, "pt={pt} mask untouched");
            }
            if pt != 14 {
                assert_eq!(par.sample_rate, sr, "pt={pt} sample_rate");
            } else {
                // PT 14 has clock_rate -1: sample_rate untouched.
                assert_eq!(par.sample_rate, 4321, "pt={pt} sample_rate untouched");
            }
        } else {
            assert_eq!(par.codec_type, 77, "pt={pt} untouched codec_type");
            assert_eq!(par.codec_id, 1234, "pt={pt} untouched codec_id");
            assert_eq!(par.sample_rate, 4321, "pt={pt} untouched sample_rate");
            assert_eq!(par.ch_layout.nb_channels, 55);
            assert_eq!(par.ch_layout.mask, 0x1234);
        }
    }
}

fn test_par(codec_type: i32, codec_id: i32, sample_rate: i32, channels: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(codec_type, codec_id);
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout {
        mask: 0,
        nb_channels: channels,
    };
    par
}

#[test]
fn rtp_get_payload_type_matches_c() {
    let opts_none: RtpMuxerOptions = RtpMuxerOptions {
        payload_type: None,
        rtpflags_rfc2190: false,
    };
    let opts_rfc = RtpMuxerOptions {
        payload_type: None,
        rtpflags_rfc2190: true,
    };
    let opts_100 = RtpMuxerOptions {
        payload_type: Some(100),
        rtpflags_rfc2190: false,
    };
    let opts_0 = RtpMuxerOptions {
        payload_type: Some(0),
        rtpflags_rfc2190: false,
    };
    let opts_neg = RtpMuxerOptions {
        payload_type: Some(-5),
        rtpflags_rfc2190: false,
    };
    let opts_big = RtpMuxerOptions {
        payload_type: Some(4_294_967_297),
        rtpflags_rfc2190: false,
    };

    // Exact C harness output for each case.
    let cases: &[(&str, Option<&RtpMuxerOptions>, AVCodecParameters, i32, i32)] = &[
        ("pcmu", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 1), -1, 0),
        ("pcmu_bad_ch", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 2), -1, 97),
        ("pcmu_bad_sr", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 16000, 1), -1, 97),
        ("pcmu_idx5", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 1), 5, 0),
        ("pcmu_bad_ch_idx5", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 2), 5, 101),
        ("pcmu_bad_ch_idx-1", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 2), -1, 97),
        ("mp2", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP2, 44100, 2), -1, 14),
        ("mp3", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_MP3, 44100, 2), -1, 14),
        ("mpv", None, test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG1VIDEO, 0, 0), -1, 32),
        ("h263_no_fmt", None, test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263, 0, 0), -1, 96),
        ("h263_fmt_no_rfc2190", Some(&opts_none), test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263, 0, 0), -1, 96),
        ("h263_fmt_rfc2190", Some(&opts_rfc), test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263, 0, 0), -1, 34),
        ("g722_16k_mono", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G722, 16000, 1), -1, 9),
        ("g722_16k_stereo", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G722, 16000, 2), -1, 97),
        ("g722_8k_mono", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_ADPCM_G722, 8000, 1), -1, 9),
        ("none_audio_neg_idx", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), -1, 97),
        // Trap: codec_id AV_CODEC_ID_NONE (0) matches PT 3 "GSM" for video/data
        // because the rate/channel filter only applies to audio.
        ("none_video_neg_idx", None, test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE, 0, 0), -1, 3),
        ("none_data_idx7", None, test_par(AVMEDIA_TYPE_DATA, AV_CODEC_ID_NONE, 0, 0), -1, 3),
        ("override_pt100", Some(&opts_100), test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), -1, 100),
        ("override_pt0", Some(&opts_0), test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_MULAW, 8000, 1), -1, 0),
        ("override_pt_neg", Some(&opts_neg), test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), -1, 97),
        ("override_pt_big", Some(&opts_big), test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), -1, 1),
        ("override_no_fmt", None, test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), -1, 97),
    ];

    for (name, fmt, par, idx, expected) in cases {
        let got = ff_rtp_get_payload_type(*fmt, par, *idx);
        assert_eq!(got, *expected, "case {name}");
    }

    // Explicit positive idx is used unchanged.
    assert_eq!(
        ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_NONE, 0, 0), 7),
        103
    );
    assert_eq!(
        ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_NONE, 0, 0), 3),
        3
    );

    // More static table entries.
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_ALAW, 8000, 1), -1), 8);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE, 44100, 2), -1), 10);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_S16BE, 44100, 1), -1), 11);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_QCELP, 8000, 1), -1), 12);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_G728, 8000, 1), -1), 15);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_G723_1, 8000, 1), -1), 4);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H261, 0, 0), -1), 31);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MJPEG, 0, 0), -1), 26);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_DATA, AV_CODEC_ID_MPEG2TS, 0, 0), -1), 33);
    assert_eq!(ff_rtp_get_payload_type(None, &test_par(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO, 0, 0), -1), 32);
}

#[test]
fn rtp_sdp_demuxer_cli_oracle() {
    let Some(ffprobe) = system_tool("ffprobe") else {
        return;
    };
    let dir = temp_dir("sdp");
    let sdp_path = dir.join("test.sdp");
    // The SDP demuxer (`libavformat/rtsp.c`) calls the ported
    // `ff_rtp_codec_id()` for each `a=rtpmap:` line of payload types < 96 and
    // logs the resolved codec name at debug level. Port 0 avoids binding
    // sockets.
    let sdp = concat!(
        "v=0\r\n",
        "o=- 0 0 IN IP4 127.0.0.1\r\n",
        "s=No Name\r\n",
        "c=IN IP4 127.0.0.1\r\n",
        "t=0 0\r\n",
        "m=audio 0 RTP/AVP 0\r\n",
        "a=rtpmap:0 PCMU/8000\r\n",
        "m=audio 0 RTP/AVP 14\r\n",
        "a=rtpmap:14 MPA/90000\r\n",
        "m=video 0 RTP/AVP 32\r\n",
        "a=rtpmap:32 MPV/90000\r\n",
        "m=video 0 RTP/AVP 31\r\n",
        "a=rtpmap:31 h261/90000\r\n",
    );
    std::fs::write(&sdp_path, sdp).unwrap();

    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "debug",
            "-protocol_whitelist",
            "file,udp,rtp",
            "-listen_timeout",
            "1",
            "-i",
        ])
        .arg(&sdp_path)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let all = format!("{stderr}\n{stdout}");

    assert!(
        out.status.success(),
        "ffprobe failed: status={:?}\n{all}",
        out.status
    );
    // ff_rtp_codec_id("PCMU", AUDIO) -> PCM_MULAW
    assert!(all.contains("audio codec set to: pcm_mulaw"), "{all}");
    // ff_rtp_codec_id("MPA", AUDIO) -> MP2 (first duplicate entry)
    assert!(all.contains("audio codec set to: mp2"), "{all}");
    // ff_rtp_codec_id("MPV", VIDEO) -> MPEG1VIDEO (first duplicate entry)
    assert!(all.contains("video codec set to: mpeg1video"), "{all}");
    // case-insensitive "h261" -> H261
    assert!(all.contains("video codec set to: h261"), "{all}");
    // final stream summary
    assert!(all.contains("Audio: pcm_mulaw, 8000 Hz, mono"), "{all}");
    assert!(all.contains("Audio: mp2, 90000 Hz, mono"), "{all}");
    assert!(all.contains("Video: mpeg1video"), "{all}");
    assert!(all.contains("Video: h261"), "{all}");
}

// ===========================================================================
// srtp.c
// ===========================================================================

const AES128_80_KEY: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn";
const AES128_32_KEY: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn";
const TEST_KEY: &str = "abcdefghijklmnopqrstuvwxyz1234567890ABCD";

const RTP_AES128_80: &[u8] = &[
    0x80, 0xe0, 0x12, 0x34, 0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78,
    0x62, 0x69, 0x76, 0xca, 0xc5,
    0xa1, 0xac, 0x1b, 0xb4, 0xa0, 0x1c, 0xd5, 0x49, 0x28, 0x99,
];

const RTCP_AES128_80: &[u8] = &[
    0x81, 0xc9, 0x00, 0x07, 0x12, 0x34, 0x56, 0x78,
    0x8a, 0xac, 0xdc, 0xa5, 0x4c, 0xf6, 0x78, 0xa6, 0x62, 0x8f, 0x24, 0xda,
    0x6c, 0x09, 0x3f, 0xa9, 0x28, 0x7a, 0xb5, 0x7f, 0x1f, 0x0f, 0xc9, 0x35,
    0x80, 0x00, 0x00, 0x03,
    0xe9, 0x3b, 0xc0, 0x5c, 0x0c, 0x06, 0x9f, 0xab, 0xc0, 0xde,
];

const RTP_AES128_32: &[u8] = &[
    0x80, 0xe0, 0x12, 0x34, 0x12, 0x34, 0x56, 0x78, 0x12, 0x34, 0x56, 0x78,
    0x62, 0x69, 0x76, 0xca, 0xc5,
    0xa1, 0xac, 0x1b, 0xb4,
];

const RTCP_AES128_32: &[u8] = &[
    0x81, 0xc9, 0x00, 0x07, 0x12, 0x34, 0x56, 0x78,
    0x35, 0xe9, 0xb5, 0xff, 0x0d, 0xd1, 0xde, 0x70, 0x74, 0x10, 0xaa, 0x1b,
    0xb2, 0x8d, 0xf0, 0x20, 0x02, 0x99, 0x6b, 0x1b, 0x0b, 0xd0, 0x47, 0x34,
    0x80, 0x00, 0x00, 0x04,
    0x5b, 0xd2, 0xa9, 0x9d,
];

const RTCP_AES128_80_32: &[u8] = &[
    0x81, 0xc9, 0x00, 0x07, 0x12, 0x34, 0x56, 0x78,
    0xd6, 0xae, 0xc1, 0x58, 0x63, 0x70, 0xc9, 0x88, 0x66, 0x26, 0x1c, 0x53,
    0xff, 0x5d, 0x5d, 0x2b, 0x0f, 0x8c, 0x72, 0x3e, 0xc9, 0x1d, 0x43, 0xf9,
    0x80, 0x00, 0x00, 0x05,
    0x09, 0x16, 0xb4, 0x27, 0x9a, 0xe9, 0x92, 0x26, 0x4e, 0x10,
];

const RTP_DECRYPTED: &str = "80e0123412345678123456780102030405";
const RTCP_DECRYPTED: &str = "81c90007123456788765432100000000000012340000069ec73069ba000001fd";
const RTP_PLAIN: &str = "80e0123412345678123456780102030405";
const RTCP_PLAIN: &str = "81c90007123456788765432100000000000012340000069ec73069ba000001fd";

#[test]
fn srtp_upstream_vectors_and_derived_keys() {
    // Derived keys from the RFC 3711 KDF with the upstream vector key
    // (computed with the Python/OpenSSL AES reference).
    let mut ctx = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut ctx, "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY), 0);
    assert_eq!(hex_str(&ctx.master_key), "00108310518720928b30d38f41149351");
    assert_eq!(hex_str(&ctx.master_salt), "559761969b71d79f8218a39259a7");
    assert_eq!(hex_str(&ctx.rtp_key), "eddfa4fa582c2f04bacf6bb1a0e64fe7");
    assert_eq!(hex_str(&ctx.rtp_salt), "b3bd1c1ef787e70bcb9bd0ebfa21");
    assert_eq!(hex_str(&ctx.rtp_auth), "de1f84b6d0899f2719ba7d59d27d2682982555e9");
    assert_eq!(hex_str(&ctx.rtcp_key), "d4e04e5ed3820a895a55d0ac9d24fe4b");
    assert_eq!(hex_str(&ctx.rtcp_salt), "10a1058d7b924704161eb9d994e7");
    assert_eq!(hex_str(&ctx.rtcp_auth), "0bd468671a1d6c9c096ca85e942df7f071abb9ad");
    assert_eq!(ctx.rtp_hmac_size, 10);
    assert_eq!(ctx.rtcp_hmac_size, 10);

    // Exact vectors from libavformat/tests/srtp.c.
    let vectors: &[(&str, &str, &str, &[u8], usize)] = &[
        ("rtp80", "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY, RTP_AES128_80, 17),
        ("rtcp80", "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY, RTCP_AES128_80, 32),
        ("rtp32", "AES_CM_128_HMAC_SHA1_32", AES128_32_KEY, RTP_AES128_32, 17),
        ("rtcp32", "AES_CM_128_HMAC_SHA1_32", AES128_32_KEY, RTCP_AES128_32, 32),
        ("rtp80_32", "SRTP_AES128_CM_HMAC_SHA1_32", AES128_32_KEY, RTP_AES128_32, 17),
        ("rtcp80_32", "SRTP_AES128_CM_HMAC_SHA1_32", AES128_32_KEY, RTCP_AES128_80_32, 32),
    ];
    for &(name, suite, key, input, expected_len) in vectors {
        let mut ctx = SRTPContext::default();
        assert_eq!(ff_srtp_set_crypto(&mut ctx, suite, key), 0, "{name}");
        let mut buf = input.to_vec();
        let mut lenptr = buf.len() as i32;
        assert_eq!(ff_srtp_decrypt(&mut ctx, &mut buf, &mut lenptr), 0, "{name}");
        assert_eq!(lenptr as usize, expected_len, "{name} lenptr");
        let expected = if name.starts_with("rtcp") {
            RTCP_DECRYPTED
        } else {
            RTP_DECRYPTED
        };
        assert_eq!(hex_str(&buf[..expected_len]), expected, "{name} data");
    }

    // Explicit per-vector expectations (RTCP is detected by buf[1] = 0xc9).
    let mut ctx = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut ctx, "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY), 0);
    let mut buf = RTP_AES128_80.to_vec();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut ctx, &mut buf, &mut lenptr), 0);
    assert_eq!(lenptr, 17);
    assert_eq!(hex_str(&buf[..17]), RTP_DECRYPTED);

    let mut buf = RTCP_AES128_80.to_vec();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut ctx, &mut buf, &mut lenptr), 0);
    assert_eq!(lenptr, 32);
    assert_eq!(hex_str(&buf[..32]), RTCP_DECRYPTED);

    // Alias suite names produce identical crypto.
    let mut a = SRTPContext::default();
    let mut b = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut a, "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY), 0);
    assert_eq!(ff_srtp_set_crypto(&mut b, "SRTP_AES128_CM_HMAC_SHA1_80", AES128_80_KEY), 0);
    assert_eq!(a.rtp_key, b.rtp_key);
    assert_eq!(a.rtcp_auth, b.rtcp_auth);
    assert_eq!(a.rtp_hmac_size, b.rtp_hmac_size);

    // Asymmetric suite alias.
    let mut c = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut c, "SRTP_AES128_CM_HMAC_SHA1_32", AES128_32_KEY), 0);
    assert_eq!(c.rtp_hmac_size, 4);
    assert_eq!(c.rtcp_hmac_size, 10);
}

#[test]
fn srtp_encrypt_matches_reference() {
    let rtp_plain = hex_bytes(RTP_PLAIN);
    let rtcp_plain = hex_bytes(RTCP_PLAIN);

    let cases: &[(&str, &str, &str, usize)] = &[
        (
            "AES_CM_128_HMAC_SHA1_80",
            "80e012341234567812345678dfe609ed88577dc907890c0bbf5419",
            "81c900071234567883e379a27477d5592c138b53d70f8a63e124882e20463a468000000048751259006073efdc44",
            27,
        ),
        (
            "AES_CM_128_HMAC_SHA1_32",
            "80e012341234567812345678dfe609ed88577dc907",
            "81c900071234567883e379a27477d5592c138b53d70f8a63e124882e20463a468000000048751259",
            21,
        ),
        (
            "SRTP_AES128_CM_HMAC_SHA1_32",
            "80e012341234567812345678dfe609ed88577dc907",
            "81c900071234567883e379a27477d5592c138b53d70f8a63e124882e20463a468000000048751259006073efdc44",
            21,
        ),
    ];

    for &(suite, expected_rtp, expected_rtcp, expected_rtp_len) in cases {
        // RTP
        let mut enc = SRTPContext::default();
        assert_eq!(ff_srtp_set_crypto(&mut enc, suite, TEST_KEY), 0);
        let mut out = vec![0u8; 128];
        let ret = ff_srtp_encrypt(&mut enc, &rtp_plain, rtp_plain.len() as i32, &mut out, 128);
        assert_eq!(ret as usize, expected_rtp_len, "{suite} rtp len");
        assert_eq!(hex_str(&out[..ret as usize]), expected_rtp, "{suite} rtp");
        // Round-trip through decrypt.
        let mut dec = SRTPContext::default();
        assert_eq!(ff_srtp_set_crypto(&mut dec, suite, TEST_KEY), 0);
        let mut buf = out[..ret as usize].to_vec();
        let mut lenptr = buf.len() as i32;
        assert_eq!(ff_srtp_decrypt(&mut dec, &mut buf, &mut lenptr), 0);
        assert_eq!(lenptr as usize, rtp_plain.len());
        assert_eq!(&buf[..rtp_plain.len()], &rtp_plain[..]);

        // RTCP
        let mut enc = SRTPContext::default();
        assert_eq!(ff_srtp_set_crypto(&mut enc, suite, TEST_KEY), 0);
        let mut out = vec![0u8; 128];
        let ret = ff_srtp_encrypt(&mut enc, &rtcp_plain, rtcp_plain.len() as i32, &mut out, 128);
        assert_eq!(ret as usize, expected_rtcp.len() / 2, "{suite} rtcp len");
        assert_eq!(hex_str(&out[..ret as usize]), expected_rtcp, "{suite} rtcp");
        let mut dec = SRTPContext::default();
        assert_eq!(ff_srtp_set_crypto(&mut dec, suite, TEST_KEY), 0);
        let mut buf = out[..ret as usize].to_vec();
        let mut lenptr = buf.len() as i32;
        assert_eq!(ff_srtp_decrypt(&mut dec, &mut buf, &mut lenptr), 0);
        assert_eq!(lenptr as usize, rtcp_plain.len());
        assert_eq!(&buf[..rtcp_plain.len()], &rtcp_plain[..]);
    }
}

#[test]
fn srtp_roc_rollover_and_late_packet() {
    let mut enc = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut enc, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);

    // sequence numbers are bytes 2..4 (big-endian)
    let p1 = hex_bytes("80e0ffff0000123411112222aabbccdd");
    let p2 = hex_bytes("80e000000000123411112222aabbccdd");
    let p3 = hex_bytes("80e000010000123411112222aabbccdd");

    let mut out = vec![0u8; 128];
    let n1 = ff_srtp_encrypt(&mut enc, &p1, p1.len() as i32, &mut out, 128);
    assert!(n1 > 0);
    let e1 = out[..n1 as usize].to_vec();
    let n2 = ff_srtp_encrypt(&mut enc, &p2, p2.len() as i32, &mut out, 128);
    assert!(n2 > 0);
    let e2 = out[..n2 as usize].to_vec();
    let n3 = ff_srtp_encrypt(&mut enc, &p3, p3.len() as i32, &mut out, 128);
    assert!(n3 > 0);
    let e3 = out[..n3 as usize].to_vec();

    // After seq 0xffff -> 0x0000 the ROC increments; 0x0001 < 0x0000 is false.
    assert_eq!(enc.roc, 1);
    assert_eq!(enc.seq_largest, 1);

    let mut dec = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut dec, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    for (enc_pkt, plain) in [(&e1, &p1), (&e2, &p2), (&e3, &p3)] {
        let mut buf = enc_pkt.clone();
        let mut lenptr = buf.len() as i32;
        assert_eq!(ff_srtp_decrypt(&mut dec, &mut buf, &mut lenptr), 0);
        assert_eq!(lenptr as usize, plain.len());
        assert_eq!(&buf[..plain.len()], &plain[..]);
    }
    assert_eq!(dec.seq_initialized, 1);
    assert_eq!(dec.seq_largest, 1);
    assert_eq!(dec.roc, 1);

    // Late packet from the previous ROC: seq 40000 encrypted with a fresh ctx
    // (roc 0). The decrypt context has seq_largest=100 (<32768), roc=1, so
    // v = roc - 1 = 0. The C code authenticates using `roc` (not `v`), so the
    // fresh-ctx packet (HMAC over roc 0) fails authentication and state stays.
    let mut enc_old = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut enc_old, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    let pold = hex_bytes("80e09c400000123411112222aabbccdd");
    let mut out = vec![0u8; 128];
    let nold = ff_srtp_encrypt(&mut enc_old, &pold, pold.len() as i32, &mut out, 128);
    assert!(nold > 0);
    let eold = out[..nold as usize].to_vec();

    let mut dec_old = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut dec_old, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    dec_old.seq_initialized = 1;
    dec_old.seq_largest = 100;
    dec_old.roc = 1;
    let mut buf = eold.clone();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut dec_old, &mut buf, &mut lenptr), AVERROR_INVALIDDATA);
    assert_eq!(dec_old.seq_largest, 100);
    assert_eq!(dec_old.roc, 1);

    // A packet forged with AES IV index 40000 (v = roc - 1 = 0) but HMAC over
    // the current roc (1) does pass and decrypts; the v = roc - 1 branch leaves
    // seq_largest and roc unchanged.
    let mut forged = pold.clone();
    let ssrc = u32::from_be_bytes([forged[8], forged[9], forged[10], forged[11]]);
    let index: u64 = 40_000;
    let mut iv = [0u8; 16];
    iv[4..8].copy_from_slice(&ssrc.to_be_bytes());
    let indexbuf = index.to_be_bytes();
    for i in 0..8 {
        iv[6 + i] ^= indexbuf[i];
    }
    for i in 0..14 {
        iv[i] ^= dec_old.rtp_salt[i];
    }
    let mut aes = av_aes_alloc();
    assert_eq!(av_aes_init(&mut aes, &dec_old.rtp_key, 128, 0), 0);
    let payload = forged.len() - 12;
    let mut keystream = vec![0u8; 16];
    iv[14..16].copy_from_slice(&0u16.to_be_bytes());
    av_aes_crypt(&mut aes, &mut keystream, &iv, 1, None, false);
    for i in 0..payload {
        forged[12 + i] ^= keystream[i];
    }
    let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA1).unwrap();
    let mut msg = forged.clone();
    msg.extend_from_slice(&dec_old.roc.to_be_bytes());
    let mut mac = [0u8; 20];
    assert_eq!(av_hmac_calc(&mut h, &msg, &dec_old.rtp_auth, &mut mac), 20);
    let mut forged_pkt = forged.clone();
    forged_pkt.extend_from_slice(&mac[..10]);

    let mut buf = forged_pkt.clone();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut dec_old, &mut buf, &mut lenptr), 0);
    assert_eq!(lenptr as usize, pold.len());
    assert_eq!(&buf[..pold.len()], &pold[..]);
    assert_eq!(dec_old.seq_largest, 100);
    assert_eq!(dec_old.roc, 1);
}

#[test]
fn srtp_csrc_extension_and_rtcp_unencrypted() {
    let mut enc = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut enc, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    // V=2, X=1, CC=2; header + 2 CSRC + ext header (profile 0xbeef, 2 words) + payload.
    let plain = hex_bytes(
        "9200e01200110022000033334444555566778899beef0002deadbeefcafebabea1b2c3d4e5f60718",
    );
    let mut out = vec![0u8; 128];
    let n = ff_srtp_encrypt(&mut enc, &plain, plain.len() as i32, &mut out, 128);
    assert!(n > 0);
    let mut dec = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut dec, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    let mut buf = out[..n as usize].to_vec();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut dec, &mut buf, &mut lenptr), 0);
    assert_eq!(lenptr as usize, plain.len());
    assert_eq!(&buf[..plain.len()], &plain[..]);

    // RTCP with the encryption flag clear: returns 0, does not decrypt, and
    // sets *lenptr = len - hmac_size - 4 (includes the 8-byte RTCP header).
    let pkt = hex_bytes(
        "81c900071234567800112233445566778899aabbccddeeff001122334455667700000007f9fbc44bcc5c3c029ec4",
    );
    let mut dec = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut dec, "AES_CM_128_HMAC_SHA1_80", TEST_KEY), 0);
    let mut buf = pkt.clone();
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut dec, &mut buf, &mut lenptr), 0);
    assert_eq!(lenptr, 32);
    assert_eq!(&buf[..], &pkt[..]);
}

#[test]
fn srtp_free_and_set_crypto_traps() {
    let mut s = SRTPContext::default();
    assert_eq!(s.rtp_hmac_size, 0);
    assert_eq!(s.rtcp_hmac_size, 0);
    assert!(s.aes.is_none());
    assert!(s.hmac.is_none());

    // no crypto set: guarded NULL deref returns EINVAL
    let mut buf = hex_bytes("80e0123412345678123456780102030405");
    let mut lenptr = 17;
    assert_eq!(ff_srtp_decrypt(&mut s, &mut buf, &mut lenptr), -22);
    let mut out = vec![0u8; 64];
    assert_eq!(ff_srtp_encrypt(&mut s, &buf, 17, &mut out, 64), -22);

    // unknown suite on fresh context: sizes remain 0
    assert_eq!(ff_srtp_set_crypto(&mut s, "BOGUS", AES128_80_KEY), -22);
    assert_eq!(s.rtp_hmac_size, 0);
    assert_eq!(s.rtcp_hmac_size, 0);

    // valid suite
    assert_eq!(ff_srtp_set_crypto(&mut s, "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY), 0);
    assert_eq!(s.rtp_hmac_size, 10);
    assert_eq!(s.rtcp_hmac_size, 10);
    assert!(s.aes.is_some());
    assert!(s.hmac.is_some());
    let saved_master = s.master_key;
    let saved_rtp_key = s.rtp_key;

    // ff_srtp_free only clears aes/hmac (sizes/keys/state survive)
    ff_srtp_free(&mut s);
    assert!(s.aes.is_none());
    assert!(s.hmac.is_none());
    assert_eq!(s.rtp_hmac_size, 10);
    assert_eq!(s.rtcp_hmac_size, 10);
    assert_eq!(s.master_key, saved_master);
    assert_eq!(s.rtp_key, saved_rtp_key);

    // Reconfigure with a different suite
    assert_eq!(ff_srtp_set_crypto(&mut s, "AES_CM_128_HMAC_SHA1_32", AES128_32_KEY), 0);
    assert_eq!(s.rtp_hmac_size, 4);
    assert_eq!(s.rtcp_hmac_size, 4);
    let key_after = s.master_key;
    let rtp_key_after = s.rtp_key;

    // Unsupported suite frees aes/hmac but leaves sizes/keys untouched
    assert_eq!(ff_srtp_set_crypto(&mut s, "NOPE", AES128_32_KEY), -22);
    assert!(s.aes.is_none());
    assert!(s.hmac.is_none());
    assert_eq!(s.rtp_hmac_size, 4);
    assert_eq!(s.rtcp_hmac_size, 4);
    assert_eq!(s.master_key, key_after);
    assert_eq!(s.rtp_key, rtp_key_after);

    // Valid suite name but invalid base64 params: sizes updated first, keys
    // remain from the previous configuration, aes/hmac stay NULL.
    assert_eq!(ff_srtp_set_crypto(&mut s, "SRTP_AES128_CM_HMAC_SHA1_32", "!!!"), -22);
    assert!(s.aes.is_none());
    assert!(s.hmac.is_none());
    assert_eq!(s.rtp_hmac_size, 4);
    assert_eq!(s.rtcp_hmac_size, 10);
    assert_eq!(s.master_key, key_after);
    assert_eq!(s.rtp_key, rtp_key_after);

    // Valid base64 but wrong decoded length (27 bytes instead of 30)
    let short_params = "A".repeat(36);
    assert_eq!(
        ff_srtp_set_crypto(&mut s, "AES_CM_128_HMAC_SHA1_32", &short_params),
        -22
    );
    assert!(s.aes.is_none());
    assert!(s.hmac.is_none());
}

#[test]
fn srtp_error_paths_and_lenptr_quirks() {
    let mut s = SRTPContext::default();
    assert_eq!(ff_srtp_set_crypto(&mut s, "AES_CM_128_HMAC_SHA1_80", AES128_80_KEY), 0);

    // len < 2
    let mut buf = [0x80u8];
    let mut lenptr = 1;
    assert_eq!(ff_srtp_decrypt(&mut s, &mut buf, &mut lenptr), AVERROR_INVALIDDATA);
    assert_eq!(lenptr, 1);

    // len < hmac_size
    let mut buf = [0x80u8, 0xe0, 0, 0, 0];
    let mut lenptr = 5;
    assert_eq!(ff_srtp_decrypt(&mut s, &mut buf, &mut lenptr), AVERROR_INVALIDDATA);
    assert_eq!(lenptr, 5);

    // HMAC mismatch: state is not updated
    let mut buf = RTP_AES128_80.to_vec();
    *buf.last_mut().unwrap() ^= 0xff;
    let mut lenptr = buf.len() as i32;
    assert_eq!(ff_srtp_decrypt(&mut s, &mut buf, &mut lenptr), AVERROR_INVALIDDATA);
    assert_eq!(s.seq_initialized, 0);
    assert_eq!(s.seq_largest, 0);
    assert_eq!(s.roc, 0);

    // Valid HMAC, but packet too short after stripping HMAC: *lenptr is
    // updated to len-hmac_size BEFORE the `len < 12` check.
    let key = s.rtp_auth;
    let prefix = [0x80u8, 0xe0];
    // The first RTP packet has roc = 0; include roc in the HMAC:
    // decrypt() authenticates buf[..len-hmac_size] followed by roc (4 bytes).
    let mut msg = prefix.to_vec();
    msg.extend_from_slice(&[0u8; 4]);
    let mut hmac = [0u8; 20];
    let mut h = av_hmac_alloc(AVHMACType::AV_HMAC_SHA1).unwrap();
    assert_eq!(av_hmac_calc(&mut h, &msg, &key, &mut hmac), 20);
    let mut pkt = prefix.to_vec();
    pkt.extend_from_slice(&hmac[..10]);
    let mut lenptr = pkt.len() as i32; // 12
    let mut buf = pkt;
    assert_eq!(ff_srtp_decrypt(&mut s, &mut buf, &mut lenptr), AVERROR_INVALIDDATA);
    assert_eq!(lenptr, 2);

    // encrypt: len < 8
    let short = [0u8; 7];
    let mut out = [0u8; 64];
    assert_eq!(ff_srtp_encrypt(&mut s, &short, 7, &mut out, 64), AVERROR_INVALIDDATA);

    // encrypt: output buffer too small returns 0 (not an error) and does not write
    let plain = hex_bytes(RTP_PLAIN);
    let mut out = [0xaau8; 17];
    assert_eq!(ff_srtp_encrypt(&mut s, &plain, plain.len() as i32, &mut out, 17), 0);
    assert!(out.iter().all(|&b| b == 0xaa));

    // encrypt: RTP len 8..11 copies the input first, then fails
    let tiny = hex_bytes("80e0000000000000");
    let mut out = [0u8; 64];
    assert_eq!(
        ff_srtp_encrypt(&mut s, &tiny, tiny.len() as i32, &mut out, 64),
        AVERROR_INVALIDDATA
    );
    assert_eq!(&out[..8], &tiny[..]);
}

// ===========================================================================
// dvdclut.c
// ===========================================================================

#[test]
fn dvdclut_constants() {
    assert_eq!(FF_DVDCLUT_EXTRADATA_SIZE, 137);
    assert_eq!(FF_DVDCLUT_CLUT_LEN, 16);
    assert_eq!(FF_DVDCLUT_CLUT_SIZE, 64);
}

#[test]
fn dvdclut_yuv_to_rgb_matches_c() {
    // Expected values from a GCC-compiled harness with the exact
    // YUV_TO_RGB1_CCIR / FIX / SCALEBITS / av_clip_uint8 expressions.
    let cases: &[(u32, u32)] = &[
        (0x12345678, 0x004e19),
        (0xdeadbeef, 0xff58ff),
        (0x7f7f7f7f, 0x7f817e),
        (0x80808080, 0x818181),
        (0xff000000, 0x008700),
        (0x00ff00ff, 0x49ffff),
        (0x0000ff00, 0xb70000),
        (0x10ffffff, 0xff7cff),
        (0x00eb8010, 0xfeff1c),
        (0x00eb1080, 0x4bfffe),
        (0x0010eb80, 0xaa0000),
        (0x00108080, 0x000000),
        (0x00000000, 0x008700),
        (0x00101010, 0x008600),
        (0x00808080, 0x818181),
        (0x00ffffff, 0xff7cff),
    ];
    let mut clut: Vec<u32> = cases.iter().map(|&(inp, _)| inp).collect();
    assert_eq!(ff_dvdclut_yuv_to_rgb(&mut clut), 0);
    for (i, &(inp, expected)) in cases.iter().enumerate() {
        assert_eq!(clut[i], expected, "input=0x{inp:08x}");
    }

    // Wrong CLUT sizes return AVERROR(EINVAL) and do not change the buffer.
    for len in [0usize, 15, 17] {
        let mut c = vec![0x112233u32; len];
        assert_eq!(ff_dvdclut_yuv_to_rgb(&mut c), -22, "len={len}");
        assert!(c.iter().all(|&v| v == 0x112233), "len={len}");
    }
}

#[test]
fn dvdclut_palette_extradata_matches_c() {
    // clut[i] = i * 0x111111 -> "palette: 000000, 111111, ... ffffff\n"
    let clut: Vec<u32> = (0..16u32).map(|i| (i * 0x111111) & 0xffffff).collect();
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 123);
    par.sample_rate = 777;
    par.extradata = b"OLD".to_vec();
    assert_eq!(ff_dvdclut_palette_extradata_cat(&clut, &mut par), 0);
    let expected = "palette: 000000, 111111, 222222, 333333, 444444, 555555, 666666, \
                    777777, 888888, 999999, aaaaaa, bbbbbb, cccccc, dddddd, eeeeee, ffffff\n";
    assert_eq!(par.extradata, expected.as_bytes());
    assert_eq!(par.extradata.len(), 136);
    assert_eq!(par.extradata.last(), Some(&b'\n'));
    // Other fields untouched.
    assert_eq!(par.sample_rate, 777);
    assert_eq!(par.codec_id, 123);

    // Zero padding and lowercase hex.
    let clut = [0x00000au32; 16];
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 456);
    assert_eq!(ff_dvdclut_palette_extradata_cat(&clut, &mut par), 0);
    assert_eq!(
        std::str::from_utf8(&par.extradata).unwrap(),
        "palette: 00000a, 00000a, 00000a, 00000a, 00000a, 00000a, 00000a, 00000a, 00000a, \
         00000a, 00000a, 00000a, 00000a, 00000a, 00000a, 00000a\n"
    );

    // Wrong CLUT sizes: EINVAL, extradata untouched.
    for len in [0usize, 15, 17] {
        let clut = vec![0u32; len];
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 456);
        par.extradata = b"KEEP".to_vec();
        assert_eq!(ff_dvdclut_palette_extradata_cat(&clut, &mut par), -22, "len={len}");
        assert_eq!(par.extradata, b"KEEP");
    }

    // A value with more than 6 hex digits overflows the 137-byte bprint
    // (size_max == FF_DVDCLUT_EXTRADATA_SIZE) -> AVERROR(ENOMEM) = -12 and
    // extradata untouched.
    for big in [0x0123_4567u32, 0x1234_5678u32] {
        let mut clut = [0u32; 16];
        clut[15] = big;
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, 456);
        par.extradata = b"KEEP".to_vec();
        assert_eq!(
            ff_dvdclut_palette_extradata_cat(&clut, &mut par),
            averror(12),
            "big=0x{big:08x}"
        );
        assert_eq!(par.extradata, b"KEEP");
    }
}

