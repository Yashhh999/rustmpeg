//! Oracle tests for the RV10 encoder layer —
//! [`rustmpeg_codecs_video::rv10enc`], the port of FFmpeg release/9.1
//! `libavcodec/rv10enc.c`.
//!
//! # Oracles
//!
//! * **Primary: embedded ffmpeg 9.1 fixtures** (`oracle_video_rv10enc/*.hex`).
//!   Each fixture is the raw RV10 elementary-stream packet produced by the
//!   Gyan 9.1-full build:
//!
//!   ```text
//!   ffmpeg -f lavfi -i testsrc=size=WxH:rate=25 -frames:v N \
//!     -c:v rv10 -q:v Q -g G -bf 0 -threads 1 -flags +bitexact \
//!     -f avi out.avi
//!   ffprobe -v error -select_streams v:0 -show_packets -show_data -of json out.avi
//!   ```
//!
//!   The AVI muxer stores the raw packet payload, so each fixture begins
//!   with the 35-bit RV10 picture header written by
//!   `rv10_encode_picture_header`.  The tests compare the first 35 bits
//!   bit-for-bit.  (The `.rm` container prefixes a 9-byte RealMedia
//!   packet header; AVI does not.)
//! * **Live ffmpeg 9.1** (`live_ffmpeg_oracle`): re-runs the same encode
//!   when a system ffmpeg is on `PATH` (skipping any binary whose
//!   `-version` mentions `rustmpeg`, honouring `ORACLE_FFMPEG`).
//! * **`ffmpeg -h encoder=rv10`** (`descriptor_matches_ffmpeg_help`):
//!   cross-checks the `FFCodec` descriptor data (name, long name, pixel
//!   formats, capabilities) against the real encoder's help text.
//!
//! # Documented limits
//!
//! * Only the **35-bit picture header** is compared.  The H.263
//!   macroblock writer (`ituh263enc.c` `h263_encode_mb`) is ported in
//!   `ituh263enc.rs` but not wired into `crate::mpegvideo_enc`'s
//!   generic core (see the module docs), so this layer cannot produce the
//!   MB payload and the full `ff_mpv_encode_picture` path is not
//!   exercised.  The full packets are embedded for future full-packet
//!   comparison once the wiring lands.
//! * `ffmpeg -q:v 1` is clamped to the default `qmin == 2`, so the
//!   `p_q1_16x16` fixture actually carries qscale 2 (asserted against
//!   the fixture bytes below).
//! * The fixtures were generated with `-flags +bitexact -threads 1`; the
//!   header bits do not depend on either flag, but the embedded MB
//!   payload does.

use rustmpeg_codecs_video::mpegvideo_enc::{Avctx, MPVMainEncContext, Pb, AVERROR_EINVAL};
use rustmpeg_codecs_video::rv10enc::{
    rv10_encode_init, rv10_encode_picture_header, RV10_ENCODER_CAPS,
    RV10_ENCODER_CAPS_INTERNAL, RV10_ENCODER_CODEC_ID, RV10_ENCODER_COLOR_RANGE,
    RV10_ENCODER_LONG_NAME, RV10_ENCODER_NAME, RV10_ENCODER_PIX_FMT_YUV420P,
    RV10_ENCODER_TYPE,
};
use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_RV10};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::AVRational;
use std::path::PathBuf;
use std::process::Command;

/// `AV_PICTURE_TYPE_I` / `AV_PICTURE_TYPE_P` (libavcodec/defs.h).
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;

/// `AVERROR(ENOSYS)` = -38.
const AVERROR_ENOSYS: i32 = -38;

fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| c.is_ascii_hexdigit()).collect();
    b.chunks(2)
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap() as u8;
            let lo = (c[1] as char).to_digit(16).unwrap() as u8;
            (hi << 4) | lo
        })
        .collect()
}

/// Compare `nbits` bits of `ours` (MSB-first) against `ff`.
fn assert_bits_eq(ours: &[u8], ff: &[u8], nbits: usize, what: &str) {
    assert!(
        ours.len() * 8 >= nbits && ff.len() * 8 >= nbits,
        "{what}: buffer too short for {nbits} bits"
    );
    for i in 0..nbits {
        let ob = (ours[i / 8] >> (7 - i % 8)) & 1;
        let fb = (ff[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(ob, fb, "{what}: bit {i} differs");
    }
}

/// One fixture configuration.
struct Case {
    name: &'static str,
    fixture: &'static str,
    width: i32,
    height: i32,
    /// Quantizer actually written by ffmpeg (note: `-q:v 1` clamps to 2).
    qscale: i32,
    pict_type: i32,
    /// GOP size used for the fixture (`-g`).
    gop: i32,
    /// Number of frames encoded (`-frames:v`).
    frames: i32,
    /// Packet index extracted (0 = first I frame, 1 = second P frame).
    packet_index: usize,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "i_q2_64x48",
            fixture: include_str!("oracle_video_rv10enc/i_q2_64x48.hex"),
            width: 64,
            height: 48,
            qscale: 2,
            pict_type: AV_PICTURE_TYPE_I,
            gop: 1,
            frames: 1,
            packet_index: 0,
        },
        Case {
            name: "p_q5_176x144",
            fixture: include_str!("oracle_video_rv10enc/p_q5_176x144.hex"),
            width: 176,
            height: 144,
            qscale: 5,
            pict_type: AV_PICTURE_TYPE_P,
            gop: 12,
            frames: 2,
            packet_index: 1,
        },
        Case {
            name: "i_q31_32x32",
            fixture: include_str!("oracle_video_rv10enc/i_q31_32x32.hex"),
            width: 32,
            height: 32,
            qscale: 31,
            pict_type: AV_PICTURE_TYPE_I,
            gop: 1,
            frames: 1,
            packet_index: 0,
        },
        Case {
            name: "p_q1_16x16",
            fixture: include_str!("oracle_video_rv10enc/p_q1_16x16.hex"),
            width: 16,
            height: 16,
            qscale: 2, // -q:v 1 clamps to qmin == 2
            pict_type: AV_PICTURE_TYPE_P,
            gop: 12,
            frames: 2,
            packet_index: 1,
        },
    ]
}

/// A minimal `Avctx` for RV10 (mirrors `MsMpeg4Encoder::open`).
fn avctx(width: i32, height: i32) -> Avctx {
    let mut avctx = Avctx::default();
    avctx.codec_type = AVMEDIA_TYPE_VIDEO;
    avctx.codec_id = AV_CODEC_ID_RV10;
    avctx.codec_name = RV10_ENCODER_NAME;
    avctx.capabilities = RV10_ENCODER_CAPS;
    avctx.width = width;
    avctx.height = height;
    avctx.pix_fmt = AV_PIX_FMT_YUV420P;
    avctx.bit_rate = 200_000;
    avctx.gop_size = 12;
    avctx.max_b_frames = 0;
    avctx.time_base = AVRational::new(1, 25);
    avctx.framerate = AVRational::new(25, 1);
    avctx
}

/// Drive `rv10_encode_init` + `rv10_encode_picture_header` and return the
/// flushed picture-header bytes (the 35 header bits + zero padding).
fn encode_header(c: &Case) -> (Vec<u8>, usize, MPVMainEncContext) {
    let mut avctx = avctx(c.width, c.height);
    let mut m = MPVMainEncContext::default();
    assert_eq!(rv10_encode_init(&mut avctx, &mut m), 0, "{}: init", c.name);
    assert!(
        m.encode_picture_header.is_some(),
        "{}: encode_picture_header not installed",
        c.name
    );
    // The generic core leaves the H.263 MB writer unset (ituh263enc.c is
    // not ported yet); the header function itself does not need it.
    assert!(m.s.encode_mb.is_none(), "{}: encode_mb", c.name);

    m.s.c.pict_type = c.pict_type;
    m.s.c.qscale = c.qscale;
    m.s.pb = Pb::with_size(1024);
    assert_eq!(rv10_encode_picture_header(&mut m), 0, "{}: header", c.name);
    let nbits = m.s.pb.put_bits_count() as usize;
    m.s.pb.flush_put_bits();
    let bytes = m.s.pb.output().to_vec();
    (bytes, nbits, m)
}

// ---------------------------------------------------------------------------
// Embedded ffmpeg 9.1 fixtures
// ---------------------------------------------------------------------------

#[test]
fn picture_header_matches_ffmpeg91_fixtures() {
    for c in cases() {
        let (bytes, nbits, _m) = encode_header(&c);
        let ff = unhex(c.fixture);
        assert_eq!(nbits, 35, "{}: header length", c.name);
        assert_bits_eq(&bytes, &ff, nbits, &format!("{}: picture header", c.name));

        // Sanity-check the fixture's own header fields against the config.
        let pbit = (ff[0] >> 6) & 1;
        let q = ff[0] & 0x1F;
        let mbw = c.width / 16;
        let mbh = c.height / 16;
        let mbc = ((ff[2] & 0x0F) as i32) << 8 | ff[3] as i32;
        assert_eq!(
            i32::from(pbit),
            i32::from(c.pict_type == AV_PICTURE_TYPE_P),
            "{}: P bit",
            c.name
        );
        assert_eq!(i32::from(q), c.qscale, "{}: qscale", c.name);
        assert_eq!(mbc, mbw * mbh, "{}: mb count", c.name);
        // The 3 ignored bits (bits 32..34) are zero.
        assert_eq!(ff[4] >> 5, 0, "{}: ignored bits", c.name);
    }
}

/// The header is byte-identical whether produced through the literal
/// function or through an independent MSB-first bit writer.
#[test]
fn picture_header_independent_golden() {
    for c in cases() {
        let (bytes, nbits, _) = encode_header(&c);
        let mut bits = String::new();
        let mut put = |n: u32, v: u32| {
            for i in (0..n).rev() {
                bits.push(if (v >> i) & 1 != 0 { '1' } else { '0' });
            }
        };
        put(1, 1); // marker
        put(1, u32::from(c.pict_type == AV_PICTURE_TYPE_P));
        put(1, 0); // not PB-mframe
        put(5, c.qscale as u32);
        put(6, 0); // mb_x
        put(6, 0); // mb_y
        put(12, ((c.width / 16) * (c.height / 16)) as u32);
        put(3, 0); // ignored
        assert_eq!(bits.len(), nbits);
        let golden: Vec<u8> = bits
            .as_bytes()
            .chunks(8)
            .map(|b| {
                let mut v = 0u8;
                for &x in b {
                    v = (v << 1) | u8::from(x == b'1');
                }
                v
            })
            .collect();
        assert_bits_eq(&bytes, &golden, nbits, &format!("{}: independent golden", c.name));
    }
}

// ---------------------------------------------------------------------------
// rv10_encode_init validation
// ---------------------------------------------------------------------------

#[test]
fn encode_init_rejects_odd_dimensions() {
    for (w, h) in [(17, 16), (16, 17), (17, 17), (1, 1), (31, 16)] {
        let mut avctx = avctx(w, h);
        let mut m = MPVMainEncContext::default();
        assert_eq!(
            rv10_encode_init(&mut avctx, &mut m),
            AVERROR_EINVAL,
            "{w}x{h}"
        );
        // The callback is installed before the checks (C order).
        assert!(m.encode_picture_header.is_some(), "{w}x{h}");
    }
}

#[test]
fn encode_init_rejects_too_large() {
    // width * height >= 1U << 20 (macroblocks >= 4096).
    for (w, h) in [(1024, 1024), (2048, 512), (4096, 256), (1040, 1024)] {
        let mut avctx = avctx(w, h);
        let mut m = MPVMainEncContext::default();
        assert_eq!(
            rv10_encode_init(&mut avctx, &mut m),
            AVERROR_ENOSYS,
            "{w}x{h}"
        );
    }
}

#[test]
fn encode_init_context_state() {
    let mut avctx = avctx(64, 48);
    let mut m = MPVMainEncContext::default();
    assert_eq!(rv10_encode_init(&mut avctx, &mut m), 0);
    let s = &m.s;
    assert_eq!(s.c.codec_id, AV_CODEC_ID_RV10);
    assert_eq!(s.c.width, 64);
    assert_eq!(s.c.height, 48);
    assert_eq!(s.c.mb_width, 4);
    assert_eq!(s.c.mb_height, 3);
    assert_eq!(s.c.out_format, 2); // FMT_H263
    assert_eq!(s.c.low_delay, 1);
    assert_eq!(s.c.encoding, 1);
    assert_eq!(s.c.chroma_format, 1); // CHROMA_420
    assert_eq!(avctx.delay, 0);
    assert_eq!(avctx.has_b_frames, 0);
    assert_eq!(avctx.codec_id, AV_CODEC_ID_RV10);
}

// ---------------------------------------------------------------------------
// FFCodec descriptor data
// ---------------------------------------------------------------------------

#[test]
fn descriptor_data() {
    assert_eq!(RV10_ENCODER_NAME, "rv10");
    assert_eq!(RV10_ENCODER_LONG_NAME, "RealVideo 1.0");
    assert_eq!(RV10_ENCODER_TYPE, AVMEDIA_TYPE_VIDEO);
    assert_eq!(RV10_ENCODER_CODEC_ID, AV_CODEC_ID_RV10);
    assert_eq!(RV10_ENCODER_CAPS, (1 << 1) | (1 << 20)); // dr1 | reorderedopaque
    assert_eq!(RV10_ENCODER_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P);
    assert_eq!(RV10_ENCODER_COLOR_RANGE, 1); // AVCOL_RANGE_MPEG
    assert_eq!(RV10_ENCODER_CAPS_INTERNAL, 1 << 1); // FF_CODEC_CAP_INIT_CLEANUP
}

// ---------------------------------------------------------------------------
// Live ffmpeg 9.1 oracle
// ---------------------------------------------------------------------------

/// Locate the system ffmpeg oracle.  `cargo test` puts the workspace target
/// directory on PATH and this workspace builds its own `ffmpeg` CLI there,
/// so candidates are probed and the first whose `-version` says `ffmpeg
/// version` and does NOT say `rustmpeg` wins.  `ORACLE_FFMPEG` overrides.
fn oracle_ffmpeg() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORACLE_FFMPEG") {
        return Some(p.into());
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(exe);
        if !candidate.is_file() {
            continue;
        }
        if let Ok(out) = Command::new(&candidate).arg("-version").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.contains("ffmpeg version") && !text.contains("rustmpeg") {
                return Some(candidate);
            }
        }
    }
    None
}

/// Parse the `data=` field of `ffprobe -of compact` hex dumps into bytes.
fn parse_compact_data(out: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    for line in out.lines() {
        let Some(data) = line.split("|data=").nth(1) else {
            continue;
        };
        // The compact format escapes newlines as the two chars '\' 'n'.
        for dump_line in data.split("\\n") {
            let Some((hex_part, _ascii)) = dump_line.split_once("  ") else {
                continue;
            };
            let Some(colon) = hex_part.find(':') else {
                continue;
            };
            for word in hex_part[colon + 1..].split_whitespace() {
                if word.len() == 4 && word.chars().all(|c| c.is_ascii_hexdigit()) {
                    bytes.push(u8::from_str_radix(&word[..2], 16).unwrap());
                    bytes.push(u8::from_str_radix(&word[2..], 16).unwrap());
                } else if word.len() == 2 && word.chars().all(|c| c.is_ascii_hexdigit()) {
                    bytes.push(u8::from_str_radix(word, 16).unwrap());
                }
            }
        }
    }
    bytes
}

/// Encode the case with the live oracle and return the raw packet at
/// `packet_index`.
fn live_packet(ff: &PathBuf, c: &Case, dir: &std::path::Path) -> Vec<u8> {
    let avi = dir.join(format!("{}.avi", c.name));
    let out = Command::new(ff)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc=size={}x{}:rate=25", c.width, c.height),
            "-frames:v",
            &c.frames.to_string(),
            "-c:v",
            "rv10",
            "-q:v",
            &c.qscale.to_string(),
            "-g",
            &c.gop.to_string(),
            "-bf",
            "0",
            "-threads",
            "1",
            "-flags",
            "+bitexact",
            "-f",
            "avi",
            "-y",
        ])
        .arg(&avi)
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle ffmpeg failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ffprobe = ff.with_file_name(if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    });
    let probe = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_data",
            "-of",
            "compact=p=0",
        ])
        .arg(&avi)
        .output()
        .expect("spawn oracle ffprobe");
    assert!(
        probe.status.success(),
        "oracle ffprobe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let stdout = String::from_utf8_lossy(&probe.stdout);
    let packets: Vec<&str> = stdout.lines().filter(|l| l.contains("|data=")).collect();
    assert!(
        c.packet_index < packets.len(),
        "{}: only {} packets",
        c.name,
        packets.len()
    );
    parse_compact_data(packets[c.packet_index])
}

#[test]
fn live_ffmpeg_oracle() {
    let Some(ff) = oracle_ffmpeg() else {
        eprintln!("skipping live_ffmpeg_oracle: no system ffmpeg 9.1 on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_rv10enc_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    for c in cases() {
        let raw = live_packet(&ff, &c, &dir);
        let (bytes, nbits, _) = encode_header(&c);
        assert_eq!(nbits, 35, "{}: header length", c.name);
        assert_bits_eq(
            &bytes,
            &raw,
            nbits,
            &format!("{}: live ffmpeg 9.1 picture header", c.name),
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn descriptor_matches_ffmpeg_help() {
    let Some(ff) = oracle_ffmpeg() else {
        eprintln!("skipping descriptor_matches_ffmpeg_help: no system ffmpeg 9.1 on PATH");
        return;
    };
    let out = Command::new(&ff)
        .args(["-hide_banner", "-h", "encoder=rv10"])
        .output()
        .expect("spawn oracle ffmpeg");
    assert!(
        out.status.success(),
        "oracle ffmpeg -h failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("Encoder rv10 [RealVideo 1.0]"),
        "rv10 help header missing:\n{text}"
    );
    assert!(
        text.contains("General capabilities: dr1 reorderedopaque"),
        "rv10 capabilities missing:\n{text}"
    );
    assert!(
        text.contains("Supported pixel formats: yuv420p"),
        "rv10 pixel formats missing:\n{text}"
    );
}
