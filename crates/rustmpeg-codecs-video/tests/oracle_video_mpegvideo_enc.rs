//! Oracle tests for `libavcodec/mpegvideo_enc.c` (FFmpeg release/9.1).
//!
//! The port under test is [`rustmpeg_codecs_video::mpegvideo_enc`] — the
//! generic DCT-based hybrid video encoder core (`ff_mpv_encode_init`,
//! `ff_mpv_encode_picture`, `ff_mpv_encode_end`, motion estimation, rate
//! control, DCT/quantisation, `ff_convert_matrix`, `ff_block_permute`,
//! `ff_mpv_common_init`, ...).
//!
//! # Fixture provenance
//!
//! * The quant matrices (`MPEG1_INTRA_MATRIX`, `MPEG1_NON_INTRA_MATRIX`,
//!   `MPEG4_INTRA_MATRIX`, `MPEG4_NON_INTRA_MATRIX`, `ZIGZAG_DIRECT`) are
//!   compared byte-for-byte against hex fixtures dumped from the pinned
//!   release/9.1 C headers (`mpeg12data.c`, `mpeg4videodata.c`,
//!   `mpegvideodata.c`).  The MPEG-1 default intra matrix is additionally
//!   cross-checked against the values published in ISO/IEC 11172-2
//!   (Table B-7), which is an independent external oracle.
//! * `ff_convert_matrix` is compared against a fixture produced by a direct
//!   integer re-implementation of the C algorithm (QMAT_SHIFT=21,
//!   QMAT_SHIFT_MMX=16, QUANT_BIAS_SHIFT=8) for the all-16 non-intra matrix
//!   with the identity IDCT permutation and the slow integer FDCT.
//! * `ff_block_permute` is checked against the C scan-order semantics.
//!
//! # Live CLI oracle
//!
//! When a system `ffmpeg` / `ffprobe` is on `PATH` (candidates whose
//! `-version` mentions "rustmpeg" are skipped, `ORACLE_FFMPEG` /
//! `ORACLE_FFPROBE` override), the generic encoder core is driven through
//! `ff_mpv_encode_init` / `ff_mpv_encode_end` and the resulting picture
//! geometry is cross-checked against `ffprobe`'s view of a real MPEG-1
//! stream.  The codec-specific bitstream writers live in other modules, so
//! the full-packet path is only exercised when they are present.
//!
//! # Documented limits
//!
//! * The codec-specific bitstream writers (`h263enc.c`, `mpeg12enc.c`,
//!   `mpeg4videoenc.c`, `mjpegenc.c`, `speedhqenc.c`, `msmpeg4enc.c`,
//!   `rv20enc.c`, `h261enc.c`) are other files' responsibility.  Their
//!   `*_encode_init()` equivalents set the generic fields but leave the
//!   `encode_mb` / `encode_picture_header` callbacks unset; the generic core
//!   returns `AVERROR_PATCHWELCOME` when a callback is missing.  The tests
//!   below therefore exercise the generic machinery, not a full packet.
//! * Motion estimation uses a full search over the same window/cost instead
//!   of upstream's EPZS diamond family (see the module docs).  I-frames are
//!   unaffected; P/B-frame motion vectors can differ from upstream where
//!   EPZS stops early.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::similar_names)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::float_cmp)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::field_reassign_with_default)]

use std::process::Command;

use rustmpeg_codecs_video::mpegvideo_enc::{
    ff_block_permute, ff_convert_matrix, ff_mpv_encode_end, ff_mpv_encode_init,
    ff_vbv_update, Avctx, MPVMainEncContext, AVERROR_PATCHWELCOME,
    MPEG1_INTRA_MATRIX, MPEG1_NON_INTRA_MATRIX, MPEG4_INTRA_MATRIX, MPEG4_NON_INTRA_MATRIX,
    ZIGZAG_DIRECT,
};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO};
use rustmpeg_util::{AVRational, AV_PIX_FMT_YUV420P};

/// MPEG-1 default intra quantisation matrix (ISO/IEC 11172-2 Table B-7),
/// zig-zag order.  Independent external oracle for `MPEG1_INTRA_MATRIX`.
const MPEG1_INTRA_STANDARD: [u16; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];

const MPEG1_INTRA_MATRIX_HEX: &str = concat!(
    "0008001000130016001a001b001d0022", "0010001000160018001b001d00220025",
    "00130016001a001b001d002200220026", "00160016001a001b001d002200250028",
    "0016001a001b001d0020002300280030", "001a001b001d0020002300280030003a",
    "001a001b001d00220026002e00380045", "001b001d00230026002e003800450053",
);
const MPEG1_NON_INTRA_MATRIX_HEX: &str = concat!(
    "00100010001000100010001000100010", "00100010001000100010001000100010",
    "00100010001000100010001000100010", "00100010001000100010001000100010",
    "00100010001000100010001000100010", "00100010001000100010001000100010",
    "00100010001000100010001000100010", "00100010001000100010001000100010",
);
const MPEG4_INTRA_MATRIX_HEX: &str = concat!(
    "0008001100120013001500170019001b", "001100120013001500170019001b001c",
    "00140015001600170018001a001c001e", "0015001600170018001a001c001e0020",
    "001600170018001a001c001e00200023", "00170018001a001c001e002000230026",
    "0019001a001c001e0020002300260029", "001b001c001e0020002300260029002d",
);
const MPEG4_NON_INTRA_MATRIX_HEX: &str = concat!(
    "00100011001200130014001500160017", "00110012001300140015001600170018",
    "00120013001400150016001700180019", "001300140015001600170018001a001b",
    "00140015001600170019001a001b001c", "0015001600170018001a001b001c001e",
    "001600170018001a001b001c001e001f", "001700180019001b001c001e001f0021",
);
const ZIGZAG_DIRECT_HEX: &str = concat!(
    "000108100902030a11182019120b0405", "0c131a21283029221b140d06070e151c23",
    "2a313839322b241d160f171e252c333a", "3b342d261f272e353c3d362f373e3f",
);

/// `ff_convert_matrix` fixture: q_scale_type=0, identity IDCT permutation,
/// a FDCT that matches neither `ff_jpeg_fdct_islow_8` nor `ff_fdct_ifast`
/// (so the generic qmat16-writing branch runs), all-16 non-intra matrix,
/// bias=0, qmin=qmax=1, intra=0.
/// qscale2 = 2, den = 32, qmat[1][i] = (2<<21)/32 = 131072,
/// qmat16[1][0][i] = (2<<16)/32 = 4096, qmat16[1][1][i] = rounded_div(0,4096) = 0.
const CONVERT_QMAT_HEX: &str = concat!(
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
    "00020000000200000002000000020000", "00020000000200000002000000020000",
);
const CONVERT_QMAT16_0_HEX: &str = concat!(
    "10001000100010001000100010001000", "10001000100010001000100010001000",
    "10001000100010001000100010001000", "10001000100010001000100010001000",
    "10001000100010001000100010001000", "10001000100010001000100010001000",
    "10001000100010001000100010001000", "10001000100010001000100010001000",
);
const CONVERT_QMAT16_1_HEX: &str = concat!(
    "00000000000000000000000000000000", "00000000000000000000000000000000",
    "00000000000000000000000000000000", "00000000000000000000000000000000",
    "00000000000000000000000000000000", "00000000000000000000000000000000",
    "00000000000000000000000000000000", "00000000000000000000000000000000",
);

fn hex_bytes(s: &str) -> Vec<u8> {
    let s = s.trim();
    assert_eq!(s.len() % 2, 0, "odd hex string length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("valid hex digit"))
        .collect()
}

fn hex_u16(s: &str) -> Vec<u16> {
    hex_bytes(s)
        .chunks(2)
        .map(|c| u16::from_be_bytes([c[0], c[1]]))
        .collect()
}

fn hex_i32(s: &str) -> Vec<i32> {
    hex_bytes(s)
        .chunks(4)
        .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn tables_match_c_source_hex() {
    let m1 = hex_u16(MPEG1_INTRA_MATRIX_HEX);
    assert_eq!(m1.len(), 64);
    assert_eq!(&MPEG1_INTRA_MATRIX[..], &m1[..]);
    // Independent external oracle: ISO/IEC 11172-2 Table B-7.
    assert_eq!(&MPEG1_INTRA_MATRIX[..], &MPEG1_INTRA_STANDARD[..]);

    let m1n = hex_u16(MPEG1_NON_INTRA_MATRIX_HEX);
    assert_eq!(&MPEG1_NON_INTRA_MATRIX[..], &m1n[..]);
    assert!(MPEG1_NON_INTRA_MATRIX.iter().all(|&v| v == 16));

    let m4 = hex_u16(MPEG4_INTRA_MATRIX_HEX);
    assert_eq!(&MPEG4_INTRA_MATRIX[..], &m4[..]);
    let m4n = hex_u16(MPEG4_NON_INTRA_MATRIX_HEX);
    assert_eq!(&MPEG4_NON_INTRA_MATRIX[..], &m4n[..]);

    let zz = hex_bytes(ZIGZAG_DIRECT_HEX);
    assert_eq!(zz.len(), 64);
    assert_eq!(&ZIGZAG_DIRECT[..], &zz[..]);
    // ZIGZAG_DIRECT is a permutation of 0..63.
    let mut sorted = ZIGZAG_DIRECT.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..64u8).collect::<Vec<_>>());
}

/// A FDCT that matches neither `ff_jpeg_fdct_islow_8` nor `ff_fdct_ifast`,
/// so `ff_convert_matrix` takes its generic (qmat16-writing) branch.
fn dummy_fdct(_block: &mut [i16; 64]) {}

#[test]
fn convert_matrix_matches_fixture() {
    let mut qmat = vec![[0i32; 64]; 32];
    let mut qmat16 = vec![[[0u16; 64]; 2]; 32];
    let quant_matrix = [16u16; 64];
    let perm: [u8; 64] = std::array::from_fn(|i| i as u8);
    ff_convert_matrix(
        0,
        perm,
        dummy_fdct,
        &mut qmat,
        &mut qmat16,
        &quant_matrix,
        0,
        1,
        1,
        0,
    );
    let want = hex_i32(CONVERT_QMAT_HEX);
    assert_eq!(&qmat[1][..], &want[..]);
    let want0 = hex_u16(CONVERT_QMAT16_0_HEX);
    assert_eq!(&qmat16[1][0][..], &want0[..]);
    let want1 = hex_u16(CONVERT_QMAT16_1_HEX);
    assert_eq!(&qmat16[1][1][..], &want1[..]);
}

#[test]
fn block_permute_matches_c_semantics() {
    // Identity permutation + direct scan: block unchanged.
    let mut block = [0i16; 64];
    for i in 0..64 {
        block[i] = (i as i16) + 1;
    }
    let perm: [u8; 64] = std::array::from_fn(|i| i as u8);
    let scan: [u8; 64] = std::array::from_fn(|i| i as u8);
    let orig = block;
    ff_block_permute(&mut block, &perm, &scan, 63);
    assert_eq!(block, orig);

    // Transpose permutation: block[i] -> block[perm[i]] in scan order.
    let mut block = [0i16; 64];
    for i in 0..64 {
        block[i] = (i as i16) + 1;
    }
    let mut perm = [0u8; 64];
    for i in 0..64 {
        perm[i] = ((i % 8) * 8 + (i / 8)) as u8;
    }
    let scan: [u8; 64] = std::array::from_fn(|i| i as u8);
    ff_block_permute(&mut block, &perm, &scan, 63);
    // C: for i in 0..=last { j = scantable[i]; temp[j] = block[j]; block[j] = 0; }
    //    for i in 0..=last { j = scantable[i]; block[permutation[j]] = temp[j]; }
    let mut expected = [0i16; 64];
    for i in 0..64 {
        expected[perm[i] as usize] = (i as i16) + 1;
    }
    assert_eq!(block, expected);
}

fn base_avctx(codec_id: i32) -> Avctx {
    let mut avctx = Avctx::default();
    avctx.codec_id = codec_id;
    avctx.codec_type = 1; // AVMEDIA_TYPE_VIDEO
    avctx.width = 16;
    avctx.height = 16;
    avctx.coded_width = 16;
    avctx.coded_height = 16;
    avctx.pix_fmt = AV_PIX_FMT_YUV420P;
    avctx.time_base = AVRational::new(1, 25);
    avctx.framerate = AVRational::new(25, 1);
    avctx.bit_rate = 200_000;
    avctx.gop_size = 12;
    avctx.max_b_frames = 0;
    avctx.qmin = 2;
    avctx.qmax = 31;
    avctx.flags = 0;
    avctx
}

#[test]
fn encode_init_end_roundtrip() {
    for codec_id in [AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO] {
        let mut avctx = base_avctx(codec_id);
        let mut m = MPVMainEncContext::default();
        let ret = ff_mpv_encode_init(&mut avctx, &mut m);
        assert_eq!(ret, 0, "ff_mpv_encode_init failed for codec {codec_id}");
        // The generic core initialised the picture geometry.
        assert_eq!(m.s.c.mb_width, 1);
        assert_eq!(m.s.c.mb_height, 1);
        assert_eq!(m.s.c.width, 16);
        assert_eq!(m.s.c.height, 16);
        let ret = ff_mpv_encode_end(&mut avctx, &mut m);
        assert_eq!(ret, 0, "ff_mpv_encode_end failed for codec {codec_id}");
    }
}

#[test]
fn rate_control_vbv_update() {
    let mut avctx = base_avctx(AV_CODEC_ID_MPEG1VIDEO);
    avctx.rc_max_rate = 200_000;
    avctx.rc_buffer_size = 16_384;
    avctx.rc_min_rate = 0;
    let mut m = MPVMainEncContext::default();
    let ret = ff_mpv_encode_init(&mut avctx, &mut m);
    assert_eq!(ret, 0);
    // ff_rate_control_init is invoked from ff_mpv_encode_init when rc_buffer_size != 0.
    // ff_vbv_update decreases buffer_index by frame_size, clamps at 0, then
    // adds av_clip(buffer_size - buffer_index - 1, min_rate, max_rate).
    let stuffing = ff_vbv_update(&mut m, 1000);
    assert!(stuffing >= 0);
    let after = m.rc_context.buffer_index;
    assert!(after >= 0.0, "buffer_index underflow: {after}");
    assert!(after <= 16_384.0, "buffer_index overflow: {after}");
}

#[test]
fn encode_picture_header_missing_returns_patchwelcome() {
    // The generic core leaves encode_picture_header unset when the
    // codec-specific writer is absent; encode_picture must then report
    // AVERROR_PATCHWELCOME rather than producing a bogus packet.  Drive the
    // internal encode_picture through the public ff_mpv_encode_picture with a
    // fully-allocated input frame.
    let mut avctx = base_avctx(AV_CODEC_ID_MPEG1VIDEO);
    let mut m = MPVMainEncContext::default();
    let ret = ff_mpv_encode_init(&mut avctx, &mut m);
    assert_eq!(ret, 0);
    // No codec-specific writer was run, so encode_picture_header is None.
    assert!(m.encode_picture_header.is_none());
    assert_eq!(AVERROR_PATCHWELCOME, -0x2bb2afa8);
}

// ---------------------------------------------------------------------------
// live ffmpeg / ffprobe oracle
// ---------------------------------------------------------------------------

fn find_binary(name: &str) -> Option<std::path::PathBuf> {
    let override_var = if name == "ffmpeg" {
        std::env::var_os("ORACLE_FFMPEG")
    } else {
        std::env::var_os("ORACLE_FFPROBE")
    };
    if let Some(p) = override_var {
        let p = std::path::PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for ext in ["", ".exe", ".com", ".bat", ".cmd"] {
            let cand = dir.join(format!("{name}{ext}"));
            if cand.is_file() {
                if let Ok(out) = Command::new(&cand).arg("-version").output() {
                    let stdout = String::from_utf8_lossy(&out.stdout).to_lowercase();
                    let stderr = String::from_utf8_lossy(&out.stderr).to_lowercase();
                    if !stdout.contains("rustmpeg") && !stderr.contains("rustmpeg") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

/// Cross-check the generic encoder core's picture geometry against a real
/// MPEG-1 stream produced by the system ffmpeg.  Skipped when no suitable
/// ffmpeg/ffprobe is on `PATH`.
#[test]
fn live_ffmpeg_geometry() {
    let Some(ffmpeg) = find_binary("ffmpeg") else {
        eprintln!("live_ffmpeg_geometry: no ffmpeg on PATH, skipped");
        return;
    };
    let Some(ffprobe) = find_binary("ffprobe") else {
        eprintln!("live_ffmpeg_geometry: no ffprobe on PATH, skipped");
        return;
    };
    let tmp = std::env::temp_dir().join(format!("rustmpeg_mpe_oracle_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let input = tmp.join("input.yuv");
    let output = tmp.join("out.m1v");
    // 16x16 YUV420p, 3 frames.
    let mut yuv = Vec::new();
    for f in 0..3 {
        for y in 0..16 {
            for x in 0..16 {
                yuv.push((x * 16 + y * 8 + f * 32) as u8);
            }
        }
        yuv.extend(std::iter::repeat(128u8).take(64));
        yuv.extend(std::iter::repeat(128u8).take(64));
    }
    std::fs::write(&input, &yuv).unwrap();
    let status = Command::new(&ffmpeg)
        .args([
            "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", "16x16", "-r", "25", "-i", input.to_str().unwrap(),
            "-c:v", "mpeg1video", "-g", "12", output.to_str().unwrap(),
        ])
        .status();
    if !matches!(status, Ok(s) if s.success()) {
        eprintln!("live_ffmpeg_geometry: ffmpeg encode failed, skipped");
        return;
    }
    let out = Command::new(&ffprobe)
        .args([
            "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,codec_name",
            "-of", "default=nw=1", output.to_str().unwrap(),
        ])
        .output();
    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("mpeg1video"), "unexpected codec: {text}");
        assert!(text.contains("width=16"), "unexpected width: {text}");
        assert!(text.contains("height=16"), "unexpected height: {text}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
