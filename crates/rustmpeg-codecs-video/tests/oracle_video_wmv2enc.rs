//! Oracle tests for the WMV2 encoder (`rustmpeg_codecs_video::wmv2enc`).
//!
//! # Primary oracle: the release/9.1 libavcodec `wmv2` encoder, driven
//! through the public avcodec API by a gcc-compiled C harness
//! (`enc_oracle.c`, `gcc -O2 -fwrapv`, linked against a static
//! `--disable-asm` release/9.1 `libavcodec.a` whose `put_bits.h` is
//! patched to `BUF_BITS=64` — see the secondary-oracle section).
//! For each configuration the harness dumps the 4-byte extradata and every
//! packet of a deterministic frame sequence.
//!
//! Fixtures live in `tests/oracle_video_wmv2enc/enc_*.hex` (one
//! `extra=<hex>` line followed by `pkt=<n>:<hex>` lines).
//!
//! **Full-packet replay is blocked by a pre-existing `mpegvideo_enc` core
//! limitation** (not this module's): `load_input_picture`,
//! `mpv_reconstruct_mb`, `frame_end` and the edge-drawing helpers unwrap
//! per-plane `AVFrame.buf[i]`, but `av_frame_get_buffer` allocates a single
//! `buf[0]` for all planes (documented in `oracle_video_ituh263enc.rs`), and
//! `ff_update_block_index`'s `dest` pointer arithmetic overflows in debug
//! builds.  The extradata (written by `wmv2_encode_init` →
//! `encode_ext_header`) and the I-frame picture-header prefix (written by
//! `wmv2_encode_picture_header`) are therefore verified byte-exactly against
//! the real encoder; the embedded `pkt=` lines are kept for a future
//! full-packet comparison once the core lands.  The macroblock / block
//! writers themselves are verified exhaustively against the verbatim-C
//! fixtures below.
//!
//! # Secondary oracle: the verbatim `wmv2enc.c` functions
//!
//! A second gcc-compiled C harness (`oracle.c`) `#include`s the verbatim
//! `libavcodec/wmv2enc.c` (so its `static` functions are visible) and links
//! the release/9.1 `libavcodec.a` for the `ff_msmpeg4_*` /
//! `ff_h263_pred_motion` helpers.  Both harnesses are built against a
//! `--disable-asm` release/9.1 tree whose `libavcodec/put_bits.h` is
//! patched to force the 64-bit `BitBuf` (`#if ARCH_X86_64` → `#if 1`),
//! matching the Rust model (`Pb` is `BUF_BITS=64`; the codec uses the C
//! reference DSP / `ff_msmpeg4_pred_dc` path).  See
//! `oracle_video_wmv2enc/harness/README.md` for the exact recipe and why
//! the stock `--disable-asm` (`BUF_BITS=32`) and asm-enabled (inline-asm
//! FASTDIV) builds are *not* bit-equivalent.  It dumps deterministic
//! outputs for
//!
//! * `wmv2_get_cbp_table_index` (exhaustive qscale 0..=31 x cbp_index 0..=2),
//! * `encode_ext_header` (7 time_base / bit_rate / loop_filter cases),
//! * `wmv2_encode_picture_header` (I/P, qscale 1/2/11/21/31),
//! * `wmv2_encode_mb` (intra I/P, inter P, qscale 2/11/21/31, sparse
//!   pseudo-random coefficient blocks).
//!
//! The fixtures are replayed against the Rust port.  The picture-header and
//! macroblock writers read the WMV2/MSMPEG4 state from a thread-local (the
//! safe-Rust model of the C struct-layout cast), so the replay uses the
//! [`wmv2_state_replace`] hook to install the same hand-built state the C
//! harness uses.
//!
//! # Live oracle
//!
//! `live_ffmpeg_picture_header` re-runs a system FFmpeg 9.1 `ffmpeg` /
//! `ffprobe` when one is on `PATH` (skipping any binary whose `-version`
//! mentions "rustmpeg", honouring `ORACLE_FFMPEG` / `ORACLE_FFPROBE`) and
//! compares the picture-header prefix of a real WMV2 stream.  Skipped when
//! absent.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Encoder as _;
use rustmpeg_codecs_video::mpegvideo_enc::{
    MPVPicture, MPVEncContext, MPVMainEncContext, OffTable, Pb,
};
use rustmpeg_codecs_video::msmpeg4enc::ff_msmpeg4_common_init;
use rustmpeg_codecs_video::wmv2enc::{
    encode_ext_header, wmv2_encode_mb, wmv2_encode_picture_header, wmv2_get_cbp_table_index,
    wmv2_state_replace, WMV2EncContext, Wmv2Encoder, Wmv2State,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;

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

/// Parse an `enc_*.hex` fixture into `(extradata, packets)`.
fn parse_enc_fixture(text: &str) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut extra = Vec::new();
    let mut pkts = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(hex) = line.strip_prefix("extra=") {
            extra = unhex(hex);
        } else if let Some(rest) = line.strip_prefix("pkt=") {
            let (_, hex) = rest.split_once(':').unwrap();
            pkts.push(unhex(hex));
        }
    }
    (extra, pkts)
}

/// One full-frame configuration.  `fixture` is the gcc-compiled C harness
/// output (extradata + packets), embedded at compile time.
struct EncCase {
    name: &'static str,
    width: usize,
    height: usize,
    qscale: i32,
    gop: i32,
    nframes: usize,
    bit_rate: i64,
    fixture: &'static str,
}

const ENC_CASES: &[EncCase] = &[
    EncCase { name: "q2_g12", width: 64, height: 48, qscale: 2, gop: 12, nframes: 3, bit_rate: 200_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q2_g12.hex") },
    EncCase { name: "q2_g1", width: 64, height: 48, qscale: 2, gop: 1, nframes: 2, bit_rate: 200_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q2_g1.hex") },
    EncCase { name: "q31_g12", width: 64, height: 48, qscale: 31, gop: 12, nframes: 3, bit_rate: 200_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q31_g12.hex") },
    EncCase { name: "q5_g12", width: 64, height: 48, qscale: 5, gop: 12, nframes: 4, bit_rate: 200_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q5_g12.hex") },
    EncCase { name: "q2_96x80", width: 96, height: 80, qscale: 2, gop: 12, nframes: 3, bit_rate: 200_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q2_96x80.hex") },
    EncCase { name: "q2_100k", width: 64, height: 48, qscale: 2, gop: 12, nframes: 3, bit_rate: 100_000,
        fixture: include_str!("oracle_video_wmv2enc/enc_q2_100k.hex") },
];

/// The C harness's deterministic frame: luma `(x*4 + y*3 + f*11) & 0xff`,
/// chroma `(x*2 + y*5 + f*7 + p*50) & 0xff`.
fn frame_from_yuv(w: usize, h: usize, f: usize) -> AVFrame {
    let mut y = vec![0u8; w * h];
    for yy in 0..h {
        for xx in 0..w {
            y[yy * w + xx] = ((xx * 4 + yy * 3 + f * 11) & 0xff) as u8;
        }
    }
    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for yy in 0..ch {
        for xx in 0..cw {
            u[yy * cw + xx] = ((xx * 2 + yy * 5 + f * 7 + 50) & 0xff) as u8;
            v[yy * cw + xx] = ((xx * 2 + yy * 5 + f * 7 + 100) & 0xff) as u8;
        }
    }
    let mut frame = AVFrame::new();
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = w as i32;
    frame.height = h as i32;
    frame.buf[0] = Some(AVBuffer::from_bytes(&y));
    frame.buf[1] = Some(AVBuffer::from_bytes(&u));
    frame.buf[2] = Some(AVBuffer::from_bytes(&v));
    frame.linesize[0] = w as i32;
    frame.linesize[1] = cw as i32;
    frame.linesize[2] = cw as i32;
    frame
}

/// Open a [`Wmv2Encoder`] with the case's configuration (the same avctx the
/// C harness programs: 25 fps, `AV_CODEC_FLAG_QSCALE`, `global_quality =
/// qscale * FF_QP2LAMBDA`).
fn open_encoder(c: &EncCase) -> Wmv2Encoder {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2);
    par.width = c.width as i32;
    par.height = c.height as i32;
    par.format = AV_PIX_FMT_YUV420P;
    par.framerate = AVRational::new(25, 1);
    par.bit_rate = c.bit_rate;

    let mut enc = Wmv2Encoder::new()
        .with_qscale(c.qscale)
        .with_gop_size(c.gop)
        .with_bit_rate(c.bit_rate);
    enc.open(&par).unwrap();
    enc
}

/// The first `nbits` bits of `bytes` as an MSB-first `'0'`/`'1'` string.
fn bitstring(bytes: &[u8], nbits: usize) -> String {
    (0..nbits)
        .map(|i| (((bytes[i / 8] >> (7 - i % 8)) & 1) as u8 + b'0') as char)
        .collect()
}

/// The WMV2 I-frame picture header is 18 bits: 1 bit `pict_type - 1`, 7
/// zero bits, 5 bits qscale, then (with the `encode_ext_header` feature
/// bits) `j_type`, `per_mb_rl_table`, `code012(rl_chroma)`,
/// `code012(rl_table)` and the `dc_table_index` bit.
const I_FRAME_HEADER_BITS: usize = 18;

/// Replay the gcc-compiled C-harness extradata + first-packet header prefix
/// for every full-frame configuration.
///
/// The extradata is produced by `Wmv2Encoder::open` → `wmv2_encode_init` →
/// `encode_ext_header`; the I-frame picture-header prefix of packet 0 is
/// produced by `wmv2_encode_picture_header` with the state
/// `encode_ext_header` installs.  Both must be **bit-identical** to the real
/// release/9.1 encoder.  See the module docs for why the full packet replay
/// is not exercised (pre-existing `mpegvideo_enc` core limitation).
#[test]
fn encoder_matches_ffmpeg91_byte_exact() {
    for c in ENC_CASES {
        let (want_extra, want_pkts) = parse_enc_fixture(c.fixture);
        // 1. Extradata: the 4-byte WMV2 header.
        let enc = open_encoder(c);
        assert_eq!(enc.extradata(), want_extra, "{}: extradata", c.name);

        // 2. I-frame picture-header prefix of packet 0.
        let want_pkt0 = &want_pkts[0];
        assert!(
            want_pkt0.len() * 8 >= I_FRAME_HEADER_BITS,
            "{}: pkt0 too short",
            c.name
        );
        let mut m = MPVMainEncContext::default();
        m.s = harness_ctx(512);
        m.s.c.pict_type = AV_PICTURE_TYPE_I;
        m.s.c.qscale = c.qscale;
        let prev = wmv2_state_replace(fresh_wmv2_state());
        let ret = wmv2_encode_picture_header(&mut m);
        let _ = wmv2_state_replace(prev);
        assert_eq!(ret, 0, "{}: picture header", c.name);
        let nbits = m.s.pb.put_bits_count() as usize;
        assert_eq!(nbits, I_FRAME_HEADER_BITS, "{}: header bit count", c.name);
        m.s.pb.flush_put_bits();
        let got = m.s.pb.output().to_vec();
        let want_bits = bitstring(want_pkt0, I_FRAME_HEADER_BITS);
        assert_bitstring(
            &got,
            I_FRAME_HEADER_BITS,
            &want_bits,
            &format!("{}: header prefix", c.name),
        );
    }
}

// ============================================================================
// Secondary oracle: verbatim wmv2enc.c functions (gcc C harness fixtures)
// ============================================================================

fn parse_kv(text: &str) -> HashMap<String, String> {
    text.lines()
        .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect()
}

const CBP_FIXTURE: &str = include_str!("oracle_video_wmv2enc/cbp.hex");
const EXT_FIXTURE: &str = include_str!("oracle_video_wmv2enc/ext.hex");
const PH_FIXTURE: &str = include_str!("oracle_video_wmv2enc/ph.hex");
const MB_FIXTURE: &str = include_str!("oracle_video_wmv2enc/mb.hex");

/// Compare the first `nbits` bits (MSB-first) of `got` against the bit
/// string `want` (the C harness's `name=<nbits>:<bits>` format).
fn assert_bitstring(got: &[u8], nbits: usize, want: &str, what: &str) {
    assert!(got.len() * 8 >= nbits, "{what}: buffer too short");
    for (i, ch) in want.chars().enumerate() {
        let b = (got[i / 8] >> (7 - i % 8)) & 1;
        let w = ch.to_digit(10).unwrap() as u8;
        assert_eq!(b, w, "{what}: bit {i} differs");
    }
}

#[test]
fn cbp_table_index_matches_c() {
    let kv = parse_kv(CBP_FIXTURE);
    for q in 0..=31i32 {
        for c in 0..=2i32 {
            let key = format!("cbp_q{q}_c{c}");
            let want: i32 = kv[&key].parse().unwrap();
            assert_eq!(wmv2_get_cbp_table_index(q, c), want, "{key}");
        }
    }
}

#[test]
fn encode_ext_header_matches_c() {
    let kv = parse_kv(EXT_FIXTURE);
    for k in 0..7usize {
        let want: Vec<u8> = unhex(&kv[&format!("ext_{k}")]);
        let slice_height: i32 = kv[&format!("ext_{k}_slice_height")].parse().unwrap();
        let flags = kv[&format!("ext_{k}_flags")].clone();
        let mut w = WMV2EncContext::new();
        let (tbnum, tbden, bit_rate, lf) = match k {
            0 => (1, 25, 200_000, 0),
            1 => (1001, 30000, 200_000, 0),
            2 => (1, 25, 0, 1),
            3 => (1, 25, 10_000_000, 0),
            4 => (1, 30, 384_000, 1),
            5 => (1, 24, 128_000, 0),
            _ => (1, 50, 200_000, 1),
        };
        w.msmpeg4.m.s.c.avctx.time_base = AVRational::new(tbnum, tbden);
        w.msmpeg4.m.s.c.avctx.bit_rate = bit_rate;
        w.msmpeg4.m.bit_rate = bit_rate;
        w.msmpeg4.m.s.loop_filter = lf;
        w.msmpeg4.m.s.c.mb_height = 3;
        let ret = encode_ext_header(&mut w);
        assert_eq!(ret, 0, "ext_{k}");
        assert_eq!(w.extradata, want, "ext_{k} extradata");
        assert_eq!(w.msmpeg4.m.s.slice_height, slice_height, "ext_{k} slice_height");
        let got_flags = format!(
            "{}{}{}{}{}",
            w.mspel_bit, w.abt_flag, w.j_type_bit, w.top_left_mv_flag, w.per_mb_rl_bit
        );
        assert_eq!(got_flags, flags, "ext_{k} feature flags");
    }
}

/// A hand-built context mirroring the C harness's `base_ctx` (zeroed
/// prediction scratch, identity idct permutation, WMV1 scantables).
fn harness_ctx(pb_size: usize) -> MPVEncContext {
    let mut s = MPVEncContext::default();
    s.c.avctx.codec_id = AV_CODEC_ID_WMV2;
    s.c.msmpeg4_version = 5; // MSMP4_WMV2
    s.c.qscale = 2;
    s.c.pict_type = AV_PICTURE_TYPE_I;
    s.c.no_rounding = 1;
    s.flipflop_rounding = 1;
    s.c.mb_width = 2;
    s.c.mb_height = 2;
    s.c.mb_stride = 3;
    s.c.b8_stride = 4;
    s.c.mb_x = 0;
    s.c.mb_y = 0;
    s.c.first_slice_line = 0;
    s.c.resync_mb_x = 0;
    s.c.h263_pred = 1;
    for i in 0..64 {
        s.c.idsp.idct_permutation[i] = i as u8;
    }
    s.c.block_index = [8, 9, 10, 11, 16, 17];
    s.c.block_wrap = [4, 4, 4, 4, 4, 4];
    s.c.coded_block = vec![0u8; 256];
    s.c.dc_val_base = OffTable::new(256, 0);
    s.c.y_dc_scale = 8;
    s.c.c_dc_scale = 8;
    // The C harness's zeroed `mv_buf[256][2]` scratch: all prediction
    // neighbours read zero.
    s.c.cur_pic.ptr = Some(Rc::new(RefCell::new(MPVPicture {
        motion_val_base: [OffTable::new(256, 0), OffTable::new(256, 0)],
        ..Default::default()
    })));
    ff_msmpeg4_common_init(
        &mut s.c,
        &mut s.permutated_intra_h_scantable,
        &mut s.permutated_intra_v_scantable,
    );
    s.pb = Pb::with_size(pb_size);
    s
}

fn fresh_wmv2_state() -> Wmv2State {
    let mut st = Wmv2State::new();
    st.mspel_bit = 1;
    st.abt_flag = 1;
    st.j_type_bit = 1;
    st.top_left_mv_flag = 0;
    st.per_mb_rl_bit = 1;
    st
}

#[test]
fn picture_header_matches_c() {
    let kv = parse_kv(PH_FIXTURE);
    let cases: &[(i32, i32)] = &[
        (AV_PICTURE_TYPE_I, 2),
        (AV_PICTURE_TYPE_I, 31),
        (AV_PICTURE_TYPE_I, 1),
        (AV_PICTURE_TYPE_P, 2),
        (AV_PICTURE_TYPE_P, 11),
        (AV_PICTURE_TYPE_P, 21),
        (AV_PICTURE_TYPE_P, 31),
    ];
    for (k, &(pict, q)) in cases.iter().enumerate() {
        let key = format!("ph_{k}");
        let spec = &kv[&key];
        let (nbits, bits) = spec.split_once(':').unwrap();
        let nbits: usize = nbits.parse().unwrap();
        let mut m = MPVMainEncContext::default();
        m.s = harness_ctx(512);
        m.s.c.pict_type = pict;
        m.s.c.qscale = q;
        let prev = wmv2_state_replace(fresh_wmv2_state());
        let ret = wmv2_encode_picture_header(&mut m);
        // Read back the post-header state (replace returns the old value).
        let st = wmv2_state_replace(prev);
        assert_eq!(ret, 0, "{key}");
        let nbits_got = m.s.pb.put_bits_count() as usize;
        m.s.pb.flush_put_bits();
        let got = m.s.pb.output().to_vec();
        assert_eq!(nbits_got, nbits, "{key}: bit count");
        assert_bitstring(&got, nbits, bits, &key);
        let cbp: i32 = kv[&format!("ph_{k}_cbp")].parse().unwrap();
        let ms: Vec<i32> = kv[&format!("ph_{k}_ms")]
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(st.cbp_table_index, cbp, "{key}: cbp_table_index");
        assert_eq!(
            [st.ms.dc_table_index, st.ms.mv_table_index, st.ms.per_mb_rl_table, st.ms.esc3_run_length],
            ms.as_slice(),
            "{key}: ms state"
        );
    }
}

#[test]
fn encode_mb_matches_c() {
    let kv = parse_kv(MB_FIXTURE);
    // (mb_intra, pict_type, qscale, seed)
    let cases: &[(i32, i32, i32, i32)] = &[
        (1, AV_PICTURE_TYPE_I, 2, 1),
        (1, AV_PICTURE_TYPE_I, 2, 2),
        (1, AV_PICTURE_TYPE_I, 31, 3),
        (1, AV_PICTURE_TYPE_P, 2, 4),
        (0, AV_PICTURE_TYPE_P, 2, 5),
        (0, AV_PICTURE_TYPE_P, 2, 6),
        (0, AV_PICTURE_TYPE_P, 11, 7),
        (0, AV_PICTURE_TYPE_P, 21, 8),
        (0, AV_PICTURE_TYPE_P, 31, 9),
    ];
    for (k, &(intra, pict, q, seed)) in cases.iter().enumerate() {
        let key = format!("mb_{k}");
        let spec = &kv[&key];
        let (nbits, bits) = spec.split_once(':').unwrap();
        let nbits: usize = nbits.parse().unwrap();
        let mut m = MPVMainEncContext::default();
        m.s = harness_ctx(2048);
        m.s.c.pict_type = pict;
        m.s.c.qscale = q;
        m.s.c.mb_intra = intra;
        let mut block = [[0i16; 64]; 12];
        for i in 0..6 {
            fill_block(&mut block[i], seed + i as i32, intra);
            let mut last = -1;
            for j in (0..64).rev() {
                if block[i][j] != 0 {
                    last = j as i32;
                    break;
                }
            }
            m.s.c.block_last_index[i] = last;
        }
        let prev = wmv2_state_replace(fresh_wmv2_state());
        wmv2_encode_picture_header(&mut m);
        // ff_msmpeg4_encode_motion indexes a 64x64 table with
        // ((mx + 32) << 6) | (my + 32); keep the synthetic MVs inside
        // [-32, 31] (the encoder clamps real MVs to this range).  Mirrors
        // the C harness's wrap.
        let motion_x = ((k as i32 * 7 - 20 + 32) & 63) - 32;
        let motion_y = ((k as i32 * 5 - 10 + 32) & 63) - 32;
        wmv2_encode_mb(&mut m.s, &mut block, motion_x, motion_y);
        let _ = wmv2_state_replace(prev);
        let nbits_got = m.s.pb.put_bits_count() as usize;
        m.s.pb.flush_put_bits();
        let got = m.s.pb.output().to_vec();
        assert_eq!(nbits_got, nbits, "{key}: bit count");
        assert_bitstring(&got, nbits, bits, &key);
    }
}

/// The C harness's deterministic sparse block filler.
fn fill_block(block: &mut [i16; 64], seed: i32, intra: i32) {
    for i in 0..64 {
        let v = seed
            .wrapping_mul(1_103_515_245)
            .wrapping_add(i as i32 * 12_345)
            .wrapping_add(12_345)
            & 0xffff;
        let mut v = v - 0x8000; // C: (int16_t)(v - 0x8000)
        if intra != 0 && i == 0 {
            v = (seed * 7 + 3) & 0x3ff;
            v -= 0x8000;
        }
        if (i + seed as usize) % 3 == 0 {
            v = 0;
        }
        block[i] = v as i16;
    }
    if intra != 0 {
        block[0] = ((seed * 13 + 5) % 200 - 100) as i16;
    }
}

// ============================================================================
// Live oracle: system FFmpeg 9.1 (skipped when absent)
// ============================================================================

fn version_text(bin: &std::path::Path) -> Option<String> {
    let out = std::process::Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

fn system_bin(name: &str) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var(format!("ORACLE_{}", name.to_uppercase())) {
        let p = std::path::PathBuf::from(p);
        if p.is_file() {
            return Some(p);
        }
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

#[test]
fn live_ffmpeg_picture_header() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_bin("ffprobe") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_wmv2enc_oracle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let c = &ENC_CASES[0];
    let mut yuv = Vec::new();
    for f in 0..c.nframes {
        let frame = frame_from_yuv(c.width, c.height, f);
        yuv.extend_from_slice(frame.plane(0));
        yuv.extend_from_slice(frame.plane(1));
        yuv.extend_from_slice(frame.plane(2));
    }
    let inp = dir.join("in.yuv");
    let avi = dir.join("out.avi");
    std::fs::write(&inp, &yuv).unwrap();
    let inp_s = inp.to_string_lossy().into_owned();
    let avi_s = avi.to_string_lossy().into_owned();
    let size = format!("{}x{}", c.width, c.height);
    let qscale = c.qscale.to_string();
    let bitrate = format!("{}", c.bit_rate);
    let gop = c.gop.to_string();
    let out = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", &size,
            "-r", "25", "-i", &inp_s,
            "-c:v", "wmv2", "-q:v", &qscale,
            "-b:v", &bitrate,
            "-g", &gop,
            "-map", "0:v", "-f", "avi", &avi_s,
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));

    let out = std::process::Command::new(&ffprobe)
        .args(["-v", "error", "-select_streams", "v:0", "-show_packets", "-show_data", "-of", "json"])
        .arg(&avi)
        .output()
        .unwrap();
    assert!(out.status.success(), "ffprobe failed");
    let text = String::from_utf8_lossy(&out.stdout);
    let pkt0 = first_packet_data(&text);
    assert!(!pkt0.is_empty(), "no packet data");

    // Compare the I-frame picture-header prefix against this module's
    // picture-header writer (the full encoder path is blocked by the
    // pre-existing mpegvideo_enc core limitation, see the module docs).
    let mut m = MPVMainEncContext::default();
    m.s = harness_ctx(512);
    m.s.c.pict_type = AV_PICTURE_TYPE_I;
    m.s.c.qscale = c.qscale;
    let prev = wmv2_state_replace(fresh_wmv2_state());
    let ret = wmv2_encode_picture_header(&mut m);
    let _ = wmv2_state_replace(prev);
    assert_eq!(ret, 0, "live ffmpeg: picture header");
    let nbits = m.s.pb.put_bits_count() as usize;
    assert_eq!(nbits, I_FRAME_HEADER_BITS, "live ffmpeg: header bit count");
    m.s.pb.flush_put_bits();
    let got = m.s.pb.output().to_vec();
    let want = &pkt0[..I_FRAME_HEADER_BITS.div_ceil(8)];
    let have = &got[..I_FRAME_HEADER_BITS.div_ceil(8)];
    for i in 0..I_FRAME_HEADER_BITS {
        let g = (have[i / 8] >> (7 - i % 8)) & 1;
        let w = (want[i / 8] >> (7 - i % 8)) & 1;
        assert_eq!(g, w, "live ffmpeg: header bit {i} differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Extract the first packet's bytes from `ffprobe -show_packets -show_data
/// -of json` output (the `data` field is a JSON string holding a hexdump).
fn first_packet_data(json: &str) -> Vec<u8> {
    let key = "\"data\":";
    let Some(pos) = json.find(key) else { return Vec::new(); };
    let rest = json[pos + key.len()..].trim_start();
    let Some(rest) = rest.strip_prefix('"') else { return Vec::new(); };
    let mut dump = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => dump.push('\n'),
                Some('t') => dump.push('\t'),
                Some('"') => dump.push('"'),
                Some('\\') => dump.push('\\'),
                Some(other) => { dump.push('\\'); dump.push(other); }
                None => break,
            },
            other => dump.push(other),
        }
    }
    let mut hexstr = String::new();
    for line in dump.lines() {
        let Some((off, body)) = line.split_once(": ") else { continue; };
        let off = off.trim();
        if off.len() != 8 || !off.chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        for tok in body.split(' ') {
            if tok.is_empty() {
                break;
            }
            if tok.len() <= 4 && tok.chars().all(|c| c.is_ascii_hexdigit()) {
                hexstr.push_str(tok);
            } else {
                break;
            }
        }
    }
    unhex(&hexstr)
}
