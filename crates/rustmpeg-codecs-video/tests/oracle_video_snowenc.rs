//! Oracle tests for `rustmpeg_codecs_video::snowenc` — the literal port of
//! `libavcodec/snowenc.c` (FFmpeg release/9.1).
//!
//! # Primary oracle
//!
//! The release/9.1 libavcodec `snow` encoder, driven through the public
//! avcodec API by a gcc-compiled C harness (`harness/enc_oracle.c`,
//! `gcc -O2 -fwrapv`, linked against the static
//! `/home/vscode/ffmpeg9-inst/lib/libavcodec.a` built with `--disable-asm`).
//! For each configuration the harness dumps every packet of a deterministic
//! frame sequence; the Rust [`SnowEncoder`] is driven with the identical
//! configuration and frame data and must produce **byte-identical**
//! packets.  This is the strongest possible oracle: upstream C, end to end
//! (range coder, header, block decision, motion estimation, DWT, quantiser,
//! subband writer).
//!
//! Fixtures live in `tests/oracle_video_snowenc/fixtures/enc_*.hex` (one
//! `pkt=<frame>:<hex>` line per packet).
//!
//! # Coverage
//!
//! yuv420p / yuv444p / yuv410p / gray, dwt97 / dwt53, lossless (q0),
//! q1/q2/q5/q31, gop 1/2/12, 4MV, QPEL, 4MV+QPEL, motion_est
//! zero/epzs/xone/iter, refs=2, dia_size=4, memc_only, no_bitstream,
//! me_cmp W53/W97.

use rustmpeg_codecs_video::snowenc::{SnowEncConfig, SnowEncoder, DWT_53, DWT_97};
use rustmpeg_util::pixfmt::{
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV410P, AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV444P,
};
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

const AV_CODEC_FLAG_QSCALE: i32 = 1 << 1;
const AV_CODEC_FLAG_4MV: i32 = 1 << 2;
const AV_CODEC_FLAG_QPEL: i32 = 1 << 4;
const FF_QP2LAMBDA: i32 = 118;

// ============================ fixtures ============================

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

/// Parse an `enc_*.hex` fixture into the packet list.
fn parse_enc_fixture(text: &str) -> Vec<Vec<u8>> {
    let mut pkts = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("pkt=") {
            let (_, hex) = rest.split_once(':').unwrap();
            pkts.push(unhex(hex));
        }
    }
    pkts
}

// ============================ cases ============================

struct EncCase {
    name: &'static str,
    width: usize,
    height: usize,
    qscale: i32,
    gop: i32,
    nframes: usize,
    pix_fmt: i32,
    pred: i32,
    motion_est: i32,
    flags: i32,
    bit_rate: i64,
    refs: i32,
    dia_size: i32,
    me_cmp: i32,
    fixture: &'static str,
}

macro_rules! case {
    ($name:literal, $w:expr, $h:expr, $q:expr, $gop:expr, $nf:expr, $pf:expr, $pred:expr,
     $me:expr, $flags:expr, $br:expr, $refs:expr, $dia:expr, $cmp:expr $(,)?) => {
        EncCase {
            name: $name,
            width: $w,
            height: $h,
            qscale: $q,
            gop: $gop,
            nframes: $nf,
            pix_fmt: $pf,
            pred: $pred,
            motion_est: $me,
            flags: $flags,
            bit_rate: $br,
            refs: $refs,
            dia_size: $dia,
            me_cmp: $cmp,
            fixture: include_str!(concat!("oracle_video_snowenc/fixtures/enc_", $name, ".hex")),
        }
    };
}

const ENC_CASES: &[EncCase] = &[
    case!("420_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_32_dwt53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_53, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_32_lossless", 32, 32, 0, 2, 2, AV_PIX_FMT_YUV420P, DWT_53, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("444_48", 48, 48, 2, 2, 3, AV_PIX_FMT_YUV444P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("gray_64", 64, 48, 2, 2, 3, AV_PIX_FMT_GRAY8, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("410_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV410P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("4mv_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_4MV, 200_000, 1, 0, 0),
    case!("qpel_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_QPEL, 200_000, 1, 0, 0),
    case!("iter_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 3, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("zero_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 0, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("xone_32", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 2, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("gop1_32", 32, 32, 2, 1, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("q31_32", 32, 32, 31, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("q5_32", 32, 32, 5, 12, 4, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_64", 64, 64, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("444_48_dwt53", 48, 48, 2, 2, 3, AV_PIX_FMT_YUV444P, DWT_53, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("gray_32", 32, 32, 2, 2, 3, AV_PIX_FMT_GRAY8, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("410_32_dwt53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV410P, DWT_53, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("4mv_32_dwt53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_53, 1, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_4MV, 200_000, 1, 0, 0),
    case!("qpel_32_dwt53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_53, 1, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_QPEL, 200_000, 1, 0, 0),
    case!("iter_32_dwt53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_53, 3, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_32_q1", 32, 32, 1, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_96", 96, 80, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 0),
    case!("420_32_4mv_iter", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 3, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_4MV, 200_000, 1, 0, 0),
    case!("420_32_4mv_qpel", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE | AV_CODEC_FLAG_4MV | AV_CODEC_FLAG_QPEL, 200_000, 1, 0, 0),
    case!("420_32_refs2", 32, 32, 2, 2, 4, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 2, 0, 0),
    case!("420_32_memc", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE | 0x100, 200_000, 1, 0, 0),
    case!("420_32_nobs", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE | 0x200, 200_000, 1, 0, 0),
    case!("420_32_dia", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 4, 0),
    case!("420_32_w53", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 11),
    case!("420_32_w97", 32, 32, 2, 2, 3, AV_PIX_FMT_YUV420P, DWT_97, 1, AV_CODEC_FLAG_QSCALE, 200_000, 1, 0, 12),
];

// ============================ frame generation ============================

/// The C harness's deterministic frame: luma `(x*4 + y*3 + f*11) & 0xff`,
/// chroma `(x*2 + y*5 + f*7 + p*50) & 0xff`.
fn frame_from_yuv(c: &EncCase, f: usize) -> AVFrame {
    let w = c.width;
    let h = c.height;
    let (cw, ch) = match c.pix_fmt {
        AV_PIX_FMT_YUV420P => ((w + 1) / 2, (h + 1) / 2),
        AV_PIX_FMT_YUV410P => ((w + 3) / 4, (h + 3) / 4),
        _ => (w, h),
    };
    let nb_planes = if c.pix_fmt == AV_PIX_FMT_GRAY8 { 1 } else { 3 };
    let mut y = vec![0u8; w * h];
    for yy in 0..h {
        for xx in 0..w {
            y[yy * w + xx] = ((xx * 4 + yy * 3 + f * 11) & 0xff) as u8;
        }
    }
    let mut frame = AVFrame::new();
    frame.format = c.pix_fmt;
    frame.width = w as i32;
    frame.height = h as i32;
    frame.buf[0] = Some(AVBuffer::from_bytes(&y));
    frame.linesize[0] = w as i32;
    if nb_planes > 1 {
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for yy in 0..ch {
            for xx in 0..cw {
                u[yy * cw + xx] = ((xx * 2 + yy * 5 + f * 7 + 50) & 0xff) as u8;
                v[yy * cw + xx] = ((xx * 2 + yy * 5 + f * 7 + 100) & 0xff) as u8;
            }
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v));
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
    }
    frame.pts = f as i64;
    frame.quality = c.qscale * FF_QP2LAMBDA;
    frame
}

fn encode_case(c: &EncCase) -> Vec<Vec<u8>> {
    let mut cfg = SnowEncConfig {
        width: c.width as i32,
        height: c.height as i32,
        pix_fmt: c.pix_fmt,
        gop_size: c.gop,
        bit_rate: c.bit_rate,
        flags: c.flags,
        global_quality: c.qscale * FF_QP2LAMBDA,
        refs: c.refs,
        dia_size: c.dia_size,
        me_cmp: c.me_cmp,
        me_sub_cmp: c.me_cmp,
        mb_cmp: c.me_cmp,
        time_base: AVRational::new(1, 25),
        framerate: AVRational::new(25, 1),
        pred: c.pred,
        motion_est: c.motion_est,
        memc_only: c.flags & 0x100 != 0,
        no_bitstream: c.flags & 0x200 != 0,
        intra_penalty: 0,
        iterative_dia_size: 0,
        scenechange_threshold: 0,
        ..Default::default()
    };
    cfg.flags = c.flags;
    let mut enc = SnowEncoder::new(&cfg).unwrap_or_else(|e| panic!("{}: open err {e}", c.name));
    let mut pkts = Vec::new();
    for f in 0..c.nframes {
        let frame = frame_from_yuv(c, f);
        let pkt = enc
            .encode_frame(&frame)
            .unwrap_or_else(|e| panic!("{}: frame {f} err {e}", c.name));
        pkts.push(pkt);
    }
    enc.encode_end();
    pkts
}

#[test]
fn encoder_matches_ffmpeg91_byte_exact() {
    for c in ENC_CASES {
        let want = parse_enc_fixture(c.fixture);
        let got = encode_case(c);
        assert_eq!(got.len(), want.len(), "{}: packet count", c.name);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.len(), w.len(), "{}: pkt {i} length (got {} want {})", c.name, g.len(), w.len());
            let first = g.iter().zip(w.iter()).position(|(a, b)| a != b);
            assert_eq!(first, None, "{}: pkt {i} first differing byte {:?}", c.name, first);
        }
    }
}
