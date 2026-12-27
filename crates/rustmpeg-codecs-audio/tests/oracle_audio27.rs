//! DCA extension (DTS-HD MA / XLL and DTS Express / LBR) oracle tests.
//!
//! Every fixture is a synthetic DTS-HD MA / DTS Express elementary stream
//! built bit-exactly from the release/9.1 syntax (dca_xll.c / dca_lbr.c /
//! dca_exss.c). The reference PCM was produced by the system ffmpeg 9.1
//! (`-cpuflags 0`) decoding the same stream; the assertion is SAMPLE-EXACT
//! (maximum absolute difference 0 for every sample of every channel).
//!
//! Fixtures live in `tests/dca_ext/`; packets are hex lines, references are
//! raw little-endian samples (s32 / s16 / f32 interleaved).

use std::fs;
use std::path::PathBuf;

use rustmpeg_codecs_audio::dca::DcaDecoder;
use rustmpeg_codecs_audio::dca_exss::{ff_dca_exss_parse, DcaExssParser};
use rustmpeg_codecs_audio::dca_lbr::DcaLbrDecoder;
use rustmpeg_codecs_audio::dca_xll::DcaXllDecoder;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DTS;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{
    AVPacket, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32P,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("dca_ext")
        .join(name)
}

fn read_fixture(name: &str) -> Vec<u8> {
    fs::read(fixture(name)).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

fn packets(name: &str) -> Vec<Vec<u8>> {
    let hex = fs::read_to_string(fixture(&format!("{name}_pkts.hex")))
        .unwrap_or_else(|e| panic!("read {name}_pkts.hex: {e}"));
    hex.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            (0..l.len())
                .step_by(2)
                .filter_map(|i| u8::from_str_radix(l.get(i..i + 2)?, 16).ok())
                .collect()
        })
        .collect()
}

fn ref_bytes(name: &str, ext: &str) -> Vec<u8> {
    read_fixture(&format!("{name}_ref.{ext}"))
}

fn parse_exss(data: &[u8]) -> rustmpeg_codecs_audio::dca_exss::DcaExssAsset {
    let mut exss = DcaExssParser::default();
    let ret = ff_dca_exss_parse(&mut exss, data, data.len());
    assert_eq!(ret, 0, "EXSS parse");
    exss.assets[0].clone()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn i16s(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Decode one XLL packet and return per-channel planar int32 samples.
fn decode_xll(data: &[u8]) -> (Vec<Vec<i32>>, i32, i32) {
    let asset = parse_exss(data);
    let mut dec = DcaXllDecoder::new();
    let ret = dec.parse(data, &asset);
    assert_eq!(ret, 0, "XLL parse");
    let frame = dec.filter_frame().expect("XLL filter_frame");
    let nch = frame.channels as usize;
    let ns = frame.nb_samples as usize;
    assert!(
        frame.format == AV_SAMPLE_FMT_S32P || frame.format == AV_SAMPLE_FMT_S16P,
        "format {}",
        frame.format
    );
    let mut out = vec![Vec::new(); nch];
    for ch in 0..nch {
        let plane = frame.plane(ch);
        if frame.format == AV_SAMPLE_FMT_S32P {
            out[ch] = i32s(plane);
        } else {
            out[ch] = i16s(plane).into_iter().map(|v| v as i32).collect();
        }
        assert_eq!(out[ch].len(), ns);
    }
    (out, frame.format, frame.sample_rate)
}

fn check_xll_s32(name: &str, nch: usize) {
    let pkts = packets(name);
    assert_eq!(pkts.len(), 1, "{name}: one packet");
    let (got, format, rate) = decode_xll(&pkts[0]);
    assert_eq!(format, AV_SAMPLE_FMT_S32P, "{name}: format");
    let want = i32s(&ref_bytes(name, "s32"));
    let ns = got[0].len();
    assert_eq!(ns * nch, want.len(), "{name}: sample count");
    let mut maxerr = 0i64;
    for i in 0..ns {
        for ch in 0..nch {
            let e = (got[ch][i] as i64 - want[nch * i + ch] as i64).abs();
            maxerr = maxerr.max(e);
        }
    }
    eprintln!("{name}: samples/ch={ns} nch={nch} rate={rate} maxerr={maxerr}");
    assert_eq!(maxerr, 0, "{name}: not sample-exact");
}

fn check_xll_s16(name: &str, nch: usize) {
    let pkts = packets(name);
    let (got, format, rate) = decode_xll(&pkts[0]);
    assert_eq!(format, AV_SAMPLE_FMT_S16P, "{name}: format");
    let want = i16s(&ref_bytes(name, "s16"));
    let ns = got[0].len();
    assert_eq!(ns * nch, want.len(), "{name}: sample count");
    let mut maxerr = 0i64;
    for i in 0..ns {
        for ch in 0..nch {
            let e = (got[ch][i] as i64 - want[nch * i + ch] as i64).abs();
            maxerr = maxerr.max(e);
        }
    }
    eprintln!("{name}: samples/ch={ns} nch={nch} rate={rate} maxerr={maxerr}");
    assert_eq!(maxerr, 0, "{name}: not sample-exact");
}

/// Decode one LBR packet and return per-channel planar float samples.
fn decode_lbr(data: &[u8]) -> (Vec<Vec<f32>>, i32, i32) {
    let asset = parse_exss(data);
    let mut dec = DcaLbrDecoder::new();
    let ret = dec.parse(data, &asset);
    assert_eq!(ret, 0, "LBR parse");
    let frame = dec.filter_frame().expect("LBR filter_frame");
    let nch = frame.channels as usize;
    let ns = frame.nb_samples as usize;
    assert_eq!(frame.format, AV_SAMPLE_FMT_FLTP, "LBR format");
    let mut out = vec![Vec::new(); nch];
    for ch in 0..nch {
        out[ch] = f32s(frame.plane(ch));
        assert_eq!(out[ch].len(), ns);
    }
    (out, frame.format, frame.sample_rate)
}

fn check_lbr(name: &str, nch: usize) {
    let pkts = packets(name);
    let (got, _format, rate) = decode_lbr(&pkts[0]);
    let want = f32s(&ref_bytes(name, "f32"));
    let ns = got[0].len();
    assert_eq!(ns * nch, want.len(), "{name}: sample count");
    let mut maxerr = 0f32;
    for i in 0..ns {
        for ch in 0..nch {
            let e = (got[ch][i] - want[nch * i + ch]).abs();
            maxerr = maxerr.max(e);
        }
    }
    eprintln!("{name}: samples/ch={ns} nch={nch} rate={rate} maxerr={maxerr:e}");
    assert_eq!(maxerr, 0.0, "{name}: not sample-exact");
}

#[test]
fn xll_stereo24() {
    check_xll_s32("xll_stereo24", 2);
}

#[test]
fn xll_mono16() {
    check_xll_s16("xll_mono16", 1);
}

#[test]
fn xll_51_24() {
    check_xll_s32("xll_51_24", 6);
}

#[test]
fn xll_stereo96() {
    // Two frequency bands -> assemble_freq_bands polyphase synthesis.
    check_xll_s32("xll_stereo96", 2);
}

#[test]
fn xll_rice_pred_decor() {
    // Rice entropy coding + adaptive prediction + pairwise decorrelation.
    check_xll_s32("xll_rice_pred_decor", 2);
}

#[test]
fn lbr_mono() {
    check_lbr("lbr_mono", 1);
}

#[test]
fn lbr_stereo() {
    check_lbr("lbr_stereo", 2);
}

#[test]
fn lbr_mono_lfe() {
    check_lbr("lbr_mono_lfe", 2);
}

/// Feed a whole EXSS packet to the integrated `DcaDecoder`.
fn decode_dca_e2e(data: &[u8]) -> rustmpeg_util::AVFrame {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_DTS);
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(0x60F);
    let mut d = DcaDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(data))).unwrap();
    d.receive_frame().unwrap()
}

#[test]
fn xll_stereo24_e2e() {
    // End-to-end: EXSS packet -> DcaDecoder -> S32P planes.
    let pkts = packets("xll_stereo24");
    let frame = decode_dca_e2e(&pkts[0]);
    assert_eq!(frame.format, AV_SAMPLE_FMT_S32P);
    let want = i32s(&ref_bytes("xll_stereo24", "s32"));
    let nch = frame.channels as usize;
    let ns = frame.nb_samples as usize;
    assert_eq!(nch, 2);
    assert_eq!(ns * nch, want.len());
    let mut maxerr = 0i64;
    for i in 0..ns {
        for ch in 0..nch {
            let g = i32s(frame.plane(ch))[i];
            maxerr = maxerr.max((g as i64 - want[nch * i + ch] as i64).abs());
        }
    }
    eprintln!("xll_stereo24_e2e: maxerr={maxerr}");
    assert_eq!(maxerr, 0, "xll_stereo24_e2e: not sample-exact");
}

#[test]
fn lbr_mono_e2e() {
    // End-to-end: EXSS packet -> DcaDecoder -> FLTP planes.
    let pkts = packets("lbr_mono");
    let frame = decode_dca_e2e(&pkts[0]);
    assert_eq!(frame.format, AV_SAMPLE_FMT_FLTP);
    let want = f32s(&ref_bytes("lbr_mono", "f32"));
    let nch = frame.channels as usize;
    let ns = frame.nb_samples as usize;
    assert_eq!(nch, 1);
    assert_eq!(ns * nch, want.len());
    let mut maxerr = 0f32;
    for i in 0..ns {
        for ch in 0..nch {
            let g = f32s(frame.plane(ch))[i];
            maxerr = maxerr.max((g - want[nch * i + ch]).abs());
        }
    }
    eprintln!("lbr_mono_e2e: maxerr={maxerr:e}");
    assert_eq!(maxerr, 0.0, "lbr_mono_e2e: not sample-exact");
}

#[test]
fn core_xll_residual_e2e() {
    // Core DTS frame + XLL residual_encode=0: combine_residual_frame adds
    // the core fixed samples to the (zero) XLL band data, so the output
    // must equal the core-only decode.
    let pkts = packets("core_xll_residual");
    assert_eq!(pkts.len(), 1);
    let frame = decode_dca_e2e(&pkts[0]);
    assert_eq!(frame.format, AV_SAMPLE_FMT_S32P);
    let want = i32s(&ref_bytes("core_xll_residual", "s32"));
    let nch = frame.channels as usize;
    let ns = frame.nb_samples as usize;
    assert_eq!(nch, 2);
    assert_eq!(ns * nch, want.len());
    let mut maxerr = 0i64;
    for i in 0..ns {
        for ch in 0..nch {
            let g = i32s(frame.plane(ch))[i];
            maxerr = maxerr.max((g as i64 - want[nch * i + ch] as i64).abs());
        }
    }
    eprintln!("core_xll_residual_e2e: samples/ch={ns} maxerr={maxerr}");
    assert_eq!(maxerr, 0, "core_xll_residual_e2e: not sample-exact");
}

#[test]
fn xll_garbage_never_panic() {
    // Truncated / corrupted XLL packets must never panic.
    let pkts = packets("xll_stereo24");
    let p = &pkts[0];
    for len in 1..p.len() {
        let asset = parse_exss(p);
        let mut dec = DcaXllDecoder::new();
        let _ = dec.parse(&p[..len], &asset);
        let _ = dec.filter_frame();
    }
    let mut seed = 0x9e37_79b9u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        seed
    };
    for _ in 0..300 {
        let mut v = p.clone();
        let pos = (rnd() as usize) % v.len();
        v[pos] ^= 1 << ((rnd() as usize) % 8);
        let asset = parse_exss(p);
        let mut dec = DcaXllDecoder::new();
        let _ = dec.parse(&v, &asset);
        let _ = dec.filter_frame();
    }
}

#[test]
fn lbr_garbage_never_panic() {
    let pkts = packets("lbr_mono");
    let p = &pkts[0];
    for len in 1..p.len() {
        let asset = parse_exss(p);
        let mut dec = DcaLbrDecoder::new();
        let _ = dec.parse(&p[..len], &asset);
        let _ = dec.filter_frame();
    }
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        seed
    };
    for _ in 0..300 {
        let mut v = p.clone();
        let pos = (rnd() as usize) % v.len();
        v[pos] ^= 1 << ((rnd() as usize) % 8);
        let asset = parse_exss(p);
        let mut dec = DcaLbrDecoder::new();
        let _ = dec.parse(&v, &asset);
        let _ = dec.filter_frame();
    }
}
