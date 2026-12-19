//! Batch 20 oracle tests: Cook parser (`cook_parser.c`), FTR parser
//! (`ftr_parser.c`) and AAC LATM parser (`latm_parser.c`).
//!
//! * Cook: `real/ra_cook.rm` packet payloads and the `ffmpeg 9.1 -cpuflags 0`
//!   f32 reference already embedded for the Cook decoder. The parser is a
//!   pass-through that derives `duration = AV_RB16(extradata + 4) / channels`
//!   (1024 here); every parsed packet is decoded and compared sample-exactly.
//! * FTR: the ADTS AAC fixtures assembled like the RealMedia muxer (one ADTS
//!   subframe per channel group) and their `ffmpeg 9.1 -cpuflags 0` f32
//!   references. The parser must re-split the concatenated stream into the
//!   original packets for every chunking; decoded samples must match exactly.
//! * LATM: LOAS/LATM streams muxed by `ffmpeg 9.1` (`-f latm`) from lavfi
//!   sine sources. `ffprobe -show_entries packet=size` is the packet-boundary
//!   oracle: the parser must reproduce every frame size for every chunking.
//!   The crate has no AAC-LATM decoder, so this entry verifies framing
//!   exactly (byte-identical packets) rather than decoded samples.
//!
//! Every fixture is embedded, so the tests never invoke ffmpeg.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_COOK, AV_CODEC_ID_FTR};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Parser};
use rustmpeg_codecs_audio::cook::CookDecoder;
use rustmpeg_codecs_audio::cook_parser::CookParser;
use rustmpeg_codecs_audio::ftr::FtrDecoder;
use rustmpeg_codecs_audio::ftr_parser::FtrParser;
use rustmpeg_codecs_audio::latm_parser::LatmParser;
use rustmpeg_util::AVPacket;

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

/// Split the length-prefixed packet fixture (`u32le len` + payload).
fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn assert_f32_exact(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    let mut max_err = 0f32;
    let mut max_i = 0usize;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite at {i}");
        let e = (a - b).abs();
        if e > max_err {
            max_err = e;
            max_i = i;
        }
    }
    assert_eq!(
        max_err, 0.0,
        "{label}: max error {max_err} at {max_i}: got {} want {}",
        got[max_i], want[max_i]
    );
}

/// Drive a parser over `data` with `chunk`-sized inputs (`0` = whole buffer)
/// and collect the emitted packets.
fn drive<P: Parser>(parser: &mut P, data: &[u8], chunk: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let n = match chunk {
            0 => data.len() - pos,
            c => c.min(data.len() - pos),
        };
        let (consumed, pkt) = parser.parse(&data[pos..pos + n]).unwrap();
        let emitted = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        pos += consumed;
        if consumed == 0 && !emitted {
            break;
        }
    }
    loop {
        let (consumed, pkt) = parser.parse(&[]).unwrap();
        let emitted = pkt.is_some();
        if let Some(pkt) = pkt {
            out.push(pkt.data().to_vec());
        }
        if consumed == 0 && !emitted {
            break;
        }
    }
    out
}

/* ---------------------------------- Cook --------------------------------- */

const COOK_BLOCK_ALIGN: i32 = 186;
const COOK_RATE: i32 = 44100;

fn cook_decoder() -> CookDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_COOK);
    par.extradata = load("cook", "extradata.bin");
    par.sample_rate = COOK_RATE;
    par.block_align = COOK_BLOCK_ALIGN;
    par.ch_layout.nb_channels = 2;
    let mut d = CookDecoder::new();
    d.open(&par).unwrap();
    d
}

#[test]
fn cook_parser_passes_packets_and_sets_duration() {
    let extradata = load("cook", "extradata.bin");
    let pkts = packets(&load("cook", "pkts.bin"));
    let mut p = CookParser::new().with_stream_info(&extradata, 2);
    assert_eq!(p.duration(), 0);
    for pkt in &pkts {
        let (consumed, out) = p.parse(pkt).unwrap();
        assert_eq!(consumed, pkt.len());
        assert_eq!(out.unwrap().data(), &pkt[..]);
        // AV_RB16(extradata + 4) / channels = 2048 / 2.
        assert_eq!(p.duration(), 1024);
    }
    // No splitting: one call over the whole stream returns everything.
    let all: Vec<u8> = pkts.concat();
    let (consumed, out) = p.parse(&all).unwrap();
    assert_eq!(consumed, all.len());
    assert_eq!(out.unwrap().data(), &all[..]);
}

#[test]
fn cook_parser_output_decodes_sample_exact() {
    let extradata = load("cook", "extradata.bin");
    let pkts = packets(&load("cook", "pkts.bin"));
    let want = f32s(&load("cook", "ref.f32"));

    let mut p = CookParser::new().with_stream_info(&extradata, 2);
    let parsed: Vec<Vec<u8>> = pkts
        .iter()
        .map(|pkt| p.parse(pkt).unwrap().1.unwrap().data().to_vec())
        .collect();
    assert_eq!(parsed, pkts);

    let mut d = cook_decoder();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); 2];
    for pkt in &parsed {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        while let Ok(f) = d.receive_frame() {
            assert_eq!(f.nb_samples, 1024);
            for (ch, plane) in planes.iter_mut().enumerate() {
                plane.extend(f32s(f.plane(ch)));
            }
        }
    }
    d.send_packet(None).unwrap();

    let frames = planes[0].len();
    assert_eq!(frames * 2, want.len(), "cook reference sample count");
    let mut inter = Vec::with_capacity(want.len());
    for i in 0..frames {
        inter.push(planes[0][i]);
        inter.push(planes[1][i]);
    }
    assert_f32_exact(&inter, &want, "cook parser");
}

#[test]
fn cook_parser_truncation_never_panics() {
    let extradata = load("cook", "extradata.bin");
    let pkts = packets(&load("cook", "pkts.bin"));
    for pkt in pkts.iter().take(8) {
        for cut in (0..=pkt.len()).step_by(17) {
            let mut p = CookParser::new().with_stream_info(&extradata, 2);
            let _ = p.parse(&pkt[..cut]);
            let _ = p.parse(&[]);
        }
    }
    // Degenerate stream info.
    for channels in [-3, -1, 0, 1, 2, i32::MAX, i32::MIN] {
        for extradata in [&b""[..], &b"1234567"[..], &b"12345678"[..]] {
            let mut p = CookParser::new().with_stream_info(extradata, channels);
            for pkt in pkts.iter().take(2) {
                let _ = p.parse(pkt);
            }
        }
    }
}

/* ----------------------------------- FTR --------------------------------- */

fn ftr_decoder(channels: i32) -> FtrDecoder {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_FTR);
    par.ch_layout.nb_channels = channels;
    let mut d = FtrDecoder::new();
    d.open(&par).unwrap();
    d
}

fn decode_ftr(pkts: &[Vec<u8>], channels: usize) -> Vec<Vec<f32>> {
    let mut d = ftr_decoder(i32::try_from(channels).unwrap());
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for p in pkts {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 1024);
        assert_eq!(usize::try_from(f.channels).unwrap(), channels);
        for (ch, plane) in planes.iter_mut().enumerate() {
            plane.extend(f32s(f.plane(ch)));
        }
    }
    let _ = d.send_packet(None);
    planes
}

#[test]
fn ftr_parser_resplits_stream_exactly() {
    for (fixture, channels) in [
        ("mono_pkts.bin", 1i32),
        ("stereo_pkts.bin", 2),
        ("stsub_pkts.bin", 2),
    ] {
        let pkts = packets(&load("ftr", fixture));
        let stream: Vec<u8> = pkts.concat();
        for chunk in [0usize, 1, 2, 5, 7, 16, 31, 64, 333] {
            let mut p = FtrParser::new().with_channels(channels);
            let got = drive(&mut p, &stream, chunk);
            assert_eq!(got, pkts, "{fixture}: packets with chunk {chunk}");
        }
    }
}

#[test]
fn ftr_parser_output_decodes_sample_exact() {
    for (fixture, refs, channels) in [
        ("mono_pkts.bin", &["mono_ref0.f32"][..], 1usize),
        (
            "stereo_pkts.bin",
            &["stereo_ref0.f32", "stereo_ref1.f32"][..],
            2,
        ),
        (
            "stsub_pkts.bin",
            &["stsub_ref0.f32", "stsub_ref1.f32"][..],
            2,
        ),
    ] {
        let pkts = packets(&load("ftr", fixture));
        let stream: Vec<u8> = pkts.concat();
        let mut p = FtrParser::new().with_channels(channels as i32);
        let parsed = drive(&mut p, &stream, 37);
        assert_eq!(parsed, pkts, "{fixture}: parsed packets");
        let got = decode_ftr(&parsed, channels);
        for (ch, name) in refs.iter().enumerate() {
            let want = f32s(&load("ftr", name));
            assert_f32_exact(&got[ch], &want, &format!("ftr {fixture} ch{ch}"));
        }
    }
}

#[test]
fn ftr_parser_complete_frames_passes_through() {
    let pkts = packets(&load("ftr", "mono_pkts.bin"));
    let mut p = FtrParser::new().with_channels(1).with_complete_frames(true);
    for pkt in &pkts {
        let (consumed, out) = p.parse(pkt).unwrap();
        assert_eq!(consumed, pkt.len());
        assert_eq!(out.unwrap().data(), &pkt[..]);
    }
    assert_eq!(p.duration(), 0);
    assert_eq!(p.key_frame(), 0);
}

#[test]
fn ftr_parser_truncation_never_panics() {
    let pkts = packets(&load("ftr", "stereo_pkts.bin"));
    let stream: Vec<u8> = pkts.concat();
    for cut in (0..=stream.len()).step_by(23) {
        let mut p = FtrParser::new().with_channels(2);
        let _ = drive(&mut p, &stream[..cut], 1);
    }
    // Channel-count degenerates and garbage.
    for channels in [-2, -1, 0, 1, 2, 7, i32::MAX] {
        let mut p = FtrParser::new().with_channels(channels);
        let _ = p.parse(&stream);
        let _ = p.parse(&[]);
    }
    let mut p = FtrParser::new().with_channels(2);
    let mut x = 0x1234_5678u32;
    for len in 0..400usize {
        let junk: Vec<u8> = (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect();
        let _ = p.parse(&junk);
    }
}

/* ---------------------------------- LATM --------------------------------- */

fn latm_sizes(text: &str) -> Vec<usize> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}

#[test]
fn latm_packet_boundaries_match_ffmpeg_9_1() {
    for (name, sizes) in [
        ("mono.latm", include_str!("latm/mono.sizes")),
        ("stereo.latm", include_str!("latm/stereo.sizes")),
    ] {
        let data = load("latm", name);
        let want = latm_sizes(sizes);
        assert!(!want.is_empty());
        for chunk in [0usize, 1, 2, 3, 7, 16, 31, 64, 257] {
            let mut p = LatmParser::new();
            let got = drive(&mut p, &data, chunk);
            let got_sizes: Vec<usize> = got.iter().map(Vec::len).collect();
            assert_eq!(got_sizes, want, "{name}: frame sizes with chunk {chunk}");
            assert_eq!(got.concat(), data, "{name}: bytes with chunk {chunk}");
        }
    }
}

#[test]
fn latm_complete_frames_passes_through() {
    let data = load("latm", "mono.latm");
    let mut p = LatmParser::new().with_complete_frames(true);
    for chunk in [&data[..10], &data[10..100], &data[100..]] {
        let (consumed, pkt) = p.parse(chunk).unwrap();
        assert_eq!(consumed, chunk.len());
        assert_eq!(pkt.unwrap().data(), chunk);
    }
}

#[test]
fn latm_truncation_never_panics() {
    let data = load("latm", "mono.latm");
    for cut in (0..=data.len()).step_by(13) {
        let mut p = LatmParser::new();
        let _ = drive(&mut p, &data[..cut], 1);
    }
    // Every prefix fed one byte at a time.
    let mut p = LatmParser::new();
    for b in &data[..300] {
        let _ = p.parse(std::slice::from_ref(b));
    }
    // Garbage.
    let mut p = LatmParser::new();
    let mut x = 0x9e37_79b9u32;
    for len in 0..500usize {
        let junk: Vec<u8> = (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect();
        let _ = p.parse(&junk);
    }
}
