//! Oracle tests for the Opus decoder against system FFmpeg 9.1 output.
//!
//! Fixtures under `tests/opus/<name>/`:
//! - `extradata.bin` - the OpusHead packet (what the ogg demuxer hands the decoder)
//! - `packets.idx` - u32 LE packet lengths
//! - `packets.bin` - concatenated packet payloads
//! - `ref.f32` - interleaved f32 LE reference decoded by FFmpeg 9.1 with
//!   `-cpuflags 0 -flags2 +skip_manual` (scalar C paths, no trimming)
//! - `info.txt` - `<channels> <packets> <samples per channel>`
//!
//! The decoder output must match the reference bit-exactly (max error 0).

use std::path::{Path, PathBuf};

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::opus::OpusDecoder;
use rustmpeg_codec_core::codec_par::ChannelLayout;
use rustmpeg_util::{AVFrame, AVPacket};

fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("opus")
        .join(name)
}

fn read(name: &str, file: &str) -> Vec<u8> {
    std::fs::read(fixture_dir(name).join(file))
        .unwrap_or_else(|e| panic!("missing fixture {name}/{file}: {e}"))
}

fn plane_f32(frame: &AVFrame, ch: usize, n: usize) -> Vec<f32> {
    let bytes = frame.plane(ch);
    bytes[..n * 4]
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn decode_fixture(name: &str) -> (Vec<Vec<f32>>, Vec<u8>) {
    decode_fixture_opt(name, true)
}

fn decode_fixture_opt(name: &str, with_extradata: bool) -> (Vec<Vec<f32>>, Vec<u8>) {
    let extradata = if with_extradata {
        read(name, "extradata.bin")
    } else {
        Vec::new()
    };
    let idx = read(name, "packets.idx");
    let packets_bin = read(name, "packets.bin");
    let info = String::from_utf8(read(name, "info.txt")).unwrap();
    let mut it = info.split_whitespace();
    let channels: i32 = it.next().unwrap().parse().unwrap();
    let _npackets: usize = it.next().unwrap().parse().unwrap();
    let _nsamples: usize = it.next().unwrap().parse().unwrap();

    let mut par = AVCodecParameters::default();
    par.extradata = extradata;
    par.ch_layout = if channels == 1 {
        ChannelLayout::from_mask(0x4)
    } else {
        ChannelLayout::from_mask(0x3)
    };
    par.sample_rate = 48000;

    let mut dec = OpusDecoder::new();
    dec.open(&par).expect("open");

    let mut out: Vec<Vec<f32>> = vec![Vec::new(); channels as usize];

    let mut push_frame = |frame: &AVFrame, out: &mut Vec<Vec<f32>>| {
        let n = frame.nb_samples as usize;
        for (ch, plane) in out.iter_mut().enumerate().take(channels as usize) {
            plane.extend(plane_f32(frame, ch, n));
        }
    };

    let mut pos = 0usize;
    for len in idx.chunks_exact(4) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let pkt = AVPacket::new(&packets_bin[pos..pos + len]);
        pos += len;
        dec.send_packet(Some(&pkt)).expect("send_packet");
        while let Ok(frame) = dec.receive_frame() {
            push_frame(&frame, &mut out);
        }
    }
    dec.send_packet(None).expect("flush");
    while let Ok(frame) = dec.receive_frame() {
        push_frame(&frame, &mut out);
    }

    (out, read(name, "ref.f32"))
}

fn compare(name: &str) -> (usize, usize, f32) {
    let (got, ref_bytes) = decode_fixture(name);
    let channels = got.len();
    let ref_f: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n = ref_f.len() / channels;
    assert_eq!(
        got[0].len(),
        n,
        "{name}: sample count mismatch (got {}, want {n})",
        got[0].len()
    );

    let mut max_err = 0f32;
    let mut nbit = 0usize;
    let mut first_bad: Option<usize> = None;
    for i in 0..n {
        for ch in 0..channels {
            let a = got[ch][i];
            let b = ref_f[i * channels + ch];
            if a.to_bits() != b.to_bits() {
                if first_bad.is_none() {
                    first_bad = Some(i * channels + ch);
                }
                nbit += 1;
                max_err = max_err.max((a - b).abs());
            }
        }
    }
    if let Some(fb) = first_bad {
        let i = fb / channels;
        let ch = fb % channels;
        panic!(
            "{name}: {} of {} samples differ, max error {:e}, first at sample {i} ch {ch}: got {:?} want {:?}",
            nbit, n * channels, max_err, got[ch][i], ref_f[i * channels + ch]
        );
    }
    (n, n * channels, max_err)
}

macro_rules! oracle_test {
    ($test:ident, $name:expr) => {
        #[test]
        fn $test() {
            let (nsamples, nvals, max_err) = compare($name);
            println!("{}: {nsamples} samples/channel, {nvals} values, max error {max_err}", $name);
            assert_eq!(max_err, 0.0);
        }
    };
}

oracle_test!(oracle_silk_nb_20, "silk_nb_20");
oracle_test!(oracle_silk_mb_20, "silk_mb_20");
oracle_test!(oracle_silk_wb_20, "silk_wb_20");
oracle_test!(oracle_hybrid_20, "hybrid_20");
oracle_test!(oracle_celt_fb_20, "celt_fb_20");
oracle_test!(oracle_celt_ld_10, "celt_ld_10");
oracle_test!(oracle_silk_10ms, "silk_10ms");
oracle_test!(oracle_silk_60ms, "silk_60ms");
oracle_test!(oracle_fec_20, "fec_20");
oracle_test!(oracle_stereo_64, "stereo_64");
oracle_test!(oracle_stereo_24, "stereo_24");
oracle_test!(oracle_stereo_silk, "stereo_silk");
oracle_test!(oracle_celt_2p5ms, "celt_2p5ms");
oracle_test!(oracle_celt_5ms, "celt_5ms");
oracle_test!(oracle_silk_40ms, "silk_40ms");
oracle_test!(oracle_hybrid_10ms, "hybrid_10ms");
oracle_test!(oracle_hybrid_60ms, "hybrid_60ms");
oracle_test!(oracle_lbrr_fec, "lbrr_fec");
oracle_test!(oracle_lbrr_fec_60, "lbrr_fec_60");
oracle_test!(oracle_surround_51, "surround_51");
oracle_test!(oracle_surround_51_silk, "surround_51_silk");
oracle_test!(oracle_long_celt, "long_celt");
oracle_test!(oracle_vbr_celt, "vbr_celt");

/// Feed truncated and bit-flipped packets: the decoder must never panic.
#[test]
fn never_panics_on_truncation() {
    let names = [
        "silk_nb_20",
        "hybrid_20",
        "celt_fb_20",
        "stereo_64",
        "surround_51",
        "lbrr_fec",
        "celt_2p5ms",
    ];
    for name in names {
        let extradata = read(name, "extradata.bin");
        let packets_bin = read(name, "packets.bin");
        let idx = read(name, "packets.idx");
        let mut par = AVCodecParameters::default();
        par.extradata = extradata;
        par.ch_layout = ChannelLayout::from_mask(0x3);

        // truncate every packet at several lengths
        let mut pos = 0usize;
        for len in idx.chunks_exact(4).take(3) {
            let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
            let pkt = &packets_bin[pos..pos + len];
            pos += len;
            for cut in [0usize, 1, 2, 3, 5, 7, 11, len / 2, len.saturating_sub(1)] {
                let cut = cut.min(pkt.len());
                let mut dec = OpusDecoder::new();
                dec.open(&par).unwrap();
                let p = AVPacket::new(&pkt[..cut]);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
                let _ = dec.send_packet(None);
                let _ = dec.receive_frame();
            }
            // bit flips
            for bit in [0usize, 3, 7, 13, 29, 61] {
                let mut data = pkt.to_vec();
                if !data.is_empty() {
                    let li = data.len();
                    data[bit % li] ^= 1 << (bit % 8);
                }
                let mut dec = OpusDecoder::new();
                dec.open(&par).unwrap();
                let p = AVPacket::new(&data);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
            }
        }
    }
}

/// Random packets and random extradata: the decoder must never panic.
#[test]
fn never_panics_on_garbage() {
    let mut lcg = 0x1234_5678u32;
    let mut rnd = || {
        lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
        lcg
    };

    for trial in 0..2000 {
        let len = (rnd() % 1276) as usize;
        let data: Vec<u8> = (0..len).map(|_| (rnd() >> 16) as u8).collect();

        let mut par = AVCodecParameters::default();
        par.ch_layout = ChannelLayout::from_mask(0x3);
        if trial % 2 == 0 {
            // random extradata (rarely a valid header)
            let elen = (rnd() % 64) as usize;
            par.extradata = (0..elen).map(|_| (rnd() >> 8) as u8).collect();
            if par.extradata.len() >= 19 && trial % 4 == 0 {
                par.extradata[8] = 1; // version
                par.extradata[9] = 2; // channels
                par.extradata[18] = 0; // mapping family 0
            }
        }

        let mut dec = OpusDecoder::new();
        if dec.open(&par).is_ok() {
            // several packets in sequence exercise the carried state
            for _ in 0..3 {
                let p = AVPacket::new(&data);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
            }
            let _ = dec.send_packet(None);
            let _ = dec.receive_frame();
        }
    }
}

/// Without extradata the decoder falls back to `opus_default_extradata`
/// (mapping family 0, one stream): mono and stereo still decode identically.
#[test]
fn decodes_without_extradata() {
    for name in ["silk_nb_20", "stereo_64", "hybrid_20"] {
        let (got, ref_bytes) = decode_fixture_opt(name, false);
        let channels = got.len();
        let ref_f: Vec<f32> = ref_bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let n = ref_f.len() / channels;
        assert_eq!(got[0].len(), n, "{name}");
        for i in 0..n {
            for ch in 0..channels {
                assert_eq!(
                    got[ch][i].to_bits(),
                    ref_f[i * channels + ch].to_bits(),
                    "{name}: sample {i} ch {ch}"
                );
            }
        }
    }
}
