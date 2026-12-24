//! Batch 22 oracle tests: CRI HCA decoder (`hcadec.c`).
//!
//! Fixtures under `tests/hca/`:
//! - `extradata.bin` - the HCA header as built by the `hca` demuxer
//!   (`file[0..data_offset]` plus 10 zero key/subkey bytes)
//! - `packets.idx` - u32 LE packet lengths
//! - `packets.bin` - concatenated HCA frames (one 512-byte frame per packet)
//! - `ref.f32` - interleaved f32 LE output of system FFmpeg 9.1:
//!   `ffmpeg -cpuflags 0 -i sample.hca -f f32le -c:a pcm_f32le`
//! - `info.txt` - `<channels> <packets> <samples per channel> <sample_rate>`
//!
//! The decoder output must match the reference bit-exactly (max error 0)
//! for every frame. `sample.hca` is the public test sample from
//! RuolinZheng08/FastHCADecoder (HCA 2.0, stereo 48 kHz, intensity stereo,
//! cipher type 0).

use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_codecs_audio::dcaenc::DcaEncoder;
use rustmpeg_codecs_audio::hca::HcaDecoder;
use rustmpeg_codecs_audio::mlpenc::MlpEncoder;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32};

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

struct Info {
    channels: usize,
    packets: usize,
    samples: usize,
    sample_rate: i32,
}

fn info() -> Info {
    let text = String::from_utf8(load("hca", "info.txt")).unwrap();
    let mut it = text.split_whitespace();
    Info {
        channels: it.next().unwrap().parse().unwrap(),
        packets: it.next().unwrap().parse().unwrap(),
        samples: it.next().unwrap().parse().unwrap(),
        sample_rate: it.next().unwrap().parse().unwrap(),
    }
}

fn ch_layout(channels: usize) -> ChannelLayout {
    let mask = match channels {
        1 => 0x4,
        2 => 0x3,
        6 => 0x60f,
        _ => 0,
    };
    ChannelLayout {
        mask,
        nb_channels: channels as i32,
    }
}

fn decode_hca(with_extradata: bool, inband_packet: bool) -> Vec<Vec<f32>> {
    let info = info();
    let extradata = load("hca", "extradata.bin");
    let idx = load("hca", "packets.idx");
    let packets_bin = load("hca", "packets.bin");

    let mut par = AVCodecParameters::default();
    if with_extradata {
        par.extradata = extradata.clone();
    }
    par.sample_rate = info.sample_rate;
    par.ch_layout = ch_layout(info.channels);

    let mut dec = HcaDecoder::new();
    dec.open(&par).expect("open");

    let mut out: Vec<Vec<f32>> = vec![Vec::new(); info.channels];

    let push_frame = |frame: &rustmpeg_util::AVFrame, out: &mut Vec<Vec<f32>>| {
        let n = frame.nb_samples as usize;
        for (ch, plane) in out.iter_mut().enumerate() {
            let bytes = frame.plane(ch);
            plane.extend(
                bytes[..n * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
    };

    let mut pos = 0usize;
    let mut packet_index = 0usize;
    for len in idx.chunks_exact(4) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let payload = &packets_bin[pos..pos + len];
        pos += len;
        let combined;
        let data: &[u8] = if inband_packet && packet_index == 0 {
            let hdr_len = extradata.len() - 10;
            combined = [&extradata[..hdr_len], payload].concat();
            &combined
        } else {
            payload
        };
        let pkt = AVPacket::new(data);
        dec.send_packet(Some(&pkt)).expect("send_packet");
        while let Ok(frame) = dec.receive_frame() {
            push_frame(&frame, &mut out);
        }
        packet_index += 1;
    }
    dec.send_packet(None).expect("flush");
    while let Ok(frame) = dec.receive_frame() {
        push_frame(&frame, &mut out);
    }
    assert_eq!(out[0].len(), info.samples);
    out
}

fn compare_to_ref(got: &[Vec<f32>], label: &str) {
    let info = info();
    let ref_bytes = load("hca", "ref.f32");
    let ref_f: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n = info.samples;
    assert_eq!(got.len(), info.channels);
    for ch in 0..info.channels {
        assert_eq!(got[ch].len(), n, "{label}: ch {ch} sample count");
    }
    let mut max_err = 0.0f32;
    let mut nbit = 0usize;
    let mut first_bad: Option<(usize, usize)> = None;
    for i in 0..n {
        for ch in 0..info.channels {
            let a = got[ch][i];
            let b = ref_f[i * info.channels + ch];
            if a.to_bits() != b.to_bits() {
                if first_bad.is_none() {
                    first_bad = Some((i, ch));
                }
                nbit += 1;
                max_err = max_err.max((a - b).abs());
            }
        }
    }
    if let Some((i, ch)) = first_bad {
        panic!(
            "{label}: {nbit} of {} samples differ, max error {:e}, first at sample {i} ch {ch}: got {:?} want {:?}",
            n * info.channels,
            max_err,
            got[ch][i],
            ref_f[i * info.channels + ch]
        );
    }
    assert_eq!(max_err, 0.0, "{label}: max error");
}

#[test]
fn hca_matches_ffmpeg_9_1() {
    let info = info();
    assert_eq!(info.channels, 2);
    assert_eq!(info.packets, 393);
    let got = decode_hca(true, false);
    compare_to_ref(&got, "hca");
    println!(
        "hca: {} frames, {} samples/channel, {} values, max error 0",
        info.packets, info.samples, info.samples * info.channels
    );
}

#[test]
fn hca_inband_header_matches_ffmpeg_9_1() {
    let got = decode_hca(false, true);
    compare_to_ref(&got, "hca in-band header");
}

fn decode_hca_variant(extradata_name: &str, packets_name: Option<&str>) -> Vec<Vec<f32>> {
    let info = info();
    let extradata = load("hca", extradata_name);
    let packets_bin = match packets_name {
        Some(n) => load("hca", n),
        None => load("hca", "packets.bin"),
    };
    let idx = load("hca", "packets.idx");
    let var_text = String::from_utf8(load("hca", "info_variants.txt")).unwrap();
    let v: Vec<i64> = var_text.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let npackets = v[0] as usize;
    assert_eq!(v[1] as usize, info.channels);
    assert_eq!(v[2] as i32, info.sample_rate);

    let mut par = AVCodecParameters::default();
    par.extradata = extradata;
    par.sample_rate = info.sample_rate;
    par.ch_layout = ch_layout(info.channels);
    let mut dec = HcaDecoder::new();
    dec.open(&par).expect("open");
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); info.channels];
    let mut pos = 0usize;
    for len in idx.chunks_exact(4).take(npackets) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let pkt = AVPacket::new(&packets_bin[pos..pos + len]);
        pos += len;
        dec.send_packet(Some(&pkt)).expect("send");
        while let Ok(frame) = dec.receive_frame() {
            let n = frame.nb_samples as usize;
            for (ch, plane) in out.iter_mut().enumerate() {
                let bytes = frame.plane(ch);
                plane.extend(
                    bytes[..n * 4]
                        .chunks_exact(4)
                        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
                );
            }
        }
    }
    dec.send_packet(None).expect("flush");
    while let Ok(frame) = dec.receive_frame() {
        let n = frame.nb_samples as usize;
        for (ch, plane) in out.iter_mut().enumerate() {
            let bytes = frame.plane(ch);
            plane.extend(
                bytes[..n * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
    }
    out
}

fn compare_variant_ref(name: &str, got: &[Vec<f32>]) {
    let info = info();
    let ref_bytes = load("hca", name);
    let ref_f: Vec<f32> = ref_bytes
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let n = ref_f.len() / info.channels;
    assert_eq!(got[0].len(), n, "{name}: sample count");
    let mut nbit = 0usize;
    let mut max_err = 0f32;
    for i in 0..n {
        for ch in 0..info.channels {
            let a = got[ch][i];
            let b = ref_f[i * info.channels + ch];
            if a.to_bits() != b.to_bits() {
                nbit += 1;
                max_err = max_err.max((a - b).abs());
            }
        }
    }
    assert_eq!(nbit, 0, "{name}: {nbit} samples differ, max error {max_err:e}");
    assert_eq!(max_err, 0.0);
}

#[test]
fn hca_variants_match_ffmpeg_9_1() {
    let got = decode_hca_variant("extradata_ath1.bin", None);
    compare_variant_ref("ref_ath1.f32", &got);
    println!("hca_ath1: {} samples/channel, max error 0", got[0].len());

    let got = decode_hca_variant("extradata_hfr.bin", None);
    compare_variant_ref("ref_hfr.f32", &got);
    println!("hca_hfr: {} samples/channel, max error 0", got[0].len());

    let got = decode_hca_variant("extradata_ciph56.bin", Some("packets_ciph56.bin"));
    compare_variant_ref("ref_ciph56.f32", &got);
    println!("hca_ciph56: {} samples/channel, max error 0", got[0].len());
}

#[test]
fn hca_truncation_never_panics() {
    let extradata = load("hca", "extradata.bin");
    let packets_bin = load("hca", "packets.bin");
    let idx = load("hca", "packets.idx");
    let info = info();

    let mut par = AVCodecParameters::default();
    par.extradata = extradata.clone();
    par.sample_rate = info.sample_rate;
    par.ch_layout = ch_layout(info.channels);

    // Truncate / corrupt the first few packets at many lengths.
    let mut pos = 0usize;
    for len in idx.chunks_exact(4).take(4) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let pkt = packets_bin[pos..pos + len].to_vec();
        pos += len;
        for cut in (0..=len).step_by(13) {
            let mut dec = HcaDecoder::new();
            if dec.open(&par).is_ok() {
                let p = AVPacket::new(&pkt[..cut]);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
                let _ = dec.send_packet(None);
                let _ = dec.receive_frame();
            }
        }
        for bit in [0usize, 1, 7, 15, 31, 63, 127, 255] {
            let mut data = pkt.clone();
            let li = data.len();
            data[bit % li] ^= 1 << (bit % 8);
            let mut dec = HcaDecoder::new();
            if dec.open(&par).is_ok() {
                let p = AVPacket::new(&data);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
            }
        }
    }

    // Truncated / malformed extradata and channel layouts.
    for elen in [0usize, 1, 8, 35, 36, 37, 50, 96, 105, 106, 200] {
        for &(ch, sr) in &[
            (0i32, 48000i32),
            (-1, 48000),
            (1, 48000),
            (2, 48000),
            (2, -1),
            (2, 0),
            (2, i32::MAX),
            (3, 48000),
            (6, 44100),
            (7, 48000),
            (8, 48000),
            (16, 48000),
            (17, 48000),
        ] {
            let mut par = AVCodecParameters::default();
            par.extradata = extradata[..elen.min(extradata.len())].to_vec();
            par.sample_rate = sr;
            par.ch_layout = ChannelLayout {
                mask: 0x3,
                nb_channels: ch,
            };
            let mut dec = HcaDecoder::new();
            if dec.open(&par).is_ok() {
                let p = AVPacket::new(&packets_bin[..packets_bin.len().min(512)]);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
            }
        }
    }

    // Random garbage bytes as packets (with and without valid extradata).
    let mut x = 0x9e37_79b9u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for trial in 0..500 {
        let len = (rnd() % 1100) as usize;
        let data: Vec<u8> = (0..len).map(|_| (rnd() >> 16) as u8).collect();
        let mut dec = HcaDecoder::new();
        let mut par = AVCodecParameters::default();
        par.sample_rate = 48000;
        par.ch_layout = ch_layout(info.channels);
        if trial % 2 == 0 {
            par.extradata = extradata.clone();
        }
        if dec.open(&par).is_ok() {
            for _ in 0..2 {
                let p = AVPacket::new(&data);
                let _ = dec.send_packet(Some(&p));
                let _ = dec.receive_frame();
            }
            let _ = dec.send_packet(None);
            let _ = dec.receive_frame();
        }
    }

    // In-band header with truncated/garbage headers must not panic.
    for cut in (0..=106).step_by(7) {
        let mut data = extradata[..cut.min(extradata.len())].to_vec();
        data.extend_from_slice(&packets_bin[..512]);
        let mut dec = HcaDecoder::new();
        let mut par = AVCodecParameters::default();
        par.sample_rate = 48000;
        par.ch_layout = ch_layout(2);
        if dec.open(&par).is_ok() {
            let p = AVPacket::new(&data);
            let _ = dec.send_packet(Some(&p));
            let _ = dec.receive_frame();
        }
    }

    // receive_frame semantics.
    let mut dec = HcaDecoder::new();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EAGAIN);
    dec.send_packet(None).unwrap();
    assert_eq!(dec.receive_frame().unwrap_err(), AVERROR_EOF);
}

// ---------------------------------------------------------------------------
// DCA encoder
// ---------------------------------------------------------------------------

fn dca_info() -> (usize, i32, i64, usize, usize, usize, usize) {
    let text = String::from_utf8(load("dcaenc", "info.txt")).unwrap();
    let v: Vec<i64> = text.split_whitespace().map(|x| x.parse().unwrap()).collect();
    (v[0] as usize, v[1] as i32, v[2], v[3] as usize, v[4] as usize, v[5] as usize, v[6] as usize)
}

fn s32_frame(samples: &[i32], channels: usize, nb_samples: usize) -> AVFrame {
    let bytes: Vec<u8> = samples[..nb_samples * channels]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect();
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S32;
    f.nb_samples = nb_samples as i32;
    f.channels = channels as i32;
    f.sample_rate = 48000;
    f.linesize[0] = bytes.len() as i32;
    f.buf[0] = Some(AVBuffer::from_bytes(&bytes));
    f
}

fn dca_params(channels: usize, sample_rate: i32, bit_rate: i64) -> AVCodecParameters {
    let mut par = AVCodecParameters::default();
    par.format = AV_SAMPLE_FMT_S32;
    par.ch_layout = ch_layout(channels);
    par.sample_rate = sample_rate;
    par.bit_rate = bit_rate;
    par
}

fn encode_dca(adpcm: bool, ref_len: usize) -> Vec<u8> {
    let (channels, sample_rate, bit_rate, frame_size, frames, _, _) = dca_info();
    let input = load("dcaenc", "in.s32");
    let samples: Vec<i32> = input
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(samples.len(), channels * frame_size * frames);

    let mut enc = DcaEncoder::new();
    enc.set_adpcm_mode(adpcm);
    enc.open(&dca_params(channels, sample_rate, bit_rate)).expect("open");
    assert_eq!(enc.frame_size(), 1884);
    assert_eq!(enc.frame_samples(), 512);

    let mut out = Vec::new();
    for i in 0..frames {
        let start = i * frame_size * channels;
        let f = s32_frame(&samples[start..], channels, frame_size);
        enc.send_frame(Some(&f)).expect("send_frame");
        let pkt = enc.receive_packet().expect("receive_packet");
        assert_eq!(pkt.data().len(), 1884, "frame {i} size");
        out.extend_from_slice(pkt.data());
    }
    enc.send_frame(None).expect("flush");
    assert!(enc.receive_packet().is_err());
    assert_eq!(out.len(), ref_len);
    out
}

#[test]
fn dca_encoder_matches_ffmpeg_9_1() {
    let (_, _, _, _, frames, ref_len, _) = dca_info();
    let got = encode_dca(false, ref_len);
    let want = load("dcaenc", "ref.dts");
    if got != want {
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
            panic!(
                "dca encoder differs at byte {i} (frame {}): got {:02x} want {:02x}",
                i / 1884,
                got[i],
                want[i]
            );
        }
        panic!("dca encoder length differs: {} vs {}", got.len(), want.len());
    }
    assert_eq!(frames, 8);
    println!("dca: {frames} frames, {ref_len} bytes, max error 0");
}

#[test]
fn dca_encoder_adpcm_matches_ffmpeg_9_1() {
    let (_, _, _, _, _, _, ref_adpcm_len) = dca_info();
    let got = encode_dca(true, ref_adpcm_len);
    let want = load("dcaenc", "ref_adpcm.dts");
    if got != want {
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
            panic!(
                "dca adpcm encoder differs at byte {i} (frame {}): got {:02x} want {:02x}",
                i / 1884,
                got[i],
                want[i]
            );
        }
        panic!("dca adpcm encoder length differs: {} vs {}", got.len(), want.len());
    }
    println!("dca_adpcm: 8 frames, {ref_adpcm_len} bytes, max error 0");
}

#[test]
fn dca_encoder_5_1_matches_ffmpeg_9_1() {
    let text = String::from_utf8(load("dcaenc", "info51.txt")).unwrap();
    let v: Vec<i64> = text.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let channels = v[0] as usize;
    let sample_rate = v[1] as i32;
    let bit_rate = v[2];
    let frame_size = v[3] as usize;
    let nframes = v[4] as usize;
    let ref_len = v[5] as usize;
    assert_eq!((channels, sample_rate, frame_size), (6, 48000, 512));

    let input = load("dcaenc", "in51.s32");
    let samples: Vec<i32> = input
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(samples.len(), channels * frame_size * nframes);

    let mut enc = DcaEncoder::new();
    enc.open(&dca_params(channels, sample_rate, bit_rate)).expect("open");
    assert_eq!(enc.frame_size(), 1884);
    let mut out = Vec::new();
    for i in 0..nframes {
        let start = i * frame_size * channels;
        let f = s32_frame(&samples[start..], channels, frame_size);
        enc.send_frame(Some(&f)).expect("send_frame");
        let pkt = enc.receive_packet().expect("receive_packet");
        assert_eq!(pkt.data().len(), 1884, "frame {i} size");
        out.extend_from_slice(pkt.data());
    }
    enc.send_frame(None).expect("flush");
    assert!(enc.receive_packet().is_err());
    let want = load("dcaenc", "ref51.dts");
    assert_eq!(out.len(), ref_len);
    if out != want {
        if let Some(i) = out.iter().zip(&want).position(|(a, b)| a != b) {
            panic!(
                "dca 5.1 encoder differs at byte {i} (frame {}): got {:02x} want {:02x}",
                i / 1884,
                out[i],
                want[i]
            );
        }
        panic!("dca 5.1 encoder length differs");
    }
    println!("dca_5.1: {nframes} frames, {ref_len} bytes, max error 0");
}

#[test]
fn dca_encoder_truncation_never_panics() {
    // Invalid parameters must fail cleanly, not panic.
    for &(fmt, ch, sr, br) in &[
        (-1i32, 2, 48000, 1411200i64),
        (AV_SAMPLE_FMT_S32, 0, 48000, 1411200),
        (AV_SAMPLE_FMT_S32, 3, 48000, 1411200),
        (AV_SAMPLE_FMT_S32, 7, 48000, 1411200),
        (AV_SAMPLE_FMT_S32, 2, 0, 1411200),
        (AV_SAMPLE_FMT_S32, 2, 12345, 1411200),
        (AV_SAMPLE_FMT_S32, 2, 48000, 0),
        (AV_SAMPLE_FMT_S32, 2, 48000, 32000),
        (AV_SAMPLE_FMT_S32, 2, 48000, 3840000),
        (AV_SAMPLE_FMT_S32, 2, 48000, -1),
    ] {
        let mut par = dca_params(ch.max(0) as usize, sr, br);
        par.format = fmt;
        par.ch_layout.nb_channels = ch;
        let mut enc = DcaEncoder::new();
        let _ = enc.open(&par);
    }

    // Short / oversized frames and random garbage samples never panic.
    let mut x = 0x1234_5678u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for trial in 0..40 {
        let channels = [1usize, 2, 4, 5, 6][trial % 5];
        let mut par = dca_params(channels, 48000, 1411200);
        // Sometimes a bit rate that selects a different size.
        par.bit_rate = [32000i64, 192000, 768000, 1411200, 1536000, 3840000][trial % 6];
        let mut enc = DcaEncoder::new();
        if enc.open(&par).is_err() {
            continue;
        }
        for n in [0usize, 1, 7, 511, 512] {
            let samples: Vec<i32> = (0..n * channels).map(|_| rnd() as i32).collect();
            let f = s32_frame(&samples, channels, n);
            let _ = enc.send_frame(Some(&f));
            let _ = enc.receive_packet();
        }
        let _ = enc.send_frame(None);
        let _ = enc.receive_packet();
    }

    // Oversized frame (513 samples) is rejected.
    let mut par = dca_params(2, 48000, 1411200);
    par.ch_layout = ch_layout(2);
    let mut enc = DcaEncoder::new();
    enc.open(&par).unwrap();
    let samples = vec![0i32; 513 * 2];
    let f = s32_frame(&samples, 2, 513);
    assert!(enc.send_frame(Some(&f)).is_err());
}

// ---------------------------------------------------------------------------
// MLP encoder
// ---------------------------------------------------------------------------

fn mlp_info() -> (usize, i32, usize, usize, usize, usize) {
    let text = String::from_utf8(load("mlpenc", "info.txt")).unwrap();
    let v: Vec<i64> = text.split_whitespace().map(|x| x.parse().unwrap()).collect();
    (
        v[0] as usize,
        v[1] as i32,
        v[2] as usize,
        v[3] as usize,
        v[4] as usize,
        v[5] as usize,
    )
}

fn mlp_params(channels: usize, sample_rate: i32, fmt: i32) -> AVCodecParameters {
    let mut par = AVCodecParameters::default();
    par.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_MLP;
    par.format = fmt;
    par.sample_rate = sample_rate;
    par.ch_layout = ChannelLayout {
        mask: match channels {
            1 => 0x4,
            2 => 0x3,
            6 => 0x60f,
            _ => 0,
        },
        nb_channels: channels as i32,
    };
    par
}

fn s16p_frame(samples: &[i16], channels: usize, nb_samples: usize) -> AVFrame {
    let mut f = AVFrame::new();
    f.format = AV_SAMPLE_FMT_S16P;
    f.nb_samples = nb_samples as i32;
    f.channels = channels as i32;
    f.sample_rate = 48000;
    for ch in 0..channels {
        let mut bytes = Vec::with_capacity(nb_samples * 2);
        for i in 0..nb_samples {
            let v = samples[i * channels + ch];
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        f.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
        f.linesize[ch] = bytes.len() as i32;
    }
    f
}

fn parse_mlp_packets() -> Vec<Vec<u8>> {
    let idx = load("mlpenc", "packets.idx");
    let bin = load("mlpenc", "packets.bin");
    let mut out = Vec::new();
    let mut pos = 0usize;
    for len in idx.chunks_exact(4) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        out.push(bin[pos..pos + len].to_vec());
        pos += len;
    }
    out
}

#[test]
fn mlp_encoder_matches_ffmpeg_9_1() {
    let (channels, sample_rate, frame_size, nframes, npackets, total_bytes) = mlp_info();
    let input = load("mlpenc", "in.s16");
    let samples: Vec<i16> = input
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(samples.len(), channels * frame_size * nframes);

    let mut enc = MlpEncoder::new();
    enc.open(&mlp_params(channels, sample_rate, AV_SAMPLE_FMT_S16P))
        .expect("open");
    assert_eq!(enc.frame_size(), frame_size as i32);
    assert_eq!(enc.num_substreams(), 1);

    let mut got: Vec<Vec<u8>> = Vec::new();
    for i in 0..nframes {
        let f = s16p_frame(&samples[i * frame_size * channels..], channels, frame_size);
        enc.send_frame(Some(&f)).expect("send_frame");
        while let Ok(pkt) = enc.receive_packet() {
            got.push(pkt.data().to_vec());
        }
    }
    enc.send_frame(None).expect("flush");
    while let Ok(pkt) = enc.receive_packet() {
        got.push(pkt.data().to_vec());
    }

    let want = parse_mlp_packets();
    assert_eq!(want.len(), npackets);
    let total_got: usize = got.iter().map(Vec::len).sum();
    if total_got != total_bytes || got.len() != npackets {
        panic!(
            "mlp total mismatch: got {} packets / {} bytes, want {} packets / {} bytes; sizes {:?}",
            got.len(),
            total_got,
            npackets,
            total_bytes,
            got.iter().map(Vec::len).collect::<Vec<_>>()
        );
    }
    assert_eq!(total_got, total_bytes);
    assert_eq!(got.len(), want.len(), "packet count");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            let j = g.iter().zip(w).position(|(a, b)| a != b).unwrap_or(g.len().min(w.len()));
            panic!(
                "mlp packet {i} differs at byte {j}: got {:?} want {:?}",
                g.get(j),
                w.get(j)
            );
        }
    }
    println!(
        "mlp: {} packets, {} bytes, max error 0",
        got.len(),
        total_got
    );
}

#[test]
fn mlp_encoder_truncation_never_panics() {
    // Invalid parameters.
    for &(fmt, ch, sr) in &[
        (-1i32, 2usize, 48000i32),
        (rustmpeg_util::AV_SAMPLE_FMT_FLTP, 2, 48000),
        (AV_SAMPLE_FMT_S16P, 0, 48000),
        (AV_SAMPLE_FMT_S16P, 9, 48000),
        (AV_SAMPLE_FMT_S16P, 2, 44101),
        (AV_SAMPLE_FMT_S16P, 2, 0),
        (AV_SAMPLE_FMT_S16P, 2, -48000),
        (AV_SAMPLE_FMT_S16P, 2, i32::MAX),
    ] {
        let mut enc = MlpEncoder::new();
        let _ = enc.open(&mlp_params(ch, sr, fmt));
    }

    // Random garbage frames, short frames, flushing twice.
    let mut x = 0x1234_5678u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for trial in 0..6 {
        let channels = [1usize, 2, 6][trial % 3];
        let frame_size = [40usize, 80][trial % 2];
        let sr = if trial % 2 == 0 { 48000 } else { 44100 };
        let mut enc = MlpEncoder::new();
        let _ = enc.open(&mlp_params(channels, sr, AV_SAMPLE_FMT_S16P));
        for _ in 0..20 {
            let n = (rnd() as usize) % (frame_size + 1);
            let samples: Vec<i16> = (0..n * channels).map(|_| rnd() as i16).collect();
            let f = s16p_frame(&samples, channels, n);
            let _ = enc.send_frame(Some(&f));
            let _ = enc.receive_packet();
        }
        let _ = enc.send_frame(None);
        let _ = enc.receive_packet();
        let _ = enc.send_frame(None);
        let _ = enc.receive_packet();
    }

    // receive_packet semantics before any input.
    let mut enc = MlpEncoder::new();
    enc.open(&mlp_params(2, 48000, AV_SAMPLE_FMT_S16P)).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
    enc.send_frame(None).unwrap();
    assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
}

#[test]
fn truehd_encoder_matches_ffmpeg_9_1() {
    let text = String::from_utf8(load("mlpenc", "info_thd.txt")).unwrap();
    let v: Vec<i64> = text.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let channels = v[0] as usize;
    let sample_rate = v[1] as i32;
    let frame_size = v[2] as usize;
    let nframes = v[3] as usize;
    let npackets = v[4] as usize;
    let total_bytes = v[5] as usize;
    assert_eq!((channels, sample_rate, frame_size), (6, 48000, 40));

    let input = load("mlpenc", "in_thd.s32");
    let samples: Vec<i32> = input
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(samples.len(), channels * frame_size * nframes);

    let mut par = mlp_params(channels, sample_rate, rustmpeg_util::AV_SAMPLE_FMT_S32P);
    par.codec_id = rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEHD;
    let mut enc = MlpEncoder::new();
    enc.open(&par).expect("open");
    assert_eq!(enc.frame_size(), frame_size as i32);
    assert_eq!(enc.num_substreams(), 2);
    assert_eq!(enc.codec_id(), rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEHD);
    assert_eq!(enc.name(), "truehd");

    let mut got: Vec<Vec<u8>> = Vec::new();
    for i in 0..nframes {
        let base = i * frame_size * channels;
        let mut f = AVFrame::new();
        f.format = rustmpeg_util::AV_SAMPLE_FMT_S32P;
        f.nb_samples = frame_size as i32;
        f.channels = channels as i32;
        f.sample_rate = sample_rate;
        for ch in 0..channels {
            let mut bytes = Vec::with_capacity(frame_size * 4);
            for j in 0..frame_size {
                bytes.extend_from_slice(&samples[base + j * channels + ch].to_le_bytes());
            }
            f.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
            f.linesize[ch] = bytes.len() as i32;
        }
        enc.send_frame(Some(&f)).expect("send_frame");
        while let Ok(pkt) = enc.receive_packet() {
            got.push(pkt.data().to_vec());
        }
    }
    enc.send_frame(None).expect("flush");
    while let Ok(pkt) = enc.receive_packet() {
        got.push(pkt.data().to_vec());
    }

    let idx = load("mlpenc", "packets_thd.idx");
    let bin = load("mlpenc", "packets_thd.bin");
    let mut want: Vec<Vec<u8>> = Vec::new();
    let mut pos = 0usize;
    for len in idx.chunks_exact(4) {
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        want.push(bin[pos..pos + len].to_vec());
        pos += len;
    }
    assert_eq!(want.len(), npackets);
    assert_eq!(got.len(), want.len(), "packet count");
    let total_got: usize = got.iter().map(Vec::len).sum();
    assert_eq!(total_got, total_bytes);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            let j = g.iter().zip(w).position(|(a, b)| a != b).unwrap_or(g.len().min(w.len()));
            panic!(
                "truehd packet {i} differs at byte {j}: got {:?} want {:?}",
                g.get(j),
                w.get(j)
            );
        }
    }
    println!(
        "truehd: {} packets, {} bytes, max error 0",
        got.len(),
        total_got
    );
}
