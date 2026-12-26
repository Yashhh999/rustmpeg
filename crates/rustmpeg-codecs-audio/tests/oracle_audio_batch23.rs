//! Audio batch 23 oracle tests.
//!
//! Codecs/parsers covered (all literal ports of release/9.1 C sources):
//! * `libavcodec/eac3enc.c` + `libavcodec/eac3_data.c` -> [`Eac3Encoder`]
//! * `libavcodec/ac4_parser.c` -> [`Ac4Parser`]
//! * `libavcodec/opus/parser.c` -> [`OpusParser`]
//!
//! Encoder fixtures under `tests/eac3enc/<name>/`:
//! * `in.f32` - interleaved f32 LE input; `info.txt` is
//!   `<channels> <sample_rate> <bit_rate> <samples/ch> <packets> <bytes> <mask> <packet sizes...>`
//! * `ref.eac3` - output of system FFmpeg 9.1:
//!   `ffmpeg -f f32le -ar <sr> -ac <ch> -i in.f32 -c:a eac3 -b:a <br> -f eac3 ref.eac3`
//! Every produced packet must be byte-identical to the oracle packets.
//!
//! AC-4 parser fixtures under `tests/ac4/`:
//! * `clip-stereo.ac4`, `clip-51-real.ac4`, `audio_id_2ch_2997fps.ac4` and
//!   `clip-crc-bad.ac4`, `clip-gap-fail.ac4` are FATE suite samples
//!   (`fate-suite.ffmpeg.org/ac4/`).
//! * `<stem>.ref.idx` / `<stem>.ref.bin` hold the per-packet `size pos` and
//!   payload bytes of the FFmpeg 9.1 raw AC-4 demuxer (`ffprobe -f ac4
//!   -show_data -show_entries packet=size,pos:packet=data`) for the three
//!   valid streams. The parser output packets must be byte-identical.
//!
//! Opus parser fixtures under `tests/opus_parser/`:
//! * `pes.bin` / `pes.idx` - the MPEG-TS PES payload chunks of a 0.2 s Opus
//!   stream muxed by FFmpeg 9.1 (`-c:a libopus -b:a 64k -f mpegts`), i.e.
//!   exactly what the mpegts demuxer feeds to the Opus parser.
//! * `ref_packets.bin` / `ref_packets.idx` - packets and ffprobe
//!   `duration` (90 kHz timebase) produced by FFmpeg 9.1 from that TS stream;
//!   the parser must emit byte-identical Opus packets with the corresponding
//!   duration in 48 kHz ticks.

use rustmpeg_codec_core::avcodec::{avcodec_alloc_context3, AVCodecContext};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::parser::{
    av_parser_init, av_parser_parse2, AVCodecParser, AVCodecParserContext, ParserImpl,
    ParserRegistry, PARSER_FLAG_COMPLETE_FRAMES,
};
use rustmpeg_codec_core::traits::Encoder as _;
use rustmpeg_codecs_audio::ac4_parser::Ac4Parser;
use rustmpeg_codecs_audio::eac3enc::Eac3Encoder;
use rustmpeg_codecs_audio::opus_parser::OpusParser;
use rustmpeg_util::{
    AVBuffer, AVFrame, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S32, AVERROR_EOF,
};

fn load(dir: &str, name: &str) -> Vec<u8> {
    let path = format!("{}/tests/{dir}/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {path}: {e}"))
}

fn load_text(dir: &str, name: &str) -> String {
    String::from_utf8(load(dir, name)).expect("utf-8 fixture")
}

// ---------------------------------------------------------------------------
// E-AC-3 encoder
// ---------------------------------------------------------------------------

struct Eac3Info {
    channels: usize,
    sample_rate: i32,
    bit_rate: i64,
    samples: usize,
    packets: usize,
    total_bytes: usize,
    mask: u64,
    sizes: Vec<usize>,
}

fn eac3_info(name: &str) -> Eac3Info {
    let text = load_text("eac3enc", &format!("{name}/info.txt"));
    let v: Vec<i64> = text
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    assert!(v.len() >= 8, "{name}: bad info.txt");
    Eac3Info {
        channels: v[0] as usize,
        sample_rate: v[1] as i32,
        bit_rate: v[2],
        samples: v[3] as usize,
        packets: v[4] as usize,
        total_bytes: v[5] as usize,
        mask: v[6] as u64,
        sizes: v[7..].iter().map(|&x| x as usize).collect(),
    }
}

fn eac3_packet_size(pkt: &[u8]) -> usize {
    assert!(pkt.len() >= 4);
    assert_eq!(&pkt[..2], &[0x0b, 0x77]);
    // frmsiz is the low 11 bits of the 16 bits following the sync word.
    let nwords = u16::from_be_bytes([pkt[2], pkt[3]]) & 0x07ff;
    (nwords as usize + 1) * 2
}

fn encode_eac3(name: &str, info: &Eac3Info) -> Vec<Vec<u8>> {
    let input = load("eac3enc", &format!("{name}/in.f32"));
    let vals: Vec<f32> = input
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(vals.len(), info.channels * info.samples);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3);
    par.sample_rate = info.sample_rate;
    par.ch_layout = ChannelLayout::from_mask(info.mask);
    par.format = AV_SAMPLE_FMT_FLTP;
    par.bit_rate = info.bit_rate;

    let mut enc = Eac3Encoder::new();
    enc.open(&par).expect("eac3 open");
    assert_eq!(enc.codec_id(), AV_CODEC_ID_EAC3);
    assert_eq!(enc.name(), "eac3");
    let frame_samples = enc.frame_samples();
    assert!(frame_samples > 0);

    let mut pos = 0usize;
    while pos < info.samples {
        let take = (info.samples - pos).min(frame_samples);
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = take as i32;
        frame.channels = info.channels as i32;
        frame.sample_rate = info.sample_rate;
        for c in 0..info.channels {
            let by: Vec<u8> = (0..take)
                .flat_map(|i| vals[(pos + i) * info.channels + c].to_le_bytes())
                .collect();
            frame.buf[c] = Some(AVBuffer::from_bytes(&by));
        }
        enc.send_frame(Some(&frame)).expect("send_frame");
        pos += take;
    }
    enc.send_frame(None).expect("flush");

    let mut out = Vec::new();
    loop {
        match enc.receive_packet() {
            Ok(p) => out.push(p.data().to_vec()),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{name}: encoder error {e}"),
        }
    }
    out
}

fn check_eac3_fixture(name: &str) {
    let info = eac3_info(name);
    let refbytes = load("eac3enc", &format!("{name}/ref.eac3"));
    assert_eq!(refbytes.len(), info.total_bytes, "{name}: ref length");
    assert_eq!(info.sizes.len(), info.packets, "{name}: sizes count");

    let got = encode_eac3(name, &info);
    assert_eq!(got.len(), info.packets, "{name}: packet count");
    let mut pos = 0usize;
    for (i, pkt) in got.iter().enumerate() {
        assert_eq!(pkt.len(), info.sizes[i], "{name}: packet {i} size");
        assert_eq!(
            pkt.len(),
            eac3_packet_size(pkt),
            "{name}: packet {i} frmsiz field"
        );
        let want = &refbytes[pos..pos + pkt.len()];
        if pkt.as_slice() != want {
            if let Some(j) = pkt.iter().zip(want).position(|(a, b)| a != b) {
                panic!(
                    "{name}: packet {i} differs at byte {j}: got {:02x} want {:02x}",
                    pkt[j], want[j]
                );
            }
            panic!("{name}: packet {i} length differs");
        }
        pos += pkt.len();
    }
    assert_eq!(pos, refbytes.len());
    let total: usize = got.iter().map(Vec::len).sum();
    assert_eq!(total, info.total_bytes);
    println!(
        "{name}: {} packets, {} bytes, byte-identical, max error 0",
        got.len(),
        total
    );
}

#[test]
fn eac3_encoder_matches_ffmpeg_9_1() {
    for name in [
        "stereo_48k_192k",
        "stereo_48k_4000k_1blk",
        "mono_44100_96k",
        "surround51_48k_448k",
    ] {
        check_eac3_fixture(name);
    }
}

#[test]
fn eac3_encoder_truncation_never_panics() {
    // Invalid / unsupported parameters must fail cleanly.
    for &(fmt, ch, sr, br) in &[
        (AV_SAMPLE_FMT_S32, 2i32, 48000i32, 192000i64),
        (AV_SAMPLE_FMT_FLTP, 7, 48000, 192000),
        (AV_SAMPLE_FMT_FLTP, 9, 48000, 192000),
        (AV_SAMPLE_FMT_FLTP, 2, 12345, 192000),
        (AV_SAMPLE_FMT_FLTP, 2, 44101, 192000),
        (AV_SAMPLE_FMT_FLTP, 2, 96000, 192000),
        (AV_SAMPLE_FMT_FLTP, 2, 48000, 100),
        (AV_SAMPLE_FMT_FLTP, 2, 48000, 10_000_000),
        (AV_SAMPLE_FMT_FLTP, 2, 48000, -1),
    ] {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3);
        par.format = fmt;
        par.sample_rate = sr;
        par.ch_layout = if ch == 2 {
            ChannelLayout::from_mask(3)
        } else {
            ChannelLayout {
                mask: 0,
                nb_channels: ch,
            }
        };
        par.bit_rate = br;
        let mut enc = Eac3Encoder::new();
        let r = enc.open(&par);
        if br == -1 && ch == 2 && sr == 48000 && fmt == AV_SAMPLE_FMT_FLTP {
            assert!(r.is_ok(), "negative bit_rate falls back to default");
            continue;
        }
        assert!(r.is_err(), "params fmt={fmt} ch={ch} sr={sr} br={br}");
    }

    // Random garbage frames, short frames, flush ordering.
    let mut x = 0x1234_5678u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for trial in 0..24 {
        let channels = [1usize, 2, 4, 6][trial % 4];
        let sr = [48000i32, 44100, 32000][trial % 3];
        let br = [96000i64, 192000, 448000, 4000000][trial % 4];
        let mask = match channels {
            1 => 0x4u64,
            2 => 0x3,
            4 => 0x33,
            _ => 0x60f,
        };
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_EAC3);
        par.format = AV_SAMPLE_FMT_FLTP;
        par.sample_rate = sr;
        par.ch_layout = ChannelLayout::from_mask(mask);
        par.bit_rate = br;
        let mut enc = Eac3Encoder::new();
        if enc.open(&par).is_err() {
            continue;
        }
        for n in [0usize, 1, 7, 255, 256, 257, 1535, 1536, 2000] {
            let mut frame = AVFrame::new();
            frame.format = AV_SAMPLE_FMT_FLTP;
            frame.nb_samples = n as i32;
            frame.channels = channels as i32;
            frame.sample_rate = sr;
            for c in 0..channels {
                let plane: Vec<u8> = (0..n * 4).map(|_| rnd() as u8).collect();
                frame.buf[c] = Some(AVBuffer::from_bytes(&plane));
            }
            let _ = enc.send_frame(Some(&frame));
            for _ in 0..4 {
                if enc.receive_packet().is_err() {
                    break;
                }
            }
        }
        let _ = enc.send_frame(None);
        for _ in 0..8 {
            if enc.receive_packet().is_err() {
                break;
            }
        }
        // Sending after flush returns EOF.
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = 0;
        frame.channels = channels as i32;
        let _ = enc.send_frame(Some(&frame));
    }

    // Empty encoder defaults.
    let mut enc = Eac3Encoder::new();
    assert_eq!(enc.frame_size(), 0);
    assert_eq!(enc.frame_samples(), 0);
    assert_eq!(enc.sample_rate(), 0);
    assert_eq!(enc.receive_packet().unwrap_err(), rustmpeg_codec_core::traits::AVERROR_EAGAIN);
}

// ---------------------------------------------------------------------------
// AC-4 parser
// ---------------------------------------------------------------------------

struct Ac4Out {
    data: Vec<u8>,
    duration: i32,
    key_frame: i32,
    sample_rate: i32,
    pos: i64,
}

fn new_ac4_parser() -> (AVCodecParserContext, AVCodecContext) {
    let parser = AVCodecParser::new(&[AV_CODEC_ID_AC4], "ac4", || Box::new(Ac4Parser::new()));
    let mut reg = ParserRegistry::new();
    reg.register(parser);
    let s = av_parser_init(&reg, AV_CODEC_ID_AC4).expect("ac4 parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_AC4;
    (s, avctx)
}

fn ac4_ref(stem: &str) -> Vec<(usize, i64, Vec<u8>)> {
    let idx = load_text("ac4", &format!("{stem}.ref.idx"));
    let bin = load("ac4", &format!("{stem}.ref.bin"));
    let mut out = Vec::new();
    let mut pos = 0usize;
    for line in idx.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let size: usize = it.next().unwrap().parse().unwrap();
        let pktpos: i64 = it.next().unwrap().parse().unwrap();
        out.push((size, pktpos, bin[pos..pos + size].to_vec()));
        pos += size;
    }
    assert_eq!(pos, bin.len());
    out
}

fn feed_ac4(data: &[u8], chunk: usize, complete_frames: bool) -> Vec<Ac4Out> {
    let (mut s, mut avctx) = new_ac4_parser();
    let mut out: Vec<Ac4Out> = Vec::new();
    let record = |pkt: rustmpeg_util::AVPacket,
                      s: &AVCodecParserContext,
                      avctx: &AVCodecContext,
                      out: &mut Vec<Ac4Out>| {
        out.push(Ac4Out {
            data: pkt.data().to_vec(),
            duration: s.duration,
            key_frame: s.key_frame,
            sample_rate: avctx.sample_rate(),
            pos: s.frame_offset,
        });
    };
    if complete_frames {
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    }
    let chunk = chunk.max(1);
    let mut base = 0usize;
    while base < data.len() {
        let end = (base + chunk).min(data.len());
        let part = &data[base..end];
        let mut off = 0usize;
        let mut guard = 0;
        while off < part.len() {
            guard += 1;
            assert!(guard < 100_000, "ac4 parser stalled");
            let (idx, pkt) =
                av_parser_parse2(&mut s, &mut avctx, &part[off..], 0, 0, (base + off) as i64)
                    .expect("ac4 parse");
            let had = pkt.is_some();
            if let Some(p) = pkt {
                record(p, &s, &avctx, &mut out);
            }
            if idx > 0 {
                off += idx as usize;
            } else if !had {
                break;
            }
        }
        base = end;
    }
    for _ in 0..100 {
        let (idx, pkt) = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, data.len() as i64)
            .expect("ac4 flush");
        let had = pkt.is_some();
        if let Some(p) = pkt {
            record(p, &s, &avctx, &mut out);
        }
        if idx == 0 && !had {
            break;
        }
    }
    out
}

fn check_ac4_positive(stem: &str) {
    let data = load("ac4", &format!("{stem}.ac4"));
    let want = ac4_ref(stem);
    for chunk in [1usize, 7, 64, 257, 1024, data.len()] {
        let got = feed_ac4(&data, chunk, false);
        assert_eq!(got.len(), want.len(), "{stem}: packet count at chunk {chunk}");
        for (i, (g, (wsize, wpos, wdata))) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.data.len(), *wsize, "{stem}: packet {i} size chunk {chunk}");
            assert_eq!(
                g.data, *wdata,
                "{stem}: packet {i} payload differs from ffmpeg demuxer (chunk {chunk})"
            );
            assert_eq!(g.pos, *wpos, "{stem}: packet {i} pos chunk {chunk}");
            assert_eq!(g.sample_rate, 48000, "{stem}: sample_rate");
            assert!(
                g.key_frame == 0 || g.key_frame == 1,
                "{stem}: key_frame"
            );
            assert!(g.duration > 0, "{stem}: positive duration");
        }
    }

    // Exact metadata per FATE stream.
    let got = feed_ac4(&data, data.len(), false);
    match stem {
        "clip-stereo" | "clip-51-real" => {
            assert_eq!(
                got.iter().map(|p| p.duration).collect::<Vec<_>>(),
                vec![2048, 2048, 2048]
            );
            assert_eq!(
                got.iter().map(|p| p.key_frame).collect::<Vec<_>>(),
                vec![1, 1, 0]
            );
        }
        "audio_id_2ch_2997fps" => {
            assert_eq!(got.len(), 120);
            assert_eq!(got[0].duration, 1601);
            assert_eq!(got[1].duration, 1602);
            assert!(got.iter().all(|p| p.duration == 1601 || p.duration == 1602));
            assert_eq!(got[0].key_frame, 1);
            assert_eq!(got[1].key_frame, 0);
        }
        _ => {}
    }
    println!(
        "{stem}: {} packets byte-identical to ffmpeg 9.1 AC-4 demuxer output (all chunk sizes)",
        got.len()
    );
}

#[test]
fn ac4_parser_matches_ffmpeg_9_1() {
    for stem in ["clip-stereo", "clip-51-real", "audio_id_2ch_2997fps"] {
        check_ac4_positive(stem);
    }
}

#[test]
fn ac4_parser_rejects_bad_crc_and_truncated_tail() {
    // clip-crc-bad differs from clip-stereo only in frame 0's CRC2.
    let bad = load("ac4", "clip-crc-bad.ac4");
    let good = ac4_ref("clip-stereo");
    let got = feed_ac4(&bad, bad.len(), false);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].data, good[1].2);
    assert_eq!(got[1].data, good[2].2);
    assert_eq!(got[0].pos, good[1].1);
    assert_eq!(got[1].pos, good[2].1);

    // clip-gap-fail is clip-stereo cut in the middle of frame 1.
    let gap = load("ac4", "clip-gap-fail.ac4");
    let got = feed_ac4(&gap, gap.len(), false);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].data, good[0].2);
    assert_eq!(got[0].pos, good[0].1);
    println!("ac4 negative fixtures: crc-bad -> 2 packets, gap-fail -> 1 packet");
}

#[test]
fn ac4_parser_complete_frames_mode() {
    let want = ac4_ref("clip-stereo");
    let payload = &want[0].2;
    let (mut s, mut avctx) = new_ac4_parser();
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let (idx, pkt) = av_parser_parse2(&mut s, &mut avctx, payload, 0, 0, 0).expect("parse");
    assert_eq!(idx as usize, payload.len());
    let pkt = pkt.expect("packet");
    assert_eq!(pkt.data(), payload.as_slice());
    assert_eq!(s.duration, 2048);
    assert_eq!(s.key_frame, 1);
    assert_eq!(avctx.sample_rate(), 48000);
}

#[test]
fn ac4_parser_truncation_never_panics() {
    let streams = [
        load("ac4", "clip-stereo.ac4"),
        load("ac4", "clip-gap-fail.ac4"),
        load("ac4", "audio_id_2ch_2997fps.ac4"),
    ];
    for data in &streams {
        for n in (0..data.len().min(2500)).step_by(53) {
            let part = &data[..n];
            let _ = feed_ac4(part, 17, false);
            let _ = feed_ac4(part, data.len().max(1), false);
        }
    }
    // Random garbage including sync words and extreme length fields.
    let mut x = 0x9e37_79b9u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for _ in 0..120 {
        let len = (rnd() % 600) as usize;
        let mut junk: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        if len >= 2 && rnd() % 2 == 0 {
            junk[0] = 0xac;
            junk[1] = if rnd() % 2 == 0 { 0x40 } else { 0x41 };
        }
        if len >= 4 && rnd() % 3 == 0 {
            junk[2] = 0xff;
            junk[3] = 0xff;
        }
        let _ = feed_ac4(&junk, 1 + (rnd() as usize % 32), false);
    }
    // Start codes and extreme fields in complete-frames mode too.
    for size in [0usize, 1, 2, 3, 4, 5, 6, 7, 64] {
        let mut p = Ac4Parser::new();
        let mut s = AVCodecParserContext::new(AVCodecParser::new(
            &[AV_CODEC_ID_AC4],
            "ac4",
            || Box::new(Ac4Parser::new()),
        ));
        let mut avctx = avcodec_alloc_context3(None);
        avctx.codec_id = AV_CODEC_ID_AC4;
        s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
        let data: Vec<u8> = (0..size).map(|i| (i as u8).wrapping_mul(37)).collect();
        let _ = p.parse(&mut s, &mut avctx, &data);
    }
}

// ---------------------------------------------------------------------------
// Opus parser
// ---------------------------------------------------------------------------

fn new_opus_parser() -> (AVCodecParserContext, AVCodecContext) {
    let parser = AVCodecParser::new(&[AV_CODEC_ID_OPUS], "opus", || Box::new(OpusParser::new()));
    let mut reg = ParserRegistry::new();
    reg.register(parser);
    let s = av_parser_init(&reg, AV_CODEC_ID_OPUS).expect("opus parser init");
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_OPUS;
    (s, avctx)
}

struct OpusExpected {
    size: usize,
    duration_90k: i64,
    data: Vec<u8>,
}

fn opus_expected() -> Vec<OpusExpected> {
    let idx = load_text("opus_parser", "ref_packets.idx");
    let bin = load("opus_parser", "ref_packets.bin");
    let mut out = Vec::new();
    let mut pos = 0usize;
    for line in idx.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let size: usize = it.next().unwrap().parse().unwrap();
        let dur: i64 = it.next().unwrap().parse().unwrap();
        let _ffprobe_pos = it.next();
        out.push(OpusExpected {
            size,
            duration_90k: dur,
            data: bin[pos..pos + size].to_vec(),
        });
        pos += size;
    }
    assert_eq!(pos, bin.len());
    out
}

/// Run the Opus parser over the embedded PES chunks, returning
/// `(data, parser duration in 48 kHz ticks)`.
fn run_opus_parser() -> Vec<(Vec<u8>, i32)> {
    let idx_raw = load("opus_parser", "pes.idx");
    let pes = load("opus_parser", "pes.bin");
    let (mut s, mut avctx) = new_opus_parser();
    let mut out = Vec::new();
    let mut base = 0usize;
    for len_raw in idx_raw.chunks_exact(4) {
        let len = u32::from_le_bytes([len_raw[0], len_raw[1], len_raw[2], len_raw[3]]) as usize;
        let chunk = &pes[base..base + len];
        let mut off = 0usize;
        let mut guard = 0;
        while off < chunk.len() {
            guard += 1;
            assert!(guard < 100_000, "opus parser stalled");
            let (idx, pkt) = av_parser_parse2(
                &mut s,
                &mut avctx,
                &chunk[off..],
                0,
                0,
                (base + off) as i64,
            )
            .expect("opus parse");
            let had = pkt.is_some();
            if let Some(p) = pkt {
                out.push((p.data().to_vec(), s.duration));
            }
            if idx > 0 {
                off += idx as usize;
            } else if !had {
                break;
            }
        }
        base += len;
    }
    for _ in 0..100 {
        let (idx, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, pes.len() as i64).expect("opus flush");
        let had = pkt.is_some();
        if let Some(p) = pkt {
            out.push((p.data().to_vec(), s.duration));
        }
        if idx == 0 && !had {
            break;
        }
    }
    out
}

#[test]
fn opus_parser_matches_ffmpeg_9_1() {
    let want = opus_expected();
    let got = run_opus_parser();
    assert_eq!(got.len(), want.len());
    assert_eq!(want.len(), 11);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.0.len(), w.size, "opus packet {i} size");
        assert_eq!(g.0, w.data, "opus packet {i} payload");
        let want_dur = (w.duration_90k * 48000 / 90000) as i32;
        assert_eq!(want_dur, 960);
        assert_eq!(g.1, want_dur, "opus packet {i} duration");
    }
    println!(
        "opus_parser: {} packets byte-identical, durations match (960 samples @ 48 kHz)",
        got.len()
    );
}

#[test]
fn opus_parser_complete_frames_and_extradata() {
    let want = opus_expected();
    let (mut s, mut avctx) = new_opus_parser();
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    for (i, w) in want.iter().enumerate() {
        let (idx, pkt) =
            av_parser_parse2(&mut s, &mut avctx, &w.data, 0, 0, 0).expect("complete parse");
        assert_eq!(idx as usize, w.size, "complete {i}");
        let pkt = pkt.expect("complete pkt");
        assert_eq!(pkt.data(), w.data.as_slice(), "complete {i}");
        assert_eq!(s.duration, 960, "complete {i} duration");
        assert_eq!(avctx.sample_rate(), 48000);
    }

    // Direct ParserImpl call with extradata (OpusHead, stereo, family 0) to
    // exercise the extradata_parsed branch and the parser side-info.
    let opus_head: Vec<u8> = {
        let mut v = b"OpusHead".to_vec();
        v.push(1); // version
        v.push(2); // channels
        v.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
        v.extend_from_slice(&48000u32.to_le_bytes()); // input sample rate
        v.extend_from_slice(&0i16.to_le_bytes()); // output gain
        v.push(0); // mapping family
        v
    };
    let mut parser = OpusParser::new();
    let parser_desc = OpusParser::descriptor();
    let mut s = AVCodecParserContext::new(parser_desc);
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_OPUS;
    avctx.codec_type = AVMEDIA_TYPE_AUDIO;
    avctx.set_sample_rate(0);
    avctx.extradata = opus_head;
    avctx.extradata_size = avctx.extradata.len() as i32;
    s.flags |= PARSER_FLAG_COMPLETE_FRAMES;
    let (idx, pkt) = parser
        .parse(&mut s, &mut avctx, &want[0].data)
        .expect("extradata parse");
    assert_eq!(idx as usize, want[0].size);
    assert_eq!(pkt.unwrap().data(), want[0].data.as_slice());
    assert_eq!(s.duration, 960);
    assert_eq!(parser.nb_streams(), 1);
    assert!(!parser.ts_framing());

    // Invalid extradata follows C's goto fail (consumes input, emits nothing).
    let mut parser = OpusParser::new();
    let mut s = AVCodecParserContext::new(OpusParser::descriptor());
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_OPUS;
    avctx.extradata = vec![0u8; 10];
    avctx.extradata_size = 10;
    let (idx, pkt) = parser
        .parse(&mut s, &mut avctx, &want[0].data)
        .expect("invalid extradata parse");
    assert_eq!(idx as usize, want[0].size);
    assert!(pkt.is_none());
}

#[test]
fn opus_parser_ts_framing_detection_and_truncation() {
    let idx_raw = load("opus_parser", "pes.idx");
    let pes = load("opus_parser", "pes.bin");
    let len0 = u32::from_le_bytes([idx_raw[0], idx_raw[1], idx_raw[2], idx_raw[3]]) as usize;
    let first = &pes[..len0];

    // Direct ParserImpl call: TS framing is detected on the first PES chunk.
    let mut parser = OpusParser::new();
    let mut s = AVCodecParserContext::new(OpusParser::descriptor());
    let mut avctx = avcodec_alloc_context3(None);
    avctx.codec_id = AV_CODEC_ID_OPUS;
    let (idx, pkt) = parser.parse(&mut s, &mut avctx, first).expect("ts parse");
    assert!(idx > 0);
    assert!(pkt.is_some());
    assert!(parser.ts_framing());

    // Truncated inputs / random garbage / pathological TS headers never panic.
    for n in (0..first.len()).step_by(37) {
        let (mut s, mut avctx) = new_opus_parser();
        let _ = av_parser_parse2(&mut s, &mut avctx, &first[..n], 0, 0, 0);
        let _ = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, n as i64);
    }
    for len in 0..80usize {
        let mut data = vec![0u8; len];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(73).wrapping_add(11);
        }
        if len >= 2 {
            data[0] = 0x7f;
            data[1] = 0xe0;
        }
        if len >= 4 {
            data[2] = 0xff;
            data[3] = 0xff;
        }
        let (mut s, mut avctx) = new_opus_parser();
        let _ = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0);
        let _ = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, len as i64);
    }
    let mut x = 0x9e37_79b9u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for _ in 0..120 {
        let len = (rnd() % 400) as usize;
        let data: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        let (mut s, mut avctx) = new_opus_parser();
        let _ = av_parser_parse2(&mut s, &mut avctx, &data, 0, 0, 0);
        let _ = av_parser_parse2(&mut s, &mut avctx, &[], 0, 0, len as i64);
    }
}
