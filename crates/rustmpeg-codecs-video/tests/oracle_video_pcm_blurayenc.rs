//! Oracle tests for the PCM Blu-ray encoder (`libavcodec/pcm-blurayenc.c`,
//! FFmpeg release/9.1).
//!
//! # Fixture provenance
//!
//! `tests/pcm_blurayenc/oracle.txt` is the verbatim stdout of a C harness
//! that `#include`s the unmodified `pcm-blurayenc.c` from the FFmpeg
//! release/9.1 source tree and compiles it with
//! `gcc -O2 -fwrapv` against the real FFmpeg 9.1 headers.  Only the leaf
//! helpers from other translation units are stubbed:
//!
//! * `av_channel_layout_subset()` — verbatim copy from
//!   `libavutil/channel_layout.c` (returns `u.mask & mask` for native
//!   layouts, which is what the init switch sees),
//! * `ff_get_encode_buffer()` — the same `size > INT_MAX - 64` guard as
//!   `libavcodec/encode.c`, then a plain malloc,
//! * `av_log()` — no-op.
//!
//! The harness drives `pcm_bluray_encode_init` / `pcm_bluray_encode_frame`
//! over the full matrix (10 layouts × {S16,S32} × {48000,96000,192000}) with
//! deterministic LCG-generated samples, plus init-failure cases, a
//! mismatched `nb_channels`/mask edge case and one full `frame_size` frame
//! per layout/format.  An independent Python re-implementation of the
//! algorithm reproduced all 269 lines byte-for-byte before the fixture was
//! frozen.
//!
//! Line formats (fields are decimal unless suffixed `_hex`):
//!
//! ```text
//! INIT <fmt> <rate> <mask_hex> <nbch> <ret> <header_hex> <frame_size> <bpcs>
//! ENC  <fmt> <rate> <mask_hex> <nbch> <nsamples> <seed> <ret> <got> <size> <hex>
//! EDGE <fmt> <rate> <mask_hex> <nbch> <nsamples> <seed> <ret> <got> <size> <hex>
//! FULL <fmt> <mask_hex> <nbch> <nsamples> <seed> <ret> <got> <size> <hex>
//! ```
//!
//! The input samples are regenerated in Rust with the identical LCG
//! (`state = state * 1664525 + 1013904223 (mod 2^32)`, S16 = low 16 bits,
//! S32 = all 32 bits, native-endian storage), so the fixture only carries
//! the expected encoder output.
//!
//! A second, independent oracle replays four fixture sets produced by the
//! real `/home/vscode/ffmpeg9-inst/bin/ffmpeg` (release/9.1) encoder —
//! `tests/pcm_blurayenc/ffmpeg91/` — through this port, validating the
//! C-harness stubs against the real library (see the cross-check section
//! at the bottom of this file).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_codecs_video::pcm_blurayenc::PcmBlurayEncoder;
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVBuffer, AVChannelLayout, AVFrame,
};

/// The frozen C-oracle dump (see module docs).
const FIXTURE: &str = include_str!("pcm_blurayenc/oracle.txt");

/// Whitespace-tolerant hex decoder.
fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(d),
            Some(h) => {
                out.push((h << 4) | d);
                hi = None;
            }
        }
    }
    out
}

/// The harness LCG, mirrored exactly.
fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

/// Fill `buf` with `nsamples * nbch` deterministic samples (native endian).
fn fill_frame(buf: &mut [u8], fmt: i32, nsamples: i32, nbch: i32, seed: u32) {
    let total = nsamples as usize * nbch as usize;
    let mut state = seed;
    if fmt == AV_SAMPLE_FMT_S16 {
        let mut pos = 0;
        for _ in 0..total {
            let v = lcg(&mut state) as u16;
            buf[pos..pos + 2].copy_from_slice(&v.to_ne_bytes());
            pos += 2;
        }
    } else {
        let mut pos = 0;
        for _ in 0..total {
            let v = lcg(&mut state);
            buf[pos..pos + 4].copy_from_slice(&v.to_ne_bytes());
            pos += 4;
        }
    }
}

fn bytes_per_sample(fmt: i32) -> usize {
    if fmt == AV_SAMPLE_FMT_S16 { 2 } else { 4 }
}

fn audio_frame(data: &[u8], nb_samples: i32, fmt: i32, channels: i32, mask: u64) -> AVFrame {
    let mut f = AVFrame::new();
    f.nb_samples = nb_samples;
    f.format = fmt;
    f.ch_layout = AVChannelLayout {
        order: 1, // AV_CHANNEL_ORDER_NATIVE
        nb_channels: channels,
        mask,
        map: Vec::new(),
    };
    f.buf[0] = Some(AVBuffer::from_bytes(data));
    f.linesize[0] = data.len() as i32;
    f
}

fn params(fmt: i32, rate: i32, mask: u64, channels: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    p.format = fmt;
    p.sample_rate = rate;
    p.ch_layout = ChannelLayout {
        mask,
        nb_channels: channels,
    };
    p
}

/// Replay one `INIT` line through the literal `pcm_bluray_encode_init`.
fn run_init(fmt: i32, rate: i32, mask: u64, nbch: i32, ret: i32, header: u16, frame_size: i32, bpcs: i32) {
    let mut e = PcmBlurayEncoder::new();
    let p = params(fmt, rate, mask, nbch);
    let got_ret = match e.encode_init(&p) {
        Ok(()) => 0,
        Err(err) => err,
    };
    assert_eq!(got_ret, ret, "init ret fmt={fmt} rate={rate} mask={mask:x} nbch={nbch}");
    assert_eq!(e.context().header, header, "header fmt={fmt} rate={rate} mask={mask:x}");
    assert_eq!(e.frame_size(), frame_size, "frame_size fmt={fmt} rate={rate} mask={mask:x}");
    assert_eq!(e.bits_per_coded_sample(), bpcs, "bpcs fmt={fmt} rate={rate} mask={mask:x}");
}

/// Replay one `ENC`/`FULL` line through the public `Encoder` path.
fn run_enc(
    fmt: i32,
    rate: i32,
    mask: u64,
    nbch: i32,
    ns: i32,
    seed: u32,
    ret: i32,
    got: i32,
    size: usize,
    hex: &str,
    fill_channels: i32,
) {
    assert_eq!(ret, 0, "encode ret");
    assert_eq!(got, 1, "got_packet");
    let mut e = PcmBlurayEncoder::new();
    let p = params(fmt, rate, mask, nbch);
    e.open(&p).unwrap_or_else(|err| panic!("open fmt={fmt} rate={rate} mask={mask:x}: {err}"));

    let mut data = vec![0u8; ns as usize * fill_channels as usize * bytes_per_sample(fmt)];
    fill_frame(&mut data, fmt, ns, fill_channels, seed);
    let f = audio_frame(&data, ns, fmt, nbch, mask);
    e.send_frame(Some(&f)).unwrap();
    let pkt = e.receive_packet().unwrap();
    assert_eq!(pkt.data().len(), size, "packet size fmt={fmt} mask={mask:x} ns={ns}");
    let want = unhex(hex);
    assert_eq!(pkt.data().len(), want.len(), "fixture hex length");
    if let Some(i) = pkt.data().iter().zip(&want).position(|(a, b)| a != b) {
        let lo = i.saturating_sub(8);
        let hi = (i + 9).min(want.len());
        panic!(
            "packet diff at byte {i} (fmt={fmt} rate={rate} mask={mask:x} nbch={nbch} ns={ns}):\n  got  {:02x?}\n  want {:02x?}",
            &pkt.data()[lo..hi],
            &want[lo..hi]
        );
    }
}

/// Parse and replay the whole fixture, returning per-category counts.
fn replay() -> (usize, usize, usize, usize) {
    let mut n_init = 0;
    let mut n_enc = 0;
    let mut n_edge = 0;
    let mut n_full = 0;
    for (lineno, line) in FIXTURE.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let bad = |msg: &str| -> ! { panic!("{msg} at fixture line {}: {line}", lineno + 1) };
        match f[0] {
            "INIT" => {
                if f.len() != 9 { bad("INIT field count"); }
                run_init(
                    f[1].parse().unwrap_or_else(|_| bad("INIT fmt")),
                    f[2].parse().unwrap_or_else(|_| bad("INIT rate")),
                    u64::from_str_radix(f[3], 16).unwrap_or_else(|_| bad("INIT mask")),
                    f[4].parse().unwrap_or_else(|_| bad("INIT nbch")),
                    f[5].parse().unwrap_or_else(|_| bad("INIT ret")),
                    u16::from_str_radix(f[6], 16).unwrap_or_else(|_| bad("INIT header")),
                    f[7].parse().unwrap_or_else(|_| bad("INIT frame_size")),
                    f[8].parse().unwrap_or_else(|_| bad("INIT bpcs")),
                );
                n_init += 1;
            }
            "ENC" => {
                if f.len() != 11 { bad("ENC field count"); }
                run_enc(
                    f[1].parse().unwrap_or_else(|_| bad("ENC fmt")),
                    f[2].parse().unwrap_or_else(|_| bad("ENC rate")),
                    u64::from_str_radix(f[3], 16).unwrap_or_else(|_| bad("ENC mask")),
                    f[4].parse().unwrap_or_else(|_| bad("ENC nbch")),
                    f[5].parse().unwrap_or_else(|_| bad("ENC nsamples")),
                    f[6].parse().unwrap_or_else(|_| bad("ENC seed")),
                    f[7].parse().unwrap_or_else(|_| bad("ENC ret")),
                    f[8].parse().unwrap_or_else(|_| bad("ENC got")),
                    f[9].parse().unwrap_or_else(|_| bad("ENC size")),
                    f[10],
                    f[4].parse().unwrap_or_else(|_| bad("ENC nbch")),
                );
                n_enc += 1;
            }
            "EDGE" => {
                if f.len() != 11 { bad("EDGE field count"); }
                // The C harness filled FFALIGN(nbch, 2) = 4 channels here
                // (stereo mask with nb_channels = 3).
                let nbch: i32 = f[4].parse().unwrap_or_else(|_| bad("EDGE nbch"));
                let fill_channels = (nbch + 1) & !1;
                run_enc(
                    f[1].parse().unwrap_or_else(|_| bad("EDGE fmt")),
                    f[2].parse().unwrap_or_else(|_| bad("EDGE rate")),
                    u64::from_str_radix(f[3], 16).unwrap_or_else(|_| bad("EDGE mask")),
                    nbch,
                    f[5].parse().unwrap_or_else(|_| bad("EDGE nsamples")),
                    f[6].parse().unwrap_or_else(|_| bad("EDGE seed")),
                    f[7].parse().unwrap_or_else(|_| bad("EDGE ret")),
                    f[8].parse().unwrap_or_else(|_| bad("EDGE got")),
                    f[9].parse().unwrap_or_else(|_| bad("EDGE size")),
                    f[10],
                    fill_channels,
                );
                n_edge += 1;
            }
            "FULL" => {
                if f.len() != 10 { bad("FULL field count"); }
                // FULL frames were encoded at 48000 (the harness hardcodes it).
                run_enc(
                    f[1].parse().unwrap_or_else(|_| bad("FULL fmt")),
                    48000,
                    u64::from_str_radix(f[2], 16).unwrap_or_else(|_| bad("FULL mask")),
                    f[3].parse().unwrap_or_else(|_| bad("FULL nbch")),
                    f[4].parse().unwrap_or_else(|_| bad("FULL nsamples")),
                    f[5].parse().unwrap_or_else(|_| bad("FULL seed")),
                    f[6].parse().unwrap_or_else(|_| bad("FULL ret")),
                    f[7].parse().unwrap_or_else(|_| bad("FULL got")),
                    f[8].parse().unwrap_or_else(|_| bad("FULL size")),
                    f[9],
                    f[3].parse().unwrap_or_else(|_| bad("FULL nbch")),
                );
                n_full += 1;
            }
            other => bad(&format!("unknown record type {other:?}")),
        }
    }
    (n_init, n_enc, n_edge, n_full)
}

#[test]
fn oracle_fixture_well_formed() {
    let (n_init, n_enc, n_edge, n_full) = replay();
    // 60 init-matrix + 8 init-failure, 180 encode-matrix, 1 edge, 20 full.
    assert_eq!((n_init, n_enc, n_edge, n_full), (68, 180, 1, 20));
}

#[test]
fn oracle_init_matrix() {
    // Every INIT line is replayed by oracle_fixture_well_formed; this test
    // exists so a failure names the category.
    let (n, _, _, _) = replay();
    assert_eq!(n, 68);
}

#[test]
fn oracle_encode_matrix() {
    let (_, n, _, _) = replay();
    assert_eq!(n, 180);
}

#[test]
fn oracle_edge_mismatched_channels() {
    let (_, _, n, _) = replay();
    assert_eq!(n, 1);
}

#[test]
fn oracle_full_frames() {
    let (_, _, _, n) = replay();
    assert_eq!(n, 20);
}

// ---------------------------------------------------------------------------
// Cross-check against the real FFmpeg 9.1 encoder
// ---------------------------------------------------------------------------
//
// `tests/pcm_blurayenc/ffmpeg91/` holds four fixture sets produced by
// `/home/vscode/ffmpeg9-inst/bin/ffmpeg` (release/9.1, `--disable-asm`):
// raw PCM input plus the packet stream (`-c:a pcm_bluray`, muxed to MPEG-TS
// and demuxed back with `-c copy -f data`).  Each `.pkts.bin` is a sequence
// of `u32le len` + payload records.  These fixtures are shared with the
// audio crate (`rustmpeg-codecs-audio/tests/pcm_blurayenc/`); they are
// copied here so this crate's tests are self-contained.  Replaying them
// through this port validates the C-harness stubs against the real library.

fn packets(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        out.push(&data[pos..pos + len]);
        pos += len;
    }
    out
}

fn run_ffmpeg91(name: &str, inp: &[u8], pkts: &[u8], fmt: i32, channels: i32, mask: u64) {
    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY);
    par.format = fmt;
    par.sample_rate = 48000;
    par.ch_layout = ChannelLayout::from_mask(mask);
    let mut e = PcmBlurayEncoder::new();
    e.open(&par).unwrap();
    let fs = e.frame_size() as usize;
    let bps = bytes_per_sample(fmt);
    let frame_bytes = fs * channels as usize * bps;
    assert_eq!(inp.len() % frame_bytes, 0, "{name}: fixture is whole frames");
    let want = packets(&pkts);
    let mut got = Vec::new();
    for chunk in inp.chunks(frame_bytes) {
        let ns = (chunk.len() / (channels as usize * bps)) as i32;
        let f = audio_frame(chunk, ns, fmt, channels, mask);
        e.send_frame(Some(&f)).unwrap();
        while let Ok(p) = e.receive_packet() {
            got.push(p);
        }
    }
    assert_eq!(got.len(), want.len(), "{name}: packet count");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.data(), *w, "{name}: packet {i}");
    }
}

#[test]
fn oracle_ffmpeg91_s16_stereo() {
    run_ffmpeg91(
        "s16_stereo",
        include_bytes!("pcm_blurayenc/ffmpeg91/s16_stereo.in.pcm"),
        include_bytes!("pcm_blurayenc/ffmpeg91/s16_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S16,
        2,
        0x3,
    );
}

#[test]
fn oracle_ffmpeg91_s16_51() {
    // 5.1 (side) exercises the L/R/C/LBack/RBack/LF reordering.
    run_ffmpeg91(
        "s16_51",
        include_bytes!("pcm_blurayenc/ffmpeg91/s16_51.in.pcm"),
        include_bytes!("pcm_blurayenc/ffmpeg91/s16_51.pkts.bin"),
        AV_SAMPLE_FMT_S16,
        6,
        0x60F,
    );
}

#[test]
fn oracle_ffmpeg91_s32_stereo() {
    run_ffmpeg91(
        "s32_stereo",
        include_bytes!("pcm_blurayenc/ffmpeg91/s32_stereo.in.pcm"),
        include_bytes!("pcm_blurayenc/ffmpeg91/s32_stereo.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        2,
        0x3,
    );
}

#[test]
fn oracle_ffmpeg91_s32_71() {
    // 7.1 S32 pins the upstream "low 24 bits, no >> 8" remap quirk.
    run_ffmpeg91(
        "s32_71",
        include_bytes!("pcm_blurayenc/ffmpeg91/s32_71.in.pcm"),
        include_bytes!("pcm_blurayenc/ffmpeg91/s32_71.pkts.bin"),
        AV_SAMPLE_FMT_S32,
        8,
        0x63F,
    );
}
