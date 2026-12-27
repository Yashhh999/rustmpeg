//! DFPWM1a encoder — literal port of `libavcodec/dfpwmenc.c`
//! (FFmpeg release/9.1).
//!
//! The codec is a 1-bit adaptive delta modulator (the DFPWM "1a" variant
//! from <https://github.com/ChenThread/dfpwm>, public domain).
//! [`au_compress`] maps eight consecutive `u8` samples (centred at 128)
//! to one output byte, LSB first: the first sample of the group lands in
//! bit 7, the last in bit 0 (`d >>= 1; if (t > 0) d |= 0x80;`).
//!
//! State ([`DFPWMState`]):
//! - `q` — current charge (predictor),
//! - `s` — adaptation strength, clamped to `[8, 1023]`,
//! - `lt` — last target (`127` or `-128`).
//!
//! Per sample, with `v = sample - 128`:
//! ```text
//! t  = (v > q || (v == q && v == 127)) ? 127 : -128
//! nq = q + ((s * (t - q) + 512) >> 10)
//! if nq == q && nq != t { nq += (t == 127 ? 1 : -1) }
//! st = (t != lt) ? 0 : 1023
//! ns = s; if ns != st { ns += (st != 0 ? 1 : -1) }
//! if ns < 8 { ns = 8 }
//! ```
//! All arithmetic is `i32`; `s * (t - q)` is bounded by `1023 * 255`,
//! so nothing can overflow. `>> 10` is an arithmetic shift (floor),
//! matching C on every platform FFmpeg supports.
//!
//! `dfpwm_enc_init` (port: [`DfpwmEncoder::open`]):
//! - rejects any sample format other than `AV_SAMPLE_FMT_U8`
//!   (`CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_U8)`; the generic open check
//!   returns `AVERROR(EINVAL)`),
//! - resets the state to `{ q: 0, s: 0, lt: -128 }`,
//! - sets `bits_per_coded_sample = 1`,
//! - sets `pad_samples = [1, 8, 4, 8, 2, 8, 4, 8][nb_channels & 7]`
//!   (the generic encode layer pads the *last* frame with `0x80`
//!   silence up to a multiple of `pad_samples`, so that
//!   `nb_samples * nb_channels` becomes a multiple of 8),
//! - forces `frame_size = 4096` when the caller's `frame_size <= 0` or
//!   `frame_size * nb_channels` is not a multiple of 8.
//!
//! `dfpwm_enc_frame` (port: [`DfpwmEncoder::encode`]):
//! - `size = frame->nb_samples * frame->ch_layout.nb_channels / 8U` —
//!   note the *frame's* channel count, not the codec context's (a
//!   mid-stream parameter change changes the packet size),
//! - allocates a `size`-byte packet and runs [`au_compress`] over
//!   `size * 8` samples of `frame->data[0]`.
//!
//! Contract / limits (mirrors the C encoder, which has no error paths):
//! - the caller (generic encode layer) must present frames whose
//!   `nb_samples * nb_channels` is a multiple of 8; [`au_compress`]
//!   reads exactly `size * 8` samples. Reads past the end of the plane
//!   yield `0` (the C code would read out of bounds; the Rust port
//!   cannot), so short buffers are compressed as zero samples rather
//!   than panicking.
//! - the unsigned `u32` product in [`DfpwmEncoder::encode`] is at most
//!   `2^32 - 1`, so `size <= 2^29 - 1` always fits `i32`;
//!   `ff_get_encode_buffer`'s `EINVAL` size guard is unreachable,
//!   exactly as in C.
//! - packet timestamps: the generic layer (`encode_set_packet_props`)
//!   copies `pts`, sets `dts = pts` and derives `duration` from
//!   `nb_samples`; the port copies `pts` / `pkt_duration` / `time_base`
//!   from the frame like the other encoders in this crate.
//! - `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` is advertised upstream;
//!   the `opaque` plumbing lives in the generic layer, not here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DFPWM;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{AV_SAMPLE_FMT_U8, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `dfpwm_enc_init`'s `pad_samples` table, indexed by `nb_channels & 7`.
const PAD_SAMPLES: [u8; 8] = [1, 8, 4, 8, 2, 8, 4, 8];

/// `DFPWMState` — encoder private state (`q`, `s`, `lt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DfpwmState {
    /// Current charge (predictor).
    pub q: i32,
    /// Adaptation strength (`[8, 1023]`).
    pub s: i32,
    /// Last target (`127` or `-128`).
    pub lt: i32,
}

impl DfpwmState {
    /// `dfpwm_enc_init` state reset: `{ q: 0, s: 0, lt: -128 }`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            q: 0,
            s: 0,
            lt: -128,
        }
    }
}

impl Default for DfpwmState {
    fn default() -> Self {
        Self::new()
    }
}

/// `au_compress` — compress `len` output bytes (8 samples each).
///
/// Literal port of the C loop. `outbuf` must hold at least `len` bytes
/// (panics otherwise, like the C's unchecked write). `inbuf` should hold
/// at least `len * 8` samples; reads past its end yield `0` so a short
/// buffer cannot panic (the C code would read out of bounds).
pub fn au_compress(state: &mut DfpwmState, len: usize, outbuf: &mut [u8], inbuf: &[u8]) {
    // C writes `len` bytes unconditionally; panic on a short destination
    // instead of silently truncating.
    assert!(
        outbuf.len() >= len,
        "au_compress: outbuf must hold at least len bytes"
    );
    let mut d: u32 = 0;
    let mut pos = 0usize;
    for o in outbuf.iter_mut().take(len) {
        for _ in 0..8 {
            // get sample
            let v = i32::from(inbuf.get(pos).copied().unwrap_or(0)) - 128;
            pos += 1;
            // set bit / target
            let t = if v > state.q || (v == state.q && v == 127) {
                127
            } else {
                -128
            };
            d >>= 1;
            if t > 0 {
                d |= 0x80;
            }

            // adjust charge
            let mut nq = state.q + ((state.s * (t - state.q) + 512) >> 10);
            if nq == state.q && nq != t {
                nq += if t == 127 { 1 } else { -1 };
            }
            state.q = nq;

            // adjust strength
            let st = if t != state.lt { 0 } else { 1023 };
            let mut ns = state.s;
            if ns != st {
                ns += if st != 0 { 1 } else { -1 };
            }
            if ns < 8 {
                ns = 8;
            }
            state.s = ns;

            state.lt = t;
        }

        // output bits
        *o = d as u8;
    }
}

/// `ff_dfpwm_encoder` — DFPWM1a encoder.
#[derive(Debug)]
pub struct DfpwmEncoder {
    state: DfpwmState,
    nb_channels: i32,
    frame_size: i32,
    pad_samples: u8,
    /// `avctx->bits_per_coded_sample` (1), written back by the generic layer.
    pub bits_per_coded_sample: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for DfpwmEncoder {
    fn default() -> Self {
        Self {
            state: DfpwmState::new(),
            nb_channels: 0,
            frame_size: 0,
            pad_samples: 0,
            bits_per_coded_sample: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl DfpwmEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->frame_size` after `dfpwm_enc_init` (4096 unless the caller
    /// supplied a positive size whose product with `nb_channels` is a
    /// multiple of 8).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `avctx->internal->pad_samples` after `dfpwm_enc_init`.
    #[must_use]
    pub fn pad_samples(&self) -> u8 {
        self.pad_samples
    }

    /// Live encoder state (`q` / `s` / `lt` evolve per sample).
    #[must_use]
    pub fn state(&self) -> &DfpwmState {
        &self.state
    }

    /// `avctx->ch_layout.nb_channels` captured by `dfpwm_enc_init`.
    #[must_use]
    pub fn nb_channels(&self) -> i32 {
        self.nb_channels
    }

    /// `dfpwm_enc_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_U8): the generic open check
        // rejects everything else with AVERROR(EINVAL).
        if par.format != AV_SAMPLE_FMT_U8 {
            return Err(AVERROR_EINVAL);
        }
        self.state = DfpwmState::new();
        self.nb_channels = par.ch_layout.nb_channels;
        // Pad so that nb_samples * nb_channels is always a multiple of eight.
        // `& 7` on a negative count indexes two's-complement style, as in C.
        self.pad_samples = PAD_SAMPLES[(self.nb_channels & 7) as usize];
        self.bits_per_coded_sample = 1;
        // wrapping_mul: C's int product wraps (UB) on overflow; divisibility
        // by 8 is preserved under wrapping, so the `% 8 != 0` test is exact
        // for every i32 input.
        if par.frame_size <= 0 || par.frame_size.wrapping_mul(self.nb_channels) % 8 != 0 {
            self.frame_size = 4096;
        } else {
            self.frame_size = par.frame_size;
        }
        Ok(())
    }

    /// `dfpwm_enc_frame`: returns the packet.
    fn encode(&mut self, frame: &AVFrame) -> AVPacket {
        // int size = frame->nb_samples * frame->ch_layout.nb_channels / 8U;
        // (the FRAME's channel count, not the codec context's; the u32
        // product wraps exactly like C's int product and `/ 8` is the
        // unsigned division, so `size` is always in `[0, 2^29 - 1]`).
        let size = ((frame.nb_samples as u32)
            .wrapping_mul(frame.ch_layout.nb_channels as u32)
            / 8) as usize;
        let mut out = vec![0u8; size];
        au_compress(&mut self.state, size, &mut out, frame.plane(0));
        let mut pkt = AVPacket::new(&out);
        pkt.pts = frame.pts;
        pkt.dts = frame.pts;
        pkt.duration = frame.pkt_duration;
        pkt.time_base = frame.time_base;
        pkt
    }
}

impl Encoder for DfpwmEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode(f);
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DFPWM
    }

    fn name(&self) -> &'static str {
        "dfpwm"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM};
    use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
    use rustmpeg_codec_core::traits::Encoder as _;
    use rustmpeg_util::{
        AVBuffer, AVChannelLayout, AVFrame, AVRational, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16,
    };

    /// Whitespace-tolerant hex decoder.
    fn unhex(s: &str) -> Vec<u8> {
        let mut out = Vec::new();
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

    fn audio_frame(data: &[u8], nb_samples: i32, channels: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.nb_samples = nb_samples;
        f.format = AV_SAMPLE_FMT_U8;
        f.ch_layout = AVChannelLayout {
            order: 1, // AV_CHANNEL_ORDER_NATIVE
            nb_channels: channels,
            mask: 0,
            map: Vec::new(),
        };
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f.linesize[0] = data.len() as i32;
        f
    }

    fn params(channels: i32, frame_size: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DFPWM);
        p.format = AV_SAMPLE_FMT_U8;
        p.sample_rate = 48000;
        p.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
        p.frame_size = frame_size;
        p
    }

    /// Feed `pcm` to `enc` in `samples_per_frame`-sample frames.
    fn encode_frames(
        enc: &mut DfpwmEncoder,
        pcm: &[u8],
        channels: i32,
        samples_per_frame: i32,
    ) -> Vec<Vec<u8>> {
        let frame_bytes = samples_per_frame as usize * channels as usize;
        assert!(frame_bytes > 0);
        assert_eq!(pcm.len() % frame_bytes, 0, "whole frames");
        let mut out = Vec::new();
        for chunk in pcm.chunks(frame_bytes) {
            let ns = (chunk.len() / channels as usize) as i32;
            let f = audio_frame(chunk, ns, channels);
            enc.send_frame(Some(&f)).unwrap();
            while let Ok(p) = enc.receive_packet() {
                out.push(p.data().to_vec());
            }
        }
        out
    }

    fn concat(pkts: &[Vec<u8>]) -> Vec<u8> {
        pkts.iter().flat_map(|p| p.iter().copied()).collect()
    }

    /// Known-answer vectors minted with a Python reference of
    /// `au_compress`, itself validated byte-exactly against the
    /// `ffmpeg -c:a dfpwm -f dfpwm` output of the oracle fixtures.
    const SMALL_VECTORS: &[(&str, &str, &str)] = &[
        ("silence16", "80808080808080808080808080808080", "aaaa"),
        ("max16", "ffffffffffffffffffffffffffffffff", "ffff"),
        ("min16", "00000000000000000000000000000000", "0000"),
        (
            "alt16",
            "00ff00ff00ff00ff00ff00ff00ff00ff",
            "aaaa",
        ),
        (
            "ramp256",
            "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedfe0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff",
            "000000000010892449524a5555ebeeeeeeeeeede7beffbbedfdfbfffffffffff",
        ),
        ("c127_16", "7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f", "5455"),
        ("c128_16", "80808080808080808080808080808080", "aaaa"),
        ("short3_len2", "0080ff", "0600"),
        ("empty", "", ""),
        (
            "lcg64",
            "00c68c5319dfa66c32f8bf854b12d89e652bf1b87e440ad1975d24eab0773d03c990561ce3a96f36fcc2894f15dba2682ef5bb81480ed49b6127edb47a4007cd",
            "66ce8c193367c68c",
        ),
        ("carry", "000102030405060708090a0b0c0d0e0f", "0000"),
    ];

    #[test]
    fn au_compress_known_vectors() {
        for (name, inp, exp) in SMALL_VECTORS {
            let input = unhex(inp);
            let want = unhex(exp);
            let mut st = DfpwmState::new();
            let mut out = vec![0u8; want.len()];
            au_compress(&mut st, want.len(), &mut out, &input);
            assert_eq!(out, want, "{name}");
        }
    }

    #[test]
    fn au_compress_state_carries_across_calls() {
        let input = unhex("000102030405060708090a0b0c0d0e0f");
        let mut st = DfpwmState::new();
        let mut a = vec![0u8; 1];
        au_compress(&mut st, 1, &mut a, &input);
        let mut b = vec![0u8; 1];
        au_compress(&mut st, 1, &mut b, &input[8..]);
        let mut st2 = DfpwmState::new();
        let mut c = vec![0u8; 2];
        au_compress(&mut st2, 2, &mut c, &input);
        assert_eq!(&a[..], &c[..1], "first byte");
        assert_eq!(&b[..], &c[1..], "second byte");
    }

    #[test]
    fn au_compress_silence_trace() {
        // 16 silence samples (128): t alternates -128/127, q oscillates
        // -1/0, s is pinned at 8, each byte is 0xAA.
        let mut st = DfpwmState::new();
        let mut out = vec![0u8; 2];
        au_compress(&mut st, 2, &mut out, &[128u8; 16]);
        assert_eq!(out, [0xAA, 0xAA]);
        assert_eq!(st, DfpwmState { q: 0, s: 8, lt: 127 });
    }

    #[test]
    fn au_compress_past_end_reads_zero() {
        // Only 3 samples provided for a 2-byte (16-sample) call; the 13
        // missing samples read as 0 (v = -128).
        let mut st = DfpwmState::new();
        let mut out = vec![0u8; 2];
        au_compress(&mut st, 2, &mut out, &[0x00, 0x80, 0xFF]);
        assert_eq!(out, [0x06, 0x00]);
    }

    #[test]
    fn state_default_and_new_agree() {
        assert_eq!(DfpwmState::new(), DfpwmState::default());
        assert_eq!(DfpwmState::new(), DfpwmState { q: 0, s: 0, lt: -128 });
    }

    #[test]
    fn pad_samples_table() {
        for channels in 1..=16 {
            let mut enc = DfpwmEncoder::new();
            enc.open(&params(channels, 0)).unwrap();
            assert_eq!(
                enc.pad_samples(),
                PAD_SAMPLES[(channels & 7) as usize],
                "channels={channels}"
            );
        }
        // Negative channel counts index the table two's-complement style.
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(-1, 0)).unwrap();
        assert_eq!(enc.pad_samples(), PAD_SAMPLES[7]);
    }

    #[test]
    fn frame_size_selection() {
        // (channels, par.frame_size, expected)
        let cases = [
            (1, 0, 4096),
            (1, -3, 4096),
            (1, 4096, 4096),
            (1, 1024, 1024),
            (1, 1001, 4096), // 1001 % 8 != 0
            (2, 1024, 1024), // 2048 % 8 == 0
            (2, 1001, 4096), // 2002 % 8 != 0
            (3, 4096, 4096), // 12288 % 8 == 0
            (3, 1024, 1024), // 3072 % 8 == 0
            (3, 1001, 4096), // 3003 % 8 != 0
            (4, 1024, 1024),
            (4, 1001, 4096),
            (8, 1001, 1001), // any positive size works for 8 channels
            (8, 0, 4096),
        ];
        for (channels, fs, want) in cases {
            let mut enc = DfpwmEncoder::new();
            enc.open(&params(channels, fs)).unwrap();
            assert_eq!(enc.frame_size(), want, "channels={channels} fs={fs}");
        }
    }

    #[test]
    fn open_rejects_non_u8() {
        let mut enc = DfpwmEncoder::new();
        let mut p = params(1, 0);
        p.format = AV_SAMPLE_FMT_S16;
        assert_eq!(enc.open(&p).unwrap_err(), AVERROR_EINVAL);
        p.format = AV_SAMPLE_FMT_FLTP;
        assert_eq!(enc.open(&p).unwrap_err(), AVERROR_EINVAL);
        p.format = AV_SAMPLE_FMT_U8;
        assert!(enc.open(&p).is_ok());
        assert_eq!(enc.bits_per_coded_sample, 1);
        assert_eq!(enc.frame_size(), 4096);
        assert_eq!(enc.nb_channels(), 1);
        assert_eq!(enc.state(), &DfpwmState::new());
    }

    #[test]
    fn send_before_open_is_invaldata() {
        let mut enc = DfpwmEncoder::new();
        let f = audio_frame(&[128u8; 8], 8, 1);
        assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn eagain_eof_semantics() {
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let f = audio_frame(&[128u8; 8], 8, 1);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data(), &[0xAA]);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
        // EOF is sticky while the queue stays empty.
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn encode_packetization_independent() {
        // The compressed stream is a pure function of the sample sequence;
        // packet boundaries (frame_size) must not change it.
        let pcm: Vec<u8> = (0..4096u32).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap();
        let whole = encode_frames(&mut enc, &pcm, 1, 4096);
        assert_eq!(whole.len(), 1);

        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap();
        let half = encode_frames(&mut enc, &pcm, 1, 2048);
        assert_eq!(half.len(), 2);

        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 1024)).unwrap();
        let quarters = encode_frames(&mut enc, &pcm, 1, 1024);
        assert_eq!(quarters.len(), 4);

        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 512)).unwrap();
        let eighths = encode_frames(&mut enc, &pcm, 1, 512);
        assert_eq!(eighths.len(), 8);

        assert_eq!(concat(&half), concat(&whole));
        assert_eq!(concat(&quarters), concat(&whole));
        assert_eq!(concat(&eighths), concat(&whole));
    }

    #[test]
    fn encode_uses_frame_channel_count() {
        // dfpwm_enc_frame sizes the packet from frame->ch_layout.nb_channels,
        // not the codec context's: a mid-stream param change is visible.
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap(); // ctx says mono
        let data: Vec<u8> = (0..16u32).map(|i| (i * 16) as u8).collect();
        let f = audio_frame(&data, 8, 2); // frame says stereo: 8*2/8 = 2 bytes
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        let mut st = DfpwmState::new();
        let mut want = vec![0u8; 2];
        au_compress(&mut st, 2, &mut want, &data);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn encode_empty_frame_yields_empty_packet() {
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap();
        let f = audio_frame(&[], 0, 1);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert!(pkt.data().is_empty());
    }

    #[test]
    fn encode_timestamps_copied_from_frame() {
        let mut enc = DfpwmEncoder::new();
        enc.open(&params(1, 0)).unwrap();
        let mut f = audio_frame(&[128u8; 8], 8, 1);
        f.pts = 42;
        f.pkt_duration = 8;
        f.time_base = AVRational::new(1, 48000);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.pts, 42);
        assert_eq!(pkt.dts, 42);
        assert_eq!(pkt.duration, 8);
        assert_eq!(pkt.time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn codec_id_and_name() {
        let enc = DfpwmEncoder::new();
        assert_eq!(enc.codec_id(), AV_CODEC_ID_DFPWM);
        assert_eq!(enc.name(), "dfpwm");
    }
}
