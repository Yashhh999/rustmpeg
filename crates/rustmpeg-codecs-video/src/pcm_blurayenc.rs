//! LPCM encoder for the PCM formats found in Blu-ray m2ts streams —
//! literal port of `libavcodec/pcm-blurayenc.c` (FFmpeg release/9.1).
//!
//! Every input frame becomes exactly one packet: a 4-byte header
//! (`AV_WB16(payload_size)`, `AV_WB16(packed_config)`) followed by
//! big-endian samples.  The packed configuration word is
//! `(((ch_layout << 4) | freq) << 8) | (quant << 6)` where `ch_layout`
//! identifies the channel layout (1..11), `freq` the sample rate
//! (48000→1, 96000→4, 192000→5) and `quant` the sample width
//! (S16→1, S32→3).
//!
//! # Sample packing
//!
//! * S16 input: each sample is written big-endian 16-bit.
//! * S32 input: the codec carries 24-bit samples in the top bits, so every
//!   branch writes `(sample >> 8)` as big-endian 24-bit — **except the 7.1
//!   remap**, which writes the low 24 bits of the raw `int32_t` without the
//!   shift.  That is an upstream quirk (bug) kept here for bit-exactness.
//!
//! # Channel mapping
//!
//! The coded stream always has an even number of channels
//! (`FFALIGN(nb_channels, 2)`); odd layouts get one silent padding channel
//! appended per frame (`bytestream2_put_ne16/ne24(&pb, 0)`, which is
//! endian-independent because the value is zero).  The remap cases are:
//!
//! | layout   | source order (FFmpeg)            | coded order (Blu-ray)          |
//! |----------|----------------------------------|--------------------------------|
//! | 5.1      | L R C LFE LBack RBack            | L R C LBack RBack LFE          |
//! | 7.0      | L R C LBack RBack LSide RSide    | L R C LSide LBack RBack RSide ⟨pad⟩ |
//! | 7.1      | L R C LFE LBack RBack LSide RSide| L R C LSide LBack RBack RSide LFE |
//!
//! Stereo, 4.0 and 2.2 pass through unchanged.
//!
//! # Function mapping
//!
//! | C                                   | Rust                                            |
//! |-------------------------------------|-------------------------------------------------|
//! | `BlurayPCMEncContext`               | [`BlurayPCMEncContext`]                          |
//! | `pcm_bluray_encode_init`            | [`PcmBlurayEncoder::encode_init`]                |
//! | `pcm_bluray_encode_frame`           | [`PcmBlurayEncoder::encode_frame`]               |
//! | `ff_pcm_bluray_encoder`             | [`PcmBlurayEncoder`] (the [`Encoder`] impl)      |
//!
//! `pcm_bluray_encode_init` returns `AVERROR_BUG` for an unsupported sample
//! format / rate / layout.  Through `avcodec_open2` those are rejected one
//! step earlier by the codec descriptor checks (`CODEC_SAMPLEFMTS`,
//! `CODEC_SAMPLERATES`, `CODEC_CH_LAYOUTS`) with `AVERROR(EINVAL)`, so the
//! `Encoder::open` impl performs those checks and reports `EINVAL`; the
//! literal [`PcmBlurayEncoder::encode_init`] keeps the `AVERROR_BUG`
//! behaviour and is exercised directly by the tests.
//!
//! # Traps / documented limits
//!
//! * **7.1 S32 has no `>> 8`.**  See above; the oracle fixtures pin it.
//! * **`do { … } while (--samples)` with `nb_samples <= 0`** runs once and
//!   then underflows in C (out-of-bounds write, UB).  The Rust port uses
//!   `for _ in 0..samples`, which is a no-op for `samples <= 0`, so an empty
//!   frame yields just the 4-byte header instead of corrupting memory.
//! * **`AV_WB16(data, pkt_size - 4)` truncates to 16 bits** when the payload
//!   exceeds 65535 bytes (the Blu-ray spec limit); the port reproduces the
//!   truncation exactly.
//! * **`ff_get_encode_buffer` guard**: `size > INT_MAX - 64` is rejected with
//!   `AVERROR(EINVAL)`; the port mirrors the guard before allocating.
//! * **Native-endian reads**: frame samples are read with
//!   `from_ne_bytes`, matching C's `(const int16_t *)frame->data[0]` cast on
//!   the host endianness.  The BE output is endian-independent.
//! * **`av_channel_layout_subset(&ch_layout, ~0)`** returns the mask itself
//!   for `AV_CHANNEL_ORDER_NATIVE`/`AMBISONIC` and the mask∩map for `CUSTOM`.
//!   The Rust `AVCodecParameters::ch_layout` model only carries
//!   `(mask, nb_channels)` (the native case), so `encode_init` switches on
//!   the mask directly.
//! * **`nb_channels` is not cross-checked against the mask** (upstream
//!   doesn't either): `num_dest_channels` comes from `nb_channels`, the remap
//!   switch from the mask.  A mismatched pair (e.g. stereo mask with 3
//!   channels) encodes exactly as the C does.
//! * **`avcodec_open2` mono-planar substitution** (`nb_channels == 1` and a
//!   planar format whose packed sibling is supported, e.g. `s16p`→`s16`) is
//!   a generic-layer behaviour, not part of this file; it is not modelled.
//! * Packet timestamps: the generic encode layer copies `pts`, sets
//!   `dts = pts` and derives `duration` from `nb_samples`; the port copies
//!   `pts` / `pkt_duration` / `time_base` from the frame like the other
//!   encoders in this crate.
//! * `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE` is advertised upstream; the
//!   `opaque` plumbing lives in the generic layer, not here.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_BLURAY;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVERROR_BUG, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame,
    AVPacket, AV_INPUT_BUFFER_PADDING_SIZE,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// `AV_CH_LAYOUT_*` (libavutil/channel_layout.h) — the ten layouts advertised
// by `CODEC_CH_LAYOUTS`, in the order the upstream switches test them.
const LAYOUT_MONO: u64 = 0x4;
const LAYOUT_STEREO: u64 = 0x3;
const LAYOUT_SURROUND: u64 = 0x7;
const LAYOUT_2_1: u64 = 0x103;
const LAYOUT_4POINT0: u64 = 0x107;
const LAYOUT_2_2: u64 = 0x603;
const LAYOUT_5POINT0: u64 = 0x607;
const LAYOUT_5POINT1: u64 = 0x60F;
const LAYOUT_7POINT0: u64 = 0x637;
const LAYOUT_7POINT1: u64 = 0x63F;

/// `BlurayPCMEncContext` — encoder private state (`avctx->priv_data`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlurayPCMEncContext {
    /// `header`: packed configuration word prepended to every packet.
    pub header: u16,
}

/// Read a native-endian `u16` from a plane, zero past the end (the C reader
/// trusts the frame allocation; the safe layer zero-fills instead).
#[inline]
fn rd_u16(src: &[u8], pos: usize) -> u16 {
    let mut b = [0u8; 2];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    u16::from_ne_bytes(b)
}

/// Read a native-endian `i32` from a plane, zero past the end.
#[inline]
fn rd_i32(src: &[u8], pos: usize) -> i32 {
    let mut b = [0u8; 4];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    i32::from_ne_bytes(b)
}

/// `bytestream2_put_be16u()` (unchecked write; panics past the end like the
/// C would corrupt memory).
#[inline]
fn put_be16(out: &mut [u8], pos: &mut usize, v: u16) {
    out[*pos..*pos + 2].copy_from_slice(&v.to_be_bytes());
    *pos += 2;
}

/// `bytestream2_put_be24u()` — low 24 bits, big endian.
#[inline]
fn put_be24(out: &mut [u8], pos: &mut usize, v: u32) {
    out[*pos] = (v >> 16) as u8;
    out[*pos + 1] = (v >> 8) as u8;
    out[*pos + 2] = v as u8;
    *pos += 3;
}

/// `bytestream2_put_ne16/ne24(&pb, 0)` — the value is zero, so the native
/// endianness is irrelevant: 2 or 3 zero bytes.
#[inline]
fn put_zero(out: &mut [u8], pos: &mut usize, n: usize) {
    out[*pos..*pos + n].fill(0);
    *pos += n;
}

/// `ff_pcm_bluray_encoder` — "PCM signed 16|20|24-bit big-endian for
/// Blu-ray media".
#[derive(Debug, Default)]
pub struct PcmBlurayEncoder {
    /// `BlurayPCMEncContext` (the C `priv_data`).
    ctx: BlurayPCMEncContext,
    /// `avctx->sample_fmt` captured by `pcm_bluray_encode_init`.
    sample_fmt: i32,
    /// `avctx->ch_layout.nb_channels` captured by the init.
    nb_channels: i32,
    /// `avctx->ch_layout.u.mask` captured by the init (remap switch).
    mask: u64,
    /// `avctx->frame_size` (240 for S16, 360 for S32).
    frame_size: i32,
    /// `avctx->bits_per_coded_sample` (16 for S16, 24 for S32).
    bits_per_coded_sample: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl PcmBlurayEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `avctx->frame_size` after `pcm_bluray_encode_init` (240 for S16,
    /// 360 for S32).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `avctx->bits_per_coded_sample` after the init (16 / 24).
    #[must_use]
    pub fn bits_per_coded_sample(&self) -> i32 {
        self.bits_per_coded_sample
    }

    /// The private context (`BlurayPCMEncContext`, i.e. `s->header`).
    #[must_use]
    pub fn context(&self) -> &BlurayPCMEncContext {
        &self.ctx
    }

    /// `pcm_bluray_encode_init()` — literal port.
    ///
    /// Returns `AVERROR_BUG` for an unsupported sample format, sample rate
    /// or channel layout.  Fields are written as the C writes them: a
    /// failure in the rate/layout switch leaves `bits_per_coded_sample`
    /// set (when the format was valid) but `frame_size`/`header` untouched.
    pub fn encode_init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // switch (avctx->sample_fmt)
        let (frame_size, quant) = match par.format {
            AV_SAMPLE_FMT_S16 => {
                self.bits_per_coded_sample = 16;
                (240, 1u16)
            }
            AV_SAMPLE_FMT_S32 => {
                self.bits_per_coded_sample = 24;
                (360, 3u16)
            }
            _ => return Err(AVERROR_BUG),
        };

        // switch (avctx->sample_rate)
        let freq = match par.sample_rate {
            48000 => 1u16,
            96000 => 4,
            192000 => 5,
            _ => return Err(AVERROR_BUG),
        };

        // switch (av_channel_layout_subset(&avctx->ch_layout, ~(uint64_t)0))
        // For NATIVE/AMBISONIC orders the subset is the mask itself; the
        // Rust parameter model only carries the native (mask, nb_channels)
        // pair, so the mask is switched on directly.
        let ch_layout = match par.ch_layout.mask {
            LAYOUT_MONO => 1u16,
            LAYOUT_STEREO => 3,
            LAYOUT_SURROUND => 4,
            LAYOUT_2_1 => 5,
            LAYOUT_4POINT0 => 6,
            LAYOUT_2_2 => 7,
            LAYOUT_5POINT0 => 8,
            LAYOUT_5POINT1 => 9,
            LAYOUT_7POINT0 => 10,
            LAYOUT_7POINT1 => 11,
            _ => return Err(AVERROR_BUG),
        };

        // s->header = (((ch_layout << 4) | freq) << 8) | (quant << 6);
        // Max value 46528, so u16 arithmetic cannot overflow.
        self.ctx.header = (((ch_layout << 4) | freq) << 8) | (quant << 6);
        self.sample_fmt = par.format;
        self.nb_channels = par.ch_layout.nb_channels;
        self.mask = par.ch_layout.mask;
        self.frame_size = frame_size;
        Ok(())
    }

    /// `pcm_bluray_encode_frame()` — literal port.  One frame in, one
    /// packet out.
    pub fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        let s16 = self.sample_fmt == AV_SAMPLE_FMT_S16;

        // num_dest_channels = FFALIGN(avctx->ch_layout.nb_channels, 2)
        let num_dest_channels = self.nb_channels.wrapping_add(1) & !1;
        // sample_size = (num_dest_channels * (S16 ? 16 : 24)) >> 3
        let sample_size = num_dest_channels.wrapping_mul(if s16 { 16 } else { 24 }) >> 3;
        let samples = frame.nb_samples;
        // unsigned pkt_size = sample_size * samples + 4;  (C int product
        // wraps under -fwrapv, then converts to unsigned)
        let pkt_size = sample_size.wrapping_mul(samples).wrapping_add(4) as u32;

        // ff_get_encode_buffer(): size < 0 || size > INT_MAX - 64 → EINVAL.
        // pkt_size is unsigned, so only the upper bound can trigger.
        if pkt_size > (i32::MAX - AV_INPUT_BUFFER_PADDING_SIZE as i32) as u32 {
            return Err(AVERROR_EINVAL);
        }

        let mut out = vec![0u8; pkt_size as usize];
        let mut pos = 0usize;
        // AV_WB16(avpkt->data, pkt_size - 4); AV_WB16(avpkt->data + 2, s->header)
        put_be16(&mut out, &mut pos, pkt_size.wrapping_sub(4) as u16);
        put_be16(&mut out, &mut pos, self.ctx.header);

        let src = frame.plane(0);
        let mut rpos = 0usize;

        match self.mask {
            // Cases with the same number of source and coded channels.
            LAYOUT_STEREO | LAYOUT_4POINT0 | LAYOUT_2_2 => {
                // samples *= num_dest_channels
                let n = samples.wrapping_mul(num_dest_channels);
                for _ in 0..n {
                    if s16 {
                        put_be16(&mut out, &mut pos, rd_u16(src, rpos));
                        rpos += 2;
                    } else {
                        put_be24(&mut out, &mut pos, (rd_i32(src, rpos) >> 8) as u32);
                        rpos += 4;
                    }
                }
            }
            // Cases where the number of source channels = coded channels - 1
            // (odd layouts get one silent padding channel per frame).
            LAYOUT_MONO | LAYOUT_SURROUND | LAYOUT_2_1 | LAYOUT_5POINT0 => {
                for _ in 0..samples {
                    for _ in 0..self.nb_channels {
                        if s16 {
                            put_be16(&mut out, &mut pos, rd_u16(src, rpos));
                            rpos += 2;
                        } else {
                            put_be24(&mut out, &mut pos, (rd_i32(src, rpos) >> 8) as u32);
                            rpos += 4;
                        }
                    }
                    if s16 {
                        put_zero(&mut out, &mut pos, 2);
                    } else {
                        put_zero(&mut out, &mut pos, 3);
                    }
                }
            }
            // Remapping: L, R, C, LBack, RBack, LF.
            LAYOUT_5POINT1 => {
                for _ in 0..samples {
                    if s16 {
                        for &i in &[0usize, 1, 2, 4, 5, 3] {
                            put_be16(&mut out, &mut pos, rd_u16(src, rpos + 2 * i));
                        }
                        rpos += 12;
                    } else {
                        for &i in &[0usize, 1, 2, 4, 5, 3] {
                            put_be24(&mut out, &mut pos, (rd_i32(src, rpos + 4 * i) >> 8) as u32);
                        }
                        rpos += 24;
                    }
                }
            }
            // Remapping: L, R, C, LSide, LBack, RBack, RSide, <unused>.
            LAYOUT_7POINT0 => {
                for _ in 0..samples {
                    if s16 {
                        for &i in &[0usize, 1, 2, 5, 3, 4, 6] {
                            put_be16(&mut out, &mut pos, rd_u16(src, rpos + 2 * i));
                        }
                        rpos += 14;
                        put_zero(&mut out, &mut pos, 2);
                    } else {
                        for &i in &[0usize, 1, 2, 5, 3, 4, 6] {
                            put_be24(&mut out, &mut pos, (rd_i32(src, rpos + 4 * i) >> 8) as u32);
                        }
                        rpos += 28;
                        put_zero(&mut out, &mut pos, 3);
                    }
                }
            }
            // Remapping: L, R, C, LSide, LBack, RBack, RSide, LF.
            LAYOUT_7POINT1 => {
                for _ in 0..samples {
                    if s16 {
                        for &i in &[0usize, 1, 2, 6, 4, 5, 7, 3] {
                            put_be16(&mut out, &mut pos, rd_u16(src, rpos + 2 * i));
                        }
                        rpos += 16;
                    } else {
                        // Upstream quirk: no `>> 8` here — the low 24 bits of
                        // the raw int32_t are written, unlike every other
                        // S32 branch.  Kept for bit-exactness.
                        for &i in &[0usize, 1, 2, 6, 4, 5, 7, 3] {
                            put_be24(&mut out, &mut pos, rd_i32(src, rpos + 4 * i) as u32);
                        }
                        rpos += 32;
                    }
                }
            }
            // Unreachable through Encoder::open (it validates the mask).
            _ => return Err(AVERROR_BUG),
        }

        // The C writes exactly pkt_size bytes through unchecked bytestream
        // helpers; a short/long fill here is a port bug.
        assert_eq!(pos, out.len(), "pcm_bluray_encode_frame must fill the packet exactly");

        let mut pkt = AVPacket::new(&out);
        pkt.pts = frame.pts;
        pkt.dts = frame.pts;
        pkt.duration = frame.pkt_duration;
        pkt.time_base = frame.time_base;
        Ok(pkt)
    }
}

impl Encoder for PcmBlurayEncoder {
    /// `avcodec_open2` + `pcm_bluray_encode_init`.  The descriptor checks
    /// (`CODEC_SAMPLEFMTS`, `CODEC_SAMPLERATES`, `CODEC_CH_LAYOUTS`) reject
    /// unsupported parameters with `AVERROR(EINVAL)` before the C `init`
    /// ever runs; the literal `AVERROR_BUG` path stays in
    /// [`PcmBlurayEncoder::encode_init`].
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if !matches!(par.format, AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S32) {
            return Err(AVERROR_EINVAL);
        }
        if !matches!(par.sample_rate, 48000 | 96000 | 192000) {
            return Err(AVERROR_EINVAL);
        }
        if !matches!(
            par.ch_layout.mask,
            LAYOUT_MONO
                | LAYOUT_STEREO
                | LAYOUT_SURROUND
                | LAYOUT_2_1
                | LAYOUT_4POINT0
                | LAYOUT_2_2
                | LAYOUT_5POINT0
                | LAYOUT_5POINT1
                | LAYOUT_7POINT0
                | LAYOUT_7POINT1
        ) {
            return Err(AVERROR_EINVAL);
        }
        self.encode_init(par)?;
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
                let pkt = self.encode_frame(f)?;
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
        AV_CODEC_ID_PCM_BLURAY
    }

    fn name(&self) -> &'static str {
        "pcm_bluray"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_BLURAY};
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_util::{AVBuffer, AVChannelLayout, AVRational};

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

    /// All ten layouts with their Blu-ray `ch_layout` code.
    const LAYOUTS: &[(u64, i32, u16)] = &[
        (LAYOUT_MONO, 1, 1),
        (LAYOUT_STEREO, 2, 3),
        (LAYOUT_SURROUND, 3, 4),
        (LAYOUT_2_1, 3, 5),
        (LAYOUT_4POINT0, 4, 6),
        (LAYOUT_2_2, 4, 7),
        (LAYOUT_5POINT0, 5, 8),
        (LAYOUT_5POINT1, 6, 9),
        (LAYOUT_7POINT0, 7, 10),
        (LAYOUT_7POINT1, 8, 11),
    ];

    #[test]
    fn pcm_blurayenc_header_table() {
        // header = (((ch_layout << 4) | freq) << 8) | (quant << 6)
        for (mask, nch, ch) in LAYOUTS {
            for (fmt, quant, fs, bpcs) in [
                (AV_SAMPLE_FMT_S16, 1u16, 240, 16),
                (AV_SAMPLE_FMT_S32, 3u16, 360, 24),
            ] {
                for (rate, freq) in [(48000, 1u16), (96000, 4), (192000, 5)] {
                    let want = (((*ch << 4) | freq) << 8) | (quant << 6);
                    let mut e = PcmBlurayEncoder::new();
                    let p = params(fmt, rate, *mask, *nch);
                    e.encode_init(&p).unwrap();
                    assert_eq!(e.context().header, want, "fmt={fmt} rate={rate} mask={mask:x}");
                    assert_eq!(e.frame_size(), fs);
                    assert_eq!(e.bits_per_coded_sample(), bpcs);
                }
            }
        }
    }

    #[test]
    fn pcm_blurayenc_init_failures_are_bug() {
        let mut e = PcmBlurayEncoder::new();
        // Bad sample format.
        assert_eq!(e.encode_init(&params(0, 48000, LAYOUT_STEREO, 2)), Err(AVERROR_BUG));
        // Bad sample rate (bits_per_coded_sample was already written).
        assert_eq!(e.encode_init(&params(AV_SAMPLE_FMT_S16, 44100, LAYOUT_STEREO, 2)), Err(AVERROR_BUG));
        assert_eq!(e.bits_per_coded_sample(), 16);
        assert_eq!(e.context().header, 0, "header untouched on failure");
        assert_eq!(e.frame_size(), 0, "frame_size untouched on failure");
        // Bad layout.
        assert_eq!(e.encode_init(&params(AV_SAMPLE_FMT_S16, 48000, 0x33, 4)), Err(AVERROR_BUG));
        // S32 bad rate keeps bpcs = 24.
        assert_eq!(e.encode_init(&params(AV_SAMPLE_FMT_S32, 22050, LAYOUT_STEREO, 2)), Err(AVERROR_BUG));
        assert_eq!(e.bits_per_coded_sample(), 24);
    }

    #[test]
    fn pcm_blurayenc_open_rejects_with_einval() {
        let mut e = PcmBlurayEncoder::new();
        assert_eq!(e.open(&params(0, 48000, LAYOUT_STEREO, 2)), Err(AVERROR_EINVAL));
        assert_eq!(e.open(&params(AV_SAMPLE_FMT_S16, 44100, LAYOUT_STEREO, 2)), Err(AVERROR_EINVAL));
        assert_eq!(e.open(&params(AV_SAMPLE_FMT_S16, 48000, 0x33, 4)), Err(AVERROR_EINVAL));
        // nb_channels is not cross-checked against the mask (upstream
        // doesn't either): a stereo mask with 3 channels opens fine.
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 3)).unwrap();
        assert_eq!(e.frame_size(), 240);
    }

    #[test]
    fn pcm_blurayenc_mono_s16_single_sample() {
        // LCG(1) = 0x3C88596C → i16 0x596C; mono gets a zero pad channel.
        let data: Vec<u8> = 0x596Cu16.to_ne_bytes().to_vec();
        let f = audio_frame(&data, 1, AV_SAMPLE_FMT_S16, 1, LAYOUT_MONO);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_MONO, 1)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(pkt.data(), &unhex("00041140596c0000"));
    }

    #[test]
    fn pcm_blurayenc_stereo_s32_shifts_down() {
        // S32 samples carry 24 bits in the top: 0x11223344 → be24(0x112233).
        let mut data = Vec::new();
        data.extend_from_slice(&0x11223344i32.to_ne_bytes());
        data.extend_from_slice(&(-0x123456i32).to_ne_bytes());
        let f = audio_frame(&data, 1, AV_SAMPLE_FMT_S32, 2, LAYOUT_STEREO);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S32, 48000, LAYOUT_STEREO, 2)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        // header: ch=3 freq=1 quant=3 → 0x31C0; payload 6 bytes.
        // 0x11223344 >> 8 = 0x00112233; -0x123456 = 0xFFEDCBAA, >> 8 = 0xFFFFFFED
        // → low 24 bits 0xFFEDCB.
        assert_eq!(pkt.data(), &unhex("000631c0112233ffedcb"));
    }

    #[test]
    fn pcm_blurayenc_71_s32_low24_quirk() {
        // Upstream writes the LOW 24 bits (no >> 8) in the 7.1 S32 remap.
        let mut data = Vec::new();
        for i in 0..8 {
            data.extend_from_slice(&0x11223344i32.wrapping_add(i).to_ne_bytes());
        }
        let f = audio_frame(&data, 1, AV_SAMPLE_FMT_S32, 8, LAYOUT_7POINT1);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S32, 48000, LAYOUT_7POINT1, 8)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        // Coded order: src[0,1,2,6,4,5,7,3], each LOW 24 bits, big endian:
        // 0x11223344 → 22 33 44, 0x11223345 → 22 33 45, …
        let want = unhex(
            "0018b1c0\
             223344223345223346\
             22334a22334822334922334b223347",
        );
        assert_eq!(pkt.data(), &want);
    }

    #[test]
    fn pcm_blurayenc_51_remap_order() {
        // S16 5.1: coded order L R C LBack RBack LF = src[0,1,2,4,5,3].
        let mut data = Vec::new();
        for i in 0..6 {
            data.extend_from_slice(&(0x1000u16 + i as u16).to_ne_bytes());
        }
        let f = audio_frame(&data, 1, AV_SAMPLE_FMT_S16, 6, LAYOUT_5POINT1);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_5POINT1, 6)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        let want = unhex(
            "000c9140\
             100010011002100410051003",
        );
        assert_eq!(pkt.data(), &want);
    }

    #[test]
    fn pcm_blurayenc_70_pad_channel() {
        // S16 7.0: coded order src[0,1,2,5,3,4,6] + one zero channel.
        let mut data = Vec::new();
        for i in 0..7 {
            data.extend_from_slice(&(0x2000u16 + i as u16).to_ne_bytes());
        }
        let f = audio_frame(&data, 1, AV_SAMPLE_FMT_S16, 7, LAYOUT_7POINT0);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_7POINT0, 7)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        let want = unhex(
            "0010a140\
             20002001200220052003200420060000",
        );
        assert_eq!(pkt.data(), &want);
    }

    #[test]
    fn pcm_blurayenc_empty_frame_header_only() {
        // C's do/while would underflow on nb_samples == 0 (UB); the port
        // emits just the 4-byte header.
        let f = audio_frame(&[], 0, AV_SAMPLE_FMT_S16, 2, LAYOUT_STEREO);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2)).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(pkt.data(), &unhex("00003140"));
    }

    #[test]
    fn pcm_blurayenc_pkt_size_guard() {
        // 24 bytes/sample * 100_000_000 samples overflows int32 exactly like
        // C -fwrapv; the unsigned pkt_size lands above INT_MAX-64 → EINVAL.
        let f = audio_frame(&[], 100_000_000, AV_SAMPLE_FMT_S32, 8, LAYOUT_7POINT1);
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S32, 48000, LAYOUT_7POINT1, 8)).unwrap();
        assert_eq!(e.encode_frame(&f).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn pcm_blurayenc_eagain_eof_semantics() {
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2)).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let f = audio_frame(&[0u8; 4], 1, AV_SAMPLE_FMT_S16, 2, LAYOUT_STEREO);
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(pkt.data().len(), 8);
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        e.send_frame(None).unwrap();
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
        assert_eq!(e.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn pcm_blurayenc_send_before_open() {
        let mut e = PcmBlurayEncoder::new();
        let f = audio_frame(&[0u8; 4], 1, AV_SAMPLE_FMT_S16, 2, LAYOUT_STEREO);
        assert_eq!(e.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn pcm_blurayenc_timestamps_copied_from_frame() {
        let mut e = PcmBlurayEncoder::new();
        e.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2)).unwrap();
        let mut f = audio_frame(&[0u8; 4], 1, AV_SAMPLE_FMT_S16, 2, LAYOUT_STEREO);
        f.pts = 42;
        f.pkt_duration = 1;
        f.time_base = AVRational::new(1, 48000);
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();
        assert_eq!(pkt.pts, 42);
        assert_eq!(pkt.dts, 42);
        assert_eq!(pkt.duration, 1);
        assert_eq!(pkt.time_base, AVRational::new(1, 48000));
    }

    #[test]
    fn pcm_blurayenc_codec_id_and_name() {
        let e = PcmBlurayEncoder::new();
        assert_eq!(e.codec_id(), AV_CODEC_ID_PCM_BLURAY);
        assert_eq!(e.name(), "pcm_bluray");
    }

    #[test]
    fn pcm_blurayenc_context_default() {
        assert_eq!(BlurayPCMEncContext::default(), BlurayPCMEncContext { header: 0 });
        let e = PcmBlurayEncoder::new();
        assert_eq!(e.context().header, 0);
    }
}
