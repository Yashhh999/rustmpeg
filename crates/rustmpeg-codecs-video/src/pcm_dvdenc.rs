//! PCM DVD encoder — literal port of `libavcodec/pcm-dvdenc.c`
//! (FFmpeg release/9.1).
//!
//! `ff_pcm_dvd_encoder` ("pcm_dvd", `AV_CODEC_ID_PCM_DVD`) encodes
//! `AV_SAMPLE_FMT_S16` / `AV_SAMPLE_FMT_S32` audio at 48 or 96 kHz for
//! DVD-Video LPCM. Every packet is a 3-byte header followed by
//! big-endian samples:
//!
//! ```text
//! header[0] = 0x0c
//! header[1] = (quant << 6) | (freq << 4) | (nb_channels - 1)
//! header[2] = 0x80
//! ```
//!
//! with `quant` 0 for S16 / 2 for S32 (24-bit) and `freq` 0 for 48 kHz /
//! 1 for 96 kHz.
//!
//! # Sample packing
//!
//! * **S16** — samples are written verbatim as big-endian `i16`
//!   (`bytestream2_put_be16(&pb, *src16++)`). Block geometry:
//!   `samples_per_block = 1`, `block_size = 2 * nb_channels`,
//!   `frame_size = 2008 / block_size`.
//! * **S32** — each sample carries 24 valid bits, left-justified in the
//!   `i32` (`v >> 8` is the 24-bit value). Samples are packed in groups
//!   of four: four big-endian `v >> 16` half-words, then four
//!   `(v >> 8) & 0xff` low bytes. **Mono is special-cased**: two pairs
//!   share one group (`BE16(v0>>16), BE16(v1>>16), byte(v0>>8),
//!   byte(v1>>8)`, twice per block). Block geometry
//!   (`pcm_dvd_encode_init`):
//!
//!   | nb_channels   | block_size            | samples_per_block | groups_per_block |
//!   |---------------|-----------------------|-------------------|------------------|
//!   | 1, 2, 4       | `4 * bits / 8` = 12   | `4 / nb_channels` | 1                |
//!   | 8             | `8 * bits / 8` = 24   | 1                 | 2                |
//!   | other (6)     | `4 * nb_channels * bits / 8` | 4          | nb_channels      |
//!
//!   `frame_size = FFALIGN(2008 / block_size, samples_per_block)`.
//!
//! `pcm_dvd_encode_frame` drops any trailing partial block:
//! `blocks = nb_samples / samples_per_block`; a frame with `blocks == 0`
//! produces **no packet at all** (the encode callback returns 0 with
//! `got_packet = 0`). S16 encodes every sample because
//! `samples_per_block == 1`.
//!
//! # Generic-layer modelling
//!
//! * `open()` folds the `avcodec_open2()` descriptor checks
//!   (`CODEC_SAMPLERATES(48000, 96000)`,
//!   `CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32)`,
//!   `CODEC_CH_LAYOUTS(AV_CHANNEL_LAYOUT_MONO, AV_CHANNEL_LAYOUT_STEREO,
//!   AV_CHANNEL_LAYOUT_5POINT1, AV_CHANNEL_LAYOUT_7POINT1)`) plus the
//!   `pcm_dvd_encode_init()` bitrate guard (`bit_rate > 9800000` →
//!   `AVERROR(EINVAL)`) into one function, like the other encoders in
//!   this crate. The channel-layout check compares the
//!   `AV_CH_LAYOUT_*` mask and requires `nb_channels` to equal the
//!   mask popcount (mirroring `av_channel_layout_compare` +
//!   `av_channel_layout_check`).
//! * Packet timestamps follow the crate convention: `pts`/`dts` from the
//!   frame, `duration` from `pkt_duration`, `time_base` copied.
//! * The generic `encode_send_frame_internal()` frame-size validation
//!   (`nb_samples > frame_size` → `AVERROR(EINVAL)`, last-frame
//!   tracking) is NOT modelled: the port accepts any `nb_samples`,
//!   exactly like the C callback does when driven directly.
//! * The mono planar→packed aliasing of `encode_preinit_audio()`
//!   (`S16P`/`S32P` with one channel) is NOT modelled.
//! * `ff_get_encode_buffer()`'s size guard (`pkt_size > INT_MAX - 64` →
//!   `AVERROR(EINVAL)`) IS modelled; `pkt_size < 3` (only reachable with
//!   negative `nb_samples`, where the C overflows its packet buffer —
//!   undefined behaviour) also returns `AVERROR(EINVAL)`.
//!
//! # Limits
//!
//! * Reads past the end of the frame plane yield zero (the C code would
//!   read out of bounds; the safe layer cannot).
//! * Sample reads are native-endian, matching the C casts on the host
//!   (`AVFrame` audio planes are host-endian).
//! * `av_log` calls are dropped (no log context); return values unchanged.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::unnecessary_wraps
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PCM_DVD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVFrame, AVPacket, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AVERROR_EOF, AVERROR_INVALIDDATA,
};
use std::collections::VecDeque;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

// `AV_CH_LAYOUT_*` masks (libavutil/channel_layout.h) accepted by
// `CODEC_CH_LAYOUTS(AV_CHANNEL_LAYOUT_MONO, AV_CHANNEL_LAYOUT_STEREO,
// AV_CHANNEL_LAYOUT_5POINT1, AV_CHANNEL_LAYOUT_7POINT1)`.
const LAYOUT_MONO: u64 = 0x4;
const LAYOUT_STEREO: u64 = 0x3;
const LAYOUT_5POINT1: u64 = 0x60F;
const LAYOUT_7POINT1: u64 = 0x63F;

/// Read a native-endian `u16` from a plane, zero past the end (the C reader
/// trusts the frame allocation; the safe layer zero-fills instead).
fn rd_u16(src: &[u8], pos: usize) -> u16 {
    let mut b = [0u8; 2];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    u16::from_ne_bytes(b)
}

/// Read a native-endian `i32` from a plane, zero past the end.
fn rd_i32(src: &[u8], pos: usize) -> i32 {
    let mut b = [0u8; 4];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = src.get(pos + i).copied().unwrap_or(0);
    }
    i32::from_ne_bytes(b)
}

/// `ff_pcm_dvd_encoder` — PCM signed 16|20|24-bit big-endian for DVD-Video.
#[derive(Debug)]
pub struct PcmDvdEncoder {
    /// `PCMDVDContext.header` (3 bytes prepended to every packet).
    header: [u8; 3],
    /// `PCMDVDContext.block_size`.
    block_size: i32,
    /// `PCMDVDContext.samples_per_block`.
    samples_per_block: i32,
    /// `PCMDVDContext.groups_per_block` (0 for S16: the C leaves it unset
    /// and `priv_data` is zeroed by `avcodec_open2`).
    groups_per_block: i32,
    /// `avctx->sample_fmt` (the resolved `AV_SAMPLE_FMT_S16`/`S32`).
    sample_fmt: i32,
    /// `avctx->ch_layout.nb_channels`.
    nb_channels: i32,
    /// `avctx->sample_rate`.
    sample_rate: i32,
    /// `avctx->bits_per_coded_sample` (16 or 24).
    bits_per_coded_sample: i32,
    /// `avctx->block_align`.
    block_align: i32,
    /// `avctx->bit_rate`.
    bit_rate: i64,
    /// `avctx->frame_size`.
    frame_size: i32,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
}

impl Default for PcmDvdEncoder {
    fn default() -> Self {
        Self {
            header: [0; 3],
            block_size: 0,
            samples_per_block: 0,
            groups_per_block: 0,
            sample_fmt: -1, // AV_SAMPLE_FMT_NONE
            nb_channels: 0,
            sample_rate: 0,
            bits_per_coded_sample: 0,
            block_align: 0,
            bit_rate: 0,
            frame_size: 0,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl PcmDvdEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `PCMDVDContext.header` / `avctx->frame_size`-adjacent state as
    /// installed by `pcm_dvd_encode_init`.
    #[must_use]
    pub fn header(&self) -> &[u8; 3] {
        &self.header
    }

    /// `PCMDVDContext.block_size`.
    #[must_use]
    pub fn block_size(&self) -> i32 {
        self.block_size
    }

    /// `PCMDVDContext.samples_per_block`.
    #[must_use]
    pub fn samples_per_block(&self) -> i32 {
        self.samples_per_block
    }

    /// `PCMDVDContext.groups_per_block`.
    #[must_use]
    pub fn groups_per_block(&self) -> i32 {
        self.groups_per_block
    }

    /// `avctx->sample_fmt`.
    #[must_use]
    pub fn sample_fmt(&self) -> i32 {
        self.sample_fmt
    }

    /// `avctx->ch_layout.nb_channels`.
    #[must_use]
    pub fn nb_channels(&self) -> i32 {
        self.nb_channels
    }

    /// `avctx->sample_rate`.
    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    /// `avctx->bits_per_coded_sample`.
    #[must_use]
    pub fn bits_per_coded_sample(&self) -> i32 {
        self.bits_per_coded_sample
    }

    /// `avctx->block_align`.
    #[must_use]
    pub fn block_align(&self) -> i32 {
        self.block_align
    }

    /// `avctx->bit_rate`.
    #[must_use]
    pub fn bit_rate(&self) -> i64 {
        self.bit_rate
    }

    /// `avctx->frame_size`.
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        self.frame_size
    }

    /// `pcm_dvd_encode_init()` plus the `avcodec_open2()` descriptor checks.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_SAMPLERATES(48000, 96000)
        let freq = match par.sample_rate {
            48000 => 0,
            96000 => 1,
            _ => return Err(AVERROR_EINVAL),
        };
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32)
        let quant = match par.format {
            AV_SAMPLE_FMT_S16 => 0,
            AV_SAMPLE_FMT_S32 => 2,
            _ => return Err(AVERROR_EINVAL),
        };
        // CODEC_CH_LAYOUTS(...): av_channel_layout_compare() against the
        // four native layouts (mask + nb_channels must both match) and
        // av_channel_layout_check() (nb_channels == popcount(mask)).
        let nb_channels = par.ch_layout.nb_channels;
        let mask = par.ch_layout.mask;
        if !matches!(
            mask,
            LAYOUT_MONO | LAYOUT_STEREO | LAYOUT_5POINT1 | LAYOUT_7POINT1
        ) || nb_channels <= 0
            || nb_channels != mask.count_ones() as i32
        {
            return Err(AVERROR_EINVAL);
        }

        // --- pcm_dvd_encode_init() ---
        // avctx->bits_per_coded_sample = 16 + quant * 4;
        let bits_per_coded_sample = 16 + quant * 4;
        // avctx->block_align = nb_channels * bits_per_coded_sample / 8;
        let block_align = nb_channels * bits_per_coded_sample / 8;
        // avctx->bit_rate = block_align * 8LL * sample_rate;
        let bit_rate = i64::from(block_align) * 8 * i64::from(par.sample_rate);
        if bit_rate > 9_800_000 {
            // "Too big bitrate: reduce sample rate, bitdepth or channels."
            return Err(AVERROR_EINVAL);
        }

        let (block_size, samples_per_block, groups_per_block, frame_size);
        if par.format == AV_SAMPLE_FMT_S16 {
            // samples_per_block = 1; block_size = nb_channels * 2;
            // frame_size = 2008 / block_size;
            // (groups_per_block stays 0: the C leaves it unset.)
            samples_per_block = 1;
            block_size = nb_channels * 2;
            groups_per_block = 0;
            frame_size = 2008 / block_size;
        } else {
            match nb_channels {
                1 | 2 | 4 => {
                    // one group has all the samples needed
                    block_size = 4 * bits_per_coded_sample / 8;
                    samples_per_block = 4 / nb_channels;
                    groups_per_block = 1;
                }
                8 => {
                    // two groups have all the samples needed
                    block_size = 8 * bits_per_coded_sample / 8;
                    samples_per_block = 1;
                    groups_per_block = 2;
                }
                _ => {
                    // need nb_channels groups
                    block_size = 4 * nb_channels * bits_per_coded_sample / 8;
                    samples_per_block = 4;
                    groups_per_block = nb_channels;
                }
            }
            // frame_size = FFALIGN(2008 / block_size, samples_per_block);
            // (samples_per_block is 1, 2 or 4, so the bitwise form is exact.)
            let fs = 2008 / block_size;
            frame_size = (fs + samples_per_block - 1) & !(samples_per_block - 1);
        }

        // s->header[0] = 0x0c;
        // s->header[1] = (quant << 6) | (freq << 4) | (nb_channels - 1);
        // s->header[2] = 0x80;
        self.header[0] = 0x0c;
        self.header[1] = ((quant << 6) | (freq << 4) | (nb_channels - 1)) as u8;
        self.header[2] = 0x80;
        self.block_size = block_size;
        self.samples_per_block = samples_per_block;
        self.groups_per_block = groups_per_block;
        self.sample_fmt = par.format;
        self.nb_channels = nb_channels;
        self.sample_rate = par.sample_rate;
        self.bits_per_coded_sample = bits_per_coded_sample;
        self.block_align = block_align;
        self.bit_rate = bit_rate;
        self.frame_size = frame_size;
        Ok(())
    }

    /// `pcm_dvd_encode_frame()`: returns the packet, or `Ok(None)` when the
    /// frame holds no complete block (`blocks == 0` → no packet).
    fn encode_frame(&self, frame: &AVFrame) -> Result<Option<AVPacket>, i32> {
        // int samples = frame->nb_samples * avctx->ch_layout.nb_channels;
        // (C int product; only used as a loop count, so wrapping is exact.)
        let samples = frame.nb_samples.wrapping_mul(self.nb_channels);
        // int64_t pkt_size =
        //     (int64_t)(frame->nb_samples / s->samples_per_block) * s->block_size + 3;
        let pkt_size =
            i64::from(frame.nb_samples / self.samples_per_block) * i64::from(self.block_size) + 3;
        // int blocks = (pkt_size - 3) / s->block_size;
        let blocks = (pkt_size - 3) / i64::from(self.block_size);
        if blocks == 0 {
            return Ok(None);
        }
        // ff_get_encode_buffer(): `size < 0 || size > INT_MAX -
        // AV_INPUT_BUFFER_PADDING_SIZE` → AVERROR(EINVAL). Unreachable for
        // frames the generic layer accepts (nb_samples <= frame_size), but
        // modelled so adversarial nb_samples cannot OOM the allocator.
        // `pkt_size < 3` only arises for negative nb_samples (C undefined
        // behaviour: the 3-byte header copy would overflow a < 3-byte
        // packet); the port returns EINVAL instead of panicking.
        if pkt_size < 3 || pkt_size > i64::from(i32::MAX) - 64 {
            return Err(AVERROR_EINVAL);
        }

        let mut out = vec![0u8; pkt_size as usize];
        // memcpy(avpkt->data, s->header, 3);
        out[..3].copy_from_slice(&self.header);

        // src16 = (const int16_t *)frame->data[0];
        // src32 = (const int32_t *)frame->data[0];
        let src = frame.plane(0);
        let mut pos = 0usize;
        let mut o = 3usize;

        if self.sample_fmt == AV_SAMPLE_FMT_S16 {
            // do { bytestream2_put_be16(&pb, *src16++); } while (--samples);
            for _ in 0..samples {
                let v = rd_u16(src, pos);
                pos += 2;
                out[o..o + 2].copy_from_slice(&v.to_be_bytes());
                o += 2;
            }
        } else if self.nb_channels == 1 {
            // do {
            //     for (int i = 2; i; i--) {
            //         bytestream2_put_be16(&pb, src32[0] >> 16);
            //         bytestream2_put_be16(&pb, src32[1] >> 16);
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //     }
            // } while (--blocks);
            for _ in 0..blocks {
                for _ in 0..2 {
                    let v0 = rd_i32(src, pos);
                    let v1 = rd_i32(src, pos + 4);
                    out[o..o + 2].copy_from_slice(&((v0 >> 16) as u16).to_be_bytes());
                    out[o + 2..o + 4].copy_from_slice(&((v1 >> 16) as u16).to_be_bytes());
                    out[o + 4] = (v0 >> 8) as u8;
                    out[o + 5] = (v1 >> 8) as u8;
                    o += 6;
                    pos += 8;
                }
            }
        } else {
            // do {
            //     for (int i = s->groups_per_block; i; i--) {
            //         bytestream2_put_be16(&pb, src32[0] >> 16);
            //         bytestream2_put_be16(&pb, src32[1] >> 16);
            //         bytestream2_put_be16(&pb, src32[2] >> 16);
            //         bytestream2_put_be16(&pb, src32[3] >> 16);
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //         bytestream2_put_byte(&pb, (uint8_t)((*src32++) >> 8));
            //     }
            // } while (--blocks);
            for _ in 0..blocks {
                for _ in 0..self.groups_per_block {
                    let v0 = rd_i32(src, pos);
                    let v1 = rd_i32(src, pos + 4);
                    let v2 = rd_i32(src, pos + 8);
                    let v3 = rd_i32(src, pos + 12);
                    out[o..o + 2].copy_from_slice(&((v0 >> 16) as u16).to_be_bytes());
                    out[o + 2..o + 4].copy_from_slice(&((v1 >> 16) as u16).to_be_bytes());
                    out[o + 4..o + 6].copy_from_slice(&((v2 >> 16) as u16).to_be_bytes());
                    out[o + 6..o + 8].copy_from_slice(&((v3 >> 16) as u16).to_be_bytes());
                    out[o + 8] = (v0 >> 8) as u8;
                    out[o + 9] = (v1 >> 8) as u8;
                    out[o + 10] = (v2 >> 8) as u8;
                    out[o + 11] = (v3 >> 8) as u8;
                    o += 12;
                    pos += 16;
                }
            }
        }

        let mut pkt = AVPacket::new(&out);
        pkt.pts = frame.pts;
        pkt.dts = frame.pts;
        pkt.duration = frame.pkt_duration;
        pkt.time_base = frame.time_base;
        Ok(Some(pkt))
    }
}

impl Encoder for PcmDvdEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // avcodec_open2() allocates priv_data zeroed; mirror that so a
        // re-open cannot observe stale PCMDVDContext fields.
        self.header = [0; 3];
        self.block_size = 0;
        self.samples_per_block = 0;
        self.groups_per_block = 0;
        self.queue.clear();
        self.flushed = false;
        self.init(par)?;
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
                if let Some(pkt) = self.encode_frame(f)? {
                    self.queue.push_back(pkt);
                }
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
        AV_CODEC_ID_PCM_DVD
    }

    fn name(&self) -> &'static str {
        "pcm_dvd"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD};
    use rustmpeg_codec_core::codec_par::ChannelLayout;
    use rustmpeg_util::{
        AVBuffer, AVChannelLayout, AVRational, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16P,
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

    fn audio_frame(data: &[u8], nb_samples: i32, channels: i32, fmt: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.nb_samples = nb_samples;
        f.format = fmt;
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

    fn params(fmt: i32, rate: i32, mask: u64, channels: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_PCM_DVD);
        p.format = fmt;
        p.sample_rate = rate;
        p.ch_layout = ChannelLayout { mask, nb_channels: channels };
        p
    }

    fn open(fmt: i32, rate: i32, mask: u64, channels: i32) -> PcmDvdEncoder {
        let mut enc = PcmDvdEncoder::new();
        enc.open(&params(fmt, rate, mask, channels)).unwrap();
        enc
    }

    /// Feed one frame and return the packet (panics if none).
    fn encode_one(enc: &mut PcmDvdEncoder, data: &[u8], nb_samples: i32, channels: i32, fmt: i32) -> AVPacket {
        let f = audio_frame(data, nb_samples, channels, fmt);
        enc.send_frame(Some(&f)).unwrap();
        enc.receive_packet().unwrap()
    }

    /// `(fmt, rate, channels, mask, header, block_size, spb, gpb, frame_size, bits, block_align, bit_rate)`
    /// for every (fmt, rate, channels) combination — expected values taken
    /// from the gcc `-O2 -fwrapv` oracle of the verbatim C (see
    /// tests/oracle_video_pcm_dvdenc.rs).
    const INIT_TABLE: &[(i32, i32, i32, u64, &str, i32, i32, i32, i32, i32, i32, i64)] = &[
        (AV_SAMPLE_FMT_S16, 48000, 1, LAYOUT_MONO, "0c0080", 2, 1, 0, 1004, 16, 2, 768000),
        (AV_SAMPLE_FMT_S16, 48000, 2, LAYOUT_STEREO, "0c0180", 4, 1, 0, 502, 16, 4, 1536000),
        (AV_SAMPLE_FMT_S16, 48000, 6, LAYOUT_5POINT1, "0c0580", 12, 1, 0, 167, 16, 12, 4608000),
        (AV_SAMPLE_FMT_S16, 48000, 8, LAYOUT_7POINT1, "0c0780", 16, 1, 0, 125, 16, 16, 6144000),
        (AV_SAMPLE_FMT_S16, 96000, 1, LAYOUT_MONO, "0c1080", 2, 1, 0, 1004, 16, 2, 1536000),
        (AV_SAMPLE_FMT_S16, 96000, 2, LAYOUT_STEREO, "0c1180", 4, 1, 0, 502, 16, 4, 3072000),
        (AV_SAMPLE_FMT_S16, 96000, 6, LAYOUT_5POINT1, "0c1580", 12, 1, 0, 167, 16, 12, 9216000),
        (AV_SAMPLE_FMT_S32, 48000, 1, LAYOUT_MONO, "0c8080", 12, 4, 1, 168, 24, 3, 1152000),
        (AV_SAMPLE_FMT_S32, 48000, 2, LAYOUT_STEREO, "0c8180", 12, 2, 1, 168, 24, 6, 2304000),
        (AV_SAMPLE_FMT_S32, 48000, 6, LAYOUT_5POINT1, "0c8580", 72, 4, 6, 28, 24, 18, 6912000),
        (AV_SAMPLE_FMT_S32, 48000, 8, LAYOUT_7POINT1, "0c8780", 24, 1, 2, 83, 24, 24, 9216000),
        (AV_SAMPLE_FMT_S32, 96000, 1, LAYOUT_MONO, "0c9080", 12, 4, 1, 168, 24, 3, 2304000),
        (AV_SAMPLE_FMT_S32, 96000, 2, LAYOUT_STEREO, "0c9180", 12, 2, 1, 168, 24, 6, 4608000),
    ];

    #[test]
    fn init_fields_all_combos() {
        for &(fmt, rate, ch, mask, hdr, bs, spb, gpb, fs, bits, ba, br) in INIT_TABLE {
            let enc = open(fmt, rate, mask, ch);
            assert_eq!(enc.header(), &unhex(hdr)[..], "header fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.block_size(), bs, "block_size fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.samples_per_block(), spb, "spb fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.groups_per_block(), gpb, "gpb fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.frame_size(), fs, "frame_size fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.bits_per_coded_sample(), bits, "bits fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.block_align(), ba, "block_align fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.bit_rate(), br, "bit_rate fmt={fmt} rate={rate} ch={ch}");
            assert_eq!(enc.sample_fmt(), fmt);
            assert_eq!(enc.nb_channels(), ch);
            assert_eq!(enc.sample_rate(), rate);
        }
    }

    #[test]
    fn open_rejects_bitrate_over_9800000() {
        // The three combinations whose bit_rate exceeds 9800000:
        // s16/96k/8ch = 12288000, s32/96k/6ch = 13824000, s32/96k/8ch = 18432000.
        for &(fmt, rate, ch, mask) in &[
            (AV_SAMPLE_FMT_S16, 96000, 8, LAYOUT_7POINT1),
            (AV_SAMPLE_FMT_S32, 96000, 6, LAYOUT_5POINT1),
            (AV_SAMPLE_FMT_S32, 96000, 8, LAYOUT_7POINT1),
        ] {
            let mut enc = PcmDvdEncoder::new();
            assert_eq!(
                enc.open(&params(fmt, rate, mask, ch)),
                Err(AVERROR_EINVAL),
                "fmt={fmt} rate={rate} ch={ch}"
            );
        }
    }

    #[test]
    fn open_rejects_bad_params() {
        let mut enc = PcmDvdEncoder::new();
        // sample rate
        for rate in [0, 44100, 32000, 192000, -1] {
            assert_eq!(enc.open(&params(AV_SAMPLE_FMT_S16, rate, LAYOUT_STEREO, 2)), Err(AVERROR_EINVAL), "rate={rate}");
        }
        // sample format
        for fmt in [AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16P, -1, 99] {
            assert_eq!(enc.open(&params(fmt, 48000, LAYOUT_STEREO, 2)), Err(AVERROR_EINVAL), "fmt={fmt}");
        }
        // channel layout mask
        for (mask, ch) in [(0, 2), (0x7, 3), (LAYOUT_STEREO, 1), (LAYOUT_MONO, 2), (u64::MAX, 64)] {
            assert_eq!(enc.open(&params(AV_SAMPLE_FMT_S16, 48000, mask, ch)), Err(AVERROR_EINVAL), "mask={mask} ch={ch}");
        }
        // nb_channels <= 0
        assert_eq!(enc.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 0)), Err(AVERROR_EINVAL));
        assert_eq!(enc.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, -2)), Err(AVERROR_EINVAL));
        // a valid open still works after the failures
        assert!(enc.open(&params(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2)).is_ok());
    }

    #[test]
    fn encode_s16_stereo_known_vector() {
        // Oracle (gcc -O2 -fwrapv, verbatim C): s16/48k/stereo, 3 samples.
        let input = unhex("00000000ffffffff7fffffff");
        let want = unhex("0c018000000000ffffffffff7fffff");
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2);
        let pkt = encode_one(&mut enc, &input, 3, 2, AV_SAMPLE_FMT_S16);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn encode_s16_mono_known_vector() {
        // Oracle: s16/48k/mono, 3 samples.
        let input = unhex("00000000ffff");
        let want = unhex("0c008000000000ffff");
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_MONO, 1);
        let pkt = encode_one(&mut enc, &input, 3, 1, AV_SAMPLE_FMT_S16);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn encode_s32_mono_known_vector() {
        // Oracle: s32/48k/mono, 4 samples (one block). Mono special case:
        // two pairs per group. Input (LE i32): 0, -1, 0xffffff7f, 0x80.
        let input = unhex("00000000ffffffff7fffffff80000000");
        let want = unhex("0c80800000ffff00ffffff0000ff00");
        let mut enc = open(AV_SAMPLE_FMT_S32, 48000, LAYOUT_MONO, 1);
        let pkt = encode_one(&mut enc, &input, 4, 1, AV_SAMPLE_FMT_S32);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn encode_s32_stereo_two_blocks_partial() {
        // Oracle: s32/48k/stereo, 5 samples -> blocks = 5/2 = 2 (the last
        // 2 samples are dropped).
        let input = unhex("00000000ffffffff7fffffff800000000000ffffffff0000123456789abcdef02021222324252627");
        let want = unhex("0c81800000ffffffff000000ffff00ffff00007856f0de00ff34bc");
        let mut enc = open(AV_SAMPLE_FMT_S32, 48000, LAYOUT_STEREO, 2);
        let pkt = encode_one(&mut enc, &input, 5, 2, AV_SAMPLE_FMT_S32);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn encode_s32_71_groups() {
        // Oracle: s32/48k/8ch, 3 samples -> blocks = 3/1 = 3,
        // groups_per_block = 2 (6 int32 in, 24 bytes out per block).
        let input = unhex("00000000ffffffff7fffffff800000000000ffffffff0000123456789abcdef0202122232425262728292a2b2c2d2e2f7be2d1c7803b2ecc7a465c0a978a17da8a5094b5bd850fc59eb2000eef8991e27e0b84cac084d9ab1922c63711d97876");
        let want = unhex("0c87800000ffffffff000000ffff00ffff00007856f0de00ff34bc232227262b2a2f2e2125292dc7d1cc2e0a5cda17e23b468ab594c50f0e00e2915085b289ca84abd937c676780b8422d9");
        let mut enc = open(AV_SAMPLE_FMT_S32, 48000, LAYOUT_7POINT1, 8);
        let pkt = encode_one(&mut enc, &input, 3, 8, AV_SAMPLE_FMT_S32);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn partial_block_drops_samples() {
        // s32 stereo: samples_per_block = 2. 1 sample -> no packet at all.
        let mut enc = open(AV_SAMPLE_FMT_S32, 48000, LAYOUT_STEREO, 2);
        let f = audio_frame(&[0u8; 8], 1, 2, AV_SAMPLE_FMT_S32);
        enc.send_frame(Some(&f)).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        // 3 samples -> 1 block (2 samples), the 3rd is dropped.
        let input = unhex("00000000ffffffff7fffffff80000000");
        let want = unhex("0c81800000ffffffff000000ffff00");
        let pkt = encode_one(&mut enc, &input, 3, 2, AV_SAMPLE_FMT_S32);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn empty_frame_yields_no_packet() {
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2);
        let f = audio_frame(&[], 0, 2, AV_SAMPLE_FMT_S16);
        enc.send_frame(Some(&f)).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        // ...and the encoder stays usable.
        let input = unhex("00000000");
        let want = unhex("0c018000000000");
        let pkt = encode_one(&mut enc, &input, 1, 2, AV_SAMPLE_FMT_S16);
        assert_eq!(pkt.data(), &want[..]);
    }

    #[test]
    fn eagain_eof_semantics() {
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        let input = unhex("0000ffffffff");
        let f = audio_frame(&input, 1, 2, AV_SAMPLE_FMT_S16);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data(), &unhex("0c01800000ffff")[..]);
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EAGAIN);
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
        // EOF is sticky while the queue stays empty.
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn send_before_open_is_invaldata() {
        let mut enc = PcmDvdEncoder::new();
        let f = audio_frame(&[0u8; 4], 2, 2, AV_SAMPLE_FMT_S16);
        assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_INVALIDDATA);
        // flush before open is accepted (matches the crate's other encoders)
        enc.send_frame(None).unwrap();
        assert_eq!(enc.receive_packet().unwrap_err(), AVERROR_EOF);
    }

    #[test]
    fn timestamps_copied_from_frame() {
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2);
        let mut f = audio_frame(&[0u8; 4], 2, 2, AV_SAMPLE_FMT_S16);
        f.pts = 42;
        f.pkt_duration = 2;
        f.time_base = AVRational::new(1, 48000);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.pts, 42);
        assert_eq!(pkt.dts, 42);
        assert_eq!(pkt.duration, 2);
        assert_eq!(pkt.time_base, AVRational::new(1, 48000));
        // No KEY flag on audio packets.
        assert_eq!(pkt.flags, 0);
    }

    #[test]
    fn default_state_and_reopen() {
        let enc = PcmDvdEncoder::new();
        assert_eq!(enc.header(), &[0, 0, 0]);
        assert_eq!(enc.frame_size(), 0);
        assert_eq!(enc.block_size(), 0);
        assert_eq!(enc.nb_channels(), 0);
        assert_eq!(enc.codec_id(), AV_CODEC_ID_PCM_DVD);
        assert_eq!(enc.name(), "pcm_dvd");
        // Re-open after a different configuration must not leak state.
        let mut enc = open(AV_SAMPLE_FMT_S32, 48000, LAYOUT_7POINT1, 8);
        assert_eq!(enc.header(), &unhex("0c8780")[..]);
        enc.open(&params(AV_SAMPLE_FMT_S16, 96000, LAYOUT_MONO, 1)).unwrap();
        assert_eq!(enc.header(), &unhex("0c1080")[..]);
        assert_eq!(enc.block_size(), 2);
        assert_eq!(enc.samples_per_block(), 1);
        assert_eq!(enc.groups_per_block(), 0);
        assert_eq!(enc.frame_size(), 1004);
    }

    #[test]
    fn short_plane_reads_zero() {
        // The C reader trusts the frame allocation; the safe layer zero-fills
        // past the end. A 1-sample S16 stereo frame with an empty plane
        // encodes as two zero samples.
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_STEREO, 2);
        let f = audio_frame(&[], 1, 2, AV_SAMPLE_FMT_S16);
        enc.send_frame(Some(&f)).unwrap();
        let pkt = enc.receive_packet().unwrap();
        assert_eq!(pkt.data(), &unhex("0c018000000000")[..]);
    }

    #[test]
    fn encode_size_guard_einval() {
        // ff_get_encode_buffer(): pkt_size > INT_MAX - 64 → AVERROR(EINVAL).
        // S16 mono: pkt_size = nb_samples * 2 + 3.
        let mut enc = open(AV_SAMPLE_FMT_S16, 48000, LAYOUT_MONO, 1);
        let f = audio_frame(&[], 2_000_000_000, 1, AV_SAMPLE_FMT_S16);
        assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_EINVAL);
        // Negative nb_samples with a whole negative block also lands in the
        // guard (blocks != 0, pkt_size < 0).
        let f = audio_frame(&[], -4, 1, AV_SAMPLE_FMT_S16);
        assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_EINVAL);
        // nb_samples == -1: pkt_size == 1, the C header copy would overflow
        // the 1-byte packet (UB); the port returns EINVAL.
        let f = audio_frame(&[], -1, 1, AV_SAMPLE_FMT_S16);
        assert_eq!(enc.send_frame(Some(&f)).unwrap_err(), AVERROR_EINVAL);
        // ...and the encoder stays usable.
        let pkt = encode_one(&mut enc, &unhex("0000"), 1, 1, AV_SAMPLE_FMT_S16);
        assert_eq!(pkt.data(), &unhex("0c00800000")[..]);
    }
}
