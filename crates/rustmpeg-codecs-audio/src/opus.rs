//! `libavcodec/opus/dec.c` (release/9.1) - the top-level Opus decoder:
//! packet dispatch across the SILK/CELT/Hybrid layers, multistream channel
//! mapping, resampling of the SILK layer to 48 kHz through libswresample,
//! redundancy (LBRR) handling and delay compensation.
//!
//! Supported: SILK narrow/medium/wideband (8/12/16 kHz) for 10-60 ms frames,
//! CELT for 2.5-20 ms frames, hybrid mode, mono/stereo and multistream
//! (channel mapping families 0, 1, 2 and 255), per-stream gain, LBRR/FEC
//! redundancy frames, and `apply_phase_inv` / `AV_EF_EXPLODE` options.
//!
//! Not ported (matching upstream `dec.c`'s own scope): the encoder, DRED and
//! Opus packet extensions (the 9.1 decoder does not parse them either;
//! unsupported extradata versions return `AVERROR_PATCHWELCOME`), and packet
//! loss concealment (upstream has none - a lost packet just flushes the
//! resampler and any delayed samples through `opus_decode_subpacket(NULL)`).
//!
//! Rust mapping notes:
//! * `AVAudioFifo` becomes [`AudioFifo`] (planar float, sample-major storage).
//! * The C `float *` output planes of `AVFrame` are `Vec<Vec<f32>>` here;
//!   `s->out[ch]` is the plane index (the two unused-channel dummies live past
//!   the real planes).
//! * `s->rc` is a local of [`OpusStreamContext::decode_frame`] so the range
//!   coder can borrow the packet bytes without a lifetime in the context.

#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::precedence,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::unnecessary_cast,
    clippy::wildcard_imports
)]

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_swresample::context::SwrContext;
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_INVALIDDATA};
use rustmpeg_util::*;

use crate::opus_celt::{ff_celt_decode_frame, CeltFrame};
use crate::opus_parse::{
    ff_opus_parse_extradata, ff_opus_parse_packet, OpusBandwidth, OpusMode, OpusPacket,
    OpusParseContext,
};
use crate::opus_rc::{
    ff_opus_rc_dec_init, ff_opus_rc_dec_log, ff_opus_rc_dec_raw_init, ff_opus_rc_dec_uint,
    opus_rc_tell, OpusRangeCoder,
};
use crate::opus_silk::{ff_silk_decode_superframe, SilkContext};
use crate::opus_tables::ff_celt_band_end;

/// `silk_frame_duration_ms[16]`.
static SILK_FRAME_DURATION_MS: [i32; 16] = [10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 40, 60, 10, 20, 10, 20];

/// `silk_resample_delay[]`: number of samples of silence to feed to the
/// resampler at the beginning.
static SILK_RESAMPLE_DELAY: [i32; 5] = [4, 8, 11, 11, 11];

/// `get_silk_samplerate()`.
fn get_silk_samplerate(config: i32) -> i32 {
    if config < 4 {
        8000
    } else if config < 8 {
        12000
    } else {
        16000
    }
}

/// `AVAudioFifo` for at most two planar float channels.
#[derive(Clone, Default)]
pub struct AudioFifo {
    ch: usize,
    /// Sample-major, channel-minor storage.
    data: VecDeque<[f32; 2]>,
}

impl AudioFifo {
    #[must_use]
    pub fn new(ch: usize, _capacity: usize) -> Self {
        Self {
            ch,
            data: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn size(&self) -> usize {
        self.data.len()
    }

    pub fn reset(&mut self) {
        self.data.clear();
    }

    /// `av_audio_fifo_write()`: returns the number of samples written.
    pub fn write(&mut self, src: &[&[f32]], count: usize) -> Result<usize, i32> {
        for i in 0..count {
            let mut frame = [0.0f32; 2];
            for ch in 0..self.ch {
                frame[ch] = src.get(ch).map_or(0.0, |p| p[i]);
            }
            self.data.push_back(frame);
        }
        Ok(count)
    }

    /// `av_audio_fifo_read()`: returns the number of samples read.
    pub fn read(&mut self, dst: &mut [&mut [f32]], count: usize) -> Result<usize, i32> {
        let count = count.min(self.data.len());
        for i in 0..count {
            let frame = self.data.pop_front().unwrap_or([0.0; 2]);
            for (ch, plane) in dst.iter_mut().enumerate().take(self.ch) {
                plane[i] = frame[ch];
            }
        }
        Ok(count)
    }
}

/// Wrapper around the libswresample context reproducing the C decoder's
/// `swr_*` usage (`in/out_sample_fmt = FLTP`, same channel layout in/out,
/// 48 kHz output, `filter_size = 16`).
pub struct Resampler {
    swr: SwrContext,
    channels: usize,
    in_rate: i32,
    active: bool,
}

impl Resampler {
    #[must_use]
    pub fn new(channels: usize) -> Self {
        let mut swr = SwrContext::new();
        swr.in_sample_fmt = AV_SAMPLE_FMT_FLTP;
        swr.out_sample_fmt = AV_SAMPLE_FMT_FLTP;
        let layout = if channels == 1 {
            rustmpeg_swresample::channel_layout::AVChannelLayout::mono()
        } else {
            rustmpeg_swresample::channel_layout::AVChannelLayout::stereo()
        };
        swr.user_in_chlayout = layout.clone();
        swr.user_out_chlayout = layout;
        swr.out_sample_rate = 48000;
        swr.filter_size = 16;
        Self {
            swr,
            channels,
            in_rate: 0,
            active: false,
        }
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.active
    }

    #[must_use]
    pub fn in_sample_rate(&self) -> i32 {
        self.in_rate
    }

    /// `av_opt_set_int(swr, "in_sample_rate", ...) ; swr_init()`.
    pub fn init(&mut self, in_rate: i32) -> Result<(), i32> {
        self.in_rate = in_rate;
        self.swr.in_sample_rate = in_rate;
        self.swr.init()?;
        self.active = true;
        Ok(())
    }

    /// `swr_close()`: the next use re-initializes.
    pub fn close(&mut self) {
        self.active = false;
    }

    /// `swr_convert()` on f32 planes.
    pub fn convert(
        &mut self,
        out: &mut [&mut [f32]],
        out_capacity: i32,
        input: &[&[f32]],
        in_count: i32,
    ) -> Result<i32, i32> {
        let in_bytes: Vec<Vec<u8>> = input
            .iter()
            .map(|p| {
                p[..in_count.max(0) as usize]
                    .iter()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect()
            })
            .collect();
        let in_refs: Vec<&[u8]> = in_bytes.iter().map(Vec::as_slice).collect();

        let mut out_vecs: Vec<Vec<u8>> =
            (0..self.channels).map(|_| vec![0u8; out_capacity.max(0) as usize * 4]).collect();
        let mut out_refs: Vec<&mut [u8]> = out_vecs.iter_mut().map(Vec::as_mut_slice).collect();

        let ret = self
            .swr
            .convert(&mut out_refs, out_capacity, &in_refs, in_count)?;

        for ch in 0..self.channels.min(out.len()) {
            for i in 0..ret.max(0) as usize {
                let b = &out_vecs[ch][4 * i..4 * i + 4];
                out[ch][i] = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Ok(ret)
    }
}

/// `opus_fade()` where `out` aliases the first input (`in1`).
fn opus_fade_in1(out: &mut [f32], in2: &[f32], window: &[f32], len: usize) {
    for i in 0..len {
        // C: in2[i] * window[i] + in1[i] * (1.0 - window[i]); the first product
        // is float, the second is double (1.0 is a double literal).
        let a = in2[i] * window[i];
        out[i] = (f64::from(a)
            + f64::from(out[i]) * (1.0f64 - f64::from(window[i]))) as f32;
    }
}

/// `opus_fade()` where `out` aliases the second input (`in2`).
fn opus_fade_in2(out: &mut [f32], in1: &[f32], window: &[f32], len: usize) {
    for i in 0..len {
        let a = out[i] * window[i];
        out[i] = (f64::from(a)
            + f64::from(in1[i]) * (1.0f64 - f64::from(window[i]))) as f32;
    }
}

/// `OpusStreamContext`.
pub struct OpusStreamContext {
    pub output_channels: i32,

    /// Number of decoded samples for this stream.
    pub decoded_samples: i32,
    /// Output plane index for each channel (C `s->out[2]`).
    pub out: [Option<usize>; 2],
    /// Offset into the output planes (C advances `s->out[]` by the sync read).
    pub out_pos: usize,
    /// Remaining output size in bytes (C `out_size`).
    pub out_size: i32,
    /// Buffer with samples from this stream for synchronizing the streams
    /// when they have different resampling delays.
    pub sync_buffer: AudioFifo,

    pub silk: SilkContext,
    pub celt: CeltFrame,

    pub silk_buf: [[f32; 960]; 2],
    pub celt_buf: [[f32; 960]; 2],
    pub redundancy_buf: [[f32; 960]; 2],

    pub resampler: Resampler,

    pub celt_delay: AudioFifo,
    pub silk_samplerate: i32,
    /// Number of samples we still want to get from the resampler.
    pub delayed_samples: i32,

    pub packet: OpusPacket,

    pub redundancy_idx: i32,

    /// `AVCodecContext.err_recognition` (copied from the decoder context).
    pub err_recognition: i32,
}

impl OpusStreamContext {
    fn new(output_channels: i32, apply_phase_inv: bool) -> Result<Self, i32> {
        let silk = SilkContext::new(output_channels)?;
        let celt = CeltFrame::new(output_channels, apply_phase_inv)?;
        Ok(Self {
            output_channels,
            decoded_samples: 0,
            out: [None; 2],
            out_pos: 0,
            out_size: 0,
            sync_buffer: AudioFifo::new(output_channels as usize, 32),
            silk,
            celt,
            silk_buf: [[0.0; 960]; 2],
            celt_buf: [[0.0; 960]; 2],
            redundancy_buf: [[0.0; 960]; 2],
            resampler: Resampler::new(output_channels as usize),
            celt_delay: AudioFifo::new(output_channels as usize, 1024),
            silk_samplerate: 0,
            delayed_samples: 0,
            packet: OpusPacket::default(),
            redundancy_idx: 0,
            err_recognition: 0,
        })
    }

    /// `opus_init_resample()`.
    fn init_resample(&mut self) -> Result<(), i32> {
        let delay = [0.0f32; 16];
        self.resampler.init(self.silk_samplerate)?;

        let input: [&[f32]; 2] = [&delay, &delay];
        self.resampler.convert(
            &mut [],
            0,
            &input[..self.output_channels as usize],
            SILK_RESAMPLE_DELAY[self.packet.bandwidth as usize],
        )?;
        Ok(())
    }

    /// `opus_flush_resample()`: `cur` is the current output position.
    fn flush_resample(&mut self, cur: [&mut [f32]; 2], nb_samples: i32) -> Result<(), i32> {
        let celt_size = self.celt_delay.size();
        let n = nb_samples.max(0) as usize;

        let mut planes: [&mut [f32]; 2] = cur;
        let ret = self.resampler.convert(&mut planes, nb_samples, &[], 0)?;
        if ret < 0 {
            return Err(ret);
        } else if ret != nb_samples {
            return Err(AVERROR_BUG);
        }

        if celt_size != 0 {
            if celt_size != n {
                return Err(AVERROR_BUG);
            }
            let (c0, c1) = self.celt_buf.split_at_mut(1);
            let mut dst: [&mut [f32]; 2] = [&mut c0[0], &mut c1[0]];
            self.celt_delay.read(&mut dst[..self.output_channels as usize], n)?;
            for i in 0..self.output_channels as usize {
                for k in 0..n {
                    planes[i][k] += self.celt_buf[i][k];
                }
            }
        }

        if self.redundancy_idx != 0 {
            let idx = self.redundancy_idx as usize;
            for i in 0..self.output_channels as usize {
                opus_fade_in1(
                    planes[i],
                    &self.redundancy_buf[i][120 + idx..],
                    &crate::opus_tables::ff_celt_window2[idx..],
                    120 - idx,
                );
            }
            self.redundancy_idx = 0;
        }

        Ok(())
    }

    /// `opus_decode_redundancy()`.
    fn decode_redundancy(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut rc = OpusRangeCoder::default();
        let ret = ff_opus_rc_dec_init(&mut rc, data);
        if ret < 0 {
            return Err(ret);
        }
        ff_opus_rc_dec_raw_init(&mut rc, data.len(), data.len() as u32);

        let (c0, c1) = self.redundancy_buf.split_at_mut(1);
        let mut out: [&mut [f32]; 2] = [&mut c0[0], &mut c1[0]];
        let channels = self.packet.stereo + 1;
        ff_celt_decode_frame(
            &mut self.celt,
            &mut rc,
            &mut out,
            channels,
            240,
            0,
            i32::from(ff_celt_band_end[self.packet.bandwidth as usize]),
        )
    }

    /// `opus_decode_frame()`: decode one Opus frame into `cur`.
    fn decode_frame(&mut self, data: &[u8], cur: [&mut [f32]; 2]) -> Result<i32, i32> {
        let mut cur = cur;
        let mut samples = self.packet.frame_duration;
        let mut redundancy = 0i32;
        let mut redundancy_size = 0i32;
        let mut redundancy_pos = 0i32;
        let delayed_samples = self.delayed_samples;
        let mut size = data.len() as i32;
        let frame_data = data;

        let mut rc = OpusRangeCoder::default();
        let ret = ff_opus_rc_dec_init(&mut rc, data);
        if ret < 0 {
            return Err(ret);
        }

        // decode the silk frame
        if self.packet.mode == OpusMode::Silk || self.packet.mode == OpusMode::Hybrid {
            if !self.resampler.is_initialized() {
                self.init_resample()?;
            }

            let (sb0, sb1) = self.silk_buf.split_at_mut(1);
            let silk_samples = ff_silk_decode_superframe(
                &mut self.silk,
                &mut rc,
                &mut sb0[0],
                Some(&mut sb1[0]),
                min_bandwidth(self.packet.bandwidth),
                self.packet.stereo + 1,
                SILK_FRAME_DURATION_MS[self.packet.config as usize],
            )?;

            let in_planes: [&[f32]; 2] = [&self.silk_buf[0], &self.silk_buf[1]];
            samples = self.resampler.convert(
                &mut cur[..self.output_channels as usize],
                self.packet.frame_duration,
                &in_planes[..self.output_channels as usize],
                silk_samples,
            )?;
            debug_assert_eq!(samples & 7, 0);
            self.delayed_samples += self.packet.frame_duration - samples;
        } else {
            self.silk.flush();
        }

        // decode redundancy information
        let consumed = opus_rc_tell(&rc) as i32;
        if self.packet.mode == OpusMode::Hybrid && consumed + 37 <= size * 8 {
            redundancy = ff_opus_rc_dec_log(&mut rc, 12) as i32;
        } else if self.packet.mode == OpusMode::Silk && consumed + 17 <= size * 8 {
            redundancy = 1;
        }

        if redundancy != 0 {
            redundancy_pos = ff_opus_rc_dec_log(&mut rc, 1) as i32;

            if self.packet.mode == OpusMode::Hybrid {
                redundancy_size = ff_opus_rc_dec_uint(&mut rc, 256) as i32 + 2;
            } else {
                redundancy_size = size - (consumed + 7) / 8;
            }
            size -= redundancy_size;
            if size < 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            if redundancy_pos != 0 {
                self.decode_redundancy(&frame_data[size as usize..(size + redundancy_size) as usize])?;
                self.celt.flush();
            }
        }

        // decode the CELT frame
        if self.packet.mode == OpusMode::Celt || self.packet.mode == OpusMode::Hybrid {
            let mut celt_output_samples = samples;
            let delay_samples = self.celt_delay.size() as i32;

            if delay_samples != 0 {
                if self.packet.mode == OpusMode::Hybrid {
                    let n = delay_samples as usize;
                    let (c0, c1) = self.celt_buf.split_at_mut(1);
                    let mut dst: [&mut [f32]; 2] = [&mut c0[0], &mut c1[0]];
                    self.celt_delay
                        .read(&mut dst[..self.output_channels as usize], n)?;

                    for i in 0..self.output_channels as usize {
                        for k in 0..n {
                            cur[i][k] += self.celt_buf[i][k];
                        }
                    }
                    // `out_tmp[i] += delay_samples` is expressed by the write
                    // offset below.
                    celt_output_samples -= delay_samples;
                } else {
                    // Spurious CELT delay samples present.
                    self.celt_delay.reset();
                    if self.err_recognition & AV_EF_EXPLODE != 0 {
                        return Err(AVERROR_BUG);
                    }
                }
            }

            ff_opus_rc_dec_raw_init(&mut rc, size as usize, size as u32);

            let startband = if self.packet.mode == OpusMode::Hybrid { 17 } else { 0 };
            let endband = i32::from(ff_celt_band_end[self.packet.bandwidth as usize]);
            let channels = self.packet.stereo + 1;

            if self.packet.mode == OpusMode::Celt {
                ff_celt_decode_frame(
                    &mut self.celt,
                    &mut rc,
                    &mut cur,
                    channels,
                    self.packet.frame_duration,
                    startband,
                    endband,
                )?;
            } else {
                let (c0, c1) = self.celt_buf.split_at_mut(1);
                let mut outs: [&mut [f32]; 2] = [&mut c0[0], &mut c1[0]];
                ff_celt_decode_frame(
                    &mut self.celt,
                    &mut rc,
                    &mut outs,
                    channels,
                    self.packet.frame_duration,
                    startband,
                    endband,
                )?;

                let celt_delay = self.packet.frame_duration - celt_output_samples;
                let delay_samples = delay_samples as usize;
                let written = celt_output_samples.max(0) as usize;
                let start = celt_output_samples.max(0) as usize;
                let end = (start + celt_delay.max(0) as usize).min(960);

                for i in 0..self.output_channels as usize {
                    for k in 0..written {
                        if delay_samples + k < cur[i].len() {
                            cur[i][delay_samples + k] += self.celt_buf[i][k];
                        }
                    }
                }

                let (c0, c1) = self.celt_buf.split_at_mut(1);
                let delaybuf: [&[f32]; 2] = [&c0[0][start..end], &c1[0][start..end]];
                self.celt_delay
                    .write(&delaybuf[..self.output_channels as usize], end - start)?;
            }
        } else {
            self.celt.flush();
        }

        if self.redundancy_idx != 0 {
            let idx = self.redundancy_idx as usize;
            for i in 0..self.output_channels as usize {
                opus_fade_in1(
                    cur[i],
                    &self.redundancy_buf[i][120 + idx..],
                    &crate::opus_tables::ff_celt_window2[idx..],
                    120 - idx,
                );
            }
            self.redundancy_idx = 0;
        }
        if redundancy != 0 {
            if redundancy_pos == 0 {
                self.celt.flush();
                self.decode_redundancy(
                    &frame_data[size as usize..(size + redundancy_size) as usize],
                )?;

                for i in 0..self.output_channels as usize {
                    let off = (samples - 120 + delayed_samples).max(0) as usize;
                    opus_fade_in1(
                        &mut cur[i][off..],
                        &self.redundancy_buf[i][120..],
                        &crate::opus_tables::ff_celt_window2,
                        (120 - delayed_samples).max(0) as usize,
                    );
                    if delayed_samples != 0 {
                        self.redundancy_idx = 120 - delayed_samples;
                    }
                }
            } else {
                for i in 0..self.output_channels as usize {
                    let d = delayed_samples.max(0) as usize;
                    let n = 120.min(cur[i].len().saturating_sub(d));
                    cur[i][d..d + n].copy_from_slice(&self.redundancy_buf[i][..n]);
                    let (_, b) = cur[i].split_at_mut(d + n);
                    let n2 = 120.min(b.len());
                    opus_fade_in2(
                        &mut b[..n2],
                        &self.redundancy_buf[i][120..],
                        &crate::opus_tables::ff_celt_window2,
                        n2,
                    );
                }
            }
        }

        Ok(samples)
    }

    /// `opus_decode_subpacket()`.
    fn decode_subpacket(
        &mut self,
        mut cur: [&mut [f32]; 2],
        buf: Option<&[u8]>,
    ) -> Result<i32, i32> {
        let mut output_samples = 0i32;
        let mut flush_needed = false;
        let mut pos = 0usize;

        // check if we need to flush the resampler
        if self.resampler.is_initialized() {
            if buf.is_some() {
                flush_needed = self.packet.mode == OpusMode::Celt
                    || self.resampler.in_sample_rate() != self.silk_samplerate;
            } else {
                flush_needed = self.delayed_samples != 0;
            }
        }

        if buf.is_none() && !flush_needed {
            return Ok(0);
        }

        // flush the resampler if necessary
        if flush_needed {
            {
                let (left, right) = (&mut cur[..]).split_at_mut(1);
                let a = &mut left[0][pos..];
                let b = &mut right[0][pos..];
                self.flush_resample([a, b], self.delayed_samples)?;
            }
            self.resampler.close();
            output_samples += self.delayed_samples;
            pos += self.delayed_samples as usize;
            self.delayed_samples = 0;

            if buf.is_none() {
                return Ok(output_samples);
            }
        }

        // decode all the frames in the packet
        if let Some(buf) = buf {
            for i in 0..self.packet.frame_count as usize {
                let off = self.packet.frame_offset[i] as usize;
                let size = self.packet.frame_size[i] as usize;
                let frame = &buf[off.min(buf.len())..(off + size).min(buf.len())];

                let samples = {
                    let (left, right) = cur.split_at_mut(1);
                    let a = &mut left[0][pos..];
                    let b = &mut right[0][pos..];
                    match self.decode_frame(frame, [a, b]) {
                        Ok(s) => s,
                        Err(e) => {
                            if self.err_recognition & AV_EF_EXPLODE != 0 {
                                return Err(e);
                            }
                            let dur = self.packet.frame_duration as usize;
                            for j in 0..self.output_channels as usize {
                                for v in cur[j][pos..pos + dur].iter_mut() {
                                    *v = 0.0;
                                }
                            }
                            self.packet.frame_duration
                        }
                    }
                };
                output_samples += samples;
                pos += samples as usize;
            }
        }

        Ok(output_samples)
    }
}

/// `FFMIN(bandwidth, OPUS_BANDWIDTH_WIDEBAND)`.
fn min_bandwidth(bw: OpusBandwidth) -> OpusBandwidth {
    if bw as i32 > OpusBandwidth::Wideband as i32 {
        OpusBandwidth::Wideband
    } else {
        bw
    }
}

/// `OpusContext`.
pub struct OpusContext {
    pub streams: Vec<OpusStreamContext>,
    pub apply_phase_inv: bool,
    pub gain: f32,
    pub p: OpusParseContext,
    pub channels: i32,
    pub layout: rustmpeg_util::frame::AVChannelLayout,
    pub err_recognition: i32,
}

/// Opus decoder (upstream `ff_opus_decoder`).
pub struct OpusDecoder {
    ctx: Option<OpusContext>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

/// `AV_EF_EXPLODE`.
pub const AV_EF_EXPLODE: i32 = 1 << 3;

impl OpusDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// Decoder option `apply_phase_inv` (default 1 upstream).
    pub fn set_apply_phase_inv(&mut self, v: bool) {
        if let Some(c) = self.ctx.as_mut() {
            c.apply_phase_inv = v;
            for s in &mut c.streams {
                s.celt.apply_phase_inv = v;
            }
        }
    }

    /// `AVCodecContext.err_recognition`.
    pub fn set_err_recognition(&mut self, v: i32) {
        if let Some(c) = self.ctx.as_mut() {
            c.err_recognition = v;
        }
    }
}

impl Default for OpusDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for OpusDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let apply_phase_inv = true;
        let channels_in = par.ch_layout.nb_channels;
        let mut p = OpusParseContext::default();
        let info = ff_opus_parse_extradata(
            if par.extradata.is_empty() {
                None
            } else {
                Some(&par.extradata)
            },
            channels_in,
            &mut p,
        )?;

        let gain = if p.gain_i != 0 {
            (std::f64::consts::LOG2_10 * (f64::from(p.gain_i) / (20.0 * 256.0))).exp2() as f32
        } else {
            1.0
        };

        let nb_streams = p.nb_streams as usize;
        let mut streams = Vec::with_capacity(nb_streams);
        for i in 0..nb_streams {
            let output_channels = if (i as i32) < p.nb_stereo_streams { 2 } else { 1 };
            streams.push(OpusStreamContext::new(output_channels, apply_phase_inv)?);
        }

        self.ctx = Some(OpusContext {
            streams,
            apply_phase_inv,
            gain,
            p,
            channels: info.layout.nb_channels,
            layout: info.layout,
            err_recognition: 0,
        });
        // `avctx->delay` (upstream: `info.delay`) is only used for timestamp
        // adjustment by the caller; the decoder itself never reads it.
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;

        match packet {
            None => {
                self.flushed = true;
                if let Some(frame) = decode_packet(ctx, None)? {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
            Some(pkt) => {
                let data = pkt.data();
                if let Some(frame) = decode_packet(ctx, Some(data))? {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        if let Some(c) = self.ctx.as_mut() {
            for s in &mut c.streams {
                s.packet = OpusPacket::default();
                s.delayed_samples = 0;
                s.celt_delay.reset();
                s.resampler.close();
                s.sync_buffer.reset();
                s.silk.flush();
                s.celt.flushed = false;
                s.celt.flush();
            }
        }
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_OPUS
    }

    fn name(&self) -> &'static str {
        "opus"
    }
}

/// `opus_decode_packet()`: decode one packet (or flush when `buf` is `None`)
/// and return the finished frame, if any.
fn decode_packet(ctx: &mut OpusContext, buf: Option<&[u8]>) -> Result<Option<AVFrame>, i32> {
    let mut coded_samples = 0i32;
    let mut decoded_samples = i32::MAX;
    let mut delayed_samples = 0i32;

    // calculate the number of delayed samples
    for s in &mut ctx.streams {
        s.err_recognition = ctx.err_recognition;
        s.out = [None; 2];
        let fifo_samples = s.sync_buffer.size() as i32;
        delayed_samples = delayed_samples.max(s.delayed_samples + fifo_samples);
    }

    // decode the header of the first sub-packet to find out the sample count
    if let Some(buf) = buf {
        let ret = ff_opus_parse_packet(
            &mut ctx.streams[0].packet,
            buf,
            ctx.p.nb_streams > 1,
        );
        if ret.is_err() {
            return Err(AVERROR_INVALIDDATA);
        }
        let pkt = &ctx.streams[0].packet;
        coded_samples += pkt.frame_count * pkt.frame_duration;
        ctx.streams[0].silk_samplerate = get_silk_samplerate(pkt.config);
    }

    let nb_samples = coded_samples + delayed_samples;

    // no input or buffered data => nothing to do
    if nb_samples == 0 {
        return Ok(None);
    }

    // setup the data buffers: one plane per output channel plus two dummies
    let channels = ctx.channels as usize;
    let cap = ((nb_samples + 31) & !31) as usize;
    let mut planes: Vec<Vec<f32>> = (0..channels + 2).map(|_| vec![0.0f32; cap]).collect();
    let dummy0 = channels;
    let dummy1 = channels + 1;

    for i in 0..channels {
        let map = ctx.p.channel_maps[i];
        if map.copy == 0 {
            ctx.streams[map.stream_idx as usize].out[map.channel_idx as usize] = Some(i);
        }
    }

    // read the data from the sync buffers
    for s in &mut ctx.streams {
        let out_dummy = u32::from(s.out[0].is_none()) | (u32::from(s.out[1].is_none()) << 1);
        let sync_size = s.sync_buffer.size();

        if out_dummy != 0 && sync_size > 32 {
            return Err(AVERROR_BUG);
        }

        let idx0 = s.out[0].unwrap_or(dummy0);
        let idx1 = s.out[1].unwrap_or(dummy1);
        {
            let (p0, p1) = get_two_mut(&mut planes, idx0, idx1);
            let mut dst: [&mut [f32]; 2] = [p0, p1];
            s.sync_buffer.read(&mut dst, sync_size)?;
        }

        s.out_pos = if out_dummy & 1 != 0 { 0 } else { sync_size };
        s.out_size = (cap - s.out_pos) as i32 * 4;
    }

    // decode each sub-packet
    let mut buf_pos = 0usize;
    for i in 0..ctx.p.nb_streams as usize {
        if i != 0 {
            if let Some(buf) = buf {
                let ret = ff_opus_parse_packet(
                    &mut ctx.streams[i].packet,
                    &buf[buf_pos..],
                    i != ctx.p.nb_streams as usize - 1,
                );
                if ret.is_err() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = &ctx.streams[i].packet;
                if coded_samples != pkt.frame_count * pkt.frame_duration {
                    return Err(AVERROR_INVALIDDATA);
                }
                ctx.streams[i].silk_samplerate = get_silk_samplerate(pkt.config);
            }
        }

        let s = &mut ctx.streams[i];
        let idx0 = s.out[0].unwrap_or(dummy0);
        let idx1 = s.out[1].unwrap_or(dummy1);
        let pos = s.out_pos;
        let sub = if let Some(buf) = buf {
            Some(&buf[buf_pos..])
        } else {
            None
        };

        let ret = {
            let (p0, p1) = get_two_mut(&mut planes, idx0, idx1);
            let s0 = pos.min(p0.len());
            let s1 = pos.min(p1.len());
            let cur: [&mut [f32]; 2] = [&mut p0[s0..], &mut p1[s1..]];
            s.decode_subpacket(cur, sub)?
        };
        s.decoded_samples = ret;
        decoded_samples = decoded_samples.min(ret);

        if let Some(buf) = buf {
            buf_pos += s.packet.packet_size as usize;
            if buf_pos > buf.len() {
                buf_pos = buf.len();
            }
        }
    }

    // buffer the extra samples
    for s in &mut ctx.streams {
        let buffer_samples = s.decoded_samples - decoded_samples;
        if buffer_samples != 0 {
            let src0 = s.out[0].unwrap_or(0);
            let src1 = s.out[1].unwrap_or(0);
            let start = s.out_pos + decoded_samples.max(0) as usize;
            let nch = s.output_channels as usize;
            if src0 == src1 {
                let p = &planes[src0];
                let a = &p[start.min(p.len())..];
                s.sync_buffer
                    .write(&[a, a][..nch], buffer_samples.max(0) as usize)?;
            } else {
                let (p0, p1) = get_two_mut(&mut planes, src0, src1);
                let a = &p0[start.min(p0.len())..];
                let b = &p1[start.min(p1.len())..];
                s.sync_buffer
                    .write(&[a, b][..nch], buffer_samples.max(0) as usize)?;
            }
        }
    }

    for i in 0..channels {
        let map = ctx.p.channel_maps[i];

        // handle copied channels
        if map.copy != 0 {
            let (dst, src) = get_two_mut(&mut planes, i, map.copy_idx as usize);
            dst.copy_from_slice(src);
        } else if map.silence != 0 {
            for v in planes[i].iter_mut() {
                *v = 0.0;
            }
        }

        if ctx.p.gain_i != 0 && decoded_samples > 0 {
            let len = ((decoded_samples + 7) & !7) as usize;
            for k in 0..len {
                planes[i][k] *= ctx.gain;
            }
        }
    }

    // assemble the AVFrame
    let nb = decoded_samples.max(0) as usize;
    let mut frame = AVFrame::new();
    frame.format = AV_SAMPLE_FMT_FLTP;
    frame.channels = channels as i32;
    frame.sample_rate = 48000;
    frame.nb_samples = nb as i32;
    frame.time_base = AVRational::new(1, 48000);
    frame.channel_layout = if ctx.layout.order == rustmpeg_util::frame::AV_CHANNEL_ORDER_NATIVE {
        ctx.layout.mask
    } else {
        0
    };
    for ch in 0..channels {
        let bytes: Vec<u8> = planes[ch][..nb].iter().flat_map(|v| v.to_ne_bytes()).collect();
        frame.linesize[ch] = bytes.len() as i32;
        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
    }

    if decoded_samples != 0 {
        Ok(Some(frame))
    } else {
        Ok(None)
    }
}

/// Get two distinct elements of a slice mutably.
fn get_two_mut(v: &mut [Vec<f32>], a: usize, b: usize) -> (&mut [f32], &mut [f32]) {
    debug_assert!(a != b);
    if a == b {
        // Cannot happen in the decoder (real channels and the two dummies are
        // distinct); degrade gracefully instead of panicking.
        let (x, _) = v.split_at_mut(a + 1);
        return (&mut x[a], &mut []);
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let (l, r) = v.split_at_mut(hi);
    if a < b {
        (&mut l[lo], &mut r[0])
    } else {
        (&mut r[0], &mut l[lo])
    }
}
