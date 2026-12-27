//! Opus encoder — literal port of `libavcodec/opus/enc.c` (FFmpeg release/9.1)
//! plus the encoder half of the CELT stack it depends on:
//!
//! * `libavcodec/opus/rc.c` + `rc.h`  — range coder, encoder direction
//!   (`ff_opus_rc_enc_*`, `opus_rc_tell_frac`, `OPUS_RC_CHECKPOINT_*`).
//! * `libavcodec/opus/pvq.c` + `pvq.h` — PVQ search / band quantizer,
//!   encoder direction (`ppp_pvq_search_c`, `celt_alg_quant`,
//!   `quant_band_template` with `quant = 1`).
//! * `libavcodec/opus/celt.c` — `ff_celt_quant_bands` / `ff_celt_bitalloc`,
//!   encoder direction.
//! * `libavcodec/opus/enc_psy.c` + `enc_psy.h` + `enc_utils.h` — the
//!   psychoacoustic front end (Bessel band-energy filters, MDCT analysis,
//!   transient / intensity-stereo / dual-stereo / spread search).
//! * `libavcodec/opus/tab.c` — the CELT tables (verbatim).
//! * `libavcodec/opus/enc.h`, `opus.h`, `celt.h` — constants and structs.
//! * `libavcodec/audio_frame_queue.c`, `libavfilter/bufferqueue.h` — the
//!   encoder delay queue and the frame ring buffer.
//!
//! The decoder direction of the range coder / bitalloc / PVQ is **not** part
//! of this module (it lives in `rustmpeg-codecs-audio`); only the encoder
//! paths are ported.  The public entry point is [`OpusEncoder`], which
//! implements `rustmpeg_codec_core::traits::Encoder`.
//!
//! # Mapping notes
//!
//! * `AVCodecContext` is modelled by the `sample_rate` / `frame_size` /
//!   `channels` / `bit_rate` / `flags` / `initial_padding` / `sample_fmt` /
//!   `frame_num` / `time_base` / `extradata` fields of [`OpusEncContext`];
//!   the C pointer accesses (`avctx->frame_size`, …) become field reads.
//! * `CeltFrame` keeps no back-pointers to `AVCodecContext` / `AVFloatDSPContext`
//!   / `CeltPVQ`; those are passed explicitly (Rust borrow rules).
//! * The C pointer walks over `CeltBlock.coeffs`, `norm1` / `norm2` /
//!   `lowband_scratch` and the PVQ arena use explicit offsets into one flat
//!   `Vec<f32>` (`QA_*`), preserving the exact aliasing of the C code.
//! * `lrintf` is `f32::round_ties_even` (the C default rounding mode).
//! * All unsigned arithmetic that C performs modulo 2^32 uses `wrapping_*`.
//! * `av_zero_extend(a, b)` is `a & ((1 << b) - 1)` with `b < 32` (the only
//!   values the encoder produces); `b >= 32` returns `a`.
//!
//! # Documented limits
//!
//! * CELT-only: the native FFmpeg Opus encoder never emits SILK or hybrid
//!   frames (`OPUS_MODE_CELT` / `OPUS_BANDWIDTH_FULLBAND` are hard-coded in
//!   `psy_output_groups`), so no SILK code is ported.
//! * Scalar C paths only (no SIMD dispatch); `-cpuflags 0`-equivalent.
//! * The decoder direction of the range coder / bitalloc / PVQ is omitted.
//! * `av_log` calls are dropped (no log context); return values unchanged.

#![allow(non_upper_case_globals)]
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

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS;
use rustmpeg_codec_core::packet::av_packet_new_side_data;
use rustmpeg_codec_core::traits::Encoder;
use rustmpeg_util::error::{averror, AVERROR_EOF, AV_NOPTS_VALUE};
use rustmpeg_util::float_dsp::{avpriv_float_dsp_alloc, AVFloatDSPContext};
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_clone, AVBuffer, AVChannelLayout, AVFrame, AVPacket,
};
use rustmpeg_util::intreadwrite::{av_rl32, av_wl32};
use rustmpeg_util::samplefmt::{av_get_bytes_per_sample, AV_SAMPLE_FMT_FLTP};
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use rustmpeg_util::{av_clip, av_log2, av_max_alloc_get, av_rescale_q, AVRational};
use std::collections::VecDeque;

/// POSIX `EINVAL` used by `AVERROR(EINVAL)`.
pub const AVERROR_EINVAL: i32 = -22;
/// POSIX `ENOMEM` used by `AVERROR(ENOMEM)`.
pub const AVERROR_ENOMEM: i32 = -12;
/// POSIX `ENOMEM` (positive, for `averror`).
const ENOMEM: i32 = 12;

/// `av_clip64(a, amin, amax)` (libavutil/common.h).
#[inline]
#[must_use]
pub fn av_clip64(a: i64, amin: i64, amax: i64) -> i64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// ---------------------------------------------------------------------------
// opus.h / enc.h / celt.h constants
// ---------------------------------------------------------------------------

/// `OPUS_MAX_FRAME_SIZE`.
pub const OPUS_MAX_FRAME_SIZE: i32 = 1275;
/// `OPUS_MAX_FRAMES`.
pub const OPUS_MAX_FRAMES: i32 = 48;
/// `OPUS_MAX_PACKET_DUR`.
pub const OPUS_MAX_PACKET_DUR: i32 = 5760;
/// `FF_BUFQUEUE_SIZE` (enc.h overrides the bufferqueue default).
pub const FF_BUFQUEUE_SIZE: usize = 145;
/// `OPUS_MAX_LOOKAHEAD` = `(FF_BUFQUEUE_SIZE - 1) * 2.5f`.
pub const OPUS_MAX_LOOKAHEAD: f32 = (FF_BUFQUEUE_SIZE as f32 - 1.0) * 2.5;
/// `OPUS_MAX_CHANNELS`.
pub const OPUS_MAX_CHANNELS: usize = 2;
/// `OPUS_MAX_FRAMES_PER_PACKET`.
pub const OPUS_MAX_FRAMES_PER_PACKET: i32 = 48;

/// `OPUS_BLOCK_SIZE(x)` = `2 * 15 * (1 << ((x) + 2))`.
#[inline]
#[must_use]
pub const fn opus_block_size(x: i32) -> i32 {
    2 * 15 * (1 << (x + 2))
}

/// `OPUS_SAMPLES_TO_BLOCK_SIZE(x)` = `ff_log2((x) / (2 * 15)) - 2`.
#[inline]
#[must_use]
pub fn opus_samples_to_block_size(x: i32) -> i32 {
    av_log2((x / (2 * 15)) as u32) - 2
}

/// `CELT_SHORT_BLOCKSIZE`.
pub const CELT_SHORT_BLOCKSIZE: i32 = 120;
/// `CELT_OVERLAP`.
pub const CELT_OVERLAP: usize = 120;
/// `CELT_MAX_LOG_BLOCKS`.
pub const CELT_MAX_LOG_BLOCKS: i32 = 3;
/// `CELT_MAX_FRAME_SIZE`.
pub const CELT_MAX_FRAME_SIZE: usize = 960;
/// `CELT_MAX_BANDS`.
pub const CELT_MAX_BANDS: usize = 21;
/// `CELT_VECTORS`.
pub const CELT_VECTORS: i32 = 11;
/// `CELT_ALLOC_STEPS`.
pub const CELT_ALLOC_STEPS: i32 = 6;
/// `CELT_FINE_OFFSET`.
pub const CELT_FINE_OFFSET: i32 = 21;
/// `CELT_MAX_FINE_BITS`.
pub const CELT_MAX_FINE_BITS: i32 = 8;
/// `CELT_NORM_SCALE`.
pub const CELT_NORM_SCALE: i32 = 16384;
/// `CELT_QTHETA_OFFSET`.
pub const CELT_QTHETA_OFFSET: i32 = 4;
/// `CELT_QTHETA_OFFSET_TWOPHASE`.
pub const CELT_QTHETA_OFFSET_TWOPHASE: i32 = 16;
/// `CELT_POSTFILTER_MINPERIOD`.
pub const CELT_POSTFILTER_MINPERIOD: i32 = 15;
/// `CELT_ENERGY_SILENCE`.
pub const CELT_ENERGY_SILENCE: f32 = -28.0;

/// `enum CeltSpread` values (C enum ints).
pub const CELT_SPREAD_NONE: i32 = 0;
/// `CELT_SPREAD_LIGHT`.
pub const CELT_SPREAD_LIGHT: i32 = 1;
/// `CELT_SPREAD_NORMAL`.
pub const CELT_SPREAD_NORMAL: i32 = 2;
/// `CELT_SPREAD_AGGRESSIVE`.
pub const CELT_SPREAD_AGGRESSIVE: i32 = 3;

/// `enum CeltBlockSize` values (C enum ints).
pub const CELT_BLOCK_120: i32 = 0;
/// `CELT_BLOCK_240`.
pub const CELT_BLOCK_240: i32 = 1;
/// `CELT_BLOCK_480`.
pub const CELT_BLOCK_480: i32 = 2;
/// `CELT_BLOCK_960`.
pub const CELT_BLOCK_960: i32 = 3;
/// `CELT_BLOCK_NB`.
pub const CELT_BLOCK_NB: i32 = 4;

/// `enum OpusMode` values (C enum ints).
pub const OPUS_MODE_SILK: i32 = 0;
/// `OPUS_MODE_HYBRID`.
pub const OPUS_MODE_HYBRID: i32 = 1;
/// `OPUS_MODE_CELT`.
pub const OPUS_MODE_CELT: i32 = 2;
/// `OPUS_MODE_NB`.
pub const OPUS_MODE_NB: i32 = 3;

/// `enum OpusBandwidth` values (C enum ints).
pub const OPUS_BANDWIDTH_NARROWBAND: i32 = 0;
/// `OPUS_BANDWIDTH_MEDIUMBAND`.
pub const OPUS_BANDWIDTH_MEDIUMBAND: i32 = 1;
/// `OPUS_BANDWIDTH_WIDEBAND`.
pub const OPUS_BANDWIDTH_WIDEBAND: i32 = 2;
/// `OPUS_BANDWIDTH_SUPERWIDEBAND`.
pub const OPUS_BANDWIDTH_SUPERWIDEBAND: i32 = 3;
/// `OPUS_BANDWIDTH_FULLBAND`.
pub const OPUS_BANDWIDTH_FULLBAND: i32 = 4;
/// `OPUS_BANDWITH_NB`.
pub const OPUS_BANDWITH_NB: i32 = 5;

/// `AV_CODEC_FLAG_BITEXACT`.
pub const AV_CODEC_FLAG_BITEXACT: i64 = 1 << 23;

// ---------------------------------------------------------------------------
// small helpers (libavutil/intmath.h, mathops.h, common.h)
// ---------------------------------------------------------------------------

/// `opus_ilog(i)` (`rc.h`): `av_log2(i) + !!(i)`.
#[inline]
#[must_use]
pub fn opus_ilog(i: u32) -> u32 {
    (av_log2(i) + i32::from(i != 0)) as u32
}

/// `ff_log2(v)` for the generic C path (floor of log2, 0 for v == 0).
#[inline]
#[must_use]
pub fn ff_log2(v: u32) -> u32 {
    av_log2(v) as u32
}

/// `MUL16(a, b)`.
#[inline]
#[must_use]
pub fn mul16(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}

/// `MULH(a, b)`: `MUL64(a, b) >> 32`.
#[inline]
#[must_use]
pub fn mulh(a: i32, b: i32) -> i32 {
    (i64::from(a) * i64::from(b) >> 32) as i32
}

/// `MULL(a, b, s)`: `MUL64(a, b) >> s`.
#[inline]
#[must_use]
pub fn mull(a: i32, b: i32, s: i32) -> i64 {
    (i64::from(a) * i64::from(b)) >> s
}

/// `ROUND_MUL16(a, b)`: `((MUL16(a, b) + 16384) >> 15)`.
#[inline]
#[must_use]
pub fn round_mul16(a: i32, b: i32) -> i32 {
    mul16(a, b).wrapping_add(16384) >> 15
}

/// `FFABS(a)` for i32.
#[inline]
#[must_use]
pub fn ff_abs(a: i32) -> i32 {
    a.wrapping_abs()
}

/// `FFABS(a)` for f32.
#[inline]
#[must_use]
pub fn ff_absf(a: f32) -> f32 {
    a.abs()
}

/// `FFSIGN(a)` for i32: `(a > 0) - (a < 0)`.
#[inline]
#[must_use]
pub fn ff_sign(a: i32) -> i32 {
    i32::from(a > 0) - i32::from(a < 0)
}

/// `FFSIGN(a)` for f32: `(a > 0) - (a < 0)`.
#[inline]
#[must_use]
pub fn ff_signf(a: f32) -> i32 {
    i32::from(a > 0.0) - i32::from(a < 0.0)
}

/// `FFMIN(a, b)` for i32.
#[inline]
#[must_use]
pub fn ff_min(a: i32, b: i32) -> i32 {
    a.min(b)
}

/// `FFMAX(a, b)` for i32.
#[inline]
#[must_use]
pub fn ff_max(a: i32, b: i32) -> i32 {
    a.max(b)
}

/// `FFMIN3(a, b, c)` for i32.
#[inline]
#[must_use]
pub fn ff_min3(a: i32, b: i32, c: i32) -> i32 {
    a.min(b).min(c)
}

/// `FFMAX3(a, b, c)` for i32.
#[inline]
#[must_use]
pub fn ff_max3(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).max(c)
}

/// `av_clip_uintp2(a, p)`.
#[inline]
#[must_use]
pub fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// `av_clipf(a, amin, amax)`.
#[inline]
#[must_use]
pub fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a > amax {
        amax
    } else if a < amin {
        amin
    } else {
        a
    }
}

/// `av_zero_extend(a, b)`: `a & ((1 << b) - 1)` for `b < 32`.
#[inline]
#[must_use]
pub fn av_zero_extend(a: u32, b: u32) -> u32 {
    if b >= 32 {
        a
    } else {
        a & ((1u32 << b) - 1)
    }
}

/// `FFALIGN(x, a)` for i32 (a a power of two).
#[inline]
#[must_use]
pub fn ff_align(x: i32, a: i32) -> i32 {
    x.wrapping_add(a - 1) & !(a - 1)
}

/// `lrintf(x)`: round to nearest, ties to even (C default rounding mode).
#[inline]
#[must_use]
pub fn lrintf(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// `celt_rng(f)`: the LCG used to fill collapsed bands.
#[inline]
#[must_use]
pub fn celt_rng(seed: &mut u32) -> u32 {
    *seed = 1664525u32.wrapping_mul(*seed).wrapping_add(1013904223);
    *seed
}

/// `celt_renormalize_vector(X, N, gain)`.
pub fn celt_renormalize_vector(x: &mut [f32], n: usize, gain: f32) {
    let mut g = 1e-15f32;
    for i in 0..n {
        g += x[i] * x[i];
    }
    g = gain / g.sqrt();
    for v in x.iter_mut().take(n) {
        *v *= g;
    }
}

/// `CELT_PVQ_U(n, k)` = `ff_celt_pvq_u_row[min(n, k)][max(n, k)]`.
#[inline]
#[must_use]
pub fn celt_pvq_u_at(n: usize, k: usize) -> u32 {
    let (r, c) = if n < k { (n, k) } else { (k, n) };
    ff_celt_pvq_u_row(r).get(c).copied().unwrap_or(0)
}

/// `CELT_PVQ_V(n, k)`.
#[inline]
#[must_use]
pub fn celt_pvq_v(n: usize, k: usize) -> u32 {
    celt_pvq_u_at(n, k).wrapping_add(celt_pvq_u_at(n, k + 1))
}

/// `ff_sqrt_tab[256]` (libavcodec/mathtables.c).
pub static FF_SQRT_TAB: [u8; 256] = [
    0, 16, 23, 28, 32, 36, 40, 43, 46, 48, 51, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 77,
    79, 80, 82, 84, 85, 87, 88, 90, 91, 92, 94, 95, 96, 98, 99, 100, 102, 103, 104, 105, 107, 108,
    109, 110, 111, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128,
    129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 144, 145, 146,
    147, 148, 149, 150, 151, 151, 152, 153, 154, 155, 156, 156, 157, 158, 159, 160, 160, 161, 162,
    163, 164, 164, 165, 166, 167, 168, 168, 169, 170, 171, 171, 172, 173, 174, 174, 175, 176, 176,
    177, 178, 179, 179, 180, 181, 182, 182, 183, 184, 184, 185, 186, 186, 187, 188, 188, 189, 190,
    190, 191, 192, 192, 193, 194, 194, 195, 196, 196, 197, 198, 198, 199, 200, 200, 201, 202, 202,
    203, 204, 204, 205, 205, 206, 207, 207, 208, 208, 209, 210, 210, 211, 212, 212, 213, 213, 214,
    215, 215, 216, 216, 217, 218, 218, 219, 219, 220, 220, 221, 222, 222, 223, 223, 224, 224, 225,
    226, 226, 227, 227, 228, 228, 229, 230, 230, 231, 231, 232, 232, 233, 233, 234, 235, 235, 236,
    236, 237, 237, 238, 238, 239, 239, 240, 240, 241, 242, 242, 243, 243, 244, 244, 245, 245, 246,
    246, 247, 247, 248, 248, 249, 249, 250, 250, 251, 251, 252, 252, 253, 253, 254, 254, 255, 255,
    255,
];

/// `FASTDIV(a, b)`: `(a * ff_inverse[b]) >> 32`.
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    let inv: u32 = if b <= 1 {
        u32::MAX
    } else {
        ((((1u64 << 32) - 1) / u64::from(b)) + 1) as u32
    };
    ((u64::from(a) * u64::from(inv)) >> 32) as u32
}

/// `ff_sqrt(a)` (mathops.h) - the exact integer square root.
#[must_use]
pub fn ff_sqrt(a: u32) -> u32 {
    let b: u32;
    if a < 255 {
        return (u32::from(FF_SQRT_TAB[(a + 1) as usize]) - 1) >> 4;
    } else if a < (1 << 12) {
        b = u32::from(FF_SQRT_TAB[(a >> 4) as usize]) >> 2;
    } else if a < (1 << 14) {
        b = u32::from(FF_SQRT_TAB[(a >> 6) as usize]) >> 1;
    } else if a < (1 << 16) {
        b = u32::from(FF_SQRT_TAB[(a >> 8) as usize]);
    } else {
        let s = av_log2(a >> 16) >> 1;
        let c = a >> (s + 2);
        let mut b = u32::from(FF_SQRT_TAB[(c >> (s + 8)) as usize]);
        b = fastdiv(c, b) + (b << s);
        return b - u32::from(a < b * b);
    }
    b - u32::from(a < b * b)
}

/// `generate_window_func(..., WFUNC_SINE, ...)`: `sin(pi * i / (n - 1))`.
pub fn generate_window_func_sine(lut: &mut [f32]) {
    let n = lut.len();
    let nm1 = (n - 1) as f64;
    for (i, v) in lut.iter_mut().enumerate() {
        *v = (std::f64::consts::PI * i as f64 / nm1).sin() as f32;
    }
}

/// `ff_samples_to_time_base` with explicit sample rate / time base.
#[must_use]
pub fn samples_to_time_base(sample_rate: i32, time_base: AVRational, samples: i64) -> i64 {
    av_rescale_q(samples, AVRational::new(1, sample_rate), time_base)
}

/// `ff_samples_from_time_base` with explicit sample rate / time base.
#[must_use]
pub fn samples_from_time_base(sample_rate: i32, time_base: AVRational, duration: i64) -> i64 {
    av_rescale_q(duration, time_base, AVRational::new(1, sample_rate))
}

/// Read `n` native-endian f32 samples from a plane byte slice.
#[must_use]
pub fn plane_f32(plane: &[u8], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = &plane[i * 4..i * 4 + 4];
        out.push(f32::from_ne_bytes([b[0], b[1], b[2], b[3]]));
    }
    out
}

// ---------------------------------------------------------------------------
// opus.h / enc.h structs
// ---------------------------------------------------------------------------

/// `OpusEncOptions` (enc.h).
#[derive(Clone, Copy, Debug)]
pub struct OpusEncOptions {
    /// `max_delay_ms`.
    pub max_delay_ms: f32,
    /// `apply_phase_inv`.
    pub apply_phase_inv: i32,
}

impl Default for OpusEncOptions {
    fn default() -> Self {
        Self {
            max_delay_ms: OPUS_MAX_LOOKAHEAD,
            apply_phase_inv: 1,
        }
    }
}

/// `OpusPacketInfo` (enc.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct OpusPacketInfo {
    /// `mode`.
    pub mode: i32,
    /// `bandwidth`.
    pub bandwidth: i32,
    /// `framesize`.
    pub framesize: i32,
    /// `frames`.
    pub frames: i32,
}

/// `FFBufQueue` (libavfilter/bufferqueue.h) with `FF_BUFQUEUE_SIZE = 145`.
pub struct FFBufQueue {
    /// `queue[FF_BUFQUEUE_SIZE]`.
    pub queue: [Option<AVFrame>; FF_BUFQUEUE_SIZE],
    /// `head`.
    pub head: usize,
    /// `available`.
    pub available: usize,
}

impl Default for FFBufQueue {
    fn default() -> Self {
        Self {
            queue: std::array::from_fn(|_| None),
            head: 0,
            available: 0,
        }
    }
}

impl FFBufQueue {
    /// `BUCKET(i)`.
    #[inline]
    fn bucket(&self, i: usize) -> usize {
        (self.head + i) % FF_BUFQUEUE_SIZE
    }

    /// `ff_bufqueue_is_full()`.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.available == FF_BUFQUEUE_SIZE
    }

    /// `ff_bufqueue_add()`: drop the oldest buffer when full.
    pub fn add(&mut self, buf: AVFrame) {
        if self.is_full() {
            // av_log(log, AV_LOG_WARNING, "Buffer queue overflow, dropping.\n");
            self.available -= 1;
            let idx = self.bucket(self.available);
            self.queue[idx] = None;
        }
        let idx = self.bucket(self.available);
        self.queue[idx] = Some(buf);
        self.available += 1;
    }

    /// `ff_bufqueue_peek()`: `None` when the queue has not enough buffers.
    #[must_use]
    pub fn peek(&self, index: usize) -> Option<&AVFrame> {
        if index < self.available {
            self.queue[self.bucket(index)].as_ref()
        } else {
            None
        }
    }

    /// `ff_bufqueue_get()`: remove and return the first buffer.
    ///
    /// C asserts the queue is non-empty; here an empty queue returns `None`.
    pub fn get(&mut self) -> Option<AVFrame> {
        if self.available == 0 {
            return None;
        }
        let ret = self.queue[self.head].take();
        self.available -= 1;
        self.head = (self.head + 1) % FF_BUFQUEUE_SIZE;
        ret
    }

    /// `ff_bufqueue_discard_all()`.
    pub fn discard_all(&mut self) {
        while self.available != 0 {
            let _ = self.get();
        }
    }
}

/// `AudioFrame` (audio_frame_queue.h): one queued frame's PTS and duration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AfqFrame {
    /// Presentation timestamp in sample units (or `AV_NOPTS_VALUE`).
    pub pts: i64,
    /// Number of samples represented by this frame.
    pub duration: i32,
}

/// `AudioFrameQueue` (audio_frame_queue.h) with the context fields copied in
/// (the C code reads `avctx->sample_rate` / `avctx->time_base` through a
/// pointer; Rust cannot store a self-reference).
pub struct AudioFrameQueue {
    /// `avctx->sample_rate`.
    pub sample_rate: i32,
    /// `avctx->time_base`.
    pub time_base: AVRational,
    /// `output_delay`.
    pub output_delay: i32,
    /// `remaining_delay`.
    pub remaining_delay: i32,
    /// `remaining_samples`.
    pub remaining_samples: i32,
    /// `frame[MAX_AUDIO_FRAME_QUEUE]`.
    pub frames: Vec<AfqFrame>,
    /// `frame_count`.
    pub frame_count: u32,
    /// `frame_alloc` (bytes, matching C's `unsigned frame_alloc`).
    pub frame_alloc: u32,
}

impl Default for AudioFrameQueue {
    fn default() -> Self {
        Self {
            sample_rate: 0,
            time_base: AVRational::new(0, 1),
            output_delay: 0,
            remaining_delay: 0,
            remaining_samples: 0,
            frames: Vec::new(),
            frame_count: 0,
            frame_alloc: 0,
        }
    }
}

/// `av_fast_realloc()` growth for the `AudioFrame` array.
fn afq_ensure_capacity(afq: &mut AudioFrameQueue, min_size: usize) -> bool {
    if min_size <= afq.frame_alloc as usize {
        return true;
    }
    let max_size = av_max_alloc_get().min(u32::MAX as usize);
    if min_size > max_size {
        afq.frame_alloc = 0;
        return false;
    }
    let new_size = max_size.min(
        min_size
            .wrapping_add(min_size / 16)
            .wrapping_add(32)
            .max(min_size),
    );
    let elem_size = std::mem::size_of::<AfqFrame>();
    let elems = new_size / elem_size;
    if elems > afq.frames.len() {
        afq.frames.resize(elems, AfqFrame::default());
    }
    afq.frame_alloc = new_size as u32;
    true
}

/// `ff_af_queue_init()`.
pub fn ff_af_queue_init(
    afq: &mut AudioFrameQueue,
    sample_rate: i32,
    time_base: AVRational,
    initial_padding: i32,
) {
    afq.sample_rate = sample_rate;
    afq.time_base = time_base;
    afq.remaining_delay = initial_padding;
    afq.remaining_samples = initial_padding;
    afq.output_delay = initial_padding;
    afq.frame_count = 0;
}

/// `ff_af_queue_close()`.
pub fn ff_af_queue_close(afq: &mut AudioFrameQueue) {
    afq.frames.clear();
    afq.frames.shrink_to_fit();
    afq.output_delay = 0;
    afq.remaining_delay = 0;
    afq.remaining_samples = 0;
    afq.frame_count = 0;
    afq.frame_alloc = 0;
}

/// `ff_af_queue_add()`.
pub fn ff_af_queue_add(afq: &mut AudioFrameQueue, f: &AVFrame) -> i32 {
    let elem_size = std::mem::size_of::<AfqFrame>();
    let min_size = elem_size * (afq.frame_count as usize + 1);
    if !afq_ensure_capacity(afq, min_size) {
        return averror(ENOMEM);
    }
    let idx = afq.frame_count as usize;
    let mut nb_samples = f.nb_samples;

    if let Some(sd) = rustmpeg_util::av_frame_get_side_data(
        f,
        rustmpeg_util::frame::frame_side_data::SKIP_SAMPLES,
    ) {
        if sd.size() >= 10 {
            let discard_padding = av_rl32(&sd.data()[4..]) as i32;
            if discard_padding > 0 && discard_padding < nb_samples {
                nb_samples -= discard_padding;
            }
        }
    }

    let mut new = AfqFrame {
        pts: AV_NOPTS_VALUE,
        duration: nb_samples,
    };
    new.duration += afq.remaining_delay;
    if f.pts != AV_NOPTS_VALUE {
        new.pts = av_rescale_q(f.pts, afq.time_base, AVRational::new(1, afq.sample_rate));
        new.pts -= i64::from(afq.remaining_delay);
        if afq.frame_count != 0 && afq.frames[idx - 1].pts >= new.pts {
            // av_log(avctx, AV_LOG_WARNING, "Queue input is backward in time");
        }
    } else {
        new.pts = AV_NOPTS_VALUE;
    }
    afq.frames[idx] = new;
    afq.remaining_delay = 0;

    afq.remaining_samples += nb_samples;
    afq.frame_count += 1;

    0
}

/// `ff_af_queue_remove()`.
pub fn ff_af_queue_remove(
    afq: &mut AudioFrameQueue,
    mut nb_samples: i32,
    mut pkt: Option<&mut AVPacket>,
) -> i32 {
    let mut out_pts = AV_NOPTS_VALUE;
    let frame_size = nb_samples;
    let mut removed_samples = 0;
    let mut i: i32;

    if afq.frame_count != 0 || afq.frame_alloc != 0 {
        if afq.frames[0].pts != AV_NOPTS_VALUE {
            out_pts = afq.frames[0].pts;
        }
    }
    if afq.frame_count == 0 {
        // av_log(avctx, AV_LOG_WARNING, "Trying to remove %d samples, but the queue is empty");
    }
    if let Some(p) = pkt.as_deref_mut() {
        p.pts = samples_to_time_base(afq.sample_rate, afq.time_base, out_pts);
    }

    i = 0;
    while nb_samples != 0 && (i as u32) < afq.frame_count {
        let idx = i as usize;
        let n = afq.frames[idx].duration.min(nb_samples);
        afq.frames[idx].duration -= n;
        nb_samples -= n;
        removed_samples += n;
        if afq.frames[idx].pts != AV_NOPTS_VALUE {
            afq.frames[idx].pts += i64::from(n);
        }
        i += 1;
    }
    if i != 0 && afq.frames[(i - 1) as usize].duration != 0 {
        i -= 1;
    }
    afq.remaining_samples -= removed_samples;
    let live_after = afq.frame_count as i32 - i;
    for k in 0..live_after.max(0) as usize {
        afq.frames[k] = afq.frames[k + i as usize];
    }
    afq.frame_count -= i as u32;

    if nb_samples != 0 {
        debug_assert!(afq.frame_count == 0);
        debug_assert!(afq.remaining_samples == afq.remaining_delay);
        if !afq.frames.is_empty() && afq.frames[0].pts != AV_NOPTS_VALUE {
            afq.frames[0].pts += i64::from(nb_samples);
        }
        // av_log(avctx, AV_LOG_DEBUG, "Trying to remove %d more samples than there are in the queue");
    }
    if let Some(p) = pkt {
        let discard_padding = frame_size - removed_samples;
        p.duration =
            samples_to_time_base(afq.sample_rate, afq.time_base, i64::from(removed_samples));
        if afq.output_delay > 0 || discard_padding > 0 {
            let Some(side_data) = av_packet_new_side_data(
                p,
                rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32,
                10,
            ) else {
                return averror(ENOMEM);
            };
            if afq.output_delay != 0 {
                av_wl32(&mut side_data[0..], afq.output_delay.min(removed_samples) as u32);
                afq.output_delay -= removed_samples;
                afq.output_delay = afq.output_delay.max(0);
            }
            av_wl32(&mut side_data[4..], discard_padding as u32);
        }
    }

    0
}
/// `ff_opus_frame_duration` (tab.c)
pub static ff_opus_frame_duration: [u16; 32] = [
    480,
    960,
    1920,
    2880,
    480,
    960,
    1920,
    2880,
    480,
    960,
    1920,
    2880,
    480,
    960,
    480,
    960,
    120,
    240,
    480,
    960,
    120,
    240,
    480,
    960,
    120,
    240,
    480,
    960,
    120,
    240,
    480,
    960,
];

/// `ff_opus_default_coupled_streams` (tab.c)
pub static ff_opus_default_coupled_streams: [u8; 8] = [
    0,
    1,
    1,
    2,
    2,
    2,
    2,
    3,
];

/// `ff_celt_band_end` (tab.c)
pub static ff_celt_band_end: [u8; 5] = [
    13,
    17,
    17,
    19,
    21,
];

/// `ff_celt_model_tapset` (tab.c)
pub static ff_celt_model_tapset: [u16; 4] = [
    4,
    2,
    3,
    4,
];

/// `ff_celt_model_spread` (tab.c)
pub static ff_celt_model_spread: [u16; 5] = [
    32,
    7,
    9,
    30,
    32,
];

/// `ff_celt_model_alloc_trim` (tab.c)
pub static ff_celt_model_alloc_trim: [u16; 12] = [
    128,
    2,
    4,
    9,
    19,
    41,
    87,
    109,
    119,
    124,
    126,
    128,
];

/// `ff_celt_freq_bands` (tab.c)
pub static ff_celt_freq_bands: [u8; 22] = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    34,
    40,
    48,
    60,
    78,
    100,
];

/// `ff_celt_freq_range` (tab.c)
pub static ff_celt_freq_range: [u8; 21] = [
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    2,
    4,
    4,
    4,
    6,
    6,
    8,
    12,
    18,
    22,
];

/// `ff_celt_log_freq_range` (tab.c)
pub static ff_celt_log_freq_range: [u8; 21] = [
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    8,
    8,
    8,
    8,
    16,
    16,
    16,
    21,
    21,
    24,
    29,
    34,
    36,
];

/// `ff_celt_tf_select` (tab.c)
pub static ff_celt_tf_select: [[[[i8; 2]; 2]; 2]; 4] = [
    [
        [
            [
                0,
                -1,
            ],
            [
                0,
                -1,
            ],
        ],
        [
            [
                0,
                -1,
            ],
            [
                0,
                -1,
            ],
        ],
    ],
    [
        [
            [
                0,
                -1,
            ],
            [
                0,
                -2,
            ],
        ],
        [
            [
                1,
                0,
            ],
            [
                1,
                -1,
            ],
        ],
    ],
    [
        [
            [
                0,
                -2,
            ],
            [
                0,
                -3,
            ],
        ],
        [
            [
                2,
                0,
            ],
            [
                1,
                -1,
            ],
        ],
    ],
    [
        [
            [
                0,
                -2,
            ],
            [
                0,
                -3,
            ],
        ],
        [
            [
                3,
                0,
            ],
            [
                1,
                -1,
            ],
        ],
    ],
];

/// `ff_celt_mean_energy` (tab.c)
pub static ff_celt_mean_energy: [f32; 25] = [
    6.4375,
    6.25,
    5.75,
    5.3125,
    5.0625,
    4.8125,
    4.5,
    4.375,
    4.875,
    4.6875,
    4.5625,
    4.4375,
    4.875,
    4.625,
    4.3125,
    4.5,
    4.375,
    4.625,
    4.75,
    4.4375,
    3.75,
    3.75,
    3.75,
    3.75,
    3.75,
];

/// `ff_celt_alpha_coef` (tab.c)
pub static ff_celt_alpha_coef: [f32; 4] = [
    0.8984375,
    0.796875,
    0.6484375,
    0.5,
];

/// `ff_celt_beta_coef` (tab.c)
pub static ff_celt_beta_coef: [f32; 4] = [
    0.079986572265625,
    0.32000732421875,
    0.6300048828125,
    0.79998779296875,
];

/// `ff_celt_coarse_energy_dist` (tab.c)
pub static ff_celt_coarse_energy_dist: [[[u8; 42]; 2]; 4] = [
    [
        [
            72,
            127,
            65,
            129,
            66,
            128,
            65,
            128,
            64,
            128,
            62,
            128,
            64,
            128,
            64,
            128,
            92,
            78,
            92,
            79,
            92,
            78,
            90,
            79,
            116,
            41,
            115,
            40,
            114,
            40,
            132,
            26,
            132,
            26,
            145,
            17,
            161,
            12,
            176,
            10,
            177,
            11,
        ],
        [
            24,
            179,
            48,
            138,
            54,
            135,
            54,
            132,
            53,
            134,
            56,
            133,
            55,
            132,
            55,
            132,
            61,
            114,
            70,
            96,
            74,
            88,
            75,
            88,
            87,
            74,
            89,
            66,
            91,
            67,
            100,
            59,
            108,
            50,
            120,
            40,
            122,
            37,
            97,
            43,
            78,
            50,
        ],
    ],
    [
        [
            83,
            78,
            84,
            81,
            88,
            75,
            86,
            74,
            87,
            71,
            90,
            73,
            93,
            74,
            93,
            74,
            109,
            40,
            114,
            36,
            117,
            34,
            117,
            34,
            143,
            17,
            145,
            18,
            146,
            19,
            162,
            12,
            165,
            10,
            178,
            7,
            189,
            6,
            190,
            8,
            177,
            9,
        ],
        [
            23,
            178,
            54,
            115,
            63,
            102,
            66,
            98,
            69,
            99,
            74,
            89,
            71,
            91,
            73,
            91,
            78,
            89,
            86,
            80,
            92,
            66,
            93,
            64,
            102,
            59,
            103,
            60,
            104,
            60,
            117,
            52,
            123,
            44,
            138,
            35,
            133,
            31,
            97,
            38,
            77,
            45,
        ],
    ],
    [
        [
            61,
            90,
            93,
            60,
            105,
            42,
            107,
            41,
            110,
            45,
            116,
            38,
            113,
            38,
            112,
            38,
            124,
            26,
            132,
            27,
            136,
            19,
            140,
            20,
            155,
            14,
            159,
            16,
            158,
            18,
            170,
            13,
            177,
            10,
            187,
            8,
            192,
            6,
            175,
            9,
            159,
            10,
        ],
        [
            21,
            178,
            59,
            110,
            71,
            86,
            75,
            85,
            84,
            83,
            91,
            66,
            88,
            73,
            87,
            72,
            92,
            75,
            98,
            72,
            105,
            58,
            107,
            54,
            115,
            52,
            114,
            55,
            112,
            56,
            129,
            51,
            132,
            40,
            150,
            33,
            140,
            29,
            98,
            35,
            77,
            42,
        ],
    ],
    [
        [
            42,
            121,
            96,
            66,
            108,
            43,
            111,
            40,
            117,
            44,
            123,
            32,
            120,
            36,
            119,
            33,
            127,
            33,
            134,
            34,
            139,
            21,
            147,
            23,
            152,
            20,
            158,
            25,
            154,
            26,
            166,
            21,
            173,
            16,
            184,
            13,
            184,
            10,
            150,
            13,
            139,
            15,
        ],
        [
            22,
            178,
            63,
            114,
            74,
            82,
            84,
            83,
            92,
            82,
            103,
            62,
            96,
            72,
            96,
            67,
            101,
            73,
            107,
            72,
            113,
            55,
            118,
            52,
            125,
            52,
            118,
            52,
            117,
            55,
            135,
            49,
            137,
            39,
            157,
            32,
            145,
            29,
            97,
            33,
            77,
            40,
        ],
    ],
];

/// `ff_celt_static_alloc` (tab.c)
pub static ff_celt_static_alloc: [[u8; 21]; 11] = [
    [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ],
    [
        90,
        80,
        75,
        69,
        63,
        56,
        49,
        40,
        34,
        29,
        20,
        18,
        10,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ],
    [
        110,
        100,
        90,
        84,
        78,
        71,
        65,
        58,
        51,
        45,
        39,
        32,
        26,
        20,
        12,
        0,
        0,
        0,
        0,
        0,
        0,
    ],
    [
        118,
        110,
        103,
        93,
        86,
        80,
        75,
        70,
        65,
        59,
        53,
        47,
        40,
        31,
        23,
        15,
        4,
        0,
        0,
        0,
        0,
    ],
    [
        126,
        119,
        112,
        104,
        95,
        89,
        83,
        78,
        72,
        66,
        60,
        54,
        47,
        39,
        32,
        25,
        17,
        12,
        1,
        0,
        0,
    ],
    [
        134,
        127,
        120,
        114,
        103,
        97,
        91,
        85,
        78,
        72,
        66,
        60,
        54,
        47,
        41,
        35,
        29,
        23,
        16,
        10,
        1,
    ],
    [
        144,
        137,
        130,
        124,
        113,
        107,
        101,
        95,
        88,
        82,
        76,
        70,
        64,
        57,
        51,
        45,
        39,
        33,
        26,
        15,
        1,
    ],
    [
        152,
        145,
        138,
        132,
        123,
        117,
        111,
        105,
        98,
        92,
        86,
        80,
        74,
        67,
        61,
        55,
        49,
        43,
        36,
        20,
        1,
    ],
    [
        162,
        155,
        148,
        142,
        133,
        127,
        121,
        115,
        108,
        102,
        96,
        90,
        84,
        77,
        71,
        65,
        59,
        53,
        46,
        30,
        1,
    ],
    [
        172,
        165,
        158,
        152,
        143,
        137,
        131,
        125,
        118,
        112,
        106,
        100,
        94,
        87,
        81,
        75,
        69,
        63,
        56,
        45,
        20,
    ],
    [
        200,
        200,
        200,
        200,
        200,
        200,
        200,
        200,
        198,
        193,
        188,
        183,
        178,
        173,
        168,
        163,
        158,
        153,
        148,
        129,
        104,
    ],
];

/// `ff_celt_static_caps` (tab.c)
pub static ff_celt_static_caps: [[[u8; 21]; 2]; 4] = [
    [
        [
            224,
            224,
            224,
            224,
            224,
            224,
            224,
            224,
            160,
            160,
            160,
            160,
            185,
            185,
            185,
            178,
            178,
            168,
            134,
            61,
            37,
        ],
        [
            224,
            224,
            224,
            224,
            224,
            224,
            224,
            224,
            240,
            240,
            240,
            240,
            207,
            207,
            207,
            198,
            198,
            183,
            144,
            66,
            40,
        ],
    ],
    [
        [
            160,
            160,
            160,
            160,
            160,
            160,
            160,
            160,
            185,
            185,
            185,
            185,
            193,
            193,
            193,
            183,
            183,
            172,
            138,
            64,
            38,
        ],
        [
            240,
            240,
            240,
            240,
            240,
            240,
            240,
            240,
            207,
            207,
            207,
            207,
            204,
            204,
            204,
            193,
            193,
            180,
            143,
            66,
            40,
        ],
    ],
    [
        [
            185,
            185,
            185,
            185,
            185,
            185,
            185,
            185,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            183,
            183,
            172,
            138,
            65,
            39,
        ],
        [
            207,
            207,
            207,
            207,
            207,
            207,
            207,
            207,
            204,
            204,
            204,
            204,
            201,
            201,
            201,
            188,
            188,
            176,
            141,
            66,
            40,
        ],
    ],
    [
        [
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            193,
            194,
            194,
            194,
            184,
            184,
            173,
            139,
            65,
            39,
        ],
        [
            204,
            204,
            204,
            204,
            204,
            204,
            204,
            204,
            201,
            201,
            201,
            201,
            198,
            198,
            198,
            187,
            187,
            175,
            140,
            66,
            40,
        ],
    ],
];

/// `ff_celt_cache_bits` (tab.c)
pub static ff_celt_cache_bits: [u8; 392] = [
    40,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    7,
    40,
    15,
    23,
    28,
    31,
    34,
    36,
    38,
    39,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    47,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    55,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    63,
    65,
    66,
    67,
    68,
    69,
    70,
    71,
    71,
    40,
    20,
    33,
    41,
    48,
    53,
    57,
    61,
    64,
    66,
    69,
    71,
    73,
    75,
    76,
    78,
    80,
    82,
    85,
    87,
    89,
    91,
    92,
    94,
    96,
    98,
    101,
    103,
    105,
    107,
    108,
    110,
    112,
    114,
    117,
    119,
    121,
    123,
    124,
    126,
    128,
    40,
    23,
    39,
    51,
    60,
    67,
    73,
    79,
    83,
    87,
    91,
    94,
    97,
    100,
    102,
    105,
    107,
    111,
    115,
    118,
    121,
    124,
    126,
    129,
    131,
    135,
    139,
    142,
    145,
    148,
    150,
    153,
    155,
    159,
    163,
    166,
    169,
    172,
    174,
    177,
    179,
    35,
    28,
    49,
    65,
    78,
    89,
    99,
    107,
    114,
    120,
    126,
    132,
    136,
    141,
    145,
    149,
    153,
    159,
    165,
    171,
    176,
    180,
    185,
    189,
    192,
    199,
    205,
    211,
    216,
    220,
    225,
    229,
    232,
    239,
    245,
    251,
    21,
    33,
    58,
    79,
    97,
    112,
    125,
    137,
    148,
    157,
    166,
    174,
    182,
    189,
    195,
    201,
    207,
    217,
    227,
    235,
    243,
    251,
    17,
    35,
    63,
    86,
    106,
    123,
    139,
    152,
    165,
    177,
    187,
    197,
    206,
    214,
    222,
    230,
    237,
    250,
    25,
    31,
    55,
    75,
    91,
    105,
    117,
    128,
    138,
    146,
    154,
    161,
    168,
    174,
    180,
    185,
    190,
    200,
    208,
    215,
    222,
    229,
    235,
    240,
    245,
    255,
    16,
    36,
    65,
    89,
    110,
    128,
    144,
    159,
    173,
    185,
    196,
    207,
    217,
    226,
    234,
    242,
    250,
    11,
    41,
    74,
    103,
    128,
    151,
    172,
    191,
    209,
    225,
    241,
    255,
    9,
    43,
    79,
    110,
    138,
    163,
    186,
    207,
    227,
    246,
    12,
    39,
    71,
    99,
    123,
    144,
    164,
    182,
    198,
    214,
    228,
    241,
    253,
    9,
    44,
    81,
    113,
    142,
    168,
    192,
    214,
    235,
    255,
    7,
    49,
    90,
    127,
    160,
    191,
    220,
    247,
    6,
    51,
    95,
    134,
    170,
    203,
    234,
    7,
    47,
    87,
    123,
    155,
    184,
    212,
    237,
    6,
    52,
    97,
    137,
    174,
    208,
    240,
    5,
    57,
    106,
    151,
    192,
    231,
    5,
    59,
    111,
    158,
    202,
    243,
    5,
    55,
    103,
    147,
    187,
    224,
    5,
    60,
    113,
    161,
    206,
    248,
    4,
    65,
    122,
    175,
    224,
    4,
    67,
    127,
    182,
    234,
];

/// `ff_celt_cache_index` (tab.c)
pub static ff_celt_cache_index: [i16; 105] = [
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    0,
    0,
    0,
    0,
    41,
    41,
    41,
    82,
    82,
    123,
    164,
    200,
    222,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    41,
    41,
    41,
    41,
    123,
    123,
    123,
    164,
    164,
    240,
    266,
    283,
    295,
    41,
    41,
    41,
    41,
    41,
    41,
    41,
    41,
    123,
    123,
    123,
    123,
    240,
    240,
    240,
    266,
    266,
    305,
    318,
    328,
    336,
    123,
    123,
    123,
    123,
    123,
    123,
    123,
    123,
    240,
    240,
    240,
    240,
    305,
    305,
    305,
    318,
    318,
    343,
    351,
    358,
    364,
    240,
    240,
    240,
    240,
    240,
    240,
    240,
    240,
    305,
    305,
    305,
    305,
    343,
    343,
    343,
    351,
    351,
    370,
    376,
    382,
    387,
];

/// `ff_celt_log2_frac` (tab.c)
pub static ff_celt_log2_frac: [u8; 24] = [
    0,
    8,
    13,
    16,
    19,
    21,
    23,
    24,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    32,
    33,
    34,
    34,
    35,
    36,
    36,
    37,
    37,
];

/// `ff_celt_bit_interleave` (tab.c)
pub static ff_celt_bit_interleave: [u8; 16] = [
    0,
    1,
    1,
    1,
    2,
    3,
    3,
    3,
    2,
    3,
    3,
    3,
    2,
    3,
    3,
    3,
];

/// `ff_celt_bit_deinterleave` (tab.c)
pub static ff_celt_bit_deinterleave: [u8; 16] = [
    0,
    3,
    12,
    15,
    48,
    51,
    60,
    63,
    192,
    195,
    204,
    207,
    240,
    243,
    252,
    255,
];

/// `ff_celt_hadamard_order` (tab.c)
pub static ff_celt_hadamard_order: [u8; 46] = [
    1,
    0,
    3,
    0,
    2,
    1,
    7,
    0,
    4,
    3,
    6,
    1,
    5,
    2,
    15,
    0,
    8,
    7,
    12,
    3,
    11,
    4,
    14,
    1,
    9,
    6,
    13,
    2,
    10,
    5,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
];

/// `ff_celt_qn_exp2` (tab.c)
pub static ff_celt_qn_exp2: [u16; 8] = [
    16384,
    17866,
    19483,
    21247,
    23170,
    25267,
    27554,
    30048,
];

/// `celt_pvq_u` (tab.c)
pub static celt_pvq_u: [u32; 1272] = [
    1,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    3,
    5,
    7,
    9,
    11,
    13,
    15,
    17,
    19,
    21,
    23,
    25,
    27,
    29,
    31,
    33,
    35,
    37,
    39,
    41,
    43,
    45,
    47,
    49,
    51,
    53,
    55,
    57,
    59,
    61,
    63,
    65,
    67,
    69,
    71,
    73,
    75,
    77,
    79,
    81,
    83,
    85,
    87,
    89,
    91,
    93,
    95,
    97,
    99,
    101,
    103,
    105,
    107,
    109,
    111,
    113,
    115,
    117,
    119,
    121,
    123,
    125,
    127,
    129,
    131,
    133,
    135,
    137,
    139,
    141,
    143,
    145,
    147,
    149,
    151,
    153,
    155,
    157,
    159,
    161,
    163,
    165,
    167,
    169,
    171,
    173,
    175,
    177,
    179,
    181,
    183,
    185,
    187,
    189,
    191,
    193,
    195,
    197,
    199,
    201,
    203,
    205,
    207,
    209,
    211,
    213,
    215,
    217,
    219,
    221,
    223,
    225,
    227,
    229,
    231,
    233,
    235,
    237,
    239,
    241,
    243,
    245,
    247,
    249,
    251,
    253,
    255,
    257,
    259,
    261,
    263,
    265,
    267,
    269,
    271,
    273,
    275,
    277,
    279,
    281,
    283,
    285,
    287,
    289,
    291,
    293,
    295,
    297,
    299,
    301,
    303,
    305,
    307,
    309,
    311,
    313,
    315,
    317,
    319,
    321,
    323,
    325,
    327,
    329,
    331,
    333,
    335,
    337,
    339,
    341,
    343,
    345,
    347,
    349,
    351,
    13,
    25,
    41,
    61,
    85,
    113,
    145,
    181,
    221,
    265,
    313,
    365,
    421,
    481,
    545,
    613,
    685,
    761,
    841,
    925,
    1013,
    1105,
    1201,
    1301,
    1405,
    1513,
    1625,
    1741,
    1861,
    1985,
    2113,
    2245,
    2381,
    2521,
    2665,
    2813,
    2965,
    3121,
    3281,
    3445,
    3613,
    3785,
    3961,
    4141,
    4325,
    4513,
    4705,
    4901,
    5101,
    5305,
    5513,
    5725,
    5941,
    6161,
    6385,
    6613,
    6845,
    7081,
    7321,
    7565,
    7813,
    8065,
    8321,
    8581,
    8845,
    9113,
    9385,
    9661,
    9941,
    10225,
    10513,
    10805,
    11101,
    11401,
    11705,
    12013,
    12325,
    12641,
    12961,
    13285,
    13613,
    13945,
    14281,
    14621,
    14965,
    15313,
    15665,
    16021,
    16381,
    16745,
    17113,
    17485,
    17861,
    18241,
    18625,
    19013,
    19405,
    19801,
    20201,
    20605,
    21013,
    21425,
    21841,
    22261,
    22685,
    23113,
    23545,
    23981,
    24421,
    24865,
    25313,
    25765,
    26221,
    26681,
    27145,
    27613,
    28085,
    28561,
    29041,
    29525,
    30013,
    30505,
    31001,
    31501,
    32005,
    32513,
    33025,
    33541,
    34061,
    34585,
    35113,
    35645,
    36181,
    36721,
    37265,
    37813,
    38365,
    38921,
    39481,
    40045,
    40613,
    41185,
    41761,
    42341,
    42925,
    43513,
    44105,
    44701,
    45301,
    45905,
    46513,
    47125,
    47741,
    48361,
    48985,
    49613,
    50245,
    50881,
    51521,
    52165,
    52813,
    53465,
    54121,
    54781,
    55445,
    56113,
    56785,
    57461,
    58141,
    58825,
    59513,
    60205,
    60901,
    61601,
    63,
    129,
    231,
    377,
    575,
    833,
    1159,
    1561,
    2047,
    2625,
    3303,
    4089,
    4991,
    6017,
    7175,
    8473,
    9919,
    11521,
    13287,
    15225,
    17343,
    19649,
    22151,
    24857,
    27775,
    30913,
    34279,
    37881,
    41727,
    45825,
    50183,
    54809,
    59711,
    64897,
    70375,
    76153,
    82239,
    88641,
    95367,
    102425,
    109823,
    117569,
    125671,
    134137,
    142975,
    152193,
    161799,
    171801,
    182207,
    193025,
    204263,
    215929,
    228031,
    240577,
    253575,
    267033,
    280959,
    295361,
    310247,
    325625,
    341503,
    357889,
    374791,
    392217,
    410175,
    428673,
    447719,
    467321,
    487487,
    508225,
    529543,
    551449,
    573951,
    597057,
    620775,
    645113,
    670079,
    695681,
    721927,
    748825,
    776383,
    804609,
    833511,
    863097,
    893375,
    924353,
    956039,
    988441,
    1021567,
    1055425,
    1090023,
    1125369,
    1161471,
    1198337,
    1235975,
    1274393,
    1313599,
    1353601,
    1394407,
    1436025,
    1478463,
    1521729,
    1565831,
    1610777,
    1656575,
    1703233,
    1750759,
    1799161,
    1848447,
    1898625,
    1949703,
    2001689,
    2054591,
    2108417,
    2163175,
    2218873,
    2275519,
    2333121,
    2391687,
    2451225,
    2511743,
    2573249,
    2635751,
    2699257,
    2763775,
    2829313,
    2895879,
    2963481,
    3032127,
    3101825,
    3172583,
    3244409,
    3317311,
    3391297,
    3466375,
    3542553,
    3619839,
    3698241,
    3777767,
    3858425,
    3940223,
    4023169,
    4107271,
    4192537,
    4278975,
    4366593,
    4455399,
    4545401,
    4636607,
    4729025,
    4822663,
    4917529,
    5013631,
    5110977,
    5209575,
    5309433,
    5410559,
    5512961,
    5616647,
    5721625,
    5827903,
    5935489,
    6044391,
    6154617,
    6266175,
    6379073,
    6493319,
    6608921,
    6725887,
    6844225,
    6963943,
    7085049,
    7207551,
    321,
    681,
    1289,
    2241,
    3649,
    5641,
    8361,
    11969,
    16641,
    22569,
    29961,
    39041,
    50049,
    63241,
    78889,
    97281,
    118721,
    143529,
    172041,
    204609,
    241601,
    283401,
    330409,
    383041,
    441729,
    506921,
    579081,
    658689,
    746241,
    842249,
    947241,
    1061761,
    1186369,
    1321641,
    1468169,
    1626561,
    1797441,
    1981449,
    2179241,
    2391489,
    2618881,
    2862121,
    3121929,
    3399041,
    3694209,
    4008201,
    4341801,
    4695809,
    5071041,
    5468329,
    5888521,
    6332481,
    6801089,
    7295241,
    7815849,
    8363841,
    8940161,
    9545769,
    10181641,
    10848769,
    11548161,
    12280841,
    13047849,
    13850241,
    14689089,
    15565481,
    16480521,
    17435329,
    18431041,
    19468809,
    20549801,
    21675201,
    22846209,
    24064041,
    25329929,
    26645121,
    28010881,
    29428489,
    30899241,
    32424449,
    34005441,
    35643561,
    37340169,
    39096641,
    40914369,
    42794761,
    44739241,
    46749249,
    48826241,
    50971689,
    53187081,
    55473921,
    57833729,
    60268041,
    62778409,
    65366401,
    68033601,
    70781609,
    73612041,
    76526529,
    79526721,
    82614281,
    85790889,
    89058241,
    92418049,
    95872041,
    99421961,
    103069569,
    106816641,
    110664969,
    114616361,
    118672641,
    122835649,
    127107241,
    131489289,
    135983681,
    140592321,
    145317129,
    150160041,
    155123009,
    160208001,
    165417001,
    170752009,
    176215041,
    181808129,
    187533321,
    193392681,
    199388289,
    205522241,
    211796649,
    218213641,
    224775361,
    231483969,
    238341641,
    245350569,
    252512961,
    259831041,
    267307049,
    274943241,
    282741889,
    290705281,
    298835721,
    307135529,
    315607041,
    324252609,
    333074601,
    342075401,
    351257409,
    360623041,
    370174729,
    379914921,
    389846081,
    399970689,
    410291241,
    420810249,
    431530241,
    442453761,
    453583369,
    464921641,
    476471169,
    488234561,
    500214441,
    512413449,
    524834241,
    537479489,
    550351881,
    563454121,
    576788929,
    590359041,
    604167209,
    618216201,
    632508801,
    1683,
    3653,
    7183,
    13073,
    22363,
    36365,
    56695,
    85305,
    124515,
    177045,
    246047,
    335137,
    448427,
    590557,
    766727,
    982729,
    1244979,
    1560549,
    1937199,
    2383409,
    2908411,
    3522221,
    4235671,
    5060441,
    6009091,
    7095093,
    8332863,
    9737793,
    11326283,
    13115773,
    15124775,
    17372905,
    19880915,
    22670725,
    25765455,
    29189457,
    32968347,
    37129037,
    41699767,
    46710137,
    52191139,
    58175189,
    64696159,
    71789409,
    79491819,
    87841821,
    96879431,
    106646281,
    117185651,
    128542501,
    140763503,
    153897073,
    167993403,
    183104493,
    199284183,
    216588185,
    235074115,
    254801525,
    275831935,
    298228865,
    322057867,
    347386557,
    374284647,
    402823977,
    433078547,
    465124549,
    499040399,
    534906769,
    572806619,
    612825229,
    655050231,
    699571641,
    746481891,
    795875861,
    847850911,
    902506913,
    959946283,
    1020274013,
    1083597703,
    1150027593,
    1219676595,
    1292660325,
    1369097135,
    1449108145,
    1532817275,
    1620351277,
    1711839767,
    1807415257,
    1907213187,
    2011371957,
    2120032959,
    8989,
    19825,
    40081,
    75517,
    134245,
    227305,
    369305,
    579125,
    880685,
    1303777,
    1884961,
    2668525,
    3707509,
    5064793,
    6814249,
    9041957,
    11847485,
    15345233,
    19665841,
    24957661,
    31388293,
    39146185,
    48442297,
    59511829,
    72616013,
    88043969,
    106114625,
    127178701,
    151620757,
    179861305,
    212358985,
    249612805,
    292164445,
    340600625,
    395555537,
    457713341,
    527810725,
    606639529,
    695049433,
    793950709,
    904317037,
    1027188385,
    1163673953,
    1314955181,
    1482288821,
    1667010073,
    1870535785,
    2094367717,
    48639,
    108545,
    224143,
    433905,
    795455,
    1392065,
    2340495,
    3800305,
    5984767,
    9173505,
    13726991,
    20103025,
    28875327,
    40754369,
    56610575,
    77500017,
    104692735,
    139703809,
    184327311,
    240673265,
    311207743,
    398796225,
    506750351,
    638878193,
    799538175,
    993696769,
    1226990095,
    1505789553,
    1837271615,
    2229491905,
    265729,
    598417,
    1256465,
    2485825,
    4673345,
    8405905,
    14546705,
    24331777,
    39490049,
    62390545,
    96220561,
    145198913,
    214828609,
    312193553,
    446304145,
    628496897,
    872893441,
    1196924561,
    1621925137,
    2173806145,
    1462563,
    3317445,
    7059735,
    14218905,
    27298155,
    50250765,
    89129247,
    152951073,
    254831667,
    413442773,
    654862247,
    1014889769,
    1541911931,
    2300409629,
    3375210671,
    8097453,
    18474633,
    39753273,
    81270333,
    158819253,
    298199265,
    540279585,
    948062325,
    1616336765,
    45046719,
    103274625,
    224298231,
    464387817,
    921406335,
    1759885185,
    3248227095,
    251595969,
    579168825,
    1267854873,
    2653649025,
    1409933619,
];

/// `ff_celt_postfilter_taps` (tab.c)
pub static ff_celt_postfilter_taps: [[f32; 3]; 3] = [
    [
        0.306640625,
        0.217041015625,
        0.129638671875,
    ],
    [
        0.4638671875,
        0.26806640625,
        0.0,
    ],
    [
        0.7998046875,
        0.10009765625,
        0.0,
    ],
];

/// `ff_celt_window_padded` (tab.c)
pub static ff_celt_window_padded: [f32; 136] = [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    6.72869646223262e-05,
    0.0006055134581401944,
    0.0016815969720482826,
    0.0032947962172329426,
    0.0054439944215118885,
    0.00812769215553999,
    0.011344000697135925,
    0.015090633183717728,
    0.019364885985851288,
    0.024163635447621346,
    0.029483314603567123,
    0.03531990572810173,
    0.041668910533189774,
    0.04852534830570221,
    0.05588371679186821,
    0.06373799592256546,
    0.07208161801099777,
    0.0809074267745018,
    0.09020770341157913,
    0.09997411072254181,
    0.11019769310951233,
    0.12086883187294006,
    0.13197728991508484,
    0.14351214468479156,
    0.15546177327632904,
    0.16781389713287354,
    0.18055549263954163,
    0.19367289543151855,
    0.20715171098709106,
    0.2209768146276474,
    0.23513242602348328,
    0.2496020793914795,
    0.26436859369277954,
    0.27941417694091797,
    0.2947204113006592,
    0.31026819348335266,
    0.3260378837585449,
    0.3420093059539795,
    0.3581617772579193,
    0.37447407841682434,
    0.3909246325492859,
    0.40749141573905945,
    0.424152135848999,
    0.44088423252105713,
    0.4576648473739624,
    0.4744710326194763,
    0.4912797808647156,
    0.5080679655075073,
    0.524812638759613,
    0.5414907932281494,
    0.558079719543457,
    0.5745570063591003,
    0.5909004807472229,
    0.6070883870124817,
    0.6230995059013367,
    0.6389130353927612,
    0.6545089483261108,
    0.669867753982544,
    0.6849707961082458,
    0.6998000741004944,
    0.7143387198448181,
    0.7285705208778381,
    0.742480456829071,
    0.7560542225837708,
    0.7692789435386658,
    0.7821425795555115,
    0.7946342825889587,
    0.8067444562911987,
    0.8184645771980286,
    0.8297873139381409,
    0.8407067060470581,
    0.8512178063392639,
    0.861316978931427,
    0.8710018396377563,
    0.8802711367607117,
    0.8891248106956482,
    0.8975639939308167,
    0.9055909514427185,
    0.9132090210914612,
    0.9204226732254028,
    0.9272373914718628,
    0.933659553527832,
    0.9396965503692627,
    0.9453567266464233,
    0.950649082660675,
    0.9555835127830505,
    0.9601706862449646,
    0.9644216895103455,
    0.968348503112793,
    0.9719633460044861,
    0.9752790331840515,
    0.9783088564872742,
    0.9810661673545837,
    0.9835647940635681,
    0.9858186841011047,
    0.9878419041633606,
    0.9896485805511475,
    0.9912527203559875,
    0.9926685094833374,
    0.9939097166061401,
    0.9949900507926941,
    0.9959229826927185,
    0.996721625328064,
    0.9973987340927124,
    0.9979666471481323,
    0.9984372854232788,
    0.9988219738006592,
    0.999131441116333,
    0.9993760585784912,
    0.9995652437210083,
    0.9997079968452454,
    0.9998124837875366,
    0.999886155128479,
    0.9999356269836426,
    0.9999669790267944,
    0.9999851584434509,
    0.9999945759773254,
    0.9999985694885254,
    0.9999998211860657,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
];

/// `ff_celt_window2` (tab.c)
pub static ff_celt_window2: [f32; 120] = [
    4.527535679699213e-09,
    3.666469865493127e-07,
    2.827770003932528e-06,
    1.0855699656531215e-05,
    2.9637099942192435e-05,
    6.605940143344924e-05,
    0.00012868600606452674,
    0.0002277269959449768,
    0.0003749990137293935,
    0.0005838809884153306,
    0.000869265990331769,
    0.0012474999530240893,
    0.0017362999496981502,
    0.0023547098971903324,
    0.003122990019619465,
    0.004062530118972063,
    0.005195760168135166,
    0.006546009797602892,
    0.008137430064380169,
    0.00999481976032257,
    0.01214350014925003,
    0.014609299600124359,
    0.01741800084710121,
    0.020595699548721313,
    0.02416840009391308,
    0.02816149964928627,
    0.03260029852390289,
    0.03750919923186302,
    0.04291180148720741,
    0.048830799758434296,
    0.055287301540374756,
    0.06230119988322258,
    0.06989079713821411,
    0.07807230204343796,
    0.08686009794473648,
    0.09626639634370804,
    0.10630100220441818,
    0.1169700026512146,
    0.12827999889850616,
    0.14023099839687347,
    0.15282200276851654,
    0.16604900360107422,
    0.1799049973487854,
    0.19437900185585022,
    0.20945699512958527,
    0.22512300312519073,
    0.2413560003042221,
    0.2581329941749573,
    0.27542799711227417,
    0.29321199655532837,
    0.3114530146121979,
    0.33011600375175476,
    0.3491629958152771,
    0.3685559928417206,
    0.38825300335884094,
    0.40821000933647156,
    0.428382009267807,
    0.4487229883670807,
    0.4691849946975708,
    0.4897199869155884,
    0.5102800130844116,
    0.5308150053024292,
    0.5512769818305969,
    0.5716180205345154,
    0.5917900204658508,
    0.6117470264434814,
    0.631443977355957,
    0.6508370041847229,
    0.6698840260505676,
    0.6885470151901245,
    0.7067880034446716,
    0.7245720028877258,
    0.7418670058250427,
    0.7586439847946167,
    0.7748770117759705,
    0.7905430197715759,
    0.8056210279464722,
    0.8200950026512146,
    0.8339509963989258,
    0.8471779823303223,
    0.8597689867019653,
    0.871720016002655,
    0.8830299973487854,
    0.8936989903450012,
    0.903734028339386,
    0.9131399989128113,
    0.9219279885292053,
    0.9301090240478516,
    0.937699019908905,
    0.9447129964828491,
    0.9511690139770508,
    0.9570879936218262,
    0.962490975856781,
    0.9674000144004822,
    0.9718379974365234,
    0.9758319854736328,
    0.9794039726257324,
    0.9825819730758667,
    0.9853910207748413,
    0.9878569841384888,
    0.9900050163269043,
    0.9918630123138428,
    0.9934539794921875,
    0.9948040246963501,
    0.9959369897842407,
    0.9968770146369934,
    0.9976450204849243,
    0.9982640147209167,
    0.998753011226654,
    0.9991310238838196,
    0.9994159936904907,
    0.999625027179718,
    0.9997720122337341,
    0.999871015548706,
    0.9999340176582336,
    0.999970018863678,
    0.9999889731407166,
    0.9999970197677612,
    0.9999996423721313,
    1.0,
];

/// `ff_opus_deemph_weights` (tab.c)
pub static ff_opus_deemph_weights: [f32; 16] = [
    0.850006103515625,
    0.7225103974342346,
    0.6141382455825806,
    0.5220212340354919,
    0.0,
    0.850006103515625,
    0.7225103974342346,
    0.6141382455825806,
    0.0,
    0.0,
    0.850006103515625,
    0.7225103974342346,
    0.0,
    0.0,
    0.0,
    0.850006103515625,
];

/// `ff_celt_window` (`ff_celt_window_padded + 8`).
pub fn ff_celt_window() -> &'static [f32] {
    &ff_celt_window_padded[8..]
}

/// `ff_celt_pvq_u_row`: rows into `celt_pvq_u`.
pub fn ff_celt_pvq_u_row(n: usize) -> &'static [u32] {
    const OFF: [usize; 15] = [
        0, 176, 351, 525, 698, 870, 1041, 1131, 1178, 1207, 1226, 1240,
        1248, 1254, 1257,
    ];
    // C keeps a bare pointer into the flat table, so reads past a row's own
    // section land in the next one; expose the tail to preserve that exactly.
    &celt_pvq_u[OFF[n]..]
}
// ---------------------------------------------------------------------------
// libavcodec/opus/rc.c + rc.h — encoder direction
// ---------------------------------------------------------------------------

/// `OPUS_RC_BITS`.
pub const OPUS_RC_BITS: u32 = 32;
/// `OPUS_RC_SYM`.
pub const OPUS_RC_SYM: u32 = 8;
/// `OPUS_RC_CEIL`.
pub const OPUS_RC_CEIL: u32 = (1 << OPUS_RC_SYM) - 1;
/// `OPUS_RC_TOP`.
pub const OPUS_RC_TOP: u32 = 1u32 << 31;
/// `OPUS_RC_BOT`.
pub const OPUS_RC_BOT: u32 = OPUS_RC_TOP >> OPUS_RC_SYM;
/// `OPUS_RC_SHIFT`.
pub const OPUS_RC_SHIFT: u32 = OPUS_RC_BITS - OPUS_RC_SYM - 1;

/// `RawBitsContext` (rc.h).
///
/// `position` is an index into the owning [`OpusRangeCoder::buf`] (the C code
/// keeps a `const uint8_t *` into it); it is decremented exactly where C does
/// `*--position`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBitsContext {
    /// C `const uint8_t *position`: index into `OpusRangeCoder::buf`.
    pub position: usize,
    /// `bytes`.
    pub bytes: u32,
    /// `cachelen`.
    pub cachelen: u32,
    /// `cacheval`.
    pub cacheval: u32,
}

/// `OpusRangeCoder` (rc.h), encoder fields.
///
/// The decoder-only `GetBitContext gb` is absent: this module only encodes.
#[derive(Clone)]
pub struct OpusRangeCoder {
    /// `rb`.
    pub rb: RawBitsContext,
    /// `range`.
    pub range: u32,
    /// `value`.
    pub value: u32,
    /// `total_bits`.
    pub total_bits: u32,
    /// `buf[OPUS_MAX_FRAME_SIZE + 12]`.
    pub buf: [u8; OPUS_MAX_FRAME_SIZE as usize + 12],
    /// `rng_cur`: index into `buf` (C `uint8_t *`).
    pub rng_cur: usize,
    /// `ext`: awaiting propagation.
    pub ext: i32,
    /// `rem`: carryout flag.
    pub rem: i32,
    /// `waste`.
    pub waste: i32,
}

impl Default for OpusRangeCoder {
    fn default() -> Self {
        Self {
            rb: RawBitsContext::default(),
            range: 0,
            value: 0,
            total_bits: 0,
            buf: [0; OPUS_MAX_FRAME_SIZE as usize + 12],
            rng_cur: 0,
            ext: 0,
            rem: 0,
            waste: 0,
        }
    }
}

/// `opus_rc_tell()`: bits of entropy consumed so far, integer precision.
#[inline]
#[must_use]
pub fn opus_rc_tell(rc: &OpusRangeCoder) -> u32 {
    rc.total_bits
        .wrapping_sub(av_log2(rc.range) as u32)
        .wrapping_sub(1)
}

/// `opus_rc_tell_frac()`: bits consumed to 1/8th bit precision.
#[must_use]
pub fn opus_rc_tell_frac(rc: &OpusRangeCoder) -> u32 {
    let total_bits = rc.total_bits << 3;
    let mut rcbuffer = av_log2(rc.range) as u32 + 1;
    let mut range = rc.range >> rcbuffer.saturating_sub(16).min(31);

    for _ in 0..3 {
        range = range.wrapping_mul(range) >> 15;
        let bit = range >> 16;
        rcbuffer = (rcbuffer << 1) | bit;
        range >>= bit;
    }

    total_bits.wrapping_sub(rcbuffer)
}

/// `opus_rc_enc_carryout()`.
fn opus_rc_enc_carryout(rc: &mut OpusRangeCoder, cbuf: u32) {
    let cb = cbuf >> OPUS_RC_SYM;
    let mb = (OPUS_RC_CEIL + cb) & OPUS_RC_CEIL;
    if cbuf == OPUS_RC_CEIL {
        rc.ext += 1;
        return;
    }
    rc.buf[rc.rng_cur] = rc.rem.wrapping_add(cb as i32) as u8;
    rc.rng_cur += usize::from(rc.rem >= 0);
    while rc.ext > 0 {
        rc.buf[rc.rng_cur] = mb as u8;
        rc.rng_cur += 1;
        rc.ext -= 1;
    }
    debug_assert!(rc.rng_cur < rc.rb.position);
    rc.rem = (cbuf & OPUS_RC_CEIL) as i32; /* Propagate */
}

/// `opus_rc_enc_normalize()`.
fn opus_rc_enc_normalize(rc: &mut OpusRangeCoder) {
    while rc.range <= OPUS_RC_BOT {
        opus_rc_enc_carryout(rc, rc.value >> OPUS_RC_SHIFT);
        rc.value = (rc.value << OPUS_RC_SYM) & (OPUS_RC_TOP - 1);
        rc.range <<= OPUS_RC_SYM;
        rc.total_bits += OPUS_RC_SYM;
    }
}

/// `opus_rc_enc_update()`: the main encoding function.
fn opus_rc_enc_update(rc: &mut OpusRangeCoder, b: u32, p: u32, p_tot: u32, ptwo: i32) {
    let cnd = u32::from(b != 0);
    let rscaled = if ptwo != 0 {
        rc.range >> ff_log2(p_tot)
    } else {
        rc.range / p_tot
    };
    rc.value = rc
        .value
        .wrapping_add(cnd.wrapping_mul(rc.range.wrapping_sub(rscaled.wrapping_mul(p_tot.wrapping_sub(b)))));
    let not_cnd = u32::from(cnd == 0);
    rc.range = not_cnd
        .wrapping_mul(rc.range.wrapping_sub(rscaled.wrapping_mul(p_tot.wrapping_sub(p))))
        .wrapping_add(cnd.wrapping_mul(rscaled.wrapping_mul(p.wrapping_sub(b))));
    opus_rc_enc_normalize(rc);
}

/// `ff_opus_rc_enc_cdf()`: encode a value from a cumulative distribution.
pub fn ff_opus_rc_enc_cdf(rc: &mut OpusRangeCoder, val: i32, cdf: &[u16]) {
    let v = u32::from(val != 0);
    opus_rc_enc_update(
        rc,
        v * u32::from(cdf[val as usize]),
        u32::from(cdf[(val + 1) as usize]),
        u32::from(cdf[0]),
        1,
    );
}

/// `ff_opus_rc_enc_log()`: encode a bit with probability 2^-bits.
pub fn ff_opus_rc_enc_log(rc: &mut OpusRangeCoder, val: i32, bits: u32) {
    let bits = (1u32 << bits) - 1;
    let v = u32::from(val != 0);
    opus_rc_enc_update(rc, v * bits, bits + v, bits + 1, 1);
}

/// `ff_opus_rc_put_raw()`: write 0-31 raw bits to the rawbits buffer.
pub fn ff_opus_rc_put_raw(rc: &mut OpusRangeCoder, val: u32, count: u32) {
    let to_write = (32 - rc.rb.cachelen).min(count);

    rc.total_bits += count;
    rc.rb.cacheval |= av_zero_extend(val, to_write) << rc.rb.cachelen;
    rc.rb.cachelen = (rc.rb.cachelen + to_write) % 32;

    if rc.rb.cachelen == 0 && count != 0 {
        // AV_WB32((uint8_t *)rc->rb.position, rc->rb.cacheval);
        let pos = rc.rb.position;
        rc.buf[pos] = (rc.rb.cacheval >> 24) as u8;
        rc.buf[pos + 1] = (rc.rb.cacheval >> 16) as u8;
        rc.buf[pos + 2] = (rc.rb.cacheval >> 8) as u8;
        rc.buf[pos + 3] = rc.rb.cacheval as u8;
        rc.rb.bytes += 4;
        rc.rb.position -= 4;
        rc.rb.cachelen = count - to_write;
        // C: av_zero_extend(val >> to_write, rc->rb.cachelen); to_write may
        // be 32 (when cachelen was 0 and count >= 32), where C's shift is
        // UB; the value is 0 in that call site, so 0 is the exact result.
        let shifted = if to_write >= 32 { 0 } else { val >> to_write };
        rc.rb.cacheval = av_zero_extend(shifted, rc.rb.cachelen);
        debug_assert!(rc.rng_cur < rc.rb.position);
    }
}

/// `ff_opus_rc_enc_uint()`: write a uniformly distributed integer.
pub fn ff_opus_rc_enc_uint(rc: &mut OpusRangeCoder, val: u32, size: u32) {
    let ps = ff_max(opus_ilog(size.wrapping_sub(1)) as i32 - 8, 0) as u32;
    opus_rc_enc_update(
        rc,
        val >> ps,
        (val >> ps) + 1,
        (size.wrapping_sub(1) >> ps) + 1,
        0,
    );
    ff_opus_rc_put_raw(rc, val, ps);
}

/// `ff_opus_rc_enc_uint_step()`: the CELT stereo step distribution.
pub fn ff_opus_rc_enc_uint_step(rc: &mut OpusRangeCoder, val: u32, k0: i32) {
    let a = u32::from(val <= k0 as u32);
    let b = 2 * a + 1;
    let k0 = (k0 + 1) << 1;
    let val = b
        .wrapping_mul(val.wrapping_add(k0 as u32))
        .wrapping_sub(3u32.wrapping_mul(a).wrapping_mul(k0 as u32));
    opus_rc_enc_update(rc, val, val.wrapping_add(b), ((k0 as u32) << 1) - 1, 0);
}

/// `ff_opus_rc_enc_uint_tri()`: the triangular distribution.
pub fn ff_opus_rc_enc_uint_tri(rc: &mut OpusRangeCoder, k: u32, qn: i32) {
    let qn = qn as u32;
    let total = ((qn >> 1) + 1).wrapping_mul((qn >> 1) + 1);
    let (low, symbol);
    if k <= qn >> 1 {
        low = k.wrapping_mul(k.wrapping_add(1)) >> 1;
        symbol = k + 1;
    } else {
        low = total.wrapping_sub(
            (qn.wrapping_add(1).wrapping_sub(k))
                .wrapping_mul(qn.wrapping_add(2).wrapping_sub(k))
                >> 1,
        );
        symbol = qn + 1 - k;
    }
    opus_rc_enc_update(rc, low, low.wrapping_add(symbol), total, 0);
}

/// `ff_opus_rc_enc_laplace()`: encode a value from a Laplace distribution.
///
/// May rewrite `*value` (the C code takes `int *`).
pub fn ff_opus_rc_enc_laplace(rc: &mut OpusRangeCoder, value: &mut i32, symbol: u32, decay: i32) {
    let mut low = symbol;
    let mut i = 1i32;
    let val = ff_abs(*value);
    let pos = i32::from(*value > 0);
    if val == 0 {
        opus_rc_enc_update(rc, 0, symbol, 1 << 15, 1);
        return;
    }
    let mut symbol = (32768u32
        .wrapping_sub(32)
        .wrapping_sub(symbol))
        .wrapping_mul(16384i32.wrapping_sub(decay) as u32)
        >> 15;
    while i < val && symbol != 0 {
        low = low.wrapping_add((symbol << 1).wrapping_add(2));
        symbol = symbol.wrapping_mul(decay as u32) >> 14;
        i += 1;
    }
    if symbol != 0 {
        symbol += 1;
        low = low.wrapping_add(symbol.wrapping_mul(pos as u32));
    } else {
        // C computes this in uint32_t: (32768 - low) wraps for low > 32768.
        let a = (val - i) as u32;
        let b = 32768u32
            .wrapping_sub(low)
            .wrapping_sub(1 - pos as u32)
            >> 1;
        let b = b.wrapping_sub(1);
        let distance = if a > b { b } else { a } as i32;
        low = low
            .wrapping_add(pos as u32)
            .wrapping_add((distance as u32) << 1);
        let t = 32768u32.wrapping_sub(low);
        symbol = if t < 1 { t } else { 1 };
        *value = ff_sign(*value) * (distance + i);
    }
    opus_rc_enc_update(rc, low, low.wrapping_add(symbol), 1 << 15, 1);
}

/// `ff_opus_rc_dec_raw_init()`: set up the raw-bits writer.
///
/// `rightend` is the C `data + size` pointer expressed as an index into
/// [`OpusRangeCoder::buf`].
pub fn ff_opus_rc_dec_raw_init(rc: &mut OpusRangeCoder, rightend: usize, bytes: u32) {
    rc.rb.position = rightend;
    rc.rb.bytes = bytes;
    rc.rb.cachelen = 0;
    rc.rb.cacheval = 0;
}

/// `ff_opus_rc_enc_end()`: flush the range coder into `dst[0..size]`.
pub fn ff_opus_rc_enc_end(rc: &mut OpusRangeCoder, dst: &mut [u8], size: i32) {
    let size_usize = size as usize;
    let mut bits = (OPUS_RC_BITS - opus_ilog(rc.range)) as i32;
    let mut mask = (OPUS_RC_TOP - 1) >> bits;
    let mut end = rc.value.wrapping_add(mask) & !mask;

    if (end | mask) >= rc.value.wrapping_add(rc.range) {
        bits += 1;
        mask >>= 1;
        end = rc.value.wrapping_add(mask) & !mask;
    }

    /* Finish what's left */
    while bits > 0 {
        opus_rc_enc_carryout(rc, end >> OPUS_RC_SHIFT);
        end = (end << OPUS_RC_SYM) & (OPUS_RC_TOP - 1);
        bits -= OPUS_RC_SYM as i32;
    }

    /* Flush out anything left or marked */
    if rc.rem >= 0 || rc.ext > 0 {
        opus_rc_enc_carryout(rc, 0);
    }

    let rng_bytes = rc.rng_cur;
    debug_assert!(rng_bytes <= size_usize);
    dst[..rng_bytes].copy_from_slice(&rc.buf[..rng_bytes]);

    rc.waste = size.wrapping_mul(8)
        - (rc.rb.bytes.wrapping_mul(8).wrapping_add(rc.rb.cachelen) as i32)
        - (rng_bytes as i32).wrapping_mul(8);

    /* Put the rawbits part, if any */
    if rc.rb.bytes != 0 || rc.rb.cachelen != 0 {
        ff_opus_rc_put_raw(rc, 0, 32 - rc.rb.cachelen);
        let rb_bytes = rc.rb.bytes as usize;
        let rb_src = OPUS_MAX_FRAME_SIZE as usize + 12 - rb_bytes;
        let rb_dst = size_usize.saturating_sub(rb_bytes);
        let mut lap = rng_bytes as i32 - rb_dst as i32;
        if lap < 0 {
            /* Zero the unused bytes between the range coded and the raw bits
             * parts instead of copying whatever is in the buffer there */
            dst[rng_bytes..rng_bytes + (-lap) as usize].fill(0);
            lap = 0;
        }
        let lap = lap as usize;
        for i in 0..lap {
            dst[rb_dst + i] |= rc.buf[rb_src + i];
        }
        let n = rb_bytes.saturating_sub(lap);
        dst[rb_dst + lap..rb_dst + lap + n]
            .copy_from_slice(&rc.buf[rb_src + lap..rb_src + lap + n]);
    } else if rng_bytes < size_usize {
        dst[rng_bytes..size_usize].fill(0);
    }
}

/// `ff_opus_rc_enc_init()`.
pub fn ff_opus_rc_enc_init(rc: &mut OpusRangeCoder) {
    rc.value = 0;
    rc.range = OPUS_RC_TOP;
    rc.total_bits = OPUS_RC_BITS + 1;
    rc.rem = -1;
    rc.ext = 0;
    rc.rng_cur = 0;
    ff_opus_rc_dec_raw_init(rc, OPUS_MAX_FRAME_SIZE as usize + 8, 0);
}
// ---------------------------------------------------------------------------
// celt.h structs
// ---------------------------------------------------------------------------

/// `CeltBlock` (celt.h).
#[derive(Clone)]
pub struct CeltBlock {
    /// `energy`.
    pub energy: [f32; CELT_MAX_BANDS],
    /// `lin_energy`.
    pub lin_energy: [f32; CELT_MAX_BANDS],
    /// `error_energy`.
    pub error_energy: [f32; CELT_MAX_BANDS],
    /// `prev_energy`.
    pub prev_energy: [[f32; CELT_MAX_BANDS]; 2],
    /// `collapse_masks`.
    pub collapse_masks: [u8; CELT_MAX_BANDS],
    /// Buffer for MDCT output + postfilter (`buf[2048]`).
    pub buf: [f32; 2048],
    /// `coeffs[CELT_MAX_FRAME_SIZE]`.
    pub coeffs: [f32; CELT_MAX_FRAME_SIZE],
    /// Encoder: `overlap[FFALIGN(CELT_OVERLAP, 16)]`.
    pub overlap: [f32; 128],
    /// Encoder: `samples[FFALIGN(CELT_MAX_FRAME_SIZE, 16)]`.
    pub samples: [f32; CELT_MAX_FRAME_SIZE],
    /// `pf_period_new`.
    pub pf_period_new: i32,
    /// `pf_gains_new`.
    pub pf_gains_new: [f32; 3],
    /// `pf_period`.
    pub pf_period: i32,
    /// `pf_gains`.
    pub pf_gains: [f32; 3],
    /// `pf_period_old`.
    pub pf_period_old: i32,
    /// `pf_gains_old`.
    pub pf_gains_old: [f32; 3],
    /// `emph_coeff`.
    pub emph_coeff: f32,
}

impl Default for CeltBlock {
    fn default() -> Self {
        Self {
            energy: [0.0; CELT_MAX_BANDS],
            lin_energy: [0.0; CELT_MAX_BANDS],
            error_energy: [0.0; CELT_MAX_BANDS],
            prev_energy: [[0.0; CELT_MAX_BANDS]; 2],
            collapse_masks: [0; CELT_MAX_BANDS],
            buf: [0.0; 2048],
            coeffs: [0.0; CELT_MAX_FRAME_SIZE],
            overlap: [0.0; 128],
            samples: [0.0; CELT_MAX_FRAME_SIZE],
            pf_period_new: 0,
            pf_gains_new: [0.0; 3],
            pf_period: 0,
            pf_gains: [0.0; 3],
            pf_period_old: 0,
            pf_gains_old: [0.0; 3],
            emph_coeff: 0.0,
        }
    }
}

/// `CeltFrame` (celt.h), encoder subset (no back-pointers).
#[derive(Clone)]
pub struct CeltFrame {
    /// `block[2]`.
    pub block: [CeltBlock; 2],
    /// `channels`.
    pub channels: i32,
    /// `output_channels`.
    pub output_channels: i32,
    /// `apply_phase_inv`.
    pub apply_phase_inv: bool,
    /// `size`.
    pub size: i32,
    /// `start_band`.
    pub start_band: i32,
    /// `end_band`.
    pub end_band: i32,
    /// `coded_bands`.
    pub coded_bands: i32,
    /// `transient`.
    pub transient: bool,
    /// `pfilter`.
    pub pfilter: i32,
    /// `pf_gain`.
    pub pf_gain: f32,
    /// `pf_octave`.
    pub pf_octave: i32,
    /// `pf_period`.
    pub pf_period: i32,
    /// `pf_tapset`.
    pub pf_tapset: i32,
    /// `tf_select`.
    pub tf_select: i32,
    /// `alloc_trim`.
    pub alloc_trim: i32,
    /// `skip_band_floor`.
    pub skip_band_floor: i32,
    /// `alloc_boost`.
    pub alloc_boost: [i32; CELT_MAX_BANDS],
    /// `blocks`.
    pub blocks: i32,
    /// `blocksize`.
    pub blocksize: i32,
    /// `silence`.
    pub silence: bool,
    /// `anticollapse_needed`.
    pub anticollapse_needed: i32,
    /// `anticollapse`.
    pub anticollapse: i32,
    /// `intensity_stereo`.
    pub intensity_stereo: i32,
    /// `dual_stereo`.
    pub dual_stereo: i32,
    /// `flushed`.
    pub flushed: bool,
    /// `seed`.
    pub seed: u32,
    /// `spread`.
    pub spread: i32,
    /// `framebits`.
    pub framebits: i32,
    /// `remaining`.
    pub remaining: i32,
    /// `remaining2`.
    pub remaining2: i32,
    /// `caps`.
    pub caps: [i32; CELT_MAX_BANDS],
    /// `fine_bits`.
    pub fine_bits: [i32; CELT_MAX_BANDS],
    /// `fine_priority`.
    pub fine_priority: [i32; CELT_MAX_BANDS],
    /// `pulses`.
    pub pulses: [i32; CELT_MAX_BANDS],
    /// `tf_change`.
    pub tf_change: [i32; CELT_MAX_BANDS],
}

impl Default for CeltFrame {
    fn default() -> Self {
        Self {
            block: [CeltBlock::default(), CeltBlock::default()],
            channels: 0,
            output_channels: 0,
            apply_phase_inv: false,
            size: 0,
            start_band: 0,
            end_band: 0,
            coded_bands: 0,
            transient: false,
            pfilter: 0,
            pf_gain: 0.0,
            pf_octave: 0,
            pf_period: 0,
            pf_tapset: 0,
            tf_select: 0,
            alloc_trim: 0,
            skip_band_floor: 0,
            alloc_boost: [0; CELT_MAX_BANDS],
            blocks: 0,
            blocksize: 0,
            silence: false,
            anticollapse_needed: 0,
            anticollapse: 0,
            intensity_stereo: 0,
            dual_stereo: 0,
            flushed: false,
            seed: 0,
            spread: CELT_SPREAD_NORMAL,
            framebits: 0,
            remaining: 0,
            remaining2: 0,
            caps: [0; CELT_MAX_BANDS],
            fine_bits: [0; CELT_MAX_BANDS],
            fine_priority: [0; CELT_MAX_BANDS],
            pulses: [0; CELT_MAX_BANDS],
            tf_change: [0; CELT_MAX_BANDS],
        }
    }
}

/// `CeltPVQ` (pvq.h).
#[derive(Clone)]
pub struct CeltPVQ {
    /// `qcoeff[256]`.
    pub qcoeff: [i32; 256],
    /// `hadamard_tmp[256]`.
    pub hadamard_tmp: [f32; 256],
}

impl Default for CeltPVQ {
    fn default() -> Self {
        Self {
            qcoeff: [0; 256],
            hadamard_tmp: [0.0; 256],
        }
    }
}

/// Arena segment for the first band channel (`X`).
pub const QA_X: usize = 0;
/// Arena segment for the second band channel (`Y`).
pub const QA_Y: usize = 960;
/// Arena segment for `norm1`.
pub const QA_N1: usize = 1920;
/// Arena segment for `norm2`.
pub const QA_N2: usize = 2720;
/// Arena segment for `lowband_scratch`.
pub const QA_SCR: usize = 3520;
/// Total arena length.
pub const QA_LEN: usize = 3696;

// ---------------------------------------------------------------------------
// pvq.c — shared helpers
// ---------------------------------------------------------------------------

/// `celt_cos()`: integer cosine approximation (Q15).
#[must_use]
pub fn celt_cos(x: i16) -> i16 {
    let x = ((mul16(i32::from(x), i32::from(x)) + 4096) >> 13) as i16;
    let xi = i32::from(x);
    let t = 32767 - xi + round_mul16(xi, -7651 + round_mul16(xi, 8277 + round_mul16(-626, xi)));
    (t as i16).wrapping_add(1)
}

/// `celt_log2tan()`.
#[must_use]
pub fn celt_log2tan(isin: i32, icos: i32) -> i32 {
    let lc = opus_ilog(icos as u32) as i32;
    let ls = opus_ilog(isin as u32) as i32;
    let icos = icos << (15 - lc);
    let isin = isin << (15 - ls);
    (ls << 11) - (lc << 11) + round_mul16(isin, round_mul16(isin, -2597) + 7932)
        - round_mul16(icos, round_mul16(icos, -2597) + 7932)
}

/// `celt_bits2pulses()`.
#[must_use]
pub fn celt_bits2pulses(cache: &[u8], bits: i32) -> u32 {
    let mut low = 0usize;
    let mut high = usize::from(cache[0]);
    let bits = bits - 1;

    for _ in 0..6 {
        let center = (low + high + 1) >> 1;
        if i32::from(cache[center]) >= bits {
            high = center;
        } else {
            low = center;
        }
    }

    let low_bits = if low == 0 { -1 } else { i32::from(cache[low]) };
    if bits - low_bits <= i32::from(cache[high]) - bits {
        low as u32
    } else {
        high as u32
    }
}

/// `celt_pulses2bits()`.
#[must_use]
pub fn celt_pulses2bits(cache: &[u8], pulses: u32) -> u32 {
    if pulses == 0 {
        0
    } else {
        u32::from(cache[pulses as usize]) + 1
    }
}

/// `celt_normalize_residual()`.
fn celt_normalize_residual(iy: &[i32], x: &mut [f32], n: usize, g: f32) {
    for i in 0..n {
        x[i] = g * iy[i] as f32;
    }
}

/// `celt_exp_rotation_impl()`.
fn celt_exp_rotation_impl(mem: &mut [f32], off: usize, len: usize, stride: usize, c: f32, s: f32) {
    let mut ptr = off;
    if len > stride {
        for _ in 0..len - stride {
            let x1 = mem[ptr];
            let x2 = mem[ptr + stride];
            mem[ptr + stride] = c * x2 + s * x1;
            mem[ptr] = c * x1 - s * x2;
            ptr += 1;
        }
    }

    // C: Xptr = &X[len - 2*stride - 1]; for (i = (int)(len - 2*stride - 1); i >= 0; i--)
    let start = len as isize - 2 * stride as isize - 1;
    let mut ptr = off as isize + start;
    let mut i = start;
    while i >= 0 {
        let x1 = mem[ptr as usize];
        let x2 = mem[ptr as usize + stride];
        mem[ptr as usize + stride] = c * x2 + s * x1;
        mem[ptr as usize] = c * x1 - s * x2;
        ptr -= 1;
        i -= 1;
    }
}

/// `celt_exp_rotation()` (encode direction when `encode`, decode otherwise).
fn celt_exp_rotation(
    mem: &mut [f32],
    off: usize,
    len: usize,
    stride: usize,
    k: usize,
    spread: i32,
    encode: bool,
) {
    let mut stride2 = 0usize;

    if 2 * k >= len || spread == CELT_SPREAD_NONE {
        return;
    }

    let denom = len as f32 + ((20 - 5 * spread) as f32) * k as f32;
    let gain = len as f32 / denom;
    let theta = (std::f64::consts::PI * f64::from(gain) * f64::from(gain) / 4.0) as f32;
    let c = theta.cos();
    let s = theta.sin();

    if len >= stride << 3 {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }

    let len = len / stride;
    for i in 0..stride {
        if encode {
            celt_exp_rotation_impl(mem, off + i * len, len, 1, c, -s);
            if stride2 != 0 {
                celt_exp_rotation_impl(mem, off + i * len, len, stride2, s, -c);
            }
        } else {
            if stride2 != 0 {
                celt_exp_rotation_impl(mem, off + i * len, len, stride2, s, c);
            }
            celt_exp_rotation_impl(mem, off + i * len, len, 1, c, s);
        }
    }
}

/// `celt_extract_collapse_mask()`.
fn celt_extract_collapse_mask(iy: &[i32], n: usize, b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut collapse_mask = 0u32;
    for i in 0..b {
        for j in 0..n0 {
            collapse_mask |= u32::from(iy[i * n0 + j] != 0) << i;
        }
    }
    collapse_mask
}

/// `celt_stereo_merge()`.
fn celt_stereo_merge(mem: &mut [f32], x_off: usize, y_off: usize, mid: f32, n: usize) {
    let mut xp = 0.0f32;
    let mut side = 0.0f32;

    for i in 0..n {
        xp += mem[x_off + i] * mem[y_off + i];
        side += mem[y_off + i] * mem[y_off + i];
    }

    xp *= mid;
    let mid2 = mid;
    let e = [
        mid2 * mid2 + side - 2.0 * xp,
        mid2 * mid2 + side + 2.0 * xp,
    ];
    if e[0] < 6e-4f32 || e[1] < 6e-4f32 {
        for i in 0..n {
            mem[y_off + i] = mem[x_off + i];
        }
        return;
    }

    let gain = [1.0f32 / e[0].sqrt(), 1.0f32 / e[1].sqrt()];

    for i in 0..n {
        let value0 = mid * mem[x_off + i];
        let value1 = mem[y_off + i];
        mem[x_off + i] = gain[0] * (value0 - value1);
        mem[y_off + i] = gain[1] * (value0 + value1);
    }
}

/// `celt_interleave_hadamard()`.
fn celt_interleave_hadamard(
    tmp: &mut [f32],
    mem: &mut [f32],
    off: usize,
    n0: usize,
    stride: usize,
    hadamard: bool,
) {
    let n = n0 * stride;
    let order_base = if hadamard { stride - 2 } else { 30 };
    for i in 0..stride {
        for j in 0..n0 {
            tmp[j * stride + i] =
                mem[off + usize::from(ff_celt_hadamard_order[order_base + i]) * n0 + j];
        }
    }
    mem[off..off + n].copy_from_slice(&tmp[..n]);
}

/// `celt_deinterleave_hadamard()`.
fn celt_deinterleave_hadamard(
    tmp: &mut [f32],
    mem: &mut [f32],
    off: usize,
    n0: usize,
    stride: usize,
    hadamard: bool,
) {
    let n = n0 * stride;
    let order_base = if hadamard { stride - 2 } else { 30 };
    for i in 0..stride {
        for j in 0..n0 {
            tmp[usize::from(ff_celt_hadamard_order[order_base + i]) * n0 + j] =
                mem[off + j * stride + i];
        }
    }
    mem[off..off + n].copy_from_slice(&tmp[..n]);
}

/// `celt_haar1()` (the `M_SQRT1_2` multiply is done in double like C).
fn celt_haar1(mem: &mut [f32], off: usize, n0: i32, stride: i32) {
    let n0 = n0 >> 1;
    for i in 0..stride {
        for j in 0..n0 {
            let idx0 = off + (stride * (2 * j) + i) as usize;
            let idx1 = off + (stride * (2 * j + 1) + i) as usize;
            let x0 = mem[idx0];
            let x1 = mem[idx1];
            mem[idx0] = (f64::from(x0 + x1) * std::f64::consts::FRAC_1_SQRT_2) as f32;
            mem[idx1] = (f64::from(x0 - x1) * std::f64::consts::FRAC_1_SQRT_2) as f32;
        }
    }
}

/// `celt_compute_qn()`.
#[must_use]
pub fn celt_compute_qn(n: i32, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    let mut n2 = 2 * n - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }

    let qb = (b - pulse_cap - (4 << 3))
        .min((b + n2 * offset) / n2)
        .min(8 << 3);
    if qb < (1 << 3 >> 1) {
        1
    } else {
        ((i32::from(ff_celt_qn_exp2[(qb & 0x7) as usize]) >> (14 - (qb >> 3))) + 1) >> 1 << 1
    }
}

/// `celt_icwrsi()`: convert a pulse vector to an index.
///
/// The C `K` parameter is unused (the index is a function of `N` and `y`).
fn celt_icwrsi(n: usize, _k: usize, y: &[i32]) -> u32 {
    let mut idx = 0u32;
    let mut sum = 0i32;
    for i in (0..n).rev() {
        let i_s = celt_pvq_u_at(n - i, (sum + ff_abs(y[i]) + 1) as usize);
        idx = idx
            .wrapping_add(celt_pvq_u_at(n - i, sum as usize))
            .wrapping_add(u32::from(y[i] < 0).wrapping_mul(i_s));
        sum += ff_abs(y[i]);
    }
    idx
}

/// `celt_encode_pulses()`.
fn celt_encode_pulses(rc: &mut OpusRangeCoder, y: &[i32], n: usize, k: usize) {
    ff_opus_rc_enc_uint(rc, celt_icwrsi(n, k, y), celt_pvq_v(n, k));
}

/// `ppp_pvq_search_c()`: the CELT PVQ search (signed domain).
fn ppp_pvq_search_c(x: &mut [f32], y: &mut [i32], mut k: i32, n: i32) -> f32 {
    let mut y_norm: i32 = 0;
    let mut res = 0.0f32;
    let mut xy_norm = 0.0f32;

    for i in 0..n as usize {
        res += ff_absf(x[i]);
    }

    res = k as f32 / (res + f32::EPSILON);

    for i in 0..n as usize {
        y[i] = lrintf(res * x[i]);
        y_norm = y_norm.wrapping_add(y[i].wrapping_mul(y[i]));
        xy_norm += y[i] as f32 * x[i];
        k -= ff_abs(y[i]);
    }

    while k != 0 {
        let mut max_idx = 0usize;
        let mut phase = ff_sign(k);
        let mut max_num = 0.0f32;
        let mut max_den = 1.0f32;
        // C: y_norm += 1.0f; (int += float, truncating back)
        y_norm = (y_norm as f32 + 1.0f32) as i32;

        for i in 0..n as usize {
            // If the sum has been overshot and the best place has 0 pulses
            // allocated to it, attempting to decrease it further will actually
            // increase the sum. Prevent this by disregarding any 0 positions
            // when decrementing.
            let ca = 1 ^ i32::from(y[i] == 0 && phase < 0);
            let y_new = y_norm
                .wrapping_add(2i32.wrapping_mul(phase).wrapping_mul(ff_abs(y[i])));
            let mut xy_new = xy_norm + phase as f32 * ff_absf(x[i]);
            xy_new = xy_new * xy_new;
            if ca != 0 && (max_den * xy_new) > (y_new as f32 * max_num) {
                max_den = y_new as f32;
                max_num = xy_new;
                max_idx = i;
            }
        }

        k -= phase;

        phase *= ff_signf(x[max_idx]);
        xy_norm += phase as f32 * x[max_idx];
        y_norm = y_norm
            .wrapping_add(2i32.wrapping_mul(phase).wrapping_mul(y[max_idx]));
        y[max_idx] += phase;
    }

    y_norm as f32
}

/// `celt_alg_quant()`: encode one band's pulse vector.
fn celt_alg_quant(
    mem: &mut [f32],
    x_off: usize,
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    n: usize,
    k: usize,
    spread: i32,
    blocks: usize,
    gain: f32,
) -> u32 {
    celt_exp_rotation(mem, x_off, n, blocks, k, spread, true);
    let norm = ppp_pvq_search_c(
        &mut mem[x_off..x_off + n],
        &mut pvq.qcoeff,
        k as i32,
        n as i32,
    );
    let gain = gain / norm.sqrt();
    celt_encode_pulses(rc, &pvq.qcoeff[..n], n, k);
    celt_normalize_residual(&pvq.qcoeff[..n], &mut mem[x_off..x_off + n], n, gain);
    celt_exp_rotation(mem, x_off, n, blocks, k, spread, false);
    celt_extract_collapse_mask(&pvq.qcoeff[..n], n, blocks)
}

/// `celt_calc_theta()`.
fn celt_calc_theta(x: &[f32], y: &[f32], coupling: bool, n: usize) -> i32 {
    let mut e = [0.0f32, 0.0f32];
    if coupling {
        for i in 0..n {
            e[0] += (x[i] + y[i]) * (x[i] + y[i]);
            e[1] += (x[i] - y[i]) * (x[i] - y[i]);
        }
    } else {
        for i in 0..n {
            e[0] += x[i] * x[i];
            e[1] += y[i] * y[i];
        }
    }
    let a = e[1].sqrt().atan2(e[0].sqrt());
    lrintf(((32768.0f32 * a) as f64 / std::f64::consts::PI) as f32)
}

/// `celt_stereo_is_decouple()`.
fn celt_stereo_is_decouple(mem: &mut [f32], x_off: usize, y_off: usize, e_l: f32, e_r: f32, n: usize) {
    let energy_n = 1.0f32 / ((e_l * e_l + e_r * e_r).sqrt() + f32::EPSILON);
    let e_l = e_l * energy_n;
    let e_r = e_r * energy_n;
    for i in 0..n {
        mem[x_off + i] = e_l * mem[x_off + i] + e_r * mem[y_off + i];
    }
}

/// `celt_stereo_ms_decouple()`.
fn celt_stereo_ms_decouple(mem: &mut [f32], x_off: usize, y_off: usize, n: usize) {
    for i in 0..n {
        let xret = mem[x_off + i];
        mem[x_off + i] = (f64::from(mem[x_off + i] + mem[y_off + i]) * std::f64::consts::FRAC_1_SQRT_2) as f32;
        mem[y_off + i] = (f64::from(mem[y_off + i] - xret) * std::f64::consts::FRAC_1_SQRT_2) as f32;
    }
}

/// Mutable per-band state passed down the recursive PVQ search (the C code
/// reaches these through `CeltFrame *f`).
pub struct QuantState {
    /// `f->remaining2`.
    pub remaining2: i32,
    /// `f->seed` (LCG state).
    pub seed: u32,
    /// `f->spread`.
    pub spread: i32,
    /// `f->tf_change[band]`.
    pub tf_change: i32,
    /// `f->intensity_stereo`.
    pub intensity_stereo: i32,
    /// `f->apply_phase_inv`.
    pub apply_phase_inv: bool,
    /// `f->block[j].lin_energy[band]` for j = 0, 1.
    pub lin_energy: [f32; 2],
}

/// `quant_band_template()` with `quant = 1` (encode) or `0` (decode).
#[allow(unused_assignments)]
fn quant_band(
    mem: &mut [f32],
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    st: &mut QuantState,
    band: usize,
    x_off: usize,
    y_off_in: Option<usize>,
    n_in: usize,
    b_in: i32,
    blocks_in: usize,
    lowband_off_in: Option<usize>,
    duration_in: i32,
    lowband_out_off: Option<usize>,
    level: i32,
    gain: f32,
    lowband_scratch: usize,
    fill_in: u32,
    quant: bool,
) -> u32 {
    let mut n = n_in;
    let mut b = b_in;
    let mut blocks = blocks_in;
    let mut lowband_off = lowband_off_in;
    let mut duration = duration_in;
    let mut fill = fill_in;
    let mut y_off = y_off_in;

    let stereo = y_off.is_some();
    let mut split = stereo;
    let mut imid = 0i32;
    let mut iside = 0i32;
    let n0 = n;
    let mut n_b = (n / blocks) as i32;
    let mut n_b0 = n_b;
    let mut b0 = blocks as i32;
    let mut time_divide = 0i32;
    let mut recombine = 0i32;
    let mut inv = 0i32;
    let mut mid = 0.0f32;
    let mut side = 0.0f32;
    let longblocks = blocks_in == 1;
    let mut cm = 0u32;

    if n == 1 {
        let mut xi = x_off;
        for _ in 0..=u32::from(stereo) {
            let mut sign = 0i32;
            if st.remaining2 >= 1 << 3 {
                if quant {
                    sign = i32::from(mem[xi] < 0.0);
                    ff_opus_rc_put_raw(rc, sign as u32, 1);
                } else {
                    sign = 0;
                }
                st.remaining2 -= 1 << 3;
            }
            mem[xi] = 1.0f32 - 2.0f32 * sign as f32;
            xi = y_off.unwrap_or(x_off);
        }
        if let Some(lo) = lowband_out_off {
            mem[lo] = mem[x_off];
        }
        return 1;
    }

    if !stereo && level == 0 {
        let mut tf_change = st.tf_change;
        if tf_change > 0 {
            recombine = tf_change;
        }
        // Band recombining to increase frequency resolution
        if lowband_off.is_some()
            && (recombine != 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1)
        {
            let lo = lowband_off.unwrap();
            for i in 0..n {
                mem[lowband_scratch + i] = mem[lo + i];
            }
            lowband_off = Some(lowband_scratch);
        }

        for k in 0..recombine {
            if quant {
                celt_haar1(mem, x_off, n as i32 >> k, 1 << k);
            } else if let Some(lo) = lowband_off {
                celt_haar1(mem, lo, n as i32 >> k, 1 << k);
            }
            fill = u32::from(ff_celt_bit_interleave[(fill & 0xF) as usize])
                | u32::from(ff_celt_bit_interleave[(fill >> 4) as usize]) << 2;
        }
        blocks >>= recombine;
        n_b <<= recombine;

        // Increasing the time resolution
        while (n_b & 1) == 0 && tf_change < 0 {
            if quant {
                celt_haar1(mem, x_off, n_b, blocks as i32);
            } else if let Some(lo) = lowband_off {
                celt_haar1(mem, lo, n_b, blocks as i32);
            }
            fill |= fill << blocks;
            blocks <<= 1;
            n_b >>= 1;
            time_divide += 1;
            tf_change += 1;
        }
        b0 = blocks as i32;
        n_b0 = n_b;

        // Reorganize the samples in time order instead of frequency order
        if b0 > 1 {
            if quant {
                celt_deinterleave_hadamard(
                    &mut pvq.hadamard_tmp,
                    mem,
                    x_off,
                    (n_b >> recombine) as usize,
                    (b0 << recombine) as usize,
                    longblocks,
                );
            } else if let Some(lo) = lowband_off {
                celt_deinterleave_hadamard(
                    &mut pvq.hadamard_tmp,
                    mem,
                    lo,
                    (n_b >> recombine) as usize,
                    (b0 << recombine) as usize,
                    longblocks,
                );
            }
        }
    }

    // If we need 1.5 more bit than we can produce, split the band in two.
    let cache_idx = (duration + 1) * CELT_MAX_BANDS as i32 + band as i32;
    // C forms `ff_celt_cache_bits + index` even for index -1; it is only
    // dereferenced when duration >= 0. Clamping keeps the port panic-free.
    let cache_off = if cache_idx < 0 {
        0
    } else {
        ff_celt_cache_index[cache_idx as usize] as usize
    };
    let cache = &ff_celt_cache_bits[cache_off..];
    if !stereo && duration >= 0 && b > i32::from(cache[usize::from(cache[0])]) + 12 && n > 2 {
        n >>= 1;
        y_off = Some(x_off + n);
        split = true;
        duration -= 1;
        if blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        blocks = (blocks + 1) >> 1;
    }

    if split {
        let y_off = y_off.expect("split implies a second vector");
        let mut itheta = if quant {
            celt_calc_theta(&mem[x_off..], &mem[y_off..], stereo, n)
        } else {
            0
        };
        let orig_fill;
        let pulse_cap = i32::from(ff_celt_log_freq_range[band]) + duration * 8;
        let offset = (pulse_cap >> 1)
            - if stereo && n == 2 {
                CELT_QTHETA_OFFSET_TWOPHASE
            } else {
                CELT_QTHETA_OFFSET
            };
        let qn = if stereo && band as i32 >= st.intensity_stereo {
            1
        } else {
            celt_compute_qn(n as i32, b, offset, pulse_cap, stereo)
        };
        let tell = opus_rc_tell_frac(rc);
        if qn != 1 {
            if quant {
                itheta = (itheta * qn + 8192) >> 14;
                if stereo && n > 2 {
                    ff_opus_rc_enc_uint_step(rc, itheta as u32, qn / 2);
                } else if stereo || b0 > 1 {
                    ff_opus_rc_enc_uint(rc, itheta as u32, (qn + 1) as u32);
                } else {
                    ff_opus_rc_enc_uint_tri(rc, itheta as u32, qn);
                }
                itheta = itheta * 16384 / qn;
                if stereo {
                    if itheta == 0 {
                        celt_stereo_is_decouple(
                            mem,
                            x_off,
                            y_off,
                            st.lin_energy[0],
                            st.lin_energy[1],
                            n,
                        );
                    } else {
                        celt_stereo_ms_decouple(mem, x_off, y_off, n);
                    }
                }
            } else {
                itheta = 0;
            }
        } else if stereo {
            if quant {
                inv = i32::from(st.apply_phase_inv && itheta > 8192);
                if inv != 0 {
                    for i in 0..n {
                        mem[y_off + i] *= -1.0;
                    }
                }
                celt_stereo_is_decouple(
                    mem,
                    x_off,
                    y_off,
                    st.lin_energy[0],
                    st.lin_energy[1],
                    n,
                );

                if b > 2 << 3 && st.remaining2 > 2 << 3 {
                    ff_opus_rc_enc_log(rc, inv, 2);
                } else {
                    inv = 0;
                }
            } else {
                inv = 0;
            }
            itheta = 0;
        }
        let qalloc = opus_rc_tell_frac(rc) as i32 - tell as i32;
        b -= qalloc;

        orig_fill = fill;
        let mut delta;
        if itheta == 0 {
            imid = 32767;
            iside = 0;
            fill &= (1u32 << blocks) - 1;
            delta = -16384;
        } else if itheta == 16384 {
            imid = 0;
            iside = 32767;
            fill &= ((1u32 << blocks) - 1) << blocks;
            delta = 16384;
        } else {
            imid = i32::from(celt_cos(itheta as i16));
            iside = i32::from(celt_cos((16384 - itheta) as i16));
            delta = round_mul16((n as i32 - 1) << 7, celt_log2tan(iside, imid));
        }

        mid = imid as f32 / 32768.0f32;
        side = iside as f32 / 32768.0f32;

        if n == 2 && stereo {
            // Special N=2 stereo case.
            let sbits = if itheta != 0 && itheta != 16384 { 1 << 3 } else { 0 };
            let mbits = b - sbits;
            let c = itheta > 8192;
            st.remaining2 -= qalloc + sbits;

            let (x2, y2) = if c { (y_off, x_off) } else { (x_off, y_off) };
            let mut sign = 0i32;
            if sbits != 0 {
                if quant {
                    sign = i32::from(
                        mem[x2] * mem[y2 + 1] - mem[x2 + 1] * mem[y2] < 0.0,
                    );
                    ff_opus_rc_put_raw(rc, sign as u32, 1);
                } else {
                    sign = 0;
                }
            }
            let sign = 1 - 2 * sign;
            cm = quant_band(
                mem, pvq, rc, st, band, x2, None, n, mbits, blocks, lowband_off, duration,
                lowband_out_off, level, gain, lowband_scratch, orig_fill, quant,
            );
            mem[y2] = -(sign as f32) * mem[x2 + 1];
            mem[y2 + 1] = sign as f32 * mem[x2];
            for i in 0..2 {
                mem[x_off + i] *= mid;
                mem[y_off + i] *= side;
            }
            let tmp = mem[x_off];
            mem[x_off] = tmp - mem[y_off];
            mem[y_off] = tmp + mem[y_off];
            let tmp = mem[x_off + 1];
            mem[x_off + 1] = tmp - mem[y_off + 1];
            mem[y_off + 1] = tmp + mem[y_off + 1];
        } else {
            // "Normal" split code
            let mut next_lowband2: Option<usize> = None;
            let next_lowband_out1: Option<usize>;
            let next_level: i32;

            // Give more bits to low-energy MDCTs than they would otherwise
            // deserve
            if b0 > 1 && !stereo && (itheta & 0x3fff) != 0 {
                if itheta > 8192 {
                    // Rough approximation for pre-echo masking
                    delta -= delta >> (4 - duration);
                } else {
                    // Forward-masking slope of 1.5 dB per 10 ms
                    delta = 0.min(delta + ((n as i32) << 3 >> (5 - duration)));
                }
            }
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            st.remaining2 -= qalloc;

            if lowband_off.is_some() && !stereo {
                next_lowband2 = Some(lowband_off.unwrap() + n); // >32-bit split case
            }

            if stereo {
                next_lowband_out1 = lowband_out_off;
                next_level = 0;
            } else {
                next_lowband_out1 = None;
                next_level = level + 1;
            }

            let mut rebalance = st.remaining2;
            if mbits >= sbits {
                cm = quant_band(
                    mem, pvq, rc, st, band, x_off, None, n, mbits, blocks, lowband_off,
                    duration, next_lowband_out1, next_level,
                    if stereo { 1.0 } else { gain * mid },
                    lowband_scratch, fill, quant,
                );
                rebalance = mbits - (rebalance - st.remaining2);
                if rebalance > 3 << 3 && itheta != 0 {
                    sbits += rebalance - (3 << 3);
                }
                let cmt = quant_band(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks,
                    quant,
                );
                let shift = ((b0 >> 1) & (i32::from(stereo) - 1)).clamp(0, 31) as u32;
                cm |= cmt << shift;
            } else {
                cm = quant_band(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks,
                    quant,
                );
                let shift = ((b0 >> 1) & (i32::from(stereo) - 1)).clamp(0, 31) as u32;
                cm <<= shift;
                rebalance = sbits - (rebalance - st.remaining2);
                if rebalance > 3 << 3 && itheta != 16384 {
                    mbits += rebalance - (3 << 3);
                }
                cm |= quant_band(
                    mem, pvq, rc, st, band, x_off, None, n, mbits, blocks, lowband_off,
                    duration, next_lowband_out1, next_level,
                    if stereo { 1.0 } else { gain * mid },
                    lowband_scratch, fill, quant,
                );
            }
        }
    } else {
        // Basic no-split case
        let mut q = celt_bits2pulses(cache, b);
        let mut curr_bits = celt_pulses2bits(cache, q);
        st.remaining2 -= curr_bits as i32;

        // Ensures we can never bust the budget
        while st.remaining2 < 0 && q > 0 {
            st.remaining2 += curr_bits as i32;
            q -= 1;
            curr_bits = celt_pulses2bits(cache, q);
            st.remaining2 -= curr_bits as i32;
        }

        if q != 0 {
            let k = if q < 8 {
                q as usize
            } else {
                ((8 + (q & 7)) << ((q >> 3) - 1)) as usize
            };
            if quant {
                cm = celt_alg_quant(mem, x_off, pvq, rc, n, k, st.spread, blocks, gain);
            } else {
                cm = 0;
            }
        } else {
            // If there's no pulse, fill the band anyway
            let cm_mask = (1u32 << blocks) - 1;
            fill &= cm_mask;
            if fill != 0 {
                if lowband_off.is_none() {
                    // Noise
                    for i in 0..n {
                        mem[x_off + i] = (celt_rng(&mut st.seed) as i32 >> 20) as f32;
                    }
                    cm = cm_mask;
                } else {
                    // Folded spectrum
                    let lo = lowband_off.unwrap();
                    for i in 0..n {
                        // About 48 dB below the "normal" folding level
                        mem[x_off + i] = mem[lo + i]
                            + if (celt_rng(&mut st.seed) & 0x8000) != 0 {
                                1.0 / 256.0
                            } else {
                                -1.0 / 256.0
                            };
                    }
                    cm = fill;
                }
                celt_renormalize_vector(&mut mem[x_off..x_off + n], n, gain);
            } else {
                for i in 0..n {
                    mem[x_off + i] = 0.0;
                }
            }
        }
    }

    // Used by the decoder and the resynthesis-enabled encoder
    if stereo {
        let y_off = y_off.expect("stereo");
        if n > 2 {
            celt_stereo_merge(mem, x_off, y_off, mid, n);
        }
        if inv != 0 {
            for i in 0..n {
                mem[y_off + i] *= -1.0;
            }
        }
    } else if level == 0 {
        // Undo the sample reorganization going from time order to frequency
        // order
        if b0 > 1 {
            celt_interleave_hadamard(
                &mut pvq.hadamard_tmp,
                mem,
                x_off,
                (n_b >> recombine) as usize,
                (b0 << recombine) as usize,
                longblocks,
            );
        }

        // Undo time-freq changes that we did earlier
        n_b = n_b0;
        blocks = b0 as usize;
        for _ in 0..time_divide {
            blocks >>= 1;
            n_b <<= 1;
            cm |= cm >> blocks;
            celt_haar1(mem, x_off, n_b, blocks as i32);
        }

        for k in 0..recombine {
            cm = u32::from(ff_celt_bit_deinterleave[(cm & 0xFF) as usize]);
            celt_haar1(mem, x_off, n0 as i32 >> k, 1 << k);
        }
        blocks <<= recombine;

        // Scale output for later folding
        if let Some(lo) = lowband_out_off {
            let n_sqrt = (n0 as f32).sqrt();
            for i in 0..n0 {
                mem[lo + i] = n_sqrt * mem[x_off + i];
            }
        }
        cm &= (1u32 << blocks) - 1;
    }

    cm
}

/// Public entry used by `ff_celt_quant_bands`: encode one band.
pub fn pvq_encode_band(
    mem: &mut [f32],
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    st: &mut QuantState,
    band: usize,
    x_off: usize,
    y_off: Option<usize>,
    n: usize,
    b: i32,
    blocks: usize,
    lowband_off: Option<usize>,
    duration: i32,
    lowband_out_off: Option<usize>,
    level: i32,
    gain: f32,
    lowband_scratch: usize,
    fill: u32,
) -> u32 {
    quant_band(
        mem, pvq, rc, st, band, x_off, y_off, n, b, blocks, lowband_off, duration,
        lowband_out_off, level, gain, lowband_scratch, fill, true,
    )
}

/// `ff_celt_pvq_init()`: the encoder always uses `ppp_pvq_search_c`.
#[must_use]
pub fn ff_celt_pvq_init() -> CeltPVQ {
    CeltPVQ::default()
}
// ---------------------------------------------------------------------------
// celt.c — ff_celt_quant_bands / ff_celt_bitalloc (encoder direction)
// ---------------------------------------------------------------------------

/// `NORMC(bits)`: `bits << (channels - 1) << size >> 2`.
#[inline]
fn normc(bits: i32, channels: i32, size: i32) -> i32 {
    bits << (channels - 1) << size >> 2
}

/// `ff_celt_quant_bands()`: encode all CELT bands.
pub fn ff_celt_quant_bands(f: &mut CeltFrame, rc: &mut OpusRangeCoder, pvq: &mut CeltPVQ) {
    // C's `norm1[2 * 8 * 100]` (with `norm2 = norm1 + 8 * 100`) and
    // `lowband_scratch[8 * 22]` live in the shared arena; X/Y band
    // coefficients are copied in and out around every band.
    let mut mem = vec![0.0f32; QA_LEN];

    let totalbits = (f.framebits << 3) - f.anticollapse_needed;

    let mut update_lowband = true;
    let mut lowband_offset: i32 = 0;

    for i in f.start_band..f.end_band {
        let iu = i as usize;
        let mut cm = [(1u32 << f.blocks) - 1, (1u32 << f.blocks) - 1];
        let band_offset = (usize::from(ff_celt_freq_bands[iu])) << f.size;
        let band_size = (usize::from(ff_celt_freq_range[iu])) << f.size;

        mem[QA_X..QA_X + band_size]
            .copy_from_slice(&f.block[0].coeffs[band_offset..band_offset + band_size]);
        if f.channels == 2 {
            mem[QA_Y..QA_Y + band_size]
                .copy_from_slice(&f.block[1].coeffs[band_offset..band_offset + band_size]);
        }

        let consumed = opus_rc_tell_frac(rc) as i32;
        let mut effective_lowband: i32 = -1;
        let mut b = 0i32;

        // Compute how many bits we want to allocate to this band
        if i != f.start_band {
            f.remaining -= consumed;
        }
        f.remaining2 = totalbits - consumed - 1;
        if i <= f.coded_bands - 1 {
            let curr_balance = f.remaining / 3.min(f.coded_bands - i);
            b = av_clip_uintp2((f.remaining2 + 1).min(f.pulses[iu] + curr_balance), 14);
        }

        if (i32::from(ff_celt_freq_bands[iu]) - i32::from(ff_celt_freq_range[iu])
            >= i32::from(ff_celt_freq_bands[f.start_band as usize])
            || i == f.start_band + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }

        if i == f.start_band + 1 {
            // Special Hybrid Folding (RFC 8251 section 9). Copy the first band
            // into the second to ensure the second band never has to use the
            // LCG.
            let count = ((i32::from(ff_celt_freq_range[iu])
                - i32::from(ff_celt_freq_range[iu - 1])) as usize)
                << f.size;
            let src = band_offset.wrapping_sub(count);
            if src < 800 && band_offset + count <= 800 {
                mem.copy_within(QA_N1 + src..QA_N1 + src + count, QA_N1 + band_offset);
                if f.channels == 2 {
                    mem.copy_within(QA_N2 + src..QA_N2 + src + count, QA_N2 + band_offset);
                }
            }
        }

        // Get a conservative estimate of the collapse_mask's for the bands
        // we're going to be folding from.
        if lowband_offset != 0
            && (f.spread != CELT_SPREAD_AGGRESSIVE || f.blocks > 1 || f.tf_change[iu] < 0)
        {
            // This ensures we never repeat spectral content within one band
            effective_lowband = i32::from(ff_celt_freq_bands[f.start_band as usize]).max(
                i32::from(ff_celt_freq_bands[lowband_offset as usize])
                    - i32::from(ff_celt_freq_range[iu]),
            );
            let mut foldstart = lowband_offset as usize;
            loop {
                if foldstart == 0 {
                    break;
                }
                foldstart -= 1;
                if i32::from(ff_celt_freq_bands[foldstart]) <= effective_lowband {
                    break;
                }
            }
            let mut foldend = lowband_offset as usize - 1;
            loop {
                foldend += 1;
                if !(foldend < iu
                    && i32::from(ff_celt_freq_bands[foldend.min(20)])
                        < effective_lowband + i32::from(ff_celt_freq_range[iu]))
                {
                    break;
                }
            }

            cm = [0, 0];
            for j in foldstart..foldend {
                cm[0] |= u32::from(f.block[0].collapse_masks[j]);
                cm[1] |= u32::from(f.block[(f.channels - 1) as usize].collapse_masks[j]);
            }
        }

        if f.dual_stereo != 0 && i == f.intensity_stereo {
            // Switch off dual stereo to do intensity
            f.dual_stereo = 0;
            let start = (usize::from(ff_celt_freq_bands[f.start_band as usize])) << f.size;
            for j in start..band_offset {
                mem[QA_N1 + j] = (mem[QA_N1 + j] + mem[QA_N2 + j]) / 2.0;
            }
        }

        let norm_loc1 = if effective_lowband != -1 {
            Some(QA_N1 + ((effective_lowband as usize) << f.size))
        } else {
            None
        };
        let norm_loc2 = if effective_lowband != -1 {
            Some(QA_N2 + ((effective_lowband as usize) << f.size))
        } else {
            None
        };

        let mut st = QuantState {
            remaining2: f.remaining2,
            seed: f.seed,
            spread: f.spread,
            tf_change: f.tf_change[iu],
            intensity_stereo: f.intensity_stereo,
            apply_phase_inv: f.apply_phase_inv,
            lin_energy: [f.block[0].lin_energy[iu], f.block[1].lin_energy[iu]],
        };

        if f.dual_stereo != 0 {
            cm[0] = pvq_encode_band(
                &mut mem, pvq, rc, &mut st, iu, QA_X, None, band_size, b >> 1,
                f.blocks as usize, norm_loc1, f.size, Some(QA_N1 + band_offset), 0, 1.0,
                QA_SCR, cm[0],
            );

            cm[1] = pvq_encode_band(
                &mut mem, pvq, rc, &mut st, iu, QA_Y, None, band_size, b >> 1,
                f.blocks as usize, norm_loc2, f.size, Some(QA_N2 + band_offset), 0, 1.0,
                QA_SCR, cm[1],
            );
        } else {
            cm[0] = pvq_encode_band(
                &mut mem, pvq, rc, &mut st, iu, QA_X,
                if f.channels == 2 { Some(QA_Y) } else { None },
                band_size, b, f.blocks as usize, norm_loc1, f.size,
                Some(QA_N1 + band_offset), 0, 1.0, QA_SCR, cm[0] | cm[1],
            );
            cm[1] = cm[0];
        }
        f.remaining2 = st.remaining2;
        f.seed = st.seed;

        f.block[0].coeffs[band_offset..band_offset + band_size]
            .copy_from_slice(&mem[QA_X..QA_X + band_size]);
        if f.channels == 2 {
            f.block[1].coeffs[band_offset..band_offset + band_size]
                .copy_from_slice(&mem[QA_Y..QA_Y + band_size]);
        }

        f.block[0].collapse_masks[iu] = cm[0] as u8;
        f.block[(f.channels - 1) as usize].collapse_masks[iu] = cm[1] as u8;
        f.remaining += f.pulses[iu] + consumed;

        // Update the folding position only as long as we have 1 bit/sample
        // depth
        update_lowband = b > (band_size as i32) << 3;
    }
}

/// `ff_celt_bitalloc()`: encode the CELT bit allocation.
///
/// Only the `encode = 1` direction is ported (the decoder lives in
/// `rustmpeg-codecs-audio`).
pub fn ff_celt_bitalloc(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    let mut skip_startband = f.start_band;
    let mut skip_bit = 0i32;
    let mut intensitystereo_bit = 0i32;
    let mut dualstereo_bit = 0i32;
    let mut dynalloc = 6i32;
    let mut extrabits = 0i32;

    let mut boost = [0i32; CELT_MAX_BANDS];
    let mut trim_offset = [0i32; CELT_MAX_BANDS];
    let mut threshold = [0i32; CELT_MAX_BANDS];
    let mut bits1 = [0i32; CELT_MAX_BANDS];
    let mut bits2 = [0i32; CELT_MAX_BANDS];

    // Spread
    if opus_rc_tell(rc) as i32 + 4 <= f.framebits {
        ff_opus_rc_enc_cdf(rc, f.spread, &ff_celt_model_spread);
    } else {
        f.spread = CELT_SPREAD_NORMAL;
    }

    // Initialize static allocation caps
    for i in 0..CELT_MAX_BANDS {
        f.caps[i] = normc(
            (i32::from(ff_celt_static_caps[f.size as usize][(f.channels - 1) as usize][i]) + 64)
                * i32::from(ff_celt_freq_range[i]),
            f.channels,
            f.size,
        );
    }

    // Band boosts
    let mut tbits_8ths = f.framebits << 3;
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        let mut quanta = i32::from(ff_celt_freq_range[iu]) << (f.channels - 1) << f.size;
        let mut b_dynalloc = dynalloc;
        let mut boost_amount = f.alloc_boost[iu];
        quanta = ff_min(quanta << 3, ff_max(6 << 3, quanta));

        while opus_rc_tell_frac(rc) as i32 + (b_dynalloc << 3) < tbits_8ths && boost[iu] < f.caps[iu] {
            let is_boost = boost_amount;
            boost_amount -= 1;
            ff_opus_rc_enc_log(rc, is_boost, b_dynalloc as u32);

            if is_boost == 0 {
                break;
            }

            boost[iu] += quanta;
            tbits_8ths -= quanta;

            b_dynalloc = 1;
        }

        if boost[iu] != 0 {
            dynalloc = ff_max(dynalloc - 1, 2);
        }
    }

    // Allocation trim
    if opus_rc_tell_frac(rc) as i32 + (6 << 3) <= tbits_8ths {
        ff_opus_rc_enc_cdf(rc, f.alloc_trim, &ff_celt_model_alloc_trim);
    }

    // Anti-collapse bit reservation
    tbits_8ths = (f.framebits << 3) - opus_rc_tell_frac(rc) as i32 - 1;
    f.anticollapse_needed = 0;
    if f.transient && f.size >= 2 && tbits_8ths >= ((f.size + 2) << 3) {
        f.anticollapse_needed = 1 << 3;
    }
    tbits_8ths -= f.anticollapse_needed;

    // Band skip bit reservation
    if tbits_8ths >= 1 << 3 {
        skip_bit = 1 << 3;
    }
    tbits_8ths -= skip_bit;

    // Intensity/dual stereo bit reservation
    if f.channels == 2 {
        intensitystereo_bit = i32::from(ff_celt_log2_frac[(f.end_band - f.start_band) as usize]);
        if intensitystereo_bit <= tbits_8ths {
            tbits_8ths -= intensitystereo_bit;
            if tbits_8ths >= 1 << 3 {
                dualstereo_bit = 1 << 3;
                tbits_8ths -= 1 << 3;
            }
        } else {
            intensitystereo_bit = 0;
        }
    }

    // Trim offsets
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        let trim = f.alloc_trim - 5 - f.size;
        let band = i32::from(ff_celt_freq_range[iu]) * (f.end_band - i - 1);
        let duration = f.size + 3;
        let scale = duration + f.channels - 1;

        // PVQ minimum allocation threshold, below this value the band is
        // skipped
        threshold[iu] = ff_max(
            3 * i32::from(ff_celt_freq_range[iu]) << duration >> 4,
            f.channels << 3,
        );

        trim_offset[iu] = trim * (band << scale) >> 6;

        if i32::from(ff_celt_freq_range[iu]) << f.size == 1 {
            trim_offset[iu] -= f.channels << 3;
        }
    }

    // Bisection
    let mut low = 1;
    let mut high = CELT_VECTORS - 1;
    let mut done;
    let mut total;
    while low <= high {
        let center = (low + high) >> 1;
        done = 0;
        total = 0;

        for i in (f.start_band..f.end_band).rev() {
            let iu = i as usize;
            let mut bandbits = normc(
                i32::from(ff_celt_freq_range[iu]) * i32::from(ff_celt_static_alloc[center as usize][iu]),
                f.channels,
                f.size,
            );

            if bandbits != 0 {
                bandbits = ff_max(bandbits + trim_offset[iu], 0);
            }
            bandbits += boost[iu];

            if bandbits >= threshold[iu] || done != 0 {
                done = 1;
                total += ff_min(bandbits, f.caps[iu]);
            } else if bandbits >= f.channels << 3 {
                total += f.channels << 3;
            }
        }

        if total > tbits_8ths {
            high = center - 1;
        } else {
            low = center + 1;
        }
    }
    high = low;
    low -= 1;

    // Bisection
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        bits1[iu] = normc(
            i32::from(ff_celt_freq_range[iu]) * i32::from(ff_celt_static_alloc[low as usize][iu]),
            f.channels,
            f.size,
        );
        bits2[iu] = if high >= CELT_VECTORS {
            f.caps[iu]
        } else {
            normc(
                i32::from(ff_celt_freq_range[iu])
                    * i32::from(ff_celt_static_alloc[high as usize][iu]),
                f.channels,
                f.size,
            )
        };

        if bits1[iu] != 0 {
            bits1[iu] = ff_max(bits1[iu] + trim_offset[iu], 0);
        }
        if bits2[iu] != 0 {
            bits2[iu] = ff_max(bits2[iu] + trim_offset[iu], 0);
        }

        if low != 0 {
            bits1[iu] += boost[iu];
        }
        bits2[iu] += boost[iu];

        if boost[iu] != 0 {
            skip_startband = i;
        }
        bits2[iu] = ff_max(bits2[iu] - bits1[iu], 0);
    }

    // Bisection
    low = 0;
    high = 1 << CELT_ALLOC_STEPS;
    for _ in 0..CELT_ALLOC_STEPS {
        let center = (low + high) >> 1;
        done = 0;
        total = 0;

        for j in (f.start_band..f.end_band).rev() {
            let ju = j as usize;
            let bandbits = bits1[ju] + (center * bits2[ju] >> CELT_ALLOC_STEPS);

            if bandbits >= threshold[ju] || done != 0 {
                done = 1;
                total += ff_min(bandbits, f.caps[ju]);
            } else if bandbits >= f.channels << 3 {
                total += f.channels << 3;
            }
        }
        if total > tbits_8ths {
            high = center;
        } else {
            low = center;
        }
    }

    // Bisection
    done = 0;
    total = 0;
    for i in (f.start_band..f.end_band).rev() {
        let iu = i as usize;
        let mut bandbits = bits1[iu] + (low * bits2[iu] >> CELT_ALLOC_STEPS);

        if bandbits >= threshold[iu] || done != 0 {
            done = 1;
        } else {
            bandbits = if bandbits >= f.channels << 3 {
                f.channels << 3
            } else {
                0
            };
        }

        bandbits = ff_min(bandbits, f.caps[iu]);
        f.pulses[iu] = bandbits;
        total += bandbits;
    }

    // Band skipping
    // C: for (f->coded_bands = f->end_band; ; f->coded_bands--) — the
    // decrement happens at the END of the body (breaks skip it).
    f.coded_bands = f.end_band;
    loop {
        let j = f.coded_bands - 1;
        let ju = j as usize;

        if j == skip_startband {
            // all remaining bands are not skipped
            tbits_8ths += skip_bit;
            break;
        }

        // determine the number of bits available for coding "do not skip" markers
        let mut remaining = tbits_8ths - total;
        let bandbits = remaining / (i32::from(ff_celt_freq_bands[(j + 1) as usize])
            - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        remaining -= bandbits
            * (i32::from(ff_celt_freq_bands[(j + 1) as usize])
                - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        let mut allocation = f.pulses[ju]
            + bandbits * i32::from(ff_celt_freq_range[ju]);
        allocation += ff_max(
            remaining
                - (i32::from(ff_celt_freq_bands[j as usize])
                    - i32::from(ff_celt_freq_bands[f.start_band as usize])),
            0,
        );

        // a "do not skip" marker is only coded if the allocation is
        // above the chosen threshold
        if allocation >= ff_max(threshold[ju], (f.channels + 1) << 3) {
            let do_not_skip = i32::from(f.coded_bands <= f.skip_band_floor);
            ff_opus_rc_enc_log(rc, do_not_skip, 1);

            if do_not_skip != 0 {
                break;
            }

            total += 1 << 3;
            allocation -= 1 << 3;
        }

        // the band is skipped, so reclaim its bits
        total -= f.pulses[ju];
        if intensitystereo_bit != 0 {
            total -= intensitystereo_bit;
            intensitystereo_bit =
                i32::from(ff_celt_log2_frac[(j - f.start_band) as usize]);
            total += intensitystereo_bit;
        }

        f.pulses[ju] = if allocation >= f.channels << 3 {
            f.channels << 3
        } else {
            0
        };
        total += f.pulses[ju];

        f.coded_bands -= 1;
    }

    // IS start band
    if intensitystereo_bit != 0 {
        f.intensity_stereo = ff_min(f.intensity_stereo, f.coded_bands);
        ff_opus_rc_enc_uint(
            rc,
            f.intensity_stereo as u32,
            (f.coded_bands + 1 - f.start_band) as u32,
        );
    }

    // DS flag
    if f.intensity_stereo <= f.start_band {
        tbits_8ths += dualstereo_bit; /* no intensity stereo means no dual stereo */
    } else if dualstereo_bit != 0 {
        ff_opus_rc_enc_log(rc, f.dual_stereo, 1);
    }

    // Supply the remaining bits in this frame to lower bands
    let mut remaining = tbits_8ths - total;
    let bandbits = remaining
        / (i32::from(ff_celt_freq_bands[f.coded_bands as usize])
            - i32::from(ff_celt_freq_bands[f.start_band as usize]));
    remaining -= bandbits
        * (i32::from(ff_celt_freq_bands[f.coded_bands as usize])
            - i32::from(ff_celt_freq_bands[f.start_band as usize]));
    for i in f.start_band..f.coded_bands {
        let iu = i as usize;
        let bits = ff_min(remaining, i32::from(ff_celt_freq_range[iu]));
        f.pulses[iu] += bits + bandbits * i32::from(ff_celt_freq_range[iu]);
        remaining -= bits;
    }

    // Finally determine the allocation
    let mut i = f.start_band;
    while i < f.coded_bands {
        let iu = i as usize;
        let n = i32::from(ff_celt_freq_range[iu]) << f.size;
        let prev_extra = extrabits;
        f.pulses[iu] += extrabits;

        if n > 1 {
            let dof: i32; // degrees of freedom
            let temp: i32; // dof * channels * log(dof)
            let fine_bits: i32;
            let mut max_bits: i32;
            let mut offset: i32; // fine energy quantization offset, i.e.
                                 // extra bits assigned over the standard
                                 // totalbits/dof

            extrabits = ff_max(f.pulses[iu] - f.caps[iu], 0);
            f.pulses[iu] -= extrabits;

            // intensity stereo makes use of an extra degree of freedom
            dof = n * f.channels
                + i32::from(f.channels == 2 && n > 2 && f.dual_stereo == 0 && i < f.intensity_stereo);
            temp = dof * (i32::from(ff_celt_log_freq_range[iu]) + (f.size << 3));
            offset = (temp >> 1) - dof * CELT_FINE_OFFSET;
            if n == 2 {
                // dof=2 is the only case that doesn't fit the model
                offset += dof << 1;
            }

            // grant an additional bias for the first and second pulses
            if f.pulses[iu] + offset < 2 * (dof << 3) {
                offset += temp >> 2;
            } else if f.pulses[iu] + offset < 3 * (dof << 3) {
                offset += temp >> 3;
            }

            fine_bits = (f.pulses[iu] + offset + (dof << 2)) / (dof << 3);
            max_bits = ff_min((f.pulses[iu] >> 3) >> (f.channels - 1), CELT_MAX_FINE_BITS);
            max_bits = ff_max(max_bits, 0);
            f.fine_bits[iu] = av_clip(fine_bits, 0, max_bits);

            // If fine_bits was rounded down or capped,
            // give priority for the final fine energy pass
            f.fine_priority[iu] =
                i32::from(f.fine_bits[iu] * (dof << 3) >= f.pulses[iu] + offset);

            // the remaining bits are assigned to PVQ
            f.pulses[iu] -= f.fine_bits[iu] << (f.channels - 1) << 3;
        } else {
            // all bits go to fine energy except for the sign bit
            extrabits = ff_max(f.pulses[iu] - (f.channels << 3), 0);
            f.pulses[iu] -= extrabits;
            f.fine_bits[iu] = 0;
            f.fine_priority[iu] = 1;
        }

        // hand back a limited number of extra fine energy bits to this band
        if extrabits > 0 {
            let mut fineextra = ff_min(
                extrabits >> (f.channels + 2),
                CELT_MAX_FINE_BITS - f.fine_bits[iu],
            );
            f.fine_bits[iu] += fineextra;

            fineextra <<= f.channels + 2;
            f.fine_priority[iu] = i32::from(fineextra >= extrabits - prev_extra);
            extrabits -= fineextra;
        }
        i += 1;
    }
    f.remaining = extrabits;

    // skipped bands dedicate all of their bits for fine energy
    while i < f.end_band {
        let iu = i as usize;
        f.fine_bits[iu] = f.pulses[iu] >> (f.channels - 1) >> 3;
        f.pulses[iu] = 0;
        f.fine_priority[iu] = i32::from(f.fine_bits[iu] < 1);
        i += 1;
    }
}
// ---------------------------------------------------------------------------
// enc_utils.h — Bessel band-energy filters
// ---------------------------------------------------------------------------

/// `FFBesselFilter` (enc_utils.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct FFBesselFilter {
    /// `a[3]`.
    pub a: [f32; 3],
    /// `b[2]`.
    pub b: [f32; 2],
    /// `x[3]`.
    pub x: [f32; 3],
    /// `y[3]`.
    pub y: [f32; 3],
}

/// `bessel_reinit()`: fills the coefficients, returns 1 if unstable.
fn bessel_reinit(s: &mut FFBesselFilter, n: f32, f0: f32, fs: f32, highpass: i32) -> i32 {
    let unstable;
    let c;
    let cfreq;
    let w0;
    let k1;
    let k2;

    // C: pow(2.0f, 1.0f/n) promotes to double; the double result is
    // rounded to f32 at the sqrtf() call site.
    let p = 2.0f64.powf(f64::from(1.0f32 / n));
    let inner = (p - 0.75f64) as f32;
    let t = (inner.sqrt() - 0.5f32).sqrt();

    if highpass == 0 {
        c = (1.0f32 / t) / 3.0f32.sqrt();
        cfreq = c * f0 / fs;
        unstable = i32::from(cfreq <= 0.0f32 || cfreq >= 1.0f32 / 4.0f32);
    } else {
        c = 3.0f32.sqrt() * t;
        cfreq = 0.5f32 - c * f0 / fs;
        unstable = i32::from(cfreq <= 3.0f32 / 8.0f32 || cfreq >= 1.0f32 / 2.0f32);
    }

    w0 = (std::f64::consts::PI * f64::from(cfreq)) as f32;
    let w0 = w0.tan();
    k1 = 3.0f32 * w0;
    k2 = 3.0f32 * w0;

    s.a[0] = k2 / (1.0f32 + k1 + k2);
    s.a[1] = 2.0f32 * s.a[0];
    s.a[2] = s.a[0];
    s.b[0] = 2.0f32 * s.a[0] * (1.0f32 / k2 - 1.0f32);
    s.b[1] = 1.0f32 - (s.a[0] + s.a[1] + s.a[2] + s.b[0]);

    if highpass != 0 {
        s.a[1] *= -1.0;
        s.b[0] *= -1.0;
    }

    unstable
}

/// `bessel_init()`.
fn bessel_init(s: &mut FFBesselFilter, n: f32, f0: f32, fs: f32, highpass: i32) -> i32 {
    *s = FFBesselFilter::default();
    bessel_reinit(s, n, f0, fs, highpass)
}

/// `bessel_filter()`.
fn bessel_filter(s: &mut FFBesselFilter, x: f32) -> f32 {
    s.x[2] = s.x[1];
    s.x[1] = s.x[0];
    s.x[0] = x;
    s.y[2] = s.y[1];
    s.y[1] = s.y[0];
    s.y[0] = s.a[0] * s.x[0]
        + s.a[1] * s.x[1]
        + s.a[2] * s.x[2]
        + s.b[0] * s.y[1]
        + s.b[1] * s.y[2];
    s.y[0]
}

// ---------------------------------------------------------------------------
// enc_psy.h structs
// ---------------------------------------------------------------------------

/// `OpusPsyStep` (enc_psy.h).
///
/// The C `float *bands[OPUS_MAX_CHANNELS][CELT_MAX_BANDS]` pointers into
/// `coeffs` are computed on the fly (`ff_celt_freq_bands[i] << bsize_analysis`).
#[derive(Clone)]
pub struct OpusPsyStep {
    /// `index`.
    pub index: i32,
    /// `silence`.
    pub silence: bool,
    /// `energy`.
    pub energy: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `tone`.
    pub tone: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `stereo`.
    pub stereo: [f32; CELT_MAX_BANDS],
    /// `change_amp`.
    pub change_amp: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `total_change`.
    pub total_change: f32,
    /// `coeffs[OPUS_MAX_CHANNELS][OPUS_BLOCK_SIZE(CELT_BLOCK_960)]`.
    pub coeffs: [[f32; 960]; OPUS_MAX_CHANNELS],
}

impl Default for OpusPsyStep {
    fn default() -> Self {
        Self {
            index: 0,
            silence: false,
            energy: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            tone: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            stereo: [0.0; CELT_MAX_BANDS],
            change_amp: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            total_change: 0.0,
            coeffs: [[0.0; 960]; OPUS_MAX_CHANNELS],
        }
    }
}

/// `OpusBandExcitation` (enc_psy.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct OpusBandExcitation {
    /// `excitation`.
    pub excitation: f32,
    /// `excitation_dist`.
    pub excitation_dist: f32,
    /// `excitation_init`.
    pub excitation_init: f32,
}

/// `OpusPsyContext` (enc_psy.h).
///
/// The C `AVCodecContext *avctx` and `struct FFBufQueue *bufqueue` pointers
/// are replaced by copied scalar fields and an explicit `bufqueue` argument.
pub struct OpusPsyContext {
    /// `avctx->sample_rate`.
    pub sample_rate: i32,
    /// `avctx->frame_size`.
    pub frame_size: i32,
    /// `avctx->ch_layout.nb_channels`.
    pub channels: i32,
    /// `avctx->bit_rate`.
    pub bit_rate: i64,
    /// `avctx->flags`.
    pub flags: i64,
    /// `dsp`.
    pub dsp: AVFloatDSPContext,
    /// `options`.
    pub options: OpusEncOptions,
    /// `ex`.
    pub ex: [[OpusBandExcitation; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `bfilter_lo`.
    pub bfilter_lo: [[FFBesselFilter; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `bfilter_hi`.
    pub bfilter_hi: [[FFBesselFilter; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `steps[FF_BUFQUEUE_SIZE + 1]` (only `max_steps` live).
    pub steps: Vec<OpusPsyStep>,
    /// `max_steps`.
    pub max_steps: usize,
    /// `window[CELT_BLOCK_NB]`.
    pub window: [Vec<f32>; CELT_BLOCK_NB as usize],
    /// `mdct[CELT_BLOCK_NB]`.
    pub mdct: [Option<TxHandle<f32>>; CELT_BLOCK_NB as usize],
    /// `bsize_analysis`.
    pub bsize_analysis: i32,
    /// `scratch[2048]`.
    pub scratch: [f32; 2048],
    /// `avg_is_band`.
    pub avg_is_band: f32,
    /// `dual_stereo_used`.
    pub dual_stereo_used: i64,
    /// `total_packets_out`.
    pub total_packets_out: i64,
    /// `p`.
    pub p: OpusPacketInfo,
    /// `buffered_steps`.
    pub buffered_steps: i32,
    /// `steps_to_process`.
    pub steps_to_process: i32,
    /// `eof`.
    pub eof: bool,
    /// `lambda`.
    pub lambda: f32,
    /// `inflection_points`.
    pub inflection_points: Vec<i32>,
    /// `inflection_points_count`.
    pub inflection_points_count: i32,
}

impl Default for OpusPsyContext {
    fn default() -> Self {
        Self {
            sample_rate: 0,
            frame_size: 0,
            channels: 0,
            bit_rate: 0,
            flags: 0,
            dsp: avpriv_float_dsp_alloc(0),
            options: OpusEncOptions::default(),
            ex: [[OpusBandExcitation::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            bfilter_lo: [[FFBesselFilter::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            bfilter_hi: [[FFBesselFilter::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            steps: Vec::new(),
            max_steps: 0,
            window: std::array::from_fn(|_| Vec::new()),
            mdct: std::array::from_fn(|_| None),
            bsize_analysis: 0,
            scratch: [0.0; 2048],
            avg_is_band: 0.0,
            dual_stereo_used: 0,
            total_packets_out: 0,
            p: OpusPacketInfo::default(),
            buffered_steps: 0,
            steps_to_process: 0,
            eof: false,
            lambda: 1.0,
            inflection_points: Vec::new(),
            inflection_points_count: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// enc_psy.c
// ---------------------------------------------------------------------------

/// `pvq_band_cost()`: trial-encode one band and return its weighted cost.
fn pvq_band_cost(
    pvq: &mut CeltPVQ,
    f: &mut CeltFrame,
    rc: &mut OpusRangeCoder,
    band: usize,
    bits: &mut f32,
    lambda: f32,
) -> f32 {
    let cm = [(1u32 << f.blocks) - 1, (1u32 << f.blocks) - 1];
    let band_size = (i32::from(ff_celt_freq_range[band]) << f.size) as usize;
    let mut mem = vec![0.0f32; QA_LEN];
    let x_orig = usize::from(ff_celt_freq_bands[band]) << f.size;
    let y_orig = x_orig;
    let rollback_bits = opus_rc_tell_frac(rc);
    let rollback_ctx = rc.clone();

    mem[QA_X..QA_X + band_size]
        .copy_from_slice(&f.block[0].coeffs[x_orig..x_orig + band_size]);
    if f.channels == 2 {
        mem[QA_Y..QA_Y + band_size]
            .copy_from_slice(&f.block[1].coeffs[y_orig..y_orig + band_size]);
    }

    f.remaining2 = ((f.framebits << 3) - f.anticollapse_needed)
        - opus_rc_tell_frac(rc) as i32
        - 1;
    let mut b = 0i32;
    if band as i32 <= f.coded_bands - 1 {
        let curr_balance = f.remaining / 3.min(f.coded_bands - band as i32);
        b = av_clip_uintp2((f.remaining2 + 1).min(f.pulses[band] + curr_balance), 14);
    }

    let mut st = QuantState {
        remaining2: f.remaining2,
        seed: f.seed,
        spread: f.spread,
        tf_change: f.tf_change[band],
        intensity_stereo: f.intensity_stereo,
        apply_phase_inv: f.apply_phase_inv,
        lin_energy: [f.block[0].lin_energy[band], f.block[1].lin_energy[band]],
    };

    if f.dual_stereo != 0 {
        pvq_encode_band(
            &mut mem, pvq, rc, &mut st, band, QA_X, None, band_size, b / 2,
            f.blocks as usize, None, f.size, Some(QA_N1), 0, 1.0, QA_SCR, cm[0],
        );

        pvq_encode_band(
            &mut mem, pvq, rc, &mut st, band, QA_Y, None, band_size, b / 2,
            f.blocks as usize, None, f.size, Some(QA_N2), 0, 1.0, QA_SCR, cm[1],
        );
    } else {
        pvq_encode_band(
            &mut mem, pvq, rc, &mut st, band, QA_X,
            if f.channels == 2 { Some(QA_Y) } else { None },
            band_size, b, f.blocks as usize, None, f.size, Some(QA_N1), 0, 1.0,
            QA_SCR, cm[0] | cm[1],
        );
    }

    let mut err_x = 0.0f32;
    let mut err_y = 0.0f32;
    for i in 0..band_size {
        let dx = mem[QA_X + i] - f.block[0].coeffs[x_orig + i];
        err_x += dx * dx;
        if f.channels == 2 {
            let dy = mem[QA_Y + i] - f.block[1].coeffs[y_orig + i];
            err_y += dy * dy;
        }
    }

    let dist = err_x.sqrt() + err_y.sqrt();
    let cost = (opus_rc_tell_frac(rc) - rollback_bits) as f32 / 8.0f32;
    *bits += cost;

    *rc = rollback_ctx;

    lambda * dist * cost
}

/// `step_collect_psy_metrics()`: populate one psy step's metrics.
fn step_collect_psy_metrics(s: &mut OpusPsyContext, bufqueue: &FFBufQueue, index: i32) {
    let mut silence = 0i32;
    let half_samples = opus_block_size(s.bsize_analysis);
    let step_samples = s.frame_size;
    let steps_per_half = half_samples / step_samples;

    let OpusPsyContext {
        steps,
        ex,
        bfilter_lo,
        bfilter_hi,
        scratch,
        dsp,
        window,
        mdct,
        bsize_analysis,
        channels,
        ..
    } = s;
    let st = &mut steps[index as usize];
    st.index = index;

    for ch in 0..*channels as usize {
        let len = (opus_block_size(*bsize_analysis) << 1) as usize;
        scratch[..len].fill(0.0);

        for i in 1..=ff_min(steps_per_half, index + 1) {
            let offset = ((steps_per_half - i) * step_samples) as usize;
            let cur = bufqueue.peek((index + 1 - i) as usize).unwrap();
            let n = cur.nb_samples as usize;
            let vals = plane_f32(cur.plane(ch), n);
            scratch[offset..offset + n].copy_from_slice(&vals);
        }
        for i in 0..steps_per_half {
            if index + 1 + i >= bufqueue.available as i32 {
                break;
            }
            let offset = ((steps_per_half + i) * step_samples) as usize;
            let cur = bufqueue.peek((index + 1 + i) as usize).unwrap();
            let n = cur.nb_samples as usize;
            let vals = plane_f32(cur.plane(ch), n);
            scratch[offset..offset + n].copy_from_slice(&vals);
        }

        let src = scratch[..len].to_vec();
        (dsp.vector_fmul)(&mut scratch[..len], &src, &window[*bsize_analysis as usize][..len], len);

        let handle = mdct[*bsize_analysis as usize].as_mut().unwrap();
        handle.run(&mut st.coeffs[ch], &scratch[..], 4);
    }

    for ch in 0..*channels as usize {
        for i in 0..CELT_MAX_BANDS {
            let mut energy = 0.0f32;
            let mut dist_dev = 0.0f32;
            let range = (i32::from(ff_celt_freq_range[i]) << *bsize_analysis) as usize;
            let band_off = (usize::from(ff_celt_freq_bands[i]) << *bsize_analysis) as usize;
            for j in 0..range {
                let c = st.coeffs[ch][band_off + j];
                energy += c * c;
            }

            st.energy[ch][i] += energy.sqrt();
            silence |= i32::from(st.energy[ch][i] != 0.0);
            let avg_c_s = energy / range as f32;

            for j in 0..range {
                let c = st.coeffs[ch][band_off + j];
                let c_s = c * c;
                dist_dev += (avg_c_s - c_s) * (avg_c_s - c_s);
            }

            st.tone[ch][i] += dist_dev.sqrt();
        }
    }

    st.silence = silence == 0;

    if *channels > 1 {
        for i in 0..CELT_MAX_BANDS {
            let mut incompat = 0.0f32;
            let range = (i32::from(ff_celt_freq_range[i]) << *bsize_analysis) as usize;
            let band_off = (usize::from(ff_celt_freq_bands[i]) << *bsize_analysis) as usize;
            for j in 0..range {
                let d = st.coeffs[0][band_off + j] - st.coeffs[1][band_off + j];
                incompat += d * d;
            }
            st.stereo[i] = incompat.sqrt();
        }
    }

    for ch in 0..*channels as usize {
        for i in 0..CELT_MAX_BANDS {
            let mut bp_e = bessel_filter(&mut bfilter_lo[ch][i], st.energy[ch][i]);
            bp_e = bessel_filter(&mut bfilter_hi[ch][i], bp_e);
            bp_e *= bp_e;
            let exc = &mut ex[ch][i];
            if bp_e > exc.excitation {
                st.change_amp[ch][i] = bp_e - exc.excitation;
                st.total_change += st.change_amp[ch][i];
                exc.excitation = bp_e;
                exc.excitation_init = bp_e;
                exc.excitation_dist = 0.0;
            }
            if exc.excitation > 0.0 {
                exc.excitation -= av_clipf(
                    1.0f32 / exc.excitation_dist.exp(),
                    exc.excitation_init / 20.0f32,
                    (f64::from(exc.excitation_init) / 1.09f64) as f32,
                );
                exc.excitation = exc.excitation.max(0.0);
                exc.excitation_dist += 1.0;
            }
        }
    }
}

/// `search_for_change_points()`.
fn search_for_change_points(
    s: &mut OpusPsyContext,
    tgt_change: f32,
    offset_s: i32,
    offset_e: i32,
    resolution: i32,
    level: i32,
) {
    let mut c_change = 0.0f32;
    if (offset_e - offset_s) <= resolution {
        return;
    }
    let mut i = offset_s;
    while i < offset_e {
        c_change += s.steps[i as usize].total_change;
        if c_change > tgt_change {
            break;
        }
        i += 1;
    }
    if i == offset_e {
        return;
    }
    search_for_change_points(s, tgt_change / 2.0, offset_s, i, resolution, level + 1);
    s.inflection_points[s.inflection_points_count as usize] = i;
    s.inflection_points_count += 1;
    search_for_change_points(s, tgt_change / 2.0, i + 1, offset_e, resolution, level + 1);
}

/// `flush_silent_frames()`.
fn flush_silent_frames(s: &mut OpusPsyContext) -> bool {
    let step_samples = s.frame_size;
    let mut silent_frames = 0i32;
    while silent_frames < s.buffered_steps {
        if !s.steps[silent_frames as usize].silence {
            break;
        }
        silent_frames += 1;
    }
    silent_frames -= 1;
    if silent_frames < 0 {
        return false;
    }

    let mut fsize = CELT_BLOCK_960;
    while fsize > CELT_BLOCK_120 {
        let packet_samples = opus_block_size(fsize);
        let steps_per_packet = packet_samples / step_samples;

        if steps_per_packet < 1 || silent_frames < steps_per_packet {
            fsize -= 1;
            continue;
        }
        // 48 * CELT_SHORT_BLOCKSIZE = 5760 samples = 120 ms; matches the
        // historical (48 >> fsize) cap for frame_size = 120.
        s.p.frames = ff_min(
            silent_frames / steps_per_packet,
            (48 * CELT_SHORT_BLOCKSIZE) / packet_samples,
        );
        s.p.framesize = fsize;
        return true;
    }

    false
}

/// `psy_output_groups()`: decide frame size and frames per packet.
fn psy_output_groups(s: &mut OpusPsyContext) {
    let max_delay_samples = (s.options.max_delay_ms * s.sample_rate as f32) / 1000.0;
    let max_bsize = ff_min(
        opus_samples_to_block_size(max_delay_samples as i32),
        CELT_BLOCK_960,
    );

    // These don't change for now
    s.p.mode = OPUS_MODE_CELT;
    s.p.bandwidth = OPUS_BANDWIDTH_FULLBAND;

    // Flush silent frames ASAP
    if s.steps[0].silence && flush_silent_frames(s) {
        return;
    }

    s.p.framesize = ff_min(max_bsize, CELT_BLOCK_960);
    s.p.frames = 1;
}

/// `ff_opus_psy_process()`: returns 1 when more input is needed.
pub fn ff_opus_psy_process(s: &mut OpusPsyContext, bufqueue: &FFBufQueue, p: &mut OpusPacketInfo) -> i32 {
    let mut total_energy_change = 0.0f32;

    if s.buffered_steps < s.max_steps as i32 && !s.eof {
        // awin counts how many bufqueue entries fill one MDCT half-window.
        // With frame_size=120 this is 8 (matches the historical 1 << bsize_analysis);
        // with frame_size=960 it is 1, so we collect every call.
        let awin = opus_block_size(s.bsize_analysis) / s.frame_size;
        s.steps_to_process += 1;
        if s.steps_to_process >= awin {
            step_collect_psy_metrics(s, bufqueue, s.buffered_steps - awin + 1);
            s.steps_to_process = 0;
        }
        s.buffered_steps += 1;
        if s.buffered_steps < s.max_steps as i32 {
            return 1;
        }
    }

    for i in 0..s.buffered_steps as usize {
        total_energy_change += s.steps[i].total_change;
    }

    search_for_change_points(
        s,
        total_energy_change / 2.0,
        0,
        s.buffered_steps,
        1,
        0,
    );

    psy_output_groups(s);

    p.frames = s.p.frames;
    p.framesize = s.p.framesize;
    p.mode = s.p.mode;
    p.bandwidth = s.p.bandwidth;

    0
}

/// `ff_opus_psy_celt_frame_init()`.
pub fn ff_opus_psy_celt_frame_init(s: &OpusPsyContext, f: &mut CeltFrame, index: i32) {
    let mut neighbouring_points = 0i32;
    let mut start_offset = 0i32;
    let steps_per_frame = opus_block_size(s.p.framesize) / s.frame_size;
    let step_offset = steps_per_frame * index;
    let mut silence = 1i32;

    f.start_band = if s.p.mode == OPUS_MODE_HYBRID { 17 } else { 0 };
    f.end_band = i32::from(ff_celt_band_end[s.p.bandwidth as usize]);
    f.channels = s.channels;
    f.size = s.p.framesize;

    for i in 0..steps_per_frame {
        silence &= i32::from(s.steps[(index * steps_per_frame + i) as usize].silence);
    }

    f.silence = silence != 0;
    if f.silence {
        // Explicitly signal silence in a 2 byte frame, like libopus does.
        // A zero length frame would instead signal a lost frame to decoders,
        // which conceal it by extrapolating the preceding audio.
        f.framebits = 16;
        f.intensity_stereo = f.end_band; /* Read by postencode_update for avg_is_band */
        return;
    }

    for i in 0..s.inflection_points_count {
        if s.inflection_points[i as usize] >= step_offset {
            start_offset = i;
            break;
        }
    }

    for i in start_offset..ff_min(steps_per_frame, s.inflection_points_count - start_offset) {
        if s.inflection_points[i as usize] < (step_offset + steps_per_frame) {
            neighbouring_points += 1;
        }
    }

    // Transient flagging
    f.transient = neighbouring_points > 0;
    f.blocks = if f.transient {
        opus_block_size(s.p.framesize) / CELT_OVERLAP as i32
    } else {
        1
    };

    // Some sane defaults
    f.pfilter = 0;
    f.pf_gain = 0.5f32;
    f.pf_octave = 2;
    f.pf_period = 1;
    f.pf_tapset = 2;

    // More sane defaults
    f.tf_select = 0;
    f.anticollapse = 1;
    f.alloc_trim = 5;
    f.skip_band_floor = f.end_band;
    f.intensity_stereo = f.end_band;
    f.dual_stereo = 0;
    f.spread = CELT_SPREAD_NORMAL;
    f.tf_change = [0; CELT_MAX_BANDS];
    f.alloc_boost = [0; CELT_MAX_BANDS];
}

/// `celt_gauge_psy_weight()`.
fn celt_gauge_psy_weight(
    s: &OpusPsyContext,
    index: i32,
    steps_per_frame: i32,
    f_out: &mut CeltFrame,
) {
    let frame_size = opus_block_size(s.p.framesize);
    let mut tonal = 0.0f32;

    // Pseudo-weights
    let mut band_score = [0.0f32; CELT_MAX_BANDS];
    let mut max_score = 1.0f32;

    // Pass one - one loop around each band, computing unquant stuff
    for i in 0..CELT_MAX_BANDS {
        let mut weight = 0.0f32;
        let mut tonal_contrib = 0.0f32;
        for f in 0..steps_per_frame as usize {
            weight = s.steps[(index + f as i32) as usize].stereo[i];
            for ch in 0..s.channels as usize {
                let st = &s.steps[(index + f as i32) as usize];
                weight += st.change_amp[ch][i] + st.tone[ch][i] + st.energy[ch][i];
                tonal_contrib += st.tone[ch][i];
            }
        }
        tonal += tonal_contrib;
        band_score[i] = weight;
    }

    tonal /= CELT_MAX_BANDS as f32;

    for i in 0..CELT_MAX_BANDS {
        if band_score[i] > max_score {
            max_score = band_score[i];
        }
    }

    for i in 0..CELT_MAX_BANDS {
        f_out.alloc_boost[i] = ((band_score[i] / max_score) * 3.0f32) as i32;
        //TODO: implements frame_bits adjustment.
    }

    tonal /= 1333136.0f32;
    f_out.spread = av_clip_uintp2(lrintf(tonal), 2);

    let mut rate = s.bit_rate as f32 + 0.0f32 * frame_size as f32 * 16.0f32;
    rate *= s.lambda;
    rate /= (s.sample_rate / frame_size) as f32;

    f_out.framebits = lrintf(rate);
    f_out.framebits = ff_min(f_out.framebits, OPUS_MAX_FRAME_SIZE * 8);
    f_out.framebits = ff_align(f_out.framebits, 8);
}

/// `bands_dist()`.
fn bands_dist(s: &OpusPsyContext, f: &mut CeltFrame, pvq: &mut CeltPVQ, total_dist: &mut f32) -> i32 {
    let mut tdist: i32 = 0;
    let mut dump = OpusRangeCoder::default();

    ff_opus_rc_enc_init(&mut dump);
    ff_celt_bitalloc(f, &mut dump);

    for i in 0..CELT_MAX_BANDS {
        let mut bits = 0.0f32;
        let dist = pvq_band_cost(pvq, f, &mut dump, i, &mut bits, s.lambda);
        tdist = (tdist as f32 + dist) as i32;
    }

    *total_dist = tdist as f32;

    0
}

/// `celt_search_for_dual_stereo()`.
fn celt_search_for_dual_stereo(s: &mut OpusPsyContext, f: &mut CeltFrame, pvq: &mut CeltPVQ) {
    let td1;
    let td2;
    f.dual_stereo = 0;

    if s.channels < 2 {
        return;
    }

    let mut d1 = 0.0f32;
    let mut d2 = 0.0f32;
    bands_dist(s, f, pvq, &mut d1);
    f.dual_stereo = 1;
    bands_dist(s, f, pvq, &mut d2);
    td1 = d1;
    td2 = d2;

    f.dual_stereo = i32::from(td2 < td1);
    s.dual_stereo_used += i64::from(td2 < td1);
}

/// `celt_search_for_intensity()`.
fn celt_search_for_intensity(s: &mut OpusPsyContext, f: &mut CeltFrame, pvq: &mut CeltPVQ) {
    let mut best_band = CELT_MAX_BANDS as i32 - 1;
    let mut best_dist = f32::MAX;
    // TODO: fix, make some heuristic up here using the lambda value
    let end_band = 0.0f32;

    if s.channels < 2 {
        return;
    }

    let mut i = f.end_band;
    while i as f32 >= end_band {
        f.intensity_stereo = i;
        let mut dist = 0.0f32;
        bands_dist(s, f, pvq, &mut dist);
        if best_dist > dist {
            best_dist = dist;
            best_band = i;
        }
        i -= 1;
    }

    f.intensity_stereo = best_band;
    s.avg_is_band = (s.avg_is_band + f.intensity_stereo as f32) / 2.0f32;
}

/// `celt_search_for_tf()`.
fn celt_search_for_tf(s: &OpusPsyContext, index: i32, steps_per_frame: i32, f: &mut CeltFrame) {
    let mut config = [[0i32; CELT_MAX_BANDS]; 2];
    let mut score = [0.0f32; 2];

    for cway in 0..2 {
        let mut mag = [0i32; 2];
        let base = if f.transient { 120 } else { 960 };

        for i in 0..2 {
            let c = i32::from(ff_celt_tf_select[f.size as usize][usize::from(f.transient)][cway][i]);
            mag[i] = if c < 0 { base >> ff_abs(c) } else { base << ff_abs(c) };
        }

        for i in 0..CELT_MAX_BANDS {
            let mut iscore0 = 0.0f32;
            let mut iscore1 = 0.0f32;
            for j in 0..steps_per_frame as usize {
                for k in 0..s.channels as usize {
                    let st = &s.steps[(index + j as i32) as usize];
                    iscore0 += st.tone[k][i] * st.change_amp[k][i] / mag[0] as f32;
                    iscore1 += st.tone[k][i] * st.change_amp[k][i] / mag[1] as f32;
                }
            }
            config[cway][i] = i32::from(ff_absf(iscore0 - 1.0) < ff_absf(iscore1 - 1.0));
            score[cway] += if config[cway][i] != 0 { iscore1 } else { iscore0 };
        }
    }

    f.tf_select = i32::from(score[0] < score[1]);
    f.tf_change.copy_from_slice(&config[f.tf_select as usize]);
}

/// `ff_opus_psy_celt_frame_process()`: returns 1 when the transient flag
/// changed and the frame must be re-encoded.
pub fn ff_opus_psy_celt_frame_process(
    s: &mut OpusPsyContext,
    f: &mut CeltFrame,
    pvq: &mut CeltPVQ,
    index: i32,
) -> i32 {
    let start_transient_flag = f.transient;
    let steps_per_frame = opus_block_size(s.p.framesize) / s.frame_size;

    if f.silence {
        return 0;
    }

    celt_gauge_psy_weight(s, index * steps_per_frame, steps_per_frame, f);
    celt_search_for_intensity(s, f, pvq);
    celt_search_for_dual_stereo(s, f, pvq);
    celt_search_for_tf(s, index * steps_per_frame, steps_per_frame, f);

    if f.transient != start_transient_flag {
        f.blocks = if f.transient {
            opus_block_size(s.p.framesize) / CELT_OVERLAP as i32
        } else {
            1
        };
        return 1;
    }

    0
}

/// `ff_opus_psy_postencode_update()`.
pub fn ff_opus_psy_postencode_update(s: &mut OpusPsyContext, f: &[CeltFrame]) {
    let frame_size = opus_block_size(s.p.framesize);
    let steps_out = s.p.frames * (frame_size / s.frame_size);

    for i in 0..steps_out as usize {
        s.steps[i] = OpusPsyStep::default();
    }

    s.steps.rotate_left(steps_out as usize);

    for i in steps_out..s.buffered_steps {
        s.steps[i as usize].index -= steps_out;
    }

    let ideal_fbits = (s.bit_rate / i64::from(s.sample_rate / frame_size)) as f32;

    for i in 0..s.p.frames as usize {
        s.avg_is_band += f[i].intensity_stereo as f32;
        if !f[i].silence && f[i].framebits > 0 {
            s.lambda *= ideal_fbits / f[i].framebits as f32;
        }
    }

    s.avg_is_band /= (s.p.frames + 1) as f32;

    s.steps_to_process = 0;
    // At EOF, one more frame than there are psy steps is encoded to flush
    // the last frame's MDCT overlap
    s.buffered_steps = ff_max(s.buffered_steps - steps_out, 0);
    s.total_packets_out += i64::from(s.p.frames);
    s.inflection_points_count = 0;
}

/// `ff_opus_psy_init()`.
pub fn ff_opus_psy_init(
    s: &mut OpusPsyContext,
    sample_rate: i32,
    frame_size: i32,
    channels: i32,
    bit_rate: i64,
    flags: i64,
    options: &OpusEncOptions,
) -> i32 {
    s.lambda = 1.0f32;
    s.options = *options;
    s.sample_rate = sample_rate;
    s.frame_size = frame_size;
    s.channels = channels;
    s.bit_rate = bit_rate;
    s.flags = flags;
    s.max_steps = (options.max_delay_ms * sample_rate as f32
        / (1000.0f32 * frame_size as f32))
        .ceil() as usize;

    s.bsize_analysis = CELT_BLOCK_960;
    s.avg_is_band = CELT_MAX_BANDS as f32 - 1.0;
    s.inflection_points_count = 0;

    s.inflection_points = vec![0; s.max_steps];

    s.dsp = avpriv_float_dsp_alloc((flags & AV_CODEC_FLAG_BITEXACT) as i32);

    for ch in 0..channels as usize {
        for i in 0..CELT_MAX_BANDS {
            bessel_init(&mut s.bfilter_hi[ch][i], 1.0f32, 19.0f32, 100.0f32, 1);
            bessel_init(&mut s.bfilter_lo[ch][i], 1.0f32, 20.0f32, 100.0f32, 0);
        }
    }

    s.steps = vec![OpusPsyStep::default(); s.max_steps];

    for i in 0..CELT_BLOCK_NB as usize {
        let len = opus_block_size(i as i32);
        let scale = 68u32 << (CELT_BLOCK_NB - 1 - i as i32);
        let mut window = vec![0.0f32; 2 * len as usize];
        generate_window_func_sine(&mut window);
        s.window[i] = window;
        match av_tx_init::<f32>(
            TxKind::Mdct,
            false,
            15 << (i as i32 + 3),
            Some(scale as f64),
            0,
        ) {
            Ok(h) => s.mdct[i] = Some(h),
            Err(ret) => return ret,
        }
    }

    0
}

/// `ff_opus_psy_signal_eof()`.
pub fn ff_opus_psy_signal_eof(s: &mut OpusPsyContext) {
    s.eof = true;
}

/// `ff_opus_psy_end()`.
pub fn ff_opus_psy_end(_s: &mut OpusPsyContext) -> i32 {
    // C logs "Average Intensity Stereo band" and "Dual Stereo used"; the
    // Rust port has no log context.
    0
}
// ---------------------------------------------------------------------------
// enc.h structs
// ---------------------------------------------------------------------------

/// `OpusEncContext` (enc.c).
///
/// The C `AVCodecContext *avctx` accesses are modelled by the scalar fields
/// at the top (`sample_rate`, `frame_size`, `channels`, `bit_rate`, `flags`,
/// `initial_padding`, `sample_fmt`, `frame_num`, `time_base`, `extradata`,
/// `ch_layout`); the C pointer dereferences become field reads.
pub struct OpusEncContext {
    /// `avctx->sample_rate`.
    pub sample_rate: i32,
    /// `avctx->frame_size`.
    pub frame_size: i32,
    /// `avctx->ch_layout.nb_channels`.
    pub channels: i32,
    /// `avctx->bit_rate`.
    pub bit_rate: i64,
    /// `avctx->flags`.
    pub flags: i64,
    /// `avctx->initial_padding`.
    pub initial_padding: i32,
    /// `avctx->sample_fmt`.
    pub sample_fmt: i32,
    /// `avctx->frame_num`.
    pub frame_num: i64,
    /// `avctx->time_base`.
    pub time_base: AVRational,
    /// `avctx->extradata` (19 bytes).
    pub extradata: Vec<u8>,
    /// `avctx->ch_layout`.
    pub ch_layout: AVChannelLayout,
    /// `options`.
    pub options: OpusEncOptions,
    /// `psyctx`.
    pub psyctx: OpusPsyContext,
    /// `afq`.
    pub afq: AudioFrameQueue,
    /// `dsp`.
    pub dsp: AVFloatDSPContext,
    /// `tx[CELT_BLOCK_NB]`.
    pub tx: [Option<TxHandle<f32>>; CELT_BLOCK_NB as usize],
    /// `pvq`.
    pub pvq: CeltPVQ,
    /// `bufqueue`.
    pub bufqueue: FFBufQueue,
    /// `enc_id[64]`.
    pub enc_id: [u8; 64],
    /// `enc_id_bits`.
    pub enc_id_bits: i32,
    /// `packet`.
    pub packet: OpusPacketInfo,
    /// `last_quantized_energy[OPUS_MAX_CHANNELS][CELT_MAX_BANDS]`.
    pub last_quantized_energy: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    /// `scratch[2048]`.
    pub scratch: [f32; 2048],
    /// `frame[max_frames]`.
    pub frame: Vec<CeltFrame>,
    /// `rc[max_frames]`.
    pub rc: Vec<OpusRangeCoder>,
}

impl Default for OpusEncContext {
    fn default() -> Self {
        Self {
            sample_rate: 0,
            frame_size: 0,
            channels: 0,
            bit_rate: 0,
            flags: 0,
            initial_padding: 0,
            sample_fmt: 0,
            frame_num: 0,
            time_base: AVRational::new(0, 1),
            extradata: Vec::new(),
            ch_layout: AVChannelLayout::default(),
            options: OpusEncOptions::default(),
            psyctx: OpusPsyContext::default(),
            afq: AudioFrameQueue::default(),
            dsp: avpriv_float_dsp_alloc(0),
            tx: std::array::from_fn(|_| None),
            pvq: CeltPVQ::default(),
            bufqueue: FFBufQueue::default(),
            enc_id: [0; 64],
            enc_id_bits: 0,
            packet: OpusPacketInfo::default(),
            last_quantized_energy: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            scratch: [0.0; 2048],
            frame: Vec::new(),
            rc: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// enc.c
// ---------------------------------------------------------------------------

/// `opus_write_extradata()`: writes the 19-byte OpusHead.
fn opus_write_extradata(s: &mut OpusEncContext) {
    let mut bs = Vec::with_capacity(19);
    bs.extend_from_slice(b"OpusHead");
    bs.push(0x1);
    bs.push(s.channels as u8);
    bs.extend_from_slice(&(s.initial_padding as u16).to_le_bytes());
    bs.extend_from_slice(&s.sample_rate.to_le_bytes());
    bs.extend_from_slice(&0u16.to_le_bytes());
    bs.push(0x0); /* Default layout */
    s.extradata = bs;
}

/// `opus_gen_toc()`: returns 1 when the configuration is invalid.
fn opus_gen_toc(s: &OpusEncContext, toc: &mut [u8], size: &mut i32, fsize_needed: &mut i32) -> i32 {
    let mut tmp = 0i32;
    let mut extended_toc = 0i32;
    /// `toc_cfg[][OPUS_MODE_NB][OPUS_BANDWITH_NB]`.
    const TOC_CFG: [[[i32; OPUS_BANDWITH_NB as usize]; OPUS_MODE_NB as usize]; 6] = [
        // Silk                    Hybrid                  Celt
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [17, 0, 21, 25, 29],
        ], // 2.5 ms
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [18, 0, 22, 26, 30],
        ], //   5 ms
        [
            [1, 5, 9, 0, 0],
            [0, 0, 0, 13, 15],
            [19, 0, 23, 27, 31],
        ], //  10 ms
        [
            [2, 6, 10, 0, 0],
            [0, 0, 0, 14, 16],
            [20, 0, 24, 28, 32],
        ], //  20 ms
        [
            [3, 7, 11, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], //  40 ms
        [
            [4, 8, 12, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], //  60 ms
    ];
    let cfg = TOC_CFG[s.packet.framesize as usize][s.packet.mode as usize]
        [s.packet.bandwidth as usize];
    *fsize_needed = 0;
    if cfg == 0 {
        return 1;
    }
    if s.packet.frames == 2 {
        // 2 packets
        if s.frame[0].framebits == s.frame[1].framebits {
            // same size
            tmp = 0x1;
        } else {
            // different size
            tmp = 0x2;
            *fsize_needed = 1; /* put frame sizes in the packet */
        }
    } else if s.packet.frames > 2 {
        tmp = 0x3;
        extended_toc = 1;
    }
    tmp |= i32::from(s.channels > 1) << 2; /* Stereo or mono */
    tmp |= (cfg - 1) << 3; /* codec configuration */
    toc[0] = tmp as u8;
    let mut off = 1usize;
    if extended_toc != 0 {
        for i in 0..(s.packet.frames - 1) as usize {
            *fsize_needed |=
                i32::from(s.frame[i].framebits != s.frame[i + 1].framebits);
        }
        tmp = (*fsize_needed) << 7; /* vbr flag */
        tmp |= 0 << 6; /* padding flag */
        tmp |= s.packet.frames;
        toc[1] = tmp as u8;
        off = 2;
    }
    *size = off as i32;
    0
}

/// `celt_frame_setup_input()`: pull frames from the queue into the block.
fn celt_frame_setup_input(s: &mut OpusEncContext, f: &mut CeltFrame) {
    let subframesize = s.frame_size;
    let subframes = opus_block_size(s.packet.framesize) / subframesize;

    let cur = s.bufqueue.get().unwrap();
    let start = subframesize - CELT_OVERLAP as i32;
    // The MDCT overlap is the trailing CELT_OVERLAP samples of the previous
    // packet's last frame, as they were when that frame was encoded. Because
    // the encoder advertises AV_CODEC_CAP_SMALL_LAST_FRAME, that frame may
    // have been shorter than frame_size, in which case it was zero padded, so
    // the overlap has to be zero padded the same way.
    let n = (cur.nb_samples - start).clamp(0, CELT_OVERLAP as i32) as usize;
    for ch in 0..f.channels as usize {
        let b = &mut f.block[ch];
        if n > 0 {
            let bytes = cur.plane(ch);
            let vals: Vec<f32> = (0..n)
                .map(|i| {
                    let o = (start as usize + i) * 4;
                    f32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                })
                .collect();
            b.overlap[..n].copy_from_slice(&vals);
        }
        b.overlap[n..CELT_OVERLAP].fill(0.0);
    }
    // cur dropped (av_frame_free)

    for sf in 0..subframes {
        if sf != subframes - 1 {
            let cur = s.bufqueue.get().unwrap();
            copy_subframe(&cur, f, sf, subframesize);
            // last frame isn't popped off and freed yet - we need it for
            // overlap
        } else {
            let cur = s.bufqueue.peek(0).unwrap();
            copy_subframe(cur, f, sf, subframesize);
        }
    }
}

/// Copy one subframe's samples into `f.block[ch].samples[sf * subframesize]`.
fn copy_subframe(cur: &AVFrame, f: &mut CeltFrame, sf: i32, subframesize: i32) {
    for ch in 0..f.channels as usize {
        let b = &mut f.block[ch];
        let n = cur.nb_samples.min(subframesize) as usize;
        let dst_off = sf as usize * subframesize as usize;
        let bytes = cur.plane(ch);
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let o = i * 4;
                f32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
            })
            .collect();
        b.samples[dst_off..dst_off + n].copy_from_slice(&vals);
        b.samples[dst_off + n..dst_off + subframesize as usize].fill(0.0);
    }
}

/// `celt_apply_preemph_filter()`.
fn celt_apply_preemph_filter(s: &OpusEncContext, f: &mut CeltFrame) {
    let frame_len = opus_block_size(s.packet.framesize);
    let c = ff_opus_deemph_weights[0];

    for ch in 0..f.channels as usize {
        let b = &mut f.block[ch];
        let mut m = b.emph_coeff;

        // Filter the overlap (the trailing CELT_OVERLAP samples of the
        // previous frame)
        for i in 0..CELT_OVERLAP {
            let sample = b.overlap[i];
            b.overlap[i] = sample - m;
            m = sample * c;
        }

        // Filter the samples. The trailing CELT_OVERLAP samples are filtered
        // again as the next frame's overlap, so the filter state saved for
        // the next frame is the one from right before them.
        for i in 0..frame_len as usize {
            let sample = b.samples[i];
            if i == frame_len as usize - CELT_OVERLAP {
                b.emph_coeff = m;
            }
            b.samples[i] = sample - m;
            m = sample * c;
        }
    }
}

/// Read 128 floats at `off` from `samples`, zero-padding past the end.
///
/// The C encoder reads 128 samples at `b->samples + off` for `off =
/// blk_len - CELT_OVERLAP` (and transient `CELT_OVERLAP * t`); for the
/// largest block that is 8 floats past the 960-sample array.  Only the
/// first `CELT_OVERLAP` products are consumed, so the tail is discarded.
fn windowed_tail(samples: &[f32], off: usize) -> [f32; 128] {
    let mut buf = [0.0f32; 128];
    let n = 128usize.min(samples.len().saturating_sub(off));
    buf[..n].copy_from_slice(&samples[off..off + n]);
    buf
}

/// `celt_frame_mdct()`: window + MDCT + band energy normalization.
fn celt_frame_mdct(s: &mut OpusEncContext, f: &mut CeltFrame) {
    let win_off = 0usize;
    let temp_off = 1920usize;

    if f.transient {
        for ch in 0..f.channels as usize {
            let b = &mut f.block[ch];
            let mut src1: Option<usize> = None; // b->overlap
            for t in 0..f.blocks as usize {
                let src2 = CELT_OVERLAP * t;
                // s->dsp->vector_fmul(win, src1, ff_celt_window, 128);
                let src = match src1 {
                    None => b.overlap[..128].to_vec(),
                    Some(o) => b.samples[o..o + 128].to_vec(),
                };
                (s.dsp.vector_fmul)(
                    &mut s.scratch[win_off..win_off + 128],
                    &src,
                    &ff_celt_window()[..128],
                    128,
                );
                // s->dsp->vector_fmul_reverse(&win[CELT_OVERLAP], src2,
                //                            ff_celt_window_padded, 128);
                // C reads 128 floats at b->samples + CELT_OVERLAP*t; for the
                // last transient block that is 8 floats past the array, but
                // the tail products are discarded (only CELT_OVERLAP are
                // copied), so zero-padding is bit-exact.
                let tail = windowed_tail(&b.samples, src2);
                (s.dsp.vector_fmul_reverse)(
                    &mut s.scratch[win_off + CELT_OVERLAP..win_off + CELT_OVERLAP + 128],
                    &tail,
                    &ff_celt_window_padded[..128],
                    128,
                );
                src1 = Some(src2);
                let handle = s.tx[0].as_mut().unwrap();
                let stride = (f.blocks * 4) as isize;
                handle.run(&mut b.coeffs[t..], &s.scratch[win_off..win_off + 240], stride);
            }
        }
    } else {
        let blk_len = opus_block_size(f.size);
        let wlen = opus_block_size(f.size + 1);
        let rwin = blk_len - CELT_OVERLAP as i32;
        let lap_dst = (wlen - blk_len - CELT_OVERLAP as i32) >> 1;
        s.scratch[..wlen as usize].fill(0.0);
        for ch in 0..f.channels as usize {
            let b = &mut f.block[ch];

            // Overlap
            (s.dsp.vector_fmul)(
                &mut s.scratch[temp_off..temp_off + 128],
                &b.overlap[..128],
                &ff_celt_window()[..128],
                128,
            );
            s.scratch
                .copy_within(temp_off..temp_off + CELT_OVERLAP, lap_dst as usize);

            // Samples, flat top window
            s.scratch
                [lap_dst as usize + CELT_OVERLAP..lap_dst as usize + CELT_OVERLAP + rwin as usize]
                .copy_from_slice(&b.samples[..rwin as usize]);

            // Samples, windowed
            // C reads 128 floats at b->samples + rwin (rwin = blk_len - 120);
            // for blk_len = 960 that is 8 floats past the 960-sample array.
            // The last 8 products are discarded (only CELT_OVERLAP are
            // copied), so zero-padding the tail is bit-exact.
            let tail = windowed_tail(&b.samples, rwin as usize);
            (s.dsp.vector_fmul_reverse)(
                &mut s.scratch[temp_off..temp_off + 128],
                &tail,
                &ff_celt_window_padded[..128],
                128,
            );
            s.scratch.copy_within(
                temp_off..temp_off + CELT_OVERLAP,
                lap_dst as usize + blk_len as usize,
            );

            let handle = s.tx[f.size as usize].as_mut().unwrap();
            handle.run(
                &mut b.coeffs,
                &s.scratch[win_off..win_off + wlen as usize],
                4,
            );
        }
    }

    for ch in 0..f.channels as usize {
        let block = &mut f.block[ch];
        for i in 0..CELT_MAX_BANDS {
            let mut ener = 0.0f32;
            let band_offset = (usize::from(ff_celt_freq_bands[i])) << f.size;
            let band_size = (usize::from(ff_celt_freq_range[i])) << f.size;
            for j in 0..band_size {
                let c = block.coeffs[band_offset + j];
                ener += c * c;
            }

            block.lin_energy[i] = ener.sqrt() + f32::EPSILON;
            let ener = 1.0f32 / block.lin_energy[i];

            for j in 0..band_size {
                block.coeffs[band_offset + j] *= ener;
            }

            block.energy[i] = block.lin_energy[i].log2() - ff_celt_mean_energy[i];

            // CELT_ENERGY_SILENCE is what the decoder uses and its not
            // -infinity
            block.energy[i] = block.energy[i].max(CELT_ENERGY_SILENCE);
        }
    }
}

/// `celt_enc_tf()`.
fn celt_enc_tf(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    let mut tf_select = 0i32;
    let mut diff = 0i32;
    let mut tf_changed = 0i32;
    let mut bits = if f.transient { 2 } else { 4 };

    let tf_select_needed =
        i32::from(f.size != 0 && (opus_rc_tell(rc) + bits as u32 + 1) <= f.framebits as u32);

    for i in f.start_band..f.end_band {
        if (opus_rc_tell(rc) + bits as u32 + tf_select_needed as u32) <= f.framebits as u32 {
            let tbit = i32::from((diff ^ 1) == f.tf_change[i as usize]);
            ff_opus_rc_enc_log(rc, tbit, bits as u32);
            diff ^= tbit;
            tf_changed |= diff;
        }
        bits = if f.transient { 4 } else { 5 };
    }

    if tf_select_needed != 0
        && i32::from(ff_celt_tf_select[f.size as usize][usize::from(f.transient)][0]
            [tf_changed as usize])
            != i32::from(ff_celt_tf_select[f.size as usize][usize::from(f.transient)][1]
                [tf_changed as usize])
    {
        ff_opus_rc_enc_log(rc, f.tf_select, 1);
        tf_select = f.tf_select;
    }

    for i in f.start_band..f.end_band {
        f.tf_change[i as usize] = i32::from(
            ff_celt_tf_select[f.size as usize][usize::from(f.transient)][tf_select as usize]
                [f.tf_change[i as usize] as usize],
        );
    }
}

/// `celt_enc_quant_pfilter()`.
fn celt_enc_quant_pfilter(rc: &mut OpusRangeCoder, f: &mut CeltFrame) {
    let mut gain = f.pf_gain;
    let mut octave = f.pf_octave;
    let period = f.pf_period;
    let mut tapset = f.pf_tapset;

    ff_opus_rc_enc_log(rc, f.pfilter, 1);
    if f.pfilter == 0 {
        return;
    }

    // Octave
    let mut txval = ff_min(octave, 6);
    ff_opus_rc_enc_uint(rc, txval as u32, 6);
    octave = txval;
    // Period
    txval = av_clip(
        period - (16 << octave) + 1,
        0,
        (1 << (4 + octave)) - 1,
    );
    ff_opus_rc_put_raw(rc, period as u32, (4 + octave) as u32);
    let period = txval + (16 << octave) - 1;
    // Gain
    txval = ff_min(((gain / 0.09375f32) as i32) - 1, 7);
    ff_opus_rc_put_raw(rc, txval as u32, 3);
    gain = 0.09375f32 * (txval + 1) as f32;
    // Tapset
    if (opus_rc_tell(rc) + 2) <= f.framebits as u32 {
        ff_opus_rc_enc_cdf(rc, tapset, &ff_celt_model_tapset);
    } else {
        tapset = 0;
    }
    // Finally create the coeffs
    for i in 0..2 {
        let block = &mut f.block[i];
        block.pf_period_new = ff_max(period, CELT_POSTFILTER_MINPERIOD);
        block.pf_gains_new[0] = gain * ff_celt_postfilter_taps[tapset as usize][0];
        block.pf_gains_new[1] = gain * ff_celt_postfilter_taps[tapset as usize][1];
        block.pf_gains_new[2] = gain * ff_celt_postfilter_taps[tapset as usize][2];
    }
}

/// `exp_quant_coarse()`.
fn exp_quant_coarse(
    rc: &mut OpusRangeCoder,
    f: &mut CeltFrame,
    last_energy: &mut [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    mut intra: bool,
) {
    let alpha;
    let beta;
    let mut prev = [0.0f32; 2];
    let pmod = &ff_celt_coarse_energy_dist[f.size as usize][i32::from(intra) as usize];

    // Inter is really just differential coding
    if (opus_rc_tell(rc) + 3) <= f.framebits as u32 {
        ff_opus_rc_enc_log(rc, i32::from(intra), 3);
    } else {
        intra = false;
    }

    if intra {
        alpha = 0.0f32;
        beta = 1.0f32 - (4915.0f32 / 32768.0f32);
    } else {
        alpha = ff_celt_alpha_coef[f.size as usize];
        beta = ff_celt_beta_coef[f.size as usize];
    }

    for i in f.start_band..f.end_band {
        for ch in 0..f.channels as usize {
            let block = &mut f.block[ch];
            let left = f.framebits - opus_rc_tell(rc) as i32;
            let last = last_energy[ch][i as usize].max(-9.0f32);
            let diff = block.energy[i as usize] - prev[ch] - last * alpha;
            let mut q_en = lrintf(diff);
            if left >= 15 {
                ff_opus_rc_enc_laplace(
                    rc,
                    &mut q_en,
                    u32::from(pmod[(i as usize) << 1]) << 7,
                    (u32::from(pmod[((i as usize) << 1) + 1]) << 6) as i32,
                );
            } else if left >= 2 {
                q_en = av_clip(q_en, -1, 1);
                ff_opus_rc_enc_cdf(
                    rc,
                    2 * q_en + 3 * i32::from(q_en < 0),
                    &ff_celt_model_tapset,
                );
            } else if left >= 1 {
                q_en = av_clip(q_en, -1, 0);
                ff_opus_rc_enc_log(rc, q_en & 1, 1);
            } else {
                q_en = -1;
            }

            block.error_energy[i as usize] = q_en as f32 - diff;
            prev[ch] += beta * q_en as f32;
        }
    }
}

/// `celt_quant_coarse()`.
fn celt_quant_coarse(
    f: &mut CeltFrame,
    rc: &mut OpusRangeCoder,
    last_energy: &mut [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
) {
    let rollback_bits = opus_rc_tell_frac(rc);
    let rollback_ctx = rc.clone();

    exp_quant_coarse(rc, f, last_energy, true);
    let intra = opus_rc_tell_frac(rc) - rollback_bits;

    *rc = rollback_ctx.clone();

    exp_quant_coarse(rc, f, last_energy, false);
    let inter = opus_rc_tell_frac(rc) - rollback_bits;

    if inter > intra {
        // Unlikely
        *rc = rollback_ctx;
        exp_quant_coarse(rc, f, last_energy, true);
    }
}

/// `celt_quant_fine()`.
fn celt_quant_fine(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        if f.fine_bits[iu] == 0 {
            continue;
        }
        for ch in 0..f.channels as usize {
            let block = &mut f.block[ch];
            let lim = 1 << f.fine_bits[iu];
            let diff = 0.5f32 - block.error_energy[iu];
            let quant = av_clip(
                ((diff * lim as f32) as f64).floor() as i32,
                0,
                lim - 1,
            );
            ff_opus_rc_put_raw(rc, quant as u32, f.fine_bits[iu] as u32);
            let offset =
                0.5f32 - ((quant as f32 + 0.5f32) * (1 << (14 - f.fine_bits[iu])) as f32 / 16384.0f32);
            block.error_energy[iu] -= offset;
        }
    }
}

/// `celt_quant_final()`.
fn celt_quant_final(_s: &OpusEncContext, rc: &mut OpusRangeCoder, f: &mut CeltFrame) {
    for priority in 0..2 {
        let mut i = f.start_band;
        while i < f.end_band
            && (f.framebits as u32).wrapping_sub(opus_rc_tell(rc)) >= f.channels as u32
        {
            let iu = i as usize;
            if f.fine_priority[iu] != priority || f.fine_bits[iu] >= CELT_MAX_FINE_BITS {
                i += 1;
                continue;
            }
            for ch in 0..f.channels as usize {
                let block = &mut f.block[ch];
                let err = block.error_energy[iu];
                let offset =
                    0.5f32 * (1 << (14 - f.fine_bits[iu] - 1)) as f32 / 16384.0f32;
                let sign = i32::from(ff_absf(err + offset) < ff_absf(err - offset));
                ff_opus_rc_put_raw(rc, sign as u32, 1);
                block.error_energy[iu] -= offset * (1 - 2 * sign) as f32;
            }
            i += 1;
        }
    }
}

/// `celt_encode_frame()`.
fn celt_encode_frame(s: &mut OpusEncContext, rc: &mut OpusRangeCoder, f: &mut CeltFrame, index: i32) {
    ff_opus_rc_enc_init(rc);

    ff_opus_psy_celt_frame_init(&s.psyctx, f, index);

    celt_frame_setup_input(s, f);

    if f.silence {
        if f.framebits >= 16 {
            ff_opus_rc_enc_log(rc, 1, 15); /* Silence (if using explicit signalling) */
        }
        for ch in 0..s.channels as usize {
            // The decoder sets all band energies to CELT_ENERGY_SILENCE on
            // a silence frame, and predicts the next frame's from them.
            s.last_quantized_energy[ch] = [CELT_ENERGY_SILENCE; CELT_MAX_BANDS];
            // The frame is all zeros, so this is the pre emphasis filter
            // state at the point the next frame's overlap starts
            f.block[ch].emph_coeff = 0.0f32;
        }
        return;
    }

    // Filters
    celt_apply_preemph_filter(s, f);
    if f.pfilter != 0 {
        ff_opus_rc_enc_log(rc, 0, 15);
        celt_enc_quant_pfilter(rc, f);
    }

    // Transform
    celt_frame_mdct(s, f);

    // Need to handle transient/non-transient switches at any point during
    // analysis
    while ff_opus_psy_celt_frame_process(&mut s.psyctx, f, &mut s.pvq, index) != 0 {
        celt_frame_mdct(s, f);
    }

    ff_opus_rc_enc_init(rc);

    // Silence
    ff_opus_rc_enc_log(rc, 0, 15);

    // Pitch filter
    if f.start_band == 0 && (opus_rc_tell(rc) + 16) <= f.framebits as u32 {
        celt_enc_quant_pfilter(rc, f);
    }

    // Transient flag
    if f.size != 0 && (opus_rc_tell(rc) + 3) <= f.framebits as u32 {
        ff_opus_rc_enc_log(rc, i32::from(f.transient), 3);
    }

    // Main encoding
    celt_quant_coarse(f, rc, &mut s.last_quantized_energy);
    celt_enc_tf(f, rc);
    ff_celt_bitalloc(f, rc);
    celt_quant_fine(f, rc);
    ff_celt_quant_bands(f, rc, &mut s.pvq);

    // Anticollapse bit
    if f.anticollapse_needed != 0 {
        ff_opus_rc_put_raw(rc, f.anticollapse as u32, 1);
    }

    // Final per-band energy adjustments from leftover bits
    celt_quant_final(s, rc, f);

    for ch in 0..f.channels as usize {
        let block = &f.block[ch];
        for i in 0..CELT_MAX_BANDS {
            s.last_quantized_energy[ch][i] = block.energy[i] + block.error_energy[i];
        }
    }
}

/// `write_opuslacing()`.
fn write_opuslacing(dst: &mut [u8], v: i32) -> i32 {
    dst[0] = ff_min(v - ff_align(v - 255, 4), v) as u8;
    dst[1] = ((v - dst[0] as i32) >> 2) as u8;
    1 + i32::from(v >= 252)
}

/// `opus_packet_assembler()`: returns the final packet size.
fn opus_packet_assembler(s: &mut OpusEncContext, data: &mut [u8]) -> usize {
    let mut offset = 0i32;
    let mut fsize_needed = 0i32;

    // Write toc
    opus_gen_toc(s, data, &mut offset, &mut fsize_needed);
    let mut offset = offset as usize;

    // Frame sizes if needed
    if fsize_needed != 0 {
        for i in 0..(s.packet.frames - 1) as usize {
            let v = s.frame[i].framebits >> 3;
            offset += write_opuslacing(&mut data[offset..], v) as usize;
        }
    }

    // Packets
    for i in 0..s.packet.frames as usize {
        let n = s.frame[i].framebits >> 3;
        let rc = &mut s.rc[i];
        ff_opus_rc_enc_end(rc, &mut data[offset..], n);
        offset += n as usize;
    }

    offset
}

/// `spawn_empty_frame()`: used as overlap for the first frame and padding
/// for the last encoded packet.
fn spawn_empty_frame(s: &OpusEncContext) -> Option<AVFrame> {
    let mut f = av_frame_alloc();
    f.format = s.sample_fmt;
    f.nb_samples = s.frame_size;
    f.ch_layout = s.ch_layout.clone();
    let bps = av_get_bytes_per_sample(f.format) as usize;
    for i in 0..s.channels as usize {
        let by = vec![0u8; bps * s.frame_size as usize];
        f.buf[i] = Some(AVBuffer::from_bytes(&by));
    }
    Some(f)
}

/// `opus_encode_frame()`: returns `Ok(None)` when no packet is ready.
fn opus_encode_frame(
    s: &mut OpusEncContext,
    frame: Option<&AVFrame>,
) -> Result<Option<AVPacket>, i32> {
    if let Some(frame) = frame {
        // Add new frame to queue
        let ret = ff_af_queue_add(&mut s.afq, frame);
        if ret < 0 {
            return Err(ret);
        }
        let clone = av_frame_clone(frame).ok_or(AVERROR_ENOMEM)?;
        s.bufqueue.add(clone);
    } else {
        ff_opus_psy_signal_eof(&mut s.psyctx);
        if s.afq.remaining_samples == 0 || s.frame_num == 0 {
            return Ok(None); /* We've been flushed and there's nothing left to encode */
        }
    }

    // Run the psychoacoustic system
    if ff_opus_psy_process(&mut s.psyctx, &s.bufqueue, &mut s.packet) != 0 {
        return Ok(None);
    }

    let frame_size = opus_block_size(s.packet.framesize);

    if frame.is_none() {
        // This can go negative, that's not a problem, we only pad if positive
        let pad_empty =
            s.packet.frames * (frame_size / s.frame_size) - s.bufqueue.available as i32 + 1;
        // Pad with empty 2.5 ms frames to whatever framesize was decided,
        // this should only happen at the very last flush frame. The frames
        // allocated here will be freed (because they have no other references)
        // after they get used by celt_frame_setup_input()
        for _ in 0..pad_empty {
            let empty = spawn_empty_frame(s).ok_or(AVERROR_ENOMEM)?;
            s.bufqueue.add(empty);
        }
    }

    let mut alloc_size = 0i32;
    for i in 0..s.packet.frames as usize {
        let mut f = std::mem::replace(&mut s.frame[i], CeltFrame::default());
        let mut rc = std::mem::replace(&mut s.rc[i], OpusRangeCoder::default());
        celt_encode_frame(s, &mut rc, &mut f, i as i32);
        s.frame[i] = f;
        s.rc[i] = rc;
        alloc_size += s.frame[i].framebits >> 3;
    }

    // Worst case toc + the frame lengths if needed
    alloc_size += 2 + s.packet.frames * 2;

    let mut data = vec![0u8; alloc_size as usize];

    // Assemble packet
    let offset = opus_packet_assembler(s, &mut data);
    data.truncate(offset);

    // Update the psychoacoustic system
    ff_opus_psy_postencode_update(&mut s.psyctx, &s.frame);

    let mut pkt = AVPacket::new(&data);
    pkt.time_base = s.time_base;

    // Remove samples from queue and skip if needed
    let ret = ff_af_queue_remove(&mut s.afq, s.packet.frames * frame_size, Some(&mut pkt));
    if ret < 0 {
        return Err(ret);
    }

    let discard_padding = i64::from(s.packet.frames * frame_size)
        - samples_from_time_base(s.sample_rate, s.time_base, pkt.duration);
    if discard_padding > 0 {
        let side = av_packet_new_side_data(
            &mut pkt,
            rustmpeg_codec_core::avcodec::AV_PKT_DATA_SKIP_SAMPLES as i32,
            10,
        )
        .ok_or(AVERROR_ENOMEM)?;
        av_wl32(&mut side[4..], discard_padding as u32);
    }

    pkt.dts = pkt.pts;

    Ok(Some(pkt))
}

/// `opus_encode_end()`.
fn opus_encode_end(s: &mut OpusEncContext) -> i32 {
    // tx / pvq / dsp / frame / rc are dropped with the context
    ff_af_queue_close(&mut s.afq);
    ff_opus_psy_end(&mut s.psyctx);
    s.bufqueue.discard_all();
    0
}

/// `opus_encode_init()`.
fn opus_encode_init(s: &mut OpusEncContext) -> i32 {
    s.channels = s.ch_layout.nb_channels;

    let max_delay_samples = (s.options.max_delay_ms * s.sample_rate as f32) / 1000.0;
    s.frame_size = opus_block_size(ff_min(
        opus_samples_to_block_size(max_delay_samples as i32),
        CELT_BLOCK_960,
    ));
    // Initial padding will change if SILK is ever supported
    s.initial_padding = 120;

    if s.bit_rate == 0 {
        let coupled = i32::from(ff_opus_default_coupled_streams[(s.channels - 1) as usize]);
        s.bit_rate = i64::from(coupled * 96000 + (s.channels - coupled * 2) * 48000);
    } else if s.bit_rate < 6000 || s.bit_rate > 255000 * s.channels as i64 {
        // av_log(avctx, AV_LOG_ERROR, "Unsupported bitrate %"PRId64" kbps, clipping to %"PRId64" kbps\n", ...);
        s.bit_rate = av_clip64(s.bit_rate, 6000, 255000 * s.channels as i64);
    }

    // Extradata
    opus_write_extradata(s);

    ff_af_queue_init(&mut s.afq, s.sample_rate, s.time_base, s.initial_padding);

    s.pvq = ff_celt_pvq_init();

    s.dsp = avpriv_float_dsp_alloc((s.flags & AV_CODEC_FLAG_BITEXACT) as i32);

    // I have no idea why a base scaling factor of 68 works, could be the
    // twiddles
    for i in 0..CELT_BLOCK_NB as usize {
        let scale = 68u32 << (CELT_BLOCK_NB - 1 - i as i32);
        match av_tx_init::<f32>(
            TxKind::Mdct,
            false,
            15 << (i as i32 + 3),
            Some(scale as f64),
            0,
        ) {
            Ok(h) => s.tx[i] = Some(h),
            Err(_) => return AVERROR_ENOMEM,
        }
    }

    // Zero out previous energy (matters for inter first frame)
    for ch in 0..s.channels as usize {
        s.last_quantized_energy[ch] = [0.0; CELT_MAX_BANDS];
    }

    // Allocate an empty frame to use as overlap for the first frame of audio
    let empty = match spawn_empty_frame(s) {
        Some(f) => f,
        None => return AVERROR_ENOMEM,
    };
    s.bufqueue.add(empty);
    if s.bufqueue.peek(0).is_none() {
        return AVERROR_ENOMEM;
    }

    let ret = ff_opus_psy_init(
        &mut s.psyctx,
        s.sample_rate,
        s.frame_size,
        s.channels,
        s.bit_rate,
        s.flags,
        &s.options,
    );
    if ret < 0 {
        return ret;
    }

    // Frame structs and range coder buffers
    let max_frames = (s.options.max_delay_ms.min(120.0f32) / 2.5f32).ceil() as usize;
    s.frame = vec![CeltFrame::default(); max_frames];
    s.rc = vec![OpusRangeCoder::default(); max_frames];

    for i in 0..max_frames {
        s.frame[i].seed = 0;
        s.frame[i].apply_phase_inv = s.options.apply_phase_inv != 0;
        s.frame[i].block[0].emph_coeff = 0.0f32;
        s.frame[i].block[1].emph_coeff = 0.0f32;
    }

    0
}

// ---------------------------------------------------------------------------
// Public encoder (rustmpeg_codec_core::traits::Encoder)
// ---------------------------------------------------------------------------

/// Opus encoder (`ff_opus_encoder`).
///
/// Implements the FFmpeg send-frame / receive-packet model: `send_frame`
/// buffers one frame and drains the psychoacoustic pipeline, `receive_packet`
/// pops completed packets.  `AV_CODEC_CAP_DELAY` semantics: the first
/// `OPUS_MAX_LOOKAHEAD / 2.5` frames are lookahead, and flushing emits the
/// remaining packets.
pub struct OpusEncoder {
    ctx: OpusEncContext,
    pending: VecDeque<AVFrame>,
    out: VecDeque<AVPacket>,
    opened: bool,
    draining: bool,
    last_audio_frame: bool,
    max_delay_ms: f32,
    apply_phase_inv: i32,
}

impl Default for OpusEncoder {
    fn default() -> Self {
        Self {
            ctx: OpusEncContext::default(),
            pending: VecDeque::new(),
            out: VecDeque::new(),
            opened: false,
            draining: false,
            last_audio_frame: false,
            max_delay_ms: OPUS_MAX_LOOKAHEAD,
            apply_phase_inv: 1,
        }
    }
}

impl OpusEncoder {
    /// `avcodec_alloc_context3` + defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Private option `opus_delay` (default `OPUS_MAX_LOOKAHEAD` = 360 ms).
    pub fn set_max_delay_ms(&mut self, v: f32) {
        self.max_delay_ms = v;
    }

    /// Private option `apply_phase_inv` (default 1).
    pub fn set_apply_phase_inv(&mut self, v: i32) {
        self.apply_phase_inv = v;
    }

    /// `avctx->frame_size` after `open`.
    #[must_use]
    pub fn frame_samples(&self) -> i32 {
        self.ctx.frame_size
    }

    /// `avctx->extradata` (the 19-byte OpusHead).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.ctx.extradata
    }

    /// Drain the pipeline.  `flush` models the NULL-frame encode callback.
    fn drain(&mut self, flush: bool) -> Result<(), i32> {
        loop {
            let frame = if flush {
                None
            } else {
                self.pending.pop_front()
            };
            if !flush && frame.is_none() {
                break;
            }
            let pkt = opus_encode_frame(&mut self.ctx, frame.as_ref())?;
            match pkt {
                Some(p) => self.out.push_back(p),
                None => {
                    if flush {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for OpusEncoder {
    fn drop(&mut self) {
        // opus_encode_end(): release the queue / psy state.  The tx handles,
        // PVQ, DSP and frame/rc buffers are dropped with the context.
        let _ = opus_encode_end(&mut self.ctx);
    }
}

impl Encoder for OpusEncoder {
    fn open(&mut self, par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
        use rustmpeg_util::frame::AV_CHANNEL_ORDER_NATIVE;
        use rustmpeg_util::framepool::AVMEDIA_TYPE_AUDIO;

        if par.codec_type != AVMEDIA_TYPE_AUDIO {
            return Err(AVERROR_EINVAL);
        }
        if par.codec_id != AV_CODEC_ID_OPUS {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_SAMPLERATES(48000)
        if par.sample_rate != 48000 {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_SAMPLEFMTS(AV_SAMPLE_FMT_FLTP)
        if par.format != AV_SAMPLE_FMT_FLTP {
            return Err(AVERROR_EINVAL);
        }
        // CODEC_CH_LAYOUTS(AV_CHANNEL_LAYOUT_MONO, AV_CHANNEL_LAYOUT_STEREO)
        let nb_channels = par.ch_layout.nb_channels;
        if nb_channels != 1 && nb_channels != 2 {
            return Err(AVERROR_EINVAL);
        }

        self.ctx = OpusEncContext {
            sample_rate: par.sample_rate,
            frame_size: 0,
            channels: nb_channels,
            bit_rate: par.bit_rate,
            flags: 0,
            initial_padding: 0,
            sample_fmt: par.format,
            frame_num: 0,
            // ff_encode_preinit requires a valid time base; the FFmpeg CLI
            // uses {1, sample_rate} for audio encoders.
            time_base: AVRational::new(1, par.sample_rate),
            extradata: Vec::new(),
            ch_layout: AVChannelLayout {
                order: AV_CHANNEL_ORDER_NATIVE,
                nb_channels,
                mask: par.ch_layout.mask,
                map: Vec::new(),
            },
            options: OpusEncOptions {
                max_delay_ms: self.max_delay_ms,
                apply_phase_inv: self.apply_phase_inv,
            },
            psyctx: OpusPsyContext::default(),
            afq: AudioFrameQueue::default(),
            dsp: avpriv_float_dsp_alloc(0),
            tx: std::array::from_fn(|_| None),
            pvq: CeltPVQ::default(),
            bufqueue: FFBufQueue::default(),
            enc_id: [0; 64],
            enc_id_bits: 0,
            packet: OpusPacketInfo::default(),
            last_quantized_energy: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            scratch: [0.0; 2048],
            frame: Vec::new(),
            rc: Vec::new(),
        };

        let ret = opus_encode_init(&mut self.ctx);
        if ret < 0 {
            return Err(ret);
        }

        self.opened = true;
        self.draining = false;
        self.last_audio_frame = false;
        self.pending.clear();
        self.out.clear();
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_EINVAL);
        }
        if self.draining {
            return Err(AVERROR_EOF);
        }
        match frame {
            Some(f) => {
                // encode_send_frame_internal(): audio frame size checks
                if self.ctx.frame_size != 0 {
                    // if we already got an undersized frame, that must have
                    // been the last
                    if self.last_audio_frame {
                        return Err(AVERROR_EINVAL);
                    }
                    if f.nb_samples > self.ctx.frame_size {
                        return Err(AVERROR_EINVAL);
                    }
                    if f.nb_samples < self.ctx.frame_size {
                        // AV_CODEC_CAP_SMALL_LAST_FRAME: pass the short frame
                        // through unpadded
                        self.last_audio_frame = true;
                    }
                }
                self.pending.push_back(f.clone());
                self.drain(false)?;
            }
            None => {
                self.draining = true;
                self.drain(true)?;
            }
        }
        self.ctx.frame_num += 1;
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        use rustmpeg_codec_core::traits::AVERROR_EAGAIN;

        if !self.opened {
            return Err(AVERROR_EINVAL);
        }
        if let Some(p) = self.out.pop_front() {
            return Ok(p);
        }
        if self.draining {
            return Err(AVERROR_EOF);
        }
        Err(AVERROR_EAGAIN)
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_OPUS
    }

    fn name(&self) -> &'static str {
        "opus"
    }
}
