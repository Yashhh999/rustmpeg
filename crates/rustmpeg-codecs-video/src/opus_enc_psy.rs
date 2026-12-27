//! Opus encoder psychoacoustic model - literal port of `libavcodec/opus/enc_psy.c`
//! (FFmpeg release/9.1), together with the encoder-side dependencies it pulls
//! in from the sibling C files:
//!
//! * `libavcodec/opus/enc_psy.h`  - `OpusPsyStep`, `OpusBandExcitation`,
//!   `OpusPsyContext`.
//! * `libavcodec/opus/celt.h` / `celt.c` - `CeltFrame`, `CeltBlock`,
//!   `ff_celt_bitalloc()` (encode + decode).
//! * `libavcodec/opus/pvq.h` / `pvq.c` - `CeltPVQ`, the pyramid vector
//!   quantizer (`quant_band_template`, encode + decode).
//! * `libavcodec/opus/rc.h` / `rc.c` - `OpusRangeCoder` (encode + decode).
//! * `libavcodec/opus/tab.h` / `tab.c` - the CELT/Opus tables.
//! * `libavcodec/opus/enc_utils.h` - `FFBesselFilter` (header-only).
//! * `libavfilter/window_func.h` - `generate_window_func(WFUNC_SINE)`.
//! * `libavutil/tx.h` - the forward `AV_TX_FLOAT_MDCT`, via
//!   [`rustmpeg_util::tx`] (the same port the Opus decoder uses).
//! * `libavutil/float_dsp.h` - `vector_fmul`, via [`rustmpeg_util::float_dsp`].
//!
//! Every float expression keeps the C source's evaluation order and precision;
//! every integer expression that wraps in C uses `wrapping_*` here. The
//! psychoacoustic state machine (`ff_opus_psy_*`) is a 1:1 transcription.
//!
//! Rust mapping notes:
//! * The C code passes raw `float *` into band coefficient arrays and scratch
//!   buffers and relies on aliasing (`Y = X + N`). The PVQ template keeps all
//!   of those in one flat arena and passes offsets (the same technique the
//!   Opus decoder port uses), preserving the exact read/write order.
//! * `AVCodecContext` is reduced to the five fields the psy model reads
//!   (`ch_layout.nb_channels`, `frame_size`, `sample_rate`, `bit_rate`,
//!   `flags`) in [`PsyAvContext`]; `AVFrame` is reduced to its audio-plane
//!   essence (`nb_samples` + per-channel f32 planes) in [`OpusPsyFrame`],
//!   which is all `step_collect_psy_metrics` touches.
//! * `av_tx_fn` becomes a [`rustmpeg_util::tx::TxHandle`] plus a helper that
//!   mirrors the C call `mdct_fn[i](mdct[i], dst, src, sizeof(float))`.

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
    clippy::wildcard_imports,
    non_upper_case_globals
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::float_dsp::{avpriv_float_dsp_alloc, AVFloatDSPContext};
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use rustmpeg_util::{av_log2, av_clip};

use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Constants (celt.h, opus.h, enc.h, enc_psy.h)
// ---------------------------------------------------------------------------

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
/// `CELT_ENERGY_SILENCE`.
pub const CELT_ENERGY_SILENCE: f32 = -28.0;

/// `CELT_BLOCK_NB`.
pub const CELT_BLOCK_NB: usize = 4;

/// `OPUS_MAX_FRAME_SIZE`.
pub const OPUS_MAX_FRAME_SIZE: i32 = 1275;
/// `OPUS_MAX_CHANNELS`.
pub const OPUS_MAX_CHANNELS: usize = 2;
/// `OPUS_MAX_FRAMES_PER_PACKET`.
pub const OPUS_MAX_FRAMES_PER_PACKET: i32 = 48;
/// `FF_BUFQUEUE_SIZE` (opus/enc.h).
pub const FF_BUFQUEUE_SIZE: usize = 145;
/// `OPUS_MAX_LOOKAHEAD`.
pub const OPUS_MAX_LOOKAHEAD: f32 = (FF_BUFQUEUE_SIZE as f32 - 1.0) * 2.5;

/// `OPUS_BLOCK_SIZE(x)` = `2 * 15 * (1 << (x + 2))`.
#[inline]
#[must_use]
pub const fn opus_block_size(x: i32) -> i32 {
    2 * 15 * (1 << (x + 2))
}

/// `OPUS_SAMPLES_TO_BLOCK_SIZE(x)` = `ff_log2(x / (2 * 15)) - 2`.
#[inline]
#[must_use]
pub fn opus_samples_to_block_size(x: i32) -> i32 {
    av_log2((x / (2 * 15)) as u32) as i32 - 2
}

/// `enum CeltSpread`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum CeltSpread {
    /// `CELT_SPREAD_NONE`.
    #[default]
    None = 0,
    /// `CELT_SPREAD_LIGHT`.
    Light = 1,
    /// `CELT_SPREAD_NORMAL`.
    Normal = 2,
    /// `CELT_SPREAD_AGGRESSIVE`.
    Aggressive = 3,
}

/// `enum CeltBlockSize`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum CeltBlockSize {
    /// `CELT_BLOCK_120`.
    #[default]
    Block120 = 0,
    /// `CELT_BLOCK_240`.
    Block240 = 1,
    /// `CELT_BLOCK_480`.
    Block480 = 2,
    /// `CELT_BLOCK_960`.
    Block960 = 3,
}

/// `enum OpusMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum OpusMode {
    /// `OPUS_MODE_SILK`.
    #[default]
    Silk = 0,
    /// `OPUS_MODE_HYBRID`.
    Hybrid = 1,
    /// `OPUS_MODE_CELT`.
    Celt = 2,
}

/// `enum OpusBandwidth`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
pub enum OpusBandwidth {
    /// `OPUS_BANDWIDTH_NARROWBAND`.
    #[default]
    Narrowband = 0,
    /// `OPUS_BANDWIDTH_MEDIUMBAND`.
    Mediumband = 1,
    /// `OPUS_BANDWIDTH_WIDEBAND`.
    Wideband = 2,
    /// `OPUS_BANDWIDTH_SUPERWIDEBAND`.
    Superwideband = 3,
    /// `OPUS_BANDWIDTH_FULLBAND`.
    Fullband = 4,
}

// ---------------------------------------------------------------------------
// C arithmetic helpers (keep FFMIN/FFMAX NaN semantics, unlike f32::min)
// ---------------------------------------------------------------------------

/// `FFMIN(a, b)` for floats.
#[inline]
#[must_use]
pub fn ffmin(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}
/// `FFMAX(a, b)` for floats.
#[inline]
#[must_use]
pub fn ffmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
/// `av_clipf()`.
#[inline]
#[must_use]
pub fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffmin(ffmax(a, amin), amax)
}
/// `av_clip_uintp2()`.
#[inline]
#[must_use]
pub fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if (a as u32) > (1u32 << p) - 1 {
        (-a) & ((1i32 << p) - 1)
    } else {
        a
    }
}
/// `av_zero_extend(a, p)`.
#[inline]
#[must_use]
pub fn av_zero_extend(a: u32, p: u32) -> u32 {
    if p >= 32 { a } else { a & ((1u32 << p) - 1) }
}
/// `FFABS(x)` for ints.
#[inline]
#[must_use]
pub fn ffabs(x: i32) -> i32 {
    x.wrapping_abs()
}
/// `FFSIGN(x)`.
#[inline]
#[must_use]
pub fn ffsign(x: i32) -> i32 {
    (x > 0) as i32 - (x < 0) as i32
}
/// `FFALIGN(x, a)`.
#[inline]
#[must_use]
pub const fn ffalign(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

/// `lrintf()` - C `lrintf` rounds to nearest, ties to even, using the
/// current rounding mode (default FE_TONEAREST). Rust `round_ties_even`
/// matches.
#[inline]
#[must_use]
pub fn lrintf(x: f32) -> i64 {
    x.round_ties_even() as i64
}

// ---------------------------------------------------------------------------
// Types (enc_psy.h, celt.h, pvq.h, rc.h, enc.h)
// ---------------------------------------------------------------------------

/// `OpusBandExcitation`.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpusBandExcitation {
    pub excitation: f32,
    pub excitation_dist: f32,
    pub excitation_init: f32,
}

/// `FFBesselFilter` (opus/enc_utils.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct FFBesselFilter {
    pub a: [f32; 3],
    pub b: [f32; 2],
    pub x: [f32; 3],
    pub y: [f32; 3],
}

/// `bessel_reinit()` (opus/enc_utils.h). Returns 1 if the filter is unstable.
///
/// Float/double mix is kept exactly as C: `pow(2.0f32, 1.0f32/n)` is the *double*
/// `pow` (both args promoted), the subtraction is double, then `sqrtf` takes
/// the result as `float`. `M_PI*cfreq` is double, `tanf` takes it as float.
#[must_use]
pub fn bessel_reinit(s: &mut FFBesselFilter, n: f32, f0: f32, fs: f32, highpass: i32) -> i32 {
    let c: f32;
    let cfreq: f32;
    let unstable: i32;
    // sqrtf(sqrtf(pow(2.0f32, 1.0f32/n) - 3.0f32/4.0f32) - 0.5f32)
    let p = 2.0f64.powf(f64::from(1.0f32 / n));
    let inner = ((p - 0.75f64) as f32).sqrt();
    let inner = (inner - 0.5f32).sqrt();
    if highpass == 0 {
        c = (1.0f32 / inner) / 3.0f32.sqrt();
        cfreq = c * f0 / fs;
        unstable = i32::from(cfreq <= 0.0f32 || cfreq >= 1.0f32 / 4.0f32);
    } else {
        c = 3.0f32.sqrt() * inner;
        cfreq = 0.5f32 - c * f0 / fs;
        unstable = i32::from(cfreq <= 3.0f32 / 8.0f32 || cfreq >= 1.0f32 / 2.0f32);
    }

    let w0 = ((PI * f64::from(cfreq)) as f32).tan();
    let k1 = 3.0f32 * w0;
    let k2 = 3.0f32 * w0;

    s.a[0] = k2 / (1.0f32 + k1 + k2);
    s.a[1] = 2.0f32 * s.a[0];
    s.a[2] = s.a[0];
    s.b[0] = 2.0f32 * s.a[0] * (1.0f32 / k2 - 1.0f32);
    s.b[1] = 1.0f32 - (s.a[0] + s.a[1] + s.a[2] + s.b[0]);

    if highpass != 0 {
        s.a[1] *= -1.0f32;
        s.b[0] *= -1.0f32;
    }
    unstable
}

/// `bessel_init()` (opus/enc_utils.h).
pub fn bessel_init(s: &mut FFBesselFilter, n: f32, f0: f32, fs: f32, highpass: i32) -> i32 {
    *s = FFBesselFilter::default();
    bessel_reinit(s, n, f0, fs, highpass)
}

/// `bessel_filter()` (opus/enc_utils.h).
#[must_use]
pub fn bessel_filter(s: &mut FFBesselFilter, x: f32) -> f32 {
    s.x[2] = s.x[1];
    s.x[1] = s.x[0];
    s.x[0] = x;
    s.y[2] = s.y[1];
    s.y[1] = s.y[0];
    s.y[0] = s.a[0] * s.x[0] + s.a[1] * s.x[1] + s.a[2] * s.x[2] + s.b[0] * s.y[1]
        + s.b[1] * s.y[2];
    s.y[0]
}

/// `CeltBlock` (celt.h). Only the fields the encoder psy/PVQ/bitalloc path
/// touches are kept.
#[derive(Clone, Debug)]
pub struct CeltBlock {
    pub energy: [f32; CELT_MAX_BANDS],
    pub lin_energy: [f32; CELT_MAX_BANDS],
    pub error_energy: [f32; CELT_MAX_BANDS],
    pub prev_energy: [[f32; CELT_MAX_BANDS]; 2],
    pub collapse_masks: [u8; CELT_MAX_BANDS],
    /// `buf[2048]` - MDCT output + postfilter.
    pub buf: [f32; 2048],
    /// `coeffs[CELT_MAX_FRAME_SIZE]`.
    pub coeffs: [f32; CELT_MAX_FRAME_SIZE],
    /// `overlap[FFALIGN(CELT_OVERLAP, 16)]`.
    pub overlap: [f32; ffalign(CELT_OVERLAP, 16)],
    /// `samples[FFALIGN(CELT_MAX_FRAME_SIZE, 16)]`.
    pub samples: [f32; ffalign(CELT_MAX_FRAME_SIZE, 16)],
    pub pf_period_new: i32,
    pub pf_gains_new: [f32; 3],
    pub pf_period: i32,
    pub pf_gains: [f32; 3],
    pub pf_period_old: i32,
    pub pf_gains_old: [f32; 3],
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
            overlap: [0.0; ffalign(CELT_OVERLAP, 16)],
            samples: [0.0; ffalign(CELT_MAX_FRAME_SIZE, 16)],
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

/// `CeltFrame` (celt.h). Fields the encoder psy/PVQ/bitalloc path reads.
#[derive(Clone, Debug, Default)]
pub struct CeltFrame {
    pub avctx: Option<Box<PsyAvContext>>,
    pub block: [CeltBlock; 2],
    pub pvq: Option<Box<CeltPVQ>>,
    pub channels: i32,
    pub apply_phase_inv: i32,
    pub size: i32,
    pub start_band: i32,
    pub end_band: i32,
    pub coded_bands: i32,
    pub transient: i32,
    pub pfilter: i32,
    pub skip_band_floor: i32,
    pub tf_select: i32,
    pub alloc_trim: i32,
    pub alloc_boost: [i32; CELT_MAX_BANDS],
    pub blocks: i32,
    pub silence: i32,
    pub anticollapse_needed: i32,
    pub anticollapse: i32,
    pub intensity_stereo: i32,
    pub dual_stereo: i32,
    pub seed: u32,
    pub spread: CeltSpread,
    pub pf_octave: i32,
    pub pf_period: i32,
    pub pf_tapset: i32,
    pub pf_gain: f32,
    pub framebits: i32,
    pub remaining: i32,
    pub remaining2: i32,
    pub caps: [i32; CELT_MAX_BANDS],
    pub fine_bits: [i32; CELT_MAX_BANDS],
    pub fine_priority: [i32; CELT_MAX_BANDS],
    pub pulses: [i32; CELT_MAX_BANDS],
    pub tf_change: [i32; CELT_MAX_BANDS],
}

/// `celt_rng()` (celt.h): the noise-generation LCG.
#[inline]
pub fn celt_rng(f: &mut CeltFrame) -> u32 {
    f.seed = 1664525u32.wrapping_mul(f.seed).wrapping_add(1013904223);
    f.seed
}

/// `celt_renormalize_vector()` (celt.h).
pub fn celt_renormalize_vector(x: &mut [f32], n: usize, gain: f32) {
    let mut g = 1e-15f32;
    for i in 0..n {
        g += x[i] * x[i];
    }
    let g = gain / g.sqrt();
    for i in 0..n {
        x[i] *= g;
    }
}

/// `OpusEncOptions` (opus/enc.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct OpusEncOptions {
    pub max_delay_ms: f32,
    pub apply_phase_inv: i32,
}

/// `OpusPacketInfo` (opus/enc.h).
#[derive(Clone, Copy, Debug, Default)]
pub struct OpusPacketInfo {
    pub mode: OpusMode,
    pub bandwidth: OpusBandwidth,
    pub framesize: i32,
    pub frames: i32,
}

/// The five `AVCodecContext` fields the psy model reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct PsyAvContext {
    pub nb_channels: i32,
    pub frame_size: i32,
    pub sample_rate: i32,
    pub bit_rate: i64,
    pub flags: i32,
}

/// `AV_CODEC_FLAG_BITEXACT`.
pub const AV_CODEC_FLAG_BITEXACT: i32 = 1 << 23;

/// Minimal audio frame: `nb_samples` + one f32 plane per channel. This is
/// everything `step_collect_psy_metrics` reads from an `AVFrame`
/// (`extended_data[ch]`, `nb_samples`).
#[derive(Clone, Debug, Default)]
pub struct OpusPsyFrame {
    pub nb_samples: i32,
    pub planes: Vec<Vec<f32>>,
}

impl OpusPsyFrame {
    /// `ff_bufqueue_add`-style constructor.
    #[must_use]
    pub fn new(nb_samples: i32, planes: Vec<Vec<f32>>) -> Self {
        Self { nb_samples, planes }
    }
}

/// `struct FFBufQueue` (libavfilter/bufferqueue.h), holding `OpusPsyFrame`s.
#[derive(Debug, Default)]
pub struct FFBufQueue {
    queue: Vec<Option<OpusPsyFrame>>,
    head: usize,
    pub available: usize,
}

impl FFBufQueue {
    /// Zero-initialized queue (C `memset`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: (0..FF_BUFQUEUE_SIZE).map(|_| None).collect(),
            head: 0,
            available: 0,
        }
    }
    /// `BUCKET(i)`.
    fn bucket(&mut self, i: usize) -> &mut Option<OpusPsyFrame> {
        let idx = (self.head + i) % FF_BUFQUEUE_SIZE;
        &mut self.queue[idx]
    }
    /// `ff_bufqueue_is_full()`.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.available == FF_BUFQUEUE_SIZE
    }
    /// `ff_bufqueue_add()`.
    pub fn add(&mut self, buf: OpusPsyFrame) {
        if self.is_full() {
            // C drops the current last buffer with a warning.
            self.available -= 1;
            *self.bucket(self.available) = None;
        }
        *self.bucket(self.available) = Some(buf);
        self.available += 1;
    }
    /// `ff_bufqueue_peek()`.
    pub fn peek(&mut self, index: usize) -> Option<&mut OpusPsyFrame> {
        if index < self.available {
            self.bucket(index).as_mut()
        } else {
            None
        }
    }
    /// `ff_bufqueue_get()`.
    pub fn get(&mut self) -> Option<OpusPsyFrame> {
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
        while self.available > 0 {
            let _ = self.get();
        }
    }
}

/// `OpusPsyStep` (enc_psy.h).
#[derive(Clone, Debug)]
pub struct OpusPsyStep {
    pub index: i32,
    pub silence: i32,
    pub energy: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub tone: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub stereo: [f32; CELT_MAX_BANDS],
    pub change_amp: [[f32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub total_change: f32,
    /// `float *bands[OPUS_MAX_CHANNELS][CELT_MAX_BANDS]` - C pointers into
    /// `coeffs`; stored here as the offset into `coeffs[ch]` (the field is
    /// only read back inside `step_collect_psy_metrics`).
    pub bands: [[i32; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub coeffs: [[f32; opus_block_size(CELT_BLOCK_NB as i32 - 1) as usize]; OPUS_MAX_CHANNELS],
}

impl Default for OpusPsyStep {
    fn default() -> Self {
        Self {
            index: 0,
            silence: 0,
            energy: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            tone: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            stereo: [0.0; CELT_MAX_BANDS],
            change_amp: [[0.0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            total_change: 0.0,
            bands: [[0; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            coeffs: [[0.0; opus_block_size(CELT_BLOCK_NB as i32 - 1) as usize]; OPUS_MAX_CHANNELS],
        }
    }
}

/// `OpusPsyContext` (enc_psy.h).
pub struct OpusPsyContext {
    pub avctx: Option<Box<PsyAvContext>>,
    pub dsp: Option<Box<AVFloatDSPContext>>,
    pub bufqueue: Option<*mut FFBufQueue>,
    pub options: Option<Box<OpusEncOptions>>,
    pub ex: [[OpusBandExcitation; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub bfilter_lo: [[FFBesselFilter; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub bfilter_hi: [[FFBesselFilter; CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
    pub steps: Vec<Option<Box<OpusPsyStep>>>,
    pub max_steps: i32,
    pub window: [Option<Box<[f32]>>; CELT_BLOCK_NB],
    pub mdct: [Option<TxHandle<f32>>; CELT_BLOCK_NB],
    pub bsize_analysis: i32,
    pub scratch: [f32; 2048],
    pub avg_is_band: f32,
    pub dual_stereo_used: i64,
    pub total_packets_out: i64,
    pub p: OpusPacketInfo,
    pub buffered_steps: i32,
    pub steps_to_process: i32,
    pub eof: i32,
    pub lambda: f32,
    pub inflection_points: Vec<i32>,
    pub inflection_points_count: i32,
}

impl Default for OpusPsyContext {
    fn default() -> Self {
        Self {
            avctx: None,
            dsp: None,
            bufqueue: None,
            options: None,
            ex: [[OpusBandExcitation::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            bfilter_lo: [[FFBesselFilter::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            bfilter_hi: [[FFBesselFilter::default(); CELT_MAX_BANDS]; OPUS_MAX_CHANNELS],
            steps: Vec::new(),
            max_steps: 0,
            window: std::array::from_fn(|_| None),
            mdct: std::array::from_fn(|_| None),
            bsize_analysis: 0,
            scratch: [0.0; 2048],
            avg_is_band: 0.0,
            dual_stereo_used: 0,
            total_packets_out: 0,
            p: OpusPacketInfo::default(),
            buffered_steps: 0,
            steps_to_process: 0,
            eof: 0,
            lambda: 0.0,
            inflection_points: Vec::new(),
            inflection_points_count: 0,
        }
    }
}

impl OpusPsyContext {
    /// The C call `mdct_fn[i](mdct[i], dst, src, sizeof(float))`.
    pub fn mdct_run(&mut self, i: usize, dst: &mut [f32], src: &[f32], stride: isize) {
        if let Some(h) = self.mdct[i].as_mut() {
            h.run(dst, src, stride);
        }
    }
}

// ---------------------------------------------------------------------------
// Range coder (rc.h / rc.c)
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

/// `opus_ilog(i)` = `av_log2(i) + !!(i)`.
#[inline]
#[must_use]
pub fn opus_ilog(i: u32) -> u32 {
    (av_log2(i) + i32::from(i != 0)) as u32
}

/// `RawBitsContext`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RawBitsContext {
    pub position: usize,
    pub bytes: u32,
    pub cachelen: u32,
    pub cacheval: u32,
}

/// `OpusRangeCoder` (rc.h), encode + decode fields.
#[derive(Clone)]
pub struct OpusRangeCoder {
    pub gb: GetBitContext<'static>,
    pub rb: RawBitsContext,
    pub range: u32,
    pub value: u32,
    pub total_bits: u32,
    /// Encoder: `buf[OPUS_MAX_FRAME_SIZE + 12]`.
    pub buf: [u8; (OPUS_MAX_FRAME_SIZE + 12) as usize],
    /// Encoder: index into `buf` (`rng_cur`).
    pub rng_cur: usize,
    /// Encoder: `ext`.
    pub ext: i32,
    /// Encoder: `rem`.
    pub rem: i32,
    /// Encoder: `waste`.
    pub waste: i32,
}

impl Default for OpusRangeCoder {
    fn default() -> Self {
        Self {
            gb: GetBitContext::init_get_bits(&[]),
            rb: RawBitsContext::default(),
            range: 0,
            value: 0,
            total_bits: 0,
            buf: [0; (OPUS_MAX_FRAME_SIZE + 12) as usize],
            rng_cur: 0,
            ext: 0,
            rem: 0,
            waste: 0,
        }
    }
}

/// `opus_rc_tell()`.
#[inline]
#[must_use]
pub fn opus_rc_tell(rc: &OpusRangeCoder) -> u32 {
    rc.total_bits
        .wrapping_sub(av_log2(rc.range) as u32)
        .wrapping_sub(1)
}

/// `opus_rc_tell_frac()`.
#[must_use]
pub fn opus_rc_tell_frac(rc: &OpusRangeCoder) -> u32 {
    let total_bits = rc.total_bits << 3;
    let mut rcbuffer = av_log2(rc.range) as u32 + 1;
    let mut range = rc.range >> (rcbuffer.saturating_sub(16).min(31));
    for _ in 0..3 {
        range = range.wrapping_mul(range) >> 15;
        let bit = range >> 16;
        rcbuffer = (rcbuffer << 1) | bit;
        range >>= bit;
    }
    total_bits.wrapping_sub(rcbuffer)
}

/// `OPUS_RC_CHECKPOINT_SPAWN(rc)` - the saved rollback state.
#[derive(Clone)]
pub struct RcCheckpoint {
    pub bits: u32,
    pub ctx: OpusRangeCoder,
}

impl RcCheckpoint {
    /// `OPUS_RC_CHECKPOINT_SPAWN(rc)`.
    #[must_use]
    pub fn spawn(rc: &OpusRangeCoder) -> Self {
        Self {
            bits: opus_rc_tell_frac(rc),
            ctx: rc.clone(),
        }
    }
    /// `OPUS_RC_CHECKPOINT_BITS(rc)`.
    #[must_use]
    pub fn bits(&self, rc: &OpusRangeCoder) -> u32 {
        opus_rc_tell_frac(rc).wrapping_sub(self.bits)
    }
    /// `OPUS_RC_CHECKPOINT_ROLLBACK(rc)`.
    pub fn rollback(&self, rc: &mut OpusRangeCoder) {
        *rc = self.ctx.clone();
    }
}

// __PART1_END__


/// `ff_celt_band_end` (tab.c)
pub static ff_celt_band_end: [u8; 5] = [
    13,
    17,
    17,
    19,
    21,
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
pub static celt_pvq_u_tab: [u32; 1272] = [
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

pub fn ff_celt_pvq_u_row(n: usize) -> &'static [u32] {
    const OFF: [usize; 15] = [
        0, 176, 351, 525, 698, 870, 1041, 1131, 1178, 1207, 1226, 1240,
        1248, 1254, 1257,
    ];
    // C keeps a bare pointer into the flat table, so reads past a row's own
    // section land in the next one; expose the tail to preserve that exactly.
    &celt_pvq_u_tab[OFF[n]..]
}

// ---------------------------------------------------------------------------
// Range coder - decoder side (rc.c), mirrored from the Opus decoder port.
// The decoder is not exercised by the encoder path but is kept so that
// `ff_celt_bitalloc(..., encode = 0)` links and behaves identically.
// ---------------------------------------------------------------------------

/// `opus_rc_dec_normalize()`.
fn dec_normalize(rc: &mut OpusRangeCoder) {
    while rc.range <= OPUS_RC_BOT {
        rc.value = ((rc.value << OPUS_RC_SYM)
            | (rc.gb.get_bits(OPUS_RC_SYM as i32) ^ OPUS_RC_CEIL))
            & (OPUS_RC_TOP - 1);
        rc.range <<= OPUS_RC_SYM;
        rc.total_bits += OPUS_RC_SYM;
    }
}

/// `opus_rc_dec_update()`.
fn dec_update(rc: &mut OpusRangeCoder, scale: u32, low: u32, high: u32, total: u32) {
    rc.value = rc.value.wrapping_sub(scale.wrapping_mul(total - high));
    rc.range = if low != 0 {
        scale.wrapping_mul(high - low)
    } else {
        rc.range.wrapping_sub(scale.wrapping_mul(total - high))
    };
    dec_normalize(rc);
}

/// `ff_opus_rc_dec_cdf()`.
pub fn ff_opus_rc_dec_cdf(rc: &mut OpusRangeCoder, cdf: &[u16]) -> u32 {
    let total = u32::from(cdf[0]);
    let scale = rc.range / total;
    let mut symbol = rc.value / scale + 1;
    symbol = total - symbol.min(total);
    let cdf = &cdf[1..];
    let mut k = 0usize;
    while k + 1 < cdf.len() && u32::from(cdf[k]) <= symbol {
        k += 1;
    }
    let high = u32::from(cdf[k]);
    let low = if k != 0 { u32::from(cdf[k - 1]) } else { 0 };
    dec_update(rc, scale, low, high, total);
    k as u32
}

/// `ff_opus_rc_dec_log()`.
pub fn ff_opus_rc_dec_log(rc: &mut OpusRangeCoder, bits: u32) -> u32 {
    let scale = rc.range >> bits;
    let k;
    if rc.value >= scale {
        rc.value -= scale;
        rc.range -= scale;
        k = 0;
    } else {
        rc.range = scale;
        k = 1;
    }
    dec_normalize(rc);
    k
}

/// `ff_opus_rc_get_raw()`.
pub fn ff_opus_rc_get_raw(rc: &mut OpusRangeCoder, count: u32) -> u32 {
    let data = rc.gb.buffer();
    while rc.rb.bytes != 0 && rc.rb.cachelen < count {
        rc.rb.position -= 1;
        rc.rb.cacheval |= u32::from(data[rc.rb.position]) << rc.rb.cachelen;
        rc.rb.cachelen += 8;
        rc.rb.bytes -= 1;
    }
    let value = av_zero_extend(rc.rb.cacheval, count);
    rc.rb.cacheval >>= count;
    rc.rb.cachelen = rc.rb.cachelen.wrapping_sub(count);
    rc.total_bits += count;
    value
}

/// `ff_opus_rc_dec_uint()`.
pub fn ff_opus_rc_dec_uint(rc: &mut OpusRangeCoder, size: u32) -> u32 {
    let size_m1 = size.wrapping_sub(1);
    let bits = opus_ilog(size_m1);
    let total = if bits > 8 { (size_m1 >> (bits - 8)) + 1 } else { size };
    let scale = rc.range / total;
    let mut k = rc.value / scale + 1;
    k = total.wrapping_sub(k.min(total));
    dec_update(rc, scale, k, k + 1, total);
    if bits > 8 {
        k = (k << (bits - 8)) | ff_opus_rc_get_raw(rc, bits - 8);
        k.min(size_m1)
    } else {
        k
    }
}

/// `ff_opus_rc_dec_uint_step()`.
pub fn ff_opus_rc_dec_uint_step(rc: &mut OpusRangeCoder, k0: i32) -> u32 {
    let total = ((k0 + 1) * 3 + k0) as u32;
    let scale = rc.range / total;
    let mut symbol = rc.value / scale + 1;
    symbol = total - symbol.min(total);
    let k = if (symbol as i32) < (k0 + 1) * 3 {
        symbol / 3
    } else {
        symbol - ((k0 + 1) * 2) as u32
    };
    let (low, high) = if (k as i32) <= k0 {
        (3 * k, 3 * (k + 1))
    } else {
        (
            k - 1 - k0 as u32 + 3 * (k0 as u32 + 1),
            k - k0 as u32 + 3 * (k0 as u32 + 1),
        )
    };
    dec_update(rc, scale, low, high, total);
    k
}

/// `ff_opus_rc_dec_uint_tri()`.
pub fn ff_opus_rc_dec_uint_tri(rc: &mut OpusRangeCoder, qn: i32) -> u32 {
    let total = (((qn >> 1) + 1) * ((qn >> 1) + 1)) as u32;
    let scale = rc.range / total;
    let mut center = rc.value / scale + 1;
    center = total - center.min(total);
    let (k, low, symbol);
    if center < total >> 1 {
        k = (ff_sqrt(8 * center + 1) - 1) >> 1;
        low = k * (k + 1) >> 1;
        symbol = k + 1;
    } else {
        k = (2 * (qn as u32 + 1) - ff_sqrt(8 * (total - center - 1) + 1)) >> 1;
        low = total - (((qn as u32 + 1 - k) * (qn as u32 + 2 - k)) >> 1);
        symbol = qn as u32 + 1 - k;
    }
    dec_update(rc, scale, low, low + symbol, total);
    k
}

/// `ff_opus_rc_dec_laplace()`.
pub fn ff_opus_rc_dec_laplace(rc: &mut OpusRangeCoder, symbol: u32, decay: i32) -> i32 {
    let mut value = 0i32;
    let mut low = 0u32;
    let mut symbol = symbol;
    let scale = rc.range >> 15;
    let mut center = rc.value / scale + 1;
    center = (1 << 15) - center.min(1 << 15);
    if center >= symbol {
        value += 1;
        low = symbol;
        symbol = 1 + (((32768 - 32 - symbol).wrapping_mul((16384 - decay) as u32)) >> 15);
        while symbol > 1 && center >= low + 2 * symbol {
            value += 1;
            symbol = symbol.wrapping_mul(2);
            low += symbol;
            symbol = (((symbol - 2).wrapping_mul(decay as u32)) >> 15) + 1;
        }
        if symbol <= 1 {
            let distance = (center - low) >> 1;
            value += distance as i32;
            low += 2 * distance;
        }
        if center < low + symbol {
            value *= -1;
        } else {
            low += symbol;
        }
    }
    dec_update(rc, scale, low, (low + symbol).min(32768), 32768);
    value
}

/// `ff_opus_rc_dec_init()`. The data slice must be `'static` (the encoder
/// path never decodes; this keeps `OpusRangeCoder` non-generic).
pub fn ff_opus_rc_dec_init(rc: &mut OpusRangeCoder, data: &'static [u8]) -> i32 {
    if (data.len() as i64) * 8 > i64::from(i32::MAX) {
        return rustmpeg_util::error::averror(22);
    }
    rc.gb = GetBitContext::init_get_bits(data);
    rc.range = 128;
    rc.value = 127 - rc.gb.get_bits(7);
    rc.total_bits = 9;
    dec_normalize(rc);
    0
}

/// `ff_opus_rc_dec_raw_init()`.
pub fn ff_opus_rc_dec_raw_init(rc: &mut OpusRangeCoder, rightend: usize, bytes: u32) {
    rc.rb.position = rightend;
    rc.rb.bytes = bytes;
    rc.rb.cachelen = 0;
    rc.rb.cacheval = 0;
}

// ---------------------------------------------------------------------------
// Range coder - encoder side (rc.c)
// ---------------------------------------------------------------------------

/// `opus_rc_enc_carryout()`.
fn opus_rc_enc_carryout(rc: &mut OpusRangeCoder, cbuf: i32) {
    let cb = cbuf >> OPUS_RC_SYM as i32;
    let mb = (OPUS_RC_CEIL as i32 + cb) & OPUS_RC_CEIL as i32;
    if cbuf == OPUS_RC_CEIL as i32 {
        rc.ext += 1;
        return;
    }
    rc.buf[rc.rng_cur] = (rc.rem + cb) as u8;
    rc.rng_cur += usize::from(rc.rem >= 0);
    while rc.ext > 0 {
        rc.buf[rc.rng_cur] = mb as u8;
        rc.rng_cur += 1;
        rc.ext -= 1;
    }
    debug_assert!(rc.rng_cur < rc.rb.position);
    rc.rem = cbuf & OPUS_RC_CEIL as i32;
}

/// `opus_rc_enc_normalize()`.
fn opus_rc_enc_normalize(rc: &mut OpusRangeCoder) {
    while rc.range <= OPUS_RC_BOT {
        opus_rc_enc_carryout(rc, (rc.value >> OPUS_RC_SHIFT) as i32);
        rc.value = (rc.value << OPUS_RC_SYM) & (OPUS_RC_TOP - 1);
        rc.range <<= OPUS_RC_SYM;
        rc.total_bits += OPUS_RC_SYM;
    }
}

/// `opus_rc_enc_update()` - the main encoding function.
fn opus_rc_enc_update(rc: &mut OpusRangeCoder, b: u32, p: u32, p_tot: u32, ptwo: i32) {
    let cnd = u32::from(b != 0);
    let rscaled = if ptwo != 0 {
        rc.range >> av_log2(p_tot)
    } else {
        rc.range / p_tot
    };
    rc.value = rc
        .value
        .wrapping_add(cnd.wrapping_mul(rc.range.wrapping_sub(rscaled.wrapping_mul(p_tot - b))));
    rc.range = (!cnd)
        .wrapping_mul(rc.range.wrapping_sub(rscaled.wrapping_mul(p_tot - p)))
        .wrapping_add(cnd.wrapping_mul(rscaled.wrapping_mul(p - b)));
    opus_rc_enc_normalize(rc);
}

/// `ff_opus_rc_enc_cdf()`.
pub fn ff_opus_rc_enc_cdf(rc: &mut OpusRangeCoder, val: i32, cdf: &[u16]) {
    let val = val as usize;
    opus_rc_enc_update(
        rc,
        u32::from(val != 0).wrapping_mul(u32::from(cdf[val])),
        u32::from(cdf[val + 1]),
        u32::from(cdf[0]),
        1,
    );
}

/// `ff_opus_rc_enc_log()`.
pub fn ff_opus_rc_enc_log(rc: &mut OpusRangeCoder, val: i32, bits: u32) {
    let bits = (1u32 << bits) - 1;
    opus_rc_enc_update(
        rc,
        u32::from(val != 0).wrapping_mul(bits),
        bits + u32::from(val != 0),
        bits + 1,
        1,
    );
}

/// `ff_opus_rc_put_raw()`.
pub fn ff_opus_rc_put_raw(rc: &mut OpusRangeCoder, val: u32, count: u32) {
    let to_write = (32 - rc.rb.cachelen).min(count);
    rc.total_bits += count;
    rc.rb.cacheval |= av_zero_extend(val, to_write) << rc.rb.cachelen;
    rc.rb.cachelen = (rc.rb.cachelen + to_write) % 32;
    if rc.rb.cachelen == 0 && count != 0 {
        // AV_WB32((uint8_t *)rc->rb.position, rc->rb.cacheval)
        let p = rc.rb.position;
        rc.buf[p] = (rc.rb.cacheval >> 24) as u8;
        rc.buf[p + 1] = (rc.rb.cacheval >> 16) as u8;
        rc.buf[p + 2] = (rc.rb.cacheval >> 8) as u8;
        rc.buf[p + 3] = rc.rb.cacheval as u8;
        rc.rb.bytes += 4;
        rc.rb.position -= 4;
        rc.rb.cachelen = count - to_write;
        rc.rb.cacheval = av_zero_extend(val >> to_write, rc.rb.cachelen);
        debug_assert!(rc.rng_cur < rc.rb.position);
    }
}

/// `ff_opus_rc_enc_uint()`.
pub fn ff_opus_rc_enc_uint(rc: &mut OpusRangeCoder, val: u32, size: u32) {
    let ps = (opus_ilog(size - 1) as i32 - 8).max(0) as u32;
    opus_rc_enc_update(
        rc,
        val >> ps,
        (val >> ps) + 1,
        ((size - 1) >> ps) + 1,
        0,
    );
    ff_opus_rc_put_raw(rc, val, ps);
}

/// `ff_opus_rc_enc_uint_step()`.
pub fn ff_opus_rc_enc_uint_step(rc: &mut OpusRangeCoder, val: u32, k0: i32) {
    let a = u32::from(val <= k0 as u32);
    let b = 2 * a + 1;
    let k0 = (k0 + 1) << 1;
    let val = b.wrapping_mul(val.wrapping_add(k0 as u32))
        .wrapping_sub(3u32.wrapping_mul(a).wrapping_mul(k0 as u32));
    opus_rc_enc_update(rc, val, val + b, ((k0 as u32) << 1) - 1, 0);
}

/// `ff_opus_rc_enc_uint_tri()`.
pub fn ff_opus_rc_enc_uint_tri(rc: &mut OpusRangeCoder, k: u32, qn: i32) {
    let total = (((qn >> 1) + 1) * ((qn >> 1) + 1)) as u32;
    let (low, symbol);
    if k <= qn as u32 >> 1 {
        low = k * (k + 1) >> 1;
        symbol = k + 1;
    } else {
        low = total - (((qn as u32 + 1 - k) * (qn as u32 + 2 - k)) >> 1);
        symbol = qn as u32 + 1 - k;
    }
    opus_rc_enc_update(rc, low, low + symbol, total, 0);
}

/// `ff_opus_rc_enc_laplace()`.
pub fn ff_opus_rc_enc_laplace(rc: &mut OpusRangeCoder, value: &mut i32, symbol: u32, decay: i32) {
    let mut low = symbol;
    let mut i = 1i32;
    let val = ffabs(*value);
    let pos = u32::from(*value > 0);
    if val == 0 {
        opus_rc_enc_update(rc, 0, symbol, 1 << 15, 1);
        return;
    }
    let mut symbol = ((32768 - 32 - symbol).wrapping_mul((16384 - decay) as u32)) >> 15;
    while i < val && symbol != 0 {
        low = low.wrapping_add((symbol << 1) + 2);
        symbol = (symbol.wrapping_mul(decay as u32)) >> 14;
        i += 1;
    }
    if symbol != 0 {
        low = low.wrapping_add((symbol + 1).wrapping_mul(pos));
    } else {
        let distance = val - i
            .min(((((32768 - low) as i32) - (!pos as i32)) >> 1) - 1);
        low = low.wrapping_add(pos.wrapping_add((distance as u32) << 1));
        symbol = 1u32.min(32768u32.wrapping_sub(low));
        *value = ffsign(*value).wrapping_mul(distance + i);
    }
    opus_rc_enc_update(rc, low, low.wrapping_add(symbol), 1 << 15, 1);
}

/// `ff_opus_rc_enc_end()`.
pub fn ff_opus_rc_enc_end(rc: &mut OpusRangeCoder, dst: &mut [u8], size: i32) {
    let mut bits = (OPUS_RC_BITS - opus_ilog(rc.range)) as i32;
    let mut mask = (OPUS_RC_TOP - 1) >> bits;
    let mut end = (rc.value.wrapping_add(mask)) & !mask;
    if (end | mask) >= rc.value.wrapping_add(rc.range) {
        bits += 1;
        mask >>= 1;
        end = (rc.value.wrapping_add(mask)) & !mask;
    }
    while bits > 0 {
        opus_rc_enc_carryout(rc, (end >> OPUS_RC_SHIFT) as i32);
        end = (end << OPUS_RC_SYM) & (OPUS_RC_TOP - 1);
        bits -= OPUS_RC_SYM as i32;
    }
    if rc.rem >= 0 || rc.ext > 0 {
        opus_rc_enc_carryout(rc, 0);
    }
    let rng_bytes = rc.rng_cur;
    dst[..rng_bytes].copy_from_slice(&rc.buf[..rng_bytes]);
    rc.waste = size * 8 - ((rc.rb.bytes * 8 + rc.rb.cachelen) as i32) - (rng_bytes as i32) * 8;
    if rc.rb.bytes != 0 || rc.rb.cachelen != 0 {
        ff_opus_rc_put_raw(rc, 0, 32 - rc.rb.cachelen);
        let rb_src = (OPUS_MAX_FRAME_SIZE + 12) as usize - rc.rb.bytes as usize;
        let rb_dst = (size as usize).saturating_sub(rc.rb.bytes as usize);
        let mut lap = rng_bytes as i32 - rb_dst as i32;
        if lap < 0 {
            for b in &mut dst[rng_bytes..rb_dst] {
                *b = 0;
            }
            lap = 0;
        }
        let lap = lap as usize;
        let n = (rc.rb.bytes as usize).saturating_sub(lap);
        for i in 0..lap {
            dst[rb_dst + i] |= rc.buf[rb_src + i];
        }
        dst[rb_dst + lap..rb_dst + lap + n]
            .copy_from_slice(&rc.buf[rb_src + lap..rb_src + lap + n]);
    } else if rng_bytes < size as usize {
        for b in &mut dst[rng_bytes..size as usize] {
            *b = 0;
        }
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
    ff_opus_rc_dec_raw_init(rc, (OPUS_MAX_FRAME_SIZE + 8) as usize, 0);
}

// ---------------------------------------------------------------------------
// integer math helpers (mathops.h / mathtables.c)
// ---------------------------------------------------------------------------

/// `MUL16(a, b)`.
#[inline]
#[must_use]
pub fn mul16(a: i32, b: i32) -> i32 {
    a.wrapping_mul(b)
}
/// `MULH(a, b)`.
#[inline]
#[must_use]
pub fn mulh(a: i32, b: i32) -> i32 {
    (i64::from(a) * i64::from(b) >> 32) as i32
}
/// `MULL(a, b, s)`.
#[inline]
#[must_use]
pub fn mull(a: i32, b: i32, s: i32) -> i64 {
    (i64::from(a) * i64::from(b)) >> s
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

/// `ff_sqrt(a)` (mathops.h).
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
        return b - u32::from(a < b.wrapping_mul(b));
    }
    b - u32::from(a < b.wrapping_mul(b))
}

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

// __PART2_END__


// ---------------------------------------------------------------------------
// CELT pyramid vector quantizer (pvq.h / pvq.c), encode + decode.
//
// Mirrors the Opus decoder's `opus_pvq.rs` technique: every C `float *` that
// aliases band coefficients / scratch lives in one flat arena and is passed
// as an offset, preserving the exact read/write order.
// ---------------------------------------------------------------------------

/// Arena segment for the first band channel (`X`) in `pvq_band_cost`.
pub const PVQ_X: usize = 0;
/// Arena segment for the second band channel (`Y`).
pub const PVQ_Y: usize = 176;
/// Arena segment for `norm1` (lowband_out, mono).
pub const PVQ_N1: usize = 352;
/// Arena segment for `norm2` (lowband_out, stereo).
pub const PVQ_N2: usize = 528;
/// Arena segment for `lowband_scratch`.
pub const PVQ_SCR: usize = 704;
/// Total arena length (max band_size is 176 = 22 << 3).
pub const PVQ_LEN: usize = 880;

/// `CeltPVQ` (pvq.h).
#[derive(Clone, Debug)]
pub struct CeltPVQ {
    /// `qcoeff[256]`.
    pub qcoeff: [i32; 256],
    /// `hadamard_tmp[256]`.
    pub hadamard_tmp: [f32; 256],
    /// `pvq_search` encoder hook.
    pub pvq_search: PvqSearchFn,
    /// `quant_band` encoder/decoder hook.
    pub quant_band: QuantBandFn,
}

impl Default for CeltPVQ {
    fn default() -> Self {
        Self {
            qcoeff: [0; 256],
            hadamard_tmp: [0.0; 256],
            pvq_search: ppp_pvq_search_c,
            quant_band: quant_band_enc,
        }
    }
}

/// `float (*pvq_search)(float *X, int *y, int K, int N)`.
pub type PvqSearchFn = fn(&mut [f32], &mut [i32], i32, i32) -> f32;

/// `QUANT_FN(*quant_band)` - the flat-arena signature.
#[allow(clippy::type_complexity)]
pub type QuantBandFn = fn(
    &mut [f32],
    &mut CeltPVQ,
    &mut OpusRangeCoder,
    &mut QuantState,
    usize,
    usize,
    Option<usize>,
    usize,
    i32,
    usize,
    Option<usize>,
    i32,
    Option<usize>,
    i32,
    f32,
    usize,
    u32,
) -> u32;

/// Mutable per-band state passed down the recursive PVQ search (the C code
/// reaches these through `CeltFrame *f`).
#[derive(Clone, Copy)]
pub struct QuantState {
    /// `f->remaining2`.
    pub remaining2: i32,
    /// `f->seed` (LCG state).
    pub seed: u32,
    /// `f->spread`.
    pub spread: CeltSpread,
    /// `f->tf_change[band]`.
    pub tf_change: i32,
    /// `f->intensity_stereo`.
    pub intensity_stereo: i32,
    /// `f->apply_phase_inv`.
    pub apply_phase_inv: i32,
    /// `f->block[j].lin_energy[band]` for j = 0, 1.
    pub lin_energy: [f32; 2],
}

/// `ROUND_MUL16(a, b)`.
#[inline]
#[must_use]
pub fn round_mul16(a: i32, b: i32) -> i32 {
    mul16(a, b).wrapping_add(16384) >> 15
}

/// `ff_celt_pvq_u_row[n][k]` (tab.c).
#[inline]
#[must_use]
pub fn pvq_u_row(n: usize) -> &'static [u32] {
    ff_celt_pvq_u_row(n.min(14))
}

/// `row[n][k]` with a bounds check.
#[inline]
fn u(n: usize, k: usize) -> u32 {
    pvq_u_row(n).get(k).copied().unwrap_or(0)
}

/// `CELT_PVQ_U(n, k)`.
#[inline]
#[must_use]
pub fn celt_pvq_u(n: usize, k: usize) -> u32 {
    let (r, c) = if n < k { (n, k) } else { (k, n) };
    pvq_u_row(r).get(c).copied().unwrap_or(0)
}

/// `CELT_PVQ_V(n, k)`.
#[inline]
#[must_use]
pub fn celt_pvq_v(n: usize, k: usize) -> u32 {
    celt_pvq_u(n, k).wrapping_add(celt_pvq_u(n, k + 1))
}

/// `celt_cos()`.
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

/// `celt_exp_rotation()` (encode + decode directions).
#[allow(clippy::too_many_arguments)]
fn celt_exp_rotation(
    mem: &mut [f32],
    off: usize,
    len: usize,
    stride: usize,
    k: usize,
    spread: CeltSpread,
    encode: bool,
) {
    let mut stride2 = 0usize;
    if 2 * k >= len || spread == CeltSpread::None {
        return;
    }
    let gain = len as f32 / (len + (20 - 5 * spread as usize) * k) as f32;
    let theta = (PI * f64::from(gain) * f64::from(gain) / 4.0) as f32;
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
    let e = [mid2 * mid2 + side - 2.0 * xp, mid2 * mid2 + side + 2.0 * xp];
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

/// `celt_cwrsi()`: convert an index to a pulse vector, returns the norm.
pub fn celt_cwrsi(n: usize, k: usize, i_in: u32, y: &mut [i32]) -> u64 {
    let mut norm = 0u64;
    let mut i = i_in;
    let mut n = n;
    let mut k = k;
    let mut yi = 0usize;
    while n > 2 {
        if k >= n {
            let p = u(n, k + 1);
            let s = -i32::from(i >= p);
            i = i.wrapping_sub(p & (s as u32));
            let k0 = k as i32;
            let q = u(n, n);
            let mut p = u(n, k);
            if q > i {
                k = n;
                loop {
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                    p = u(k, n);
                    if p <= i {
                        break;
                    }
                }
            } else {
                while p > i && k > 0 {
                    k -= 1;
                    p = u(n, k);
                }
            }
            i = i.wrapping_sub(p);
            let val = ((k0 - k as i32 + s) ^ s) as i32;
            norm = norm.wrapping_add((val as u64).wrapping_mul(val as u64));
            y[yi] = val;
            yi += 1;
        } else {
            let p = u(k, n);
            let q = u(k + 1, n);
            if p <= i && i < q {
                i -= p;
                y[yi] = 0;
                yi += 1;
            } else {
                let s = -i32::from(i >= q);
                i = i.wrapping_sub(q & (s as u32));
                let k0 = k as i32;
                loop {
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                    let p = u(k, n);
                    if p <= i {
                        break;
                    }
                }
                i = i.wrapping_sub(u(k, n));
                let val = ((k0 - k as i32 + s) ^ s) as i32;
                norm = norm.wrapping_add((val as u64).wrapping_mul(val as u64));
                y[yi] = val;
                yi += 1;
            }
        }
        n -= 1;
    }
    let p = 2 * k as u32 + 1;
    let s = -i32::from(i >= p);
    i = i.wrapping_sub(p & (s as u32));
    let k0 = k as i32;
    k = ((i + 1) / 2) as usize;
    if k != 0 {
        i -= 2 * k as u32 - 1;
    }
    let val = ((k0 - k as i32 + s) ^ s) as i32;
    norm = norm.wrapping_add((val as u64).wrapping_mul(val as u64));
    y[yi] = val;
    yi += 1;
    let s = -(i as i32);
    let val = ((k as i32 + s) ^ s) as i32;
    norm = norm.wrapping_add((val as u64).wrapping_mul(val as u64));
    y[yi] = val;
    norm
}

/// `celt_icwrsi()`: convert a pulse vector to an index.
#[must_use]
pub fn celt_icwrsi(n: usize, _k: usize, y: &[i32]) -> u32 {
    let mut idx: u32 = 0;
    let mut sum: u32 = 0;
    for i in (0..n).rev() {
        let abs = ffabs(y[i]) as u32;
        let i_s = celt_pvq_u(n - i, (sum + abs + 1) as usize);
        let add = celt_pvq_u(n - i, sum as usize).wrapping_add(u32::from(y[i] < 0).wrapping_mul(i_s));
        idx = idx.wrapping_add(add);
        sum = sum.wrapping_add(abs);
    }
    idx
}

/// `celt_encode_pulses()`.
fn celt_encode_pulses(rc: &mut OpusRangeCoder, y: &[i32], n: usize, k: usize) {
    ff_opus_rc_enc_uint(rc, celt_icwrsi(n, k, y), celt_pvq_v(n, k));
}

/// `celt_decode_pulses()`: returns the norm as float.
#[must_use]
pub fn celt_decode_pulses(rc: &mut OpusRangeCoder, y: &mut [i32], n: usize, k: usize) -> f32 {
    let idx = ff_opus_rc_dec_uint(rc, celt_pvq_v(n, k));
    celt_cwrsi(n, k, idx, y) as f32
}

/// `ppp_pvq_search_c()` - the encoder PVQ search (signed domain).
#[must_use]
pub fn ppp_pvq_search_c(x: &mut [f32], y: &mut [i32], k_in: i32, n: i32) -> f32 {
    let mut k = k_in;
    let mut y_norm: i32 = 0;
    let mut res = 0.0f32;
    let mut xy_norm = 0.0f32;
    let n = n as usize;
    for i in 0..n {
        res += x[i].abs();
    }
    res = k as f32 / (res + f32::EPSILON);
    for i in 0..n {
        y[i] = lrintf(res * x[i]) as i32;
        y_norm = y_norm.wrapping_add(y[i].wrapping_mul(y[i]));
        xy_norm += y[i] as f32 * x[i];
        k -= ffabs(y[i]);
    }
    while k != 0 {
        let mut max_idx = 0usize;
        let mut phase = ffsign(k);
        let mut max_num = 0.0f32;
        let mut max_den = 1.0f32;
        y_norm = y_norm.wrapping_add(1);
        for i in 0..n {
            let ca = 1 ^ i32::from(y[i] == 0) & i32::from(phase < 0);
            let y_new = y_norm.wrapping_add(2 * phase * ffabs(y[i]));
            let mut xy_new = xy_norm + phase as f32 * x[i].abs();
            xy_new = xy_new * xy_new;
            if ca != 0 && (max_den * xy_new) > (y_new as f32 * max_num) {
                max_den = y_new as f32;
                max_num = xy_new;
                max_idx = i;
            }
        }
        k -= phase;
        phase *= ffsign_f(x[max_idx]);
        xy_norm += phase as f32 * x[max_idx];
        y_norm = y_norm.wrapping_add(2 * phase * y[max_idx]);
        y[max_idx] += phase;
    }
    y_norm as f32
}

/// `FFSIGN()` for floats.
#[inline]
#[must_use]
pub fn ffsign_f(x: f32) -> i32 {
    i32::from(x > 0.0) - i32::from(x < 0.0)
}

/// `celt_alg_quant()`: encode a band's pulse vector.
#[allow(clippy::too_many_arguments)]
fn celt_alg_quant(
    mem: &mut [f32],
    off: usize,
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    n: usize,
    k: usize,
    spread: CeltSpread,
    blocks: usize,
    gain: f32,
) -> u32 {
    celt_exp_rotation(mem, off, n, blocks, k, spread, true);
    let norm = (pvq.pvq_search)(&mut mem[off..off + n], &mut pvq.qcoeff[..n], k as i32, n as i32);
    let gain = gain / norm.sqrt();
    celt_encode_pulses(rc, &pvq.qcoeff[..n], n, k);
    celt_normalize_residual(&pvq.qcoeff[..n], &mut mem[off..off + n], n, gain);
    celt_exp_rotation(mem, off, n, blocks, k, spread, false);
    celt_extract_collapse_mask(&pvq.qcoeff[..n], n, blocks)
}

/// `celt_alg_unquant()`: decode a band's pulse vector.
#[allow(clippy::too_many_arguments)]
fn celt_alg_unquant(
    mem: &mut [f32],
    off: usize,
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    n: usize,
    k: usize,
    spread: CeltSpread,
    blocks: usize,
    gain: f32,
) -> u32 {
    let norm = celt_decode_pulses(rc, &mut pvq.qcoeff[..n], n, k);
    let gain = gain / norm.sqrt();
    celt_normalize_residual(&pvq.qcoeff[..n], &mut mem[off..off + n], n, gain);
    celt_exp_rotation(mem, off, n, blocks, k, spread, false);
    celt_extract_collapse_mask(&pvq.qcoeff[..n], n, blocks)
}

/// `celt_calc_theta()`.
#[must_use]
fn celt_calc_theta(x: &[f32], y: &[f32], coupling: bool, n: usize) -> i32 {
    let mut e = [0.0f32; 2];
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
    let at = e[1].sqrt().atan2(e[0].sqrt());
    let t = 32768.0f32 * at;
    let t = f64::from(t) / PI;
    lrintf(t as f32) as i32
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

/// `quant_band_template()` (pvq.c), encode + decode.
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
fn quant_band_template(
    mem: &mut [f32],
    pvq: &mut CeltPVQ,
    rc: &mut OpusRangeCoder,
    st: &mut QuantState,
    band: usize,
    x_off_in: usize,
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
    let x_off = x_off_in;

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
                    sign = ff_opus_rc_get_raw(rc, 1) as i32;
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
        let mut itheta;
        if quant {
            itheta = celt_calc_theta(&mem[x_off..x_off + n], &mem[y_off..y_off + n], stereo, n);
        } else {
            itheta = 0;
        }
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
                if stereo && n > 2 {
                    itheta = ff_opus_rc_dec_uint_step(rc, qn / 2) as i32;
                } else if stereo || b0 > 1 {
                    itheta = ff_opus_rc_dec_uint(rc, (qn + 1) as u32) as i32;
                } else {
                    itheta = ff_opus_rc_dec_uint_tri(rc, qn) as i32;
                }
                itheta = itheta * 16384 / qn;
            }
        } else if stereo {
            if quant {
                inv = if st.apply_phase_inv != 0 && itheta > 8192 { 1 } else { 0 };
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
                inv = if b > 2 << 3 && st.remaining2 > 2 << 3 {
                    ff_opus_rc_dec_log(rc, 2) as i32
                } else {
                    0
                };
                inv = if st.apply_phase_inv != 0 { inv } else { 0 };
            }
            itheta = 0;
        }
        let qalloc = opus_rc_tell_frac(rc) as i32 - tell as i32;
        b -= qalloc;

        let orig_fill = fill;
        let mut delta;
        if itheta == 0 {
            imid = 32767;
            iside = 0;
            fill = av_zero_extend(fill, blocks as u32);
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
                    sign = ff_opus_rc_get_raw(rc, 1) as i32;
                }
            }
            let sign = 1 - 2 * sign;
            cm = quant_band_template(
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
            let mut next_lowband2: Option<usize> = None;
            let next_lowband_out1: Option<usize>;
            let next_level: i32;

            if b0 > 1 && !stereo && (itheta & 0x3fff) != 0 {
                if itheta > 8192 {
                    delta -= delta >> (4 - duration);
                } else {
                    delta = 0.min(delta + ((n as i32) << 3 >> (5 - duration)));
                }
            }
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            st.remaining2 -= qalloc;

            if lowband_off.is_some() && !stereo {
                next_lowband2 = Some(lowband_off.unwrap() + n);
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
                cm = quant_band_template(
                    mem, pvq, rc, st, band, x_off, None, n, mbits, blocks, lowband_off,
                    duration, next_lowband_out1, next_level,
                    if stereo { 1.0 } else { gain * mid },
                    lowband_scratch, fill, quant,
                );
                rebalance = mbits - (rebalance - st.remaining2);
                if rebalance > 3 << 3 && itheta != 0 {
                    sbits += rebalance - (3 << 3);
                }
                let cmt = quant_band_template(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks, quant,
                );
                let shift = ((b0 >> 1) & (i32::from(stereo) - 1)).clamp(0, 31) as u32;
                cm |= cmt << shift;
            } else {
                cm = quant_band_template(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks, quant,
                );
                let shift = ((b0 >> 1) & (i32::from(stereo) - 1)).clamp(0, 31) as u32;
                cm <<= shift;
                rebalance = sbits - (rebalance - st.remaining2);
                if rebalance > 3 << 3 && itheta != 16384 {
                    mbits += rebalance - (3 << 3);
                }
                cm |= quant_band_template(
                    mem, pvq, rc, st, band, x_off, None, n, mbits, blocks, lowband_off,
                    duration, next_lowband_out1, next_level,
                    if stereo { 1.0 } else { gain * mid },
                    lowband_scratch, fill, quant,
                );
            }
        }
    } else {
        let mut q = celt_bits2pulses(cache, b);
        let mut curr_bits = celt_pulses2bits(cache, q);
        st.remaining2 -= curr_bits as i32;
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
            cm = if quant {
                celt_alg_quant(mem, x_off, pvq, rc, n, k, st.spread, blocks, gain)
            } else {
                celt_alg_unquant(mem, x_off, pvq, rc, n, k, st.spread, blocks, gain)
            };
        } else {
            let cm_mask = (1u32 << blocks) - 1;
            fill &= cm_mask;
            if fill != 0 {
                if lowband_off.is_none() {
                    for i in 0..n {
                        mem[x_off + i] = (celt_rng_st(st) as i32 >> 20) as f32;
                    }
                    cm = cm_mask;
                } else {
                    let lo = lowband_off.unwrap();
                    for i in 0..n {
                        mem[x_off + i] = mem[lo + i]
                            + if (celt_rng_st(st) & 0x8000) != 0 {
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
        n_b = n_b0;
        blocks = b0 as usize;
        for _ in 0..time_divide {
            blocks >>= 1;
            n_b <<= 1;
            cm |= cm >> blocks;
            celt_haar1(mem, x_off, n_b, blocks as i32);
        }
        for k in 0..recombine {
            cm = u32::from(ff_celt_bit_deinterleave[cm as usize]);
            celt_haar1(mem, x_off, n0 as i32 >> k, 1 << k);
        }
        blocks <<= recombine;
        if let Some(lo) = lowband_out_off {
            let n = (n0 as f32).sqrt();
            for i in 0..n0 {
                mem[lo + i] = n * mem[x_off + i];
            }
        }
        cm = av_zero_extend(cm, blocks as u32);
    }

    cm
}

/// `pvq_encode_band()` (`quant = 1`).
#[allow(clippy::too_many_arguments)]
pub fn quant_band_enc(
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
    lowband: Option<usize>,
    duration: i32,
    lowband_out: Option<usize>,
    level: i32,
    gain: f32,
    lowband_scratch: usize,
    fill: u32,
) -> u32 {
    quant_band_template(
        mem, pvq, rc, st, band, x_off, y_off, n, b, blocks, lowband, duration, lowband_out,
        level, gain, lowband_scratch, fill, true,
    )
}

/// `pvq_decode_band()` (`quant = 0`).
#[allow(clippy::too_many_arguments)]
pub fn quant_band_dec(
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
    lowband: Option<usize>,
    duration: i32,
    lowband_out: Option<usize>,
    level: i32,
    gain: f32,
    lowband_scratch: usize,
    fill: u32,
) -> u32 {
    quant_band_template(
        mem, pvq, rc, st, band, x_off, y_off, n, b, blocks, lowband, duration, lowband_out,
        level, gain, lowband_scratch, fill, false,
    )
}

/// `ff_celt_pvq_init()` (pvq.c).
pub fn ff_celt_pvq_init(pvq: &mut Option<Box<CeltPVQ>>, encode: bool) -> i32 {
    let mut s = Box::new(CeltPVQ::default());
    s.quant_band = if encode { quant_band_enc } else { quant_band_dec };
    *pvq = Some(s);
    0
}

/// `ff_celt_pvq_uninit()` (pvq.c).
pub fn ff_celt_pvq_uninit(pvq: &mut Option<Box<CeltPVQ>>) {
    *pvq = None;
}

/// `celt_rng()` on the `QuantState` (the C reads `f->seed`).
#[inline]
fn celt_rng_st(st: &mut QuantState) -> u32 {
    st.seed = 1664525u32.wrapping_mul(st.seed).wrapping_add(1013904223);
    st.seed
}

// __PART3_END__


// ---------------------------------------------------------------------------
// CELT bit allocation (celt.c `ff_celt_bitalloc`), encode + decode.
// ---------------------------------------------------------------------------

/// `NORMC(bits)` = `((bits) << (f->channels - 1) << f->size) >> 2`.
#[inline]
fn normc(bits: i32, channels: i32, size: i32) -> i32 {
    (bits << (channels - 1) << size) >> 2
}

/// `ff_celt_bitalloc()` (celt.c).
#[allow(clippy::too_many_arguments)]
pub fn ff_celt_bitalloc(f: &mut CeltFrame, rc: &mut OpusRangeCoder, encode: bool) {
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
    if opus_rc_tell(rc) + 4 <= f.framebits as u32 {
        if encode {
            ff_opus_rc_enc_cdf(rc, f.spread as i32, &ff_celt_model_spread);
        } else {
            f.spread = match ff_opus_rc_dec_cdf(rc, &ff_celt_model_spread) {
                0 => CeltSpread::None,
                1 => CeltSpread::Light,
                2 => CeltSpread::Normal,
                _ => CeltSpread::Aggressive,
            };
        }
    } else {
        f.spread = CeltSpread::Normal;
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
    for i in f.start_band as usize..f.end_band as usize {
        let quanta = i32::from(ff_celt_freq_range[i]) << (f.channels - 1) << f.size;
        let mut b_dynalloc = dynalloc;
        let mut boost_amount = f.alloc_boost[i];
        let quanta = (quanta << 3).min((6 << 3).max(quanta));

        while (opus_rc_tell_frac(rc) + (b_dynalloc << 3) as u32) < tbits_8ths as u32
            && boost[i] < f.caps[i]
        {
            let is_boost;
            if encode {
                is_boost = boost_amount;
                boost_amount -= 1;
                ff_opus_rc_enc_log(rc, is_boost, b_dynalloc as u32);
            } else {
                is_boost = ff_opus_rc_dec_log(rc, b_dynalloc as u32) as i32;
            }
            if is_boost == 0 {
                break;
            }
            boost[i] += quanta;
            tbits_8ths -= quanta;
            b_dynalloc = 1;
        }
        if boost[i] != 0 {
            dynalloc = (dynalloc - 1).max(2);
        }
    }

    // Allocation trim
    if !encode {
        f.alloc_trim = 5;
    }
    if (opus_rc_tell_frac(rc) + (6 << 3) as u32) <= tbits_8ths as u32 {
        if encode {
            ff_opus_rc_enc_cdf(rc, f.alloc_trim, &ff_celt_model_alloc_trim);
        } else {
            f.alloc_trim = ff_opus_rc_dec_cdf(rc, &ff_celt_model_alloc_trim) as i32;
        }
    }

    // Anti-collapse bit reservation
    tbits_8ths = (f.framebits << 3) - opus_rc_tell_frac(rc) as i32 - 1;
    f.anticollapse_needed = 0;
    if f.transient != 0 && f.size >= 2 && tbits_8ths >= ((f.size + 2) << 3) {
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
    for i in f.start_band as usize..f.end_band as usize {
        let trim = f.alloc_trim - 5 - f.size;
        let band = i32::from(ff_celt_freq_range[i]) * (f.end_band - i as i32 - 1);
        let duration = f.size + 3;
        let scale = duration + f.channels - 1;
        threshold[i] = (3 * i32::from(ff_celt_freq_range[i]) << duration >> 4)
            .max(f.channels << 3);
        trim_offset[i] = trim * (band << scale) >> 6;
        if i32::from(ff_celt_freq_range[i]) << f.size == 1 {
            trim_offset[i] -= f.channels << 3;
        }
    }

    // Bisection
    let mut low = 1i32;
    let mut high = CELT_VECTORS - 1;
    while low <= high {
        let center = (low + high) >> 1;
        let mut done = 0i32;
        let mut total = 0i32;
        for i in (f.start_band as usize..f.end_band as usize).rev() {
            let mut bandbits = normc(
                i32::from(ff_celt_freq_range[i]) * i32::from(ff_celt_static_alloc[center as usize][i]),
                f.channels,
                f.size,
            );
            if bandbits != 0 {
                bandbits = (bandbits + trim_offset[i]).max(0);
            }
            bandbits += boost[i];
            if bandbits >= threshold[i] || done != 0 {
                done = 1;
                total += bandbits.min(f.caps[i]);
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
    high = low - 1;
    low -= 1;

    // Bisection
    for i in f.start_band as usize..f.end_band as usize {
        bits1[i] = normc(
            i32::from(ff_celt_freq_range[i]) * i32::from(ff_celt_static_alloc[low as usize][i]),
            f.channels,
            f.size,
        );
        bits2[i] = if high >= CELT_VECTORS {
            f.caps[i]
        } else {
            normc(
                i32::from(ff_celt_freq_range[i])
                    * i32::from(ff_celt_static_alloc[high as usize][i]),
                f.channels,
                f.size,
            )
        };
        if bits1[i] != 0 {
            bits1[i] = (bits1[i] + trim_offset[i]).max(0);
        }
        if bits2[i] != 0 {
            bits2[i] = (bits2[i] + trim_offset[i]).max(0);
        }
        if low != 0 {
            bits1[i] += boost[i];
        }
        bits2[i] += boost[i];
        if boost[i] != 0 {
            skip_startband = i as i32;
        }
        bits2[i] = (bits2[i] - bits1[i]).max(0);
    }

    // Bisection
    low = 0;
    high = 1 << CELT_ALLOC_STEPS;
    for _ in 0..CELT_ALLOC_STEPS {
        let center = (low + high) >> 1;
        let mut done = 0i32;
        let mut total = 0i32;
        for j in (f.start_band as usize..f.end_band as usize).rev() {
            let bandbits = bits1[j] + (center * bits2[j] >> CELT_ALLOC_STEPS);
            if bandbits >= threshold[j] || done != 0 {
                done = 1;
                total += bandbits.min(f.caps[j]);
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
    let mut done = 0i32;
    let mut total = 0i32;
    for i in (f.start_band as usize..f.end_band as usize).rev() {
        let mut bandbits = bits1[i] + (low * bits2[i] >> CELT_ALLOC_STEPS);
        if bandbits >= threshold[i] || done != 0 {
            done = 1;
        } else {
            bandbits = if bandbits >= f.channels << 3 {
                f.channels << 3
            } else {
                0
            };
        }
        bandbits = bandbits.min(f.caps[i]);
        f.pulses[i] = bandbits;
        total += bandbits;
    }

    // Band skipping
    f.coded_bands = f.end_band;
    loop {
        let j = f.coded_bands - 1;
        if j == skip_startband {
            tbits_8ths += skip_bit;
            break;
        }
        let mut remaining = tbits_8ths - total;
        let bandbits = remaining
            / (i32::from(ff_celt_freq_bands[(j + 1) as usize])
                - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        remaining -= bandbits
            * (i32::from(ff_celt_freq_bands[(j + 1) as usize])
                - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        let mut allocation = f.pulses[j as usize]
            + bandbits * i32::from(ff_celt_freq_range[j as usize]);
        allocation += (remaining
            - (i32::from(ff_celt_freq_bands[j as usize])
                - i32::from(ff_celt_freq_bands[f.start_band as usize])))
        .max(0);
        if allocation >= threshold[j as usize].max((f.channels + 1) << 3) {
            let do_not_skip;
            if encode {
                do_not_skip = i32::from(f.coded_bands <= f.skip_band_floor);
                ff_opus_rc_enc_log(rc, do_not_skip, 1);
            } else {
                do_not_skip = ff_opus_rc_dec_log(rc, 1) as i32;
            }
            if do_not_skip != 0 {
                break;
            }
            total += 1 << 3;
            allocation -= 1 << 3;
        }
        total -= f.pulses[j as usize];
        if intensitystereo_bit != 0 {
            total -= intensitystereo_bit;
            intensitystereo_bit = i32::from(ff_celt_log2_frac[(j - f.start_band) as usize]);
            total += intensitystereo_bit;
        }
        f.pulses[j as usize] = if allocation >= f.channels << 3 {
            f.channels << 3
        } else {
            0
        };
        total += f.pulses[j as usize];
        f.coded_bands -= 1;
    }

    // IS start band
    if encode {
        if intensitystereo_bit != 0 {
            f.intensity_stereo = f.intensity_stereo.min(f.coded_bands);
            ff_opus_rc_enc_uint(
                rc,
                f.intensity_stereo as u32,
                (f.coded_bands + 1 - f.start_band) as u32,
            );
        }
    } else {
        f.intensity_stereo = 0;
        f.dual_stereo = 0;
        if intensitystereo_bit != 0 {
            f.intensity_stereo = f.start_band
                + ff_opus_rc_dec_uint(
                    rc,
                    (f.coded_bands + 1 - f.start_band) as u32,
                ) as i32;
        }
    }

    // DS flag
    if f.intensity_stereo <= f.start_band {
        tbits_8ths += dualstereo_bit;
    } else if dualstereo_bit != 0 {
        if encode {
            ff_opus_rc_enc_log(rc, f.dual_stereo, 1);
        } else {
            f.dual_stereo = ff_opus_rc_dec_log(rc, 1) as i32;
        }
    }

    // Supply the remaining bits in this frame to lower bands
    let mut remaining = tbits_8ths - total;
    let bandbits = remaining
        / (i32::from(ff_celt_freq_bands[f.coded_bands as usize])
            - i32::from(ff_celt_freq_bands[f.start_band as usize]));
    remaining -= bandbits
        * (i32::from(ff_celt_freq_bands[f.coded_bands as usize])
            - i32::from(ff_celt_freq_bands[f.start_band as usize]));
    for i in f.start_band as usize..f.coded_bands as usize {
        let bits = remaining.min(i32::from(ff_celt_freq_range[i]));
        f.pulses[i] += bits + bandbits * i32::from(ff_celt_freq_range[i]);
        remaining -= bits;
    }

    // Finally determine the allocation
    for i in f.start_band as usize..f.coded_bands as usize {
        let n = i32::from(ff_celt_freq_range[i]) << f.size;
        let prev_extra = extrabits;
        f.pulses[i] += extrabits;
        if n > 1 {
            let dof = n * f.channels
                + i32::from(f.channels == 2 && n > 2 && f.dual_stereo == 0 && (i as i32) < f.intensity_stereo);
            let temp = dof * (i32::from(ff_celt_log_freq_range[i]) + (f.size << 3));
            let mut offset = (temp >> 1) - dof * CELT_FINE_OFFSET;
            if n == 2 {
                offset += dof << 1;
            }
            if f.pulses[i] + offset < 2 * (dof << 3) {
                offset += temp >> 2;
            } else if f.pulses[i] + offset < 3 * (dof << 3) {
                offset += temp >> 3;
            }
            let fine_bits = (f.pulses[i] + offset + (dof << 2)) / (dof << 3);
            let mut max_bits = ((f.pulses[i] >> 3) >> (f.channels - 1)).min(CELT_MAX_FINE_BITS);
            max_bits = max_bits.max(0);
            f.fine_bits[i] = av_clip(fine_bits, 0, max_bits);
            f.fine_priority[i] =
                i32::from(f.fine_bits[i] * (dof << 3) >= f.pulses[i] + offset);
            f.pulses[i] -= f.fine_bits[i] << (f.channels - 1) << 3;
        } else {
            extrabits = (f.pulses[i] - (f.channels << 3)).max(0);
            f.pulses[i] -= extrabits;
            f.fine_bits[i] = 0;
            f.fine_priority[i] = 1;
        }
        if extrabits > 0 {
            let fineextra = ((extrabits >> (f.channels + 2)) as i32)
                .min(CELT_MAX_FINE_BITS - f.fine_bits[i]);
            f.fine_bits[i] += fineextra;
            let fineextra = fineextra << (f.channels + 2);
            f.fine_priority[i] = i32::from(fineextra >= extrabits - prev_extra);
            extrabits -= fineextra;
        }
    }
    f.remaining = extrabits;

    // skipped bands dedicate all of their bits for fine energy
    let mut i = f.coded_bands as usize;
    while i < f.end_band as usize {
        f.fine_bits[i] = f.pulses[i] >> (f.channels - 1) >> 3;
        f.pulses[i] = 0;
        f.fine_priority[i] = i32::from(f.fine_bits[i] < 1);
        i += 1;
    }
}

// __PART4_END__


// ---------------------------------------------------------------------------
// Psychoacoustic model (enc_psy.c) - 1:1 transcription.
// ---------------------------------------------------------------------------

/// `FFMIN` for ints.
#[inline]
#[must_use]
pub fn ffmin_i(a: i32, b: i32) -> i32 {
    if a > b { b } else { a }
}
/// `FFMAX` for ints.
#[inline]
#[must_use]
pub fn ffmax_i(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `pvq_band_cost()` (enc_psy.c, static).
#[allow(clippy::too_many_arguments)]
fn pvq_band_cost(
    pvq: &mut CeltPVQ,
    f: &mut CeltFrame,
    rc: &mut OpusRangeCoder,
    band: usize,
    bits: &mut f32,
    lambda: f32,
) -> f32 {
    let mut b = 0i32;
    let cm = [(1u32 << f.blocks) - 1, (1u32 << f.blocks) - 1];
    let band_size = (i32::from(ff_celt_freq_range[band]) << f.size) as usize;
    let mut arena = [0f32; PVQ_LEN];
    let x_orig_off = (i32::from(ff_celt_freq_bands[band]) << f.size) as usize;
    let checkpoint = RcCheckpoint::spawn(rc);

    // memcpy(X, X_orig, band_size*sizeof(float))
    arena[PVQ_X..PVQ_X + band_size]
        .copy_from_slice(&f.block[0].coeffs[x_orig_off..x_orig_off + band_size]);
    let dual = f.channels == 2;
    if dual {
        arena[PVQ_Y..PVQ_Y + band_size]
            .copy_from_slice(&f.block[1].coeffs[x_orig_off..x_orig_off + band_size]);
    }

    f.remaining2 = ((f.framebits << 3) - f.anticollapse_needed) - opus_rc_tell_frac(rc) as i32 - 1;
    if band as i32 <= f.coded_bands - 1 {
        let curr_balance = f.remaining / ffmin_i(3, f.coded_bands - band as i32);
        b = av_clip_uintp2(
            ffmin_i(f.remaining2 + 1, f.pulses[band] + curr_balance),
            14,
        );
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
    let qb = pvq.quant_band;
    if f.dual_stereo != 0 {
        qb(
            &mut arena, pvq, rc, &mut st, band, PVQ_X, None, band_size, b / 2,
            f.blocks as usize, None, f.size, Some(PVQ_N1), 0, 1.0, PVQ_SCR, cm[0],
        );
        qb(
            &mut arena, pvq, rc, &mut st, band, PVQ_Y, None, band_size, b / 2,
            f.blocks as usize, None, f.size, Some(PVQ_N2), 0, 1.0, PVQ_SCR, cm[1],
        );
    } else {
        let y_off = if dual { Some(PVQ_Y) } else { None };
        qb(
            &mut arena, pvq, rc, &mut st, band, PVQ_X, y_off, band_size, b,
            f.blocks as usize, None, f.size, Some(PVQ_N1), 0, 1.0, PVQ_SCR,
            cm[0] | cm[1],
        );
    }
    // The C template writes f->remaining2 / f->seed through the frame pointer.
    f.remaining2 = st.remaining2;
    f.seed = st.seed;

    let mut err_x = 0.0f32;
    let mut err_y = 0.0f32;
    for i in 0..band_size {
        let dx = arena[PVQ_X + i] - f.block[0].coeffs[x_orig_off + i];
        err_x += dx * dx;
        if dual {
            let dy = arena[PVQ_Y + i] - f.block[1].coeffs[x_orig_off + i];
            err_y += dy * dy;
        }
    }
    let dist = err_x.sqrt() + err_y.sqrt();
    let cost = checkpoint.bits(rc) as f32 / 8.0f32;
    *bits += cost;
    checkpoint.rollback(rc);
    lambda * dist * cost
}

/// `step_collect_psy_metrics()` (enc_psy.c, static).
fn step_collect_psy_metrics(s: &mut OpusPsyContext, index: i32) {
    let mut silence = 0i32;
    let half_samples = opus_block_size(s.bsize_analysis);
    let step_samples = s.avctx.as_ref().expect("avctx").frame_size;
    let steps_per_half = half_samples / step_samples;
    let nb_channels = s.avctx.as_ref().expect("avctx").nb_channels;
    let mut st = s.steps[index as usize].take().expect("psy step");
    st.index = index;

    for ch in 0..nb_channels as usize {
        // memset(s->scratch, 0, sizeof(float) * (half_samples << 1))
        let nscratch = (half_samples << 1) as usize;
        for v in s.scratch.iter_mut().take(nscratch) {
            *v = 0.0;
        }
        for i in 1..=ffmin_i(steps_per_half, index + 1) {
            let offset = ((steps_per_half - i) * step_samples) as usize;
            // SAFETY: the caller keeps the FFBufQueue alive for the whole
            // OpusPsyContext lifetime (it is borrowed mutably only here).
            let q = unsafe { &mut *s.bufqueue.expect("bufqueue") };
            let cur = q.peek((index + 1 - i) as usize).expect("bufqueue entry");
            let n = cur.nb_samples as usize;
            let plane = &cur.planes[ch];
            s.scratch[offset..offset + n].copy_from_slice(&plane[..n]);
        }
        for i in 0..steps_per_half {
            // SAFETY: same queue lifetime guarantee as above.
            let avail = unsafe { (*s.bufqueue.expect("bufqueue")).available };
            if (index + 1 + i) as usize >= avail {
                break;
            }
            let offset = ((steps_per_half + i) * step_samples) as usize;
            // SAFETY: same queue lifetime guarantee as above.
            let q = unsafe { &mut *s.bufqueue.expect("bufqueue") };
            let cur = q.peek((index + 1 + i) as usize).expect("bufqueue entry");
            let n = cur.nb_samples as usize;
            let plane = &cur.planes[ch];
            s.scratch[offset..offset + n].copy_from_slice(&plane[..n]);
        }

        // s->dsp->vector_fmul(s->scratch, s->scratch, s->window[bsize], len)
        let len = (opus_block_size(s.bsize_analysis) << 1) as usize;
        let dsp = s.dsp.as_ref().expect("dsp");
        let vmul = dsp.vector_fmul;
        let win = s.window[s.bsize_analysis as usize].as_ref().expect("window");
        // in-place: snapshot src0 first (vector_fmul_c is element-wise)
        let src0 = s.scratch[..len].to_vec();
        vmul(&mut s.scratch[..len], &src0, &win[..len], len);

        // Snapshot the analysis window: mdct_run borrows `s` mutably.
        let mut scratch_src = [0f32; 2048];
        scratch_src.copy_from_slice(&s.scratch);
        s.mdct_run(
            s.bsize_analysis as usize,
            &mut st.coeffs[ch],
            &scratch_src,
            std::mem::size_of::<f32>() as isize,
        );

        for i in 0..CELT_MAX_BANDS {
            st.bands[ch][i] =
                i32::from(ff_celt_freq_bands[i]) << s.bsize_analysis;
        }
    }

    for ch in 0..nb_channels as usize {
        for i in 0..CELT_MAX_BANDS {
            let mut energy = 0.0f32;
            let mut dist_dev = 0.0f32;
            let range = (i32::from(ff_celt_freq_range[i]) << s.bsize_analysis) as usize;
            let off = st.bands[ch][i] as usize;
            for j in 0..range {
                let c = st.coeffs[ch][off + j];
                energy += c * c;
            }
            st.energy[ch][i] += energy.sqrt();
            silence |= i32::from(st.energy[ch][i] != 0.0);
            let avg_c_s = energy / range as f32;
            for j in 0..range {
                let c_s = st.coeffs[ch][off + j] * st.coeffs[ch][off + j];
                let d = avg_c_s - c_s;
                dist_dev += d * d;
            }
            st.tone[ch][i] += dist_dev.sqrt();
        }
    }

    st.silence = 1 - silence.min(1);

    if nb_channels > 1 {
        for i in 0..CELT_MAX_BANDS {
            let mut incompat = 0.0f32;
            let range = (i32::from(ff_celt_freq_range[i]) << s.bsize_analysis) as usize;
            let off = st.bands[0][i] as usize;
            for j in 0..range {
                let d = st.coeffs[0][off + j] - st.coeffs[1][off + j];
                incompat += d * d;
            }
            st.stereo[i] = incompat.sqrt();
        }
    }

    for ch in 0..nb_channels as usize {
        for i in 0..CELT_MAX_BANDS {
            let ex = &mut s.ex[ch][i];
            let mut bp_e = bessel_filter(&mut s.bfilter_lo[ch][i], st.energy[ch][i]);
            bp_e = bessel_filter(&mut s.bfilter_hi[ch][i], bp_e);
            bp_e *= bp_e;
            if bp_e > ex.excitation {
                st.change_amp[ch][i] = bp_e - ex.excitation;
                st.total_change += st.change_amp[ch][i];
                ex.excitation = bp_e;
                ex.excitation_init = bp_e;
                ex.excitation_dist = 0.0;
            }
            if ex.excitation > 0.0f32 {
                ex.excitation -= av_clipf(
                    1.0f32 / ex.excitation_dist.exp(),
                    ex.excitation_init / 20.0f32,
                    ex.excitation_init / 1.09f32,
                );
                ex.excitation = ffmax(ex.excitation, 0.0f32);
                ex.excitation_dist += 1.0f32;
            }
        }
    }

    s.steps[index as usize] = Some(st);
}

/// `search_for_change_points()` (enc_psy.c, static).
#[allow(clippy::too_many_arguments)]
fn search_for_change_points(
    s: &mut OpusPsyContext,
    tgt_change: f32,
    offset_s: i32,
    offset_e: i32,
    resolution: i32,
    level: i32,
) {
    let _ = level;
    let mut c_change = 0.0f32;
    if (offset_e - offset_s) <= resolution {
        return;
    }
    let mut i = offset_s;
    while i < offset_e {
        c_change += s.steps[i as usize].as_ref().expect("step").total_change;
        if c_change > tgt_change {
            break;
        }
        i += 1;
    }
    if i == offset_e {
        return;
    }
    search_for_change_points(s, tgt_change / 2.0f32, offset_s, i, resolution, level + 1);
    s.inflection_points[s.inflection_points_count as usize] = i;
    s.inflection_points_count += 1;
    search_for_change_points(s, tgt_change / 2.0f32, i + 1, offset_e, resolution, level + 1);
}

/// `flush_silent_frames()` (enc_psy.c, static).
fn flush_silent_frames(s: &mut OpusPsyContext) -> i32 {
    let step_samples = s.avctx.as_ref().expect("avctx").frame_size;
    let mut silent_frames = 0i32;
    while silent_frames < s.buffered_steps {
        if s.steps[silent_frames as usize].as_ref().expect("step").silence == 0 {
            break;
        }
        silent_frames += 1;
    }
    silent_frames -= 1;
    if silent_frames < 0 {
        return 0;
    }
    let mut fsize = CELT_BLOCK_NB as i32 - 1; // CELT_BLOCK_960
    while fsize > 0 {
        // CELT_BLOCK_120 == 0
        let packet_samples = opus_block_size(fsize);
        let steps_per_packet = packet_samples / step_samples;
        if steps_per_packet < 1 || silent_frames < steps_per_packet {
            fsize -= 1;
            continue;
        }
        s.p.frames = ffmin_i(
            silent_frames / steps_per_packet,
            (48 * CELT_SHORT_BLOCKSIZE) / packet_samples,
        );
        s.p.framesize = fsize;
        return 1;
    }
    0
}

/// `psy_output_groups()` (enc_psy.c, static).
fn psy_output_groups(s: &mut OpusPsyContext) {
    let avctx = s.avctx.as_ref().expect("avctx");
    let options = s.options.as_ref().expect("options");
    let max_delay_samples =
        (options.max_delay_ms * avctx.sample_rate as f32 / 1000.0f32) as i32;
    let max_bsize = ffmin_i(opus_samples_to_block_size(max_delay_samples), CELT_BLOCK_NB as i32 - 1);

    s.p.mode = OpusMode::Celt;
    s.p.bandwidth = OpusBandwidth::Fullband;

    if s.steps[0].as_ref().expect("step").silence != 0 && flush_silent_frames(s) != 0 {
        return;
    }

    s.p.framesize = ffmin_i(max_bsize, CELT_BLOCK_NB as i32 - 1);
    s.p.frames = 1;
}

/// `ff_opus_psy_process()` (enc_psy.c).
pub fn ff_opus_psy_process(s: &mut OpusPsyContext, p: &mut OpusPacketInfo) -> i32 {
    let mut total_energy_change = 0.0f32;

    if s.buffered_steps < s.max_steps && s.eof == 0 {
        let awin = opus_block_size(s.bsize_analysis) / s.avctx.as_ref().expect("avctx").frame_size;
        s.steps_to_process += 1;
        if s.steps_to_process >= awin {
            step_collect_psy_metrics(s, s.buffered_steps - awin + 1);
            s.steps_to_process = 0;
        }
        s.buffered_steps += 1;
        if s.buffered_steps < s.max_steps {
            return 1;
        }
    }

    for i in 0..s.buffered_steps as usize {
        total_energy_change += s.steps[i].as_ref().expect("step").total_change;
    }

    search_for_change_points(
        s,
        total_energy_change / 2.0f32,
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

/// `ff_opus_psy_celt_frame_init()` (enc_psy.c).
pub fn ff_opus_psy_celt_frame_init(s: &mut OpusPsyContext, f: &mut CeltFrame, index: i32) {
    let mut neighbouring_points = 0i32;
    let mut start_offset = 0i32;
    let avctx = s.avctx.as_ref().expect("avctx");
    let steps_per_frame = opus_block_size(s.p.framesize) / avctx.frame_size;
    let step_offset = steps_per_frame * index;
    let mut silence = 1i32;

    f.start_band = if s.p.mode == OpusMode::Hybrid { 17 } else { 0 };
    f.end_band = i32::from(ff_celt_band_end[s.p.bandwidth as usize]);
    f.channels = avctx.nb_channels;
    f.size = s.p.framesize;

    for i in 0..steps_per_frame {
        silence &= s.steps[(index * steps_per_frame + i) as usize]
            .as_ref()
            .expect("step")
            .silence;
    }

    f.silence = silence;
    if f.silence != 0 {
        f.framebits = 16;
        f.intensity_stereo = f.end_band;
        return;
    }

    for i in 0..s.inflection_points_count {
        if s.inflection_points[i as usize] >= step_offset {
            start_offset = i;
            break;
        }
    }

    let mut i = start_offset;
    while i < ffmin_i(steps_per_frame, s.inflection_points_count - start_offset) {
        if s.inflection_points[i as usize] < (step_offset + steps_per_frame) {
            neighbouring_points += 1;
        }
        i += 1;
    }

    f.transient = i32::from(neighbouring_points > 0);
    f.blocks = if f.transient != 0 {
        opus_block_size(s.p.framesize) / CELT_OVERLAP as i32
    } else {
        1
    };

    f.pfilter = 0;
    f.pf_gain = 0.5f32;
    f.pf_octave = 2;
    f.pf_period = 1;
    f.pf_tapset = 2;

    f.tf_select = 0;
    f.anticollapse = 1;
    f.alloc_trim = 5;
    f.skip_band_floor = f.end_band;
    f.intensity_stereo = f.end_band;
    f.dual_stereo = 0;
    f.spread = CeltSpread::Normal;
    f.tf_change = [0; CELT_MAX_BANDS];
    f.alloc_boost = [0; CELT_MAX_BANDS];
}

/// `celt_gauge_psy_weight()` (enc_psy.c, static).
fn celt_gauge_psy_weight(s: &mut OpusPsyContext, start_idx: usize, f_out: &mut CeltFrame) {
    let avctx = s.avctx.as_ref().expect("avctx");
    let frame_size = opus_block_size(s.p.framesize);
    let steps_per_frame = frame_size / avctx.frame_size;
    let mut rate;
    let frame_bits = 0.0f32;
    let mut tonal = 0.0f32;
    let mut band_score = [0.0f32; CELT_MAX_BANDS];
    let mut max_score = 1.0f32;

    for i in 0..CELT_MAX_BANDS {
        let mut weight = 0.0f32;
        let mut tonal_contrib = 0.0f32;
        for f in 0..steps_per_frame as usize {
            let st = s.steps[start_idx + f].as_ref().expect("step");
            weight = st.stereo[i];
            for ch in 0..avctx.nb_channels as usize {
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
    }

    tonal /= 1333136.0f32;
    f_out.spread = match av_clip_uintp2(lrintf(tonal) as i32, 2) {
        0 => CeltSpread::None,
        1 => CeltSpread::Light,
        2 => CeltSpread::Normal,
        _ => CeltSpread::Aggressive,
    };

    rate = avctx.bit_rate as f32 + frame_bits * frame_size as f32 * 16.0f32;
    rate *= s.lambda;
    rate /= (avctx.sample_rate / frame_size) as f32;

    f_out.framebits = lrintf(rate) as i32;
    f_out.framebits = ffmin_i(f_out.framebits, OPUS_MAX_FRAME_SIZE * 8);
    f_out.framebits = ((f_out.framebits + 7) & !7) as i32;
}

/// `bands_dist()` (enc_psy.c, static).
fn bands_dist(s: &mut OpusPsyContext, f: &mut CeltFrame, total_dist: &mut f32) -> i32 {
    let mut tdist = 0i32;
    let mut dump = OpusRangeCoder::default();
    let mut pvq = f.pvq.take().expect("pvq");
    ff_opus_rc_enc_init(&mut dump);
    ff_celt_bitalloc(f, &mut dump, true);
    for i in 0..CELT_MAX_BANDS {
        let mut bits = 0.0f32;
        let dist = pvq_band_cost(&mut pvq, f, &mut dump, i, &mut bits, s.lambda);
        // C: int tdist; tdist += dist;  (float sum truncated to int each step)
        tdist = (tdist as f32 + dist) as i32;
    }
    *total_dist = tdist as f32;
    f.pvq = Some(pvq);
    0
}

/// `celt_search_for_dual_stereo()` (enc_psy.c, static).
fn celt_search_for_dual_stereo(s: &mut OpusPsyContext, f: &mut CeltFrame) {
    let mut td1 = 0.0f32;
    let mut td2 = 0.0f32;
    f.dual_stereo = 0;
    if s.avctx.as_ref().expect("avctx").nb_channels < 2 {
        return;
    }
    bands_dist(s, f, &mut td1);
    f.dual_stereo = 1;
    bands_dist(s, f, &mut td2);
    f.dual_stereo = i32::from(td2 < td1);
    s.dual_stereo_used += i64::from(td2 < td1);
}

/// `celt_search_for_intensity()` (enc_psy.c, static).
fn celt_search_for_intensity(s: &mut OpusPsyContext, f: &mut CeltFrame) {
    let mut best_band = CELT_MAX_BANDS as i32 - 1;
    let mut best_dist = f32::MAX;
    let end_band = 0.0f32;

    if s.avctx.as_ref().expect("avctx").nb_channels < 2 {
        return;
    }

    let mut i = f.end_band;
    while (i as f32) >= end_band {
        f.intensity_stereo = i;
        let mut dist = 0.0f32;
        bands_dist(s, f, &mut dist);
        if best_dist > dist {
            best_dist = dist;
            best_band = i;
        }
        i -= 1;
    }

    f.intensity_stereo = best_band;
    s.avg_is_band = (s.avg_is_band + f.intensity_stereo as f32) / 2.0f32;
}

/// `celt_search_for_tf()` (enc_psy.c, static).
fn celt_search_for_tf(s: &mut OpusPsyContext, start_idx: usize, f: &mut CeltFrame) -> i32 {
    let mut config = [[0i32; CELT_MAX_BANDS]; 2];
    let avctx = s.avctx.as_ref().expect("avctx");
    let steps_per_frame = opus_block_size(f.size) / avctx.frame_size;
    let mut score = [0.0f32; 2];

    for cway in 0..2 {
        let mut mag = [0i32; 2];
        let base = if f.transient != 0 { 120 } else { 960 };
        for i in 0..2 {
            let c = ff_celt_tf_select[f.size as usize][f.transient as usize][cway][i];
            mag[i] = if c < 0 {
                base >> ffabs(i32::from(c))
            } else {
                base << ffabs(i32::from(c))
            };
        }
        for i in 0..CELT_MAX_BANDS {
            let mut iscore0 = 0.0f32;
            let mut iscore1 = 0.0f32;
            for j in 0..steps_per_frame as usize {
                let st = s.steps[start_idx + j].as_ref().expect("step");
                for k in 0..avctx.nb_channels as usize {
                    let t = st.tone[k][i] * st.change_amp[k][i];
                    iscore0 += t / mag[0] as f32;
                    iscore1 += t / mag[1] as f32;
                }
            }
            config[cway][i] = i32::from(ffabs_f(iscore0 - 1.0f32) < ffabs_f(iscore1 - 1.0f32));
            score[cway] += if config[cway][i] != 0 { iscore1 } else { iscore0 };
        }
    }

    f.tf_select = i32::from(score[0] < score[1]);
    f.tf_change = config[f.tf_select as usize];
    0
}

/// `FFABS` for floats.
#[inline]
#[must_use]
pub fn ffabs_f(x: f32) -> f32 {
    x.abs()
}

/// `ff_opus_psy_celt_frame_process()` (enc_psy.c).
pub fn ff_opus_psy_celt_frame_process(s: &mut OpusPsyContext, f: &mut CeltFrame, index: i32) -> i32 {
    let start_transient_flag = f.transient;
    let avctx = s.avctx.as_ref().expect("avctx");
    let steps_per_frame = opus_block_size(s.p.framesize) / avctx.frame_size;
    let start_idx = (index * steps_per_frame) as usize;

    if f.silence != 0 {
        return 0;
    }

    celt_gauge_psy_weight(s, start_idx, f);
    celt_search_for_intensity(s, f);
    celt_search_for_dual_stereo(s, f);
    celt_search_for_tf(s, start_idx, f);

    if f.transient != start_transient_flag {
        f.blocks = if f.transient != 0 {
            opus_block_size(s.p.framesize) / CELT_OVERLAP as i32
        } else {
            1
        };
        return 1;
    }
    0
}

/// `ff_opus_psy_postencode_update()` (enc_psy.c).
pub fn ff_opus_psy_postencode_update(s: &mut OpusPsyContext, f: &[CeltFrame]) {
    let avctx = s.avctx.as_ref().expect("avctx");
    let frame_size = opus_block_size(s.p.framesize);
    let steps_out = s.p.frames * (frame_size / avctx.frame_size);
    let max_steps = s.max_steps as usize;

    for i in 0..steps_out as usize {
        if let Some(st) = s.steps[i].as_mut() {
            **st = OpusPsyStep::default();
        }
    }

    let mut tmp: Vec<Option<Box<OpusPsyStep>>> = Vec::with_capacity(max_steps);
    for i in 0..max_steps {
        tmp.push(s.steps[i].take());
    }
    for i in 0..max_steps {
        let i_new = i as i32 - steps_out;
        let dest = if i_new < 0 { max_steps as i32 + i_new } else { i_new } as usize;
        s.steps[dest] = tmp[i].take();
    }

    for i in steps_out as usize..s.buffered_steps as usize {
        if let Some(st) = s.steps[i].as_mut() {
            st.index -= steps_out;
        }
    }

    let ideal_fbits = (avctx.bit_rate / (avctx.sample_rate / frame_size) as i64) as f32;

    for i in 0..s.p.frames as usize {
        s.avg_is_band += f[i].intensity_stereo as f32;
        if f[i].silence == 0 && f[i].framebits > 0 {
            s.lambda *= ideal_fbits / f[i].framebits as f32;
        }
    }

    s.avg_is_band /= (s.p.frames + 1) as f32;

    s.steps_to_process = 0;
    s.buffered_steps = ffmax_i(s.buffered_steps - steps_out, 0);
    s.total_packets_out += s.p.frames as i64;
    s.inflection_points_count = 0;
}

/// `generate_window_func(WFUNC_SINE)` (libavfilter/window_func.h).
fn generate_window_sine(lut: &mut [f32]) {
    let n = lut.len();
    for (i, v) in lut.iter_mut().enumerate() {
        // C: sin(M_PI*n/(N-1)) - double sin, rounded to float.
        *v = (PI * i as f64 / (n - 1) as f64).sin() as f32;
    }
}

/// `ff_opus_psy_init()` (enc_psy.c).
pub fn ff_opus_psy_init(
    s: &mut OpusPsyContext,
    avctx: &PsyAvContext,
    bufqueue: &mut FFBufQueue,
    options: &OpusEncOptions,
) -> i32 {
    s.lambda = 1.0f32;
    s.options = Some(Box::new(*options));
    s.avctx = Some(Box::new(*avctx));
    s.bufqueue = Some(bufqueue as *mut FFBufQueue);
    let max_steps = (options.max_delay_ms * avctx.sample_rate as f32
        / (1000.0f32 * avctx.frame_size as f32))
        .ceil() as i32;
    s.max_steps = max_steps;

    s.bsize_analysis = CELT_BLOCK_NB as i32 - 1; // CELT_BLOCK_960
    s.avg_is_band = CELT_MAX_BANDS as f32 - 1.0;
    s.inflection_points_count = 0;

    s.inflection_points = vec![0i32; max_steps as usize];
    s.dsp = Some(Box::new(avpriv_float_dsp_alloc(avctx.flags & AV_CODEC_FLAG_BITEXACT)));

    let nb_channels = avctx.nb_channels;
    for ch in 0..nb_channels as usize {
        for i in 0..CELT_MAX_BANDS {
            bessel_init(&mut s.bfilter_hi[ch][i], 1.0f32, 19.0f32, 100.0f32, 1);
            bessel_init(&mut s.bfilter_lo[ch][i], 1.0f32, 20.0f32, 100.0f32, 0);
        }
    }

    s.steps = (0..max_steps as usize)
        .map(|_| Some(Box::new(OpusPsyStep::default())))
        .collect();

    for i in 0..CELT_BLOCK_NB {
        let len = opus_block_size(i as i32);
        let scale = (68i32 << (CELT_BLOCK_NB as i32 - 1 - i as i32)) as f32;
        let mut window = vec![0f32; 2 * len as usize];
        generate_window_sine(&mut window);
        match av_tx_init::<f32>(
            TxKind::Mdct,
            false,
            15 << (i as i32 + 3),
            Some(f64::from(scale)),
            0,
        ) {
            Ok(h) => {
                s.window[i] = Some(window.into_boxed_slice());
                s.mdct[i] = Some(h);
            }
            Err(ret) => return ret,
        }
    }
    0
}

/// `ff_opus_psy_signal_eof()` (enc_psy.c).
pub fn ff_opus_psy_signal_eof(s: &mut OpusPsyContext) {
    s.eof = 1;
}

/// `ff_opus_psy_end()` (enc_psy.c).
///
/// The two `av_log(AV_LOG_INFO, ...)` diagnostics of the C function are not
/// emitted (they are logging-only); the state is released exactly as upstream.
pub fn ff_opus_psy_end(s: &mut OpusPsyContext) -> i32 {
    s.inflection_points.clear();
    s.dsp = None;
    for i in 0..CELT_BLOCK_NB {
        s.mdct[i] = None;
        s.window[i] = None;
    }
    s.steps.clear();
    0
}

// __PART5_END__
