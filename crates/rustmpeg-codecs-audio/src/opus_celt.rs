//! `libavcodec/opus/celt.c`, `dec_celt.c`, `dsp.c` and `celt.h` (release/9.1) -
//! the CELT layer of the Opus decoder.
//!
//! Only the decoder direction of the shared `ff_celt_quant_bands()` /
//! `ff_celt_bitalloc()` functions is ported (`encode` is always false), plus
//! the decoder-only postfilter, anti-collapse and deemphasis stages.
//!
//! Rust mapping notes:
//! * The C pointer walk over `CeltBlock.buf`/`coeffs` uses explicit indices.
//! * `AVTXContext`/`av_tx_fn` become [`rustmpeg_util::tx::TxHandle`]s; the
//!   inverse MDCTs are the same `AV_TX_FLOAT_MDCT` transforms with
//!   `scale = -1/32768`.
//! * Functions that C calls as `f(f, &f->block[i], ...)` take the frame's
//!   scalar fields separately so Rust can split the borrows.
//! * `ff_vector_fmul_window_c` is ported literally here: the shared util
//!   helper takes `dst` and `src0` as separate slices, but Opus calls it with
//!   both aliasing the same buffer.
//! * Functions that C calls as `f(f, &f->block[i], ...)` take the frame's
//!   scalar fields separately so Rust can split the borrows.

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

use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::float_dsp::{avpriv_float_dsp_alloc, AVFloatDSPContext};
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use rustmpeg_util::{av_clip, av_log2};

use crate::opus_pvq::{
    quant_band_decode, CeltPVQ, QuantState, QA_LEN, QA_N1, QA_N2, QA_SCR, QA_X, QA_Y,
};
use crate::opus_rc::{
    ff_opus_rc_dec_cdf, ff_opus_rc_dec_laplace, ff_opus_rc_dec_log, ff_opus_rc_dec_uint,
    ff_opus_rc_get_raw, opus_rc_tell, opus_rc_tell_frac, OpusRangeCoder,
};
use crate::opus_tables::{
    ff_celt_alpha_coef, ff_celt_beta_coef, ff_celt_coarse_energy_dist, ff_celt_freq_bands,
    ff_celt_freq_range, ff_celt_log2_frac, ff_celt_log_freq_range, ff_celt_mean_energy,
    ff_celt_model_alloc_trim, ff_celt_model_spread,
    ff_celt_model_tapset, ff_celt_postfilter_taps, ff_celt_static_alloc, ff_celt_static_caps,
    ff_celt_tf_select, ff_celt_window, ff_celt_window2, ff_opus_deemph_weights,
};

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
/// `CELT_ENERGY_SILENCE`.
pub const CELT_ENERGY_SILENCE: f32 = -28.0;
/// `CELT_POSTFILTER_MINPERIOD`.
pub const CELT_POSTFILTER_MINPERIOD: i32 = 15;

/// `enum CeltSpread`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CeltSpread {
    None,
    Light,
    #[default]
    Normal,
    Aggressive,
}

/// `enum CeltBlockSize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CeltBlockSize {
    #[default]
    B120,
    B240,
    B480,
    B960,
}

/// `CeltBlock`.
#[derive(Clone)]
pub struct CeltBlock {
    pub energy: [f32; CELT_MAX_BANDS],
    pub lin_energy: [f32; CELT_MAX_BANDS],
    pub error_energy: [f32; CELT_MAX_BANDS],
    pub prev_energy: [[f32; CELT_MAX_BANDS]; 2],

    pub collapse_masks: [u8; CELT_MAX_BANDS],

    /// Buffer for MDCT output + postfilter.
    pub buf: [f32; 2048],
    pub coeffs: [f32; CELT_MAX_FRAME_SIZE],

    // Postfilter parameters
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

/// `CeltFrame` (decoder fields).
pub struct CeltFrame {
    pub tx: [Option<TxHandle<f32>>; 4],
    pub dsp: AVFloatDSPContext,
    pub block: [CeltBlock; 2],
    pub pvq: CeltPVQ,
    pub channels: i32,
    pub output_channels: i32,
    pub apply_phase_inv: bool,

    pub size: i32,
    pub start_band: i32,
    pub end_band: i32,
    pub coded_bands: i32,
    pub transient: bool,
    pub alloc_trim: i32,
    pub alloc_boost: [i32; CELT_MAX_BANDS],
    pub blocks: usize,
    pub blocksize: usize,
    pub silence: bool,
    pub anticollapse_needed: i32,
    pub anticollapse: i32,
    pub intensity_stereo: i32,
    pub dual_stereo: i32,
    pub flushed: bool,
    pub seed: u32,
    pub spread: CeltSpread,

    // Bit allocation
    pub framebits: i32,
    pub remaining: i32,
    pub remaining2: i32,
    pub caps: [i32; CELT_MAX_BANDS],
    pub fine_bits: [i32; CELT_MAX_BANDS],
    pub fine_priority: [i32; CELT_MAX_BANDS],
    pub pulses: [i32; CELT_MAX_BANDS],
    pub tf_change: [i32; CELT_MAX_BANDS],
}

impl CeltFrame {
    /// `ff_celt_init()`: allocate the frame state and the four inverse MDCTs.
    pub fn new(output_channels: i32, apply_phase_inv: bool) -> Result<Self, i32> {
        if output_channels != 1 && output_channels != 2 {
            return Err(-22); // AVERROR(EINVAL)
        }

        let mut tx: [Option<TxHandle<f32>>; 4] = std::array::from_fn(|_| None);
        for (i, slot) in tx.iter_mut().enumerate() {
            // av_tx_init(&tx[i], &fn, AV_TX_FLOAT_MDCT, 1, 15 << (i + 3),
            //            &scale, 0) with scale = -1.0f/32768
            let scale = -1.0f64 / 32768.0;
            let h = av_tx_init::<f32>(TxKind::Mdct, true, 15 << (i as i32 + 3), Some(scale), 0)?;
            *slot = Some(h);
        }

        let mut f = Self {
            tx,
            dsp: avpriv_float_dsp_alloc(0),
            block: [CeltBlock::default(), CeltBlock::default()],
            pvq: CeltPVQ::default(),
            channels: 0,
            output_channels,
            apply_phase_inv,
            size: 0,
            start_band: 0,
            end_band: 0,
            coded_bands: 0,
            transient: false,
            alloc_trim: 0,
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
            spread: CeltSpread::Normal,
            framebits: 0,
            remaining: 0,
            remaining2: 0,
            caps: [0; CELT_MAX_BANDS],
            fine_bits: [0; CELT_MAX_BANDS],
            fine_priority: [0; CELT_MAX_BANDS],
            pulses: [0; CELT_MAX_BANDS],
            tf_change: [0; CELT_MAX_BANDS],
        };
        f.flush();
        Ok(f)
    }

    /// `ff_celt_flush()`.
    pub fn flush(&mut self) {
        if self.flushed {
            return;
        }

        for block in &mut self.block {
            for j in 0..CELT_MAX_BANDS {
                block.prev_energy[0][j] = CELT_ENERGY_SILENCE;
                block.prev_energy[1][j] = CELT_ENERGY_SILENCE;
            }
            block.energy = [0.0; CELT_MAX_BANDS];
            block.buf = [0.0; 2048];
            block.pf_gains = [0.0; 3];
            block.pf_gains_old = [0.0; 3];
            block.pf_gains_new = [0.0; 3];
            block.emph_coeff = 0.0 / ff_opus_deemph_weights[0];
        }
        self.seed = 0;
        self.flushed = true;
    }
}

/// `celt_rng()`: the LCG used to fill collapsed bands.
#[inline]
pub fn celt_rng(st: &mut QuantState) -> u32 {
    st.seed = 1664525u32.wrapping_mul(st.seed).wrapping_add(1013904223);
    st.seed
}

/// `celt_renormalize_vector()` (celt.h).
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

/// `av_clip_uintp2()`.
#[inline]
#[must_use]
pub fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// `av_clipf()`.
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

// ---------------------------------------------------------------------------
// celt.c
// ---------------------------------------------------------------------------

/// `NORMC(bits)`: `bits << (channels - 1) << size >> 2`.
#[inline]
fn normc(bits: i32, channels: i32, size: i32) -> i32 {
    bits << (channels - 1) << size >> 2
}

/// `ff_celt_quant_bands()`: decode all CELT bands.
pub fn ff_celt_quant_bands(
    f: &mut CeltFrame,
    rc: &mut OpusRangeCoder,
    pvq: &mut CeltPVQ,
    st: &mut QuantState,
) {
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
            && (f.spread != CeltSpread::Aggressive || f.blocks > 1 || f.tf_change[iu] < 0)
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

        st.tf_change = f.tf_change[iu];
        st.intensity_stereo = f.intensity_stereo;
        st.remaining2 = f.remaining2;

        if f.dual_stereo != 0 {
            cm[0] = quant_band_decode(
                &mut mem,
                pvq,
                rc,
                st,
                iu,
                QA_X,
                None,
                band_size,
                b >> 1,
                f.blocks,
                norm_loc1,
                f.size,
                Some(QA_N1 + band_offset),
                0,
                1.0,
                QA_SCR,
                cm[0],
            );

            cm[1] = quant_band_decode(
                &mut mem,
                pvq,
                rc,
                st,
                iu,
                QA_Y,
                None,
                band_size,
                b >> 1,
                f.blocks,
                norm_loc2,
                f.size,
                Some(QA_N2 + band_offset),
                0,
                1.0,
                QA_SCR,
                cm[1],
            );
        } else {
            cm[0] = quant_band_decode(
                &mut mem,
                pvq,
                rc,
                st,
                iu,
                QA_X,
                if f.channels == 2 { Some(QA_Y) } else { None },
                band_size,
                b,
                f.blocks,
                norm_loc1,
                f.size,
                Some(QA_N1 + band_offset),
                0,
                1.0,
                QA_SCR,
                cm[0] | cm[1],
            );
            cm[1] = cm[0];
        }
        f.remaining2 = st.remaining2;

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

/// `ff_celt_bitalloc()`: decode the CELT bit allocation.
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
        f.spread = match ff_opus_rc_dec_cdf(rc, &ff_celt_model_spread) {
            0 => CeltSpread::None,
            1 => CeltSpread::Light,
            2 => CeltSpread::Normal,
            _ => CeltSpread::Aggressive,
        };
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
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        let mut quanta = i32::from(ff_celt_freq_range[iu]) << (f.channels - 1) << f.size;
        let mut b_dynalloc = dynalloc;
        quanta = (quanta << 3).min((6 << 3).max(quanta));

        while opus_rc_tell_frac(rc) as i32 + (b_dynalloc << 3) < tbits_8ths && boost[iu] < f.caps[iu]
        {
            let is_boost = ff_opus_rc_dec_log(rc, b_dynalloc as u32) as i32;

            if is_boost == 0 {
                break;
            }

            boost[iu] += quanta;
            tbits_8ths -= quanta;

            b_dynalloc = 1;
        }

        if boost[iu] != 0 {
            dynalloc = (dynalloc - 1).max(2);
        }
    }

    // Allocation trim
    f.alloc_trim = 5;
    if opus_rc_tell_frac(rc) as i32 + (6 << 3) <= tbits_8ths {
        f.alloc_trim = ff_opus_rc_dec_cdf(rc, &ff_celt_model_alloc_trim) as i32;
    }

    // Anti-collapse bit reservation
    tbits_8ths = (f.framebits << 3) - opus_rc_tell_frac(rc) as i32 - 1;
    f.anticollapse_needed = 0;
    if f.transient && f.size >= 2 && tbits_8ths >= (f.size + 2) << 3 {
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
        threshold[iu] = (3 * i32::from(ff_celt_freq_range[iu]) << duration >> 4)
            .max(f.channels << 3);

        trim_offset[iu] = trim * (band << scale) >> 6;

        if i32::from(ff_celt_freq_range[iu]) << f.size == 1 {
            trim_offset[iu] -= f.channels << 3;
        }
    }

    // Bisection
    let mut low = 1i32;
    let mut high = CELT_VECTORS - 1;
    while low <= high {
        let center = (low + high) >> 1;
        let mut done = 0;
        let mut total = 0i32;

        for i in (f.start_band..f.end_band).rev() {
            let iu = i as usize;
            let mut bandbits = normc(
                i32::from(ff_celt_freq_range[iu])
                    * i32::from(ff_celt_static_alloc[center as usize][iu]),
                f.channels,
                f.size,
            );

            if bandbits != 0 {
                bandbits = (bandbits + trim_offset[iu]).max(0);
            }
            bandbits += boost[iu];

            if bandbits >= threshold[iu] || done != 0 {
                done = 1;
                total += bandbits.min(f.caps[iu]);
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
            bits1[iu] = (bits1[iu] + trim_offset[iu]).max(0);
        }
        if bits2[iu] != 0 {
            bits2[iu] = (bits2[iu] + trim_offset[iu]).max(0);
        }

        if low != 0 {
            bits1[iu] += boost[iu];
        }
        bits2[iu] += boost[iu];

        if boost[iu] != 0 {
            skip_startband = i;
        }
        bits2[iu] = (bits2[iu] - bits1[iu]).max(0);
    }

    // Bisection
    low = 0;
    high = 1 << CELT_ALLOC_STEPS;
    for _ in 0..CELT_ALLOC_STEPS {
        let center = (low + high) >> 1;
        let mut done = 0;
        let mut total = 0i32;

        for j in (f.start_band..f.end_band).rev() {
            let ju = j as usize;
            let bandbits = bits1[ju] + (center * bits2[ju] >> CELT_ALLOC_STEPS);

            if bandbits >= threshold[ju] || done != 0 {
                done = 1;
                total += bandbits.min(f.caps[ju]);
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
    let mut done = 0;
    let mut total = 0i32;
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

        bandbits = bandbits.min(f.caps[iu]);
        f.pulses[iu] = bandbits;
        total += bandbits;
    }

    // Band skipping
    f.coded_bands = f.end_band;
    loop {
        let j = (f.coded_bands - 1) as usize;

        if f.coded_bands - 1 == skip_startband {
            // all remaining bands are not skipped
            tbits_8ths += skip_bit;
            break;
        }

        // Determine the number of bits available for coding "do not skip"
        // markers
        let mut remaining = tbits_8ths - total;
        let bandbits = remaining
            / (i32::from(ff_celt_freq_bands[j + 1])
                - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        remaining -= bandbits
            * (i32::from(ff_celt_freq_bands[j + 1])
                - i32::from(ff_celt_freq_bands[f.start_band as usize]));
        let mut allocation = f.pulses[j] + bandbits * i32::from(ff_celt_freq_range[j]);
        allocation += 0.max(
            remaining
                - (i32::from(ff_celt_freq_bands[j])
                    - i32::from(ff_celt_freq_bands[f.start_band as usize])),
        );

        // A "do not skip" marker is only coded if the allocation is above the
        // chosen threshold
        if allocation >= threshold[j].max((f.channels + 1) << 3) {
            let do_not_skip = ff_opus_rc_dec_log(rc, 1) as i32;

            if do_not_skip != 0 {
                break;
            }

            total += 1 << 3;
            allocation -= 1 << 3;
        }

        // The band is skipped, so reclaim its bits
        total -= f.pulses[j];
        if intensitystereo_bit != 0 {
            total -= intensitystereo_bit;
            intensitystereo_bit = i32::from(ff_celt_log2_frac[j - f.start_band as usize]);
            total += intensitystereo_bit;
        }

        f.pulses[j] = if allocation >= f.channels << 3 {
            f.channels << 3
        } else {
            0
        };
        total += f.pulses[j];

        if f.coded_bands <= 1 {
            break;
        }
        f.coded_bands -= 1;
    }

    // IS start band
    f.intensity_stereo = 0;
    f.dual_stereo = 0;
    if intensitystereo_bit != 0 {
        f.intensity_stereo =
            f.start_band + ff_opus_rc_dec_uint(rc, (f.coded_bands + 1 - f.start_band) as u32) as i32;
    }

    // DS flag
    if f.intensity_stereo <= f.start_band {
        tbits_8ths += dualstereo_bit; // no intensity stereo means no dual stereo
    } else if dualstereo_bit != 0 {
        f.dual_stereo = ff_opus_rc_dec_log(rc, 1) as i32;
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
        let bits = remaining.min(i32::from(ff_celt_freq_range[iu]));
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
            extrabits = (f.pulses[iu] - f.caps[iu]).max(0);
            f.pulses[iu] -= extrabits;

            // degrees of freedom
            let dof = n * f.channels
                + i32::from(f.channels == 2 && n > 2 && f.dual_stereo == 0 && i < f.intensity_stereo);
            // dof * channels * log(dof)
            let temp = dof * (i32::from(ff_celt_log_freq_range[iu]) + (f.size << 3));
            // fine energy quantization offset
            let mut offset = (temp >> 1) - dof * CELT_FINE_OFFSET;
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

            let fine_bits = (f.pulses[iu] + offset + (dof << 2)) / (dof << 3);
            let mut max_bits = ((f.pulses[iu] >> 3) >> (f.channels - 1)).min(CELT_MAX_FINE_BITS);
            max_bits = max_bits.max(0);
            f.fine_bits[iu] = av_clip(fine_bits, 0, max_bits);

            // If fine_bits was rounded down or capped, give priority for the
            // final fine energy pass
            f.fine_priority[iu] = i32::from(f.fine_bits[iu] * (dof << 3) >= f.pulses[iu] + offset);

            // The remaining bits are assigned to PVQ
            f.pulses[iu] -= f.fine_bits[iu] << (f.channels - 1) << 3;
        } else {
            // all bits go to fine energy except for the sign bit
            extrabits = (f.pulses[iu] - (f.channels << 3)).max(0);
            f.pulses[iu] -= extrabits;
            f.fine_bits[iu] = 0;
            f.fine_priority[iu] = 1;
        }

        // hand back a limited number of extra fine energy bits to this band
        if extrabits > 0 {
            let mut fineextra =
                (extrabits >> (f.channels + 2)).min(CELT_MAX_FINE_BITS - f.fine_bits[iu]);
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
// dec_celt.c
// ---------------------------------------------------------------------------

/// `celt_decode_coarse_energy()`.
fn celt_decode_coarse_energy(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    let mut prev = [0.0f32; 2];
    let mut alpha = ff_celt_alpha_coef[f.size as usize];
    let mut beta = ff_celt_beta_coef[f.size as usize];
    let mut model: &[u8; 42] = &ff_celt_coarse_energy_dist[f.size as usize][0];

    // intra frame
    if opus_rc_tell(rc) as i32 + 3 <= f.framebits && ff_opus_rc_dec_log(rc, 3) != 0 {
        alpha = 0.0f32;
        beta = 1.0f32 - (4915.0f32 / 32768.0f32);
        model = &ff_celt_coarse_energy_dist[f.size as usize][1];
    }

    for i in 0..CELT_MAX_BANDS {
        for j in 0..f.channels as usize {
            if i < f.start_band as usize || i >= f.end_band as usize {
                f.block[j].energy[i] = 0.0;
                continue;
            }

            let available = f.framebits - opus_rc_tell(rc) as i32;
            let value: f32 = if available >= 15 {
                // decode using a Laplace distribution
                let k = i.min(20) << 1;
                ff_opus_rc_dec_laplace(
                    rc,
                    u32::from(model[k]) << 7,
                    i32::from(model[k + 1]) << 6,
                ) as f32
            } else if available >= 2 {
                let x = ff_opus_rc_dec_cdf(rc, &ff_celt_model_tapset) as i32;
                ((x >> 1) ^ -(x & 1)) as f32
            } else if available >= 1 {
                -(ff_opus_rc_dec_log(rc, 1) as f32)
            } else {
                -1.0
            };

            f.block[j].energy[i] = (-9.0f32).max(f.block[j].energy[i]) * alpha + prev[j] + value;
            prev[j] += beta * value;
        }
    }
}

/// `celt_decode_fine_energy()`.
fn celt_decode_fine_energy(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    for i in f.start_band..f.end_band {
        let iu = i as usize;
        if f.fine_bits[iu] == 0 {
            continue;
        }

        for j in 0..f.channels as usize {
            let q2 = ff_opus_rc_get_raw(rc, f.fine_bits[iu] as u32) as i32;
            let offset = (q2 as f32 + 0.5f32) * ((1i32 << (14 - f.fine_bits[iu])) as f32)
                / 16384.0f32
                - 0.5f32;
            f.block[j].energy[iu] += offset;
        }
    }
}

/// `celt_decode_final_energy()`.
fn celt_decode_final_energy(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    let mut bits_left = f.framebits - opus_rc_tell(rc) as i32;

    for priority in 0..2 {
        for i in f.start_band..f.end_band {
            if bits_left < f.channels {
                break;
            }
            let iu = i as usize;
            if f.fine_priority[iu] != priority || f.fine_bits[iu] >= CELT_MAX_FINE_BITS {
                continue;
            }

            for j in 0..f.channels as usize {
                let q2 = ff_opus_rc_get_raw(rc, 1) as i32;
                let offset = (q2 as f32 - 0.5f32)
                    * ((1i32 << (14 - f.fine_bits[iu] - 1)) as f32)
                    / 16384.0f32;
                f.block[j].energy[iu] += offset;
                bits_left -= 1;
            }
        }
    }
}

/// `celt_decode_tf_changes()`.
fn celt_decode_tf_changes(f: &mut CeltFrame, rc: &mut OpusRangeCoder) {
    let mut diff = 0i32;
    let mut tf_select = 0i32;
    let mut tf_changed = 0i32;
    let mut bits = if f.transient { 2 } else { 4 };

    let mut consumed = opus_rc_tell(rc) as i32;
    let tf_select_bit = f.size != 0 && consumed + bits + 1 <= f.framebits;

    for i in f.start_band..f.end_band {
        let iu = i as usize;
        if consumed + bits + i32::from(tf_select_bit) <= f.framebits {
            diff ^= ff_opus_rc_dec_log(rc, bits as u32) as i32;
            consumed = opus_rc_tell(rc) as i32;
            tf_changed |= diff;
        }
        f.tf_change[iu] = diff;
        bits = if f.transient { 4 } else { 5 };
    }

    let size = f.size as usize;
    let transient = usize::from(f.transient);
    if tf_select_bit
        && ff_celt_tf_select[size][transient][0][tf_changed as usize]
            != ff_celt_tf_select[size][transient][1][tf_changed as usize]
    {
        tf_select = ff_opus_rc_dec_log(rc, 1) as i32;
    }

    for i in f.start_band..f.end_band {
        let iu = i as usize;
        f.tf_change[iu] = i32::from(
            ff_celt_tf_select[size][transient][tf_select as usize][f.tf_change[iu] as usize],
        );
    }
}

/// `celt_denormalize()`.
fn celt_denormalize(
    start_band: i32,
    end_band: i32,
    size: i32,
    block: &CeltBlock,
    data: &mut [f32],
) {
    for i in start_band..end_band {
        let iu = i as usize;
        let dst = (usize::from(ff_celt_freq_bands[iu])) << size;
        let log_norm = block.energy[iu] + ff_celt_mean_energy[iu];
        let norm = (log_norm.min(32.0f32)).exp2();

        for j in 0..usize::from(ff_celt_freq_range[iu]) << size {
            data[dst + j] *= norm;
        }
    }
}

/// Literal `ff_vector_fmul_window_c()` (float_dsp.c) for the in-place
/// overlap-add. `dst` is the whole buffer, `dst_off` the C `dst` pointer and
/// `src1_off` the C `src1` pointer.
fn vector_fmul_window(
    dst: &mut [f32],
    dst_off: usize,
    src1_off: usize,
    win: &[f32],
    len: usize,
) {
    for k in 0..len {
        let j = len - 1 - k;
        let s0 = dst[dst_off + k];
        let s1 = dst[src1_off + j];
        let wi = win[k];
        let wj = win[len + j];
        dst[dst_off + k] = s0 * wj - s1 * wi;
        // C writes through the advanced `dst` pointer: dst_orig[len + j].
        dst[dst_off + len + j] = s0 * wi + s1 * wj;
    }
}

/// `celt_postfilter_apply_transition()`.
fn celt_postfilter_apply_transition(block: &mut CeltBlock, base: usize) {
    let t0 = block.pf_period_old as isize;
    let t1 = block.pf_period as isize;

    if block.pf_gains[0] == 0.0 && block.pf_gains_old[0] == 0.0 {
        return;
    }

    let g00 = block.pf_gains_old[0];
    let g01 = block.pf_gains_old[1];
    let g02 = block.pf_gains_old[2];
    let g10 = block.pf_gains[0];
    let g11 = block.pf_gains[1];
    let g12 = block.pf_gains[2];

    let b = base as isize;
    let mut x1 = block.buf[(b - t1 + 1) as usize];
    let mut x2 = block.buf[(b - t1) as usize];
    let mut x3 = block.buf[(b - t1 - 1) as usize];
    let mut x4 = block.buf[(b - t1 - 2) as usize];

    for i in 0..CELT_OVERLAP {
        let w = ff_celt_window2[i];
        let x0 = block.buf[(b + i as isize - t1 + 2) as usize];

        let i_t0 = b + i as isize - t0;
        // C mixes double literals (1.0) with float operands: the first three
        // terms are evaluated in double, the last three (w * g * x with only
        // float operands) in float; the sum and the accumulate round once.
        let w64 = f64::from(w);
        let t1 = (1.0f64 - w64) * f64::from(g00) * f64::from(block.buf[i_t0 as usize]);
        let t2 = (1.0f64 - w64)
            * f64::from(g01)
            * f64::from(block.buf[(i_t0 - 1) as usize] + block.buf[(i_t0 + 1) as usize]);
        let t3 = (1.0f64 - w64)
            * f64::from(g02)
            * f64::from(block.buf[(i_t0 - 2) as usize] + block.buf[(i_t0 + 2) as usize]);
        let t4 = w * g10 * x2;
        let t5 = w * g11 * (x1 + x3);
        let t6 = w * g12 * (x0 + x4);
        let e = ((t1 + t2) + t3) + f64::from(t4) + f64::from(t5) + f64::from(t6);
        block.buf[base + i] = (f64::from(block.buf[base + i]) + e) as f32;
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// `postfilter_c()` (dsp.c) applied to `data[base..]`.
fn postfilter_c(data: &mut [f32], base: usize, period: i32, gains: &[f32; 3], len: usize) {
    let g0 = gains[0];
    let g1 = gains[1];
    let g2 = gains[2];

    let p = period as isize;
    let b = base as isize;
    let mut x4 = data[(b - p - 2) as usize];
    let mut x3 = data[(b - p - 1) as usize];
    let mut x2 = data[(b - p) as usize];
    let mut x1 = data[(b - p + 1) as usize];

    for i in 0..len {
        let x0 = data[(b + i as isize - p + 2) as usize];
        data[base + i] += g0 * x2 + g1 * (x1 + x3) + g2 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}

/// `deemphasis_c()` (dsp.c).
fn deemphasis_c(y: &mut [f32], x: &[f32], coeff_in: f32, weights: &[f32], len: usize) -> f32 {
    let c = weights[0];
    let mut coeff = coeff_in;
    for i in 0..len {
        coeff = x[i] + coeff * c;
        y[i] = coeff;
    }
    coeff
}

/// `celt_postfilter()`.
fn celt_postfilter(blocksize: usize, blocks: usize, block: &mut CeltBlock) {
    let len = blocksize * blocks;
    let filter_len = len as i32 - 2 * CELT_OVERLAP as i32;

    celt_postfilter_apply_transition(block, 1024);

    block.pf_period_old = block.pf_period;
    block.pf_gains_old = block.pf_gains;

    block.pf_period = block.pf_period_new;
    block.pf_gains = block.pf_gains_new;

    if len > CELT_OVERLAP {
        celt_postfilter_apply_transition(block, 1024 + CELT_OVERLAP);

        if block.pf_gains[0] > f32::EPSILON && filter_len > 0 {
            postfilter_c(
                &mut block.buf,
                1024 + 2 * CELT_OVERLAP,
                block.pf_period,
                &block.pf_gains,
                filter_len as usize,
            );
        }

        block.pf_period_old = block.pf_period;
        block.pf_gains_old = block.pf_gains;
    }

    block.buf.copy_within(len..len + 1024 + CELT_OVERLAP / 2, 0);
}

/// `parse_postfilter()`.
fn parse_postfilter(f: &mut CeltFrame, rc: &mut OpusRangeCoder, consumed_in: i32) -> i32 {
    let mut consumed = consumed_in;

    f.block[0].pf_gains_new = [0.0; 3];
    f.block[1].pf_gains_new = [0.0; 3];

    if f.start_band == 0 && consumed + 16 <= f.framebits {
        let has_postfilter = ff_opus_rc_dec_log(rc, 1);
        if has_postfilter != 0 {
            let octave = ff_opus_rc_dec_uint(rc, 6) as i32;
            let period = (16 << octave) + ff_opus_rc_get_raw(rc, 4 + octave as u32) as i32 - 1;
            let gain = 0.09375f32 * (ff_opus_rc_get_raw(rc, 3) as f32 + 1.0);
            let tapset = if opus_rc_tell(rc) as i32 + 2 <= f.framebits {
                ff_opus_rc_dec_cdf(rc, &ff_celt_model_tapset)
            } else {
                0
            };

            for i in 0..2 {
                let block = &mut f.block[i];
                block.pf_period_new = period.max(CELT_POSTFILTER_MINPERIOD);
                block.pf_gains_new[0] = gain * ff_celt_postfilter_taps[tapset as usize][0];
                block.pf_gains_new[1] = gain * ff_celt_postfilter_taps[tapset as usize][1];
                block.pf_gains_new[2] = gain * ff_celt_postfilter_taps[tapset as usize][2];
            }
        }

        consumed = opus_rc_tell(rc) as i32;
    }

    consumed
}

/// `process_anticollapse()`.
#[allow(clippy::too_many_arguments)]
fn process_anticollapse(
    start_band: i32,
    end_band: i32,
    size: i32,
    channels: i32,
    pulses: &[i32],
    block: &CeltBlock,
    block1: &CeltBlock,
    x: &mut [f32],
    st: &mut QuantState,
) {
    for i in start_band..end_band {
        let iu = i as usize;
        let mut renormalize = false;
        let mut prev = [0.0f32; 2];

        // depth in 1/8 bits
        let depth = (1 + pulses[iu]) / (i32::from(ff_celt_freq_range[iu]) << size);
        let thresh = (-1.0f64 - f64::from(0.125f32 * depth as f32)).exp2() as f32;
        let sqrt_1 = 1.0f32 / (((i32::from(ff_celt_freq_range[iu]) << size) as f32).sqrt());

        let xptr = (usize::from(ff_celt_freq_bands[iu])) << size;

        prev[0] = block.prev_energy[0][iu];
        prev[1] = block.prev_energy[1][iu];
        if channels == 1 {
            prev[0] = prev[0].max(block1.prev_energy[0][iu]);
            prev[1] = prev[1].max(block1.prev_energy[1][iu]);
        }
        let mut ediff = block.energy[iu] - prev[0].min(prev[1]);
        ediff = ediff.max(0.0);

        // r needs to be multiplied by 2 or 2*sqrt(2) depending on LM because
        // short blocks don't have the same energy as long
        let mut r = (1.0f32 - ediff).exp2();
        if size == 3 {
            // C: r *= M_SQRT2 (double constant, rounded back to float)
            r = (f64::from(r) * std::f64::consts::SQRT_2) as f32;
        }
        r = thresh.min(r) * sqrt_1;
        for k in 0..1usize << size {
            // Detect collapse
            if block.collapse_masks[iu] & (1 << k) == 0 {
                // Fill with noise
                for j in 0..usize::from(ff_celt_freq_range[iu]) {
                    x[xptr + (j << size) + k] =
                        if (celt_rng(st) & 0x8000) != 0 { r } else { -r };
                }
                renormalize = true;
            }
        }

        // We just added some energy, so we need to renormalize
        if renormalize {
            let len = usize::from(ff_celt_freq_range[iu]) << size;
            celt_renormalize_vector(&mut x[xptr..xptr + len], len, 1.0);
        }
    }
}

/// `ff_celt_decode_frame()`: decode one CELT frame.
#[allow(clippy::too_many_arguments)]
pub fn ff_celt_decode_frame(
    f: &mut CeltFrame,
    rc: &mut OpusRangeCoder,
    output: &mut [&mut [f32]],
    channels: i32,
    frame_size: i32,
    start_band: i32,
    end_band: i32,
) -> Result<(), i32> {
    if channels != 1 && channels != 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    if start_band < 0 || start_band > end_band || end_band > CELT_MAX_BANDS as i32 {
        return Err(AVERROR_INVALIDDATA);
    }

    f.silence = false;
    f.transient = false;
    f.anticollapse = 0;
    f.flushed = false;
    f.channels = channels;
    f.start_band = start_band;
    f.end_band = end_band;
    f.framebits = rc.rb.bytes as i32 * 8;

    f.size = av_log2((frame_size / CELT_SHORT_BLOCKSIZE) as u32);
    if f.size > CELT_MAX_LOG_BLOCKS || frame_size != CELT_SHORT_BLOCKSIZE * (1 << f.size) {
        return Err(AVERROR_INVALIDDATA);
    }

    if f.output_channels == 0 {
        f.output_channels = channels;
    }

    for i in 0..f.channels as usize {
        f.block[i].coeffs = [0.0; CELT_MAX_FRAME_SIZE];
        f.block[i].collapse_masks = [0; CELT_MAX_BANDS];
    }

    let mut consumed = opus_rc_tell(rc) as i32;

    // obtain silence flag
    if consumed >= f.framebits {
        f.silence = true;
    } else if consumed == 1 {
        f.silence = ff_opus_rc_dec_log(rc, 15) != 0;
    }

    if f.silence {
        consumed = f.framebits;
        rc.total_bits = rc
            .total_bits
            .wrapping_add((f.framebits as u32).wrapping_sub(opus_rc_tell(rc)));
    }

    // obtain post-filter options
    consumed = parse_postfilter(f, rc, consumed);

    // obtain transient flag
    if f.size != 0 && consumed + 3 <= f.framebits {
        f.transient = ff_opus_rc_dec_log(rc, 3) != 0;
    }

    f.blocks = if f.transient { 1usize << f.size } else { 1 };
    f.blocksize = frame_size as usize / f.blocks;

    let tx_idx = if f.transient { 0 } else { f.size as usize };

    if channels == 1 {
        for i in 0..CELT_MAX_BANDS {
            f.block[0].energy[i] = f.block[0].energy[i].max(f.block[1].energy[i]);
        }
    }

    celt_decode_coarse_energy(f, rc);
    celt_decode_tf_changes(f, rc);
    ff_celt_bitalloc(f, rc);
    celt_decode_fine_energy(f, rc);

    let mut st = QuantState {
        remaining2: f.remaining2,
        seed: f.seed,
        spread: f.spread,
        tf_change: 0,
        intensity_stereo: f.intensity_stereo,
        apply_phase_inv: f.apply_phase_inv,
        lin_energy: [0.0; 2],
    };
    {
        let mut pvq = std::mem::take(&mut f.pvq);
        ff_celt_quant_bands(f, rc, &mut pvq, &mut st);
        f.pvq = pvq;
    }

    if f.anticollapse_needed != 0 {
        f.anticollapse = ff_opus_rc_get_raw(rc, 1) as i32;
    }

    celt_decode_final_energy(f, rc);

    // apply anti-collapse processing and denormalization to each coded
    // channel
    for i in 0..f.channels as usize {
        if f.anticollapse != 0 {
            let block = f.block[i].clone();
            let block1 = f.block[1 - i.min(1)].clone();
            process_anticollapse(
                f.start_band,
                f.end_band,
                f.size,
                f.channels,
                &f.pulses,
                &block,
                &block1,
                &mut f.block[i].coeffs,
                &mut st,
            );
        }
        let block = f.block[i].clone();
        celt_denormalize(f.start_band, f.end_band, f.size, &block, &mut f.block[i].coeffs);
    }

    // stereo -> mono downmix
    let mut downmix = false;
    if f.output_channels < f.channels {
        let (b0, b1) = f.block.split_at_mut(1);
        (f.dsp.vector_fmac_scalar)(
            &mut b0[0].coeffs,
            &b1[0].coeffs,
            1.0,
            ((frame_size + 15) & !15) as usize,
        );
        downmix = true;
    } else if f.output_channels > f.channels {
        let (b0, b1) = f.block.split_at_mut(1);
        let n = frame_size as usize;
        b1[0].coeffs[..n].copy_from_slice(&b0[0].coeffs[..n]);
    }

    if f.silence {
        for block in &mut f.block {
            for e in &mut block.energy {
                *e = CELT_ENERGY_SILENCE;
            }
            block.coeffs = [0.0; CELT_MAX_FRAME_SIZE];
        }
    }

    // transform and output for each output channel
    for i in 0..f.output_channels as usize {
        // iMDCT and overlap-add
        for j in 0..f.blocks {
            let dst_off = 1024 + j * f.blocksize + CELT_OVERLAP / 2;

            let h = f.tx[tx_idx].as_mut().ok_or(-22)?;
            let block = &mut f.block[i];
            let (buf, coeffs) = (&mut block.buf, &block.coeffs);
            h.run(
                &mut buf[dst_off..dst_off + f.blocksize],
                &coeffs[j..],
                (f.blocks * 4) as isize,
            );

            vector_fmul_window(
                &mut f.block[i].buf,
                1024 + j * f.blocksize,
                1024 + j * f.blocksize + CELT_OVERLAP / 2,
                ff_celt_window(),
                CELT_OVERLAP / 2,
            );
        }

        if downmix {
            for k in 0..frame_size as usize {
                f.block[i].buf[1024 + k] *= 0.5;
            }
        }

        // postfilter
        celt_postfilter(f.blocksize, f.blocks, &mut f.block[i]);

        // deemphasis
        let frame_size_u = frame_size as usize;
        let emph = f.block[i].emph_coeff;
        let coeff = deemphasis_c(
            output[i],
            &f.block[i].buf[1024 - frame_size_u..1024],
            emph,
            &ff_opus_deemph_weights,
            frame_size_u,
        );
        f.block[i].emph_coeff = if coeff.is_normal() { coeff } else { 0.0 };
    }

    if channels == 1 {
        f.block[1].energy = f.block[0].energy;
    }

    for block in &mut f.block {
        if !f.transient {
            block.prev_energy[1] = block.prev_energy[0];
            block.prev_energy[0] = block.energy;
        } else {
            for j in 0..CELT_MAX_BANDS {
                block.prev_energy[0][j] = block.prev_energy[0][j].min(block.energy[j]);
            }
        }
    }
    for block in &mut f.block {
        for j in 0..f.start_band as usize {
            block.prev_energy[0][j] = CELT_ENERGY_SILENCE;
            block.energy[j] = 0.0;
        }
        for j in f.end_band as usize..CELT_MAX_BANDS {
            block.prev_energy[0][j] = CELT_ENERGY_SILENCE;
            block.energy[j] = 0.0;
        }
    }

    f.seed = rc.range;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_helpers_match_c() {
        assert_eq!(av_clip_uintp2(-5, 14), 0);
        assert_eq!(av_clip_uintp2(0, 14), 0);
        assert_eq!(av_clip_uintp2(16383, 14), 16383);
        assert_eq!(av_clip_uintp2(16384, 14), 16383);
        assert_eq!(av_clip_uintp2(100000, 14), 16383);
        assert_eq!(av_clipf(-2.0, -1.0, 1.0), -1.0);
        assert_eq!(av_clipf(2.0, -1.0, 1.0), 1.0);
        assert_eq!(av_clipf(0.25, -1.0, 1.0), 0.25);
    }

    #[test]
    fn rng_is_the_c_lcg() {
        let mut st = crate::opus_pvq::QuantState {
            remaining2: 0,
            seed: 0,
            spread: CeltSpread::Normal,
            tf_change: 0,
            intensity_stereo: 0,
            apply_phase_inv: true,
            lin_energy: [0.0; 2],
        };
        // 1664525 * seed + 1013904223 (mod 2^32)
        assert_eq!(celt_rng(&mut st), 1_013_904_223);
        assert_eq!(celt_rng(&mut st), 1_664_525u32.wrapping_mul(1_013_904_223).wrapping_add(1_013_904_223));
    }
}
