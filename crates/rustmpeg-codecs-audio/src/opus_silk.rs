//! `libavcodec/opus/silk.c` + `silk.h` (release/9.1) - the SILK layer of the
//! Opus decoder.
//!
//! Every `int8_t`/`int16_t`/`uint8_t` assignment from C keeps its truncating
//! cast, and the 64-bit fixed point helpers keep the exact shift/round order
//! (`ROUND_MULL`, `MULH`, `MULL`).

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

use crate::opus_celt::av_clipf;
use crate::opus_parse::OpusBandwidth;
use crate::opus_rc::{
    ff_opus_rc_dec_cdf, ff_opus_rc_dec_log, mulh, OpusRangeCoder,
};
use crate::opus_tables::{
    ff_silk_cosine, ff_silk_lsf_codebook_nbmb, ff_silk_lsf_codebook_wb,
    ff_silk_lsf_min_spacing_nbmb, ff_silk_lsf_min_spacing_wb, ff_silk_lsf_ordering_nbmb,
    ff_silk_lsf_ordering_wb, ff_silk_lsf_pred_weights_nbmb, ff_silk_lsf_pred_weights_wb,
    ff_silk_lsf_s2_model_sel_nbmb, ff_silk_lsf_s2_model_sel_wb, ff_silk_lsf_weight_sel_nbmb,
    ff_silk_lsf_weight_sel_wb, ff_silk_ltp_filter0_taps, ff_silk_ltp_filter1_taps,
    ff_silk_ltp_filter2_taps, ff_silk_ltp_scale_factor, ff_silk_model_exc_rate,
    ff_silk_model_excitation_lsb, ff_silk_model_excitation_sign, ff_silk_model_frame_type_active,
    ff_silk_model_frame_type_inactive, ff_silk_model_gain_delta, ff_silk_model_gain_highbits,
    ff_silk_model_gain_lowbits, ff_silk_model_lbrr_flags_40, ff_silk_model_lbrr_flags_60,
    ff_silk_model_lcg_seed, ff_silk_model_lsf_interpolation_offset, ff_silk_model_lsf_s1,
    ff_silk_model_lsf_s2, ff_silk_model_lsf_s2_ext, ff_silk_model_lsf_weight_nbmb,
    ff_silk_model_lsf_weight_wb, ff_silk_model_ltp_filter, ff_silk_model_ltp_filter0_sel,
    ff_silk_model_ltp_filter1_sel, ff_silk_model_ltp_filter2_sel,
    ff_silk_model_ltp_scale_index, ff_silk_model_mid_only, ff_silk_model_pitch_contour_mbwb10ms,
    ff_silk_model_pitch_contour_mbwb20ms, ff_silk_model_pitch_contour_nb10ms,
    ff_silk_model_pitch_contour_nb20ms, ff_silk_model_pitch_delta, ff_silk_model_pitch_highbits,
    ff_silk_model_pitch_lowbits_mb, ff_silk_model_pulse_count, ff_silk_model_pulse_location,
    ff_silk_model_stereo_s1, ff_silk_model_stereo_s2, ff_silk_model_stereo_s3,
    ff_silk_pitch_max_lag, ff_silk_pitch_min_lag, ff_silk_pitch_offset_mbwb10ms,
    ff_silk_pitch_offset_mbwb20ms, ff_silk_pitch_offset_nb10ms, ff_silk_pitch_offset_nb20ms,
    ff_silk_pitch_scale, ff_silk_quant_offset, ff_silk_shell_blocks, ff_silk_stereo_interp_len,
    ff_silk_stereo_weights,
};

/// `SILK_HISTORY`.
pub const SILK_HISTORY: usize = 322;
/// `SILK_MAX_LPC`.
pub const SILK_MAX_LPC: usize = 16;
/// `SILK_MAX_LAG` (4.2.7.6.1).
const SILK_MAX_LAG: usize = 288 + LTP_ORDER / 2;
/// `LTP_ORDER`.
const LTP_ORDER: usize = 5;

/// `ROUND_MULL(a, b, s)`: `(((MUL64(a, b) >> (s - 1)) + 1) >> 1)`.
#[inline]
fn round_mull(a: i32, b: i32, s: i32) -> i64 {
    (((i64::from(a) * i64::from(b)) >> (s - 1)) + 1) >> 1
}

/// `av_sat_sub32()`.
#[inline]
fn av_sat_sub32(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}

/// `MULH(a, b)` re-exported for the LPC stability check.
#[inline]
fn mulh_local(a: i32, b: i32) -> i32 {
    mulh(a, b)
}

/// `MULL(a, b, s)`.
#[inline]
fn mull(a: i32, b: i32, s: i32) -> i64 {
    (i64::from(a) * i64::from(b)) >> s
}

/// `SilkFrame`.
#[derive(Clone)]
pub struct SilkFrame {
    pub coded: bool,
    pub log_gain: i32,
    pub nlsf: [i16; 16],
    pub lpc: [f32; 16],

    pub output: [f32; 2 * SILK_HISTORY],
    pub lpc_history: [f32; 2 * SILK_HISTORY],
    pub primarylag: i32,

    pub prev_voiced: i32,
}

impl Default for SilkFrame {
    fn default() -> Self {
        Self {
            coded: false,
            log_gain: 0,
            nlsf: [0; 16],
            lpc: [0.0; 16],
            output: [0.0; 2 * SILK_HISTORY],
            lpc_history: [0.0; 2 * SILK_HISTORY],
            primarylag: 0,
            prev_voiced: 0,
        }
    }
}

/// `SilkContext`.
#[derive(Clone)]
pub struct SilkContext {
    pub output_channels: i32,

    pub midonly: i32,
    pub subframes: i32,
    pub sflength: i32,
    pub flength: i32,
    pub nlsf_interp_factor: i32,

    pub bandwidth: OpusBandwidth,
    pub wb: bool,

    pub frame: [SilkFrame; 2],
    pub prev_stereo_weights: [f32; 2],
    pub stereo_weights: [f32; 2],

    pub prev_coded_channels: i32,
}

impl SilkContext {
    /// `ff_silk_init()`.
    pub fn new(output_channels: i32) -> Result<Self, i32> {
        if output_channels != 1 && output_channels != 2 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut s = Self {
            output_channels,
            midonly: 0,
            subframes: 0,
            sflength: 0,
            flength: 0,
            nlsf_interp_factor: 0,
            bandwidth: OpusBandwidth::Narrowband,
            wb: false,
            frame: [SilkFrame::default(), SilkFrame::default()],
            prev_stereo_weights: [0.0; 2],
            stereo_weights: [0.0; 2],
            prev_coded_channels: 0,
        };
        s.flush();
        Ok(s)
    }

    /// `ff_silk_flush()`.
    pub fn flush(&mut self) {
        silk_flush_frame(&mut self.frame[0]);
        silk_flush_frame(&mut self.frame[1]);
        self.prev_stereo_weights = [0.0; 2];
    }
}

/// `silk_stabilize_lsf()`.
fn silk_stabilize_lsf(nlsf: &mut [i16; 16], order: i32, min_delta: &[u16]) {
    let mut k = 0usize;
    for _pass in 0..20 {
        let mut min_diff = 0i32;
        for i in 0..=order as usize {
            let low = if i != 0 { i32::from(nlsf[i - 1]) } else { 0 };
            let high = if i != order as usize {
                i32::from(nlsf[i])
            } else {
                32768
            };
            let diff = (high - low) - i32::from(min_delta[i]);

            if diff < min_diff {
                min_diff = diff;
                k = i;
            }
        }
        if min_diff == 0 {
            // no issues; stabilized
            return;
        }

        // wiggle one or two LSFs
        if k == 0 {
            // repel away from lower bound
            nlsf[0] = min_delta[0] as i16;
        } else if k == order as usize {
            // repel away from higher bound
            nlsf[order as usize - 1] = (32768 - i32::from(min_delta[order as usize])) as i16;
        } else {
            // repel away from current position
            let mut min_center = 0i32;
            let mut max_center = 32768i32;

            // lower extent
            for i in 0..k {
                min_center += i32::from(min_delta[i]);
            }
            min_center += i32::from(min_delta[k]) >> 1;

            // upper extent
            for i in (k + 1..=order as usize).rev() {
                max_center -= i32::from(min_delta[i]);
            }
            max_center -= i32::from(min_delta[k]) >> 1;

            // move apart
            let mut center_val = i32::from(nlsf[k - 1]) + i32::from(nlsf[k]);
            center_val = (center_val >> 1) + (center_val & 1); // rounded divide by 2
            center_val = max_center.min(min_center.max(center_val));

            nlsf[k - 1] = (center_val - (i32::from(min_delta[k]) >> 1)) as i16;
            nlsf[k] = (i32::from(nlsf[k - 1]) + i32::from(min_delta[k])) as i16;
        }
    }

    // resort to the fall-back method, the standard method for LSF
    // stabilization

    // sort; as the LSFs should be nearly sorted, use insertion sort
    for i in 1..order as usize {
        let value = nlsf[i];
        let mut j = i as isize - 1;
        while j >= 0 && nlsf[j as usize] > value {
            nlsf[j as usize + 1] = nlsf[j as usize];
            j -= 1;
        }
        nlsf[(j + 1) as usize] = value;
    }

    // push forwards to increase distance
    if nlsf[0] < min_delta[0] as i16 {
        nlsf[0] = min_delta[0] as i16;
    }
    for i in 1..order as usize {
        nlsf[i] = nlsf[i].max(
            ((i32::from(nlsf[i - 1]) + i32::from(min_delta[i])).min(32767)) as i16,
        );
    }

    // push backwards to increase distance
    if nlsf[order as usize - 1] > (32768 - i32::from(min_delta[order as usize])) as i16 {
        nlsf[order as usize - 1] = (32768 - i32::from(min_delta[order as usize])) as i16;
    }
    for i in (0..order as usize - 1).rev() {
        if i32::from(nlsf[i]) > i32::from(nlsf[i + 1]) - i32::from(min_delta[i + 1]) {
            nlsf[i] = (i32::from(nlsf[i + 1]) - i32::from(min_delta[i + 1])) as i16;
        }
    }
}

/// `silk_is_lpc_stable()`.
fn silk_is_lpc_stable(lpc: &[i16; 16], order: i32) -> bool {
    let mut dc_resp = 0i32;
    let mut lpc32 = [[0i32; 16]; 2]; // Q24
    let mut totalinvgain = 1i32 << 30; // 1.0 in Q30
    let mut row = 0usize;

    // initialize the first row for the Levinson recursion
    for k in 0..order as usize {
        dc_resp += i32::from(lpc[k]);
        lpc32[row][k] = i32::from(lpc[k]) * 4096;
    }

    if dc_resp >= 4096 {
        return false;
    }

    // check if prediction gain pushes any coefficients too far
    let mut k = order - 1;
    loop {
        // rc: Q31 reflection coefficient; gaindiv: Q30 inverse of the gain
        if i32::from(lpc32[row][k as usize]).abs() > 16773022 {
            return false;
        }

        let rc = lpc32[row][k as usize].wrapping_mul(128).wrapping_neg();
        let gaindiv = (1 << 30) - mulh_local(rc, rc);

        totalinvgain = mulh_local(totalinvgain, gaindiv) << 2;
        if k == 0 {
            return totalinvgain >= 107374;
        }

        // approximate 1.0/gaindiv
        if gaindiv <= 0 {
            // C would shift/divide by a non-positive gain here (UB); treat the
            // filter as unstable instead of panicking.
            return false;
        }
        let fbits = crate::opus_rc::opus_ilog(gaindiv as u32) as i32;
        let mut gain = ((1 << 29) - 1) / (gaindiv >> (fbits + 1 - 16)); // Q<fbits-16>
        let error = (1 << 29) - mull(gaindiv << (15 + 16 - fbits), gain, 16) as i32;
        gain = (gain << 16) + ((error * gain) >> 13);

        // switch to the next row of the LPC coefficients
        let prevrow = row;
        row = (k as usize) & 1;

        for j in 0..k as usize {
            let x = av_sat_sub32(
                lpc32[prevrow][j],
                round_mull(lpc32[prevrow][k as usize - j - 1], rc, 31) as i32,
            );
            let tmp = round_mull(x, gain, fbits);

            // per RFC 8251 section 6, if this calculation overflows, the
            // filter is considered unstable.
            if tmp < i64::from(i32::MIN) || tmp > i64::from(i32::MAX) {
                return false;
            }

            lpc32[row][j] = tmp as i32;
        }

        k -= 1;
    }
}

/// `silk_lsp2poly()`.
fn silk_lsp2poly(lsp: &[i32], pol: &mut [i32], half_order: i32) {
    pol[0] = 65536; // 1.0 in Q16
    pol[1] = -lsp[0];

    for i in 1..half_order as usize {
        pol[i + 1] = pol[i - 1] * 2 - round_mull(lsp[2 * i], pol[i], 16) as i32;
        for j in (2..=i).rev() {
            pol[j] += pol[j - 2] - round_mull(lsp[2 * i], pol[j - 1], 16) as i32;
        }

        pol[1] -= lsp[2 * i];
    }
}

/// `silk_lsf2lpc()`.
fn silk_lsf2lpc(nlsf: &[i16; 16], lpcf: &mut [f32; 16], order: i32) {
    let mut lsp = [0i32; 16]; // Q17; 2*cos(LSF)
    let mut p = [0i32; 9]; // Q16
    let mut q = [0i32; 9]; // Q16
    let mut lpc32 = [0i32; 16]; // Q17
    let mut lpc = [0i16; 16]; // Q12

    // convert the LSFs to LSPs, i.e. 2*cos(LSF)
    for k in 0..order as usize {
        let index = (nlsf[k] >> 8) as usize;
        let offset = i32::from(nlsf[k] & 255);
        let k2 = if order == 10 {
            usize::from(ff_silk_lsf_ordering_nbmb[k])
        } else {
            usize::from(ff_silk_lsf_ordering_wb[k])
        };

        // interpolate and round
        lsp[k2] = i32::from(ff_silk_cosine[index]) * 256;
        lsp[k2] += (i32::from(ff_silk_cosine[index + 1]) - i32::from(ff_silk_cosine[index])) * offset;
        lsp[k2] = (lsp[k2] + 4) >> 3;
    }

    silk_lsp2poly(&lsp, &mut p, order >> 1);
    silk_lsp2poly(&lsp[1..], &mut q, order >> 1);

    // reconstruct A(z)
    for k in 0..(order >> 1) as usize {
        let p_tmp = p[k + 1] + p[k];
        let q_tmp = q[k + 1] - q[k];
        lpc32[k] = -q_tmp - p_tmp;
        lpc32[order as usize - k - 1] = q_tmp - p_tmp;
    }

    // limit the range of the LPC coefficients to each fit within an int16_t
    let mut i = 0;
    while i < 10 {
        let mut maxabs = 0u32;
        let mut k = 0usize;
        for j in 0..order as usize {
            let x = lpc32[k].unsigned_abs();
            if x > maxabs {
                maxabs = x; // Q17
                k = j;
            }
        }

        maxabs = (maxabs + 16) >> 5; // convert to Q12

        if maxabs > 32767 {
            // perform bandwidth expansion
            let maxabs = maxabs.min(163838);
            let chirp_base = (65470u32).wrapping_sub(
                (maxabs - 32767)
                    .wrapping_shl(14)
                    .wrapping_div((maxabs.wrapping_mul((k as u32) + 1)) >> 2),
            );
            let mut chirp = chirp_base;

            for k in 0..order as usize {
                lpc32[k] = round_mull_u32(lpc32[k], chirp, 16) as i32;
                chirp = chirp_base.wrapping_mul(chirp).wrapping_add(32768) >> 16;
            }
        } else {
            break;
        }
        i += 1;
    }

    if i == 10 {
        // time's up: just clamp
        for k in 0..order as usize {
            let x = (lpc32[k] + 16) >> 5;
            lpc[k] = rustmpeg_util::av_clip_int16(x);
            lpc32[k] = i32::from(lpc[k]) << 5; // shortcut mandated by the spec
        }
    } else {
        for k in 0..order as usize {
            lpc[k] = ((lpc32[k] + 16) >> 5) as i16;
        }
    }

    // if the prediction gain causes the LPC filter to become unstable,
    // apply further bandwidth expansion on the Q17 coefficients
    let mut i = 1;
    while i <= 16 && !silk_is_lpc_stable(&lpc, order) {
        let chirp_base = 65536u32 - (1u32 << i);
        let mut chirp = chirp_base;

        for k in 0..order as usize {
            lpc32[k] = round_mull_u32(lpc32[k], chirp, 16) as i32;
            lpc[k] = ((lpc32[k] + 16) >> 5) as i16;
            chirp = chirp_base.wrapping_mul(chirp).wrapping_add(32768) >> 16;
        }
        i += 1;
    }

    for i in 0..order as usize {
        lpcf[i] = f32::from(lpc[i]) / 4096.0f32;
    }
}

/// `ROUND_MULL(a, b, s)` with an unsigned `b` (C converts it to `int64_t`
/// by zero-extension).
#[inline]
fn round_mull_u32(a: i32, b: u32, s: i32) -> i64 {
    (((i64::from(a) * i64::from(b)) >> (s - 1)) + 1) >> 1
}

/// `silk_decode_lpc()`.
fn silk_decode_lpc(
    s: &mut SilkContext,
    frame: &mut SilkFrame,
    rc: &mut OpusRangeCoder,
    lpc_leadin: &mut [f32; 16],
    lpc: &mut [f32; 16],
    lpc_order: &mut i32,
    has_lpc_leadin: &mut i32,
    voiced: i32,
) {
    let order: i32;
    let lsf_i1: i8; // stage-1 codebook index
    let mut lsf_i2 = [0i8; 16]; // stage-2 codebook indices
    let mut lsf_res = [0i16; 16]; // residual as a Q10 value
    let mut nlsf = [0i16; 16]; // Q15

    order = if s.wb { 16 } else { 10 };
    *lpc_order = order;

    // obtain LSF stage-1 and stage-2 indices
    lsf_i1 = ff_opus_rc_dec_cdf(rc, &ff_silk_model_lsf_s1[s.wb as usize][voiced as usize]) as i8;
    for i in 0..order as usize {
        let index = if s.wb {
            ff_silk_lsf_s2_model_sel_wb[lsf_i1 as usize][i]
        } else {
            ff_silk_lsf_s2_model_sel_nbmb[lsf_i1 as usize][i]
        } as usize;
        lsf_i2[i] = (ff_opus_rc_dec_cdf(rc, &ff_silk_model_lsf_s2[index]) as i32 - 4) as i8;
        if lsf_i2[i] == -4 {
            lsf_i2[i] = lsf_i2[i].wrapping_sub(ff_opus_rc_dec_cdf(rc, &ff_silk_model_lsf_s2_ext) as i8);
        } else if lsf_i2[i] == 4 {
            lsf_i2[i] = lsf_i2[i].wrapping_add(ff_opus_rc_dec_cdf(rc, &ff_silk_model_lsf_s2_ext) as i8);
        }
    }

    // reverse the backwards-prediction step
    for i in (0..order as usize).rev() {
        let qstep = if s.wb { 9830 } else { 11796 };

        lsf_res[i] = (i32::from(lsf_i2[i]) * 1024) as i16;
        if lsf_i2[i] < 0 {
            lsf_res[i] = lsf_res[i].wrapping_add(102);
        } else if lsf_i2[i] > 0 {
            lsf_res[i] = lsf_res[i].wrapping_sub(102);
        }
        lsf_res[i] = ((i32::from(lsf_res[i]) * qstep) >> 16) as i16;

        if i + 1 < order as usize {
            let weight = if s.wb {
                i32::from(ff_silk_lsf_pred_weights_wb[ff_silk_lsf_weight_sel_wb[lsf_i1 as usize][i] as usize][i])
            } else {
                i32::from(ff_silk_lsf_pred_weights_nbmb[ff_silk_lsf_weight_sel_nbmb[lsf_i1 as usize][i] as usize][i])
            };
            lsf_res[i] = lsf_res[i].wrapping_add(((i32::from(lsf_res[i + 1]) * weight) >> 8) as i16);
        }
    }

    // reconstruct the NLSF coefficients from the supplied indices
    for i in 0..order as usize {
        let codebook: &[u8] = if s.wb {
            &ff_silk_lsf_codebook_wb[lsf_i1 as usize]
        } else {
            &ff_silk_lsf_codebook_nbmb[lsf_i1 as usize]
        };
        let cur;
        let weight;
        let value;

        // find the weight of the residual
        cur = i32::from(codebook[i]);
        weight = if s.wb {
            i32::from(ff_silk_model_lsf_weight_wb[lsf_i1 as usize][i])
        } else {
            i32::from(ff_silk_model_lsf_weight_nbmb[lsf_i1 as usize][i])
        };

        value = cur * 128
            + if weight != 0 {
                (i32::from(lsf_res[i]) * 16384) / weight
            } else {
                0
            };
        nlsf[i] = av_clip_uintp2_15(value) as i16;
    }

    // stabilize the NLSF coefficients
    silk_stabilize_lsf(
        &mut nlsf,
        order,
        if s.wb {
            &ff_silk_lsf_min_spacing_wb
        } else {
            &ff_silk_lsf_min_spacing_nbmb
        },
    );

    // produce an interpolation for the first 2 subframes, and then convert
    // both sets of NLSFs to LPC coefficients
    *has_lpc_leadin = 0;
    if s.subframes == 4 {
        let mut offset = ff_opus_rc_dec_cdf(rc, &ff_silk_model_lsf_interpolation_offset) as i32;
        if offset != 4 && frame.coded {
            *has_lpc_leadin = 1;
            if offset != 0 {
                let mut nlsf_leadin = [0i16; 16];
                for i in 0..order as usize {
                    nlsf_leadin[i] = (i32::from(frame.nlsf[i])
                        + ((i32::from(nlsf[i]) - i32::from(frame.nlsf[i])) * offset >> 2))
                        as i16;
                }
                silk_lsf2lpc(&nlsf_leadin, lpc_leadin, order);
            } else {
                // avoid re-computation for a (roughly) 1-in-4 occurrence
                lpc_leadin.copy_from_slice(&frame.lpc);
            }
        } else {
            offset = 4;
        }
        s.nlsf_interp_factor = offset;

        silk_lsf2lpc(&nlsf, lpc, order);
    } else {
        s.nlsf_interp_factor = 4;
        silk_lsf2lpc(&nlsf, lpc, order);
    }

    frame.nlsf[..order as usize].copy_from_slice(&nlsf[..order as usize]);
    frame.lpc[..order as usize].copy_from_slice(&lpc[..order as usize]);
}

/// `av_clip_uintp2(value, 15)`.
#[inline]
fn av_clip_uintp2_15(a: i32) -> i32 {
    if a & !((1 << 15) - 1) != 0 {
        (!a >> 31) & ((1 << 15) - 1)
    } else {
        a
    }
}

/// `silk_count_children()`.
fn silk_count_children(rc: &mut OpusRangeCoder, model: usize, total: i32, child: &mut [i32; 2]) {
    if total != 0 {
        let offset = (((total - 1 + 5) * (total - 1)) >> 1) as usize;
        child[0] = ff_opus_rc_dec_cdf(
            rc,
            &ff_silk_model_pulse_location[model][offset..],
        ) as i32;
        child[1] = total - child[0];
    } else {
        child[0] = 0;
        child[1] = 0;
    }
}

/// `silk_decode_excitation()`.
fn silk_decode_excitation(
    s: &mut SilkContext,
    rc: &mut OpusRangeCoder,
    excitationf: &mut [f32],
    qoffset_high: i32,
    active: i32,
    voiced: i32,
) {
    let mut seed;
    let shellblocks;
    let ratelevel;
    let mut pulsecount = [0u8; 20];
    let mut lsbcount = [0u8; 20];
    let mut excitation = [0i32; 320]; // Q23

    // excitation parameters
    seed = ff_opus_rc_dec_cdf(rc, &ff_silk_model_lcg_seed);
    shellblocks =
        i32::from(ff_silk_shell_blocks[s.bandwidth as usize][(s.subframes >> 2) as usize]);
    ratelevel = ff_opus_rc_dec_cdf(rc, &ff_silk_model_exc_rate[voiced as usize]) as i32;

    for i in 0..shellblocks as usize {
        pulsecount[i] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_pulse_count[ratelevel as usize]) as u8;
        if pulsecount[i] == 17 {
            while pulsecount[i] == 17 && {
                lsbcount[i] += 1;
                lsbcount[i] != 10
            } {
                pulsecount[i] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_pulse_count[9]) as u8;
            }
            if lsbcount[i] == 10 {
                pulsecount[i] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_pulse_count[10]) as u8;
            }
        }
    }

    // decode pulse locations using PVQ
    for i in 0..shellblocks as usize {
        if pulsecount[i] != 0 {
            let mut branch = [[0i32; 2]; 4];
            let mut location = 16 * i;
            branch[0][0] = i32::from(pulsecount[i]);

            // unrolled tail recursion
            silk_count_children(rc, 0, branch[0][0], &mut branch[1]);
            for b in 0..2 {
                let v = branch[1][b];
                silk_count_children(rc, 1, v, &mut branch[2]);
                for c in 0..2 {
                    let v = branch[2][c];
                    silk_count_children(rc, 2, v, &mut branch[3]);
                    for d in 0..2 {
                        let v = branch[3][d];
                        let mut child = [0i32; 2];
                        silk_count_children(rc, 3, v, &mut child);
                        excitation[location] = child[0];
                        excitation[location + 1] = child[1];
                        location += 2;
                    }
                }
            }
        } else {
            for v in &mut excitation[16 * i..16 * i + 16] {
                *v = 0;
            }
        }
    }

    // decode least significant bits
    for i in 0..(shellblocks << 4) as usize {
        for _bit in 0..lsbcount[i >> 4] {
            excitation[i] = (excitation[i] << 1) | ff_opus_rc_dec_cdf(rc, &ff_silk_model_excitation_lsb) as i32;
        }
    }

    // decode signs
    for i in 0..(shellblocks << 4) as usize {
        if excitation[i] != 0 {
            let sign = ff_opus_rc_dec_cdf(
                rc,
                &ff_silk_model_excitation_sign[(active + voiced) as usize][qoffset_high as usize]
                    [(pulsecount[i >> 4].min(6)) as usize],
            );
            if sign == 0 {
                excitation[i] *= -1;
            }
        }
    }

    // assemble the excitation
    for i in 0..(shellblocks << 4) as usize {
        let value = excitation[i];
        excitation[i] = value * 256 | i32::from(ff_silk_quant_offset[voiced as usize][qoffset_high as usize]);
        if value < 0 {
            excitation[i] += 20;
        } else if value > 0 {
            excitation[i] -= 20;
        }

        // invert samples pseudorandomly
        seed = 196314165u32.wrapping_mul(seed).wrapping_add(907633515);
        if seed & 0x80000000 != 0 {
            excitation[i] *= -1;
        }
        seed = seed.wrapping_add(value as u32);

        excitationf[i] = excitation[i] as f32 / 8388608.0f32;
    }
}

/// `silk_decode_frame()`.
#[allow(clippy::too_many_arguments)]
fn silk_decode_frame(
    s: &mut SilkContext,
    rc: &mut OpusRangeCoder,
    frame_num: i32,
    channel: usize,
    coded_channels: i32,
    active: i32,
    active1: i32,
    redundant: bool,
) {
    // per frame
    let voiced;
    let qoffset_high;
    let mut order = 0i32;
    let mut lpc_leadin = [0.0f32; 16];
    let mut lpc_body = [0.0f32; 16];
    let mut residual = [0.0f32; SILK_MAX_LAG + SILK_HISTORY];
    let mut has_lpc_leadin = 0i32;
    let ltpscale;

    // per subframe
    #[derive(Clone, Copy, Default)]
    struct Subframe {
        gain: f32,
        pitchlag: i32,
        ltptaps: [f32; 5],
    }
    let mut sf = [Subframe::default(); 4];

    // The C code reaches the frame through `s->frame[channel]`; the port takes
    // it out so `silk_decode_lpc` can borrow both `s` and the frame.
    let mut frame = std::mem::take(&mut s.frame[channel]);

    // obtain stereo weights
    if coded_channels == 2 && channel == 0 {
        let n = ff_opus_rc_dec_cdf(rc, &ff_silk_model_stereo_s1) as i32;
        let mut wi = [0i32; 2];
        let mut ws = [0i32; 2];
        wi[0] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_stereo_s2) as i32 + 3 * (n / 5);
        ws[0] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_stereo_s3) as i32;
        wi[1] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_stereo_s2) as i32 + 3 * (n % 5);
        ws[1] = ff_opus_rc_dec_cdf(rc, &ff_silk_model_stereo_s3) as i32;

        let mut w = [0i32; 2];
        for i in 0..2 {
            w[i] = i32::from(ff_silk_stereo_weights[wi[i] as usize])
                + (((i32::from(ff_silk_stereo_weights[wi[i] as usize + 1])
                    - i32::from(ff_silk_stereo_weights[wi[i] as usize]))
                    * 6554)
                    >> 16)
                    * (ws[i] * 2 + 1);
        }

        s.stereo_weights[0] = (w[0] - w[1]) as f32 / 8192.0;
        s.stereo_weights[1] = w[1] as f32 / 8192.0;

        // and read the mid-only flag
        s.midonly = if active1 != 0 {
            0
        } else {
            ff_opus_rc_dec_cdf(rc, &ff_silk_model_mid_only) as i32
        };
    }

    // obtain frame type
    if active == 0 {
        qoffset_high = ff_opus_rc_dec_cdf(rc, &ff_silk_model_frame_type_inactive) as i32;
        voiced = 0;
    } else {
        let type_ = ff_opus_rc_dec_cdf(rc, &ff_silk_model_frame_type_active) as i32;
        qoffset_high = type_ & 1;
        voiced = type_ >> 1;
    }

    // obtain subframe quantization gains
    for i in 0..s.subframes as usize {
        let mut log_gain: i32; // Q7
        let ipart;
        let fpart;
        let lingain;

        if i == 0 && (frame_num == 0 || !frame.coded) {
            // gain is coded absolute
            let x = ff_opus_rc_dec_cdf(rc, &ff_silk_model_gain_highbits[(active + voiced) as usize]) as i32;
            log_gain = (x << 3) | ff_opus_rc_dec_cdf(rc, &ff_silk_model_gain_lowbits) as i32;

            if frame.coded {
                log_gain = log_gain.max(frame.log_gain - 16);
            }
        } else {
            // gain is coded relative
            let delta_gain = ff_opus_rc_dec_cdf(rc, &ff_silk_model_gain_delta) as i32;
            log_gain = av_clip_uintp2_6(
                ((delta_gain << 1) - 16).max(frame.log_gain + delta_gain - 4),
            );
        }

        frame.log_gain = log_gain;

        // approximate 2**(x/128) with a Q7 (i.e. non-integer) input
        let log_gain = (log_gain * 0x1D1C71 >> 16) + 2090;
        ipart = log_gain >> 7;
        fpart = log_gain & 127;
        lingain = (1 << ipart)
            + ((-174 * fpart * (128 - fpart) >> 16) + fpart) * ((1 << ipart) >> 7);
        sf[i].gain = lingain as f32 / 65536.0f32;
    }

    // obtain LPC filter coefficients
    silk_decode_lpc(
        s,
        &mut frame,
        rc,
        &mut lpc_leadin,
        &mut lpc_body,
        &mut order,
        &mut has_lpc_leadin,
        voiced,
    );

    // obtain pitch lags, if this is a voiced frame
    if voiced != 0 {
        let mut lag_absolute = frame_num == 0 || frame.prev_voiced == 0;
        let mut primarylag = 0i32; // primary pitch lag for the entire SILK frame
        let ltpfilter;
        let offsets: &[i8];

        if !lag_absolute {
            let delta = ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_delta) as i32;
            if delta != 0 {
                primarylag = frame.primarylag + delta - 9;
            } else {
                lag_absolute = true;
            }
        }

        if lag_absolute {
            // primary lag is coded absolute
            let model: &[u16] = match s.bandwidth {
                OpusBandwidth::Narrowband => &ff_silk_model_lcg_seed,
                OpusBandwidth::Mediumband => &ff_silk_model_pitch_lowbits_mb,
                _ => &ff_silk_model_gain_lowbits,
            };
            let highbits = ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_highbits) as i32;
            let lowbits = ff_opus_rc_dec_cdf(rc, model) as i32;

            primarylag = i32::from(ff_silk_pitch_min_lag[s.bandwidth as usize])
                + highbits * i32::from(ff_silk_pitch_scale[s.bandwidth as usize])
                + lowbits;
        }
        frame.primarylag = primarylag;

        if s.subframes == 2 {
            offsets = if s.bandwidth == OpusBandwidth::Narrowband {
                &ff_silk_pitch_offset_nb10ms[ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_contour_nb10ms)
                    as usize]
            } else {
                &ff_silk_pitch_offset_mbwb10ms
                    [ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_contour_mbwb10ms) as usize]
            };
        } else {
            offsets = if s.bandwidth == OpusBandwidth::Narrowband {
                &ff_silk_pitch_offset_nb20ms[ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_contour_nb20ms)
                    as usize]
            } else {
                &ff_silk_pitch_offset_mbwb20ms
                    [ff_opus_rc_dec_cdf(rc, &ff_silk_model_pitch_contour_mbwb20ms) as usize]
            };
        }

        for (i, sub) in sf.iter_mut().enumerate().take(s.subframes as usize) {
            sub.pitchlag = rustmpeg_util::av_clip(
                primarylag + i32::from(offsets[i]),
                i32::from(ff_silk_pitch_min_lag[s.bandwidth as usize]),
                i32::from(ff_silk_pitch_max_lag[s.bandwidth as usize]),
            );
        }

        // obtain LTP filter coefficients
        ltpfilter = ff_opus_rc_dec_cdf(rc, &ff_silk_model_ltp_filter) as usize;
        let filter_sel: [&[u16]; 3] = [
            &ff_silk_model_ltp_filter0_sel,
            &ff_silk_model_ltp_filter1_sel,
            &ff_silk_model_ltp_filter2_sel,
        ];
        let filter_taps: [&[[i8; 5]]; 3] = [
            &ff_silk_ltp_filter0_taps,
            &ff_silk_ltp_filter1_taps,
            &ff_silk_ltp_filter2_taps,
        ];
        for i in 0..s.subframes as usize {
            let index = ff_opus_rc_dec_cdf(rc, filter_sel[ltpfilter]) as usize;
            for j in 0..5 {
                sf[i].ltptaps[j] = filter_taps[ltpfilter][index][j] as f32 / 128.0f32;
            }
        }
    }

    // obtain LTP scale factor
    if voiced != 0 && frame_num == 0 {
        ltpscale = i32::from(
            ff_silk_ltp_scale_factor[ff_opus_rc_dec_cdf(rc, &ff_silk_model_ltp_scale_index) as usize],
        ) as f32
            / 16384.0f32;
    } else {
        ltpscale = 15565.0f32 / 16384.0f32;
    }

    // generate the excitation signal for the entire frame
    silk_decode_excitation(
        s,
        rc,
        &mut residual[SILK_MAX_LAG..],
        qoffset_high,
        active,
        voiced,
    );

    // skip synthesising the output if we do not need it
    // TODO: implement error recovery
    if s.output_channels == channel as i32 || redundant {
        s.frame[channel] = frame;
        return;
    }

    // generate the output signal
    for i in 0..s.subframes as usize {
        let lpc_coeff: &[f32; 16] = if i < 2 && has_lpc_leadin != 0 {
            &lpc_leadin
        } else {
            &lpc_body
        };
        let dst_off = SILK_HISTORY + i * s.sflength as usize;
        let res_off = SILK_MAX_LAG + i * s.sflength as usize;
        let lpc_off = SILK_HISTORY + i * s.sflength as usize;

        if voiced != 0 {
            let out_end: isize;
            let scale: f32;

            if i < 2 || s.nlsf_interp_factor == 4 {
                out_end = -(i as isize) * s.sflength as isize;
                scale = ltpscale;
            } else {
                out_end = -((i - 2) as isize) * s.sflength as isize;
                scale = 1.0f32;
            }

            // when the LPC coefficients change, a re-whitening filter is used
            // to produce a residual that accounts for the change
            let mut j = -(sf[i].pitchlag) - (LTP_ORDER as i32) / 2;
            while (j as isize) < out_end {
                let jj = j as isize;
                let mut sum = frame.output[(dst_off as isize + jj) as usize];
                for k in 0..order as usize {
                    sum -= lpc_coeff[k] * frame.output[(dst_off as isize + jj - k as isize - 1) as usize];
                }
                residual[(res_off as isize + jj) as usize] =
                    av_clipf(sum, -1.0, 1.0) * scale / sf[i].gain;
                j += 1;
            }

            if out_end != 0 {
                let rescale = sf[i - 1].gain / sf[i].gain;
                let mut j = out_end;
                while j < 0 {
                    residual[(res_off as isize + j) as usize] *= rescale;
                    j += 1;
                }
            }

            // LTP synthesis
            for j in 0..s.sflength as usize {
                let mut sum = residual[res_off + j];
                for k in 0..LTP_ORDER {
                    sum += sf[i].ltptaps[k]
                        * residual[(res_off as isize + j as isize
                            - sf[i].pitchlag as isize
                            + (LTP_ORDER / 2) as isize
                            - k as isize) as usize];
                }
                residual[res_off + j] = sum;
            }
        }

        // LPC synthesis
        for j in 0..s.sflength as usize {
            let mut sum = residual[res_off + j] * sf[i].gain;
            for k in 1..=order as usize {
                sum += lpc_coeff[k - 1] * frame.lpc_history[(lpc_off as isize + j as isize - k as isize) as usize];
            }

            frame.lpc_history[lpc_off + j] = sum;
            frame.output[dst_off + j] = av_clipf(sum, -1.0, 1.0);
        }
    }

    frame.prev_voiced = voiced;
    let flength = s.flength as usize;
    frame
        .lpc_history
        .copy_within(flength..flength + SILK_HISTORY, 0);
    frame
        .output
        .copy_within(flength..flength + SILK_HISTORY, 0);

    frame.coded = true;
    s.frame[channel] = frame;
}

/// `av_clip_uintp2(x, 6)`.
#[inline]
fn av_clip_uintp2_6(a: i32) -> i32 {
    if a & !((1 << 6) - 1) != 0 {
        (!a >> 31) & ((1 << 6) - 1)
    } else {
        a
    }
}

/// `silk_unmix_ms()`.
fn silk_unmix_ms(s: &mut SilkContext, l: &mut [f32], r: &mut [f32]) {
    let flength = s.flength as usize;
    let mid_off = SILK_HISTORY - flength;
    let side_off = SILK_HISTORY - flength;
    let w0_prev = s.prev_stereo_weights[0];
    let w1_prev = s.prev_stereo_weights[1];
    let w0 = s.stereo_weights[0];
    let w1 = s.stereo_weights[1];
    let n1 = ff_silk_stereo_interp_len[s.bandwidth as usize] as usize;
    let mut i = 0;
    while i < n1 {
        let interp0 = w0_prev + (i as f32) * (w0 - w0_prev) / n1 as f32;
        let interp1 = w1_prev + (i as f32) * (w1 - w1_prev) / n1 as f32;
        let m = &s.frame[0].output;
        let sd = &s.frame[1].output;
        let inner = m[mid_off + i - 2] + 2.0 * m[mid_off + i - 1] + m[mid_off + i];
        let p0 = (0.25f64 * f64::from(inner)) as f32;

        l[i] = av_clipf(
            (1.0 + interp1) * m[mid_off + i - 1] + sd[side_off + i - 1] + interp0 * p0,
            -1.0,
            1.0,
        );
        r[i] = av_clipf(
            (1.0 - interp1) * m[mid_off + i - 1] - sd[side_off + i - 1] - interp0 * p0,
            -1.0,
            1.0,
        );
        i += 1;
    }

    while i < flength {
        let m = &s.frame[0].output;
        let sd = &s.frame[1].output;
        // C: 0.25 * (mid[i-2] + 2*mid[i-1] + mid[i]) - the sum is float, the
        // 0.25 multiply is double, rounded on assignment.
        let inner = m[mid_off + i - 2] + 2.0 * m[mid_off + i - 1] + m[mid_off + i];
        let p0 = (0.25f64 * f64::from(inner)) as f32;

        l[i] = av_clipf(
            (1.0 + w1) * m[mid_off + i - 1] + sd[side_off + i - 1] + w0 * p0,
            -1.0,
            1.0,
        );
        r[i] = av_clipf(
            (1.0 - w1) * m[mid_off + i - 1] - sd[side_off + i - 1] - w0 * p0,
            -1.0,
            1.0,
        );
        i += 1;
    }

    s.prev_stereo_weights = s.stereo_weights;
}

/// `silk_flush_frame()`.
fn silk_flush_frame(frame: &mut SilkFrame) {
    if !frame.coded {
        return;
    }

    frame.output = [0.0; 2 * SILK_HISTORY];
    frame.lpc_history = [0.0; 2 * SILK_HISTORY];

    frame.lpc = [0.0; 16];
    frame.nlsf = [0; 16];

    frame.log_gain = 0;

    frame.primarylag = 0;
    frame.prev_voiced = 0;
    frame.coded = false;
}

/// `ff_silk_decode_superframe()`: decode the LP layer of one Opus frame
/// (which may correspond to several SILK frames).
pub fn ff_silk_decode_superframe(
    s: &mut SilkContext,
    rc: &mut OpusRangeCoder,
    output0: &mut [f32],
    output1: Option<&mut [f32]>,
    bandwidth: OpusBandwidth,
    coded_channels: i32,
    duration_ms: i32,
) -> Result<i32, i32> {
    let mut active = [[0i32; 6]; 2];
    let mut redundancy = [0i32; 2];
    let nb_frames;
    let mut outputs: Vec<&mut [f32]> = Vec::new();
    outputs.push(output0);
    if let Some(o1) = output1 {
        outputs.push(o1);
    }

    if (bandwidth as i32) > OpusBandwidth::Wideband as i32 || coded_channels > 2 || duration_ms > 60 {
        return Err(-22); // AVERROR(EINVAL)
    }

    nb_frames = 1 + i32::from(duration_ms > 20) + i32::from(duration_ms > 40);
    s.subframes = duration_ms / nb_frames / 5; // 5ms subframes
    s.sflength = 20 * (bandwidth as i32 + 2);
    s.flength = s.sflength * s.subframes;
    s.bandwidth = bandwidth;
    s.wb = bandwidth == OpusBandwidth::Wideband;

    // make sure to flush the side channel when switching from mono to stereo
    if coded_channels > s.prev_coded_channels {
        silk_flush_frame(&mut s.frame[1]);
    }
    s.prev_coded_channels = coded_channels;

    // read the LP-layer header bits
    for i in 0..coded_channels as usize {
        for j in 0..nb_frames as usize {
            active[i][j] = ff_opus_rc_dec_log(rc, 1) as i32;
        }

        redundancy[i] = ff_opus_rc_dec_log(rc, 1) as i32;
    }

    // read the per-frame LBRR flags
    for i in 0..coded_channels as usize {
        if redundancy[i] != 0 && duration_ms > 20 {
            redundancy[i] = ff_opus_rc_dec_cdf(
                rc,
                if duration_ms == 40 {
                    &ff_silk_model_lbrr_flags_40
                } else {
                    &ff_silk_model_lbrr_flags_60
                },
            ) as i32;
        }
    }

    // decode the LBRR frames
    for i in 0..nb_frames {
        for j in 0..coded_channels as usize {
            if redundancy[j] & (1 << i) != 0 {
                let active1 = if j == 0 && (redundancy[1] & (1 << i)) == 0 {
                    0
                } else {
                    1
                };
                silk_decode_frame(s, rc, i, j, coded_channels, 1, active1, true);
            }
        }

        s.midonly = 0;
    }

    for i in 0..nb_frames {
        let mut j = 0usize;
        while j < coded_channels as usize && s.midonly == 0 {
            let active1 = if coded_channels > 1 { active[1][i as usize] } else { 0 };
            silk_decode_frame(s, rc, i, j, coded_channels, active[j][i as usize], active1, false);
            j += 1;
        }

        // reset the side channel if it is not coded
        if s.midonly != 0 && s.frame[1].coded {
            silk_flush_frame(&mut s.frame[1]);
        }

        if coded_channels == 1 || s.output_channels == 1 {
            let flength = s.flength as usize;
            for j in 0..s.output_channels as usize {
                outputs[j][i as usize * flength..i as usize * flength + flength].copy_from_slice(
                    &s.frame[0].output[SILK_HISTORY - flength - 2..SILK_HISTORY - 2],
                );
            }
        } else {
            let flength = s.flength as usize;
            let base = i as usize * flength;
            let (l, r) = outputs.split_at_mut(1);
            silk_unmix_ms(
                s,
                &mut l[0][base..base + flength],
                &mut r[0][base..base + flength],
            );
        }

        s.midonly = 0;
    }

    Ok(nb_frames * s.flength)
}
