//! `libavcodec/opus/pvq.c` + `pvq.h` (release/9.1) - the CELT pyramid vector
//! quantizer, decoder path (`quant_band_template` with `quant = 0`), plus the
//! shared helpers `celt.c`/`dec_celt.c` use.
//!
//! Rust mapping notes:
//! * The C code passes raw `float *` pointers into `CeltFrame` block
//!   coefficient arrays, `norm1`/`norm2` scratch and `lowband_scratch`, and
//!   relies on several of them aliasing (`Y = X + N`, folding source vs
//!   destination). The port keeps every one of those buffers in a single flat
//!   arena and passes offsets, which preserves the exact read/write order
//!   while staying borrow-checker friendly.
//! * `av_always_inline` template instantiations are ordinary functions here.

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

use crate::opus_celt::{celt_renormalize_vector, celt_rng, CeltSpread};use crate::opus_rc::{
    ff_opus_rc_dec_log, ff_opus_rc_dec_uint, ff_opus_rc_dec_uint_step,
    ff_opus_rc_dec_uint_tri, ff_opus_rc_get_raw, mul16, opus_ilog, opus_rc_tell_frac,
    OpusRangeCoder,
};
use crate::opus_tables::{
    ff_celt_bit_deinterleave, ff_celt_bit_interleave, ff_celt_cache_bits,
    ff_celt_cache_index, ff_celt_hadamard_order, ff_celt_log_freq_range, ff_celt_pvq_u_row,
    ff_celt_qn_exp2,
};

/// `CELT_MAX_BANDS`.
pub const CELT_MAX_BANDS: usize = 21;
/// `CELT_QTHETA_OFFSET`.
pub const CELT_QTHETA_OFFSET: i32 = 4;
/// `CELT_QTHETA_OFFSET_TWOPHASE`.
pub const CELT_QTHETA_OFFSET_TWOPHASE: i32 = 16;

/// Arena segment for the first band channel (`X`).
pub const QA_X: usize = 0;/// Arena segment for the second band channel (`Y`).
pub const QA_Y: usize = 960;
/// Arena segment for `norm1`.
pub const QA_N1: usize = 1920;
/// Arena segment for `norm2`.
pub const QA_N2: usize = 2720;
/// Arena segment for `lowband_scratch`.
pub const QA_SCR: usize = 3520;
/// Total arena length.
pub const QA_LEN: usize = 3696;

/// `ROUND_MUL16(a, b)`: `((MUL16(a, b) + 16384) >> 15)`.
#[inline]
#[must_use]
pub fn round_mul16(a: i32, b: i32) -> i32 {
    mul16(a, b).wrapping_add(16384) >> 15
}

/// `ff_celt_pvq_u_row[n][k]` with the C 15-row table.
///
/// C indexes the row table directly; row indices above 14 would be out of
/// bounds (the codec invariant `min(N, K) <= 14` makes that unreachable).
/// Clamping keeps the port panic-free for corrupt input.
#[inline]
#[must_use]
pub fn pvq_u_row(n: usize) -> &'static [u32] {
    ff_celt_pvq_u_row(n.min(14))
}

/// `row[n][k]` with a bounds check (C relies on the table invariants).
#[inline]
fn u(n: usize, k: usize) -> u32 {
    pvq_u_row(n).get(k).copied().unwrap_or(0)
}

/// `CELT_PVQ_U(n, k)` = `ff_celt_pvq_u_row[min(n, k)][max(n, k)]`.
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

/// `celt_exp_rotation()` (decode direction).
fn celt_exp_rotation(
    mem: &mut [f32],
    off: usize,
    len: usize,
    stride: usize,
    k: usize,
    spread: CeltSpread,
) {
    let mut stride2 = 0usize;

    if 2 * k >= len || spread == CeltSpread::None {
        return;
    }

    let gain = len as f32 / (len + (20 - 5 * spread as usize) * k) as f32;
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
        if stride2 != 0 {
            celt_exp_rotation_impl(mem, off + i * len, len, stride2, s, c);
        }
        celt_exp_rotation_impl(mem, off + i * len, len, 1, c, s);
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

/// `celt_stereo_merge()` on two arena segments.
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
            // Lots of pulses case
            let p = u(n, k + 1);
            let s = -i32::from(i >= p);
            i = i.wrapping_sub(p & (s as u32));

            // Count how many pulses were placed in this dimension.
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
            // Lots of dimensions case
            let p = u(k, n);
            let q = u(k + 1, n);

            if p <= i && i < q {
                i -= p;
                y[yi] = 0;
                yi += 1;
            } else {
                // Are the pulses in this dimension negative?
                let s = -i32::from(i >= q);
                i = i.wrapping_sub(q & (s as u32));

                // Count how many pulses were placed in this dimension.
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

    // n == 2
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

    // n == 1
    let s = -(i as i32);
    let val = ((k as i32 + s) ^ s) as i32;
    norm = norm.wrapping_add((val as u64).wrapping_mul(val as u64));
    y[yi] = val;

    norm
}

/// `celt_decode_pulses()`: returns the norm as float.
pub fn celt_decode_pulses(rc: &mut OpusRangeCoder, y: &mut [i32], n: usize, k: usize) -> f32 {
    let idx = ff_opus_rc_dec_uint(rc, celt_pvq_v(n, k));
    celt_cwrsi(n, k, idx, y) as f32
}

/// `celt_alg_unquant()`: decode a band's pulse vector.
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
    let norm = celt_decode_pulses(rc, &mut pvq.qcoeff, n, k);
    let gain = gain / norm.sqrt();
    celt_normalize_residual(&pvq.qcoeff[..n], &mut mem[off..off + n], n, gain);
    celt_exp_rotation(mem, off, n, blocks, k, spread);
    celt_extract_collapse_mask(&pvq.qcoeff[..n], n, blocks)
}

/// `CeltPVQ` (decoder subset: the `pvq_search` encoder hook is absent).
#[derive(Clone)]
pub struct CeltPVQ {
    /// `qcoeff`.
    pub qcoeff: [i32; 256],
    /// `hadamard_tmp`.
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

/// Mutable per-band state passed down the recursive PVQ search (the C code
/// reaches these through `CeltFrame *f`).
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
    pub apply_phase_inv: bool,
    /// `f->block[j].lin_energy[band]` for j = 0, 1.
    pub lin_energy: [f32; 2],
}

/// `quant_band_template()` with `quant = 0`.
#[allow(clippy::too_many_arguments)]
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
                sign = ff_opus_rc_get_raw(rc, 1) as i32;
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
            if let Some(lo) = lowband_off {
                celt_haar1(mem, lo, n as i32 >> k, 1 << k);
            }
            fill = u32::from(ff_celt_bit_interleave[(fill & 0xF) as usize])
                | u32::from(ff_celt_bit_interleave[(fill >> 4) as usize]) << 2;
        }
        blocks >>= recombine;
        n_b <<= recombine;

        // Increasing the time resolution
        while (n_b & 1) == 0 && tf_change < 0 {
            if let Some(lo) = lowband_off {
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
            if let Some(lo) = lowband_off {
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
        let mut itheta = 0i32;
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
            if stereo && n > 2 {
                itheta = ff_opus_rc_dec_uint_step(rc, qn / 2) as i32;
            } else if stereo || b0 > 1 {
                itheta = ff_opus_rc_dec_uint(rc, (qn + 1) as u32) as i32;
            } else {
                itheta = ff_opus_rc_dec_uint_tri(rc, qn) as i32;
            }
            itheta = itheta * 16384 / qn;
        } else if stereo {
            inv = if b > 2 << 3 && st.remaining2 > 2 << 3 {
                ff_opus_rc_dec_log(rc, 2) as i32
            } else {
                0
            };
            inv = if st.apply_phase_inv { inv } else { 0 };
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
                sign = ff_opus_rc_get_raw(rc, 1) as i32;
            }
            let sign = 1 - 2 * sign;
            cm = quant_band(
                mem, pvq, rc, st, band, x2, None, n, mbits, blocks, lowband_off, duration,
                lowband_out_off, level, gain, lowband_scratch, orig_fill,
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
                    lowband_scratch, fill,
                );
                rebalance = mbits - (rebalance - st.remaining2);
                if rebalance > 3 << 3 && itheta != 0 {
                    sbits += rebalance - (3 << 3);
                }
                let cmt = quant_band(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks,
                );
                let shift = ((b0 >> 1) & (i32::from(stereo) - 1)).clamp(0, 31) as u32;
                cm |= cmt << shift;
            } else {
                cm = quant_band(
                    mem, pvq, rc, st, band, y_off, None, n, sbits, blocks, next_lowband2,
                    duration, None, next_level, gain * side, lowband_scratch, fill >> blocks,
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
                    lowband_scratch, fill,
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
            cm = celt_alg_unquant(mem, x_off, pvq, rc, n, k, st.spread, blocks, gain);
        } else {
            // If there's no pulse, fill the band anyway
            let cm_mask = (1u32 << blocks) - 1;
            fill &= cm_mask;
            if fill != 0 {
                if lowband_off.is_none() {
                    // Noise
                    for i in 0..n {
                        mem[x_off + i] = (celt_rng(st) as i32 >> 20) as f32;
                    }
                    cm = cm_mask;
                } else {
                    // Folded spectrum
                    let lo = lowband_off.unwrap();
                    for i in 0..n {
                        // About 48 dB below the "normal" folding level
                        mem[x_off + i] = mem[lo + i]
                            + if (celt_rng(st) & 0x8000) != 0 {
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

/// Public entry used by `ff_celt_quant_bands`: decode one band.
#[allow(clippy::too_many_arguments)]
pub fn quant_band_decode(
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
        lowband_out_off, level, gain, lowband_scratch, fill,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values verified against the C decoder (release/9.1).
    #[test]
    fn pvq_v_matches_c() {
        assert_eq!(celt_pvq_v(4, 14), 7392);
        assert_eq!(celt_pvq_v(8, 32), 1_793_234_944);
        assert_eq!(celt_pvq_v(3, 128), 65538);
        assert_eq!(celt_pvq_v(2, 1), 4);
        assert_eq!(celt_pvq_v(1, 1), 2);
    }

    /// `celt_cwrsi(4, 14, 4386)` from the C decoder: y = -8 0 3 3, norm = 82.
    #[test]
    fn cwrsi_golden() {
        let mut y = [0i32; 8];
        let norm = celt_cwrsi(4, 14, 4386, &mut y);
        assert_eq!(norm, 82);
        assert_eq!(&y[..4], &[-8, 0, 3, 3]);
    }

    /// `celt_cwrsi(8, 32, 1420691287)` from the C decoder.
    #[test]
    fn cwrsi_golden_8_32() {
        let mut y = [0i32; 8];
        let norm = celt_cwrsi(8, 32, 1_420_691_287, &mut y);
        assert_eq!(norm, 404);
        assert_eq!(y, [-3, 3, 0, -19, 0, -3, 0, -4]);
    }

    #[test]
    fn round_mul16_matches_c_macro() {
        // ((MUL16(a, b) + 16384) >> 15)
        assert_eq!(round_mul16(100, 200), ((100 * 200) + 16384) >> 15);
        assert_eq!(round_mul16(-626, 1000), ((-626 * 1000) + 16384) >> 15);
    }
}
