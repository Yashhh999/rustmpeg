//! `libavcodec/ac3.c` + `ac3.h` + `ac3defs.h` - literal port of FFmpeg
//! release/9.1: shared AC-3/E-AC-3 bit-allocation tables and helpers.
//!
//! # Coverage
//!
//! * [`FF_AC3_BAND_START_TAB`], [`FF_AC3_BIN_TO_BAND_TAB`] (public, as in
//!   `ac3tab.h`) and the file-local log-add / hearing-threshold tables.
//! * [`ff_ac3_bit_alloc_calc_psd`]: exponent-to-PSD mapping and critical-band
//!   integration with log-add.
//! * [`ff_ac3_bit_alloc_calc_mask`]: excitation function, masking curve and
//!   delta bit allocation.
//!
//! # Documented limits
//!
//! * `av_log()` calls are omitted (the port has no log context).
//! * C takes raw pointers and performs no bounds checking; Rust takes slices
//!   and panics when `psd`, `band_psd`, `mask` or the DBA arrays are shorter
//!   than the indices the C code reads. Callers must provide the upstream
//!   sizes (256/`AC3_CRITICAL_BANDS` entries, `end <= 253`, `start >= 0`).
//! * `AC3BitAllocParameters` is passed by shared reference: the C functions
//!   only read it.
//!
//! # Traps
//!
//! * `ff_ac3_bit_alloc_calc_mask()` returns `AVERROR_INVALIDDATA` when
//!   `end <= 0`, but `-1` for an invalid delta bit allocation (more than 8
//!   segments, or a segment running past `AC3_CRITICAL_BANDS`).
//! * The first 28 critical bands hold one coefficient each; for `end <= 28`
//!   `ff_ac3_bit_alloc_calc_psd()` returns immediately after copying them.
//! * `excite[]` and `mask[]` are `int16_t` in C, so every assignment keeps
//!   the truncating `i32 as i16` conversion (including the DBA delta add).
//! * DBA values `>= 4` use `(value - 3) * 128`, values `< 4` use
//!   `(value - 4) * 128`.

// Casts mirror the C implicit int -> int16_t conversions of the original code.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `AC3_CRITICAL_BANDS` (`ac3defs.h`).
pub const AC3_CRITICAL_BANDS: usize = 50;

/// Delta bit allocation strategy (`AC3DeltaStrategy`, `ac3defs.h`).
pub const DBA_REUSE: i32 = 0;
/// `DBA_NEW`.
pub const DBA_NEW: i32 = 1;
/// `DBA_NONE`.
pub const DBA_NONE: i32 = 2;
/// `DBA_RESERVED`.
pub const DBA_RESERVED: i32 = 3;

/// `AC3BitAllocParameters` (`ac3.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AC3BitAllocParameters {
    /// Sample-rate code.
    pub sr_code: i32,
    /// Sample-rate shift used to index the hearing threshold table.
    pub sr_shift: i32,
    /// Slow gain.
    pub slow_gain: i32,
    /// Slow decay.
    pub slow_decay: i32,
    /// Fast decay.
    pub fast_decay: i32,
    /// Bits per bit allocated.
    pub db_per_bit: i32,
    /// Floor.
    pub floor: i32,
    /// Coupling fast leak.
    pub cpl_fast_leak: i32,
    /// Coupling slow leak.
    pub cpl_slow_leak: i32,
}

/// Starting frequency coefficient bin for each critical band
/// (`ff_ac3_band_start_tab`).
pub const FF_AC3_BAND_START_TAB: [u8; AC3_CRITICAL_BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 31, 34, 37, 40, 43, 46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181,
    205, 229, 253,
];

/// Map each frequency coefficient bin to the critical band that contains it
/// (`ff_ac3_bin_to_band_tab`).
pub const FF_AC3_BIN_TO_BAND_TAB: [u8; 253] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 32, 32, 32, 33, 33, 33, 34, 34, 34, 35,
    35, 35, 35, 35, 35, 36, 36, 36, 36, 36, 36, 37, 37, 37, 37, 37, 37, 38, 38, 38, 38, 38, 38, 39,
    39, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 42,
    42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 43, 44,
    44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
    45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46,
    46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 46, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47,
    47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 47, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48,
    48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49,
    49, 49, 49, 49, 49, 49, 49, 49, 49, 49, 49,
];

/// `ac3_log_add_tab` (file-local in `ac3.c`).
const AC3_LOG_ADD_TAB: [u8; 260] = [
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 52, 51, 50, 49, 48, 47, 47, 46, 45, 44, 44,
    43, 42, 41, 41, 40, 39, 38, 38, 37, 36, 36, 35, 35, 34, 33, 33, 32, 32, 31, 30, 30, 29, 29, 28,
    28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23, 22, 22, 21, 21, 21, 20, 20, 19, 19, 19, 18, 18, 18,
    17, 17, 17, 16, 16, 16, 15, 15, 15, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 11, 11, 11, 11,
    10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6,
    5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
];

/// `ac3_hearing_threshold_tab` (file-local in `ac3.c`).
const AC3_HEARING_THRESHOLD_TAB: [[u16; 3]; AC3_CRITICAL_BANDS] = [
    [1232, 1264, 1408],
    [1232, 1264, 1408],
    [1088, 1120, 1200],
    [1024, 1040, 1104],
    [992, 992, 1056],
    [960, 976, 1008],
    [944, 960, 992],
    [944, 944, 976],
    [928, 944, 960],
    [928, 928, 944],
    [928, 928, 944],
    [928, 928, 944],
    [928, 928, 928],
    [912, 928, 928],
    [912, 912, 928],
    [912, 912, 928],
    [896, 912, 928],
    [896, 896, 928],
    [880, 896, 928],
    [880, 896, 928],
    [864, 880, 912],
    [864, 880, 912],
    [848, 864, 912],
    [848, 864, 912],
    [832, 848, 896],
    [832, 848, 896],
    [816, 832, 896],
    [800, 832, 880],
    [784, 800, 864],
    [768, 784, 848],
    [752, 768, 832],
    [752, 752, 816],
    [752, 752, 800],
    [752, 752, 784],
    [768, 752, 768],
    [784, 768, 752],
    [832, 800, 752],
    [912, 848, 752],
    [992, 912, 768],
    [1056, 992, 784],
    [1120, 1056, 816],
    [1168, 1104, 848],
    [1184, 1184, 960],
    [1120, 1168, 1040],
    [1088, 1120, 1136],
    [1088, 1088, 1184],
    [1312, 1152, 1120],
    [2048, 1584, 1088],
    [2112, 2112, 1104],
    [2112, 2112, 1248],
];

/// `calc_lowcomp1()` (`ac3.c`).
fn calc_lowcomp1(mut a: i32, b0: i32, b1: i32, c: i32) -> i32 {
    if b0 + 256 == b1 {
        a = c;
    } else if b0 > b1 {
        a = (a - 64).max(0);
    }
    a
}

/// `calc_lowcomp()` (`ac3.c`).
fn calc_lowcomp(a: i32, b0: i32, b1: i32, bin: i32) -> i32 {
    if bin < 7 {
        calc_lowcomp1(a, b0, b1, 384)
    } else if bin < 20 {
        calc_lowcomp1(a, b0, b1, 320)
    } else {
        (a - 128).max(0)
    }
}

/// `ff_ac3_bit_alloc_calc_psd()`: exponent mapping to PSD and integration into
/// critical bands.
///
/// `exp`, `psd` and `band_psd` must have the upstream sizes (`AC3_MAX_COEFS`
/// = 256 for `exp`/`psd`, `AC3_CRITICAL_BANDS` = 50 or more for `band_psd`);
/// `start`/`end` must be in `0..=253` with `start <= end`.
pub fn ff_ac3_bit_alloc_calc_psd(
    exp: &[i8],
    start: i32,
    end: i32,
    psd: &mut [i16],
    band_psd: &mut [i16],
) {
    /* exponent mapping to PSD */
    for bin in start..end {
        psd[bin as usize] = (3072 - (i32::from(exp[bin as usize]) << 7)) as i16;
    }

    /* PSD integration */
    /* the first 28 bands have one coefficient each */
    let mut bin = start;
    let first_band_end = end.min(28);
    while bin < first_band_end {
        band_psd[bin as usize] = psd[bin as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }

    let mut band = usize::from(FF_AC3_BIN_TO_BAND_TAB[bin as usize]);
    loop {
        let mut v = i32::from(psd[bin as usize]);
        bin += 1;
        let band_end = i32::from(FF_AC3_BAND_START_TAB[band + 1]).min(end);
        while bin < band_end {
            let p = i32::from(psd[bin as usize]);
            let max = v.max(p);
            /* logadd */
            let adr = (max - ((v + p + 1) >> 1)).min(255);
            v = max + i32::from(AC3_LOG_ADD_TAB[adr as usize]);
            bin += 1;
        }
        band_psd[band] = v as i16;
        band += 1;
        if end <= i32::from(FF_AC3_BAND_START_TAB[band]) {
            break;
        }
    }
}

/// `ff_ac3_bit_alloc_calc_mask()`: excitation function and masking curve.
///
/// Returns `0` on success, [`AVERROR_INVALIDDATA`] when `end <= 0`, or `-1`
/// for invalid delta bit allocation parameters.
#[allow(clippy::too_many_arguments)]
pub fn ff_ac3_bit_alloc_calc_mask(
    s: &AC3BitAllocParameters,
    band_psd: &[i16],
    start: i32,
    end: i32,
    fast_gain: i32,
    is_lfe: i32,
    dba_mode: i32,
    dba_nsegs: i32,
    dba_offsets: &[u8],
    dba_lengths: &[u8],
    dba_values: &[u8],
    mask: &mut [i16],
) -> i32 {
    let mut excite = [0i16; AC3_CRITICAL_BANDS]; /* excitation */
    let mut begin: i32;
    let mut lowcomp;
    let mut fastleak = 0;
    let mut slowleak = 0;

    if end <= 0 {
        return AVERROR_INVALIDDATA;
    }

    /* excitation function */
    let band_start = i32::from(FF_AC3_BIN_TO_BAND_TAB[start as usize]);
    let band_end = i32::from(FF_AC3_BIN_TO_BAND_TAB[(end - 1) as usize]) + 1;

    if band_start == 0 {
        lowcomp = 0;
        lowcomp = calc_lowcomp1(lowcomp, i32::from(band_psd[0]), i32::from(band_psd[1]), 384);
        excite[0] = (i32::from(band_psd[0]) - fast_gain - lowcomp) as i16;
        lowcomp = calc_lowcomp1(lowcomp, i32::from(band_psd[1]), i32::from(band_psd[2]), 384);
        excite[1] = (i32::from(band_psd[1]) - fast_gain - lowcomp) as i16;
        begin = 7;
        for band in 2i32..7 {
            let b = band as usize;
            if !(is_lfe != 0 && band == 6) {
                lowcomp = calc_lowcomp1(
                    lowcomp,
                    i32::from(band_psd[b]),
                    i32::from(band_psd[b + 1]),
                    384,
                );
            }
            fastleak = i32::from(band_psd[b]) - fast_gain;
            slowleak = i32::from(band_psd[b]) - s.slow_gain;
            excite[b] = (fastleak - lowcomp) as i16;
            if !(is_lfe != 0 && band == 6) && band_psd[b] <= band_psd[b + 1] {
                begin = band + 1;
                break;
            }
        }

        let end1 = band_end.min(22);
        for band in begin..end1 {
            let b = band as usize;
            if !(is_lfe != 0 && band == 6) {
                lowcomp = calc_lowcomp(
                    lowcomp,
                    i32::from(band_psd[b]),
                    i32::from(band_psd[b + 1]),
                    band,
                );
            }
            fastleak = (fastleak - s.fast_decay).max(i32::from(band_psd[b]) - fast_gain);
            slowleak = (slowleak - s.slow_decay).max(i32::from(band_psd[b]) - s.slow_gain);
            excite[b] = (fastleak - lowcomp).max(slowleak) as i16;
        }
        begin = 22;
    } else {
        /* coupling channel */
        begin = band_start;
        fastleak = (s.cpl_fast_leak << 8) + 768;
        slowleak = (s.cpl_slow_leak << 8) + 768;
    }

    for band in begin..band_end {
        let b = band as usize;
        fastleak = (fastleak - s.fast_decay).max(i32::from(band_psd[b]) - fast_gain);
        slowleak = (slowleak - s.slow_decay).max(i32::from(band_psd[b]) - s.slow_gain);
        excite[b] = fastleak.max(slowleak) as i16;
    }

    /* compute masking curve */

    for band in band_start..band_end {
        let tmp = s.db_per_bit - i32::from(band_psd[band as usize]);
        if tmp > 0 {
            excite[band as usize] = (i32::from(excite[band as usize]) + (tmp >> 2)) as i16;
        }
        let threshold =
            AC3_HEARING_THRESHOLD_TAB[(band >> s.sr_shift) as usize][s.sr_code as usize];
        mask[band as usize] = i32::from(threshold).max(i32::from(excite[band as usize])) as i16;
    }

    /* delta bit allocation */

    if dba_mode == DBA_REUSE || dba_mode == DBA_NEW {
        if dba_nsegs > 8 {
            return -1;
        }
        let mut band = band_start;
        for seg in 0..dba_nsegs {
            let seg = seg as usize;
            band += i32::from(dba_offsets[seg]);
            if band >= AC3_CRITICAL_BANDS as i32
                || i32::from(dba_lengths[seg]) > AC3_CRITICAL_BANDS as i32 - band
            {
                return -1;
            }
            let delta = if dba_values[seg] >= 4 {
                (i32::from(dba_values[seg]) - 3) * 128
            } else {
                (i32::from(dba_values[seg]) - 4) * 128
            };
            for _ in 0..dba_lengths[seg] {
                mask[band as usize] = (i32::from(mask[band as usize]) + delta) as i16;
                band += 1;
            }
        }
    }
    0
}
