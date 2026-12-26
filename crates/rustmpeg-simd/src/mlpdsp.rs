//! MLP / TrueHD DSP kernels.
//!
//! Port of the `FFmpeg` release/9.1 C reference `libavcodec/mlpdsp.c`, the
//! x86 assembly `libavcodec/x86/mlpdsp.asm` (SSE4.1 and AVX2+BMI2
//! `ff_mlp_rematrix_channel`) and the x86 inline-asm path in
//! `libavcodec/x86/mlpdsp_init.c` (`mlp_filter_channel_x86`).
//!
//! ## Kernels
//!
//! | C reference | SIMD port | notes |
//! |---|---|---|
//! | `mlp_filter_channel` (static) | [`mlp_filter_channel_sse41`] / [`mlp_filter_channel_avx2`] | FIR+IIR dot products via `pmuldq` / `vpmuldq`. Upstream's x86 path (`mlp_filter_channel_x86`) is a *scalar* jump-table rewrite, not SIMD; the dot-product kernels here are a bit-exact enhancement (integer addition is associative, so the summation order is irrelevant). |
//! | `ff_mlp_rematrix_channel` | [`mlp_rematrix_channel_sse4`] / [`mlp_rematrix_channel_avx2`] | Direct port of the `REMATRIX` / `LOOP_END` / `LOOP_SHIFT_END` macros: a 4-wide (`maxchan < 4`) or 8-wide dot product plus a scalar epilogue, with optional noise insertion. |
//! | `ff_mlp_pack_output` | *(scalar only)* | Upstream ships no SIMD pack (`mlp_select_pack_output` always returns `ff_mlp_pack_output`). |
//!
//! ## Bit-exactness notes
//!
//! * All integer accumulation is wrapping two's-complement, matching the asm
//!   (`paddq`, 64-bit `add`) and the C `int64_t` (gcc/clang wrap). The scalar
//!   references use `wrapping_*` so they never panic on adversarial inputs.
//! * `accum >> 14` and `accum >> filter_shift` are arithmetic (signed) shifts.
//! * The noise term `noise_buffer[index] * (1 << (matrix_noise_shift + 7))`
//!   is evaluated as an `i64` shift. For the valid bitstream range
//!   `matrix_noise_shift in 0..=15` (shift `7..=22`) the `int` product is
//!   exact, so this is bit-identical to the C reference; outside that range
//!   it matches the asm's 64-bit `SHLX` (count mod 64) where the C `int`
//!   shift is undefined.
//! * `((accum >> 14) & mask) + *bypassed_lsbs` is computed in `i64` and
//!   truncated to `i32` on store. This is identical to the asm's 32-bit
//!   `and`/`add`/`mov` epilogue because truncation to 32 bits commutes with
//!   the 32-bit mask and the (wrapping) add.
//! * Unaligned loads only (`_mm_loadu_*` / `_mm256_loadu_*`); results are
//!   identical to the asm `movdqa` paths for any pointer alignment.
//!
//! ## Layout contract (mirrors `mlpdec.c`)
//!
//! * `samples` / `sample_buffer` are row-major `[blockpos][MAX_CHANNELS]`
//!   flat buffers: element `(i, ch)` lives at `i * MAX_CHANNELS + ch`.
//! * `bypassed_lsbs` is likewise `[blockpos][MAX_CHANNELS]`; the C caller
//!   passes `&bypassed_lsbs[0][mat]` and strides by `MAX_CHANNELS`, i.e.
//!   column `bypass_mat`.
//! * `fir` / `iir` are per-channel filter-state buffers of length
//!   `MAX_BLOCKSIZE + MAX_FIR_ORDER`; the write cursor starts at
//!   `MAX_BLOCKSIZE` and grows backwards (as in `mlpdsp.c` / `mlpdec.c`).
//! * `noise_buffer` has `MAX_BLOCKSIZE_POW2` entries (filled by
//!   `fill_noise_buffer`).
//!
//! ## Preconditions (all kernels)
//!
//! * `firorder <= MAX_FIR_ORDER`, `iirorder <= MAX_IIR_ORDER`,
//!   `blocksize <= MAX_BLOCKSIZE`, `channel < MAX_CHANNELS`,
//!   `samples.len() >= blocksize * MAX_CHANNELS`,
//!   `fir.len() >= MAX_BLOCKSIZE + MAX_FIR_ORDER` (same for `iir`),
//!   `fircoeff.len() >= MAX_FIR_ORDER` (same for `iircoeff`).
//! * rematrix: `dest_ch < MAX_CHANNELS`, `bypass_mat < MAX_CHANNELS`,
//!   `maxchan < MAX_CHANNELS`, `coeffs.len() >= MAX_CHANNELS`,
//!   `bypassed_lsbs.len() >= blockpos * MAX_CHANNELS`,
//!   `noise_buffer.len() >= MAX_BLOCKSIZE_POW2`, and
//!   `1 <= access_unit_size_pow2 <= MAX_BLOCKSIZE_POW2` (the decoder
//!   validates the upper bound; a power of two is assumed, exactly as the
//!   C reference and the asm do).
//! * pack: `max_matrix_channel < MAX_CHANNELS`,
//!   `ch_assign.len() >= MAX_CHANNELS`, `output_shift.len() >= MAX_CHANNELS`,
//!   `sample_buffer.len() >= blockpos * MAX_CHANNELS`, and `data` large
//!   enough for `blockpos * (max_matrix_channel + 1)` samples
//!   (4 bytes each when `is32`, else 2).

/// `MAX_CHANNELS` (libavcodec/mlp.h): MLP 5.1+2 noise / TrueHD 7.1.
pub const MAX_CHANNELS: usize = 8;
/// `MAX_BLOCKSIZE` = `40 * MAX_RATEFACTOR` = 160.
pub const MAX_BLOCKSIZE: usize = 160;
/// `MAX_BLOCKSIZE_POW2` = `64 * MAX_RATEFACTOR` = 256.
pub const MAX_BLOCKSIZE_POW2: usize = 256;
/// `MAX_FIR_ORDER` (maximum FIR taps).
pub const MAX_FIR_ORDER: usize = 8;
/// `MAX_IIR_ORDER` (maximum IIR taps).
pub const MAX_IIR_ORDER: usize = 4;
/// `NUM_FILTERS` (FIR + IIR).
pub const NUM_FILTERS: usize = 2;

/// `MSB_MASK(bits)` = `-(1 << bits)` (libavcodec/mlpdec.c).
///
/// `wrapping_shl` reproduces the x86 shift-count masking the C code relies
/// on for out-of-range `bits` (the decoder only ever passes `0..=15`).
#[inline]
pub const fn msb_mask(bits: u32) -> i32 {
    (1i32.wrapping_shl(bits)).wrapping_neg()
}

// ---------------------------------------------------------------------------
// mlp_filter_channel  (libavcodec/mlpdsp.c, static C reference)
// ---------------------------------------------------------------------------

/// Scalar C reference: `mlp_filter_channel` (libavcodec/mlpdsp.c).
///
/// FIR + IIR prediction on one channel of an interleaved sample buffer.
/// `fir` / `iir` are the state buffers; the write cursor starts at
/// `MAX_BLOCKSIZE` and walks backwards. Wrapping `i64` accumulation matches
/// the C `int64_t` (and the x86 inline-asm `add`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mlp_filter_channel_scalar(
    fir: &mut [i32],
    iir: &mut [i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &mut [i32],
    channel: usize,
) {
    let mut firpos = MAX_BLOCKSIZE;
    let mut iirpos = MAX_BLOCKSIZE;

    for i in 0..blocksize {
        let residual = i64::from(samples[i * MAX_CHANNELS + channel]);
        let mut accum: i64 = 0;

        for order in 0..firorder {
            accum = accum.wrapping_add(
                i64::from(fir[firpos + order]) * i64::from(fircoeff[order]),
            );
        }
        for order in 0..iirorder {
            accum = accum.wrapping_add(
                i64::from(iir[iirpos + order]) * i64::from(iircoeff[order]),
            );
        }

        // C: accum = accum >> filter_shift;  (arithmetic shift; x86 SHR masks
        // the count mod 64, reproduced by wrapping_shr).
        accum = accum.wrapping_shr(filter_shift);
        // C: result = (accum + residual) & mask;  (int64 sum, int32 mask
        // sign-extended, truncated to int32 on store).
        let result = (accum.wrapping_add(residual) & i64::from(mask)) as i32;

        firpos -= 1;
        fir[firpos] = result;
        iirpos -= 1;
        // C: *--iirbuf = result - accum;  (int64 subtract, int32 truncate).
        iir[iirpos] = i64::from(result).wrapping_sub(accum) as i32;

        samples[i * MAX_CHANNELS + channel] = result;
    }
}

/// Runtime-dispatched `mlp_filter_channel`.
///
/// Selects the AVX2 / SSE4.1 dot-product kernels when the CPU supports them
/// (honouring the `rustmpeg_util::cpu` force/mask overrides), else the scalar
/// C reference. Bit-exact with [`mlp_filter_channel_scalar`] for every input.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mlp_filter_channel(
    fir: &mut [i32],
    iir: &mut [i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &mut [i32],
    channel: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // Validate the buffer/order preconditions so this safe entry point
        // never reaches the raw-pointer SIMD kernels with out-of-bounds
        // buffers. Invalid input falls through to the scalar reference, which
        // bounds-checks (panics) instead of invoking UB.
        let valid = blocksize <= MAX_BLOCKSIZE
            && channel < MAX_CHANNELS
            && fir.len() >= MAX_BLOCKSIZE + MAX_FIR_ORDER
            && iir.len() >= MAX_BLOCKSIZE + MAX_FIR_ORDER
            && samples.len() >= blocksize * MAX_CHANNELS
            && fircoeff.len() >= firorder
            && iircoeff.len() >= iirorder;
        if valid {
            if crate::dispatch::has_avx2() && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present at runtime (is_x86_feature_detected)
                // and `valid` holds, so the SIMD raw-pointer accesses are in
                // bounds.
                unsafe {
                    return mlp_filter_channel_avx2(
                        fir, iir, fircoeff, iircoeff, firorder, iirorder, filter_shift, mask,
                        blocksize, samples, channel,
                    );
                }
            }
            if crate::dispatch::has_sse41() && std::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 is present at runtime and `valid` holds.
                unsafe {
                    return mlp_filter_channel_sse41(
                        fir, iir, fircoeff, iircoeff, firorder, iirorder, filter_shift, mask,
                        blocksize, samples, channel,
                    );
                }
            }
        }
    }
    mlp_filter_channel_scalar(
        fir, iir, fircoeff, iircoeff, firorder, iirorder, filter_shift, mask, blocksize,
        samples, channel,
    )
}

// ---------------------------------------------------------------------------
// ff_mlp_rematrix_channel  (libavcodec/mlpdsp.c + libavcodec/x86/mlpdsp.asm)
// ---------------------------------------------------------------------------

/// Scalar C reference: `ff_mlp_rematrix_channel` (libavcodec/mlpdsp.c).
///
/// Applies one primitive matrix to `blockpos` interleaved samples, optionally
/// adding a noise term and the per-matrix bypassed LSB column.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mlp_rematrix_channel_scalar(
    samples: &mut [i32],
    coeffs: &[i32],
    bypassed_lsbs: &[u8],
    noise_buffer: &[i8],
    index: i32,
    dest_ch: usize,
    bypass_mat: usize,
    blockpos: usize,
    maxchan: usize,
    matrix_noise_shift: i32,
    access_unit_size_pow2: usize,
    mask: i32,
) {
    let mut index = index;
    let index2 = index.wrapping_mul(2).wrapping_add(1);
    let pow2_mask = access_unit_size_pow2 as i32 - 1;

    for i in 0..blockpos {
        let mut accum: i64 = 0;
        for src_ch in 0..=maxchan {
            accum = accum.wrapping_add(
                i64::from(samples[i * MAX_CHANNELS + src_ch]) * i64::from(coeffs[src_ch]),
            );
        }

        if matrix_noise_shift != 0 {
            index &= pow2_mask;
            // C: accum += noise_buffer[index] * (1 << (matrix_noise_shift + 7));
            // i64 shift == the C int product for the valid range (see module
            // docs) and == the asm's 64-bit SHLX outside it.
            let noise = i64::from(noise_buffer[index as usize]);
            accum = accum.wrapping_add(
                noise.wrapping_shl(matrix_noise_shift.wrapping_add(7) as u32),
            );
            index = index.wrapping_add(index2);
        }

        // C: samples[dest_ch] = ((accum >> 14) & mask) + *bypassed_lsbs;
        let blsb = i64::from(bypassed_lsbs[i * MAX_CHANNELS + bypass_mat]);
        samples[i * MAX_CHANNELS + dest_ch] =
            (accum.wrapping_shr(14) & i64::from(mask)).wrapping_add(blsb) as i32;
    }
}

/// Runtime-dispatched `ff_mlp_rematrix_channel`.
///
/// Mirrors `ff_mlpdsp_init_x86`: the AVX2 kernel requires AVX2 **and** BMI2
/// (`EXTERNAL_AVX2_FAST(cpu_flags) && cpu_flags & AV_CPU_FLAG_BMI2`), the SSE4
/// kernel requires SSE4.1, otherwise the scalar C reference runs.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn mlp_rematrix_channel(
    samples: &mut [i32],
    coeffs: &[i32],
    bypassed_lsbs: &[u8],
    noise_buffer: &[i8],
    index: i32,
    dest_ch: usize,
    bypass_mat: usize,
    blockpos: usize,
    maxchan: usize,
    matrix_noise_shift: i32,
    access_unit_size_pow2: usize,
    mask: i32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // Validate the buffer preconditions so this safe entry point never
        // reaches the raw-pointer SIMD kernels out of bounds. Invalid input
        // falls through to the scalar reference, which bounds-checks (panics)
        // instead of invoking UB. The checks are overflow-free (division /
        // short-circuit ordering).
        let valid = dest_ch < MAX_CHANNELS
            && bypass_mat < MAX_CHANNELS
            && maxchan < MAX_CHANNELS
            && coeffs.len() >= maxchan + 1
            && blockpos <= samples.len() / MAX_CHANNELS
            && blockpos <= bypassed_lsbs.len() / MAX_CHANNELS
            && access_unit_size_pow2 >= 1
            && noise_buffer.len() >= access_unit_size_pow2;
        if valid {
            if crate::dispatch::has_avx2()
                && crate::dispatch::has_bmi2()
                && std::is_x86_feature_detected!("avx2")
            {
                // SAFETY: AVX2 is present at runtime and BMI2 is set in the
                // effective CPU flags (mirroring FFmpeg's avx2_bmi2 asm gate);
                // `valid` holds, so the SIMD raw-pointer accesses are in
                // bounds.
                unsafe {
                    return mlp_rematrix_channel_avx2(
                        samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch, bypass_mat,
                        blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2, mask,
                    );
                }
            }
            if crate::dispatch::has_sse41() && std::is_x86_feature_detected!("sse4.1") {
                // SAFETY: SSE4.1 is present at runtime and `valid` holds.
                unsafe {
                    return mlp_rematrix_channel_sse4(
                        samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch, bypass_mat,
                        blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2, mask,
                    );
                }
            }
        }
    }
    mlp_rematrix_channel_scalar(
        samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch, bypass_mat, blockpos,
        maxchan, matrix_noise_shift, access_unit_size_pow2, mask,
    )
}

// ---------------------------------------------------------------------------
// ff_mlp_pack_output  (libavcodec/mlpdsp.c; no upstream SIMD)
// ---------------------------------------------------------------------------

/// Scalar C reference: `ff_mlp_pack_output` (libavcodec/mlpdsp.c).
///
/// Interleaves the matrixed samples into `data` as s32 (`is32`) or s16,
/// folding each sample into the running `lossless_check_data` checksum.
/// Returns the updated checksum.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mlp_pack_output_scalar(
    mut lossless_check_data: i32,
    blockpos: usize,
    sample_buffer: &[i32],
    data: &mut [u8],
    ch_assign: &[u8],
    output_shift: &[i8],
    max_matrix_channel: usize,
    is32: bool,
) -> i32 {
    let mut out = 0usize;
    for i in 0..blockpos {
        for out_ch in 0..=max_matrix_channel {
            let mat_ch = ch_assign[out_ch] as usize;
            // C: sample_buffer[i][mat_ch] * (1U << output_shift[mat_ch]);
            // (int32 * unsigned -> wrapping 32-bit product).
            let shift = output_shift[mat_ch];
            let sample = sample_buffer[i * MAX_CHANNELS + mat_ch]
                .wrapping_mul(1i32.wrapping_shl(shift as u32));
            // C: lossless_check_data ^= (sample & 0xffffff) << mat_ch;
            lossless_check_data ^= (sample & 0x00ff_ffff).wrapping_shl(mat_ch as u32);
            if is32 {
                // C: *data_32++ = sample * 256U;  (wrapping, little-endian).
                let v = sample.wrapping_mul(256);
                data[out..out + 4].copy_from_slice(&v.to_le_bytes());
                out += 4;
            } else {
                // C: *data_16++ = sample >> 8;  (arithmetic shift, int16 trunc).
                let v = (sample >> 8) as i16;
                data[out..out + 2].copy_from_slice(&v.to_le_bytes());
                out += 2;
            }
        }
    }
    lossless_check_data
}

/// Runtime-dispatched `ff_mlp_pack_output`.
///
/// Upstream has no SIMD pack (`mlp_select_pack_output` always returns
/// `ff_mlp_pack_output`), so this is a thin alias for the scalar reference.
#[inline]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mlp_pack_output(
    lossless_check_data: i32,
    blockpos: usize,
    sample_buffer: &[i32],
    data: &mut [u8],
    ch_assign: &[u8],
    output_shift: &[i8],
    max_matrix_channel: usize,
    is32: bool,
) -> i32 {
    mlp_pack_output_scalar(
        lossless_check_data,
        blockpos,
        sample_buffer,
        data,
        ch_assign,
        output_shift,
        max_matrix_channel,
        is32,
    )
}

// ---------------------------------------------------------------------------
// x86 SIMD internals
// ---------------------------------------------------------------------------

/// 4-tap `int32` dot product into `i64` (SSE4.1 `pmuldq`).
///
/// Mirrors the asm `movdqa/pshufd q2301/pmuldq/paddq` sequence: even lanes
/// (0,2) and odd lanes (1,3) are multiplied separately and summed.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mlp_dot4_sse41(s: *const i32, c: *const i32) -> i64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees `s` and `c` are readable for 4 `i32` and
    // that SSE4.1 is available.
    unsafe {
        let sv = _mm_loadu_si128(s as *const __m128i);
        let cv = _mm_loadu_si128(c as *const __m128i);
        // even lanes: [s0*c0, s2*c2]
        let even = _mm_mul_epi32(sv, cv);
        // 0xB1 = [1,0,3,2] brings the odd lanes into the even positions.
        let s_odd = _mm_shuffle_epi32(sv, 0xB1);
        let c_odd = _mm_shuffle_epi32(cv, 0xB1);
        // odd lanes: [s1*c1, s3*c3]
        let odd = _mm_mul_epi32(s_odd, c_odd);
        // [s0c0+s1c1, s2c2+s3c3]
        let sum = _mm_add_epi64(even, odd);
        // horizontal add of the two 64-bit lanes (0x4E swaps the halves).
        let h = _mm_add_epi64(sum, _mm_shuffle_epi32(sum, 0x4E));
        _mm_cvtsi128_si64(h)
    }
}

/// 8-tap `int32` dot product into `i64` (SSE4.1).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn mlp_dot8_sse41(s: *const i32, c: *const i32) -> i64 {
    // SAFETY: caller guarantees `s` and `c` are readable for 8 `i32` and that
    // SSE4.1 is available.
    unsafe {
        let lo = mlp_dot4_sse41(s, c);
        let hi = mlp_dot4_sse41(s.add(4), c.add(4));
        lo.wrapping_add(hi)
    }
}

/// 8-tap `int32` dot product into `i64` (AVX2 `vpmuldq`).
///
/// Mirrors the AVX2 `REMATRIX` macro: a 256-bit `pmuldq` per 128-bit lane,
/// then a 128-bit fold (`vextracti128` + `paddq`) and a 64-bit horizontal add.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn mlp_dot8_avx2(s: *const i32, c: *const i32) -> i64 {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees `s` and `c` are readable for 8 `i32` and that
    // AVX2 is available.
    unsafe {
        let sv = _mm256_loadu_si256(s as *const __m256i);
        let cv = _mm256_loadu_si256(c as *const __m256i);
        // per 128-bit lane even lanes: [s0c0, s2c2 | s4c4, s6c6]
        let even = _mm256_mul_epi32(sv, cv);
        let s_odd = _mm256_shuffle_epi32(sv, 0xB1);
        let c_odd = _mm256_shuffle_epi32(cv, 0xB1);
        // per 128-bit lane odd lanes: [s1c1, s3c3 | s5c5, s7c7]
        let odd = _mm256_mul_epi32(s_odd, c_odd);
        let sum = _mm256_add_epi64(even, odd);
        // fold the two 128-bit halves, then the two 64-bit lanes.
        let hi = _mm256_extracti128_si256(sum, 1);
        let lo = _mm256_castsi256_si128(sum);
        let t = _mm_add_epi64(lo, hi);
        let h = _mm_add_epi64(t, _mm_shuffle_epi32(t, 0x4E));
        _mm_cvtsi128_si64(h)
    }
}

/// SSE4.1 `mlp_filter_channel`: 8-wide `pmuldq` dot products for the FIR and
/// IIR taps. Bit-exact with [`mlp_filter_channel_scalar`].
///
/// # Safety
/// The caller must guarantee SSE4.1 and the buffer/order preconditions
/// documented on the module (`fir`/`iir` length `>= MAX_BLOCKSIZE +
/// MAX_FIR_ORDER`, `blocksize <= MAX_BLOCKSIZE`, `samples` length
/// `>= blocksize * MAX_CHANNELS`, `channel < MAX_CHANNELS`, orders within
/// `MAX_FIR_ORDER` / `MAX_IIR_ORDER`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mlp_filter_channel_sse41(
    fir: &mut [i32],
    iir: &mut [i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &mut [i32],
    channel: usize,
) {
    // SAFETY: caller guarantees SSE4.1 and the buffer/order preconditions
    // documented on the module (fir/iir length >= MAX_BLOCKSIZE + MAX_FIR_ORDER,
    // blocksize <= MAX_BLOCKSIZE, samples length >= blocksize * MAX_CHANNELS,
    // channel < MAX_CHANNELS, orders within MAX_FIR_ORDER / MAX_IIR_ORDER).
    unsafe {
        // Zero-pad the coefficient tail so an 8-wide dot product sums exactly
        // firorder / iirorder taps (the C reference ignores the tail).
        let mut fcp = [0i32; MAX_FIR_ORDER];
        let mut icp = [0i32; MAX_FIR_ORDER];
        for k in 0..firorder.min(MAX_FIR_ORDER) {
            fcp[k] = fircoeff[k];
        }
        for k in 0..iirorder.min(MAX_FIR_ORDER) {
            icp[k] = iircoeff[k];
        }
        let fcp_ptr = fcp.as_ptr();
        let icp_ptr = icp.as_ptr();
        let fir_ptr = fir.as_mut_ptr();
        let iir_ptr = iir.as_mut_ptr();
        let samples_ptr = samples.as_mut_ptr();

        let mut firpos = MAX_BLOCKSIZE;
        let mut iirpos = MAX_BLOCKSIZE;
        for i in 0..blocksize {
            // SAFETY: firpos/iirpos start at MAX_BLOCKSIZE and only decrease,
            // so firpos + 8 <= fir.len() and iirpos + 8 <= iir.len(); the
            // coefficient arrays are 8-i32 stack buffers; SSE4.1 verified.
            let fir_sum = mlp_dot8_sse41(fir_ptr.add(firpos), fcp_ptr);
            let iir_sum = mlp_dot8_sse41(iir_ptr.add(iirpos), icp_ptr);
            let mut accum = fir_sum.wrapping_add(iir_sum);
            accum = accum.wrapping_shr(filter_shift);
            // SAFETY: i * MAX_CHANNELS + channel < samples.len().
            let residual = *samples_ptr.add(i * MAX_CHANNELS + channel) as i64;
            let result = (accum.wrapping_add(residual) & i64::from(mask)) as i32;

            firpos -= 1;
            // SAFETY: firpos >= MAX_BLOCKSIZE - blocksize >= 0.
            *fir_ptr.add(firpos) = result;
            iirpos -= 1;
            // SAFETY: iirpos >= MAX_BLOCKSIZE - blocksize >= 0.
            *iir_ptr.add(iirpos) = i64::from(result).wrapping_sub(accum) as i32;
            // SAFETY: i * MAX_CHANNELS + channel < samples.len().
            *samples_ptr.add(i * MAX_CHANNELS + channel) = result;
        }
    }
}

/// AVX2 `mlp_filter_channel`: same as [`mlp_filter_channel_sse41`] with 256-bit
/// `vpmuldq` dot products. Bit-exact.
///
/// # Safety
/// The caller must guarantee AVX2 and the same buffer/order preconditions as
/// [`mlp_filter_channel_sse41`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mlp_filter_channel_avx2(
    fir: &mut [i32],
    iir: &mut [i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &mut [i32],
    channel: usize,
) {
    // SAFETY: caller guarantees AVX2 and the module preconditions.
    unsafe {
        let mut fcp = [0i32; MAX_FIR_ORDER];
        let mut icp = [0i32; MAX_FIR_ORDER];
        for k in 0..firorder.min(MAX_FIR_ORDER) {
            fcp[k] = fircoeff[k];
        }
        for k in 0..iirorder.min(MAX_FIR_ORDER) {
            icp[k] = iircoeff[k];
        }
        let fcp_ptr = fcp.as_ptr();
        let icp_ptr = icp.as_ptr();
        let fir_ptr = fir.as_mut_ptr();
        let iir_ptr = iir.as_mut_ptr();
        let samples_ptr = samples.as_mut_ptr();

        let mut firpos = MAX_BLOCKSIZE;
        let mut iirpos = MAX_BLOCKSIZE;
        for i in 0..blocksize {
            // SAFETY: see mlp_filter_channel_sse41; AVX2 verified.
            let fir_sum = mlp_dot8_avx2(fir_ptr.add(firpos), fcp_ptr);
            let iir_sum = mlp_dot8_avx2(iir_ptr.add(iirpos), icp_ptr);
            let mut accum = fir_sum.wrapping_add(iir_sum);
            accum = accum.wrapping_shr(filter_shift);
            // SAFETY: i * MAX_CHANNELS + channel < samples.len().
            let residual = *samples_ptr.add(i * MAX_CHANNELS + channel) as i64;
            let result = (accum.wrapping_add(residual) & i64::from(mask)) as i32;

            firpos -= 1;
            // SAFETY: firpos >= 0.
            *fir_ptr.add(firpos) = result;
            iirpos -= 1;
            // SAFETY: iirpos >= 0.
            *iir_ptr.add(iirpos) = i64::from(result).wrapping_sub(accum) as i32;
            // SAFETY: i * MAX_CHANNELS + channel < samples.len().
            *samples_ptr.add(i * MAX_CHANNELS + channel) = result;
        }
    }
}

/// SSE4.1 `ff_mlp_rematrix_channel`: direct port of the asm `MLP_REMATRIX_CHANNEL`
/// macro (SSE4 variant). A 4-wide dot product is used when `maxchan < 4`,
/// an 8-wide one otherwise; the epilogue (shift, mask, bypassed LSB add,
/// store) and the optional noise insertion are scalar, exactly as `LOOP_END` /
/// `LOOP_SHIFT_END`. Bit-exact with [`mlp_rematrix_channel_scalar`].
///
/// # Safety
/// The caller must guarantee SSE4.1 and the rematrix preconditions documented
/// on the module (`samples`/`bypassed_lsbs` length `>= blockpos * MAX_CHANNELS`,
/// `coeffs` length `>= MAX_CHANNELS`, `noise_buffer` length
/// `>= MAX_BLOCKSIZE_POW2`, `dest_ch`/`bypass_mat`/`maxchan < MAX_CHANNELS`,
/// `1 <= access_unit_size_pow2 <= MAX_BLOCKSIZE_POW2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mlp_rematrix_channel_sse4(
    samples: &mut [i32],
    coeffs: &[i32],
    bypassed_lsbs: &[u8],
    noise_buffer: &[i8],
    index: i32,
    dest_ch: usize,
    bypass_mat: usize,
    blockpos: usize,
    maxchan: usize,
    matrix_noise_shift: i32,
    access_unit_size_pow2: usize,
    mask: i32,
) {
    // SAFETY: caller guarantees SSE4.1 and the module preconditions
    // (samples/bypassed_lsbs length >= blockpos * MAX_CHANNELS, coeffs length
    // >= MAX_CHANNELS, noise_buffer length >= MAX_BLOCKSIZE_POW2, dest_ch /
    // bypass_mat / maxchan < MAX_CHANNELS, 1 <= access_unit_size_pow2 <=
    // MAX_BLOCKSIZE_POW2).
    unsafe {
        // Zero-pad the coefficient tail so the dot product sums exactly
        // maxchan + 1 taps (the C reference loops src_ch in 0..=maxchan).
        let mut cp = [0i32; MAX_CHANNELS];
        for k in 0..=maxchan.min(MAX_CHANNELS - 1) {
            cp[k] = coeffs[k];
        }
        let cp_ptr = cp.as_ptr();
        let samples_ptr = samples.as_mut_ptr();
        let blsbs_ptr = bypassed_lsbs.as_ptr();
        let noise_ptr = noise_buffer.as_ptr();

        let mut idx = index;
        let index2 = index.wrapping_mul(2).wrapping_add(1);
        let pow2_mask = access_unit_size_pow2 as i32 - 1;
        let use_shift = matrix_noise_shift != 0;
        let noise_shift = matrix_noise_shift.wrapping_add(7) as u32;

        for i in 0..blockpos {
            let row = i * MAX_CHANNELS;
            // SAFETY: row + 8 <= samples.len(); cp is an 8-i32 stack buffer;
            // SSE4.1 verified.
            let accum = if maxchan < 4 {
                mlp_dot4_sse41(samples_ptr.add(row), cp_ptr)
            } else {
                mlp_dot8_sse41(samples_ptr.add(row), cp_ptr)
            };
            let mut accum = accum;
            if use_shift {
                idx &= pow2_mask;
                // SAFETY: idx is masked into [0, access_unit_size_pow2 - 1]
                // which is within noise_buffer (precondition).
                let noise = *noise_ptr.add(idx as usize) as i64;
                accum = accum.wrapping_add(noise.wrapping_shl(noise_shift));
                idx = idx.wrapping_add(index2);
            }
            // SAFETY: row + bypass_mat < bypassed_lsbs.len().
            let blsb = *blsbs_ptr.add(row + bypass_mat) as i64;
            let result = (accum.wrapping_shr(14) & i64::from(mask))
                .wrapping_add(blsb) as i32;
            // SAFETY: row + dest_ch < samples.len().
            *samples_ptr.add(row + dest_ch) = result;
        }
    }
}

/// AVX2+BMI2 `ff_mlp_rematrix_channel`: the asm `MLP_REMATRIX_CHANNEL` AVX2
/// variant. Always uses the 256-bit dot product (coefficients are zero-padded
/// beyond `maxchan`, so this equals the C reference for every `maxchan`).
/// Bit-exact with [`mlp_rematrix_channel_scalar`].
///
/// # Safety
/// The caller must guarantee AVX2 (FFmpeg's `avx2_bmi2` dispatch additionally
/// requires BMI2 in the effective CPU flags) and the same rematrix
/// preconditions as [`mlp_rematrix_channel_sse4`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mlp_rematrix_channel_avx2(
    samples: &mut [i32],
    coeffs: &[i32],
    bypassed_lsbs: &[u8],
    noise_buffer: &[i8],
    index: i32,
    dest_ch: usize,
    bypass_mat: usize,
    blockpos: usize,
    maxchan: usize,
    matrix_noise_shift: i32,
    access_unit_size_pow2: usize,
    mask: i32,
) {
    // SAFETY: caller guarantees AVX2 (and BMI2 in the effective flags, as
    // FFmpeg's avx2_bmi2 dispatch requires) and the module preconditions.
    unsafe {
        let mut cp = [0i32; MAX_CHANNELS];
        for k in 0..=maxchan.min(MAX_CHANNELS - 1) {
            cp[k] = coeffs[k];
        }
        let cp_ptr = cp.as_ptr();
        let samples_ptr = samples.as_mut_ptr();
        let blsbs_ptr = bypassed_lsbs.as_ptr();
        let noise_ptr = noise_buffer.as_ptr();

        let mut idx = index;
        let index2 = index.wrapping_mul(2).wrapping_add(1);
        let pow2_mask = access_unit_size_pow2 as i32 - 1;
        let use_shift = matrix_noise_shift != 0;
        let noise_shift = matrix_noise_shift.wrapping_add(7) as u32;

        for i in 0..blockpos {
            let row = i * MAX_CHANNELS;
            // SAFETY: row + 8 <= samples.len(); cp is an 8-i32 stack buffer;
            // AVX2 verified.
            let accum = mlp_dot8_avx2(samples_ptr.add(row), cp_ptr);
            let mut accum = accum;
            if use_shift {
                idx &= pow2_mask;
                // SAFETY: idx is masked into [0, access_unit_size_pow2 - 1]
                // which is within noise_buffer (precondition).
                let noise = *noise_ptr.add(idx as usize) as i64;
                accum = accum.wrapping_add(noise.wrapping_shl(noise_shift));
                idx = idx.wrapping_add(index2);
            }
            // SAFETY: row + bypass_mat < bypassed_lsbs.len().
            let blsb = *blsbs_ptr.add(row + bypass_mat) as i64;
            let result = (accum.wrapping_shr(14) & i64::from(mask))
                .wrapping_add(blsb) as i32;
            // SAFETY: row + dest_ch < samples.len().
            *samples_ptr.add(row + dest_ch) = result;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    #[test]
    fn msb_mask_known() {
        assert_eq!(msb_mask(0), -1);
        assert_eq!(msb_mask(1), -2);
        assert_eq!(msb_mask(8), -256);
        assert_eq!(msb_mask(15), -32768);
        assert_eq!(msb_mask(16), -65536);
    }

    #[test]
    fn filter_scalar_known_answer() {
        // One FIR tap (order 1), no IIR. fir state cursor at MAX_BLOCKSIZE.
        let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        fir[MAX_BLOCKSIZE] = 3; // history tap
        let fircoeff = [2i32; MAX_FIR_ORDER];
        let iircoeff = [0i32; MAX_FIR_ORDER];
        let mut samples = [0i32; 2 * MAX_CHANNELS];
        samples[0] = 5; // residual ch0 sample0
        samples[MAX_CHANNELS] = 7; // residual ch0 sample1
        // filter_shift 0, mask -1 (keep all bits).
        mlp_filter_channel_scalar(
            &mut fir, &mut iir, &fircoeff, &iircoeff, 1, 0, 0, -1, 2, &mut samples, 0,
        );
        // i0: accum = 3*2 = 6; result = (6 + 5) & -1 = 11; fir[159]=11; iir[159]=11-6=5.
        // i1: accum = fir[160]*2 = 11*2 = 22; result = (22 + 7) = 29.
        assert_eq!(samples[0], 11);
        assert_eq!(samples[MAX_CHANNELS], 29);
        assert_eq!(fir[MAX_BLOCKSIZE - 1], 11);
        assert_eq!(iir[MAX_BLOCKSIZE - 1], 5);
    }

    #[test]
    fn rematrix_scalar_known_answer() {
        // maxchan = 1, two coeffs, no noise, mask -1.
        let mut samples = [0i32; 2 * MAX_CHANNELS];
        samples[0] = 3;
        samples[1] = 4;
        samples[MAX_CHANNELS] = 5;
        samples[MAX_CHANNELS + 1] = 6;
        let coeffs = [2i32, 1, 0, 0, 0, 0, 0, 0];
        let bypassed = [0u8; 2 * MAX_CHANNELS];
        let noise = [0i8; MAX_BLOCKSIZE_POW2];
        mlp_rematrix_channel_scalar(
            &mut samples, &coeffs, &bypassed, &noise, 0, 1, 0, 2, 1, 0, 4, -1,
        );
        // i0: accum = 3*2 + 4*1 = 10; >>14 = 0; +0 = 0 -> samples[1] = 0.
        // i1: accum = 5*2 + 6*1 = 16; >>14 = 0 -> samples[MAX_CHANNELS+1] = 0.
        assert_eq!(samples[1], 0);
        assert_eq!(samples[MAX_CHANNELS + 1], 0);
        // With mask -1 and a large accum the shift matters:
        let mut s2 = [0i32; MAX_CHANNELS];
        s2[0] = 1 << 20;
        s2[1] = 0;
        let mut bls = [0u8; MAX_CHANNELS];
        bls[0] = 9;
        mlp_rematrix_channel_scalar(
            &mut s2, &coeffs, &bls, &noise, 0, 0, 0, 1, 1, 0, 4, -1,
        );
        // accum = (1<<20)*2 = 1<<21; >>14 = 128; + 9 = 137.
        assert_eq!(s2[0], 137);
    }

    #[test]
    fn pack_scalar_known_answer() {
        let sample_buffer = [
            1i32, 2, 3, 4, 5, 6, 7, 8, // i0
            9, 10, 11, 12, 13, 14, 15, 16, // i1
        ];
        let ch_assign = [0u8, 1, 2, 3, 4, 5, 6, 7];
        let output_shift = [0i8; MAX_CHANNELS];
        let mut data = [0u8; 64];
        // blockpos 2, max_matrix_channel 1 -> 2*2 = 4 samples.
        let lcd = mlp_pack_output_scalar(
            0, 2, &sample_buffer, &mut data, &ch_assign, &output_shift, 1, true,
        );
        // s32: sample*256. i0: 1*256, 2*256 ; i1: 9*256, 10*256.
        assert_eq!(&data[0..4], &256i32.to_le_bytes());
        assert_eq!(&data[4..8], &512i32.to_le_bytes());
        assert_eq!(&data[8..12], &(9i32 * 256).to_le_bytes());
        assert_eq!(&data[12..16], &(10i32 * 256).to_le_bytes());
        // lossless_check_data = (1&0xffffff)<<0 ^ (2)<<1 ^ (9)<<0 ^ (10)<<1
        let expect = 1i32 ^ (2 << 1) ^ 9 ^ (10 << 1);
        assert_eq!(lcd, expect);
        // s16 path: sample >> 8.
        let mut data16 = [0u8; 64];
        let _ = mlp_pack_output_scalar(
            0, 2, &sample_buffer, &mut data16, &ch_assign, &output_shift, 1, false,
        );
        assert_eq!(&data16[0..2], &0i16.to_le_bytes());
        assert_eq!(&data16[2..4], &0i16.to_le_bytes());
        assert_eq!(&data16[4..6], &0i16.to_le_bytes());
        assert_eq!(&data16[6..8], &0i16.to_le_bytes());
        // negative sample -> arithmetic shift
        let mut sb = [0i32; MAX_CHANNELS];
        sb[0] = -256;
        let mut d = [0u8; 8];
        let _ = mlp_pack_output_scalar(0, 1, &sb, &mut d, &ch_assign, &output_shift, 0, false);
        assert_eq!(&d[0..2], &(-1i16).to_le_bytes());
        let _ = lcg(&mut 0);
    }

    #[test]
    fn simd_matches_scalar_smoke() {
        // Quick smoke: run every kernel through scalar + dispatch and compare.
        let mut state = 0x1234_5678u32;
        let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
        for v in fir.iter_mut().chain(iir.iter_mut()) {
            *v = lcg(&mut state) as i32;
        }
        let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg(&mut state) as i32);
        let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg(&mut state) as i32);
        let mut samples = [0i32; 4 * MAX_CHANNELS];
        for v in samples.iter_mut() {
            *v = lcg(&mut state) as i32;
        }
        let mut a = samples;
        let mut b = samples;
        let mut fa = fir;
        let mut ia = iir;
        let mut fb = fir;
        let mut ib = iir;
        mlp_filter_channel_scalar(
            &mut fa, &mut ia, &fircoeff, &iircoeff, 8, 4, 3, msb_mask(12), 4, &mut a, 0,
        );
        mlp_filter_channel(
            &mut fb, &mut ib, &fircoeff, &iircoeff, 8, 4, 3, msb_mask(12), 4, &mut b, 0,
        );
        assert_eq!(a, b);
        assert_eq!(fa, fb);
        assert_eq!(ia, ib);

        let coeffs: [i32; MAX_CHANNELS] = std::array::from_fn(|_| lcg(&mut state) as i32);
        let bypassed: [u8; 4 * MAX_CHANNELS] =
            std::array::from_fn(|_| (lcg(&mut state) >> 16) as u8);
        let noise: [i8; MAX_BLOCKSIZE_POW2] =
            std::array::from_fn(|_| (lcg(&mut state) >> 16) as i8);
        let mut ra = samples;
        let mut rb = samples;
        mlp_rematrix_channel_scalar(
            &mut ra, &coeffs, &bypassed, &noise, 3, 2, 1, 4, 7, 5, 16, msb_mask(10),
        );
        mlp_rematrix_channel(
            &mut rb, &coeffs, &bypassed, &noise, 3, 2, 1, 4, 7, 5, 16, msb_mask(10),
        );
        assert_eq!(ra, rb);
    }
}
