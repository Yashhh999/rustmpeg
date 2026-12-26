/*
 * SBC DSP.
 *
 * Ported from FFmpeg libavcodec/sbcdsp.c (scalar C reference) and
 * libavcodec/x86/sbcdsp.asm (SSE2/SSE4, Aurelien Jacobs / Intel / Nokia).
 *
 * Only `sbc_calc_scalefactors` is ported here (the self-contained kernel used
 * by the SBC encoder to derive scale factors from synthesized subband samples).
 */

pub const SCALE_OUT_BITS: i32 = 15;
pub const SBC_MAX_BLOCKS: usize = 16;
pub const SBC_MAX_CHANNELS: usize = 2;
pub const SBC_MAX_SUBBANDS: usize = 8;

#[inline]
fn ff_clz_u32(x: u32) -> u32 {
    x.leading_zeros()
}

/// Scalar C reference: calculate SBC scale factors.
///
/// `sb_sample_f` layout is `[blk][ch][sb]` with fixed strides [2][8], matching
/// FFmpeg's `int32_t sb_sample_f[16][2][8]`.
/// `scale_factor` layout is `[ch][sb]` with fixed stride [8].
#[inline]
pub fn sbc_calc_scalefactors_scalar(
    sb_sample_f: &[[[i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS],
    scale_factor: &mut [[u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS],
    blocks: usize,
    channels: usize,
    subbands: usize,
) {
    for ch in 0..channels {
        for sb in 0..subbands {
            let mut x: u32 = 1u32 << SCALE_OUT_BITS;
            for blk in 0..blocks {
                let tmp = sb_sample_f[blk][ch][sb].unsigned_abs();
                if tmp != 0 {
                    x |= tmp - 1;
                }
            }
            scale_factor[ch][sb] = ((31 - SCALE_OUT_BITS) as u32) - ff_clz_u32(x);
        }
    }
}

/// Runtime-dispatched SBC scale factor calculation.
#[inline]
pub fn sbc_calc_scalefactors(
    sb_sample_f: &[[[i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS],
    scale_factor: &mut [[u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS],
    blocks: usize,
    channels: usize,
    subbands: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::dispatch::has_sse41() {
            // SAFETY: SSE4.1 verified by runtime check.
            unsafe {
                sbc_calc_scalefactors_sse41(sb_sample_f, scale_factor, blocks, channels, subbands);
            }
            return;
        }
    }
    sbc_calc_scalefactors_scalar(sb_sample_f, scale_factor, blocks, channels, subbands);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn sbc_calc_scalefactors_sse41(
    sb_sample_f: &[[[i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS],
    scale_factor: &mut [[u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS],
    blocks: usize,
    channels: usize,
    subbands: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees SSE4.1. We use unaligned loads/stores.
    unsafe {
        // Process 4 subbands at a time (SBC uses 4 or 8 subbands).
        let mut ch = 0usize;
        while ch < channels {
            let mut sb = 0usize;
            while sb + 4 <= subbands {
                // max abs over blocks
                let mut vmax = _mm_setzero_si128();
                let mut blk = 0usize;
                while blk < blocks {
                    let ptr = sb_sample_f[blk][ch].as_ptr().add(sb) as *const __m128i;
                    let v = _mm_loadu_si128(ptr);
                    let abs_v = _mm_abs_epi32(v);
                    vmax = _mm_max_epu32(vmax, abs_v);
                    blk += 1;
                }
                // Compute scale factors per lane: (31-SCALE_OUT_BITS) - clz((1<<15) | (max-1))
                // Match C exactly.
                let mut max_arr = [0i32; 4];
                _mm_storeu_si128(max_arr.as_mut_ptr() as *mut __m128i, vmax);
                for k in 0..4 {
                    let mut x: u32 = 1u32 << SCALE_OUT_BITS;
                    let tmp = max_arr[k] as u32; // already abs
                    if tmp != 0 {
                        x |= tmp - 1;
                    }
                    scale_factor[ch][sb + k] = ((31 - SCALE_OUT_BITS) as u32) - ff_clz_u32(x);
                }
                sb += 4;
            }
            // tail subbands (shouldn't happen for SBC, but keep correct)
            while sb < subbands {
                let mut x: u32 = 1u32 << SCALE_OUT_BITS;
                for blk in 0..blocks {
                    let tmp = sb_sample_f[blk][ch][sb].unsigned_abs();
                    if tmp != 0 {
                        x |= tmp - 1;
                    }
                }
                scale_factor[ch][sb] = ((31 - SCALE_OUT_BITS) as u32) - ff_clz_u32(x);
                sb += 1;
            }
            ch += 1;
        }
    }
}
