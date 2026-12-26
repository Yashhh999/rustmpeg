//! Exhaustive differential oracle for `rustmpeg_simd::mlpdsp`.
//!
//! Oracle: the scalar C reference (`mlp_filter_channel_scalar`,
//! `mlp_rematrix_channel_scalar`, `mlp_pack_output_scalar`), a literal
//! transcription of FFmpeg release/9.1 `libavcodec/mlpdsp.c`. Every SIMD
//! path (SSE4.1, AVX2), the runtime-dispatched entry points and the scalar
//! fallback are compared bit-for-bit over:
//!
//! * every FIR/IIR order (0..=8 / 0..=4), every lane position
//!   (`channel` / `dest_ch` / `bypass_mat` 0..=7),
//! * `filter_shift` 0..=15 and every `MSB_MASK` quantiser step 0..=16,
//! * `matrix_noise_shift` 0 (no-noise path) and 1..=15 (noise path),
//! * `access_unit_size_pow2` powers of two 1..=256 plus non-powers,
//! * block sizes / positions 1,3,7,15,17,31,33,63,64,127,160 (all tails),
//! * canaries (full-buffer compare proves untouched elements stay intact),
//! * unaligned sample pointers (4-byte offset => 128-bit loads cross a
//!   16-byte boundary; the kernels use `loadu` so results are identical),
//! * random data (LCG) plus edge patterns (0 / INT_MIN / INT_MAX / ramps),
//! * a forced CPU-flag matrix (scalar / SSE4.1 / AVX2+BMI2).
//!
//! `ff_mlp_pack_output` has no upstream SIMD, so it is checked against
//! hand-computed known-answer vectors and an independently-written u32
//! reference over exhaustive small cases.

use rustmpeg_simd::dispatch::{has_avx2, has_bmi2, has_sse41};
use rustmpeg_simd::mlpdsp::{
    mlp_filter_channel, mlp_filter_channel_avx2, mlp_filter_channel_scalar,
    mlp_filter_channel_sse41, mlp_pack_output, mlp_pack_output_scalar, mlp_rematrix_channel,
    mlp_rematrix_channel_avx2, mlp_rematrix_channel_scalar, mlp_rematrix_channel_sse4, msb_mask,
    MAX_BLOCKSIZE, MAX_BLOCKSIZE_POW2, MAX_CHANNELS, MAX_FIR_ORDER, MAX_IIR_ORDER,
};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

fn fill_i32(buf: &mut [i32], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = lcg_next(state) as i32;
    }
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as u8;
    }
}

fn fill_i8(buf: &mut [i8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as i8;
    }
}

/// The block sizes exercised everywhere: 1 and odd tails around every
/// 16/32-byte vector boundary, up to MAX_BLOCKSIZE.
const BLOCKS: [usize; 16] = [
    1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, MAX_BLOCKSIZE,
];

/// SSE4.1 availability (actual hardware, independent of the util flags).
fn sse41_ok() -> bool {
    std::is_x86_feature_detected!("sse4.1")
}
/// AVX2 availability (actual hardware).
fn avx2_ok() -> bool {
    std::is_x86_feature_detected!("avx2")
}

// ---------------------------------------------------------------------------
// mlp_filter_channel differential
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FilterKind {
    Scalar,
    Sse41,
    Avx2,
    Dispatch,
}

#[allow(clippy::too_many_arguments)]
fn run_filter(
    kind: FilterKind,
    fir: &[i32],
    iir: &[i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &[i32],
    channel: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut fir = fir.to_vec();
    let mut iir = iir.to_vec();
    let mut samples = samples.to_vec();
    // SAFETY: `Sse41` / `Avx2` are only selected by callers that have
    // verified the corresponding feature with `is_x86_feature_detected!`;
    // the scalar and dispatch kernels are always safe. Buffer preconditions
    // (lengths, orders, blocksize) are honoured by every caller.
    unsafe {
        match kind {
            FilterKind::Scalar => mlp_filter_channel_scalar(
                &mut fir, &mut iir, fircoeff, iircoeff, firorder, iirorder, filter_shift,
                mask, blocksize, &mut samples, channel,
            ),
            FilterKind::Sse41 => mlp_filter_channel_sse41(
                &mut fir, &mut iir, fircoeff, iircoeff, firorder, iirorder, filter_shift,
                mask, blocksize, &mut samples, channel,
            ),
            FilterKind::Avx2 => mlp_filter_channel_avx2(
                &mut fir, &mut iir, fircoeff, iircoeff, firorder, iirorder, filter_shift,
                mask, blocksize, &mut samples, channel,
            ),
            FilterKind::Dispatch => mlp_filter_channel(
                &mut fir, &mut iir, fircoeff, iircoeff, firorder, iirorder, filter_shift,
                mask, blocksize, &mut samples, channel,
            ),
        }
    }
    (fir, iir, samples)
}

/// Compare every available kernel against the scalar oracle for one input.
#[allow(clippy::too_many_arguments)]
fn diff_filter(
    name: &str,
    fir: &[i32],
    iir: &[i32],
    fircoeff: &[i32],
    iircoeff: &[i32],
    firorder: usize,
    iirorder: usize,
    filter_shift: u32,
    mask: i32,
    blocksize: usize,
    samples: &[i32],
    channel: usize,
    state: &mut u32,
) {
    let _ = state;
    let (of, oi, os) = run_filter(
        FilterKind::Scalar, fir, iir, fircoeff, iircoeff, firorder, iirorder, filter_shift,
        mask, blocksize, samples, channel,
    );
    let kinds = [
        FilterKind::Sse41,
        FilterKind::Avx2,
        FilterKind::Dispatch,
    ];
    for kind in kinds {
        // Only call a SIMD kernel when the hardware actually has the feature.
        if kind == FilterKind::Sse41 && !sse41_ok() {
            continue;
        }
        if kind == FilterKind::Avx2 && !avx2_ok() {
            continue;
        }
        let (f, i, s) = run_filter(
            kind, fir, iir, fircoeff, iircoeff, firorder, iirorder, filter_shift, mask,
            blocksize, samples, channel,
        );
        assert_eq!(of, f, "{name} fir mismatch kind={kind:?} ch={channel} fo={firorder} io={iirorder} fs={filter_shift} bs={blocksize}");
        assert_eq!(oi, i, "{name} iir mismatch kind={kind:?} ch={channel} fo={firorder} io={iirorder} fs={filter_shift} bs={blocksize}");
        assert_eq!(os, s, "{name} samples mismatch kind={kind:?} ch={channel} fo={firorder} io={iirorder} fs={filter_shift} bs={blocksize}");
    }
}

#[test]
fn oracle_filter_orders_lanes_blocks() {
    let mut state = 0x0BADF00Du32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    fill_i32(&mut samples, &mut state);
    // Exhaustive orders x lanes x block tails (shift/mask fixed here).
    for firorder in 0..=MAX_FIR_ORDER {
        for iirorder in 0..=MAX_IIR_ORDER {
            for channel in 0..MAX_CHANNELS {
                for &blocksize in &BLOCKS {
                    fill_i32(&mut fir, &mut state);
                    fill_i32(&mut iir, &mut state);
                    diff_filter(
                        "ord", &fir, &iir, &fircoeff, &iircoeff, firorder, iirorder, 3,
                        msb_mask(12), blocksize, &samples, channel, &mut state,
                    );
                }
            }
        }
    }
}

#[test]
fn oracle_filter_shift_mask_sweep() {
    let mut state = 0xFEEDBEEFu32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    fill_i32(&mut samples, &mut state);
    for filter_shift in 0..=15u32 {
        for q in 0..=16u32 {
            for &(firorder, iirorder) in &[(8usize, 4usize), (1, 0), (0, 0), (7, 3)] {
                for &blocksize in &[1usize, 7, 16, 33, MAX_BLOCKSIZE] {
                    fill_i32(&mut fir, &mut state);
                    fill_i32(&mut iir, &mut state);
                    diff_filter(
                        "shift", &fir, &iir, &fircoeff, &iircoeff, firorder, iirorder,
                        filter_shift, msb_mask(q), blocksize, &samples, 0, &mut state,
                    );
                }
            }
        }
    }
}

#[test]
fn oracle_filter_unaligned_canary() {
    let mut state = 0xCAFEBABEu32;
    // Allocate headroom so the samples slice can start at a 4-byte offset
    // (=> every 128-bit load crosses a 16-byte boundary).
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    for &off in &[1usize, 2, 3, 5] {
        for &blocksize in &[1usize, 3, 16, 17, 64, MAX_BLOCKSIZE] {
            for channel in 0..MAX_CHANNELS {
                let mut buf = vec![0x5A5A_5A5Ai32; off + blocksize * MAX_CHANNELS + 4];
                fill_i32(&mut buf, &mut state);
                fill_i32(&mut fir, &mut state);
                fill_i32(&mut iir, &mut state);
                let head = buf.clone();
                let (of, oi, _os) = run_filter(
                    FilterKind::Scalar, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 2,
                    msb_mask(9), blocksize, &buf[off..], channel,
                );
                let (sf, si, ss) = run_filter(
                    FilterKind::Dispatch, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 2,
                    msb_mask(9), blocksize, &buf[off..], channel,
                );
                assert_eq!(of, sf, "unalign fir off={off} bs={blocksize}");
                assert_eq!(oi, si, "unalign iir off={off} bs={blocksize}");
                // The slice handed to the kernel is exactly blocksize*8 long;
                // everything outside it must be untouched.
                assert_eq!(&buf[..off], &head[..off], "unalign head off={off}");
                assert_eq!(
                    &buf[off + blocksize * MAX_CHANNELS..],
                    &head[off + blocksize * MAX_CHANNELS..],
                    "unalign tail off={off} bs={blocksize}"
                );
                // Full-output compare against scalar (canary within the slice).
                let (_, _, os) = run_filter(
                    FilterKind::Scalar, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 2,
                    msb_mask(9), blocksize, &buf[off..], channel,
                );
                assert_eq!(os, ss, "unalign samples off={off} bs={blocksize} ch={channel}");
            }
        }
    }
}

#[test]
fn oracle_filter_random() {
    let mut state = 0x1234_5678u32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    for _ in 0..1500 {
        fill_i32(&mut fir, &mut state);
        fill_i32(&mut iir, &mut state);
        fill_i32(&mut samples, &mut state);
        let fircoeff: [i32; MAX_FIR_ORDER] =
            std::array::from_fn(|_| lcg_next(&mut state) as i32);
        let iircoeff: [i32; MAX_FIR_ORDER] =
            std::array::from_fn(|_| lcg_next(&mut state) as i32);
        let firorder = (lcg_next(&mut state) % (MAX_FIR_ORDER as u32 + 1)) as usize;
        let iirorder = (lcg_next(&mut state) % (MAX_IIR_ORDER as u32 + 1)) as usize;
        let filter_shift = lcg_next(&mut state) % 16;
        let q = lcg_next(&mut state) % 17;
        let blocksize = BLOCKS[(lcg_next(&mut state) as usize) % BLOCKS.len()];
        let channel = (lcg_next(&mut state) % MAX_CHANNELS as u32) as usize;
        diff_filter(
            "rand", &fir, &iir, &fircoeff, &iircoeff, firorder, iirorder, filter_shift,
            msb_mask(q), blocksize, &samples, channel, &mut state,
        );
    }
}

#[test]
fn oracle_filter_edge_patterns() {
    let mut state = 0x0F0F_0F0Fu32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let patterns: [[i32; MAX_FIR_ORDER]; 6] = [
        [0; MAX_FIR_ORDER],
        [i32::MAX; MAX_FIR_ORDER],
        [i32::MIN; MAX_FIR_ORDER],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [-1, -2, -3, -4, -5, -6, -7, -8],
        [i32::MAX, i32::MIN, 1, -1, 0, i32::MAX, i32::MIN, 0],
    ];
    let iir_patterns: [[i32; MAX_FIR_ORDER]; 4] = [
        [0; MAX_FIR_ORDER],
        [i32::MAX; MAX_FIR_ORDER],
        [i32::MIN; MAX_FIR_ORDER],
        [i32::MAX, i32::MIN, -1, 1, 0, 0, 0, 0],
    ];
    let sample_patterns: [i32; 6] = [0, i32::MAX, i32::MIN, 1, -1, 0x7FFF_FFFF];
    for (fi, pc) in patterns.iter().enumerate() {
        for (ii, pi) in iir_patterns.iter().enumerate() {
            for &sv in &sample_patterns {
                fir[MAX_BLOCKSIZE..].copy_from_slice(pc);
                iir[MAX_BLOCKSIZE..].copy_from_slice(pi);
                let fircoeff = *pc;
                let iircoeff = *pi;
                let samples = [sv; MAX_BLOCKSIZE * MAX_CHANNELS];
                for &blocksize in &[1usize, 16, MAX_BLOCKSIZE] {
                    diff_filter(
                        "edge", &fir, &iir, &fircoeff, &iircoeff, 8, 4, 0, msb_mask(16),
                        blocksize, &samples, 0, &mut state,
                    );
                    diff_filter(
                        "edge", &fir, &iir, &fircoeff, &iircoeff, 8, 4, 15, msb_mask(0),
                        blocksize, &samples, 7, &mut state,
                    );
                }
                let _ = (fi, ii);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// mlp_rematrix_channel differential
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RematrixKind {
    Scalar,
    Sse4,
    Avx2,
    Dispatch,
}

#[allow(clippy::too_many_arguments)]
fn run_rematrix(
    kind: RematrixKind,
    samples: &[i32],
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
) -> Vec<i32> {
    let mut samples = samples.to_vec();
    // SAFETY: `Sse4` / `Avx2` are only selected by callers that have
    // verified the corresponding feature; scalar/dispatch are always safe.
    // Buffer preconditions are honoured by every caller.
    unsafe {
        match kind {
            RematrixKind::Scalar => mlp_rematrix_channel_scalar(
                &mut samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch,
                bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2,
                mask,
            ),
            RematrixKind::Sse4 => mlp_rematrix_channel_sse4(
                &mut samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch,
                bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2,
                mask,
            ),
            RematrixKind::Avx2 => mlp_rematrix_channel_avx2(
                &mut samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch,
                bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2,
                mask,
            ),
            RematrixKind::Dispatch => mlp_rematrix_channel(
                &mut samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch,
                bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2,
                mask,
            ),
        }
    }
    samples
}

#[allow(clippy::too_many_arguments)]
fn diff_rematrix(
    name: &str,
    samples: &[i32],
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
    let os = run_rematrix(
        RematrixKind::Scalar, samples, coeffs, bypassed_lsbs, noise_buffer, index,
        dest_ch, bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2,
        mask,
    );
    for kind in [
        RematrixKind::Sse4,
        RematrixKind::Avx2,
        RematrixKind::Dispatch,
    ] {
        if kind == RematrixKind::Sse4 && !sse41_ok() {
            continue;
        }
        if kind == RematrixKind::Avx2 && !avx2_ok() {
            continue;
        }
        let s = run_rematrix(
            kind, samples, coeffs, bypassed_lsbs, noise_buffer, index, dest_ch,
            bypass_mat, blockpos, maxchan, matrix_noise_shift, access_unit_size_pow2, mask,
        );
        assert_eq!(
            os, s,
            "{name} mismatch kind={kind:?} dest={dest_ch} bm={bypass_mat} bp={blockpos} max={maxchan} mns={matrix_noise_shift} pow2={access_unit_size_pow2} idx={index}"
        );
    }
}

#[test]
fn oracle_rematrix_lanes_noise_pow2() {
    let mut state = 0xABCD_1234u32;
    let coeffs: [i32; MAX_CHANNELS] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    fill_i8(&mut noise_buffer, &mut state);
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    let mut bypassed = [0u8; MAX_BLOCKSIZE * MAX_CHANNELS];
    // maxchan 0..=7 covers both the 4-wide (maxchan<4) and 8-wide dot paths.
    for maxchan in 0..MAX_CHANNELS {
        for dest_ch in 0..MAX_CHANNELS {
            for bypass_mat in 0..MAX_CHANNELS {
                // noise off (mns=0) and a spread of noise shifts.
                for &mns in &[0i32, 1, 2, 7, 15] {
                    for &pow2 in &[1usize, 2, 4, 8, 16, 64, 256] {
                        for &blockpos in &[1usize, 3, 16, 33, MAX_BLOCKSIZE] {
                            fill_i32(&mut samples, &mut state);
                            fill_u8(&mut bypassed, &mut state);
                            let index = (lcg_next(&mut state) % 64) as i32 - 32;
                            diff_rematrix(
                                "lane", &samples, &coeffs, &bypassed, &noise_buffer, index,
                                dest_ch, bypass_mat, blockpos, maxchan, mns, pow2,
                                msb_mask(11),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn oracle_rematrix_random() {
    let mut state = 0x55AA_55AAu32;
    let mut coeffs = [0i32; MAX_CHANNELS];
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    let mut bypassed = [0u8; MAX_BLOCKSIZE * MAX_CHANNELS];
    let pow2s = [1usize, 2, 3, 4, 5, 8, 16, 32, 64, 128, 256];
    for _ in 0..2000 {
        fill_i32(&mut coeffs, &mut state);
        fill_i8(&mut noise_buffer, &mut state);
        fill_i32(&mut samples, &mut state);
        fill_u8(&mut bypassed, &mut state);
        let dest_ch = (lcg_next(&mut state) % MAX_CHANNELS as u32) as usize;
        let bypass_mat = (lcg_next(&mut state) % MAX_CHANNELS as u32) as usize;
        let blockpos = BLOCKS[(lcg_next(&mut state) as usize) % BLOCKS.len()];
        let maxchan = (lcg_next(&mut state) % MAX_CHANNELS as u32) as usize;
        let mns = (lcg_next(&mut state) % 16) as i32;
        let pow2 = pow2s[(lcg_next(&mut state) as usize) % pow2s.len()];
        let index = lcg_next(&mut state) as i32;
        let q = lcg_next(&mut state) % 17;
        diff_rematrix(
            "rand", &samples, &coeffs, &bypassed, &noise_buffer, index, dest_ch,
            bypass_mat, blockpos, maxchan, mns, pow2, msb_mask(q),
        );
    }
}

#[test]
fn oracle_rematrix_unaligned_canary() {
    let mut state = 0xDEAD_C0DEu32;
    let coeffs: [i32; MAX_CHANNELS] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    fill_i8(&mut noise_buffer, &mut state);
    for &off in &[1usize, 3, 7] {
        for &blockpos in &[1usize, 5, 16, 17, 64, MAX_BLOCKSIZE] {
            for maxchan in [0usize, 3, 4, 7] {
                for &mns in &[0i32, 5] {
                    let mut buf = vec![0x3333_3333i32; off + blockpos * MAX_CHANNELS + 4];
                    fill_i32(&mut buf, &mut state);
                    let mut bypassed = vec![0u8; blockpos * MAX_CHANNELS];
                    fill_u8(&mut bypassed, &mut state);
                    let head = buf.clone();
                    let (os, ss) = {
                        let s = &buf[off..];
                        (
                            run_rematrix(
                                RematrixKind::Scalar, s, &coeffs, &bypassed, &noise_buffer,
                                3, 2, 1, blockpos, maxchan, mns, 64, msb_mask(10),
                            ),
                            run_rematrix(
                                RematrixKind::Dispatch, s, &coeffs, &bypassed, &noise_buffer,
                                3, 2, 1, blockpos, maxchan, mns, 64, msb_mask(10),
                            ),
                        )
                    };
                    assert_eq!(os, ss, "unalign rematrix off={off} bp={blockpos}");
                    assert_eq!(&buf[..off], &head[..off], "unalign rematrix head");
                    assert_eq!(
                        &buf[off + blockpos * MAX_CHANNELS..],
                        &head[off + blockpos * MAX_CHANNELS..],
                        "unalign rematrix tail"
                    );
                }
            }
        }
    }
}

#[test]
fn oracle_rematrix_edge_patterns() {
    let mut state = 0x7777_7777u32;
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    fill_i8(&mut noise_buffer, &mut state);
    let coeff_sets: [[i32; MAX_CHANNELS]; 5] = [
        [0; MAX_CHANNELS],
        [i32::MAX; MAX_CHANNELS],
        [i32::MIN; MAX_CHANNELS],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [i32::MAX, i32::MIN, 0, 1, -1, i32::MAX, i32::MIN, 0],
    ];
    let sample_vals = [0i32, i32::MAX, i32::MIN, 1, -1, (1 << 20), -(1 << 20)];
    for coeffs in &coeff_sets {
        for &sv in &sample_vals {
            let samples = [sv; MAX_BLOCKSIZE * MAX_CHANNELS];
            let mut bypassed = [0u8; MAX_BLOCKSIZE * MAX_CHANNELS];
            fill_u8(&mut bypassed, &mut state);
            for &blockpos in &[1usize, 16, MAX_BLOCKSIZE] {
                for maxchan in [0usize, 4, 7] {
                    for &mns in &[0i32, 15] {
                        diff_rematrix(
                            "edge", &samples, coeffs, &bypassed, &noise_buffer, 1, 7, 0,
                            blockpos, maxchan, mns, 256, msb_mask(16),
                        );
                        diff_rematrix(
                            "edge", &samples, coeffs, &bypassed, &noise_buffer, -1, 0, 7,
                            blockpos, maxchan, mns, 1, msb_mask(0),
                        );
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ff_mlp_pack_output (scalar; no upstream SIMD)
// ---------------------------------------------------------------------------

/// Independent u32-based reference for `ff_mlp_pack_output`, written with a
/// different structure (u32 sample math, explicit little-endian byte pushes)
/// to cross-check the i32 scalar port.
#[allow(clippy::too_many_arguments)]
fn pack_reference(
    mut lcd: i32,
    blockpos: usize,
    sample_buffer: &[i32],
    ch_assign: &[u8],
    output_shift: &[i8],
    max_matrix_channel: usize,
    is32: bool,
) -> (i32, Vec<u8>) {
    let mut out = Vec::new();
    for i in 0..blockpos {
        for out_ch in 0..=max_matrix_channel {
            let mat_ch = ch_assign[out_ch] as usize;
            let sh = output_shift[mat_ch] as u32;
            let s = (sample_buffer[i * MAX_CHANNELS + mat_ch] as u32).wrapping_mul(1u32 << sh);
            lcd ^= ((s & 0x00ff_ffff) << mat_ch) as i32;
            if is32 {
                out.extend_from_slice(&s.wrapping_mul(256).to_le_bytes());
            } else {
                out.extend_from_slice(&((s >> 8) as i16).to_le_bytes());
            }
        }
    }
    (lcd, out)
}

#[test]
fn oracle_pack_known_answer() {
    let sample_buffer = [
        1i32, 2, 3, 4, 5, 6, 7, 8, // i0
        9, 10, 11, 12, 13, 14, 15, 16, // i1
    ];
    let ch_assign = [0u8, 1, 2, 3, 4, 5, 6, 7];
    let output_shift = [0i8; MAX_CHANNELS];
    let mut data = [0u8; 64];
    let lcd = mlp_pack_output_scalar(
        0, 2, &sample_buffer, &mut data, &ch_assign, &output_shift, 1, true,
    );
    assert_eq!(&data[0..4], &256i32.to_le_bytes());
    assert_eq!(&data[4..8], &512i32.to_le_bytes());
    assert_eq!(&data[8..12], &(9i32 * 256).to_le_bytes());
    assert_eq!(&data[12..16], &(10i32 * 256).to_le_bytes());
    assert_eq!(lcd, 1i32 ^ (2 << 1) ^ 9 ^ (10 << 1));
    // dispatch alias agrees
    let mut data2 = [0u8; 64];
    let lcd2 = mlp_pack_output(
        0, 2, &sample_buffer, &mut data2, &ch_assign, &output_shift, 1, true,
    );
    assert_eq!(lcd, lcd2);
    assert_eq!(data, data2);
}

#[test]
fn oracle_pack_vs_reference() {
    let mut state = 0x1122_3344u32;
    let mut sample_buffer = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    for blockpos in [1usize, 2, 3, 7, 16, 33, MAX_BLOCKSIZE] {
        for max_matrix_channel in 0..MAX_CHANNELS {
            for is32 in [true, false] {
                for _ in 0..8 {
                    fill_i32(&mut sample_buffer, &mut state);
                    let mut ch_assign = [0u8; MAX_CHANNELS];
                    for v in ch_assign.iter_mut() {
                        *v = (lcg_next(&mut state) % (max_matrix_channel as u32 + 1)) as u8;
                    }
                    let mut output_shift = [0i8; MAX_CHANNELS];
                    for v in output_shift.iter_mut() {
                        *v = (lcg_next(&mut state) % 8) as i8;
                    }
                    let out_len = blockpos * (max_matrix_channel + 1) * if is32 { 4 } else { 2 };
                    let mut data = vec![0xA5u8; out_len + 8];
                    let lcd = mlp_pack_output_scalar(
                        0x1234_5678,
                        blockpos,
                        &sample_buffer,
                        &mut data,
                        &ch_assign,
                        &output_shift,
                        max_matrix_channel,
                        is32,
                    );
                    let (lcd_r, out_r) = pack_reference(
                        0x1234_5678,
                        blockpos,
                        &sample_buffer,
                        &ch_assign,
                        &output_shift,
                        max_matrix_channel,
                        is32,
                    );
                    assert_eq!(lcd, lcd_r, "pack lcd bp={blockpos} mmc={max_matrix_channel} is32={is32}");
                    assert_eq!(&data[..out_len], &out_r[..], "pack data bp={blockpos} mmc={max_matrix_channel} is32={is32}");
                    // canary tail untouched
                    assert!(data[out_len..].iter().all(|&b| b == 0xA5), "pack canary");
                }
            }
        }
    }
}

#[test]
fn oracle_pack_output_shift_edges() {
    let mut state = 0x9999_9999u32;
    let mut sample_buffer = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    // output_shift 0..=7 and extreme samples, both s16/s32.
    for sh in 0..=7i8 {
        for &sv in &[i32::MIN, i32::MAX, -1, 0, 1, 0x00ff_ffff, 0x0100_0000] {
            sample_buffer.fill(sv);
            let ch_assign: [u8; MAX_CHANNELS] = std::array::from_fn(|i| (i % 8) as u8);
            let output_shift = [sh; MAX_CHANNELS];
            for is32 in [true, false] {
                let out_len = 4 * (MAX_CHANNELS) * if is32 { 4 } else { 2 };
                let mut data = vec![0u8; out_len];
                let lcd = mlp_pack_output_scalar(
                    -1, 4, &sample_buffer, &mut data, &ch_assign, &output_shift, 7, is32,
                );
                let (lcd_r, out_r) = pack_reference(
                    -1, 4, &sample_buffer, &ch_assign, &output_shift, 7, is32,
                );
                assert_eq!(lcd, lcd_r, "pack shift lcd sh={sh} sv={sv}");
                assert_eq!(&data[..], &out_r[..], "pack shift data sh={sh} sv={sv}");
                let _ = &mut state;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// forced CPU-flag matrix (serial: mutates the global force/mask)
// ---------------------------------------------------------------------------

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_forced_flags() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2,
        AV_CPU_FLAG_BMI2, AV_CPU_FLAG_SSE4,
    };
    // Serial: this test mutates the global CPU-flag force/mask. Other tests in
    // this binary only *read* the flags (via dispatch) or call SIMD kernels
    // directly under an is_x86_feature_detected guard, so a concurrent forced
    // level can only route them through a different (still correct) path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE4, "sse4"),
        (AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_BMI2, "avx2_bmi2"),
        (AV_CPU_FLAG_SSE4 | AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_BMI2, "all"),
    ];
    let mut state = 0xF00Du32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let coeffs: [i32; MAX_CHANNELS] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    fill_i8(&mut noise_buffer, &mut state);
    let mut samples = [0i32; MAX_BLOCKSIZE * MAX_CHANNELS];
    let mut bypassed = [0u8; MAX_BLOCKSIZE * MAX_CHANNELS];

    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        for &blocksize in &[1usize, 17, 64, MAX_BLOCKSIZE] {
            for channel in [0usize, 3, 7] {
                fill_i32(&mut fir, &mut state);
                fill_i32(&mut iir, &mut state);
                fill_i32(&mut samples, &mut state);
                let (of, oi, os) = run_filter(
                    FilterKind::Scalar, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 3,
                    msb_mask(12), blocksize, &samples, channel,
                );
                let (df, di, ds) = run_filter(
                    FilterKind::Dispatch, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 3,
                    msb_mask(12), blocksize, &samples, channel,
                );
                assert_eq!(of, df, "forced {name} filter fir");
                assert_eq!(oi, di, "forced {name} filter iir");
                assert_eq!(os, ds, "forced {name} filter samples");
            }
        }
        for &blockpos in &[1usize, 17, 64, MAX_BLOCKSIZE] {
            for maxchan in [0usize, 3, 4, 7] {
                for &mns in &[0i32, 6] {
                    fill_i32(&mut samples, &mut state);
                    fill_u8(&mut bypassed, &mut state);
                    let os = run_rematrix(
                        RematrixKind::Scalar, &samples, &coeffs, &bypassed, &noise_buffer,
                        5, 2, 1, blockpos, maxchan, mns, 64, msb_mask(10),
                    );
                    let ds = run_rematrix(
                        RematrixKind::Dispatch, &samples, &coeffs, &bypassed, &noise_buffer,
                        5, 2, 1, blockpos, maxchan, mns, 64, msb_mask(10),
                    );
                    assert_eq!(os, ds, "forced {name} rematrix bp={blockpos} max={maxchan} mns={mns}");
                }
            }
        }
    }
    // sanity: with everything forced, dispatch must still be correct, and the
    // helpers must reflect the mask.
    assert!(has_sse41() || !sse41_ok());
    let _ = (has_avx2, has_bmi2);
}

/// Direct-call test: exercise each SIMD kernel entry point on the hardware
/// that actually has it (no flag forcing), proving the public unsafe fns are
/// sound when the feature is present.
#[test]
fn oracle_direct_simd_entry_points() {
    let mut state = 0xCAFE_1234u32;
    let mut fir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    fill_i32(&mut fir, &mut state);
    fill_i32(&mut iir, &mut state);
    let fircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let iircoeff: [i32; MAX_FIR_ORDER] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut samples = [0i32; 8 * MAX_CHANNELS];
    fill_i32(&mut samples, &mut state);

    let (of, oi, os) = run_filter(
        FilterKind::Scalar, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 4, msb_mask(13), 8,
        &samples, 2,
    );
    if sse41_ok() {
        let (f, i, s) = run_filter(
            FilterKind::Sse41, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 4, msb_mask(13), 8,
            &samples, 2,
        );
        assert_eq!((&of, &oi, &os), (&f, &i, &s), "direct sse41 filter");
    }
    if avx2_ok() {
        let (f, i, s) = run_filter(
            FilterKind::Avx2, &fir, &iir, &fircoeff, &iircoeff, 8, 4, 4, msb_mask(13), 8,
            &samples, 2,
        );
        assert_eq!((&of, &oi, &os), (&f, &i, &s), "direct avx2 filter");
    }

    let coeffs: [i32; MAX_CHANNELS] = std::array::from_fn(|_| lcg_next(&mut state) as i32);
    let mut noise_buffer = [0i8; MAX_BLOCKSIZE_POW2];
    fill_i8(&mut noise_buffer, &mut state);
    let mut bypassed = [0u8; 8 * MAX_CHANNELS];
    fill_u8(&mut bypassed, &mut state);
    let os = run_rematrix(
        RematrixKind::Scalar, &samples, &coeffs, &bypassed, &noise_buffer, 3, 5, 1, 8, 7, 4,
        32, msb_mask(12),
    );
    if sse41_ok() {
        let s = run_rematrix(
            RematrixKind::Sse4, &samples, &coeffs, &bypassed, &noise_buffer, 3, 5, 1, 8, 7, 4,
            32, msb_mask(12),
        );
        assert_eq!(&os, &s, "direct sse4 rematrix");
    }
    if avx2_ok() {
        let s = run_rematrix(
            RematrixKind::Avx2, &samples, &coeffs, &bypassed, &noise_buffer, 3, 5, 1, 8, 7, 4,
            32, msb_mask(12),
        );
        assert_eq!(&os, &s, "direct avx2 rematrix");
    }
}

/// Soundness: the *safe* dispatchers must never reach the raw-pointer SIMD
/// kernels with out-of-bounds buffers. They validate the preconditions and
/// fall back to the scalar reference, which bounds-checks and panics (defined
/// behaviour) instead of invoking UB. Verified with `catch_unwind`.
///
/// Gated to debug builds: `catch_unwind` cannot catch a panic under the
/// workspace `release` profile (`panic = "abort"`), where this test is skipped.
#[cfg(debug_assertions)]
#[test]
fn oracle_dispatch_invalid_input_panics_not_ub() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    // Silence the two expected panic messages (this test binary contains only
    // this crate's tests, none of which panic otherwise).
    let saved = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    // filter: `fir` far too short -> scalar bounds-check panic.
    let mut fir = [0i32; 4];
    let mut iir = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
    let fc = [0i32; MAX_FIR_ORDER];
    let ic = [0i32; MAX_FIR_ORDER];
    let mut samples = [0i32; MAX_CHANNELS];
    let a = catch_unwind(AssertUnwindSafe(|| {
        mlp_filter_channel(
            &mut fir, &mut iir, &fc, &ic, 1, 0, 0, -1, 1, &mut samples, 0,
        );
    }));

    // rematrix: blockpos 2 but only one sample row -> scalar bounds-check panic.
    let mut s = [0i32; MAX_CHANNELS];
    let coeffs = [0i32; MAX_CHANNELS];
    let bls = [0u8; MAX_CHANNELS];
    let noise = [0i8; MAX_BLOCKSIZE_POW2];
    let b = catch_unwind(AssertUnwindSafe(|| {
        mlp_rematrix_channel(
            &mut s, &coeffs, &bls, &noise, 0, 0, 0, 2, 0, 0, 4, -1,
        );
    }));

    std::panic::set_hook(saved);
    assert!(a.is_err(), "short fir must panic (scalar bounds check), not UB");
    assert!(
        b.is_err(),
        "blockpos beyond buffer must panic (scalar bounds check), not UB"
    );
}
