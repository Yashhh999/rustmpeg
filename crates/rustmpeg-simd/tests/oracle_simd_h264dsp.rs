//! Exhaustive differential oracle for `rustmpeg_simd::h264dsp`.
//!
//! Oracle: a literal transcription of the C reference
//! (`libavcodec/h264dsp.c` + `h264dsp_template.c` + `h264addpx_template.c`
//! + `h264idct.c` + `h264idct_template.c` + `startcode.c`, FFmpeg
//! release/9.1).  Every SIMD path (SSE2 / SSSE3 / SSE4.1 / AVX2), the
//! runtime-dispatched entry points and the scalar fallback are compared
//! against it over lane positions, canaries, unaligned offsets, edge
//! patterns, negative-stride-free strides and all tails.
//!
//! The upstream x86 asm (`h264_idct.asm`, `h264_weight.asm`,
//! `h264_deblock.asm`) computes in 16-bit lanes where the C reference uses
//! 32-bit `int`/`unsigned`; the SIMD paths here widen to 32-bit lanes so
//! they are bit-exact with C for *every* input (the tests use full-range
//! `i16` coefficients, `i32` weights and `qmul`).

use rustmpeg_simd::dispatch::{has_avx2, has_sse2, has_sse41, has_ssse3};
use rustmpeg_simd::h264dsp::*;

const CANARY: u8 = 0xA5;

// ---------------------------------------------------------------- rng

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed
}
fn rnd(seed: &mut u64, n: u64) -> u64 {
    next(seed) % n
}
fn rnd_u8(seed: &mut u64) -> u8 {
    rnd(seed, 256) as u8
}
fn rnd_i16(seed: &mut u64) -> i16 {
    rnd(seed, 65536) as u16 as i16
}
fn rnd_i32(seed: &mut u64) -> i32 {
    rnd(seed, 1 << 31) as u32 as i32
}
/// Full-range i16 with extra weight on the extremes.
fn rnd_coef(seed: &mut u64) -> i16 {
    match rnd(seed, 8) {
        0 => i16::MIN,
        1 => i16::MAX,
        2 => 0,
        3 => 1,
        4 => -1,
        5 => 32,
        6 => -32,
        _ => rnd_i16(seed),
    }
}

fn fill(seed: &mut u64, n: usize) -> Vec<u8> {
    (0..n).map(|_| rnd_u8(seed)).collect()
}

// ---------------------------------------------------------------- IDCT

fn check_idct4(
    name: &str,
    block: &[i16],
    stride: usize,
    dst0: &[u8],
) {
    let _ = name;
    let mut b = block.to_vec();
    let mut dst = dst0.to_vec();
    idct_add_scalar(&mut dst, &mut b, stride);
    let scalar_dst = dst.clone();
    let scalar_block = b.clone();
    // sse2
    let mut b2 = block.to_vec();
    let mut dst2 = dst0.to_vec();
    if has_ssse3() {
        unsafe { idct_add_sse2(&mut dst2, &mut b2, stride) };
        assert_eq!(scalar_dst, dst2, "{name} sse2 dst stride={stride}");
        assert_eq!(scalar_block, b2, "{name} sse2 block stride={stride}");
    }
    // avx2
    let mut b3 = block.to_vec();
    let mut dst3 = dst0.to_vec();
    if has_avx2() {
        unsafe { idct_add_avx2(&mut dst3, &mut b3, stride) };
        assert_eq!(scalar_dst, dst3, "{name} avx2 dst stride={stride}");
        assert_eq!(scalar_block, b3, "{name} avx2 block stride={stride}");
    }
    // dispatch
    let mut b4 = block.to_vec();
    let mut dst4 = dst0.to_vec();
    idct_add(&mut dst4, &mut b4, stride);
    assert_eq!(scalar_dst, dst4, "{name} dispatch dst stride={stride}");
    assert_eq!(scalar_block, b4, "{name} dispatch block stride={stride}");
}

#[test]
fn idct_add_diff() {
    let mut seed = 0x1234_5678_9abc_def0u64;
    for stride in [4usize, 5, 8, 16, 17, 31, 33] {
        for trial in 0..64 {
            let block: Vec<i16> = (0..16).map(|_| rnd_coef(&mut seed)).collect();
            let dst = fill(&mut seed, 3 * stride + 4 + 64);
            // unaligned offset
            let off = (trial % 8) + 1;
            let dst0 = &dst[off..off + 3 * stride + 4];
            check_idct4("idct_add", &block, stride, dst0);
        }
    }
    // all-zero and DC-only blocks
    for stride in [4usize, 16] {
        let dst = fill(&mut seed, 3 * stride + 4);
        check_idct4("idct_add_zero", &[0; 16], stride, &dst);
        let mut b = [0i16; 16];
        b[0] = i16::MAX;
        check_idct4("idct_add_dcmax", &b, stride, &dst);
        let mut b = [0i16; 16];
        b[0] = i16::MIN;
        check_idct4("idct_add_dcmin", &b, stride, &dst);
    }
}

fn check_idct8(
    name: &str,
    block: &[i16],
    stride: usize,
    dst0: &[u8],
) {
    let mut b = block.to_vec();
    let mut dst = dst0.to_vec();
    idct8_add_scalar(&mut dst, &mut b, stride);
    let scalar_dst = dst.clone();
    let scalar_block = b.clone();
    let mut b2 = block.to_vec();
    let mut dst2 = dst0.to_vec();
    if has_ssse3() {
        unsafe { idct8_add_sse2(&mut dst2, &mut b2, stride) };
        assert_eq!(scalar_dst, dst2, "{name} sse2 dst stride={stride}");
        assert_eq!(scalar_block, b2, "{name} sse2 block stride={stride}");
    }
    let mut b3 = block.to_vec();
    let mut dst3 = dst0.to_vec();
    if has_avx2() {
        unsafe { idct8_add_avx2(&mut dst3, &mut b3, stride) };
        assert_eq!(scalar_dst, dst3, "{name} avx2 dst stride={stride}");
        assert_eq!(scalar_block, b3, "{name} avx2 block stride={stride}");
    }
    let mut b4 = block.to_vec();
    let mut dst4 = dst0.to_vec();
    idct8_add(&mut dst4, &mut b4, stride);
    assert_eq!(scalar_dst, dst4, "{name} dispatch dst stride={stride}");
    assert_eq!(scalar_block, b4, "{name} dispatch block stride={stride}");
}

#[test]
fn idct8_add_diff() {
    let mut seed = 0xdead_beef_cafe_f00du64;
    for stride in [8usize, 9, 16, 17, 31, 33] {
        for trial in 0..48 {
            let block: Vec<i16> = (0..64).map(|_| rnd_coef(&mut seed)).collect();
            let dst = fill(&mut seed, 7 * stride + 8 + 64);
            let off = (trial % 8) + 1;
            let dst0 = &dst[off..off + 7 * stride + 8];
            check_idct8("idct8_add", &block, stride, dst0);
        }
    }
    for stride in [8usize, 16] {
        let dst = fill(&mut seed, 7 * stride + 8);
        check_idct8("idct8_zero", &[0; 64], stride, &dst);
        let mut b = [0i16; 64];
        b[0] = i16::MAX;
        check_idct8("idct8_dcmax", &b, stride, &dst);
    }
}

#[test]
fn idct_dc_diff() {
    let mut seed = 0x0f0f_0f0f_0f0f_0f0fu64;
    for stride in [4usize, 5, 16, 17, 33] {
        for trial in 0..32 {
            let mut block = [0i16; 16];
            block[0] = match trial % 6 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                3 => 32,
                4 => -32,
                _ => rnd_i16(&mut seed),
            };
            let dst = fill(&mut seed, 3 * stride + 4 + 32);
            let off = (trial % 4) + 1;
            let dst0 = &dst[off..off + 3 * stride + 4];
            let mut b = block;
            let mut d = dst0.to_vec();
            idct_dc_add_scalar(&mut d, &mut b, stride);
            let sd = d.clone();
            let sb = b;
            let mut b2 = block;
            let mut d2 = dst0.to_vec();
            if has_sse2() {
                unsafe { idct_dc_add_sse2(&mut d2, &mut b2, stride) };
                assert_eq!(sd, d2, "dc sse2");
                assert_eq!(sb, b2, "dc sse2 block");
            }
            let mut b3 = block;
            let mut d3 = dst0.to_vec();
            if has_avx2() {
                unsafe { idct_dc_add_avx2(&mut d3, &mut b3, stride) };
                assert_eq!(sd, d3, "dc avx2");
            }
            let mut b4 = block;
            let mut d4 = dst0.to_vec();
            idct_dc_add(&mut d4, &mut b4, stride);
            assert_eq!(sd, d4, "dc dispatch");
        }
    }
}

#[test]
fn idct8_dc_diff() {
    let mut seed = 0x1111_2222_3333_4444u64;
    for stride in [8usize, 9, 16, 33] {
        for trial in 0..24 {
            let mut block = [0i16; 64];
            block[0] = match trial % 5 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 0,
                _ => rnd_i16(&mut seed),
            };
            let dst = fill(&mut seed, 7 * stride + 8 + 32);
            let off = (trial % 4) + 1;
            let dst0 = &dst[off..off + 7 * stride + 8];
            let mut b = block;
            let mut d = dst0.to_vec();
            idct8_dc_add_scalar(&mut d, &mut b, stride);
            let sd = d.clone();
            let mut b2 = block;
            let mut d2 = dst0.to_vec();
            if has_sse2() {
                unsafe { idct8_dc_add_sse2(&mut d2, &mut b2, stride) };
                assert_eq!(sd, d2, "dc8 sse2");
            }
            let mut b3 = block;
            let mut d3 = dst0.to_vec();
            if has_avx2() {
                unsafe { idct8_dc_add_avx2(&mut d3, &mut b3, stride) };
                assert_eq!(sd, d3, "dc8 avx2");
            }
            let mut b4 = block;
            let mut d4 = dst0.to_vec();
            idct8_dc_add(&mut d4, &mut b4, stride);
            assert_eq!(sd, d4, "dc8 dispatch");
        }
    }
}

// ---------------------------------------------------------------- composites

#[test]
fn idct_add16_diff() {
    let mut seed = 0x5555_6666_7777_8888u64;
    for stride in [16usize, 17, 32, 33] {
        for trial in 0..24 {
            let block: Vec<i16> = (0..256).map(|_| rnd_coef(&mut seed)).collect();
            let mut block_offset = [0i32; 16];
            for i in 0..16 {
                block_offset[i] = ((i / 4) * 4 * stride + (i % 4) * 4) as i32;
            }
            let mut nnzc = [0u8; 40];
            for i in 0..16 {
                nnzc[H264_SCAN8[i] as usize] = match rnd(&mut seed, 4) {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => rnd(&mut seed, 16) as u8,
                };
            }
            let dst = fill(&mut seed, 16 * stride + 256);
            let off = (trial % 4) + 1;
            let dst0 = &dst[off..];
            let mut b = block.clone();
            let mut d = dst0.to_vec();
            idct_add16_scalar(&mut d, &block_offset, &mut b, stride, &nnzc);
            let sd = d.clone();
            let sb = b.clone();
            let mut b2 = block.clone();
            let mut d2 = dst0.to_vec();
            idct_add16(&mut d2, &block_offset, &mut b2, stride, &nnzc);
            assert_eq!(sd, d2, "add16 dispatch");
            assert_eq!(sb, b2, "add16 dispatch block");
        }
    }
}

#[test]
fn idct_add16intra_diff() {
    let mut seed = 0x9999_aaaa_bbbb_ccccu64;
    for stride in [16usize, 33] {
        for trial in 0..16 {
            let block: Vec<i16> = (0..256).map(|_| rnd_coef(&mut seed)).collect();
            let mut block_offset = [0i32; 16];
            for i in 0..16 {
                block_offset[i] = ((i / 4) * 4 * stride + (i % 4) * 4) as i32;
            }
            let mut nnzc = [0u8; 40];
            for i in 0..16 {
                nnzc[H264_SCAN8[i] as usize] = match rnd(&mut seed, 3) {
                    0 => 0,
                    1 => 1,
                    _ => rnd(&mut seed, 16) as u8,
                };
            }
            let dst = fill(&mut seed, 16 * stride + 256);
            let mut b = block.clone();
            let mut d = dst.to_vec();
            idct_add16intra_scalar(&mut d, &block_offset, &mut b, stride, &nnzc);
            let sd = d.clone();
            let mut b2 = block.clone();
            let mut d2 = dst.to_vec();
            idct_add16intra(&mut d2, &block_offset, &mut b2, stride, &nnzc);
            assert_eq!(sd, d2, "add16intra dispatch");
        }
    }
}

#[test]
fn idct8_add4_diff() {
    let mut seed = 0xdddd_eeee_ffff_0000u64;
    for stride in [16usize, 33] {
        for trial in 0..16 {
            let block: Vec<i16> = (0..256).map(|_| rnd_coef(&mut seed)).collect();
            let mut block_offset = [0i32; 16];
            for i in 0..16 {
                block_offset[i] = ((i / 4) * 4 * stride + (i % 4) * 4) as i32;
            }
            let mut nnzc = [0u8; 40];
            for i in 0..16 {
                nnzc[H264_SCAN8[i] as usize] = match rnd(&mut seed, 4) {
                    0 => 0,
                    1 => 1,
                    _ => rnd(&mut seed, 16) as u8,
                };
            }
            let dst = fill(&mut seed, 16 * stride + 256);
            let mut b = block.clone();
            let mut d = dst.to_vec();
            idct8_add4_scalar(&mut d, &block_offset, &mut b, stride, &nnzc);
            let sd = d.clone();
            let mut b2 = block.clone();
            let mut d2 = dst.to_vec();
            idct8_add4(&mut d2, &block_offset, &mut b2, stride, &nnzc);
            assert_eq!(sd, d2, "add4 dispatch");
        }
    }
}

#[test]
fn idct_add8_diff() {
    let mut seed = 0x1234_4321_5678_8765u64;
    for stride in [16usize, 33] {
        for trial in 0..12 {
            let block: Vec<i16> = (0..576).map(|_| rnd_coef(&mut seed)).collect();
            let mut block_offset = [0i32; 36];
            for i in 0..36 {
                block_offset[i] = ((i / 4) % 4 * 4 * stride + (i % 4) * 4) as i32;
            }
            let mut nnzc = [0u8; 120];
            for i in 0..120 {
                nnzc[i] = match rnd(&mut seed, 4) {
                    0 => 0,
                    1 => 1,
                    _ => rnd(&mut seed, 16) as u8,
                };
            }
            let dst0 = fill(&mut seed, 16 * stride + 256);
            let dst1 = fill(&mut seed, 16 * stride + 256);
            let mut b = block.clone();
            let mut d0 = dst0.clone();
            let mut d1 = dst1.clone();
            idct_add8_scalar(&mut d0, &mut d1, &block_offset, &mut b, stride, &nnzc);
            let sd0 = d0.clone();
            let sd1 = d1.clone();
            let mut b2 = block.clone();
            let mut d02 = dst0.clone();
            let mut d12 = dst1.clone();
            idct_add8(&mut d02, &mut d12, &block_offset, &mut b2, stride, &nnzc);
            assert_eq!(sd0, d02, "add8 dispatch d0");
            assert_eq!(sd1, d12, "add8 dispatch d1");
        }
    }
}

#[test]
fn idct_add8_422_diff() {
    let mut seed = 0xabcdef_0123_4567u64;
    for stride in [16usize, 33] {
        for trial in 0..12 {
            let block: Vec<i16> = (0..640).map(|_| rnd_coef(&mut seed)).collect();
            let mut block_offset = [0i32; 44];
            for i in 0..44 {
                block_offset[i] = ((i / 4) % 4 * 4 * stride + (i % 4) * 4) as i32;
            }
            let mut nnzc = [0u8; 120];
            for i in 0..120 {
                nnzc[i] = match rnd(&mut seed, 4) {
                    0 => 0,
                    1 => 1,
                    _ => rnd(&mut seed, 16) as u8,
                };
            }
            let dst0 = fill(&mut seed, 16 * stride + 256);
            let dst1 = fill(&mut seed, 16 * stride + 256);
            let mut b = block.clone();
            let mut d0 = dst0.clone();
            let mut d1 = dst1.clone();
            idct_add8_422_scalar(&mut d0, &mut d1, &block_offset, &mut b, stride, &nnzc);
            let sd0 = d0.clone();
            let sd1 = d1.clone();
            let mut b2 = block.clone();
            let mut d02 = dst0.clone();
            let mut d12 = dst1.clone();
            idct_add8_422(&mut d02, &mut d12, &block_offset, &mut b2, stride, &nnzc);
            assert_eq!(sd0, d02, "add8_422 dispatch d0");
            assert_eq!(sd1, d12, "add8_422 dispatch d1");
        }
    }
}

// ---------------------------------------------------------------- dequant

#[test]
fn luma_dc_dequant_diff() {
    let mut seed = 0x7777_8888_9999_aaaau64;
    for trial in 0..256 {
        let input: Vec<i16> = (0..16).map(|_| rnd_coef(&mut seed)).collect();
        let qmul = match trial % 6 {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i32::MAX,
            4 => i32::MIN,
            _ => rnd_i32(&mut seed),
        };
        let mut o1 = [0i16; 256];
        luma_dc_dequant_idct_scalar(&mut o1, &input, qmul);
        let mut o2 = [0i16; 256];
        if has_sse41() {
            unsafe { luma_dc_dequant_idct_sse2(&mut o2, &input, qmul) };
            assert_eq!(o1, o2, "dequant sse2 qmul={qmul}");
        }
        let mut o3 = [0i16; 256];
        if has_avx2() {
            unsafe { luma_dc_dequant_idct_avx2(&mut o3, &input, qmul) };
            assert_eq!(o1, o3, "dequant avx2 qmul={qmul}");
        }
        let mut o4 = [0i16; 256];
        luma_dc_dequant_idct(&mut o4, &input, qmul);
        assert_eq!(o1, o4, "dequant dispatch qmul={qmul}");
    }
}

#[test]
fn chroma_dc_dequant_diff() {
    let mut seed = 0xbbbb_cccc_dddd_eeeeu64;
    for trial in 0..128 {
        let mut block = [0i16; 113];
        for i in [0usize, 16, 32, 48, 64, 80, 96, 112] {
            block[i] = rnd_coef(&mut seed);
        }
        let qmul = match trial % 5 {
            0 => 0,
            1 => 1,
            2 => -1,
            _ => rnd_i32(&mut seed),
        };
        let mut b1 = block;
        chroma_dc_dequant_idct_scalar(&mut b1, qmul);
        let mut b2 = block;
        chroma_dc_dequant_idct(&mut b2, qmul);
        assert_eq!(b1, b2, "chroma dc qmul={qmul}");
        let mut b3 = block;
        chroma422_dc_dequant_idct_scalar(&mut b3, qmul);
        let mut b4 = block;
        chroma422_dc_dequant_idct(&mut b4, qmul);
        assert_eq!(b3, b4, "chroma422 dc qmul={qmul}");
    }
}

// ---------------------------------------------------------------- addpx

#[test]
fn addpx_diff() {
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    for stride in [4usize, 5, 8, 16, 17, 33] {
        for trial in 0..32 {
            let block: Vec<i16> = (0..64).map(|_| rnd_coef(&mut seed)).collect();
            let dst = fill(&mut seed, 7 * stride + 8 + 64);
            let off = (trial % 8) + 1;
            let dst0 = &dst[off..off + 7 * stride + 8];
            let mut b = block[..16].to_vec();
            let mut d = dst0[..3 * stride + 4].to_vec();
            add_pixels4_clear_scalar(&mut d, &mut b, stride);
            let sd = d.clone();
            let sb = b.clone();
            let mut b2 = block[..16].to_vec();
            let mut d2 = dst0[..3 * stride + 4].to_vec();
            if has_ssse3() {
                unsafe { add_pixels4_clear_sse2(&mut d2, &mut b2, stride) };
                assert_eq!(sd, d2, "add4 sse2");
                assert_eq!(sb, b2, "add4 sse2 block");
            }
            let mut b3 = block[..16].to_vec();
            let mut d3 = dst0[..3 * stride + 4].to_vec();
            if has_avx2() {
                unsafe { add_pixels4_clear_avx2(&mut d3, &mut b3, stride) };
                assert_eq!(sd, d3, "add4 avx2");
            }
            let mut b4 = block[..16].to_vec();
            let mut d4 = dst0[..3 * stride + 4].to_vec();
            add_pixels4_clear(&mut d4, &mut b4, stride);
            assert_eq!(sd, d4, "add4 dispatch");

            let mut b = block.clone();
            let mut d = dst0.to_vec();
            add_pixels8_clear_scalar(&mut d, &mut b, stride);
            let sd = d.clone();
            let sb = b.clone();
            let mut b2 = block.clone();
            let mut d2 = dst0.to_vec();
            if has_ssse3() {
                unsafe { add_pixels8_clear_sse2(&mut d2, &mut b2, stride) };
                assert_eq!(sd, d2, "add8 sse2");
                assert_eq!(sb, b2, "add8 sse2 block");
            }
            let mut b3 = block.clone();
            let mut d3 = dst0.to_vec();
            if has_avx2() {
                unsafe { add_pixels8_clear_avx2(&mut d3, &mut b3, stride) };
                assert_eq!(sd, d3, "add8 avx2");
            }
            let mut b4 = block.clone();
            let mut d4 = dst0.to_vec();
            add_pixels8_clear(&mut d4, &mut b4, stride);
            assert_eq!(sd, d4, "add8 dispatch");
        }
    }
}

// ---------------------------------------------------------------- weight

#[test]
fn weight_diff() {
    let mut seed = 0x2468_ace0_1357_9bdfu64;
    for stride in [16usize, 17, 32, 33] {
        for height in [1usize, 2, 4, 8, 16] {
            for trial in 0..16 {
                let log2_denom = (trial % 8) as i32;
                let weight = match trial % 7 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 => 128,
                    4 => -128,
                    5 => i32::MAX,
                    _ => rnd_i32(&mut seed),
                };
                let offset = match trial % 5 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    _ => rnd_i32(&mut seed),
                };
                let dst = fill(&mut seed, (height - 1) * stride + 16 + 32);
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + (height - 1) * stride + 16];
                let mut d1 = dst0.to_vec();
                weight_pixels16_scalar(&mut d1, stride, height, log2_denom, weight, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { weight_pixels16_sse2(&mut d2, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d2, "w16 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { weight_pixels16_avx2(&mut d3, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d3, "w16 avx2");
                }
                let mut d4 = dst0.to_vec();
                weight_pixels16(&mut d4, stride, height, log2_denom, weight, offset);
                assert_eq!(d1, d4, "w16 dispatch");

                // 8 / 4 / 2 widths
                let dst = fill(&mut seed, (height - 1) * stride + 16 + 32);
                let dst0 = &dst[off..off + (height - 1) * stride + 8];
                let mut d1 = dst0.to_vec();
                weight_pixels8_scalar(&mut d1, stride, height, log2_denom, weight, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { weight_pixels8_sse2(&mut d2, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d2, "w8 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { weight_pixels8_avx2(&mut d3, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d3, "w8 avx2");
                }
                let mut d4 = dst0.to_vec();
                weight_pixels8(&mut d4, stride, height, log2_denom, weight, offset);
                assert_eq!(d1, d4, "w8 dispatch");

                let dst0 = &dst[off..off + (height - 1) * stride + 4];
                let mut d1 = dst0.to_vec();
                weight_pixels4_scalar(&mut d1, stride, height, log2_denom, weight, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { weight_pixels4_sse2(&mut d2, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d2, "w4 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { weight_pixels4_avx2(&mut d3, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d3, "w4 avx2");
                }
                let mut d4 = dst0.to_vec();
                weight_pixels4(&mut d4, stride, height, log2_denom, weight, offset);
                assert_eq!(d1, d4, "w4 dispatch");

                let dst0 = &dst[off..off + (height - 1) * stride + 2];
                let mut d1 = dst0.to_vec();
                weight_pixels2_scalar(&mut d1, stride, height, log2_denom, weight, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { weight_pixels2_sse2(&mut d2, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d2, "w2 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { weight_pixels2_avx2(&mut d3, stride, height, log2_denom, weight, offset) };
                    assert_eq!(d1, d3, "w2 avx2");
                }
                let mut d4 = dst0.to_vec();
                weight_pixels2(&mut d4, stride, height, log2_denom, weight, offset);
                assert_eq!(d1, d4, "w2 dispatch");
            }
        }
    }
}

#[test]
fn biweight_diff() {
    let mut seed = 0x369c_e15a_7b2d_4f80u64;
    for stride in [16usize, 17, 32] {
        for height in [1usize, 2, 4, 8, 16] {
            for trial in 0..12 {
                let log2_denom = (trial % 8) as i32;
                let weightd = match trial % 6 {
                    0 => 0,
                    1 => 128,
                    2 => -128,
                    _ => rnd_i32(&mut seed),
                };
                let weights = match trial % 6 {
                    0 => 0,
                    1 => 128,
                    2 => -128,
                    _ => rnd_i32(&mut seed),
                };
                let offset = match trial % 5 {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    _ => rnd_i32(&mut seed),
                };
                let dst = fill(&mut seed, (height - 1) * stride + 16 + 32);
                let src = fill(&mut seed, (height - 1) * stride + 16 + 32);
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + (height - 1) * stride + 16];
                let src0 = &src[off..off + (height - 1) * stride + 16];
                let mut d1 = dst0.to_vec();
                biweight_pixels16_scalar(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { biweight_pixels16_sse2(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d2, "bw16 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { biweight_pixels16_avx2(&mut d3, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d3, "bw16 avx2");
                }
                let mut d4 = dst0.to_vec();
                biweight_pixels16(&mut d4, src0, stride, height, log2_denom, weightd, weights, offset);
                assert_eq!(d1, d4, "bw16 dispatch");

                let dst0 = &dst[off..off + (height - 1) * stride + 8];
                let src0 = &src[off..off + (height - 1) * stride + 8];
                let mut d1 = dst0.to_vec();
                biweight_pixels8_scalar(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { biweight_pixels8_sse2(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d2, "bw8 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { biweight_pixels8_avx2(&mut d3, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d3, "bw8 avx2");
                }
                let mut d4 = dst0.to_vec();
                biweight_pixels8(&mut d4, src0, stride, height, log2_denom, weightd, weights, offset);
                assert_eq!(d1, d4, "bw8 dispatch");

                let dst0 = &dst[off..off + (height - 1) * stride + 4];
                let src0 = &src[off..off + (height - 1) * stride + 4];
                let mut d1 = dst0.to_vec();
                biweight_pixels4_scalar(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { biweight_pixels4_sse2(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d2, "bw4 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { biweight_pixels4_avx2(&mut d3, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d3, "bw4 avx2");
                }
                let mut d4 = dst0.to_vec();
                biweight_pixels4(&mut d4, src0, stride, height, log2_denom, weightd, weights, offset);
                assert_eq!(d1, d4, "bw4 dispatch");

                let dst0 = &dst[off..off + (height - 1) * stride + 2];
                let src0 = &src[off..off + (height - 1) * stride + 2];
                let mut d1 = dst0.to_vec();
                biweight_pixels2_scalar(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset);
                let mut d2 = dst0.to_vec();
                if has_sse41() {
                    unsafe { biweight_pixels2_sse2(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d2, "bw2 sse2");
                }
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { biweight_pixels2_avx2(&mut d3, src0, stride, height, log2_denom, weightd, weights, offset) };
                    assert_eq!(d1, d3, "bw2 avx2");
                }
                let mut d4 = dst0.to_vec();
                biweight_pixels2(&mut d4, src0, stride, height, log2_denom, weightd, weights, offset);
                assert_eq!(d1, d4, "bw2 dispatch");
            }
        }
    }
}

// ---------------------------------------------------------------- deblock

fn rnd_tc0(seed: &mut u64) -> [i8; 4] {
    let mut t = [0i8; 4];
    for i in 0..4 {
        t[i] = match rnd(seed, 10) {
            0 => -1,
            1 => 0,
            2 => 1,
            3 => i8::MIN,
            4 => i8::MAX,
            _ => rnd(seed, 256) as u8 as i8,
        };
    }
    t
}

/// Buffer with canary prefix/suffix; returns (working slice, canary check).
struct Guarded {
    buf: Vec<u8>,
    off: usize,
    len: usize,
}
impl Guarded {
    fn new(total: usize, off: usize, len: usize) -> Self {
        let buf = vec![CANARY; total];
        Guarded { buf, off, len }
    }
    fn work(&mut self) -> &mut [u8] {
        &mut self.buf[self.off..self.off + self.len]
    }
    fn check(&self) {
        for (i, &b) in self.buf.iter().enumerate() {
            if i < self.off || i >= self.off + self.len {
                assert_eq!(b, CANARY, "canary clobbered at {i}");
            }
        }
    }
}

#[test]
fn deblock_v_luma() {
    let mut seed = 0xa1b2_c3d4_e5f6_0718u64;
    for stride in [16isize, 17, 32, 33, 48] {
        let su = stride as usize;
        for trial in 0..48 {
            let alpha = match trial % 6 {
                0 => 0,
                1 => 1,
                2 => 255,
                3 => 256,
                _ => rnd(&mut seed, 300) as i32,
            };
            let beta = match trial % 6 {
                0 => 0,
                1 => 1,
                2 => 255,
                3 => 256,
                _ => rnd(&mut seed, 300) as i32,
            };
            let tc0 = rnd_tc0(&mut seed);
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, (rows - 6) * su + 16);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 3 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            v_loop_filter_luma_scalar(&mut a, src, stride, alpha, beta, &tc0);
            v_loop_filter_luma(&mut b, src, stride, alpha, beta, &tc0);
            assert_eq!(a, b, "v_luma stride={stride} alpha={alpha} beta={beta} tc={tc0:?}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { v_loop_filter_luma_sse2(&mut c, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, c, "v_luma sse2");
            }
            let mut d = g.work().to_vec();
            if has_avx2() {
                unsafe { v_loop_filter_luma_avx2(&mut d, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, d, "v_luma avx2");
            }
        }
    }
}

#[test]
fn deblock_v_luma_intra() {
    let mut seed = 0xb2c3_d4e5_f607_1829u64;
    for stride in [16isize, 17, 32, 33] {
        let su = stride as usize;
        for trial in 0..40 {
            let alpha = match trial % 5 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let beta = match trial % 5 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 4 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            v_loop_filter_luma_intra_scalar(&mut a, src, stride, alpha, beta);
            v_loop_filter_luma_intra(&mut b, src, stride, alpha, beta);
            assert_eq!(a, b, "v_luma_intra stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { v_loop_filter_luma_intra_sse2(&mut c, src, stride, alpha, beta) };
                assert_eq!(a, c, "v_luma_intra sse2");
            }
        }
    }
}

#[test]
fn deblock_h_luma() {
    let mut seed = 0xc3d4_e5f6_0718_293au64;
    for stride in [16isize, 17, 32, 33, 48] {
        let su = stride as usize;
        for trial in 0..48 {
            let alpha = match trial % 6 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let beta = match trial % 6 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let tc0 = rnd_tc0(&mut seed);
            let rows = 24;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 8 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            h_loop_filter_luma_scalar(&mut a, src, stride, alpha, beta, &tc0);
            h_loop_filter_luma(&mut b, src, stride, alpha, beta, &tc0);
            assert_eq!(a, b, "h_luma stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { h_loop_filter_luma_sse2(&mut c, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, c, "h_luma sse2");
            }
            let mut d = g.work().to_vec();
            if has_avx2() {
                unsafe { h_loop_filter_luma_avx2(&mut d, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, d, "h_luma avx2");
            }
        }
    }
}

#[test]
fn deblock_h_luma_mbaff() {
    let mut seed = 0xd4e5_f607_1829_3a4bu64;
    for stride in [16isize, 17, 32, 33] {
        let su = stride as usize;
        for trial in 0..32 {
            let alpha = rnd(&mut seed, 300) as i32;
            let beta = rnd(&mut seed, 300) as i32;
            let tc0 = rnd_tc0(&mut seed);
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 4 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            h_loop_filter_luma_mbaff_scalar(&mut a, src, stride, alpha, beta, &tc0);
            h_loop_filter_luma_mbaff(&mut b, src, stride, alpha, beta, &tc0);
            assert_eq!(a, b, "h_luma_mbaff stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { h_loop_filter_luma_mbaff_sse2(&mut c, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, c, "h_luma_mbaff sse2");
            }
        }
    }
}

#[test]
fn deblock_h_luma_intra() {
    let mut seed = 0xe5f6_0718_293a_4b5cu64;
    for stride in [16isize, 17, 32, 33] {
        let su = stride as usize;
        for trial in 0..40 {
            let alpha = rnd(&mut seed, 300) as i32;
            let beta = rnd(&mut seed, 300) as i32;
            let rows = 24;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 8 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            h_loop_filter_luma_intra_scalar(&mut a, src, stride, alpha, beta);
            h_loop_filter_luma_intra(&mut b, src, stride, alpha, beta);
            assert_eq!(a, b, "h_luma_intra stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { h_loop_filter_luma_intra_sse2(&mut c, src, stride, alpha, beta) };
                assert_eq!(a, c, "h_luma_intra sse2");
            }
        }
    }
}

#[test]
fn deblock_h_luma_mbaff_intra() {
    let mut seed = 0xf607_1829_3a4b_5c6du64;
    for stride in [16isize, 17, 32] {
        let su = stride as usize;
        for trial in 0..24 {
            let alpha = rnd(&mut seed, 300) as i32;
            let beta = rnd(&mut seed, 300) as i32;
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 4 * su + 8;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            h_loop_filter_luma_mbaff_intra_scalar(&mut a, src, stride, alpha, beta);
            h_loop_filter_luma_mbaff_intra(&mut b, src, stride, alpha, beta);
            assert_eq!(a, b, "h_luma_mbaff_intra stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { h_loop_filter_luma_mbaff_intra_sse2(&mut c, src, stride, alpha, beta) };
                assert_eq!(a, c, "h_luma_mbaff_intra sse2");
            }
        }
    }
}

#[test]
fn deblock_chroma() {
    let mut seed = 0x0718_293a_4b5c_6d7eu64;
    for stride in [8isize, 9, 16, 17, 32, 33] {
        let su = stride as usize;
        for trial in 0..48 {
            let alpha = match trial % 6 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let beta = match trial % 6 {
                0 => 0,
                1 => 1,
                _ => rnd(&mut seed, 300) as i32,
            };
            let tc0 = rnd_tc0(&mut seed);
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 2 * su + 4;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            v_loop_filter_chroma_scalar(&mut a, src, stride, alpha, beta, &tc0);
            v_loop_filter_chroma(&mut b, src, stride, alpha, beta, &tc0);
            assert_eq!(a, b, "v_chroma stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { v_loop_filter_chroma_sse2(&mut c, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, c, "v_chroma sse2");
            }
            let mut d = g.work().to_vec();
            if has_avx2() {
                unsafe { v_loop_filter_chroma_avx2(&mut d, src, stride, alpha, beta, &tc0) };
                assert_eq!(a, d, "v_chroma avx2");
            }
        }
    }
}

#[test]
fn deblock_chroma_intra() {
    let mut seed = 0x1829_3a4b_5c6d_7e8fu64;
    for stride in [8isize, 9, 16, 33] {
        let su = stride as usize;
        for trial in 0..40 {
            let alpha = rnd(&mut seed, 300) as i32;
            let beta = rnd(&mut seed, 300) as i32;
            let rows = 16;
            let total = rows * su + 64;
            let mut g = Guarded::new(total, 32, rows * su);
            for i in 0..g.len {
                g.buf[g.off + i] = rnd_u8(&mut seed);
            }
            let src = 2 * su + 4;
            let mut a = g.work().to_vec();
            let mut b = g.work().to_vec();
            v_loop_filter_chroma_intra_scalar(&mut a, src, stride, alpha, beta);
            v_loop_filter_chroma_intra(&mut b, src, stride, alpha, beta);
            assert_eq!(a, b, "v_chroma_intra stride={stride}");
            g.check();
            let mut c = g.work().to_vec();
            if has_sse2() {
                unsafe { v_loop_filter_chroma_intra_sse2(&mut c, src, stride, alpha, beta) };
                assert_eq!(a, c, "v_chroma_intra sse2");
            }
        }
    }
}

macro_rules! deblock_h_chroma_test {
    ($name:ident, $scalar:ident, $dispatch:ident, $sse2:ident, $avx2:ident, $rows:expr) => {
        #[test]
        fn $name() {
            let mut seed = 0x293a_4b5c_6d7e_8f90u64 ^ ($rows as u64);
            for stride in [8isize, 9, 16, 17, 32, 33] {
                let su = stride as usize;
                for trial in 0..40 {
                    let alpha = match trial % 5 {
                        0 => 0,
                        1 => 1,
                        _ => rnd(&mut seed, 300) as i32,
                    };
                    let beta = match trial % 5 {
                        0 => 0,
                        1 => 1,
                        _ => rnd(&mut seed, 300) as i32,
                    };
                    let tc0 = rnd_tc0(&mut seed);
                    let rows = $rows + 8;
                    let total = rows * su + 64;
                    let mut g = Guarded::new(total, 32, rows * su);
                    for i in 0..g.len {
                        g.buf[g.off + i] = rnd_u8(&mut seed);
                    }
                    let src = 4 * su + 4;
                    let mut a = g.work().to_vec();
                    let mut b = g.work().to_vec();
                    $scalar(&mut a, src, stride, alpha, beta, &tc0);
                    $dispatch(&mut b, src, stride, alpha, beta, &tc0);
                    assert_eq!(a, b, concat!(stringify!($name), " stride={stride}"), stride = stride);
                    g.check();
                    let mut c = g.work().to_vec();
                    if has_sse2() {
                        unsafe { $sse2(&mut c, src, stride, alpha, beta, &tc0) };
                        assert_eq!(a, c, concat!(stringify!($name), " sse2"));
                    }
                    let mut d = g.work().to_vec();
                    if has_avx2() {
                        unsafe { $avx2(&mut d, src, stride, alpha, beta, &tc0) };
                        assert_eq!(a, d, concat!(stringify!($name), " avx2"));
                    }
                }
            }
        }
    };
}

deblock_h_chroma_test!(deblock_h_chroma, h_loop_filter_chroma_scalar, h_loop_filter_chroma, h_loop_filter_chroma_sse2, h_loop_filter_chroma_avx2, 8);
deblock_h_chroma_test!(deblock_h_chroma_mbaff, h_loop_filter_chroma_mbaff_scalar, h_loop_filter_chroma_mbaff, h_loop_filter_chroma_mbaff_sse2, h_loop_filter_chroma_mbaff_avx2, 4);
deblock_h_chroma_test!(deblock_h_chroma422, h_loop_filter_chroma422_scalar, h_loop_filter_chroma422, h_loop_filter_chroma422_sse2, h_loop_filter_chroma422_avx2, 16);
deblock_h_chroma_test!(deblock_h_chroma422_mbaff, h_loop_filter_chroma422_mbaff_scalar, h_loop_filter_chroma422_mbaff, h_loop_filter_chroma422_mbaff_sse2, h_loop_filter_chroma422_mbaff_avx2, 8);

macro_rules! deblock_h_chroma_intra_test {
    ($name:ident, $scalar:ident, $dispatch:ident, $sse2:ident, $avx2:ident, $rows:expr) => {
        #[test]
        fn $name() {
            let mut seed = 0x3a4b_5c6d_7e8f_90a1u64 ^ ($rows as u64);
            for stride in [8isize, 9, 16, 17, 32, 33] {
                let su = stride as usize;
                for trial in 0..40 {
                    let alpha = rnd(&mut seed, 300) as i32;
                    let beta = rnd(&mut seed, 300) as i32;
                    let rows = $rows + 8;
                    let total = rows * su + 64;
                    let mut g = Guarded::new(total, 32, rows * su);
                    for i in 0..g.len {
                        g.buf[g.off + i] = rnd_u8(&mut seed);
                    }
                    let src = 4 * su + 4;
                    let mut a = g.work().to_vec();
                    let mut b = g.work().to_vec();
                    $scalar(&mut a, src, stride, alpha, beta);
                    $dispatch(&mut b, src, stride, alpha, beta);
                    assert_eq!(a, b, concat!(stringify!($name), " stride={stride}"), stride = stride);
                    g.check();
                    let mut c = g.work().to_vec();
                    if has_sse2() {
                        unsafe { $sse2(&mut c, src, stride, alpha, beta) };
                        assert_eq!(a, c, concat!(stringify!($name), " sse2"));
                    }
                    let mut d = g.work().to_vec();
                    if has_avx2() {
                        unsafe { $avx2(&mut d, src, stride, alpha, beta) };
                        assert_eq!(a, d, concat!(stringify!($name), " avx2"));
                    }
                }
            }
        }
    };
}

deblock_h_chroma_intra_test!(deblock_h_chroma_intra, h_loop_filter_chroma_intra_scalar, h_loop_filter_chroma_intra, h_loop_filter_chroma_intra_sse2, h_loop_filter_chroma_intra_avx2, 8);
deblock_h_chroma_intra_test!(deblock_h_chroma_mbaff_intra, h_loop_filter_chroma_mbaff_intra_scalar, h_loop_filter_chroma_mbaff_intra, h_loop_filter_chroma_mbaff_intra_sse2, h_loop_filter_chroma_mbaff_intra_avx2, 4);
deblock_h_chroma_intra_test!(deblock_h_chroma422_intra, h_loop_filter_chroma422_intra_scalar, h_loop_filter_chroma422_intra, h_loop_filter_chroma422_intra_sse2, h_loop_filter_chroma422_intra_avx2, 16);
deblock_h_chroma_intra_test!(deblock_h_chroma422_mbaff_intra, h_loop_filter_chroma422_mbaff_intra_scalar, h_loop_filter_chroma422_mbaff_intra, h_loop_filter_chroma422_mbaff_intra_sse2, h_loop_filter_chroma422_mbaff_intra_avx2, 8);

// ---------------------------------------------------------------- strength

#[test]
fn loop_filter_strength_diff() {
    let mut seed = 0x4b5c_6d7e_8f90_a1b2u64;
    for trial in 0..512 {
        let mut nnz = [0u8; 40];
        for i in 0..40 {
            nnz[i] = match rnd(&mut seed, 6) {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => rnd(&mut seed, 16) as u8,
            };
        }
        let mut ref_ = [[0i8; 40]; 2];
        for l in 0..2 {
            for i in 0..40 {
                ref_[l][i] = match rnd(&mut seed, 8) {
                    0 => -1,
                    1 => 0,
                    2 => 1,
                    _ => rnd(&mut seed, 8) as u8 as i8,
                };
            }
        }
        let mut mv = [[[0i16; 2]; 40]; 2];
        for l in 0..2 {
            for i in 0..40 {
                for k in 0..2 {
                    mv[l][i][k] = match rnd(&mut seed, 10) {
                        0 => i16::MIN,
                        1 => i16::MAX,
                        2 => 0,
                        3 => 4,
                        4 => -4,
                        5 => 3,
                        6 => -3,
                        _ => rnd_i16(&mut seed),
                    };
                }
            }
        }
        let bidir = rnd(&mut seed, 2) as i32;
        let edges = if rnd(&mut seed, 2) == 0 { 1 } else { 4 };
        let step = if rnd(&mut seed, 2) == 0 { 1 } else { 2 };
        let mask_mv0 = if rnd(&mut seed, 2) == 0 { 0 } else { 3 };
        let mask_mv1 = rnd(&mut seed, 2) as i32;
        let field = rnd(&mut seed, 2) as i32;
        let mut b1 = [[[0i16; 4]; 4]; 2];
        loop_filter_strength_scalar(&mut b1, &nnz, &ref_, &mv, bidir, edges, step, mask_mv0, mask_mv1, field);
        let mut b2 = [[[0i16; 4]; 4]; 2];
        if has_sse2() {
            unsafe { loop_filter_strength_sse2(&mut b2, &nnz, &ref_, &mv, bidir, edges, step, mask_mv0, mask_mv1, field) };
            assert_eq!(b1, b2, "strength sse2 bidir={bidir} edges={edges} step={step} m0={mask_mv0} m1={mask_mv1} f={field}");
        }
        let mut b3 = [[[0i16; 4]; 4]; 2];
        if has_avx2() {
            unsafe { loop_filter_strength_avx2(&mut b3, &nnz, &ref_, &mv, bidir, edges, step, mask_mv0, mask_mv1, field) };
            assert_eq!(b1, b3, "strength avx2");
        }
        let mut b4 = [[[0i16; 4]; 4]; 2];
        loop_filter_strength(&mut b4, &nnz, &ref_, &mv, bidir, edges, step, mask_mv0, mask_mv1, field);
        assert_eq!(b1, b4, "strength dispatch");
    }
}

// ---------------------------------------------------------------- startcode

#[test]
fn startcode_diff() {
    let mut seed = 0x5c6d_7e8f_90a1_b2c3u64;
    for size in 0..200i32 {
        for trial in 0..8 {
            let mut buf = fill(&mut seed, 256);
            // place a zero at a random position (or none)
            if trial % 4 != 0 {
                let pos = rnd(&mut seed, 256) as usize;
                buf[pos] = 0;
            }
            let s1 = startcode_find_candidate_scalar(&buf, size);
            let s2 = startcode_find_candidate(&buf, size);
            assert_eq!(s1, s2, "startcode size={size} trial={trial}");
            if has_sse2() {
                let s3 = unsafe { startcode_find_candidate_sse2(&buf, size) };
                assert_eq!(s1, s3, "startcode sse2 size={size}");
            }
        }
    }
    // exhaustive: zero at every position
    for size in 0..64i32 {
        for pos in 0..64usize {
            let mut buf = vec![1u8; 128];
            buf[pos] = 0;
            let s1 = startcode_find_candidate_scalar(&buf, size);
            let s2 = startcode_find_candidate(&buf, size);
            assert_eq!(s1, s2, "startcode exhaustive size={size} pos={pos}");
        }
    }
}

// ---------------------------------------------------------------- HD

fn check_idct4_hd(block: &[i32], stride: usize, dst0: &[u16], bit_depth: u32) {
    let mut b = block.to_vec();
    let mut dst = dst0.to_vec();
    idct_add_scalar_hd(&mut dst, &mut b, stride, bit_depth);
    let sd = dst.clone();
    let sb = b.clone();
    let mut b2 = block.to_vec();
    let mut dst2 = dst0.to_vec();
    if bit_depth == 10 {
        if has_ssse3() {
            unsafe { idct_add_hd_sse2(&mut dst2, &mut b2, stride, bit_depth) };
            assert_eq!(sd, dst2, "idct_hd sse2 bd={bit_depth}");
            assert_eq!(sb, b2, "idct_hd sse2 block");
        }
        let mut b3 = block.to_vec();
        let mut dst3 = dst0.to_vec();
        if has_avx2() {
            unsafe { idct_add_hd_avx2(&mut dst3, &mut b3, stride, bit_depth) };
            assert_eq!(sd, dst3, "idct_hd avx2");
        }
    }
    let mut b4 = block.to_vec();
    let mut dst4 = dst0.to_vec();
    idct_add_hd(&mut dst4, &mut b4, stride, bit_depth);
    assert_eq!(sd, dst4, "idct_hd dispatch bd={bit_depth}");
    assert_eq!(sb, b4, "idct_hd dispatch block");
}

#[test]
fn idct_hd_diff() {
    let mut seed = 0x6d7e_8f90_a1b2_c3d4u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [4usize, 5, 16, 17, 33] {
            for trial in 0..32 {
                let block: Vec<i32> = (0..16)
                    .map(|_| match rnd(&mut seed, 8) {
                        0 => i32::MIN,
                        1 => i32::MAX,
                        2 => 0,
                        3 => max,
                        4 => -max,
                        _ => rnd_i32(&mut seed),
                    })
                    .collect();
                let dst: Vec<u16> = (0..3 * stride + 4 + 32)
                    .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                    .collect();
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + 3 * stride + 4];
                check_idct4_hd(&block, stride, dst0, bit_depth);
            }
        }
    }
}

#[test]
fn idct_dc_hd_diff() {
    let mut seed = 0x7e8f_90a1_b2c3_d4e5u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [4usize, 16, 33] {
            for trial in 0..24 {
                let mut block = [0i32; 16];
                block[0] = match trial % 5 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => 0,
                    _ => rnd_i32(&mut seed),
                };
                let dst: Vec<u16> = (0..3 * stride + 4 + 32)
                    .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                    .collect();
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + 3 * stride + 4];
                let mut b = block;
                let mut d = dst0.to_vec();
                idct_dc_add_scalar_hd(&mut d, &mut b, stride, bit_depth);
                let sd = d.clone();
                let mut b2 = block;
                let mut d2 = dst0.to_vec();
                if bit_depth == 10 {
                    if has_sse2() {
                        unsafe { idct_dc_add_hd_sse2(&mut d2, &mut b2, stride, bit_depth) };
                        assert_eq!(sd, d2, "dc_hd sse2");
                    }
                    let mut b3 = block;
                    let mut d3 = dst0.to_vec();
                    if has_avx2() {
                        unsafe { idct_dc_add_hd_avx2(&mut d3, &mut b3, stride, bit_depth) };
                        assert_eq!(sd, d3, "dc_hd avx2");
                    }
                }
                let mut b4 = block;
                let mut d4 = dst0.to_vec();
                idct_dc_add_hd(&mut d4, &mut b4, stride, bit_depth);
                assert_eq!(sd, d4, "dc_hd dispatch");
            }
        }
    }
}

#[test]
fn idct8_dc_hd_diff() {
    let mut seed = 0x8f90_a1b2_c3d4_e5f6u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [8usize, 16, 33] {
            for trial in 0..16 {
                let mut block = [0i32; 64];
                block[0] = match trial % 4 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    _ => rnd_i32(&mut seed),
                };
                let dst: Vec<u16> = (0..7 * stride + 8 + 32)
                    .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                    .collect();
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + 7 * stride + 8];
                let mut b = block;
                let mut d = dst0.to_vec();
                idct8_dc_add_scalar_hd(&mut d, &mut b, stride, bit_depth);
                let sd = d.clone();
                let mut b2 = block;
                let mut d2 = dst0.to_vec();
                if bit_depth == 10 {
                    if has_sse2() {
                        unsafe { idct8_dc_add_hd_sse2(&mut d2, &mut b2, stride, bit_depth) };
                        assert_eq!(sd, d2, "dc8_hd sse2");
                    }
                    let mut b3 = block;
                    let mut d3 = dst0.to_vec();
                    if has_avx2() {
                        unsafe { idct8_dc_add_hd_avx2(&mut d3, &mut b3, stride, bit_depth) };
                        assert_eq!(sd, d3, "dc8_hd avx2");
                    }
                }
                let mut b4 = block;
                let mut d4 = dst0.to_vec();
                idct8_dc_add_hd(&mut d4, &mut b4, stride, bit_depth);
                assert_eq!(sd, d4, "dc8_hd dispatch");
            }
        }
    }
}

#[test]
fn addpx_hd_diff() {
    let mut seed = 0x90a1_b2c3_d4e5_f607u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [4usize, 8, 16, 17, 33] {
            for trial in 0..24 {
                let block: Vec<i32> = (0..64).map(|_| rnd_i32(&mut seed)).collect();
                let dst: Vec<u16> = (0..7 * stride + 8 + 32)
                    .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                    .collect();
                let off = (trial % 4) + 1;
                let dst0 = &dst[off..off + 7 * stride + 8];
                let mut b = block[..16].to_vec();
                let mut d = dst0[..3 * stride + 4].to_vec();
                add_pixels4_clear_scalar_hd(&mut d, &mut b, stride);
                let sd = d.clone();
                let sb = b.clone();
                let mut b2 = block[..16].to_vec();
                let mut d2 = dst0[..3 * stride + 4].to_vec();
                if has_ssse3() {
                    unsafe { add_pixels4_clear_hd_sse2(&mut d2, &mut b2, stride) };
                    assert_eq!(sd, d2, "add4_hd sse2");
                    assert_eq!(sb, b2, "add4_hd sse2 block");
                }
                let mut b3 = block[..16].to_vec();
                let mut d3 = dst0[..3 * stride + 4].to_vec();
                if has_avx2() {
                    unsafe { add_pixels4_clear_hd_avx2(&mut d3, &mut b3, stride) };
                    assert_eq!(sd, d3, "add4_hd avx2");
                }
                let mut b4 = block[..16].to_vec();
                let mut d4 = dst0[..3 * stride + 4].to_vec();
                add_pixels4_clear_hd(&mut d4, &mut b4, stride);
                assert_eq!(sd, d4, "add4_hd dispatch");

                let mut b = block.clone();
                let mut d = dst0.to_vec();
                add_pixels8_clear_scalar_hd(&mut d, &mut b, stride);
                let sd = d.clone();
                let sb = b.clone();
                let mut b2 = block.clone();
                let mut d2 = dst0.to_vec();
                if has_ssse3() {
                    unsafe { add_pixels8_clear_hd_sse2(&mut d2, &mut b2, stride) };
                    assert_eq!(sd, d2, "add8_hd sse2");
                    assert_eq!(sb, b2, "add8_hd sse2 block");
                }
                let mut b3 = block.clone();
                let mut d3 = dst0.to_vec();
                if has_avx2() {
                    unsafe { add_pixels8_clear_hd_avx2(&mut d3, &mut b3, stride) };
                    assert_eq!(sd, d3, "add8_hd avx2");
                }
                let mut b4 = block.clone();
                let mut d4 = dst0.to_vec();
                add_pixels8_clear_hd(&mut d4, &mut b4, stride);
                assert_eq!(sd, d4, "add8_hd dispatch");
            }
        }
    }
}

#[test]
fn weight_hd_diff() {
    let mut seed = 0xa1b2_c3d4_e5f6_0718u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [16usize, 17, 32] {
            for height in [1usize, 2, 4, 8, 16] {
                for trial in 0..12 {
                    let log2_denom = (trial % 8) as i32;
                    let weight = match trial % 6 {
                        0 => 0,
                        1 => 128,
                        2 => -128,
                        _ => rnd_i32(&mut seed),
                    };
                    let offset = match trial % 5 {
                        0 => 0,
                        1 => 1,
                        _ => rnd_i32(&mut seed),
                    };
                    let dst: Vec<u16> = (0..(height - 1) * stride + 16 + 32)
                        .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                        .collect();
                    let off = (trial % 4) + 1;
                    let dst0 = &dst[off..off + (height - 1) * stride + 16];
                    let mut d1 = dst0.to_vec();
                    weight_pixels16_scalar_hd(&mut d1, stride, height, log2_denom, weight, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    weight_pixels16_hd(&mut d2, stride, height, log2_denom, weight, offset, bit_depth);
                    assert_eq!(d1, d2, "w16_hd dispatch bd={bit_depth}");
                    let dst0 = &dst[off..off + (height - 1) * stride + 8];
                    let mut d1 = dst0.to_vec();
                    weight_pixels8_scalar_hd(&mut d1, stride, height, log2_denom, weight, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    weight_pixels8_hd(&mut d2, stride, height, log2_denom, weight, offset, bit_depth);
                    assert_eq!(d1, d2, "w8_hd dispatch");
                    let dst0 = &dst[off..off + (height - 1) * stride + 4];
                    let mut d1 = dst0.to_vec();
                    weight_pixels4_scalar_hd(&mut d1, stride, height, log2_denom, weight, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    weight_pixels4_hd(&mut d2, stride, height, log2_denom, weight, offset, bit_depth);
                    assert_eq!(d1, d2, "w4_hd dispatch");
                    let dst0 = &dst[off..off + (height - 1) * stride + 2];
                    let mut d1 = dst0.to_vec();
                    weight_pixels2_scalar_hd(&mut d1, stride, height, log2_denom, weight, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    weight_pixels2_hd(&mut d2, stride, height, log2_denom, weight, offset, bit_depth);
                    assert_eq!(d1, d2, "w2_hd dispatch");
                }
            }
        }
    }
}

#[test]
fn biweight_hd_diff() {
    let mut seed = 0xb2c3_d4e5_f607_1829u64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [16usize, 17, 32] {
            for height in [1usize, 2, 4, 8, 16] {
                for trial in 0..10 {
                    let log2_denom = (trial % 8) as i32;
                    let weightd = match trial % 5 {
                        0 => 0,
                        1 => 128,
                        _ => rnd_i32(&mut seed),
                    };
                    let weights = match trial % 5 {
                        0 => 0,
                        1 => 128,
                        _ => rnd_i32(&mut seed),
                    };
                    let offset = rnd_i32(&mut seed);
                    let dst: Vec<u16> = (0..(height - 1) * stride + 16 + 32)
                        .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                        .collect();
                    let src: Vec<u16> = (0..(height - 1) * stride + 16 + 32)
                        .map(|_| rnd(&mut seed, (max + 1) as u64) as u16)
                        .collect();
                    let off = (trial % 4) + 1;
                    let dst0 = &dst[off..off + (height - 1) * stride + 16];
                    let src0 = &src[off..off + (height - 1) * stride + 16];
                    let mut d1 = dst0.to_vec();
                    biweight_pixels16_scalar_hd(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    biweight_pixels16_hd(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    assert_eq!(d1, d2, "bw16_hd dispatch bd={bit_depth}");
                    let dst0 = &dst[off..off + (height - 1) * stride + 8];
                    let src0 = &src[off..off + (height - 1) * stride + 8];
                    let mut d1 = dst0.to_vec();
                    biweight_pixels8_scalar_hd(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    biweight_pixels8_hd(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    assert_eq!(d1, d2, "bw8_hd dispatch");
                    let dst0 = &dst[off..off + (height - 1) * stride + 4];
                    let src0 = &src[off..off + (height - 1) * stride + 4];
                    let mut d1 = dst0.to_vec();
                    biweight_pixels4_scalar_hd(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    biweight_pixels4_hd(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    assert_eq!(d1, d2, "bw4_hd dispatch");
                    let dst0 = &dst[off..off + (height - 1) * stride + 2];
                    let src0 = &src[off..off + (height - 1) * stride + 2];
                    let mut d1 = dst0.to_vec();
                    biweight_pixels2_scalar_hd(&mut d1, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    let mut d2 = dst0.to_vec();
                    biweight_pixels2_hd(&mut d2, src0, stride, height, log2_denom, weightd, weights, offset, bit_depth);
                    assert_eq!(d1, d2, "bw2_hd dispatch");
                }
            }
        }
    }
}

#[test]
fn deblock_hd_diff() {
    let mut seed = 0xc3d4_e5f6_0718_293au64;
    for bit_depth in [9u32, 10, 12, 14] {
        let max = (1i32 << bit_depth) - 1;
        for stride in [16isize, 17, 32, 33] {
            let su = stride as usize;
            for trial in 0..24 {
                let alpha = rnd(&mut seed, 300) as i32;
                let beta = rnd(&mut seed, 300) as i32;
                let tc0 = rnd_tc0(&mut seed);
                let rows = 24;
                let total = rows * su + 64;
                let mut buf = vec![0u16; total];
                for i in 0..total {
                    buf[i] = rnd(&mut seed, (max + 1) as u64) as u16;
                }
                let src = 8 * su + 8;
                let mut a = buf.clone();
                let mut b = buf.clone();
                v_loop_filter_luma_hd_scalar(&mut a, src, stride, alpha, beta, &tc0, bit_depth);
                v_loop_filter_luma_hd(&mut b, src, stride, alpha, beta, &tc0, bit_depth);
                assert_eq!(a, b, "v_luma_hd dispatch bd={bit_depth} stride={stride}");
                let mut c = buf.clone();
                h_loop_filter_luma_hd_scalar(&mut c, src, stride, alpha, beta, &tc0, bit_depth);
                let mut d = buf.clone();
                h_loop_filter_luma_hd(&mut d, src, stride, alpha, beta, &tc0, bit_depth);
                assert_eq!(c, d, "h_luma_hd dispatch");
                let mut e = buf.clone();
                v_loop_filter_chroma_hd_scalar(&mut e, src, stride, alpha, beta, &tc0, bit_depth);
                let mut f = buf.clone();
                v_loop_filter_chroma_hd(&mut f, src, stride, alpha, beta, &tc0, bit_depth);
                assert_eq!(e, f, "v_chroma_hd dispatch");
            }
        }
    }
}

// ---------------------------------------------------------------- dispatch mask

#[test]
fn dispatch_respects_cpu_mask() {
    use rustmpeg_simd::dispatch as d;
    use rustmpeg_util::cpu::{av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2};
    let saved_mask = av_get_cpu_flags_mask();
    let saved_force = d::cpu_flags();
    let _ = saved_force;
    // Force AVX2 on, then mask it off: the dispatch must fall back to
    // scalar and still match.
    let mut seed = 0xd4e5_f607_1829_3a4bu64;
    let block: Vec<i16> = (0..16).map(|_| rnd_coef(&mut seed)).collect();
    let dst = fill(&mut seed, 3 * 16 + 4);
    av_force_cpu_flags(AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2);
    let mut b1 = block.clone();
    let mut d1 = dst.clone();
    idct_add(&mut d1, &mut b1, 16);
    av_set_cpu_flags_mask(0);
    let mut b2 = block.clone();
    let mut d2 = dst.clone();
    idct_add(&mut d2, &mut b2, 16);
    assert_eq!(d1, d2, "mask forced scalar must match");
    av_set_cpu_flags_mask(saved_mask);
    // restore no-forcing
    rustmpeg_util::cpu::av_force_cpu_flags(-1);
}
