use rustmpeg_simd::{
    append_extra_bits, append_extra_bits_stereo_scalar,
    decorrelate_stereo, decorrelate_stereo_scalar,
    predictor, predictor_scalar, reorder_pixels, reorder_pixels_scalar,
    scalarproduct_int16, scalarproduct_int16_scalar,
    vector_clip_int32, vector_clip_int32_scalar, vector_clipf, vector_clipf_scalar,
};

fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn fill_u8(buf: &mut [u8], seed: u32) {
    let mut s = seed;
    for v in buf.iter_mut() {
        *v = xorshift32(&mut s) as u8;
    }
}

fn fill_i16(buf: &mut [i16], seed: u32) {
    let mut s = seed;
    for v in buf.iter_mut() {
        *v = xorshift32(&mut s) as i16;
    }
}

fn fill_i32(buf: &mut [i32], seed: u32) {
    let mut s = seed;
    for v in buf.iter_mut() {
        *v = xorshift32(&mut s) as i32;
    }
}

fn fill_f32(buf: &mut [f32], seed: u32) {
    let mut s = seed;
    for v in buf.iter_mut() {
        let bits = xorshift32(&mut s);
        // finite values in a reasonable range
        let mant = (bits & 0x7FFFFF) as f32 / (0x7FFFFF as f32);
        let sign = if bits & 0x80000000 != 0 { -1.0 } else { 1.0 };
        let exp = ((bits >> 23) & 0x7) as f32; // 0..7
        *v = sign * mant * (1.0 + exp);
    }
}

#[test]
fn alac_decorrelate_matches_scalar_exhaustive() {
    let sizes = [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 255, 256];
    for &n in &sizes {
        for &(shift, weight) in &[(0i32, 0i32), (0, 1), (1, 1), (2, 3), (7, -5), (31, 12345), (8, -32768)] {
            let mut b0 = vec![0i32; n + 8];
            let mut b1 = vec![0i32; n + 8];
            fill_i32(&mut b0, 0x1234_5678 ^ (n as u32));
            fill_i32(&mut b1, 0x8765_4321 ^ (n as u32) ^ (shift as u32));
            // canaries
            for k in n..n + 8 { b0[k] = 0x5A5A_5A5A; b1[k] = 0xA5A5_A5A5u32 as i32; }

            let mut r0 = b0.clone();
            let mut r1 = b1.clone();
            decorrelate_stereo_scalar(&mut r0, &mut r1, n, shift, weight);

            let mut d0 = b0.clone();
            let mut d1 = b1.clone();
            decorrelate_stereo(&mut d0, &mut d1, n, shift, weight);

            assert_eq!(d0, r0, "alac decorrelate buf0 mismatch n={n} shift={shift} weight={weight}");
            assert_eq!(d1, r1, "alac decorrelate buf1 mismatch n={n} shift={shift} weight={weight}");
        }
    }
}

#[test]
fn alac_decorrelate_edge_patterns() {
    let n = 64usize;
    let patterns: &[(i32, i32)] = &[(i32::MIN, i32::MIN), (i32::MAX, i32::MAX), (i32::MIN, i32::MAX), (-1, 1), (0, -1)];
    for &(p0, p1) in patterns {
        let mut b0 = vec![p0; n];
        let mut b1 = vec![p1; n];
        let mut r0 = b0.clone();
        let mut r1 = b1.clone();
        decorrelate_stereo_scalar(&mut r0, &mut r1, n, 3, 7);
        decorrelate_stereo(&mut b0, &mut b1, n, 3, 7);
        assert_eq!(b0, r0);
        assert_eq!(b1, r1);
    }
}

#[test]
fn alac_append_extra_bits_matches_scalar() {
    let sizes = [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100];
    for &n in &sizes {
        for extra_bits in [0i32, 1, 2, 3, 8, 16] {
            for channels in [1usize, 2usize] {
                let mut b0 = vec![0i32; n];
                let mut b1 = vec![0i32; n];
                let mut e0 = vec![0i32; n];
                let mut e1 = vec![0i32; n];
                fill_i32(&mut b0, 0x1111 ^ n as u32);
                fill_i32(&mut b1, 0x2222 ^ n as u32);
                let mut s = 0x3333u32 ^ n as u32;
                for i in 0..n {
                    let mask = if extra_bits == 0 { 0 } else { ((1u32 << extra_bits) - 1) as i32 };
                    e0[i] = (xorshift32(&mut s) as i32) & mask;
                    e1[i] = (xorshift32(&mut s) as i32) & mask;
                    // keep base samples in range-ish
                    b0[i] &= 0x00FF_FFFF;
                    b1[i] &= 0x00FF_FFFF;
                }
                let mut r0 = b0.clone();
                let mut r1 = b1.clone();
                append_extra_bits_stereo_scalar(&mut r0, &mut r1, &e0, &e1, extra_bits, channels, n);
                let mut d0 = b0.clone();
                let mut d1 = b1.clone();
                append_extra_bits(&mut d0, &mut d1, &e0, &e1, extra_bits, channels, n);
                assert_eq!(d0, r0, "append_extra mismatch ch={channels} n={n} eb={extra_bits}");
                assert_eq!(d1, r1, "append_extra mismatch ch={channels} n={n} eb={extra_bits}");
            }
        }
    }
}

#[test]
fn exr_reorder_matches_scalar() {
    let sizes = [0usize, 2, 4, 6, 8, 16, 32, 34, 62, 64, 66, 128, 256, 512, 1024];
    for &size in &sizes {
        let mut src = vec![0u8; size];
        fill_u8(&mut src, 0xDEAD_BEEF ^ size as u32);
        let mut dst_ref = vec![0u8; size];
        let mut dst_disp = vec![0u8; size];
        reorder_pixels_scalar(&mut dst_ref, &src, size);
        reorder_pixels(&mut dst_disp, &src, size);
        assert_eq!(dst_disp, dst_ref, "reorder mismatch size={size}");
    }
}

#[test]
fn exr_reorder_unaligned_start() {
    // Simulate unaligned-ish usage by slicing into a larger buffer.
    let size = 128usize;
    let mut backing_src = vec![0u8; size + 3];
    fill_u8(&mut backing_src, 0xBEEF);
    let src = backing_src[1..1 + size].to_vec();
    let backing_dst = vec![0xCCu8; size + 5];
    let mut dst = backing_dst[2..2 + size].to_vec();
    let mut dst_ref = vec![0u8; size];
    reorder_pixels_scalar(&mut dst_ref, &src, size);
    reorder_pixels(&mut dst, &src, size);
    assert_eq!(dst, dst_ref);
}

#[test]
fn exr_predictor_matches_scalar() {
    // Predictor is in-place and has special even/odd handling.
    let sizes = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128, 255, 256, 512];
    for &size in &sizes {
        let mut src = vec![0u8; size];
        fill_u8(&mut src, 0xCAFE_BABE ^ size as u32);
        let mut r = src.clone();
        let mut d = src.clone();
        predictor_scalar(&mut r, size);
        predictor(&mut d, size);
        assert_eq!(d, r, "predictor mismatch size={size}");
    }
}

#[test]
fn exr_predictor_edge_patterns() {
    for &size in &[16usize, 32, 64, 128] {
        for &fill in &[0u8, 0x80, 0xFF, 1, 2] {
            let mut r = vec![fill; size];
            let mut d = vec![fill; size];
            predictor_scalar(&mut r, size);
            predictor(&mut d, size);
            assert_eq!(d, r, "predictor edge mismatch size={size} fill={fill}");
        }
    }
}

#[test]
fn audiodsp_scalarproduct_matches_scalar() {
    let sizes = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128, 256];
    for &n in &sizes {
        let mut v1 = vec![0i16; n];
        let mut v2 = vec![0i16; n];
        fill_i16(&mut v1, 0xA11C_E001 ^ n as u32);
        fill_i16(&mut v2, 0xB22C_E002 ^ n as u32);
        let r = scalarproduct_int16_scalar(&v1, &v2, n);
        let d = scalarproduct_int16(&v1, &v2, n);
        assert_eq!(d, r, "scalarproduct mismatch n={n}");
    }
}

#[test]
fn audiodsp_scalarproduct_edge_values() {
    let n = 64usize;
    let v1 = vec![i16::MAX; n];
    let v2 = vec![i16::MAX; n];
    assert_eq!(scalarproduct_int16(&v1, &v2, n), scalarproduct_int16_scalar(&v1, &v2, n));
    let v1 = vec![i16::MIN; n];
    let v2 = vec![i16::MIN; n];
    assert_eq!(scalarproduct_int16(&v1, &v2, n), scalarproduct_int16_scalar(&v1, &v2, n));
    let v1 = vec![i16::MIN; n];
    let v2 = vec![i16::MAX; n];
    assert_eq!(scalarproduct_int16(&v1, &v2, n), scalarproduct_int16_scalar(&v1, &v2, n));
}

#[test]
fn audiodsp_vector_clip_int32_matches_scalar() {
    let sizes = [0usize, 8, 16, 24, 32, 40, 64, 96, 128, 256];
    for &n in &sizes {
        let mut src = vec![0i32; n];
        fill_i32(&mut src, 0xC11F_0001 ^ n as u32);
        let mut dst_r = vec![0x55AA_55AAu32 as i32; n];
        let mut dst_d = vec![0x55AA_55AAu32 as i32; n];
        vector_clip_int32_scalar(&mut dst_r, &src, -1000, 1000, n);
        vector_clip_int32(&mut dst_d, &src, -1000, 1000, n);
        assert_eq!(dst_d, dst_r, "clip_int32 mismatch n={n}");
    }
}

#[test]
fn audiodsp_vector_clip_int32_edge_values() {
    let n = 64usize;
    let src = vec![i32::MIN, i32::MAX, -1, 0, 1, i32::MIN + 1, i32::MAX - 1, 42]
        .into_iter().cycle().take(n).collect::<Vec<_>>();
    let mut dst_r = vec![0i32; n];
    let mut dst_d = vec![0i32; n];
    vector_clip_int32_scalar(&mut dst_r, &src, -10, 10, n);
    vector_clip_int32(&mut dst_d, &src, -10, 10, n);
    assert_eq!(dst_d, dst_r);
}

#[test]
fn audiodsp_vector_clipf_matches_scalar() {
    let sizes = [0usize, 8, 16, 24, 32, 40, 64, 96, 128];
    for &n in &sizes {
        let mut src = vec![0.0f32; n];
        fill_f32(&mut src, 0xF11F_0001 ^ n as u32);
        let mut dst_r = vec![0.0f32; n];
        let mut dst_d = vec![0.0f32; n];
        vector_clipf_scalar(&mut dst_r, &src, n, -1.5, 2.0);
        vector_clipf(&mut dst_d, &src, n, -1.5, 2.0);
        assert_eq!(dst_d, dst_r, "clipf mismatch n={n}");
    }
}

#[test]
fn audiodsp_vector_clipf_specials() {
    let src = vec![f32::NEG_INFINITY, -100.0, -1.0, -0.0, 0.0, 1.0, 100.0, f32::INFINITY];
    let mut dst_r = vec![0.0f32; 8];
    let mut dst_d = vec![0.0f32; 8];
    vector_clipf_scalar(&mut dst_r, &src, 8, -2.0, 2.0);
    vector_clipf(&mut dst_d, &src, 8, -2.0, 2.0);
    // Compare bitwise for -0.0/NaN safety
    for i in 0..8 {
        assert_eq!(dst_d[i].to_bits(), dst_r[i].to_bits(), "clipf special mismatch at {i}");
    }
}


