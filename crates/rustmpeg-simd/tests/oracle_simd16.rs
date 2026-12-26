use rustmpeg_simd::flacdsp::{
    lpc_16, lpc_16_scalar, lpc_32, lpc_32_scalar, lpc_33, lpc_33_scalar, wasted_32,
    wasted_32_scalar, wasted_33, wasted_33_scalar,
};
use rustmpeg_simd::huffyuvdsp::{
    add_hfyu_left_pred_bgr32, add_hfyu_left_pred_bgr32_scalar, add_hfyu_median_pred_int16,
    add_hfyu_median_pred_int16_scalar, add_int16, add_int16_scalar,
};

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u16(buf: &mut [u16], seed: u32) {
    let mut st = seed;
    for v in buf.iter_mut() {
        *v = (lcg_next(&mut st) >> 16) as u16;
    }
}

fn fill_u8(buf: &mut [u8], seed: u32) {
    let mut st = seed;
    for v in buf.iter_mut() {
        *v = (lcg_next(&mut st) >> 24) as u8;
    }
}

fn fill_i32(buf: &mut [i32], seed: u32) {
    let mut st = seed;
    for v in buf.iter_mut() {
        *v = lcg_next(&mut st) as i32;
    }
}

#[test]
fn huffyuv_add_int16_matches_scalar_and_edges() {
    let masks = [0u16, 0x00FF, 0x0FFF, 0xFFFF, 0x00F0, 0x8001];
    for &mask in &masks {
        for &w in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 255] {
            let mut dst_s = vec![0u16; w + 8];
            let mut src = vec![0u16; w + 8];
            fill_u16(&mut dst_s, 0x1234_0000 ^ (w as u32) ^ mask as u32);
            fill_u16(&mut src, 0x5678_0000 ^ (w as u32) ^ mask as u32);
            let mut dst_d = dst_s.clone();
            // canaries
            for i in w..dst_s.len() {
                dst_s[i] = 0xDEAD;
                dst_d[i] = 0xDEAD;
            }
            add_int16_scalar(&mut dst_s, &src, mask, w);
            add_int16(&mut dst_d, &src, mask, w);
            assert_eq!(dst_s, dst_d, "mask={mask:#x} w={w}");
        }
    }
    // edge patterns
    for &w in &[1usize, 7, 8, 15, 16, 31, 32, 33] {
        let mut dst = vec![0u16; w];
        let mut src = vec![0u16; w];
        for i in 0..w { dst[i] = 0xFFFF; src[i] = 1; }
        let mut dst2 = dst.clone();
        add_int16_scalar(&mut dst, &src, 0xFFFF, w);
        add_int16(&mut dst2, &src, 0xFFFF, w);
        assert_eq!(dst, dst2);
        assert!(dst.iter().take(w).all(|&v| v == 0));
    }
}

#[test]
fn huffyuv_median_pred_int16_matches_scalar() {
    let masks = [0u16, 0x00FF, 0x0FFF, 0xFFFF];
    for &mask in &masks {
        for &w in &[0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64] {
            let mut dst_s = vec![0u16; w + 4];
            let mut dst_d = vec![0u16; w + 4];
            let mut top = vec![0u16; w + 4];
            let mut diff = vec![0u16; w + 4];
            fill_u16(&mut top, 0x1111 ^ w as u32);
            fill_u16(&mut diff, 0x2222 ^ w as u32);
            for i in w..dst_s.len() { dst_s[i] = 0xBEEF; dst_d[i] = 0xBEEF; }
            let mut l_s: u16 = 0x55AA;
            let mut lt_s: u16 = 0x33CC;
            let mut l_d = l_s;
            let mut lt_d = lt_s;
            add_hfyu_median_pred_int16_scalar(&mut dst_s, &top, &diff, mask, w, &mut l_s, &mut lt_s);
            add_hfyu_median_pred_int16(&mut dst_d, &top, &diff, mask, w, &mut l_d, &mut lt_d);
            assert_eq!(dst_s, dst_d, "mask={mask:#x} w={w}");
            assert_eq!(l_s, l_d);
            assert_eq!(lt_s, lt_d);
        }
    }
}

#[test]
fn huffyuv_left_pred_bgr32_matches_scalar() {
    for &w in &[0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127] {
        let bytes = w * 4 + 16;
        let mut src = vec![0u8; bytes];
        let mut dst_s = vec![0u8; bytes];
        let mut dst_d = vec![0u8; bytes];
        fill_u8(&mut src, 0xABC0 ^ w as u32);
        for i in w * 4..bytes { dst_s[i] = 0xCC; dst_d[i] = 0xCC; }
        let mut left_s = [10u8, 20, 30, 40];
        let mut left_d = left_s;
        add_hfyu_left_pred_bgr32_scalar(&mut dst_s, &src, w, &mut left_s);
        add_hfyu_left_pred_bgr32(&mut dst_d, &src, w, &mut left_d);
        assert_eq!(dst_s, dst_d, "w={w}");
        assert_eq!(left_s, left_d, "left w={w}");
    }
}

#[test]
fn flac_wasted32_matches_scalar() {
    for &wasted in &[0u32, 1, 2, 7, 16, 31] {
        for &len in &[0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127] {
            let mut a = vec![0i32; len + 8];
            fill_i32(&mut a, 0xF00D ^ len as u32 ^ wasted);
            let mut b = a.clone();
            for i in len..a.len() { a[i] = 0x13579BDFu32 as i32; b[i] = 0x13579BDFu32 as i32; }
            wasted_32_scalar(&mut a, wasted, len);
            wasted_32(&mut b, wasted, len);
            assert_eq!(a, b, "wasted={wasted} len={len}");
        }
    }
}

#[test]
fn flac_wasted33_matches_scalar() {
    for &wasted in &[0u32, 1, 2, 7, 16, 31, 63] {
        for &len in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
            let mut residual = vec![0i32; len + 8];
            fill_i32(&mut residual, 0xBEEF ^ len as u32 ^ wasted);
            let mut a = vec![0i64; len + 8];
            let mut b = vec![0i64; len + 8];
            for i in len..a.len() { a[i] = i64::from(i as i32) * 1337; b[i] = a[i]; }
            wasted_33_scalar(&mut a, &residual, wasted, len);
            wasted_33(&mut b, &residual, wasted, len);
            assert_eq!(a, b, "wasted={wasted} len={len}");
        }
    }
}

#[test]
fn flac_lpc16_matches_scalar() {
    let mut st = 0x1234_5678u32;
    for order in 0..=32usize {
        for len in [0usize, 1, 2, 3, 7, 8, 17, 33, 64] {
            if order > len { continue; }
            let samples: Vec<i32> = (0..len).map(|_| (lcg_next(&mut st) as i32) >> 8).collect();
            let coeffs: Vec<i32> = (0..order).map(|_| (lcg_next(&mut st) as i32) >> 20).collect();
            let qlevel = (lcg_next(&mut st) % 16) as u32;
            let mut a = samples.clone();
            let mut b = samples.clone();
            lpc_16_scalar(&mut a, &coeffs, order, qlevel, len);
            lpc_16(&mut b, &coeffs, order, qlevel, len);
            assert_eq!(a, b, "order={order} len={len} qlevel={qlevel}");
        }
    }
}

#[test]
fn flac_lpc32_matches_scalar() {
    let mut st = 0x9E37_79B9u32;
    for order in [0usize, 1, 2, 3, 4, 8, 12, 32] {
        for len in [0usize, 1, 2, 7, 8, 33, 64] {
            if order > len { continue; }
            let samples: Vec<i32> = (0..len).map(|_| lcg_next(&mut st) as i32).collect();
            let coeffs: Vec<i32> = (0..order).map(|_| (lcg_next(&mut st) as i32) >> 16).collect();
            let qlevel = (lcg_next(&mut st) % 16) as u32;
            let mut a = samples.clone();
            let mut b = samples.clone();
            lpc_32_scalar(&mut a, &coeffs, order, qlevel, len);
            lpc_32(&mut b, &coeffs, order, qlevel, len);
            assert_eq!(a, b, "order={order} len={len} qlevel={qlevel}");
        }
    }
}

#[test]
fn flac_lpc33_matches_scalar() {
    let mut st = 0xDEAD_BEEFu32;
    for order in [0usize, 1, 2, 7, 8, 32] {
        for len in [0usize, 1, 2, 7, 8, 33, 64] {
            if order > len { continue; }
            let decoded: Vec<i64> = (0..len).map(|i| ((i as i64) - 20) << 27 ^ (lcg_next(&mut st) as i64)).collect();
            let residual: Vec<i32> = (0..len).map(|_| (lcg_next(&mut st) as i32) >> 3).collect();
            let coeffs: Vec<i32> = (0..order).map(|_| (lcg_next(&mut st) as i32) >> 18).collect();
            let qlevel = (lcg_next(&mut st) % 16) as u32;
            let mut a = decoded.clone();
            let mut b = decoded.clone();
            lpc_33_scalar(&mut a, &residual, &coeffs, order, qlevel, len);
            lpc_33(&mut b, &residual, &coeffs, order, qlevel, len);
            assert_eq!(a, b, "order={order} len={len} qlevel={qlevel}");
        }
    }
}
