use rustmpeg_simd::pngdsp::{add_bytes_l2, add_bytes_l2_scalar, add_paeth_prediction, add_paeth_prediction_scalar};
use rustmpeg_simd::svq1encdsp::{ssd_int8_vs_int16, ssd_int8_vs_int16_scalar};

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0xFF) as u8;
    }
}

fn fill_i8(buf: &mut [i8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0xFF) as i8;
    }
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0xFFFF) as i16;
    }
}

#[test]
fn oracle_ssd_int8_vs_int16_tails_and_patterns() {
    let mut state = 0x1357_9BDFu32;
    // all tail residues / sizes
    for size in 0usize..=260 {
        let mut p1 = vec![0i8; size + 32];
        let mut p2 = vec![0i16; size + 32];
        fill_i8(&mut p1, &mut state);
        fill_i16(&mut p2, &mut state);
        let s = ssd_int8_vs_int16_scalar(&p1, &p2, size);
        let d = ssd_int8_vs_int16(&p1, &p2, size);
        assert_eq!(s, d, "dispatch mismatch size={size}");
    }

    // edge patterns
    for &v1 in &[i8::MIN, -1, 0, 1, i8::MAX] {
        for &v2 in &[i16::MIN, -1, 0, 1, i16::MAX] {
            for &size in &[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 255] {
                let p1 = vec![v1; size];
                let p2 = vec![v2; size];
                let s = ssd_int8_vs_int16_scalar(&p1, &p2, size);
                let d = ssd_int8_vs_int16(&p1, &p2, size);
                assert_eq!(s, d, "edge v1={v1} v2={v2} size={size}");
            }
        }
    }
}

#[test]
fn oracle_ssd_int8_vs_int16_lane_positions_and_canary() {
    // Lane-position checks: a single non-zero element at each position should contribute exactly (p1-p2)^2.
    for size in [1usize, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65] {
        for pos in 0..size {
            let mut p1 = vec![0i8; size];
            let mut p2 = vec![0i16; size];
            p1[pos] = 100;
            p2[pos] = -50;
            let expected = (150i32) * (150i32);
            let s = ssd_int8_vs_int16_scalar(&p1, &p2, size);
            let d = ssd_int8_vs_int16(&p1, &p2, size);
            assert_eq!(s, expected, "scalar lane pos={pos} size={size}");
            assert_eq!(d, expected, "dispatch lane pos={pos} size={size}");
        }
    }

    // Canary / unaligned starts: place data at various offsets in a larger buffer.
    let mut state = 0xA5A5_5A5Au32;
    for offset in 0usize..16 {
        for &size in &[0usize, 1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127] {
            let mut p1 = vec![0i8; offset + size + 16];
            let mut p2 = vec![0i16; offset + size + 16];
            // fill canaries
            for i in 0..p1.len() { p1[i] = (lcg_next(&mut state) & 0xFF) as i8; }
            for i in 0..p2.len() { p2[i] = (lcg_next(&mut state) & 0xFFFF) as i16; }
            let p1_slice = &p1[offset..offset + size];
            let p2_slice = &p2[offset..offset + size];
            let s = ssd_int8_vs_int16_scalar(p1_slice, p2_slice, size);
            let d = ssd_int8_vs_int16(p1_slice, p2_slice, size);
            assert_eq!(s, d, "offset={offset} size={size}");
            // buffers unchanged (function doesn't write)
            // (no mutation expected)
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn oracle_ssd_int8_vs_int16_simd_paths() {
    let mut state = 0xDEAD_BEEFu32;
    for &size in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 128, 255, 256, 1024] {
        let mut p1 = vec![0i8; size + 32];
        let mut p2 = vec![0i16; size + 32];
        fill_i8(&mut p1, &mut state);
        fill_i16(&mut p2, &mut state);
        let scalar = ssd_int8_vs_int16_scalar(&p1, &p2, size);
        let disp = ssd_int8_vs_int16(&p1, &p2, size);
        assert_eq!(scalar, disp, "dispatch size={size}");
        // Force-check: if feature detected, call via dispatch again (dispatch already picks it),
        // but also call scalar on same data as baseline.
        // We can't call unsafe internal fns from here (private), so rely on dispatch + has_*.
        if rustmpeg_simd::dispatch::has_sse2() || rustmpeg_simd::dispatch::has_avx2() {
            assert_eq!(scalar, disp, "simd size={size}");
        }
    }
}

#[test]
fn oracle_add_bytes_l2_tails_and_canary() {
    let mut state = 0x2468_ACE0u32;
    for w in 0usize..=260 {
        let mut src1 = vec![0u8; w + 32];
        let mut src2 = vec![0u8; w + 32];
        let mut dst_s = vec![0u8; w + 32];
        let mut dst_d = vec![0u8; w + 32];
        fill_u8(&mut src1, &mut state);
        fill_u8(&mut src2, &mut state);

        // Canary: fill dst with sentinel
        let sentinel = 0xCCu8;
        for v in dst_s.iter_mut() { *v = sentinel; }
        for v in dst_d.iter_mut() { *v = sentinel; }

        add_bytes_l2_scalar(&mut dst_s, &src1, &src2, w);
        add_bytes_l2(&mut dst_d, &src1, &src2, w);
        assert_eq!(&dst_s[..w], &dst_d[..w], "w={w}");
        // canaries untouched
        for i in w..dst_s.len() {
            assert_eq!(dst_s[i], sentinel, "scalar canary overwritten at {i} for w={w}");
            assert_eq!(dst_d[i], sentinel, "dispatch canary overwritten at {i} for w={w}");
        }
    }
}

#[test]
fn oracle_add_bytes_l2_unaligned_and_edges() {
    let mut state = 0x1122_3344u32;
    for offset in 0usize..16 {
        for &w in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128] {
            let mut backing1 = vec![0u8; offset + w + 32];
            let mut backing2 = vec![0u8; offset + w + 32];
            let mut backing_s = vec![0u8; offset + w + 32];
            let mut backing_d = vec![0u8; offset + w + 32];
            fill_u8(&mut backing1, &mut state);
            fill_u8(&mut backing2, &mut state);
            let (s1_pre, s1_rest) = backing1.split_at(offset);
            let (s2_pre, s2_rest) = backing2.split_at(offset);
            let (_, dst_s_rest) = backing_s.split_at_mut(offset);
            let (_, dst_d_rest) = backing_d.split_at_mut(offset);
            let src1 = &s1_rest[..w + 16];
            let src2 = &s2_rest[..w + 16];
            let dst_s = &mut dst_s_rest[..w + 16];
            let dst_d = &mut dst_d_rest[..w + 16];
            add_bytes_l2_scalar(dst_s, src1, src2, w);
            add_bytes_l2(dst_d, src1, src2, w);
            assert_eq!(&dst_s[..w], &dst_d[..w], "offset={offset} w={w}");
            let _ = (s1_pre, s2_pre);
        }
    }

    // Edge patterns
    for &a in &[0u8, 1, 127, 128, 255] {
        for &b in &[0u8, 1, 127, 128, 255] {
            for &w in &[1usize, 7, 8, 15, 16, 31, 32, 63, 64] {
                let src1 = vec![a; w];
                let src2 = vec![b; w];
                let mut dst_s = vec![0u8; w];
                let mut dst_d = vec![0u8; w];
                add_bytes_l2_scalar(&mut dst_s, &src1, &src2, w);
                add_bytes_l2(&mut dst_d, &src1, &src2, w);
                assert_eq!(dst_s, dst_d, "a={a} b={b} w={w}");
                assert_eq!(dst_s[0], a.wrapping_add(b));
            }
        }
    }
}

#[test]
fn oracle_add_paeth_prediction_all_bpp() {
    let mut state = 0xCAFEBABEu32;
    for &bpp in &[1usize, 2, 3, 4, 8] {
        for w in 0usize..=128 {
            let mut dst = vec![0u8; bpp + w];
            let mut top = vec![0u8; bpp + w];
            let mut src = vec![0u8; w];
            fill_u8(&mut dst, &mut state);
            fill_u8(&mut top, &mut state);
            fill_u8(&mut src, &mut state);

            let mut dst_ref = dst.clone();
            let mut dst_disp = dst.clone();
            add_paeth_prediction_scalar(&mut dst_ref, &src, &top, w, bpp);
            add_paeth_prediction(&mut dst_disp, &src, &top, w, bpp);
            assert_eq!(dst_ref, dst_disp, "bpp={bpp} w={w}");
            // left context bytes must remain untouched
            assert_eq!(&dst_ref[..bpp], &dst[..bpp], "left context modified bpp={bpp} w={w}");
        }
    }
}

#[test]
fn oracle_add_paeth_prediction_edge_patterns() {
    // Force paeth decision branches: pa<=pb&&pa<=pc, pb<=pc, else pc
    // Construct cases manually.
    // Case 1: a closest (pa smallest) -> top=10, top_left=10, left=10 => p=0,pc=0 => pa=0
    let mut dst = vec![10u8, 0];
    let top = vec![10u8, 10];
    let src = vec![5u8];
    add_paeth_prediction_scalar(&mut dst, &src, &top, 1, 1);
    assert_eq!(dst[1], 15);

    // Case 2: b closest
    // a=0, b=10, c=0 => p=10, pc=0, pa=10,pb=0,pcost=10 => pb<=pcost => pred=b=10
    let mut dst = vec![0u8, 0];
    let top = vec![0u8, 10];
    let src = vec![1u8];
    add_paeth_prediction_scalar(&mut dst, &src, &top, 1, 1);
    assert_eq!(dst[1], 11);

    // Case 3: c closest
    // a=0, b=0, c=10 => p=-10, pc=-10, pa=10,pb=10,pcost=20 => pa<=pb && pa<=pcost is true (10<=10 and 10<=20) => picks a
    // need different: a=9,b=0,c=10 => p=-10, pc=-1, pa=10,pb=1,pcost=11 => pb<=pcost => b
    // c case: a=10,b=10,c=0 => p=10,pc=10,pa=10,pb=10,pcost=20 => pa<=pb&&pa<=pcost => a
    // find c: a=10,b=2,c=1 => p=1,pc=9,pa=1,pb=9,pcost=10 => a
    // c: a=20,b=0,c=5 => p=-5,pc=15,pa=5,pb=15,pcost=10 => pa=5,pb=15,pcost=10 => pa<=pb true but pa<=pcost 5<=10 true => a
    // better construct: need pa>pcost and pb>pcost. pa=|b-c|, pb=|a-c|, pcost=|b-c+a-c|=|a+b-2c|
    // choose a=5,b=5,c=0: pa=5,pb=5,pcost=10 => a
    // choose a=0,b=0,c=100: pa=100,pb=100,pcost=200? no: p=b-c=-100, pc=a-c=-100, pcost=|p+pc|=200. pa=100,pb=100.
    // choose a=100,b=100,c=0: pa=100,pb=100,pcost=200
    // choose a=0,b=100,c=50: p=50,pc=-50,pa=50,pb=50,pcost=0 => pcost smallest => c
    let mut dst = vec![0u8, 0];
    let top = vec![50u8, 100]; // top_left=50, top=100
    let src = vec![7u8];
    add_paeth_prediction_scalar(&mut dst, &src, &top, 1, 1);
    // a=0,b=100,c=50, p=50,pc=-50,pa=50,pb=50,pcost=0 => pred=c=50
    assert_eq!(dst[1], 57);

    // Wrap behavior (byte result)
    let mut dst = vec![200u8, 0];
    let top = vec![200u8, 200];
    let src = vec![100u8];
    add_paeth_prediction_scalar(&mut dst, &src, &top, 1, 1);
    // pred=a=200, 200+100=300 mod 256 = 44
    assert_eq!(dst[1], 44u8);
}
