use rustmpeg_simd::lpcdsp::{lpc_apply_welch_window, lpc_apply_welch_window_scalar};
use rustmpeg_simd::sbcdsp::{
    sbc_calc_scalefactors, sbc_calc_scalefactors_scalar, SBC_MAX_BLOCKS, SBC_MAX_CHANNELS,
    SBC_MAX_SUBBANDS,
};
use rustmpeg_simd::utvideodsp::{
    restore_rgb_planes, restore_rgb_planes10, restore_rgb_planes10_scalar, restore_rgb_planes_scalar,
};

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0xFF) as u8;
    }
}

fn fill_u16_10bit(buf: &mut [u16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) & 0x3FF) as u16;
    }
}

#[test]
fn oracle_utvideodsp_restore_rgb_planes_8bit() {
    let mut state = 0xC0FFEE01u32;
    let widths = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127, 128];
    let heights = [1usize, 2, 3, 7];
    for &h in &heights {
        for &w in &widths {
            for pad in [0usize, 1, 7, 16] {
                let stride = w + pad;
                let len = stride * h + 32;
                let mut r0 = vec![0u8; len];
                let mut g0 = vec![0u8; len];
                let mut b0 = vec![0u8; len];
                fill_u8(&mut r0, &mut state);
                fill_u8(&mut g0, &mut state);
                fill_u8(&mut b0, &mut state);
                let mut r1 = r0.clone();
                let mut g1 = g0.clone();
                let mut b1 = b0.clone();
                let mut r2 = r0.clone();
                let mut g2 = g0.clone();
                let mut b2 = b0.clone();

                restore_rgb_planes_scalar(&mut r0, &mut g0, &mut b0, stride, stride, stride, w, h);
                restore_rgb_planes(&mut r1, &mut g1, &mut b1, stride, stride, stride, w, h);

                assert_eq!(r0, r1, "r mismatch w={w} h={h} pad={pad}");
                assert_eq!(g0, g1, "g mismatch w={w} h={h} pad={pad}");
                assert_eq!(b0, b1, "b mismatch w={w} h={h} pad={pad}");

                // Unaligned start (offset by 1) to exercise unaligned loads.
                if len > stride * h + 1 {
                    let (rr0, gg0, bb0) = (&mut r2[1..], &mut g2[1..], &mut b2[1..]);
                    let mut rr1 = rr0.to_vec();
                    let mut gg1 = gg0.to_vec();
                    let mut bb1 = bb0.to_vec();
                    restore_rgb_planes_scalar(rr0, gg0, bb0, stride, stride, stride, w, h);
                    restore_rgb_planes(&mut rr1, &mut gg1, &mut bb1, stride, stride, stride, w, h);
                    assert_eq!(rr0, &rr1[..], "unaligned r mismatch w={w} h={h}");
                    assert_eq!(bb0, &bb1[..], "unaligned b mismatch w={w} h={h}");
                }
            }
        }
    }
}

#[test]
fn oracle_utvideodsp_restore_rgb_planes_8bit_canary() {
    let mut state = 0xBAD5EEDu32;
    for &w in &[1usize, 7, 15, 31, 33, 64] {
        let h = 3usize;
        let pad = 8usize;
        let stride = w + pad;
        let len = stride * h;
        let mut r = vec![0u8; len];
        let mut g = vec![0u8; len];
        let mut b = vec![0u8; len];
        fill_u8(&mut r, &mut state);
        fill_u8(&mut g, &mut state);
        fill_u8(&mut b, &mut state);
        let mut r_ref = r.clone();
        let mut g_ref = g.clone();
        let mut b_ref = b.clone();
        restore_rgb_planes_scalar(&mut r_ref, &mut g_ref, &mut b_ref, stride, stride, stride, w, h);
        restore_rgb_planes(&mut r, &mut g, &mut b, stride, stride, stride, w, h);
        assert_eq!(r, r_ref);
        assert_eq!(g, g_ref);
        assert_eq!(b, b_ref);
        // Canary: bytes outside width on each row must be untouched.
        // (We compared full buffers, which includes canaries - so this is covered.)
    }
}

#[test]
fn oracle_utvideodsp_restore_rgb_planes10() {
    let mut state = 0x10203040u32;
    let widths = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 127];
    let heights = [1usize, 2, 5];
    for &h in &heights {
        for &w in &widths {
            for pad in [0usize, 1, 3, 8] {
                let stride = w + pad;
                let len = stride * h + 16;
                let mut r0 = vec![0u16; len];
                let mut g0 = vec![0u16; len];
                let mut b0 = vec![0u16; len];
                fill_u16_10bit(&mut r0, &mut state);
                fill_u16_10bit(&mut g0, &mut state);
                fill_u16_10bit(&mut b0, &mut state);
                let mut r1 = r0.clone();
                let mut g1 = g0.clone();
                let mut b1 = b0.clone();
                restore_rgb_planes10_scalar(&mut r0, &mut g0, &mut b0, stride, stride, stride, w, h);
                restore_rgb_planes10(&mut r1, &mut g1, &mut b1, stride, stride, stride, w, h);
                assert_eq!(r0, r1, "r10 mismatch w={w} h={h} pad={pad}");
                assert_eq!(g0, g1, "g10 mismatch w={w} h={h} pad={pad}");
                assert_eq!(b0, b1, "b10 mismatch w={w} h={h} pad={pad}");
            }
        }
    }
}

#[test]
fn oracle_utvideodsp_restore_rgb_planes10_edges() {
    // Edge patterns: 0, 0x3FF, 0x200 boundaries.
    let w = 33usize;
    let h = 2usize;
    let stride = w;
    let mut r = vec![0u16; stride * h];
    let mut g = vec![0u16; stride * h];
    let mut b = vec![0u16; stride * h];
    for i in 0..(stride * h) {
        r[i] = match i % 4 { 0 => 0, 1 => 0x3FF, 2 => 0x200, _ => 0x1FF };
        g[i] = match i % 5 { 0 => 0, 1 => 0x3FF, 2 => 0x200, 3 => 1, _ => 0x155 };
        b[i] = match i % 3 { 0 => 0, 1 => 0x3FF, _ => 0x200 };
    }
    let mut r1 = r.clone();
    let mut g1 = g.clone();
    let mut b1 = b.clone();
    restore_rgb_planes10_scalar(&mut r, &mut g, &mut b, stride, stride, stride, w, h);
    restore_rgb_planes10(&mut r1, &mut g1, &mut b1, stride, stride, stride, w, h);
    assert_eq!(r, r1);
    assert_eq!(b, b1);
}

#[test]
fn oracle_lpc_apply_welch_window() {
    let mut state = 0xA11CE5u32;
    let lens = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 128, 129];
    for &len in &lens {
        let mut data = vec![0i32; len + 8];
        for v in data.iter_mut() {
            *v = lcg_next(&mut state) as i32;
        }
        let mut out_ref = vec![f64::NAN; len + 8];
        let mut out_disp = vec![f64::NAN; len + 8];
        // canaries after len
        for i in len..(len + 8) {
            out_ref[i] = 123456.789 + i as f64;
            out_disp[i] = 123456.789 + i as f64;
        }
        lpc_apply_welch_window_scalar(&data, len, &mut out_ref);
        lpc_apply_welch_window(&data, len, &mut out_disp);
        for i in 0..len {
            assert_eq!(
                out_ref[i].to_bits(),
                out_disp[i].to_bits(),
                "welch mismatch len={len} i={i} ref={} disp={}",
                out_ref[i],
                out_disp[i]
            );
        }
        // canaries
        for i in len..(len + 8) {
            assert_eq!(out_ref[i].to_bits(), out_disp[i].to_bits(), "canary clobbered len={len} i={i}");
        }
    }
}

#[test]
fn oracle_lpc_apply_welch_window_edges() {
    // Edge values in data
    for &len in &[2usize, 3, 7, 8, 15, 16] {
        let mut data = vec![0i32; len];
        for (i, v) in data.iter_mut().enumerate() {
            *v = match i % 5 {
                0 => 0,
                1 => i32::MAX,
                2 => i32::MIN,
                3 => -1,
                _ => 1,
            };
        }
        let mut out_ref = vec![0.0f64; len];
        let mut out_disp = vec![0.0f64; len];
        lpc_apply_welch_window_scalar(&data, len, &mut out_ref);
        lpc_apply_welch_window(&data, len, &mut out_disp);
        for i in 0..len {
            assert_eq!(out_ref[i].to_bits(), out_disp[i].to_bits(), "edge len={len} i={i}");
        }
    }
}

#[test]
fn oracle_sbc_calc_scalefactors() {
    let mut state = 0x5BC05BC0u32;
    let blocks_list = [1usize, 4, 8, 12, 16];
    let channels_list = [1usize, 2];
    let subbands_list = [4usize, 8];
    for &blocks in &blocks_list {
        for &channels in &channels_list {
            for &subbands in &subbands_list {
                let mut sb_sample_f = [[[0i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS];
                for blk in 0..SBC_MAX_BLOCKS {
                    for ch in 0..SBC_MAX_CHANNELS {
                        for sb in 0..SBC_MAX_SUBBANDS {
                            sb_sample_f[blk][ch][sb] = (lcg_next(&mut state) as i32) >> 1;
                        }
                    }
                }
                let mut sf_ref = [[0u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS];
                let mut sf_disp = [[0u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS];
                // Fill with canaries
                for ch in 0..SBC_MAX_CHANNELS {
                    for sb in 0..SBC_MAX_SUBBANDS {
                        sf_ref[ch][sb] = 0xDEAD_BEEF;
                        sf_disp[ch][sb] = 0xDEAD_BEEF;
                    }
                }
                sbc_calc_scalefactors_scalar(&sb_sample_f, &mut sf_ref, blocks, channels, subbands);
                sbc_calc_scalefactors(&sb_sample_f, &mut sf_disp, blocks, channels, subbands);
                assert_eq!(sf_ref, sf_disp, "sbc scalefactors mismatch blocks={blocks} ch={channels} sb={subbands}");

                // Ensure untouched lanes remain canary when subbands/channels smaller
                for ch in channels..SBC_MAX_CHANNELS {
                    for sb in 0..SBC_MAX_SUBBANDS {
                        assert_eq!(sf_disp[ch][sb], 0xDEAD_BEEF, "canary ch lane clobbered");
                    }
                }
                for ch in 0..channels {
                    for sb in subbands..SBC_MAX_SUBBANDS {
                        assert_eq!(sf_disp[ch][sb], 0xDEAD_BEEF, "canary sb lane clobbered");
                    }
                }
            }
        }
    }
}

#[test]
fn oracle_sbc_calc_scalefactors_edges() {
    let mut sb_sample_f = [[[0i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS];
    let mut sf_ref = [[0u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS];
    let mut sf_disp = [[0u32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS];
    // All zeros
    sbc_calc_scalefactors_scalar(&sb_sample_f, &mut sf_ref, 16, 2, 8);
    sbc_calc_scalefactors(&sb_sample_f, &mut sf_disp, 16, 2, 8);
    assert_eq!(sf_ref, sf_disp);

    // Edge magnitudes
    let patterns = [0i32, 1, -1, 2, -2, 32767, -32768, 32768, -32769, i32::MAX, i32::MIN + 1];
    for (idx, &p) in patterns.iter().enumerate() {
        let blk = idx % 16;
        let ch = (idx / 16) % 2;
        let sb = (idx / 32) % 8;
        sb_sample_f[blk][ch][sb] = p;
    }
    sbc_calc_scalefactors_scalar(&sb_sample_f, &mut sf_ref, 16, 2, 8);
    sbc_calc_scalefactors(&sb_sample_f, &mut sf_disp, 16, 2, 8);
    assert_eq!(sf_ref, sf_disp);

    // Single-sample extremes per position
    for ch in 0..2 {
        for sb in 0..8 {
            let mut sbf = [[[0i32; SBC_MAX_SUBBANDS]; SBC_MAX_CHANNELS]; SBC_MAX_BLOCKS];
            sbf[7][ch][sb] = i32::MIN + 1;
            let mut a = [[0u32; 8]; 2];
            let mut b = [[0u32; 8]; 2];
            sbc_calc_scalefactors_scalar(&sbf, &mut a, 16, 2, 8);
            sbc_calc_scalefactors(&sbf, &mut b, 16, 2, 8);
            assert_eq!(a, b, "extreme at ch={ch} sb={sb}");
        }
    }
}
