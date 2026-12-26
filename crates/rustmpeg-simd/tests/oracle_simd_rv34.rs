// Exhaustive differential oracle for `rustmpeg_simd::rv34dsp`.
//
// Every kernel is compared bit-for-bit against its scalar C-reference
// transcription (`*_scalar`) over:
//
// - random inputs across the full `int16_t` / `int32_t` range,
// - lane-position sweeps (each of the 16 coefficient positions in turn),
// - edge patterns (all-zero, all-`i16::MIN`, all-`i16::MAX`, single nonzero,
//   checkerboard, ramp) including the large coefficients on which the
//   upstream 16-bit-saturating x86 asm diverges from the C reference,
// - every destination stride from 4 up, unaligned base pointers, and
//   canary bytes around the written region,
// - forced CPU-flag levels (scalar / SSE2 / SSE4.1) via the util force/mask.
//
// The `rv34_inv_transform_dc_noround` kernel is additionally swept over
// *all* 65536 `int16_t` DC values.
//
// These are fixed-size 4x4 kernels: there are no loop tails to exercise; the
// stride / unaligned / canary sweeps are the relevant edge coverage.

use std::sync::Mutex;

use rustmpeg_simd::rv34dsp::{
    rv34_idct_add, rv34_idct_add_scalar, rv34_idct_dc_add, rv34_idct_dc_add_scalar,
    rv34_inv_transform_dc_noround, rv34_inv_transform_dc_noround_scalar,
    rv34_inv_transform_noround, rv34_inv_transform_noround_scalar,
};

const CANARY: u8 = 0xA5;

// The forced-flags test mutates the process-global CPU force/mask atomics that
// `dispatch` reads.  Serialising every test in this binary (a) removes the
// race and (b) guarantees the differential tests run with the default flags,
// i.e. through the SIMD kernels whenever the CPU supports them.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn rand_i16(state: &mut u32) -> i16 {
    lcg_next(state) as i16
}

fn rand_u8(state: &mut u32) -> u8 {
    (lcg_next(state) >> 8) as u8
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = rand_i16(state);
    }
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = rand_u8(state);
    }
}

/// All strides probed: small (overlapping-row) values are excluded from the
/// SIMD path (it requires `stride >= 4`) but still run through the public
/// dispatch, which falls back to the scalar reference for them.
const STRIDES: [usize; 14] = [4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 64];

// ---------------------------------------------------------------- idct_add

fn check_idct_add(
    block: &[i16],
    stride: usize,
    offset: usize,
    state: &mut u32,
    tag: &str,
) {
    // Buffer layout: [canary `offset`][work: 3*stride+4][canary 8].
    let work_len = 3 * stride + 4;
    let total = offset + work_len + 8;
    let mut a = vec![CANARY; total];
    let mut b = vec![CANARY; total];
    fill_u8(&mut a[offset..offset + work_len], state);
    b.copy_from_slice(&a);

    let mut ba = [0i16; 16];
    let mut bb = [0i16; 16];
    ba.copy_from_slice(block);
    bb.copy_from_slice(block);

    rv34_idct_add_scalar(&mut a[offset..offset + work_len], stride, &mut ba);
    rv34_idct_add(&mut b[offset..offset + work_len], stride, &mut bb);

    assert_eq!(a, b, "{tag}: stride={stride} offset={offset}");
    assert_eq!(ba, bb, "{tag}: block zeroing stride={stride} offset={offset}");
    assert!(bb.iter().all(|&v| v == 0), "{tag}: block not zeroed");
    // Explicit canary guards (a full-buffer compare already covers these).
    for &v in &a[..offset] {
        assert_eq!(v, CANARY, "{tag}: leading canary clobbered");
    }
    for &v in &a[offset + work_len..] {
        assert_eq!(v, CANARY, "{tag}: trailing canary clobbered");
    }
}

#[test]
fn oracle_rv34_idct_add_random_inputs() {
    let _serial = serial();
    let mut state = 0x1DCAADD1u32;
    for &stride in &STRIDES {
        for offset in 0..4usize {
            for _ in 0..160 {
                let mut block = [0i16; 16];
                fill_i16(&mut block, &mut state);
                check_idct_add(&block, stride, offset, &mut state, "random");
            }
        }
    }
}

#[test]
fn oracle_rv34_idct_add_lane_position() {
    let _serial = serial();
    let mut state = 0x1DCAADD2u32;
    let values = [0i16, 1, -1, 255, 256, 2520, 2521, 3000, -3000, 16384, 32767, -32768];
    for pos in 0..16usize {
        for &v in &values {
            let mut block = [0i16; 16];
            block[pos] = v;
            for &stride in &[4usize, 5, 8, 17] {
                for offset in 0..3usize {
                    check_idct_add(&block, stride, offset, &mut state, "lane");
                }
            }
        }
    }
}

#[test]
fn oracle_rv34_idct_add_edges() {
    let _serial = serial();
    let mut state = 0x1DCAADD3u32;
    let patterns: Vec<([i16; 16], &str)> = vec![
        ([0i16; 16], "zeros"),
        ([i16::MAX; 16], "all-max"),
        ([i16::MIN; 16], "all-min"),
        ([1i16; 16], "all-one"),
        ([-1i16; 16], "all-minus-one"),
        ([3000i16; 16], "all-3000"),
        ([-3000i16; 16], "all-minus-3000"),
    ];
    for (block, name) in &patterns {
        for &stride in &STRIDES {
            for offset in 0..4usize {
                check_idct_add(block, stride, offset, &mut state, name);
            }
        }
    }
    // Checkerboard / ramp / alternating extremes.
    for &stride in &STRIDES {
        for offset in 0..4usize {
            let mut cb = [0i16; 16];
            let mut ramp = [0i16; 16];
            let mut alt = [0i16; 16];
            for i in 0..16 {
                cb[i] = if i % 2 == 0 { 32767 } else { -32768 };
                ramp[i] = (i as i16).wrapping_mul(4096);
                alt[i] = if i % 3 == 0 { 3000 } else { -3000 };
            }
            check_idct_add(&cb, stride, offset, &mut state, "checkerboard");
            check_idct_add(&ramp, stride, offset, &mut state, "ramp");
            check_idct_add(&alt, stride, offset, &mut state, "alternating");
        }
    }
    // Single large coefficient at every position (upstream-asm divergence).
    for pos in 0..16usize {
        for &v in &[3000i16, -3000, 32767, -32768, 2521, -2521] {
            let mut block = [0i16; 16];
            block[pos] = v;
            for &stride in &[4usize, 8, 17] {
                check_idct_add(&block, stride, 1, &mut state, "large-coeff");
            }
        }
    }
}

// ------------------------------------------------------- inv_transform_noround

fn check_noround(block: &[i16], tag: &str) {
    let mut a = [0i16; 16];
    let mut b = [0i16; 16];
    a.copy_from_slice(block);
    b.copy_from_slice(block);
    rv34_inv_transform_noround_scalar(&mut a);
    rv34_inv_transform_noround(&mut b);
    assert_eq!(a, b, "{tag}");
}

#[test]
fn oracle_rv34_inv_transform_noround_random() {
    let _serial = serial();
    let mut state = 0x1234ABCDu32;
    for _ in 0..4096 {
        let mut block = [0i16; 16];
        fill_i16(&mut block, &mut state);
        check_noround(&block, "random");
    }
}

#[test]
fn oracle_rv34_inv_transform_noround_lane_position() {
    let _serial = serial();
    let values = [0i16, 1, -1, 2520, 2521, 3000, -3000, 16384, 32767, -32768];
    for pos in 0..16usize {
        for &v in &values {
            let mut block = [0i16; 16];
            block[pos] = v;
            check_noround(&block, "lane");
        }
    }
}

#[test]
fn oracle_rv34_inv_transform_noround_edges() {
    let _serial = serial();
    for &v in &[0i16, 1, -1, i16::MAX, i16::MIN, 3000, -3000] {
        check_noround(&[v; 16], "uniform");
    }
    let mut cb = [0i16; 16];
    let mut ramp = [0i16; 16];
    for i in 0..16 {
        cb[i] = if i % 2 == 0 { 32767 } else { -32768 };
        ramp[i] = (i as i16).wrapping_mul(4096);
    }
    check_noround(&cb, "checkerboard");
    check_noround(&ramp, "ramp");
    // Single large coefficient at every position.
    for pos in 0..16usize {
        for &v in &[3000i16, -3000, 32767, -32768] {
            let mut block = [0i16; 16];
            block[pos] = v;
            check_noround(&block, "large-coeff");
        }
    }
}

// ------------------------------------------------------------- idct_dc_add

fn check_dc_add(dc: i32, stride: usize, offset: usize, state: &mut u32, tag: &str) {
    let work_len = 3 * stride + 4;
    let total = offset + work_len + 8;
    let mut a = vec![CANARY; total];
    let mut b = vec![CANARY; total];
    fill_u8(&mut a[offset..offset + work_len], state);
    b.copy_from_slice(&a);

    rv34_idct_dc_add_scalar(&mut a[offset..offset + work_len], stride, dc);
    rv34_idct_dc_add(&mut b[offset..offset + work_len], stride, dc);

    assert_eq!(a, b, "{tag}: dc={dc} stride={stride} offset={offset}");
    for &v in &a[..offset] {
        assert_eq!(v, CANARY, "{tag}: leading canary clobbered");
    }
    for &v in &a[offset + work_len..] {
        assert_eq!(v, CANARY, "{tag}: trailing canary clobbered");
    }
}

#[test]
fn oracle_rv34_idct_dc_add_values() {
    let _serial = serial();
    let mut state = 0xDCAADD1u32;
    let mut dcs: Vec<i32> = vec![
        0, 1, -1, 2, 5, 6, 7, 100, -100, 1000, -1000, 16384, -16384,
        197_000, -197_000, 197_600, -198_600, 1_000_000, -1_000_000,
        12_000_000, -12_000_000, i32::MAX, i32::MIN, i32::MAX / 169,
        i32::MIN / 169, i32::MAX / 169 + 1, i32::MIN / 169 - 1,
    ];
    // Boundary sweep around the upstream-asm divergence threshold.
    for dc in 196_000i32..=199_000 {
        dcs.push(dc);
        dcs.push(-dc);
    }
    for &dc in &dcs {
        for &stride in &STRIDES {
            for offset in 0..4usize {
                check_dc_add(dc, stride, offset, &mut state, "values");
            }
        }
    }
}

#[test]
fn oracle_rv34_idct_dc_add_random() {
    let _serial = serial();
    let mut state = 0xDCAADD2u32;
    for _ in 0..2000 {
        let dc = lcg_next(&mut state) as i32;
        let stride = STRIDES[(lcg_next(&mut state) as usize) % STRIDES.len()];
        let offset = (lcg_next(&mut state) as usize) % 4;
        check_dc_add(dc, stride, offset, &mut state, "random");
    }
}

// ------------------------------------------------- inv_transform_dc_noround

#[test]
fn oracle_rv34_inv_transform_dc_noround_exhaustive() {
    let _serial = serial();
    // Every int16_t DC value.
    for v in i16::MIN..=i16::MAX {
        let mut a = [0x5A5Ai16; 16];
        let mut b = [0x5A5Ai16; 16];
        a[0] = v;
        b[0] = v;
        rv34_inv_transform_dc_noround_scalar(&mut a);
        rv34_inv_transform_dc_noround(&mut b);
        assert_eq!(a, b, "block[0]={v}");
    }
}

#[test]
fn oracle_rv34_inv_transform_dc_noround_nonzero_rest() {
    let _serial = serial();
    // The other 15 coefficients are irrelevant but must be overwritten.
    let mut state = 0xDCAADD3u32;
    for _ in 0..512 {
        let mut a = [0i16; 16];
        let mut b = [0i16; 16];
        fill_i16(&mut a, &mut state);
        b.copy_from_slice(&a);
        let v = rand_i16(&mut state);
        a[0] = v;
        b[0] = v;
        rv34_inv_transform_dc_noround_scalar(&mut a);
        rv34_inv_transform_dc_noround(&mut b);
        assert_eq!(a, b, "dc={v}");
    }
}

// ------------------------------------------------------------- known answer

#[test]
fn oracle_rv34_known_answer_dc_only() {
    let _serial = serial();
    // A DC-only block (block[0] = X, rest 0) is equivalent to the DC-only
    // kernels: idct_add adds (169*X + 0x200) >> 10 to all 16 pixels and
    // zeroes the block; the noround kernels write (507*X) >> 11 to all 16
    // coefficients.  Hand-computed from the C reference.
    for &x in &[0i16, 1, 6, 16, 100, -100, 1000, 32767, -32768] {
        let add = (169 * x as i32 + 0x200) >> 10;
        let nor = ((507 * x as i32) >> 11) as i16;
        let p = (10 + add).clamp(0, 255) as u8;

        let mut dst = [10u8; 3 * 8 + 4];
        let mut block = [0i16; 16];
        block[0] = x;
        rv34_idct_add(&mut dst, 8, &mut block);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(dst[i * 8 + j], p, "idct_add x={x}");
            }
        }
        assert!(block.iter().all(|&v| v == 0), "idct_add zeroed x={x}");

        let mut nb = [0i16; 16];
        nb[0] = x;
        rv34_inv_transform_noround(&mut nb);
        assert!(nb.iter().all(|&v| v == nor), "noround x={x}");

        let mut db = [0i16; 16];
        db[0] = x;
        rv34_inv_transform_dc_noround(&mut db);
        assert!(db.iter().all(|&v| v == nor), "dc_noround x={x}");

        let mut dd = [10u8; 3 * 8 + 4];
        rv34_idct_dc_add(&mut dd, 8, x as i32);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(dd[i * 8 + j], p, "dc_add x={x}");
            }
        }
    }
    // Spot values: (169*6+512)>>10 == 1, (169*100+512)>>10 == 17,
    // (507*16)>>11 == 3, (507*100)>>11 == 24.
    assert_eq!((169 * 6 + 0x200) >> 10, 1);
    assert_eq!((169 * 100 + 0x200) >> 10, 17);
    assert_eq!((507 * 16) >> 11, 3);
    assert_eq!((507 * 100) >> 11, 24);
}

// ------------------------------------------------------------ forced flags

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_rv34_forced_flags() {
    let _serial = serial();
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_SSE2,
        AV_CPU_FLAG_SSE4,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 3] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSE4, "sse4"),
    ];
    let mut state = 0xF00D1234u32;
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        // idct_add
        for &stride in &[4usize, 8, 17] {
            for offset in 0..3usize {
                for _ in 0..40 {
                    let work_len = 3 * stride + 4;
                    let total = offset + work_len + 8;
                    let mut a = vec![CANARY; total];
                    let mut b = vec![CANARY; total];
                    fill_u8(&mut a[offset..offset + work_len], &mut state);
                    b.copy_from_slice(&a);
                    let mut ba = [0i16; 16];
                    let mut bb = [0i16; 16];
                    fill_i16(&mut ba, &mut state);
                    bb.copy_from_slice(&ba);
                    rv34_idct_add_scalar(&mut a[offset..offset + work_len], stride, &mut ba);
                    rv34_idct_add(&mut b[offset..offset + work_len], stride, &mut bb);
                    assert_eq!(a, b, "{name}: idct_add stride={stride} offset={offset}");
                    assert_eq!(ba, bb);
                }
            }
        }
        // idct_dc_add
        for &dc in &[0i32, 1, -1, 100, -100, 197_000, -197_000, i32::MAX, i32::MIN] {
            for &stride in &[4usize, 8, 17] {
                for offset in 0..3usize {
                    check_dc_add(dc, stride, offset, &mut state, name);
                }
            }
        }
        // noround + dc_noround
        for _ in 0..64 {
            let mut block = [0i16; 16];
            fill_i16(&mut block, &mut state);
            check_noround(&block, name);
            let mut a = block;
            let mut b = block;
            rv34_inv_transform_dc_noround_scalar(&mut a);
            rv34_inv_transform_dc_noround(&mut b);
            assert_eq!(a, b, "{name}: dc_noround");
        }
    }
}

// ------------------------------------------------------- SIMD path coverage

#[test]
fn oracle_rv34_simd_path_available() {
    let _serial = serial();
    // On a CPU with SSE4.1 the public dispatch exercises the SIMD kernels;
    // the differential tests above therefore already cover them.  Assert the
    // feature so a silent scalar-only fallback cannot mask a SIMD regression.
    if std::is_x86_feature_detected!("sse4.1") {
        assert!(rustmpeg_simd::dispatch::has_sse41());
    }
    assert!(std::is_x86_feature_detected!("sse2"));
    assert!(rustmpeg_simd::dispatch::has_sse2());
}

// ------------------------------------------------------- overlapping rows

#[test]
fn oracle_rv34_idct_add_overlapping_rows() {
    let _serial = serial();
    // stride < 4: the four destination rows overlap, so C's sequential
    // per-row read-modify-write order is observable.  The SIMD path requires
    // stride >= 4 and the public dispatch falls back to the scalar reference,
    // which preserves that order.  Verify no panic, dispatch == scalar, and
    // that bytes outside the written region are untouched.
    let mut state = 0x0E5A1234u32;
    for &stride in &[1usize, 2, 3] {
        for offset in 0..4usize {
            for _ in 0..64 {
                let work_len = 3 * stride + 4;
                let total = offset + work_len + 8;
                let mut a = vec![CANARY; total];
                let mut b = vec![CANARY; total];
                fill_u8(&mut a[offset..offset + work_len], &mut state);
                b.copy_from_slice(&a);
                let mut ba = [0i16; 16];
                let mut bb = [0i16; 16];
                fill_i16(&mut ba, &mut state);
                bb.copy_from_slice(&ba);
                rv34_idct_add_scalar(&mut a[offset..offset + work_len], stride, &mut ba);
                rv34_idct_add(&mut b[offset..offset + work_len], stride, &mut bb);
                assert_eq!(a, b, "overlap stride={stride} offset={offset}");
                assert_eq!(ba, bb);
                for &v in &a[..offset] {
                    assert_eq!(v, CANARY, "overlap leading canary");
                }
                for &v in &a[offset + work_len..] {
                    assert_eq!(v, CANARY, "overlap trailing canary");
                }
            }
        }
    }
}

#[test]
fn oracle_rv34_idct_dc_add_overlapping_rows() {
    let _serial = serial();
    let mut state = 0x0E5A5678u32;
    for &stride in &[1usize, 2, 3] {
        for offset in 0..4usize {
            for &dc in &[0i32, 1, -1, 100, -100, i32::MAX, i32::MIN] {
                check_dc_add(dc, stride, offset, &mut state, "overlap");
            }
        }
    }
}

// ------------------------------------------------- non-DC known answer

#[test]
fn oracle_rv34_known_answer_single_coeff() {
    let _serial = serial();
    // Hand-computed from the C reference for block[4] = 100 (row 1, col 0),
    // every other coefficient zero.  The row transform yields
    // temp[0..3] = [1700, 700, -700, -1700] and temp[4..15] = 0, so the
    // column pass has z2 = z3 = 0 and z0 = z1 = 13*temp[i] + 0x200 (idct_add)
    // or 39*temp[i] (noround):
    //
    // idct_add adds (13*temp[i] + 0x200) >> 10 to every pixel of row i:
    //   22612>>10 = 22, 9612>>10 = 9, -8588>>10 = -9, -21588>>10 = -22.
    // noround writes (39*temp[i]) >> 11 to all four columns of row i:
    //   66300>>11 = 32, 27300>>11 = 13, -27300>>11 = -14, -66300>>11 = -33.
    let mut block = [0i16; 16];
    block[4] = 100;

    let mut dst = [10u8; 3 * 8 + 4];
    let mut b = block;
    rv34_idct_add(&mut dst, 8, &mut b);
    let expect_row = [22i32, 9, -9, -22];
    for i in 0..4 {
        for j in 0..4 {
            let p = (10 + expect_row[i]).clamp(0, 255) as u8;
            assert_eq!(dst[i * 8 + j], p, "idct_add row {i} col {j}");
        }
    }
    assert!(b.iter().all(|&v| v == 0), "idct_add must zero the block");

    let mut nb = block;
    rv34_inv_transform_noround(&mut nb);
    let expect_nor = [32i16, 13, -14, -33];
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(nb[i * 4 + j], expect_nor[i], "noround row {i} col {j}");
        }
    }
}

// ---------------------------------------------------- unaligned block pointer

#[test]
fn oracle_rv34_unaligned_block() {
    let _serial = serial();
    // The kernels take an arbitrary `&mut [i16]` block.  The SIMD paths use
    // unaligned loads/stores, so a block whose start is not 16-byte aligned
    // must give identical results to the scalar reference.  Offset the block
    // by 1 and 3 int16_t (2 / 6 bytes) inside a larger buffer.
    let mut state = 0x0A11CE5u32;
    for &boff in &[1usize, 3] {
        for &stride in &[4usize, 8, 17] {
            for offset in 0..3usize {
                for _ in 0..40 {
                    let work_len = 3 * stride + 4;
                    let total = offset + work_len + 8;
                    let mut a = vec![CANARY; total];
                    let mut b = vec![CANARY; total];
                    fill_u8(&mut a[offset..offset + work_len], &mut state);
                    b.copy_from_slice(&a);

                    let mut ba = [0i16; 19];
                    let mut bb = [0i16; 19];
                    fill_i16(&mut ba[boff..boff + 16], &mut state);
                    bb[boff..boff + 16].copy_from_slice(&ba[boff..boff + 16]);

                    rv34_idct_add_scalar(&mut a[offset..offset + work_len], stride, &mut ba[boff..boff + 16]);
                    rv34_idct_add(&mut b[offset..offset + work_len], stride, &mut bb[boff..boff + 16]);
                    assert_eq!(a, b, "unaligned idct_add boff={boff} stride={stride}");
                    assert_eq!(ba, bb);
                    assert!(bb[boff..boff + 16].iter().all(|&v| v == 0));

                    // noround with the same unaligned block.
                    let mut na = ba;
                    let mut nb = bb;
                    // restore a non-zero block (idct_add zeroed bb above)
                    fill_i16(&mut na[boff..boff + 16], &mut state);
                    nb[boff..boff + 16].copy_from_slice(&na[boff..boff + 16]);
                    rv34_inv_transform_noround_scalar(&mut na[boff..boff + 16]);
                    rv34_inv_transform_noround(&mut nb[boff..boff + 16]);
                    assert_eq!(na, nb, "unaligned noround boff={boff}");

                    // dc_noround with the same unaligned block.
                    let mut da = na;
                    let mut db = nb;
                    rv34_inv_transform_dc_noround_scalar(&mut da[boff..boff + 16]);
                    rv34_inv_transform_dc_noround(&mut db[boff..boff + 16]);
                    assert_eq!(da, db, "unaligned dc_noround boff={boff}");
                }
            }
        }
    }
}
