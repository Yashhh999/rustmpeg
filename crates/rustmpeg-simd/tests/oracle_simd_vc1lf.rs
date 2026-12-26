//! Exhaustive differential oracle for `rustmpeg_simd::vc1dsp_loopfilter`.
//!
//! The scalar C port (`vc1_*_scalar`) is the oracle; the SIMD dispatch must
//! match it bit-for-bit.  Covers:
//!
//! - all six entry points (v/h x 4/8/16),
//! - random data (LCG), edge patterns (0/255/alternating/spikes/ramps),
//! - pq sweep 0..=255 plus edge values,
//! - origin offsets 0..31 (unaligned loads) and the valid stride domain
//!   (v: `stride >= width` for the 4-wide, `>= 8` for 8/16-wide; h: `>= 8`;
//!   the C reference is sequential, so smaller strides are out of contract),
//! - canary bytes outside the filtered region (sentinel + full-buffer),
//! - forced CPU-flag matrix (scalar / SSE2 / SSSE3 / SSE4.1),
//! - hand-computed known-answer vectors,
//! - group-of-4 gating (only the 3rd lane of a group enables the group).

use rustmpeg_simd::vc1dsp_loopfilter::{
    vc1_h_loop_filter16, vc1_h_loop_filter16_scalar, vc1_h_loop_filter4,
    vc1_h_loop_filter4_scalar, vc1_h_loop_filter8, vc1_h_loop_filter8_scalar,
    vc1_v_loop_filter16, vc1_v_loop_filter16_scalar, vc1_v_loop_filter4,
    vc1_v_loop_filter4_scalar, vc1_v_loop_filter8, vc1_v_loop_filter8_scalar,
};

type LfFn = fn(&mut [u8], usize, usize, i32);

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as u8;
    }
}

/// Byte range touched by a vertical filter (C's `[src-4*stride, src+3*stride+width)`).
#[inline]
fn v_region(stride: usize, origin: usize, width: usize) -> (usize, usize) {
    (origin - 4 * stride, origin + 3 * stride + width)
}

/// Byte range touched by a horizontal filter (C's `[src-4, src+(height-1)*stride+4)`).
#[inline]
fn h_region(stride: usize, origin: usize, height: usize) -> (usize, usize) {
    (origin - 4, origin + (height - 1) * stride + 4)
}

/// Differential check for a vertical filter: random buffer, full-buffer
/// compare (which also proves the canaries outside the region are intact).
fn diff_v(
    name: &str,
    width: usize,
    stride: usize,
    origin: usize,
    pq: i32,
    scalar: LfFn,
    dispatch: LfFn,
    state: &mut u32,
) {
    let (start, end) = v_region(stride, origin, width);
    let buf_len = end + 32;
    let mut a = vec![0u8; buf_len];
    fill_u8(&mut a, state);
    let mut b = a.clone();
    scalar(&mut a, stride, origin, pq);
    dispatch(&mut b, stride, origin, pq);
    assert_eq!(
        a, b,
        "{name} mismatch stride={stride} origin={origin} pq={pq} width={width}"
    );
    // Explicit canary assertions (redundant with the full compare, but
    // documents the contract and pinpoints the first bad byte).
    for i in 0..start {
        assert_eq!(a[i], b[i], "{name} canary-before i={i}");
    }
    for i in end..buf_len {
        assert_eq!(a[i], b[i], "{name} canary-after i={i}");
    }
}

/// Differential check for a horizontal filter.
fn diff_h(
    name: &str,
    height: usize,
    stride: usize,
    origin: usize,
    pq: i32,
    scalar: LfFn,
    dispatch: LfFn,
    state: &mut u32,
) {
    let (start, end) = h_region(stride, origin, height);
    let buf_len = end + 32;
    let mut a = vec![0u8; buf_len];
    fill_u8(&mut a, state);
    let mut b = a.clone();
    scalar(&mut a, stride, origin, pq);
    dispatch(&mut b, stride, origin, pq);
    assert_eq!(
        a, b,
        "{name} mismatch stride={stride} origin={origin} pq={pq} height={height}"
    );
    for i in 0..start {
        assert_eq!(a[i], b[i], "{name} canary-before i={i}");
    }
    for i in end..buf_len {
        assert_eq!(a[i], b[i], "{name} canary-after i={i}");
    }
}

fn v_pair(width: usize) -> (LfFn, LfFn) {
    match width {
        4 => (vc1_v_loop_filter4_scalar, vc1_v_loop_filter4),
        8 => (vc1_v_loop_filter8_scalar, vc1_v_loop_filter8),
        _ => (vc1_v_loop_filter16_scalar, vc1_v_loop_filter16),
    }
}

fn h_pair(height: usize) -> (LfFn, LfFn) {
    match height {
        4 => (vc1_h_loop_filter4_scalar, vc1_h_loop_filter4),
        8 => (vc1_h_loop_filter8_scalar, vc1_h_loop_filter8),
        _ => (vc1_h_loop_filter16_scalar, vc1_h_loop_filter16),
    }
}

/// Valid strides for a vertical filter of `width` columns.
///
/// The C reference walks columns *sequentially* (`vc1_loop_filter`), so the
/// scalar oracle and the parallel SIMD agree only when no row overlaps
/// another: `stride >= width` for the 4-wide kernel and `stride >= 8` for
/// the 8/16-wide kernels (the two *sequential* 8-wide calls of the 16-wide
/// wrapper capture the cross-half dependencies, so v16 also only needs
/// `stride >= 8`).  FFmpeg's decoder always satisfies this (frame linesize
/// >= 16); smaller strides are outside the contract and are not tested.
fn v_strides(width: usize) -> Vec<usize> {
    let min = if width == 4 { 4 } else { 8 };
    [4usize, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64]
        .into_iter()
        .filter(move |&s| s >= min)
        .collect()
}

/// Valid strides for a horizontal filter: the 8-byte neighbourhood must not
/// overlap the previous row's write targets.  `stride >= 8` is the
/// conservative domain (the exact boundary is `stride >= 5`); FFmpeg's
/// decoder uses linesize >= 16.
fn h_strides() -> Vec<usize> {
    [8usize, 9, 15, 16, 17, 31, 32, 33, 64].to_vec()
}

/// Fill the 8-tap neighbourhood of every column of a vertical edge with the
/// same 8-byte pattern (rows -4..3).
fn fill_v_pattern(buf: &mut [u8], stride: usize, origin: usize, width: usize, pat: &[u8; 8]) {
    let o = origin as isize;
    let s = stride as isize;
    for j in 0..width {
        for (k, &p) in pat.iter().enumerate() {
            buf[(o + j as isize + (k as isize - 4) * s) as usize] = p;
        }
    }
}

/// Fill the 8-tap neighbourhood of every row of a horizontal edge with the
/// same 8-byte pattern (columns -4..3).
fn fill_h_pattern(buf: &mut [u8], stride: usize, origin: usize, height: usize, pat: &[u8; 8]) {
    let o = origin as isize;
    let s = stride as isize;
    for r in 0..height {
        for (k, &p) in pat.iter().enumerate() {
            buf[(o + r as isize * s + k as isize - 4) as usize] = p;
        }
    }
}

// ---------------------------------------------------------------- random

#[test]
fn oracle_vc1lf_random_v() {
    let mut state = 0x1234_5678u32;
    let pqs = [0i32, 1, 2, 3, 4, 5, 8, 16, 32, 64, 100, 127, 128, 200, 255];
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        for stride in v_strides(width) {
            for off in 0..16usize {
                let origin = 4 * stride + off;
                for &pq in &pqs {
                    for _ in 0..2 {
                        diff_v("v", width, stride, origin, pq, s, d, &mut state);
                    }
                }
            }
        }
    }
}

#[test]
fn oracle_vc1lf_random_h() {
    let mut state = 0x8765_4321u32;
    let pqs = [0i32, 1, 2, 3, 4, 5, 8, 16, 32, 64, 100, 127, 128, 200, 255];
    for &height in &[4usize, 8, 16] {
        let (s, d) = h_pair(height);
        for stride in h_strides() {
            for off in 0..16usize {
                let origin = 4 * stride + off;
                for &pq in &pqs {
                    for _ in 0..2 {
                        diff_h("h", height, stride, origin, pq, s, d, &mut state);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- edges

#[test]
fn oracle_vc1lf_edge_patterns() {
    let mut state = 0xBADC0DEu32;
    let pqs = [0i32, 1, 2, 3, 4, 5, 127, 255];
    // 8-byte neighbourhoods: flat, extremes, alternating, the hand-computed
    // update case, spikes, ramps.
    let patterns: [[u8; 8]; 10] = [
        [0; 8],
        [255; 8],
        [0, 255, 0, 255, 0, 255, 0, 255],
        [255, 0, 255, 0, 255, 0, 255, 0],
        [100, 100, 100, 100, 97, 100, 100, 100],
        [0, 0, 0, 0, 2, 0, 0, 0],
        [255, 255, 255, 255, 253, 255, 255, 255],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [8, 7, 6, 5, 4, 3, 2, 1],
        [128, 128, 128, 128, 128, 128, 128, 128],
    ];
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        for stride in v_strides(width) {
            for &pq in &pqs {
                for pat in &patterns {
                    let origin = 4 * stride + 3;
                    let (_, end) = v_region(stride, origin, width);
                    let buf_len = end + 16;
                    let mut a = vec![0u8; buf_len];
                    fill_u8(&mut a, &mut state);
                    fill_v_pattern(&mut a, stride, origin, width, pat);
                    let mut b = a.clone();
                    s(&mut a, stride, origin, pq);
                    d(&mut b, stride, origin, pq);
                    assert_eq!(a, b, "v-edge width={width} stride={stride} pq={pq} pat={pat:?}");
                }
            }
        }
    }
    for &height in &[4usize, 8, 16] {
        let (s, d) = h_pair(height);
        for stride in h_strides() {
            for &pq in &pqs {
                for pat in &patterns {
                    let origin = 4 * stride + 3;
                    let (_, end) = h_region(stride, origin, height);
                    let buf_len = end + 16;
                    let mut a = vec![0u8; buf_len];
                    fill_u8(&mut a, &mut state);
                    fill_h_pattern(&mut a, stride, origin, height, pat);
                    let mut b = a.clone();
                    s(&mut a, stride, origin, pq);
                    d(&mut b, stride, origin, pq);
                    assert_eq!(a, b, "h-edge height={height} stride={stride} pq={pq} pat={pat:?}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- pq sweep

#[test]
fn oracle_vc1lf_pq_sweep() {
    let mut state = 0xFEEDFACEu32;
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        for stride in v_strides(width) {
            for &off in &[0usize, 1, 7] {
                let origin = 4 * stride + off;
                for pq in 0..=255i32 {
                    diff_v("v-pq", width, stride, origin, pq, s, d, &mut state);
                }
            }
        }
    }
    for &height in &[4usize, 8, 16] {
        let (s, d) = h_pair(height);
        for stride in h_strides() {
            for &off in &[0usize, 1, 7] {
                let origin = 4 * stride + off;
                for pq in 0..=255i32 {
                    diff_h("h-pq", height, stride, origin, pq, s, d, &mut state);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- unaligned

#[test]
fn oracle_vc1lf_unaligned() {
    let mut state = 0xAAAA_5555u32;
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        for stride in v_strides(width) {
            for off in 0..32usize {
                let origin = 4 * stride + off;
                for &pq in &[0i32, 1, 3, 127, 255] {
                    diff_v("v-unalign", width, stride, origin, pq, s, d, &mut state);
                }
            }
        }
    }
    for &height in &[4usize, 8, 16] {
        let (s, d) = h_pair(height);
        for stride in h_strides() {
            for off in 0..32usize {
                let origin = 4 * stride + off;
                for &pq in &[0i32, 1, 3, 127, 255] {
                    diff_h("h-unalign", height, stride, origin, pq, s, d, &mut state);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- canary

#[test]
fn oracle_vc1lf_canary() {
    // Sentinel canaries: bytes outside the filtered region must be intact
    // after the dispatch (the scalar path is the oracle for the region).
    let mut state = 0xCAFED00Du32;
    for &width in &[4usize, 8, 16] {
        let (_, d) = v_pair(width);
        for stride in v_strides(width) {
            for &off in &[0usize, 2, 9] {
                let origin = 4 * stride + off;
                let (start, end) = v_region(stride, origin, width);
                let buf_len = end + 24;
                let mut b = vec![0xA5u8; buf_len];
                for v in &mut b[start..end] {
                    *v = (lcg_next(&mut state) >> 16) as u8;
                }
                d(&mut b, stride, origin, 127);
                for i in 0..start {
                    assert_eq!(b[i], 0xA5, "v-canary-before width={width} i={i}");
                }
                for i in end..buf_len {
                    assert_eq!(b[i], 0xA5, "v-canary-after width={width} i={i}");
                }
            }
        }
    }
    for &height in &[4usize, 8, 16] {
        let (_, d) = h_pair(height);
        for stride in h_strides() {
            for &off in &[0usize, 2, 9] {
                let origin = 4 * stride + off;
                let (start, end) = h_region(stride, origin, height);
                let buf_len = end + 24;
                let mut b = vec![0xA5u8; buf_len];
                for v in &mut b[start..end] {
                    *v = (lcg_next(&mut state) >> 16) as u8;
                }
                d(&mut b, stride, origin, 127);
                for i in 0..start {
                    assert_eq!(b[i], 0xA5, "h-canary-before height={height} i={i}");
                }
                for i in end..buf_len {
                    assert_eq!(b[i], 0xA5, "h-canary-after height={height} i={i}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- forced flags

struct FlagGuard(i32);
impl Drop for FlagGuard {
    fn drop(&mut self) {
        rustmpeg_util::cpu::av_set_cpu_flags_mask(self.0);
        rustmpeg_util::cpu::av_force_cpu_flags(-1);
    }
}

#[test]
fn oracle_vc1lf_forced_flags() {
    use rustmpeg_util::cpu::{
        av_force_cpu_flags, av_get_cpu_flags_mask, av_set_cpu_flags_mask, AV_CPU_FLAG_SSE2,
        AV_CPU_FLAG_SSE4, AV_CPU_FLAG_SSSE3,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 4] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3, "ssse3"),
        (
            AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3 | AV_CPU_FLAG_SSE4,
            "sse4",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let mut state = 0xF00D_u32 ^ (flags as u32);
        for &width in &[4usize, 8, 16] {
            let (s, d) = v_pair(width);
            for stride in v_strides(width) {
                for &off in &[0usize, 3, 7] {
                    let origin = 4 * stride + off;
                    for &pq in &[0i32, 1, 5, 127, 255] {
                        diff_v(name, width, stride, origin, pq, s, d, &mut state);
                    }
                }
            }
        }
        for &height in &[4usize, 8, 16] {
            let (s, d) = h_pair(height);
            for stride in h_strides() {
                for &off in &[0usize, 3, 7] {
                    let origin = 4 * stride + off;
                    for &pq in &[0i32, 1, 5, 127, 255] {
                        diff_h(name, height, stride, origin, pq, s, d, &mut state);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- known answer

#[test]
fn oracle_vc1lf_known_answer() {
    // Hand-computed from the C reference (see the module docs):
    //   rows -4..3 = [100,100,100,100,97,100,100,100], pq = 100
    //   a0 = (2*(100-100) - 5*(100-97) + 4) >> 3 = -11 >> 3 = -2
    //   a0 = 2 < 100, a1 = 0, a2 = 1 -> a1 < a0 fires
    //   clip = 3, clip = 1, a3 = 0, d = (5*2)>>3 = 1
    //   a0_sign ^ clip_sign = -1 -> p0 = 100-1 = 99, q0 = 97+1 = 98
    let pat = [100u8, 100, 100, 100, 97, 100, 100, 100];
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        // The per-column pattern fill needs disjoint columns, i.e.
        // `stride >= width` (unlike the random differential tests, which
        // fill one buffer and compare both sides on it).
        let strides: &[usize] = match width {
            4 => &[4, 8, 16],
            8 => &[8, 16],
            _ => &[16, 32],
        };
        for &stride in strides {
            let origin = 4 * stride;
            let (_, end) = v_region(stride, origin, width);
            let mut a = vec![0u8; end + 8];
            fill_v_pattern(&mut a, stride, origin, width, &pat);
            let mut b = a.clone();
            s(&mut a, stride, origin, 100);
            d(&mut b, stride, origin, 100);
            assert_eq!(a, b, "v-known width={width} stride={stride}");
            for j in 0..width {
                assert_eq!(a[origin + j - stride], 99, "v-known p0 width={width} j={j}");
                assert_eq!(a[origin + j], 98, "v-known q0 width={width} j={j}");
            }
        }
    }
    for &height in &[4usize, 8, 16] {
        let (s, d) = h_pair(height);
        for &stride in &[8usize, 16, 32] {
            let origin = 4 * stride;
            let (_, end) = h_region(stride, origin, height);
            let mut a = vec![0u8; end + 8];
            fill_h_pattern(&mut a, stride, origin, height, &pat);
            let mut b = a.clone();
            s(&mut a, stride, origin, 100);
            d(&mut b, stride, origin, 100);
            assert_eq!(a, b, "h-known height={height} stride={stride}");
            for r in 0..height {
                assert_eq!(a[origin + r * stride - 1], 99, "h-known p0 height={height} r={r}");
                assert_eq!(a[origin + r * stride], 98, "h-known q0 height={height} r={r}");
            }
        }
    }

    // Flat input: nothing fires (a0 = 0, and 0 < 0 is false for a1/a2).
    let flat = [100u8; 8];
    for &width in &[4usize, 8, 16] {
        let (s, d) = v_pair(width);
        let stride = 8usize;
        let origin = 4 * stride;
        let (_, end) = v_region(stride, origin, width);
        let mut a = vec![100u8; end + 8];
        fill_v_pattern(&mut a, stride, origin, width, &flat);
        let mut b = a.clone();
        s(&mut a, stride, origin, 1);
        d(&mut b, stride, origin, 1);
        assert_eq!(a, b, "v-flat width={width}");
        for v in &a {
            assert_eq!(*v, 100, "v-flat changed");
        }
    }
}

// ---------------------------------------------------------------- group gating

#[test]
fn oracle_vc1lf_group_gating() {
    // "Each set of 4 pixels is not filtered if the 3rd is not": with the
    // update pattern on lanes 0,1,3 but a flat lane 2, the whole group 0..3
    // must be skipped (and likewise group 4..7 via lane 6).
    let pat = [100u8, 100, 100, 100, 97, 100, 100, 100];
    let flat = [100u8; 8];
    let stride = 16usize;
    let origin = 4 * stride;
    let width = 8usize;
    let (_, end) = v_region(stride, origin, width);

    // Case A: lanes 0,1,3 = pattern, lane 2 = flat, lanes 4..7 = flat
    // -> both groups gated off -> no change anywhere.
    let mut a = vec![0u8; end + 8];
    {
        let o = origin as isize;
        let s = stride as isize;
        for j in 0..width {
            let p = if j == 2 || j >= 4 { &flat } else { &pat };
            for (k, &v) in p.iter().enumerate() {
                a[(o + j as isize + (k as isize - 4) * s) as usize] = v;
            }
        }
    }
    let mut b = a.clone();
    vc1_v_loop_filter8_scalar(&mut a, stride, origin, 100);
    vc1_v_loop_filter8(&mut b, stride, origin, 100);
    assert_eq!(a, b, "gating case A");
    for j in 0..width {
        assert_eq!(a[origin + j - stride], 100, "gating A p0 j={j}");
        let q0 = if j < 4 && j != 2 { 97 } else { 100 };
        assert_eq!(a[origin + j], q0, "gating A q0 j={j}");
    }

    // Case B: all lanes = pattern -> all change.
    let mut a = vec![0u8; end + 8];
    fill_v_pattern(&mut a, stride, origin, width, &pat);
    let mut b = a.clone();
    vc1_v_loop_filter8_scalar(&mut a, stride, origin, 100);
    vc1_v_loop_filter8(&mut b, stride, origin, 100);
    assert_eq!(a, b, "gating case B");
    for j in 0..width {
        assert_eq!(a[origin + j - stride], 99, "gating B p0 j={j}");
        assert_eq!(a[origin + j], 98, "gating B q0 j={j}");
    }

    // Case C: only lane 6 = pattern (group 4..7 enabled, group 0..3 flat).
    let mut a = vec![0u8; end + 8];
    {
        let o = origin as isize;
        let s = stride as isize;
        for j in 0..width {
            let p = if j == 6 { &pat } else { &flat };
            for (k, &v) in p.iter().enumerate() {
                a[(o + j as isize + (k as isize - 4) * s) as usize] = v;
            }
        }
    }
    let mut b = a.clone();
    vc1_v_loop_filter8_scalar(&mut a, stride, origin, 100);
    vc1_v_loop_filter8(&mut b, stride, origin, 100);
    assert_eq!(a, b, "gating case C");
    for j in 0..width {
        let (p0, q0) = if j == 6 { (99, 98) } else { (100, 100) };
        assert_eq!(a[origin + j - stride], p0, "gating C p0 j={j}");
        assert_eq!(a[origin + j], q0, "gating C q0 j={j}");
    }
}
