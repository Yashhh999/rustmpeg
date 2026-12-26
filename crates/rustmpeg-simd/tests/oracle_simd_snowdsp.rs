//! Exhaustive differential oracle for `rustmpeg_simd::snowdsp`
//! (`ff_snow_inner_add_yblock`, release/9.1 `libavcodec/x86/snowdsp.asm` +
//! `ff_snow_inner_add_yblock_c` from `libavcodec/snow.c`).
//!
//! The scalar C port (`snow_inner_add_yblock_scalar`) is the oracle; the
//! SIMD dispatch (AVX2 -> SSE2 -> scalar) must match it bit-for-bit.
//! Covers:
//!
//! - both SIMD widths (b_w = 8, 16) and the scalar-only widths (1..17, 31,
//!   33, 64),
//! - random data (LCG) and edge patterns (0/1/63/64/127/128/129/200/255
//!   weights and blocks, i16::MIN..i16::MAX lines),
//! - the full u8 weight domain incl. the signed/unsigned boundary 127/128
//!   (the upstream pmaddubsw asm is only exact for weights <= 127),
//! - every obmc_stride shape: 2*b_w (decoder domain), odd, < b_w
//!   (overlapping quadrants), 0, 1,
//! - src_stride 0 (overlapping rows) .. 33, src_x 0..31 (unaligned line
//!   reads),
//! - independent byte offsets 0..15 for every buffer (unaligned loads,
//!   lane-position),
//! - canary bytes outside the written region (sentinel + full-buffer),
//! - forced CPU-flag matrix (scalar / SSE2 / SSSE3 / AVX2),
//! - hand-computed known-answer vectors (rounding boundaries, both clips,
//!   add == 0 wrapping),
//! - b_h = 0 / b_w = 0 no-ops.

use rustmpeg_simd::snowdsp::{snow_inner_add_yblock, snow_inner_add_yblock_scalar};

fn lcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    *state
}

fn fill_u8(buf: &mut [u8], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 24) as u8;
    }
}

fn fill_i16(buf: &mut [i16], state: &mut u32) {
    for v in buf.iter_mut() {
        *v = (lcg_next(state) >> 16) as i16;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Case {
    b_w: usize,
    b_h: usize,
    obmc_stride: usize,
    src_stride: usize,
    src_x: usize,
    add: i32,
}

/// Contracted obmc size: `(b_h-1)*obmc_stride + obmc_stride*(obmc_stride>>1)
/// + (obmc_stride>>1) + b_w` (0 when empty).
fn obmc_len(c: &Case) -> usize {
    if c.b_h == 0 || c.b_w == 0 {
        0
    } else {
        let half = c.obmc_stride >> 1;
        (c.b_h - 1) * c.obmc_stride + c.obmc_stride * half + half + c.b_w
    }
}

/// Contracted block/dst8 size: `(b_h-1)*src_stride + b_w` (0 when empty).
fn plane_len(c: &Case) -> usize {
    if c.b_h == 0 || c.b_w == 0 {
        0
    } else {
        (c.b_h - 1) * c.src_stride + c.b_w
    }
}

fn line_len(c: &Case) -> usize {
    c.src_x + c.b_w
}

/// Differential check: scalar (oracle) vs dispatch on identical inputs.
///
/// Every buffer is oversized (`+16`) and the FULL buffers are compared
/// afterwards, so any write outside the contracted region (canary) fails.
/// The two calls get independent `lines` copies because the `add == 0`
/// path subtracts from them in place.  `offs` = independent byte offsets
/// [obmc, blocks, lines (i16 elements), dst8] for the unaligned tests.
fn diff(tag: &str, c: &Case, state: &mut u32, offs: [usize; 4]) {
    let olen = obmc_len(c);
    let plen = plane_len(c);
    let llen = line_len(c);
    let [oo, bo, lo, do_] = offs;

    let mut obmc_buf = vec![0u8; oo + olen + 16];
    fill_u8(&mut obmc_buf, state);
    let obmc = &obmc_buf[oo..oo + olen];

    let mut block_bufs: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0u8; bo + plen + 16]);
    for b in &mut block_bufs {
        fill_u8(b, state);
    }
    let blocks: [&[u8]; 4] = std::array::from_fn(|i| &block_bufs[i][bo..bo + plen]);

    let mut line_bufs: Vec<Vec<i16>> = (0..c.b_h)
        .map(|_| {
            let mut v = vec![0i16; lo + llen + 8];
            fill_i16(&mut v, state);
            v
        })
        .collect();
    let mut line_bufs_b = line_bufs.clone();
    let mut lines_a: Vec<&mut [i16]> = line_bufs
        .iter_mut()
        .map(|v| &mut v[lo..lo + llen])
        .collect();
    let mut lines_b: Vec<&mut [i16]> = line_bufs_b
        .iter_mut()
        .map(|v| &mut v[lo..lo + llen])
        .collect();

    let mut a = vec![0u8; do_ + plen + 16];
    fill_u8(&mut a, state);
    let mut b = a.clone();

    snow_inner_add_yblock_scalar(
        obmc,
        c.obmc_stride,
        blocks,
        c.b_w,
        c.b_h,
        c.src_x,
        c.src_stride,
        &mut lines_a,
        c.add,
        &mut a[do_..do_ + plen],
    );
    snow_inner_add_yblock(
        obmc,
        c.obmc_stride,
        blocks,
        c.b_w,
        c.b_h,
        c.src_x,
        c.src_stride,
        &mut lines_b,
        c.add,
        &mut b[do_..do_ + plen],
    );

    assert_eq!(a, b, "{tag} dst mismatch: {c:?}");
    assert_eq!(line_bufs, line_bufs_b, "{tag} lines mismatch: {c:?}");
}

// ---------------------------------------------------------------- random

#[test]
fn oracle_snow_random() {
    let mut state = 0x1234_5678u32;
    for &b_w in &[8usize, 16] {
        for &b_h in &[1usize, 2, 3, 7, 8, 15, 16, 17] {
            for &obmc_stride in &[
                2 * b_w,
                2 * b_w - 1,
                2 * b_w + 1,
                b_w,
                b_w + 1,
                4 * b_w,
                1,
                0,
            ] {
                for &src_stride in &[b_w, b_w + 1, 2 * b_w, 33] {
                    for &src_x in &[0usize, 1, 7, 15] {
                        for &add in &[0i32, 1] {
                            diff(
                                "random",
                                &Case {
                                    b_w,
                                    b_h,
                                    obmc_stride,
                                    src_stride,
                                    src_x,
                                    add,
                                },
                                &mut state,
                                [0; 4],
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- unaligned / lane position

#[test]
fn oracle_snow_unaligned() {
    let mut state = 0xAAA5_5555u32;
    for &b_w in &[8usize, 16] {
        for &b_h in &[1usize, 3, 8] {
            for &obmc_stride in &[2 * b_w, 2 * b_w + 3] {
                for &src_stride in &[b_w + 1, 33] {
                    for &src_x in &[0usize, 3, 9] {
                        for &add in &[0i32, 1] {
                            for oo in 0..16usize {
                                for &bo in &[0usize, 1, 13] {
                                    for &lo in &[0usize, 3] {
                                        for &do_ in &[0usize, 1, 15] {
                                            diff(
                                                "unalign",
                                                &Case {
                                                    b_w,
                                                    b_h,
                                                    obmc_stride,
                                                    src_stride,
                                                    src_x,
                                                    add,
                                                },
                                                &mut state,
                                                [oo, bo, lo, do_],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- canary

#[test]
fn oracle_snow_canary() {
    // Sentinel canaries: bytes outside the written region must be intact
    // after the dispatch (the scalar path is the oracle for the region).
    let mut state = 0xCAFE_D00Du32;
    for &b_w in &[8usize, 16] {
        for &b_h in &[1usize, 2, 5, 16] {
            for &obmc_stride in &[2 * b_w, 2 * b_w + 1] {
                for &src_stride in &[b_w, b_w + 3] {
                    for &src_x in &[0usize, 5] {
                        for &add in &[0i32, 1] {
                            let c = Case {
                                b_w,
                                b_h,
                                obmc_stride,
                                src_stride,
                                src_x,
                                add,
                            };
                            let olen = obmc_len(&c);
                            let plen = plane_len(&c);
                            let llen = line_len(&c);
                            let mut obmc_buf = vec![0u8; olen + 8];
                            fill_u8(&mut obmc_buf, &mut state);
                            let obmc = &obmc_buf[..olen];
                            let block_bufs: [Vec<u8>; 4] = std::array::from_fn(|_| {
                                let mut v = vec![0u8; plen + 8];
                                fill_u8(&mut v, &mut state);
                                v
                            });
                            let blocks: [&[u8]; 4] =
                                std::array::from_fn(|i| &block_bufs[i][..plen]);
                            let mut line_bufs: Vec<Vec<i16>> = (0..b_h)
                                .map(|_| {
                                    let mut v = vec![0i16; llen + 4];
                                    fill_i16(&mut v, &mut state);
                                    v
                                })
                                .collect();
                            let mut line_bufs_b = line_bufs.clone();
                            let mut lines_a: Vec<&mut [i16]> =
                                line_bufs.iter_mut().map(|v| &mut v[..llen]).collect();
                            let mut lines_b: Vec<&mut [i16]> =
                                line_bufs_b.iter_mut().map(|v| &mut v[..llen]).collect();
                            // dst8: 0xA5 sentinel, 8 bytes before and after.
                            let mut a = vec![0xA5u8; plen + 16];
                            let mut b = a.clone();
                            snow_inner_add_yblock_scalar(
                                obmc,
                                obmc_stride,
                                blocks,
                                b_w,
                                b_h,
                                src_x,
                                src_stride,
                                &mut lines_a,
                                add,
                                &mut a[8..8 + plen],
                            );
                            snow_inner_add_yblock(
                                obmc,
                                obmc_stride,
                                blocks,
                                b_w,
                                b_h,
                                src_x,
                                src_stride,
                                &mut lines_b,
                                add,
                                &mut b[8..8 + plen],
                            );
                            assert_eq!(a, b, "canary dst {c:?}");
                            assert_eq!(line_bufs, line_bufs_b, "canary lines {c:?}");
                            for i in 0..8 {
                                assert_eq!(b[i], 0xA5, "canary-before {c:?} i={i}");
                                assert_eq!(b[8 + plen + i], 0xA5, "canary-after {c:?} i={i}");
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- edge patterns

/// Uniform-fill differential (edge patterns).
#[allow(clippy::too_many_arguments)]
fn diff_uniform(tag: &str, c: &Case, fill: u8, line_fill: i16) {
    let olen = obmc_len(c);
    let plen = plane_len(c);
    let llen = line_len(c);
    let obmc = vec![fill; olen];
    let b0 = vec![fill; plen];
    let b1 = vec![fill; plen];
    let b2 = vec![fill; plen];
    let b3 = vec![fill; plen];
    let blocks: [&[u8]; 4] = [&b0, &b1, &b2, &b3];
    let mut la_v: Vec<Vec<i16>> = (0..c.b_h).map(|_| vec![line_fill; llen]).collect();
    let mut lb_v = la_v.clone();
    let mut la: Vec<&mut [i16]> = la_v.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut lb: Vec<&mut [i16]> = lb_v.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut a = vec![0u8; plen];
    let mut b = vec![0u8; plen];
    snow_inner_add_yblock_scalar(
        &obmc,
        c.obmc_stride,
        blocks,
        c.b_w,
        c.b_h,
        c.src_x,
        c.src_stride,
        &mut la,
        c.add,
        &mut a,
    );
    snow_inner_add_yblock(
        &obmc,
        c.obmc_stride,
        blocks,
        c.b_w,
        c.b_h,
        c.src_x,
        c.src_stride,
        &mut lb,
        c.add,
        &mut b,
    );
    assert_eq!(a, b, "{tag} {c:?} fill={fill} line={line_fill}");
    assert_eq!(la_v, lb_v, "{tag} lines {c:?} fill={fill} line={line_fill}");
}

#[test]
fn oracle_snow_edge_patterns() {
    // Weight/block fills spanning the u8 domain (incl. the pmaddubsw
    // signed-weight boundary 127/128) and line fills spanning i16.
    let fills = [0u8, 1, 63, 64, 127, 128, 129, 200, 255];
    let line_fills = [
        i16::MIN,
        -32767i16,
        -256,
        -1,
        0,
        1,
        255,
        256,
        4096,
        i16::MAX,
    ];
    for &b_w in &[8usize, 16] {
        for &b_h in &[1usize, 2, 5] {
            for &obmc_stride in &[2 * b_w, 2 * b_w + 1, 1] {
                for &src_stride in &[b_w, b_w + 2, 33] {
                    for &src_x in &[0usize, 7] {
                        for &add in &[0i32, 1] {
                            for &fill in &fills {
                                for &line_fill in &line_fills {
                                    diff_uniform(
                                        "edge",
                                        &Case {
                                            b_w,
                                            b_h,
                                            obmc_stride,
                                            src_stride,
                                            src_x,
                                            add,
                                        },
                                        fill,
                                        line_fill,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- exhaustive small

/// Single-row case: b_h = 1, b_w = 8, obmc_stride = 16 (o1 @0, o2 @8,
/// o3 @128, o4 @136), src_stride = 8, src_x = 0.  `o = [o1, o2, o3, o4]`,
/// `b = [b3, b2, b1, b0]`.  Returns (dst8, line) after the runs.
#[allow(clippy::too_many_arguments)]
fn check_row(tag: &str, o: [u8; 4], b: [u8; 4], line: i16, add: i32) -> (Vec<u8>, Vec<i16>) {
    let mut obmc = vec![0u8; 144];
    obmc[0..8].fill(o[0]);
    obmc[8..16].fill(o[1]);
    obmc[128..136].fill(o[2]);
    obmc[136..144].fill(o[3]);
    let b3 = vec![b[0]; 8];
    let b2 = vec![b[1]; 8];
    let b1 = vec![b[2]; 8];
    let b0 = vec![b[3]; 8];
    let blocks: [&[u8]; 4] = [&b0, &b1, &b2, &b3];
    let mut la_v = vec![vec![line; 8]];
    let mut lb_v = vec![vec![line; 8]];
    let mut la = vec![la_v[0].as_mut_slice()];
    let mut lb = vec![lb_v[0].as_mut_slice()];
    let mut da = vec![0u8; 8];
    let mut db = vec![0u8; 8];
    snow_inner_add_yblock_scalar(&obmc, 16, blocks, 8, 1, 0, 8, &mut la, add, &mut da);
    snow_inner_add_yblock(&obmc, 16, blocks, 8, 1, 0, 8, &mut lb, add, &mut db);
    assert_eq!(da, db, "{tag} o={o:?} b={b:?} line={line} add={add}");
    assert_eq!(
        la_v, lb_v,
        "{tag} lines o={o:?} b={b:?} line={line} add={add}"
    );
    (da, la_v[0].clone())
}

#[test]
fn oracle_snow_exhaustive_weights() {
    // Sweep one weight over the whole u8 domain (the pmaddubsw
    // signed/unsigned boundary at 127/128 included) against all 16 block
    // polarities and five line values.
    let mut count = 0u32;
    for w1 in 0..=255u8 {
        for bits in 0..16u32 {
            for &line in &[i16::MIN, -1i16, 0, 1, i16::MAX] {
                let b = [
                    if bits & 1 != 0 { 255 } else { 0 },
                    if bits & 2 != 0 { 255 } else { 0 },
                    if bits & 4 != 0 { 255 } else { 0 },
                    if bits & 8 != 0 { 255 } else { 0 },
                ];
                check_row("w-sweep", [w1, 64, 64, 64], b, line, 1);
                count += 1;
            }
        }
    }
    assert_eq!(count, 256 * 16 * 5);
}

#[test]
fn oracle_snow_exhaustive_quadrants() {
    // All 5^4 quadrant-weight combinations from {0, 64, 127, 128, 255}
    // against all 16 block polarities and three line values.
    let vals = [0u8, 64, 127, 128, 255];
    let mut count = 0u32;
    for &o1 in &vals {
        for &o2 in &vals {
            for &o3 in &vals {
                for &o4 in &vals {
                    for bits in 0..16u32 {
                        for &line in &[-1i16, 0, i16::MAX] {
                            let b = [
                                if bits & 1 != 0 { 255 } else { 0 },
                                if bits & 2 != 0 { 255 } else { 0 },
                                if bits & 4 != 0 { 255 } else { 0 },
                                if bits & 8 != 0 { 255 } else { 0 },
                            ];
                            check_row("quad", [o1, o2, o3, o4], b, line, 1);
                            count += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(count, 5 * 5 * 5 * 5 * 16 * 3);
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
fn oracle_snow_forced_flags() {
    use rustmpeg_util::cpu::{
        AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSSE3, av_force_cpu_flags,
        av_get_cpu_flags_mask, av_set_cpu_flags_mask,
    };
    // Serial: this test mutates the global CPU-flag force/mask.  Other tests
    // in this binary only *read* the flags (via dispatch), so a concurrent
    // forced level can only route them through a different (still correct)
    // path.
    let _guard = FlagGuard(av_get_cpu_flags_mask());
    let levels: [(i32, &str); 5] = [
        (0, "scalar"),
        (AV_CPU_FLAG_SSE2, "sse2"),
        (AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3, "ssse3"),
        (AV_CPU_FLAG_AVX2, "avx2"),
        (
            AV_CPU_FLAG_AVX2 | AV_CPU_FLAG_SSE2 | AV_CPU_FLAG_SSSE3,
            "avx2+sse2+ssse3",
        ),
    ];
    for &(flags, name) in &levels {
        av_set_cpu_flags_mask(flags);
        av_force_cpu_flags(flags);
        let mut state = 0xF00D_u32 ^ (flags as u32);
        for &b_w in &[8usize, 16] {
            for &b_h in &[1usize, 3, 16] {
                for &obmc_stride in &[2 * b_w, 2 * b_w + 1] {
                    for &src_stride in &[b_w, 33] {
                        for &src_x in &[0usize, 7] {
                            // add = 1: the SIMD paths only implement the add
                            // path (the asm has no add == 0 branch).
                            diff(
                                name,
                                &Case {
                                    b_w,
                                    b_h,
                                    obmc_stride,
                                    src_stride,
                                    src_x,
                                    add: 1,
                                },
                                &mut state,
                                [0; 4],
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- scalar widths

#[test]
fn oracle_snow_scalar_widths() {
    // b_w outside {8, 16}: dispatch must equal the scalar C path (the asm
    // tail-calls the C function for these too).
    let mut state = 0x5C1A_B10Cu32;
    for &b_w in &[
        1usize, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 17, 24, 31, 32, 33, 64,
    ] {
        for &b_h in &[1usize, 2, 4] {
            for &obmc_stride in &[2 * b_w, 2 * b_w + 1, 1] {
                for &src_stride in &[b_w, 33] {
                    for &src_x in &[0usize, 3] {
                        for &add in &[0i32, 1] {
                            diff(
                                "width",
                                &Case {
                                    b_w,
                                    b_h,
                                    obmc_stride,
                                    src_stride,
                                    src_x,
                                    add,
                                },
                                &mut state,
                                [0; 4],
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- zero sizes

#[test]
fn oracle_snow_zero_sizes() {
    // b_h = 0 or b_w = 0: no reads, no writes (C loops are empty).  diff()
    // full-buffer compare proves nothing changed.
    let mut state = 0x0DDC0DEu32;
    for &b_w in &[0usize, 8, 16] {
        for &b_h in &[0usize, 1, 4] {
            for &obmc_stride in &[0usize, 16, 32] {
                for &src_stride in &[0usize, 8, 33] {
                    for &src_x in &[0usize, 5] {
                        for &add in &[0i32, 1] {
                            diff(
                                "zero",
                                &Case {
                                    b_w,
                                    b_h,
                                    obmc_stride,
                                    src_stride,
                                    src_x,
                                    add,
                                },
                                &mut state,
                                [0; 4],
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- known answer

#[test]
fn oracle_snow_known_answer() {
    // Hand-computed from the C reference (FRAC_BITS = 4, LOG2_OBMC_MAX = 6):
    //   v = o1*b3 + o2*b2 + o3*b1 + o4*b0; v >>= 2;
    //   add: (v + line + 8) >> 4, clip to [0, 255];  add == 0: line -= v.
    //
    // weights 16, blocks 100/200/50/25: v = 16*375 = 6000 >> 2 = 1500,
    // (1500 + 0 + 8) >> 4 = 94.
    let (dst, _) = check_row("ka1", [16, 16, 16, 16], [100, 200, 50, 25], 0, 1);
    assert_eq!(dst, vec![94u8; 8], "ka1");
    // Rounding boundaries: v = 64 -> v>>2 = 16; 16-8+8 = 16 -> 1,
    // 16-9+8 = 15 -> 0, 16+7+8 = 31 -> 1, 16+8+8 = 32 -> 2.
    for (line, want) in [(-8i16, 1u8), (-9, 0), (7, 1), (8, 2)] {
        let (dst, _) = check_row("ka-round", [64, 0, 0, 0], [1, 0, 0, 0], line, 1);
        assert_eq!(dst, vec![want; 8], "ka-round line={line}");
    }
    // Negative clip: v = 0, line = -100 -> (-92) >> 4 = -6 -> 0.
    let (dst, _) = check_row("ka-neg", [0, 0, 0, 0], [0, 0, 0, 0], -100, 1);
    assert_eq!(dst, vec![0u8; 8], "ka-neg");
    // Positive clip: v = 260100 >> 2 = 65025, line = i16::MAX
    // -> 97800 >> 4 = 6112 -> 255.
    let (dst, _) = check_row(
        "ka-pos",
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        i16::MAX,
        1,
    );
    assert_eq!(dst, vec![255u8; 8], "ka-pos");
    // Signed-weight boundary (the pmaddubsw trap): 128 must act as +128:
    // 128*255 = 32640 >> 2 = 8160 -> 510 -> 255.
    let (dst, _) = check_row("ka-w128", [128, 0, 0, 0], [255, 0, 0, 0], 0, 1);
    assert_eq!(dst, vec![255u8; 8], "ka-w128");
    let (dst, _) = check_row("ka-w127", [127, 0, 0, 0], [255, 0, 0, 0], 0, 1);
    assert_eq!(dst, vec![255u8; 8], "ka-w127");
    // Max sum without clipping: 4*64*255 = 65280 >> 2 = 16320,
    // 16320 - 16000 + 8 = 328 >> 4 = 20.
    let (dst, _) = check_row("ka-max", [64, 64, 64, 64], [255, 255, 255, 255], -16000, 1);
    assert_eq!(dst, vec![20u8; 8], "ka-max");
    // add == 0: line -= v >> 2 (wrapping i16), dst8 untouched.
    let (dst, line) = check_row("ka-sub", [64, 0, 0, 0], [1, 0, 0, 0], 100, 0);
    assert_eq!(dst, vec![0u8; 8], "ka-sub dst8 untouched");
    assert_eq!(line, vec![84i16; 8], "ka-sub");
    // Wrapping: 0 - 65025 mod 65536 = 511; i16::MIN - 65025 = -32257.
    let (dst, line) = check_row("ka-wrap", [255, 255, 255, 255], [255, 255, 255, 255], 0, 0);
    assert_eq!(dst, vec![0u8; 8], "ka-wrap dst8 untouched");
    assert_eq!(line, vec![511i16; 8], "ka-wrap");
    let (dst, line) = check_row(
        "ka-wrap2",
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        i16::MIN,
        0,
    );
    assert_eq!(dst, vec![0u8; 8], "ka-wrap2 dst8 untouched");
    assert_eq!(line, vec![-32257i16; 8], "ka-wrap2");
}
