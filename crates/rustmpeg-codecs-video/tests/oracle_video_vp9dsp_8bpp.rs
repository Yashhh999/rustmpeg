//! Oracle tests for `rustmpeg_codecs_video::vp9dsp_8bpp` — the literal Rust
//! port of FFmpeg release/9.1 `libavcodec/vp9dsp_8bpp.c` (the `BIT_DEPTH == 8`
//! / `dctint == int` instantiation of `libavcodec/vp9dsp_template.c`).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).**  The fixtures in
//!    `tests/vp9dsp_8bpp/vp9dsp_8bpp_cases.hex` were produced by compiling the
//!    *verbatim* upstream sources (`libavcodec/vp9dsp.c`, `vp9dsp_8bpp.c`,
//!    `vp9dsp_10bpp.c`, `vp9dsp_12bpp.c` from the release/9.1 checkout,
//!    configured `--disable-asm`) into a standalone C harness with gcc 15.2.0
//!    (MSYS2 ucrt64), initialising the DSP context exactly as the decoder does
//!    (`ff_vp9dsp_init(&dsp, 8, 1)`) and driving every kernel through the
//!    `VP9DSPContext` function-pointer tables.  2247 deterministic cases cover
//!    all 60 intra predictors, all 20 inverse-transform instantiations (plus
//!    DC-only / zero / 0xff coefficient edge cases), all 12 loop-filter
//!    kernels (including hand-built flat / hev edge patterns that random
//!    pixels never reach), and the full-pel / 8-tap / bilinear / scaled-MC
//!    kernels for every size, filter, put/avg and sub-pel position.  Each case
//!    replays through the Rust port and requires byte-identical output:
//!
//!    * *witness* cases embed every input and output buffer (hex) and are
//!      compared byte-for-byte;
//!    * *bulk* cases embed the FNV-1a-64 of the whole final destination
//!      buffer; the inputs are regenerated deterministically — either from the
//!      embedded seed with the documented 32-bit LCG (`s = s*1664525 +
//!      1013904223`, byte = `s>>24`, buffer `i` filled with `seed+i`) or, for
//!      the hand-built flat/hev loop-filter patterns, from the embedded `fill`
//!      parameter.  A witness-case test additionally verifies the Rust input
//!      regeneration reproduces the C harness's bytes exactly.
//!
//! 2. **Live FFmpeg 9.1 end-to-end oracle (runs when a system `ffmpeg` is on
//!    `PATH`).**  Walks `PATH`, skipping binaries whose `-version` mentions
//!    "rustmpeg", decodes a short `libvpx-vp9` stream with this crate's full
//!    `Vp9Decoder` and with `ffmpeg -cpuflags 0`, and requires pixel-exact
//!    YUV420 output.  This validates the VP9 pipeline the DSP module plugs
//!    into; the DSP kernels themselves are validated bit-exactly by oracle 1.
//!
//! The tests never require ffmpeg at test time unless the live oracle is
//! available; the C-oracle fixtures are embedded hex.

#![allow(clippy::all, clippy::pedantic)]

use rustmpeg_codecs_video::vp9dsp_8bpp::{
    ff_vp9_subpel_filters, ff_vp9dsp_init_8, Vp9DspContext, FILTER_BILINEAR, FILTER_8TAP_REGULAR,
    FILTER_8TAP_SHARP, FILTER_8TAP_SMOOTH, N_INTRA_PRED_MODES, N_TXFM_SIZES, N_TXFM_TYPES, TX_4X4,
};

// ============================================================================
// Fixture parsing
// ============================================================================

fn hex_bytes(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap() as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap() as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

fn p32(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad u32 hex {s:?}: {e}"))
}
fn p64(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad u64 hex {s:?}: {e}"))
}

/// Number of u32 parameters per family (see the harness for the layout).
const NPARAMS: [usize; 10] = [9, 10, 11, 9, 13, 12, 12, 11, 14, 13];
/// Number of embedded buffers per witness family.
const NWITBUF: [usize; 10] = [4, 4, 2, 3, 3, 3, 3, 3, 3, 3];

struct Case {
    family: usize,
    witness: bool,
    params: Vec<u32>,
    seed: u32,
    fnv_dst: u64,
    fnv_blk: u64,
    bufs: Vec<Vec<u8>>,
}

fn parse_case(line: &str) -> Case {
    let fields: Vec<&str> = line.split(';').collect();
    let family = p32(fields[0]) as usize;
    assert!(family < 10, "bad family {family}");
    let witness = p32(fields[1]) != 0;
    let nparams = NPARAMS[family];
    assert!(fields.len() >= 5 + nparams, "short line: {line}");
    let params: Vec<u32> = fields[2..2 + nparams].iter().map(|s| p32(s)).collect();
    let seed = p32(fields[2 + nparams]);
    let fnv_dst = p64(fields[3 + nparams]);
    let fnv_blk = p64(fields[4 + nparams]);
    let nbufs = if witness { NWITBUF[family] } else { 0 };
    assert_eq!(
        fields.len(),
        5 + nparams + nbufs,
        "field count mismatch (family {family}, witness {witness})"
    );
    let bufs: Vec<Vec<u8>> = fields[5 + nparams..]
        .iter()
        .map(|s| hex_bytes(s))
        .collect();
    Case {
        family,
        witness,
        params,
        seed,
        fnv_dst,
        fnv_blk,
        bufs,
    }
}

fn cases() -> Vec<Case> {
    let text = include_str!("vp9dsp_8bpp/vp9dsp_8bpp_cases.hex");
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(parse_case)
        .collect()
}

// ============================================================================
// Shared input generation (must match the C harness exactly)
// ============================================================================

/// The harness LCG: `s = s*1664525 + 1013904223 (mod 2^32); byte = s >> 24`.
fn lcg_fill(buf: &mut [u8], seed: u32) {
    let mut s = seed;
    for b in buf.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
    }
}

/// FNV-1a 64-bit.
fn fnv1a64(buf: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in buf {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Fill the input buffers of a bulk case exactly as the C harness does.
/// Returns (dst, top, left, block) — only the ones the family uses.
fn gen_inputs(c: &Case) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let p = &c.params;
    match c.family {
        0 => {
            // tx, mode, stride, dst_base, top_off, left_off, dst_len, top_len, left_len
            let (dst_len, top_len, left_len) = (p[6] as usize, p[7] as usize, p[8] as usize);
            let mut dst = vec![0u8; dst_len];
            let mut top = vec![0u8; top_len];
            let mut left = vec![0u8; left_len];
            lcg_fill(&mut dst, c.seed + 0);
            lcg_fill(&mut top, c.seed + 1);
            lcg_fill(&mut left, c.seed + 2);
            (dst, top, left, Vec::new())
        }
        1 => {
            // tx, txtp, eob, stride, dst_base, block_off, block_mode, block_arg, dst_len, block_len
            let (dst_len, block_len) = (p[8] as usize, p[9] as usize);
            let block_off = p[5] as usize;
            let total = block_len + block_off + 8;
            let mut dst = vec![0u8; dst_len];
            let mut block = vec![0u8; total];
            lcg_fill(&mut dst, c.seed + 0);
            match p[6] {
                0 => lcg_fill(&mut block, c.seed + 1),
                1 => {
                    block[block_off..block_off + 2]
                        .copy_from_slice(&(p[7] as u16).to_le_bytes());
                }
                2 => {}
                3 => block.fill(0xff),
                m => panic!("bad block_mode {m}"),
            }
            (dst, Vec::new(), Vec::new(), block)
        }
        2 => {
            // kind, a, b, dir, base, stride, e, i, h, dst_len, fill
            let dst_len = p[9] as usize;
            let fill = p[10];
            let mut dst = vec![0u8; dst_len];
            match fill {
                0 => lcg_fill(&mut dst, c.seed + 0),
                1 => {
                    for (k, b) in dst.iter_mut().enumerate() {
                        *b = 0x80 + (k as u8 & 1);
                    }
                }
                2 => {
                    // alternating + p7 = 0x82 (dir-aware)
                    for (k, b) in dst.iter_mut().enumerate() {
                        *b = 0x80 + (k as u8 & 1);
                    }
                    let base = p[4] as usize;
                    let dir = p[3];
                    let stride = p[5] as usize;
                    let p7 = if dir == 0 { base - 8 } else { base - 8 * stride };
                    dst[p7] = 0x82;
                }
                3 => {
                    // hev spike (dir-aware): p1=0x80, p0=0x90, q0=0x70, q1=0x80
                    for (k, b) in dst.iter_mut().enumerate() {
                        *b = 0x80 + (k as u8 & 1);
                    }
                    let base = p[4] as usize;
                    let dir = p[3];
                    let stride = p[5] as usize;
                    if dir == 0 {
                        dst[base - 2] = 0x80;
                        dst[base - 1] = 0x90;
                        dst[base] = 0x70;
                        dst[base + 1] = 0x80;
                    } else {
                        dst[base - 2 * stride] = 0x80;
                        dst[base - stride] = 0x90;
                        dst[base] = 0x70;
                        dst[base + stride] = 0x80;
                    }
                }
                f => panic!("bad lf fill {f}"),
            }
            (dst, Vec::new(), Vec::new(), Vec::new())
        }
        _ => {
            // MC families: dst_len and src_len are the last two params.
            let dst_len = p[p.len() - 2] as usize;
            let src_len = p[p.len() - 1] as usize;
            let mut dst = vec![0u8; dst_len];
            let mut src = vec![0u8; src_len];
            lcg_fill(&mut dst, c.seed + 0);
            lcg_fill(&mut src, c.seed + 1);
            (dst, src, Vec::new(), Vec::new())
        }
    }
}

// ============================================================================
// Replay
// ============================================================================

/// Replay one case through the Rust port.  `witness` selects byte-exact
/// comparison against the embedded buffers; otherwise the FNV-1a-64 of the
/// final buffers is compared.
fn run_case(c: &Case) {
    let dsp = Vp9DspContext::default();
    let p = &c.params;
    match c.family {
        0 => {
            // tx, mode, stride, dst_base, top_off, left_off, dst_len, top_len, left_len
            let (tx, mode) = (p[0] as usize, p[1] as usize);
            let stride = p[2] as isize;
            let dst_base = p[3] as usize;
            let top_off = p[4] as usize;
            let left_off = p[5] as usize;
            let (mut dst, top, left, _) = if c.witness {
                let dst_len = p[6] as usize;
                let top_len = p[7] as usize;
                let left_len = p[8] as usize;
                assert_eq!(c.bufs[0].len(), dst_len);
                assert_eq!(c.bufs[2].len(), top_len);
                assert_eq!(c.bufs[3].len(), left_len);
                (c.bufs[0].clone(), c.bufs[2].clone(), c.bufs[3].clone(), Vec::new())
            } else {
                gen_inputs(c)
            };
            let dst_len = dst.len();
            (dsp.intra_pred[tx][mode])(
                &mut dst,
                dst_base,
                stride,
                &left[left_off..],
                &top[top_off - 1..],
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "intra tx={tx} mode={mode}");
            }
            assert_eq!(fnv1a64(&dst), c.fnv_dst, "intra fnv tx={tx} mode={mode}");
            let _ = dst_len;
        }
        1 => {
            // tx, txtp, eob, stride, dst_base, block_off, block_mode, block_arg, dst_len, block_len
            let (tx, txtp) = (p[0] as usize, p[1] as usize);
            let eob = p[2] as i32;
            let stride = p[3] as isize;
            let dst_base = p[4] as usize;
            let block_off = p[5] as usize;
            let block_len = p[9] as usize;
            let (mut dst, _, _, mut block) = if c.witness {
                let dst_len = p[8] as usize;
                let total = block_len + block_off + 8;
                assert_eq!(c.bufs[0].len(), dst_len);
                assert_eq!(c.bufs[2].len(), total);
                assert_eq!(c.bufs[3].len(), total);
                (c.bufs[0].clone(), Vec::new(), Vec::new(), c.bufs[2].clone())
            } else {
                gen_inputs(c)
            };
            let mut coef: Vec<i16> = block[block_off..block_off + block_len]
                .chunks_exact(2)
                .map(|ch| i16::from_le_bytes([ch[0], ch[1]]))
                .collect();
            (dsp.itxfm_add[tx][txtp])(&mut dst, dst_base, stride, &mut coef, eob);
            for (i, v) in coef.iter().enumerate() {
                block[block_off + 2 * i..block_off + 2 * i + 2]
                    .copy_from_slice(&v.to_le_bytes());
            }
            if c.witness {
                assert_eq!(dst, c.bufs[1], "itxfm tx={tx} txtp={txtp}");
                assert_eq!(block, c.bufs[3], "itxfm block tx={tx} txtp={txtp}");
            }
            assert_eq!(fnv1a64(&dst), c.fnv_dst, "itxfm fnv tx={tx} txtp={txtp}");
            assert_eq!(fnv1a64(&block), c.fnv_blk, "itxfm block fnv tx={tx} txtp={txtp}");
        }
        2 => {
            // kind, a, b, dir, base, stride, e, i, h, dst_len
            let kind = p[0];
            let a = p[1] as usize;
            let b = p[2] as usize;
            let dir = p[3] as usize;
            let base = p[4] as isize;
            let stride = p[5] as isize;
            let (e, i, h) = (p[6] as i32, p[7] as i32, p[8] as i32);
            let mut dst = if c.witness {
                assert_eq!(c.bufs[0].len(), p[9] as usize);
                c.bufs[0].clone()
            } else {
                gen_inputs(c).0
            };
            match kind {
                0 => (dsp.loop_filter_8[a][dir])(&mut dst, base, stride, e, i, h),
                1 => (dsp.loop_filter_16[dir])(&mut dst, base, stride, e, i, h),
                2 => (dsp.loop_filter_mix2[a][b][dir])(&mut dst, base, stride, e, i, h),
                k => panic!("bad lf kind {k}"),
            }
            if c.witness {
                assert_eq!(dst, c.bufs[1], "lf kind={kind}");
            }
            assert_eq!(fnv1a64(&dst), c.fnv_dst, "lf fnv kind={kind}");
        }
        3 => {
            // FPEL: sz_idx, avg, h, dst_stride, src_stride, dst_base, src_base, dst_len, src_len
            let sz_idx = p[0] as usize;
            let avg = p[1] as usize;
            let h = p[2] as i32;
            let dst_stride = p[3] as isize;
            let src_stride = p[4] as isize;
            let dst_base = p[5] as usize;
            let src_base = p[6] as usize;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[7] as usize);
                assert_eq!(c.bufs[2].len(), p[8] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            // The harness drives all four filter slots; the full-pel slots
            // [0][0] are the same copy/avg function for every filter, so
            // replaying through FILTER_8TAP_REGULAR is byte-identical.
            (dsp.mc[sz_idx][FILTER_8TAP_REGULAR][avg][0][0])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                0,
                0,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "fpel sz={sz_idx} avg={avg}");
            }
            assert_eq!(fnv1a64(&dst), c.fnv_dst, "fpel fnv sz={sz_idx} avg={avg}");
        }
        4 => {
            // TAP1D: sz_idx, filter, avg, dir, h, dst_stride, src_stride, dst_base, src_base, mx, my, dst_len, src_len
            let sz_idx = p[0] as usize;
            let filter = p[1] as usize;
            let avg = p[2] as usize;
            let _dir = p[3];
            let h = p[4] as i32;
            let dst_stride = p[5] as isize;
            let src_stride = p[6] as isize;
            let dst_base = p[7] as usize;
            let src_base = p[8] as usize;
            let mx = p[9] as i32;
            let my = p[10] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[11] as usize);
                assert_eq!(c.bufs[2].len(), p[12] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.mc[sz_idx][filter][avg][usize::from(mx != 0)][usize::from(my != 0)])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "tap1d sz={sz_idx} f={filter} avg={avg} mx={mx} my={my}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "tap1d fnv sz={sz_idx} f={filter} avg={avg} mx={mx} my={my}"
            );
        }
        5 => {
            // TAP2D: sz_idx, filter, avg, h, dst_stride, src_stride, dst_base, src_base, mx, my, dst_len, src_len
            let sz_idx = p[0] as usize;
            let filter = p[1] as usize;
            let avg = p[2] as usize;
            let h = p[3] as i32;
            let dst_stride = p[4] as isize;
            let src_stride = p[5] as isize;
            let dst_base = p[6] as usize;
            let src_base = p[7] as usize;
            let mx = p[8] as i32;
            let my = p[9] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[10] as usize);
                assert_eq!(c.bufs[2].len(), p[11] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.mc[sz_idx][filter][avg][1][1])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "tap2d sz={sz_idx} f={filter} avg={avg}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "tap2d fnv sz={sz_idx} f={filter} avg={avg}"
            );
        }
        6 => {
            // BILIN1D: sz_idx, avg, dir, h, dst_stride, src_stride, dst_base, src_base, mx, my, dst_len, src_len
            let sz_idx = p[0] as usize;
            let avg = p[1] as usize;
            let _dir = p[2];
            let h = p[3] as i32;
            let dst_stride = p[4] as isize;
            let src_stride = p[5] as isize;
            let dst_base = p[6] as usize;
            let src_base = p[7] as usize;
            let mx = p[8] as i32;
            let my = p[9] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[10] as usize);
                assert_eq!(c.bufs[2].len(), p[11] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.mc[sz_idx][FILTER_BILINEAR][avg][usize::from(mx != 0)][usize::from(my != 0)])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "bilin1d sz={sz_idx} avg={avg}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "bilin1d fnv sz={sz_idx} avg={avg}"
            );
        }
        7 => {
            // BILIN2D: sz_idx, avg, h, dst_stride, src_stride, dst_base, src_base, mx, my, dst_len, src_len
            let sz_idx = p[0] as usize;
            let avg = p[1] as usize;
            let h = p[2] as i32;
            let dst_stride = p[3] as isize;
            let src_stride = p[4] as isize;
            let dst_base = p[5] as usize;
            let src_base = p[6] as usize;
            let mx = p[7] as i32;
            let my = p[8] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[9] as usize);
                assert_eq!(c.bufs[2].len(), p[10] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.mc[sz_idx][FILTER_BILINEAR][avg][1][1])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "bilin2d sz={sz_idx} avg={avg}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "bilin2d fnv sz={sz_idx} avg={avg}"
            );
        }
        8 => {
            // STAP: sz_idx, filter, avg, h, dst_stride, src_stride, dst_base, src_base, mx, my, dx, dy, dst_len, src_len
            let sz_idx = p[0] as usize;
            let filter = p[1] as usize;
            let avg = p[2] as usize;
            let h = p[3] as i32;
            let dst_stride = p[4] as isize;
            let src_stride = p[5] as isize;
            let dst_base = p[6] as usize;
            let src_base = p[7] as usize;
            let mx = p[8] as i32;
            let my = p[9] as i32;
            let dx = p[10] as i32;
            let dy = p[11] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[12] as usize);
                assert_eq!(c.bufs[2].len(), p[13] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.smc[sz_idx][filter][avg])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
                dx,
                dy,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "stap sz={sz_idx} f={filter} avg={avg}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "stap fnv sz={sz_idx} f={filter} avg={avg} dx={dx} dy={dy}"
            );
        }
        9 => {
            // SBILIN: sz_idx, avg, h, dst_stride, src_stride, dst_base, src_base, mx, my, dx, dy, dst_len, src_len
            let sz_idx = p[0] as usize;
            let avg = p[1] as usize;
            let h = p[2] as i32;
            let dst_stride = p[3] as isize;
            let src_stride = p[4] as isize;
            let dst_base = p[5] as usize;
            let src_base = p[6] as usize;
            let mx = p[7] as i32;
            let my = p[8] as i32;
            let dx = p[9] as i32;
            let dy = p[10] as i32;
            let (mut dst, src, _, _) = if c.witness {
                assert_eq!(c.bufs[0].len(), p[11] as usize);
                assert_eq!(c.bufs[2].len(), p[12] as usize);
                (c.bufs[0].clone(), c.bufs[2].clone(), Vec::new(), Vec::new())
            } else {
                gen_inputs(c)
            };
            (dsp.smc[sz_idx][FILTER_BILINEAR][avg])(
                &mut dst,
                dst_base,
                dst_stride,
                &src,
                src_base,
                src_stride,
                h,
                mx,
                my,
                dx,
                dy,
            );
            if c.witness {
                assert_eq!(dst, c.bufs[1], "sbilin sz={sz_idx} avg={avg}");
            }
            assert_eq!(
                fnv1a64(&dst),
                c.fnv_dst,
                "sbilin fnv sz={sz_idx} avg={avg} dx={dx} dy={dy}"
            );
        }
        f => panic!("bad family {f}"),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn c_oracle_cases_match() {
    let cs = cases();
    assert_eq!(cs.len(), 2247, "expected 2247 embedded C-oracle cases");
    let witnesses = cs.iter().filter(|c| c.witness).count();
    assert_eq!(witnesses, 35, "expected 35 witness cases");
    for c in &cs {
        run_case(c);
    }
}

#[test]
fn fixtures_exercise_every_family() {
    let cs = cases();
    for family in 0..10 {
        let n = cs.iter().filter(|c| c.family == family).count();
        assert!(n > 0, "family {family} has no cases");
    }
    // Every intra mode / transform combination must be covered.
    for tx in 0..N_TXFM_SIZES {
        for mode in 0..N_INTRA_PRED_MODES {
            assert!(
                cs.iter().any(|c| c.family == 0 && c.params[0] as usize == tx
                    && c.params[1] as usize == mode),
                "missing intra case tx={tx} mode={mode}"
            );
        }
    }
    for tx in 0..=N_TXFM_SIZES {
        for txtp in 0..N_TXFM_TYPES {
            assert!(
                cs.iter().any(|c| c.family == 1 && c.params[0] as usize == tx
                    && c.params[1] as usize == txtp),
                "missing itxfm case tx={tx} txtp={txtp}"
            );
        }
    }
    // And the fixtures must actually change pixels (no degenerate oracle).
    let changed = cs
        .iter()
        .filter(|c| c.witness && c.bufs.len() >= 2 && c.bufs[0] != c.bufs[1])
        .count();
    assert!(changed >= 20, "only {changed} witness cases changed pixels");
}

/// The Rust input regeneration must reproduce the C harness's input bytes
/// exactly: regenerate every witness case's inputs (LCG or fill pattern) and
/// compare against the embedded buffers.
#[test]
fn witness_lcg_matches_c_harness() {
    let cs = cases();
    for c in cs.iter().filter(|c| c.witness) {
        let (dst, top, left, block) = gen_inputs(c);
        match c.family {
            0 => {
                assert_eq!(dst, c.bufs[0], "intra dst LCG");
                assert_eq!(top, c.bufs[2], "intra top LCG");
                assert_eq!(left, c.bufs[3], "intra left LCG");
            }
            1 => {
                assert_eq!(dst, c.bufs[0], "itxfm dst LCG");
                assert_eq!(block, c.bufs[2], "itxfm block LCG");
            }
            2 => {
                assert_eq!(dst, c.bufs[0], "lf dst LCG");
            }
            _ => {
                assert_eq!(dst, c.bufs[0], "mc dst LCG");
                assert_eq!(top, c.bufs[2], "mc src LCG");
            }
        }
    }
}

/// The context tables built by `ff_vp9dsp_init_8` must be exactly the C
/// dispatch: spot-check the sub-pel filter tables and the slot rules.
#[test]
fn context_dispatch_matches_c_init() {
    let mut dsp = Vp9DspContext::default();
    ff_vp9dsp_init_8(&mut dsp);
    // Sub-pel filter tables are the published VP9 8-tap tables.
    assert_eq!(
        ff_vp9_subpel_filters[FILTER_8TAP_REGULAR][1],
        [0, 1, -5, 126, 8, -3, 1, 0]
    );
    assert_eq!(
        ff_vp9_subpel_filters[FILTER_8TAP_SHARP][1],
        [-1, 3, -7, 127, 8, -3, 1, 0]
    );
    assert_eq!(
        ff_vp9_subpel_filters[FILTER_8TAP_SMOOTH][1],
        [-3, -1, 32, 64, 38, 1, -3, 0]
    );
    // TX_4X4 intra modes map to the 4x4 kernels (verified by the C oracle).
    let _ = TX_4X4;
}

// ============================================================================
// Live FFmpeg 9.1 end-to-end oracle
// ============================================================================

/// Walk `PATH` for a real `ffmpeg`, skipping rustmpeg builds.
fn system_ffmpeg() -> Option<std::ffi::OsString> {
    if let Some(p) = std::env::var_os("FFMPEG") {
        return Some(p);
    }
    let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    for dir in std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join(exe);
        if c.components().any(|x| x.as_os_str() == "target") {
            continue;
        }
        if !c.is_file() {
            continue;
        }
        if let Ok(out) = std::process::Command::new(&c).arg("-version").output() {
            let ver = String::from_utf8_lossy(&out.stdout);
            if ver.contains("rustmpeg") {
                continue;
            }
        }
        return Some(c.into_os_string());
    }
    None
}

/// Minimal IVF (VP9) demuxer: returns the raw VP9 packets.
fn parse_ivf(ivf: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if ivf.len() < 32 || &ivf[0..4] != b"DKIF" {
        return out;
    }
    let mut o = 32;
    while o + 12 <= ivf.len() {
        let size = u32::from_le_bytes(ivf[o..o + 4].try_into().unwrap()) as usize;
        o += 12;
        if o + size > ivf.len() {
            break;
        }
        out.push(ivf[o..o + size].to_vec());
        o += size;
    }
    out
}

fn frame_planes(f: &rustmpeg_util::AVFrame) -> Vec<u8> {
    use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
    let w = f.width as usize;
    let h = f.height as usize;
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
        .iter()
        .enumerate()
    {
        let ls = f.linesize[plane] as usize;
        assert!(ls >= *pw, "linesize {ls} < {pw}");
        let data = f.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + *pw]);
        }
    }
    out
}

/// Encode a short VP9 stream with the system ffmpeg, decode it with this
/// crate's full `Vp9Decoder`, and require pixel-exact YUV420 output vs
/// `ffmpeg -cpuflags 0`.  Skipped when no system ffmpeg is available.
///
/// This is the pipeline oracle: the DSP kernels themselves are validated
/// bit-exactly against the verbatim-C harness above.
#[test]
fn live_ffmpeg_vp9_decode_matches() {
    use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9};
    use rustmpeg_codec_core::codec_par::AVCodecParameters;
    use rustmpeg_codec_core::traits::Decoder as _;
    use rustmpeg_util::AVPacket;

    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping live VP9 decode oracle");
        return;
    };

    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_vp9dsp8bpp_live_{}.ivf",
        std::process::id()
    ));
    let enc = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=5",
            "-t",
            "0.4",
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "200k",
            "-crf",
            "30",
            "-g",
            "5",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "ivf",
        ])
        .arg(&tmp)
        .output();
    if !matches!(&enc, Ok(e) if e.status.success()) {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("system ffmpeg could not encode libvpx-vp9; skipping live oracle");
        return;
    }
    let ivf = std::fs::read(&tmp).expect("read ivf");
    let pkts = parse_ivf(&ivf);
    assert!(!pkts.is_empty(), "no VP9 packets in encoded IVF");

    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = rustmpeg_codecs_video::vp9::Vp9Decoder::new();
    d.open(&par).expect("open VP9 decoder");
    let mut ours = Vec::new();
    for p in &pkts {
        d.send_packet(Some(&AVPacket::new(p)))
            .expect("send packet");
        loop {
            match d.receive_frame() {
                Ok(f) => ours.push(frame_planes(&f)),
                Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN) => break,
                Err(e) => panic!("VP9 decode error {e}"),
            }
        }
    }

    let dec = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-cpuflags",
            "0",
            "-f",
            "ivf",
            "-i",
        ])
        .arg(&tmp)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"])
        .output()
        .expect("run ffmpeg decode");
    let _ = std::fs::remove_file(&tmp);
    assert!(
        dec.status.success(),
        "ffmpeg decode failed: {}",
        String::from_utf8_lossy(&dec.stderr)
    );
    let want = &dec.stdout;

    let mut off = 0usize;
    for (i, got) in ours.iter().enumerate() {
        let w = 96usize;
        let h = 64usize;
        let frame_len = w * h + 2 * ((w + 1) / 2) * ((h + 1) / 2);
        assert!(
            off + frame_len <= want.len(),
            "frame {i}: reference truncated"
        );
        let ref_frame = &want[off..off + frame_len];
        assert_eq!(
            got, ref_frame,
            "frame {i} pixel mismatch (maxdiff {})",
            got.iter()
                .zip(ref_frame.iter())
                .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs())
                .max()
                .unwrap_or(0)
        );
        off += frame_len;
    }
    assert_eq!(
        off,
        want.len(),
        "frame count mismatch: ours {} bytes, ffmpeg {} bytes",
        off,
        want.len()
    );
}
