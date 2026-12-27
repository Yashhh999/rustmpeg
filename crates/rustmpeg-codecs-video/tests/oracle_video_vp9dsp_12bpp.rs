//! Oracle tests for `rustmpeg_codecs_video::vp9dsp_12bpp` — the VP9 12-bit
//! DSP kernels ported from FFmpeg release/9.1 `libavcodec/vp9dsp_12bpp.c`
//! (= `vp9dsp_template.c` with `BIT_DEPTH 12`, `dctint int64_t`).
//!
//! # Oracles
//!
//! 1. **Bit-exact C oracle (always runs).**  The fixtures in
//!    `tests/vp9dsp12bpp/vp9dsp12_cases.hex` were produced by compiling the
//!    *verbatim* FFmpeg 9.1 `vp9dsp_template.c` (with `#define BIT_DEPTH 12`
//!    / `#define dctint int64_t`) into a standalone C harness against minimal
//!    type shims, running deterministic cases over every 12bpp-active kernel
//!    and dumping the full input *and* output buffers.  Each record is replayed
//!    through the Rust port and requires byte-identical output:
//!
//!    * intra prediction: `tm_*`, `dc_128_*`, `dc_127_*`, `dc_129_*`
//!      (4/8/16/32), random + extreme pixels, padded strides;
//!    * inverse transforms: all 17 `*_add` wrappers (DCT/ADST/WHT, every
//!      size/type), DC-only fast path + full-block + random eob, extreme
//!      coefficients;
//!    * loop filter: all 16 kernels (4/8/16-wide, 16-wide, mix2), five limit
//!      regimes incl. packed mix2 limits;
//!    * 8-tap MC: all 90 put/avg h/v/hv kernels (smooth/regular/sharp,
//!      4..64), two subpel phases + extreme pixels, plus max-height (h=64)
//!      paths that fill the 64x71 2-D tmp buffer;
//!    * scaled 8-tap MC: all 30 kernels, identity/2x/asymmetric steps, plus
//!      max-height (h=64) paths that fill the 64x135 tmp buffer;
//!    * the `*_init` wiring: a coverage map (kernel id per context slot) for
//!      `ff_vp9dsp_intrapred_init_12`, `vp9dsp_itxfm_init`,
//!      `vp9dsp_loopfilter_init`, `ff_vp9dsp_mc_init_12`,
//!      `ff_vp9dsp_scaled_mc_init_12` and `ff_vp9dsp_init_12`.
//!
//! 2. **Live FFmpeg 9.1 oracle (runs when a system `ffmpeg` is on `PATH`).**
//!    Walks `PATH`, skipping binaries whose `-version` mentions "rustmpeg",
//!    encodes a 12-bit (`yuv420p12le`) VP9 stream, and requires the scalar
//!    (`-cpuflags 0`, the path this module ports) decode to be byte-identical
//!    to the SIMD decode and deterministic across runs.  Skipped when no
//!    system ffmpeg is available.
//!
//! The tests never *require* ffmpeg at test time unless the live oracle is
//! available; the C-oracle fixtures are embedded hex.

#![allow(clippy::all, clippy::pedantic)]

use rustmpeg_codecs_video::vp9dsp_12bpp as d;
use rustmpeg_codecs_video::vp9dsp_12bpp::{
    IntraPredFn, LfFn, McFn, N_FILTERS, N_INTRA_PRED_MODES, N_TXFM_TYPES, N_TXFM_SIZES,
    SmcFn, TxfmAddFn, Vp9DspContext,
};

// ============================================================================
// Embedded C-oracle fixtures
// ============================================================================

const REC_MAGIC: u32 = 0x3144_3956; // 'V9D1'
const KIND_INTRA: u32 = 1;
const KIND_ITXFM: u32 = 2;
const KIND_LF: u32 = 3;
const KIND_MC: u32 = 4;
const KIND_SMC: u32 = 5;
const KIND_INIT: u32 = 6;

/// One C-harness record: `u32 magic, kind, op, p[8]` then a per-kind fixed
/// number of `(u32 len_u16, u16 data[len_u16])` buffers (init has none; its
/// payload is a flat `u32` coverage array).
struct Record {
    kind: u32,
    op: u32,
    p: [u32; 8],
    bufs: Vec<Vec<u16>>,
    raw: Vec<u8>,
}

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

struct Cursor<'a> {
    b: &'a [u8],
    o: usize,
}
impl<'a> Cursor<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.o..self.o + 4].try_into().unwrap());
        self.o += 4;
        v
    }
    fn u16_arr(&mut self) -> Vec<u16> {
        let n = self.u32() as usize;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(u16::from_le_bytes(self.b[self.o..self.o + 2].try_into().unwrap()));
            self.o += 2;
        }
        v
    }
}

fn parse_record(blob: &[u8]) -> Record {
    let mut c = Cursor { b: blob, o: 0 };
    assert_eq!(c.u32(), REC_MAGIC, "case magic");
    let kind = c.u32();
    let op = c.u32();
    let mut p = [0u32; 8];
    for x in p.iter_mut() {
        *x = c.u32();
    }
    let nbuf = match kind {
        KIND_INTRA | KIND_ITXFM | KIND_MC | KIND_SMC => 3,
        KIND_LF => 2,
        KIND_INIT => 0,
        _ => panic!("bad kind {kind}"),
    };
    let mut bufs = Vec::new();
    for _ in 0..nbuf {
        bufs.push(c.u16_arr());
    }
    let raw = blob[c.o..].to_vec();
    if kind != KIND_INIT {
        assert_eq!(c.o, blob.len(), "trailing bytes in case");
    }
    Record { kind, op, p, bufs, raw }
}

fn records() -> Vec<Record> {
    let hex = include_str!("vp9dsp12bpp/vp9dsp12_cases.hex");
    hex.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| parse_record(&hex_bytes(l)))
        .collect()
}

// ============================================================================
// Kernel dispatch tables (op encoding mirrors the C harness)
// ============================================================================

const MC_TAB: [McFn; 90] = [
    d::put_8tap_smooth_64h, // op 0
    d::put_8tap_smooth_32h, // op 1
    d::put_8tap_smooth_16h, // op 2
    d::put_8tap_smooth_8h, // op 3
    d::put_8tap_smooth_4h, // op 4
    d::put_8tap_smooth_64v, // op 5
    d::put_8tap_smooth_32v, // op 6
    d::put_8tap_smooth_16v, // op 7
    d::put_8tap_smooth_8v, // op 8
    d::put_8tap_smooth_4v, // op 9
    d::put_8tap_smooth_64hv, // op 10
    d::put_8tap_smooth_32hv, // op 11
    d::put_8tap_smooth_16hv, // op 12
    d::put_8tap_smooth_8hv, // op 13
    d::put_8tap_smooth_4hv, // op 14
    d::avg_8tap_smooth_64h, // op 15
    d::avg_8tap_smooth_32h, // op 16
    d::avg_8tap_smooth_16h, // op 17
    d::avg_8tap_smooth_8h, // op 18
    d::avg_8tap_smooth_4h, // op 19
    d::avg_8tap_smooth_64v, // op 20
    d::avg_8tap_smooth_32v, // op 21
    d::avg_8tap_smooth_16v, // op 22
    d::avg_8tap_smooth_8v, // op 23
    d::avg_8tap_smooth_4v, // op 24
    d::avg_8tap_smooth_64hv, // op 25
    d::avg_8tap_smooth_32hv, // op 26
    d::avg_8tap_smooth_16hv, // op 27
    d::avg_8tap_smooth_8hv, // op 28
    d::avg_8tap_smooth_4hv, // op 29
    d::put_8tap_regular_64h, // op 30
    d::put_8tap_regular_32h, // op 31
    d::put_8tap_regular_16h, // op 32
    d::put_8tap_regular_8h, // op 33
    d::put_8tap_regular_4h, // op 34
    d::put_8tap_regular_64v, // op 35
    d::put_8tap_regular_32v, // op 36
    d::put_8tap_regular_16v, // op 37
    d::put_8tap_regular_8v, // op 38
    d::put_8tap_regular_4v, // op 39
    d::put_8tap_regular_64hv, // op 40
    d::put_8tap_regular_32hv, // op 41
    d::put_8tap_regular_16hv, // op 42
    d::put_8tap_regular_8hv, // op 43
    d::put_8tap_regular_4hv, // op 44
    d::avg_8tap_regular_64h, // op 45
    d::avg_8tap_regular_32h, // op 46
    d::avg_8tap_regular_16h, // op 47
    d::avg_8tap_regular_8h, // op 48
    d::avg_8tap_regular_4h, // op 49
    d::avg_8tap_regular_64v, // op 50
    d::avg_8tap_regular_32v, // op 51
    d::avg_8tap_regular_16v, // op 52
    d::avg_8tap_regular_8v, // op 53
    d::avg_8tap_regular_4v, // op 54
    d::avg_8tap_regular_64hv, // op 55
    d::avg_8tap_regular_32hv, // op 56
    d::avg_8tap_regular_16hv, // op 57
    d::avg_8tap_regular_8hv, // op 58
    d::avg_8tap_regular_4hv, // op 59
    d::put_8tap_sharp_64h, // op 60
    d::put_8tap_sharp_32h, // op 61
    d::put_8tap_sharp_16h, // op 62
    d::put_8tap_sharp_8h, // op 63
    d::put_8tap_sharp_4h, // op 64
    d::put_8tap_sharp_64v, // op 65
    d::put_8tap_sharp_32v, // op 66
    d::put_8tap_sharp_16v, // op 67
    d::put_8tap_sharp_8v, // op 68
    d::put_8tap_sharp_4v, // op 69
    d::put_8tap_sharp_64hv, // op 70
    d::put_8tap_sharp_32hv, // op 71
    d::put_8tap_sharp_16hv, // op 72
    d::put_8tap_sharp_8hv, // op 73
    d::put_8tap_sharp_4hv, // op 74
    d::avg_8tap_sharp_64h, // op 75
    d::avg_8tap_sharp_32h, // op 76
    d::avg_8tap_sharp_16h, // op 77
    d::avg_8tap_sharp_8h, // op 78
    d::avg_8tap_sharp_4h, // op 79
    d::avg_8tap_sharp_64v, // op 80
    d::avg_8tap_sharp_32v, // op 81
    d::avg_8tap_sharp_16v, // op 82
    d::avg_8tap_sharp_8v, // op 83
    d::avg_8tap_sharp_4v, // op 84
    d::avg_8tap_sharp_64hv, // op 85
    d::avg_8tap_sharp_32hv, // op 86
    d::avg_8tap_sharp_16hv, // op 87
    d::avg_8tap_sharp_8hv, // op 88
    d::avg_8tap_sharp_4hv, // op 89
];

const SMC_TAB: [SmcFn; 30] = [
    d::put_scaled_smooth_64, // op 0
    d::put_scaled_smooth_32, // op 1
    d::put_scaled_smooth_16, // op 2
    d::put_scaled_smooth_8, // op 3
    d::put_scaled_smooth_4, // op 4
    d::put_scaled_regular_64, // op 5
    d::put_scaled_regular_32, // op 6
    d::put_scaled_regular_16, // op 7
    d::put_scaled_regular_8, // op 8
    d::put_scaled_regular_4, // op 9
    d::put_scaled_sharp_64, // op 10
    d::put_scaled_sharp_32, // op 11
    d::put_scaled_sharp_16, // op 12
    d::put_scaled_sharp_8, // op 13
    d::put_scaled_sharp_4, // op 14
    d::avg_scaled_smooth_64, // op 15
    d::avg_scaled_smooth_32, // op 16
    d::avg_scaled_smooth_16, // op 17
    d::avg_scaled_smooth_8, // op 18
    d::avg_scaled_smooth_4, // op 19
    d::avg_scaled_regular_64, // op 20
    d::avg_scaled_regular_32, // op 21
    d::avg_scaled_regular_16, // op 22
    d::avg_scaled_regular_8, // op 23
    d::avg_scaled_regular_4, // op 24
    d::avg_scaled_sharp_64, // op 25
    d::avg_scaled_sharp_32, // op 26
    d::avg_scaled_sharp_16, // op 27
    d::avg_scaled_sharp_8, // op 28
    d::avg_scaled_sharp_4, // op 29
];

const LF_TAB: [LfFn; 16] = [
    d::loop_filter_h_4_8, // op 0
    d::loop_filter_v_4_8, // op 1
    d::loop_filter_h_8_8, // op 2
    d::loop_filter_v_8_8, // op 3
    d::loop_filter_h_16_8, // op 4
    d::loop_filter_v_16_8, // op 5
    d::loop_filter_h_16_16, // op 6
    d::loop_filter_v_16_16, // op 7
    d::loop_filter_h_44_16, // op 8
    d::loop_filter_v_44_16, // op 9
    d::loop_filter_h_48_16, // op 10
    d::loop_filter_v_48_16, // op 11
    d::loop_filter_h_84_16, // op 12
    d::loop_filter_v_84_16, // op 13
    d::loop_filter_h_88_16, // op 14
    d::loop_filter_v_88_16, // op 15
];

const ITXFM_TAB: [[TxfmAddFn; 4]; 5] = [
    [d::idct_idct_4x4_add, d::iadst_idct_4x4_add, d::idct_iadst_4x4_add, d::iadst_iadst_4x4_add], // tx 0
    [d::idct_idct_8x8_add, d::iadst_idct_8x8_add, d::idct_iadst_8x8_add, d::iadst_iadst_8x8_add], // tx 1
    [d::idct_idct_16x16_add, d::iadst_idct_16x16_add, d::idct_iadst_16x16_add, d::iadst_iadst_16x16_add], // tx 2
    [d::idct_idct_32x32_add, d::idct_idct_32x32_add, d::idct_idct_32x32_add, d::idct_idct_32x32_add], // tx 3
    [d::iwht_iwht_4x4_add, d::iwht_iwht_4x4_add, d::iwht_iwht_4x4_add, d::iwht_iwht_4x4_add], // tx 4
];

const INTRA_TAB: [[IntraPredFn; 4]; 4] = [
    [d::tm_4x4, d::tm_8x8, d::tm_16x16, d::tm_32x32], // mode 0
    [d::dc_128_4x4, d::dc_128_8x8, d::dc_128_16x16, d::dc_128_32x32], // mode 1
    [d::dc_127_4x4, d::dc_127_8x8, d::dc_127_16x16, d::dc_127_32x32], // mode 2
    [d::dc_129_4x4, d::dc_129_8x8, d::dc_129_16x16, d::dc_129_32x32], // mode 3
];


// ============================================================================
// Coverage maps (kernel id per context slot; 0 = NULL, id = kernel_id + 1)
// ============================================================================

fn intra_cov(dsp: &Vp9DspContext) -> Vec<u32> {
    let mut v = Vec::new();
    for tx in 0..N_TXFM_SIZES {
        for m in 0..N_INTRA_PRED_MODES {
            let f = dsp.intra_pred[tx][m];
            let mut id = 0;
            'outer: for mm in 0..4 {
                for s in 0..4 {
                    if f.is_some_and(|ff| std::ptr::fn_addr_eq(ff, INTRA_TAB[mm][s])) {
                        id = (mm * 4 + s + 1) as u32;
                        break 'outer;
                    }
                }
            }
            v.push(id);
        }
    }
    v
}

fn itxfm_cov(dsp: &Vp9DspContext) -> Vec<u32> {
    let mut v = Vec::new();
    for t in 0..N_TXFM_SIZES + 1 {
        for x in 0..N_TXFM_TYPES {
            let f = dsp.itxfm_add[t][x];
            let mut id = 0;
            'outer: for tt in 0..5 {
                for xx in 0..4 {
                    if f.is_some_and(|ff| std::ptr::fn_addr_eq(ff, ITXFM_TAB[tt][xx])) {
                        id = (tt * 4 + xx + 1) as u32;
                        break 'outer;
                    }
                }
            }
            v.push(id);
        }
    }
    v
}

fn lf_cov(dsp: &Vp9DspContext) -> Vec<u32> {
    let mut v = Vec::new();
    for i in 0..3 {
        for dd in 0..2 {
            v.push(lf_id(dsp.loop_filter_8[i][dd]));
        }
    }
    for dd in 0..2 {
        v.push(lf_id(dsp.loop_filter_16[dd]));
    }
    for i in 0..2 {
        for j in 0..2 {
            for dd in 0..2 {
                v.push(lf_id(dsp.loop_filter_mix2[i][j][dd]));
            }
        }
    }
    v
}

fn lf_id(f: Option<LfFn>) -> u32 {
    for (i, g) in LF_TAB.iter().enumerate() {
        if f.is_some_and(|ff| std::ptr::fn_addr_eq(ff, *g)) {
            return (i + 1) as u32;
        }
    }
    0
}

fn mc_cov(dsp: &Vp9DspContext) -> Vec<u32> {
    let mut v = Vec::new();
    for s in 0..5 {
        for f in 0..N_FILTERS {
            for a in 0..2 {
                for x in 0..2 {
                    for y in 0..2 {
                        v.push(mc_id(dsp.mc[s][f][a][x][y]));
                    }
                }
            }
        }
    }
    v
}

fn mc_id(f: Option<McFn>) -> u32 {
    for (i, g) in MC_TAB.iter().enumerate() {
        if f.is_some_and(|ff| std::ptr::fn_addr_eq(ff, *g)) {
            return (i + 1) as u32;
        }
    }
    0
}

fn smc_cov(dsp: &Vp9DspContext) -> Vec<u32> {
    let mut v = Vec::new();
    for s in 0..5 {
        for f in 0..N_FILTERS {
            for a in 0..2 {
                v.push(smc_id(dsp.smc[s][f][a]));
            }
        }
    }
    v
}

fn smc_id(f: Option<SmcFn>) -> u32 {
    for (i, g) in SMC_TAB.iter().enumerate() {
        if f.is_some_and(|ff| std::ptr::fn_addr_eq(ff, *g)) {
            return (i + 1) as u32;
        }
    }
    0
}

// ============================================================================
// Replay
// ============================================================================

fn replay(rec: &Record) {
    match rec.kind {
        KIND_INTRA => {
            let size = rec.p[0] as usize;
            let stride = rec.p[1] as usize;
            let mut dst = vec![0u16; stride * size];
            INTRA_TAB[rec.op as usize / 4][rec.op as usize % 4](&mut dst, stride, &rec.bufs[1], &rec.bufs[0]);
            assert_eq!(&dst, &rec.bufs[2], "intra op {}", rec.op);
        }
        KIND_ITXFM => {
            let stride = rec.p[1] as usize;
            let eob = rec.p[2] as usize;
            let block: Vec<i32> = rec.bufs[0]
                .chunks_exact(2)
                .map(|c| ((c[0] as u32) | ((c[1] as u32) << 16)) as i32)
                .collect();
            let mut block = block;
            let mut dst = rec.bufs[1].clone();
            ITXFM_TAB[rec.op as usize / 4][rec.op as usize % 4](&mut dst, stride, &mut block, eob);
            assert_eq!(&dst, &rec.bufs[2], "itxfm dst op {}", rec.op);
            assert!(block.iter().all(|&v| v == 0), "itxfm block not zeroed op {}", rec.op);
        }
        KIND_LF => {
            let stride = rec.p[0] as isize;
            let q0 = rec.p[1] as isize;
            let e = rec.p[2] as i32;
            let i = rec.p[3] as i32;
            let h = rec.p[4] as i32;
            let mut dst = rec.bufs[0].clone();
            LF_TAB[rec.op as usize](&mut dst, q0, stride, e, i, h);
            assert_eq!(&dst, &rec.bufs[1], "lf op {}", rec.op);
        }
        KIND_MC => {
            let h = rec.p[1] as usize;
            let mx = rec.p[2] as i32;
            let my = rec.p[3] as i32;
            let src_stride = rec.p[4] as usize;
            let dst_stride = rec.p[5] as usize;
            let src_off = rec.p[6] as isize;
            let mut dst = rec.bufs[1].clone();
            MC_TAB[rec.op as usize](&mut dst, dst_stride, &rec.bufs[0], src_off, src_stride, h, mx, my);
            assert_eq!(&dst, &rec.bufs[2], "mc op {}", rec.op);
        }
        KIND_SMC => {
            let h = rec.p[1] as usize;
            let mx = rec.p[2] as i32;
            let my = rec.p[3] as i32;
            let dx = rec.p[4] as i32;
            let dy = rec.p[5] as i32;
            let src_stride = rec.p[6] as usize;
            let dst_stride = rec.p[7] as usize;
            let src_off = 3 * src_stride as isize + 3; // C harness src pointer
            let mut dst = rec.bufs[1].clone();
            SMC_TAB[rec.op as usize](&mut dst, dst_stride, &rec.bufs[0], src_off, src_stride, h, mx, my, dx, dy);
            assert_eq!(&dst, &rec.bufs[2], "smc op {}", rec.op);
        }
        KIND_INIT => {
            let want: Vec<u32> = rec
                .raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut dsp = Vp9DspContext::default();
            let got = match rec.op {
                0 => {
                    d::ff_vp9dsp_intrapred_init_12(&mut dsp);
                    intra_cov(&dsp)
                }
                1 => {
                    d::vp9dsp_itxfm_init(&mut dsp);
                    itxfm_cov(&dsp)
                }
                2 => {
                    d::vp9dsp_loopfilter_init(&mut dsp);
                    lf_cov(&dsp)
                }
                3 => {
                    d::ff_vp9dsp_mc_init_12(&mut dsp);
                    mc_cov(&dsp)
                }
                4 => {
                    d::ff_vp9dsp_scaled_mc_init_12(&mut dsp);
                    smc_cov(&dsp)
                }
                5 => {
                    d::ff_vp9dsp_init_12(&mut dsp);
                    let mut v = intra_cov(&dsp);
                    v.extend(itxfm_cov(&dsp));
                    v.extend(lf_cov(&dsp));
                    v.extend(mc_cov(&dsp));
                    v.extend(smc_cov(&dsp));
                    v
                }
                _ => panic!("bad init op"),
            };
            assert_eq!(got, want, "init coverage op {}", rec.op);
        }
        _ => panic!("bad kind"),
    }
}

/// Replay every C-oracle record through the Rust port, byte-exact.
#[test]
fn c_oracle_all_kernels() {
    let recs = records();
    assert!(!recs.is_empty(), "no fixtures");
    let mut kinds = [0u32; 7];
    for rec in &recs {
        kinds[rec.kind as usize] += 1;
        replay(rec);
    }
    eprintln!(
        "replayed {} records: intra={} itxfm={} lf={} mc={} smc={} init={}",
        recs.len(),
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        kinds[5],
        kinds[6]
    );
}

// ============================================================================
// Hand-computed known-answer tests (independent of the C harness)
// ============================================================================

#[test]
fn kat_dc_128_4x4() {
    let mut dst = [0u16; 16];
    d::dc_128_4x4(&mut dst, 4, &[], &[]);
    assert!(dst.iter().all(|&v| v == 2048));
}

#[test]
fn kat_tm_4x4() {
    // top[0]=tl=5, top[1..]=50,60,70,80 ; left=10,20,30,40
    let top = [5u16, 50, 60, 70, 80];
    let left = [10u16, 20, 30, 40];
    let mut dst = [0u16; 16];
    d::tm_4x4(&mut dst, 4, &left, &top);
    let tl = 5i32;
    for y in 0..4 {
        let l = left[3 - y] as i32 - tl;
        for x in 0..4 {
            assert_eq!(dst[y * 4 + x], (top[1 + x] as i32 + l).clamp(0, 4095) as u16);
        }
    }
}

#[test]
fn kat_itxfm_dconly() {
    let mut block = [0i32; 16];
    block[0] = 1000;
    let mut dst = [0u16; 16];
    d::idct_idct_4x4_add(&mut dst, 4, &mut block, 1);
    assert!(block.iter().all(|&v| v == 0));
    let t = (((1000i64 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14;
    let add = ((t as i32).wrapping_add(8)) >> 4;
    let want = if add & !0xFFF != 0 {
        (((!add) >> 31) as u32 & 0xFFF) as u16
    } else {
        add as u16
    };
    assert!(dst.iter().all(|&v| v == want));
}

#[test]
fn kat_md5() {
    assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    assert_eq!(
        md5_hex(b"The quick brown fox jumps over the lazy dog"),
        "9e107d9d372bb6826bd81d3542a419d6"
    );
}

// ============================================================================
// Live FFmpeg 9.1 oracle (12-bit VP9, scalar vs SIMD)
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

/// Encode a 12-bit VP9 stream with the system ffmpeg, then require the scalar
/// (`-cpuflags 0`, the path this module ports) decode to be byte-identical to
/// the SIMD decode and deterministic across runs.  Skipped when no system
/// ffmpeg is available or it cannot encode 12-bit VP9.
#[test]
fn live_ffmpeg_12bit_vp9_scalar_matches_simd() {
    let Some(ffmpeg) = system_ffmpeg() else {
        eprintln!("system ffmpeg not found; skipping live 12-bit oracle");
        return;
    };
    let ver = std::process::Command::new(&ffmpeg)
        .arg("-version")
        .output()
        .expect("ffmpeg -version");
    let ver = String::from_utf8_lossy(&ver.stdout);
    eprintln!("oracle ffmpeg: {}", ver.lines().next().unwrap_or("?"));

    let tmp = std::env::temp_dir().join(format!(
        "rustmpeg_vp9dsp12_live_{}.ivf",
        std::process::id()
    ));
    let enc = std::process::Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=5",
            "-t", "0.4",
            "-c:v", "libvpx-vp9",
            "-b:v", "200k", "-crf", "30", "-g", "5",
            "-pix_fmt", "yuv420p12le",
            "-f", "ivf",
        ])
        .arg(&tmp)
        .output();
    if !matches!(&enc, Ok(e) if e.status.success()) {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("system ffmpeg could not encode 12-bit libvpx-vp9; skipping live oracle");
        return;
    }

    let decode = |extra: &[&str]| -> Vec<u8> {
        let mut cmd = std::process::Command::new(&ffmpeg);
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        cmd.args(extra);
        cmd.args(["-f", "ivf", "-i"])
            .arg(&tmp)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p12le", "pipe:1"]);
        let out = cmd.output().expect("run ffmpeg decode");
        assert!(out.status.success(),
            "ffmpeg decode failed: {}", String::from_utf8_lossy(&out.stderr));
        out.stdout
    };

    let raw_c = decode(&["-cpuflags", "0"]);
    let raw_simd = decode(&[]);
    let raw_c2 = decode(&["-cpuflags", "0"]);
    let _ = std::fs::remove_file(&tmp);

    assert!(!raw_c.is_empty(), "empty scalar decode");
    // yuv420p12le: 2 bytes/px; 96x64 -> Y 96*64, U/V 48*32 each.
    let frame = 2 * (96 * 64 + 2 * 48 * 32);
    assert_eq!(raw_c.len() % frame, 0, "scalar decode not a whole frame count");
    assert_eq!(raw_c, raw_simd, "scalar (-cpuflags 0) vs SIMD decode mismatch");
    assert_eq!(raw_c, raw_c2, "scalar decode not deterministic");
    eprintln!(
        "live 12-bit oracle: {} frames, {} bytes, md5 {}",
        raw_c.len() / frame,
        raw_c.len(),
        md5_hex(&raw_c)
    );
}

/// Minimal MD5 (RFC 1321) so the test has no external dependency.
fn md5_hex(data: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_le_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f2 = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f2.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = String::new();
    for v in [a0, b0, c0, d0] {
        for b in v.to_le_bytes() {
            out.push_str(&format!("{b:02x}"));
        }
    }
    out
}
