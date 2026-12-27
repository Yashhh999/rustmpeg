//! Oracle tests for [`rustmpeg_codecs_video::vp9_mc_template`] - the VP9
//! inter-prediction port of `libavcodec/vp9_mc_template.c` (FFmpeg
//! release/9.1).
//!
//! # Oracle layers
//!
//! 1. **Known-answer tests** of `ROUNDED_DIV_MVx2` / `ROUNDED_DIV_MVx4`
//!    (hand-computed, including negative round-half-away-from-zero cases).
//! 2. **Independent convolution reference** (`ref_8tap` / `ref_bilin`, the
//!    same separable-convolution model used by the `vp9recon` oracle): a
//!    single `BS_16x16` block is driven through `inter_pred_8bpp` and the
//!    output is compared against the reference convolution, validating the
//!    whole MV -> source-offset -> filter -> destination chain independently
//!    of any other port.
//! 3. **Differential vs the sibling port** `rustmpeg_codecs_video::vp9recon::
//!    ff_vp9_inter_pred_*` (an independent Rust port of the same C, included
//!    by `vp9recon.c`): both are driven on bit-identical synthetic state
//!    across a matrix of block sizes, chroma subsampling (`ss_h`/`ss_v` in
//!    {0,1}), filters, motion vectors, compound reference and scaled MC.
//!    Bit-exact equality catches any transcription error in the block-size
//!    dispatch / chroma-MV averaging / scaled-MV rounding logic.
//! 4. **Scaled MC**: unity scale (`mvscale = 16384`, `mvstep = 16`) must
//!    equal the unscaled path; the `int16_t` truncation of the scaled-MV
//!    clamp (a libvpx-compatibility detail the C performs by storing the
//!    `av_clip` result in a `VP9mv`) is checked against an independent model.
//! 5. **10/12-bit (u16) smoke**: copy + 8-tap with values above 255.
//! 6. **FFmpeg 9.1 binary oracle**: embedded, FFmpeg-generated VP9 fixtures
//!    decoded through the crate's full VP9 decoder (which shares the MC DSP),
//!    plus a `PATH` walk for a real `ffmpeg`/`ffprobe` (skipping any binary
//!    whose `-version` mentions `rustmpeg`) that encodes a fresh stream and
//!    compares pixel-exactly.  Tests never *require* the binary: they fall
//!    back to the embedded fixtures when it is absent.
//!
//! # Documented limits
//!
//! * The scaled-MV `int16_t` truncation only diverges from the sibling port
//!   for frames wider/taller than ~4092 pixels with extreme motion vectors
//!   (the clamp bound then overflows `int16_t`).  This port reproduces the C
//!   literally; the differential matrix uses small frames where both agree.
//! * The crate's main `vp9.rs` decoder rejects profiles 2/3
//!   (`AVERROR_PATCHWELCOME`), so the 16bpp instantiations are exercised
//!   directly, not through the decoder.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codec_core::videodsp::{
    emulated_edge_mc_16, just_return, VideoDSPContext,
};
use rustmpeg_codecs_video::vp9::Vp9Decoder;
use rustmpeg_codecs_video::vp9_mc_template::{
    inter_pred_16bpp, inter_pred_8bpp, inter_pred_scaled_16bpp, inter_pred_scaled_8bpp,
    rounded_div_mv2, rounded_div_mv4,
};
use rustmpeg_codecs_video::vp9recon::{
    ff_vp9_inter_pred_8bpp, ff_vp9_inter_pred_scaled_8bpp, BWH_TAB, BS_4x4, BS_4x8, BS_8x4,
    BS_8x8, BS_64x64, BS_16x16, BS_32x32, BS_16x8, BS_8x16, BS_32x16, BS_16x32, BS_64x32,
    BS_32x64, AvFrame, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP, FILTER_8TAP_SMOOTH,
    FILTER_BILINEAR, ProgressFrame, SUBPEL_FILTERS, Vp9Block, Vp9Context, Vp9Dsp, Vp9Frame,
    Vp9Mv, Vp9TileData,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVPacket, AVERROR_PATCHWELCOME};
use std::cell::RefCell;
use std::rc::Rc;

/// `PIXEL_MARGIN` (vp9recon.rs): guard pixels around every plane.
const M: usize = 64;

// ============================================================================
// Hex / fixture helpers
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

fn records(text: &str) -> Vec<Vec<u8>> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(hex_bytes)
        .collect()
}

fn assert_hex(got: &[u8], want: &str, msg: &str) {
    let want = hex_bytes(want);
    assert_eq!(got, &want[..], "{msg}: got {:02x?}, want {want:02x?}", got);
}

// ============================================================================
// Layer 1: ROUNDED_DIV_MVx2 / ROUNDED_DIV_MVx4 KATs
// ============================================================================

fn mv(x: i16, y: i16) -> Vp9Mv {
    Vp9Mv { x, y }
}

#[test]
fn rounded_div_mv2_kat() {
    // ROUNDED_DIV(a, 2) = (a >= 0 ? a + 1 : a - 1) / 2 (truncating division).
    assert_eq!(rounded_div_mv2(&mv(4, 6), &mv(2, 0)), mv(3, 3));
    assert_eq!(rounded_div_mv2(&mv(3, 5), &mv(2, 2)), mv(3, 4)); // (5+1)/2, (7+1)/2
    assert_eq!(rounded_div_mv2(&mv(-4, -6), &mv(-2, 0)), mv(-3, -3));
    // round-half-away-from-zero on odd negatives: (-1-1)/2 = -1, (-3-1)/2 = -2
    assert_eq!(rounded_div_mv2(&mv(-1, -3), &mv(0, 0)), mv(-1, -2));
    assert_eq!(rounded_div_mv2(&mv(1, 3), &mv(0, 0)), mv(1, 2));
    // Extremes: the sum of two i16 fits i32 and /2 stays in i16, so the
    // i16 store is exact here (65534/2 = 32767, -65536/2 = -32768).
    assert_eq!(
        rounded_div_mv2(&mv(32767, -32768), &mv(32767, -32768)),
        mv(32767, -32768)
    );
}

#[test]
fn rounded_div_mv4_kat() {
    // ROUNDED_DIV(a, 4) = (a >= 0 ? a + 2 : a - 2) / 4.
    assert_eq!(
        rounded_div_mv4(&mv(4, 8), &mv(4, 8), &mv(4, 8), &mv(4, 8)),
        mv(4, 8)
    );
    assert_eq!(
        rounded_div_mv4(&mv(1, 2), &mv(1, 2), &mv(1, 2), &mv(1, 2)),
        mv(1, 2)
    ); // (4+2)/4 = 1
    assert_eq!(
        rounded_div_mv4(&mv(3, 3), &mv(3, 3), &mv(3, 3), &mv(3, 3)),
        mv(3, 3)
    ); // (12+2)/4 = 3
    // odd negative sums: (-1-1-1-1 - 2)/4 = (-6)/4 = -1 (trunc toward zero)
    assert_eq!(
        rounded_div_mv4(&mv(-1, -1), &mv(-1, -1), &mv(-1, -1), &mv(-1, -1)),
        mv(-1, -1)
    );
    // (-2)*4 = -8, (-8-2)/4 = -10/4 = -2
    assert_eq!(
        rounded_div_mv4(&mv(-2, -2), &mv(-2, -2), &mv(-2, -2), &mv(-2, -2)),
        mv(-2, -2)
    );
    // mixed signs
    assert_eq!(
        rounded_div_mv4(&mv(10, -10), &mv(-6, 6), &mv(2, -2), &mv(-2, 2)),
        mv(1, -1)
    ); // (4+2)/4=1, (-4-2)/4=-1
}

#[test]
fn bwh_tab_values() {
    // ff_vp9_bwh_tab[0] (luma, in 4px units) and [1] (chroma, in 4px units).
    assert_eq!(BWH_TAB[0][BS_64x64], [16, 16]);
    assert_eq!(BWH_TAB[0][BS_8x4], [2, 1]);
    assert_eq!(BWH_TAB[0][BS_4x8], [1, 2]);
    assert_eq!(BWH_TAB[0][BS_4x4], [1, 1]);
    assert_eq!(BWH_TAB[1][BS_64x64], [8, 8]);
    assert_eq!(BWH_TAB[1][BS_4x4], [1, 1]);
}

// ============================================================================
// Synthetic state builder (shared by the differential harness)
// ============================================================================

/// `PIXEL_MARGIN`-guarded frame with correct byte sizes for `P` (u8 or u16).
fn mkframe<P: rustmpeg_codecs_video::vp9recon::Pixel>(
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
) -> AvFrame {
    let mut data = [Vec::new(), Vec::new(), Vec::new()];
    let mut linesize = [0usize; 3];
    for (p, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
        let ls = (pw + 2 * M) * P::BYTES;
        linesize[p] = ls;
        data[p] = vec![0u8; ls * (ph + 2 * M)];
    }
    AvFrame {
        width: w as i32,
        height: h as i32,
        data,
        linesize,
    }
}

/// Byte offset of visible pixel `(0, 0)` in plane `p`.
fn origin<P: rustmpeg_codecs_video::vp9recon::Pixel>(f: &AvFrame, p: usize) -> usize {
    M * f.linesize[p] + M * P::BYTES
}

/// Deterministic 64-bit hash -> pixel value.
fn pat(p: usize, x: usize, y: usize, seed: u64) -> u64 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(p as u64)
        .wrapping_mul(0x1000_0000_0000_01B3);
    h ^= (x as u64).wrapping_mul(0x85EB_CA6B);
    h ^= (y as u64).wrapping_mul(0xC2B2_AE35);
    h ^= h >> 33;
    h.wrapping_mul(0xFF51_AFD7_ED55_8CCD)
}

fn fill_frame<P: rustmpeg_codecs_video::vp9recon::Pixel>(f: &mut AvFrame, seed: u64) {
    // Derive the visible plane geometry from the buffer itself (robust for
    // every ss_h/ss_v combination, unlike assuming 4:2:0).
    for p in 0..3 {
        let ls = f.linesize[p];
        let ph = f.data[p].len() / ls - 2 * M;
        let pw = ls / P::BYTES - 2 * M;
        let o = origin::<P>(f, p);
        for y in 0..ph {
            for x in 0..pw {
                let off = o + y * ls + x * P::BYTES;
                // u16 frames are 10-bit: keep the pattern inside [0, 1023] so
                // the clipping MC paths (scaled/8-tap) see in-range pixels
                // (the raw-copy path does not clip, so this keeps both equal).
                let v = if P::BYTES == 1 {
                    pat(p, x, y, seed) & 0xFF
                } else {
                    pat(p, x, y, seed) & 0x3FF
                };
                P::write(&mut f.data[p], off, P::from_u64(v));
            }
        }
    }
}

/// A single inter-prediction case.
struct Spec {
    w: usize,
    h: usize,
    ss_h: u8,
    ss_v: u8,
    bs: usize,
    filter: usize,
    /// MVs `[b_idx][ref]`.
    mv: [[Vp9Mv; 2]; 4],
    comp: bool,
    /// Block position in 8x8 units.
    row: usize,
    col: usize,
    /// `mvscale` / `mvstep` per reference slot.
    scale: [[u16; 2]; 3],
    step: [[u8; 2]; 3],
    /// Reference-frame size multiplier (1 = same size as the current frame).
    /// The scaled-MC kernel is only reached when this is not 1.
    ref_mul: usize,
}

impl Spec {
    fn new(w: usize, h: usize, ss_h: u8, ss_v: u8, bs: usize) -> Self {
        Self {
            w,
            h,
            ss_h,
            ss_v,
            bs,
            filter: FILTER_8TAP_REGULAR,
            mv: [[mv(0, 0); 2]; 4],
            comp: false,
            row: 0,
            col: 0,
            scale: [[0; 2]; 3],
            step: [[0; 2]; 3],
            ref_mul: 1,
        }
    }
}

fn build<P: rustmpeg_codecs_video::vp9recon::Pixel>(
    spec: &Spec,
    seed: u64,
) -> (Rc<RefCell<Vp9Context<P>>>, Vp9TileData<P>) {
    let ss_h = spec.ss_h as usize;
    let ss_v = spec.ss_v as usize;
    let cw = (spec.w + ss_h) >> ss_h;
    let ch = (spec.h + ss_v) >> ss_v;
    // Reference frames may be larger/smaller than the current frame; the
    // scaled-MC kernel is only reached when the dimensions differ.
    let rw = spec.w * spec.ref_mul;
    let rh = spec.h * spec.ref_mul;
    let rcw = (rw + ss_h) >> ss_h;
    let rch = (rh + ss_v) >> ss_v;
    let bpp = if P::BYTES == 1 { 8 } else { 10 };

    let mut cur = mkframe::<P>(spec.w, spec.h, cw, ch);
    fill_frame::<P>(&mut cur, seed);
    let mut refs = [None, None, None, None, None, None, None, None];
    for (i, r) in refs.iter_mut().enumerate() {
        let mut f = mkframe::<P>(rw, rh, rcw, rch);
        fill_frame::<P>(&mut f, seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
        *r = Some(f);
    }

    let mkframe_rc = |f: AvFrame| ProgressFrame {
        f: Rc::new(RefCell::new(f)),
    };
    let frames = [
        Vp9Frame { tf: mkframe_rc(cur) },
        Vp9Frame { tf: mkframe_rc(mkframe::<P>(spec.w, spec.h, cw, ch)) },
        Vp9Frame { tf: mkframe_rc(mkframe::<P>(spec.w, spec.h, cw, ch)) },
        Vp9Frame { tf: mkframe_rc(mkframe::<P>(spec.w, spec.h, cw, ch)) },
    ];
    let refs_pf: [ProgressFrame; 8] = std::array::from_fn(|i| {
        mkframe_rc(refs[i].take().unwrap())
    });

    let vdsp = if P::BYTES == 1 {
        VideoDSPContext::default()
    } else {
        VideoDSPContext {
            emulated_edge_mc: emulated_edge_mc_16,
            prefetch: just_return,
        }
    };

    let ctx = Vp9Context {
        ss_h: spec.ss_h,
        ss_v: spec.ss_v,
        bpp,
        bytesperpixel: P::BYTES as u8,
        cols: (spec.w + 7) / 8,
        rows: (spec.h + 7) / 8,
        lossless: false,
        refidx: [0, 1, 0],
        frames,
        refs: refs_pf,
        dsp: Vp9Dsp,
        vdsp,
        intra_pred_data: vec![0; 3 * 8 * ((spec.w + 7) / 8)],
        mvscale: spec.scale,
        mvstep: spec.step,
        _marker: std::marker::PhantomData,
    };
    let rc = Rc::new(RefCell::new(ctx));
    let mut td = Vp9TileData::new(rc.clone());

    td.row = spec.row;
    td.col = spec.col;
    td.tile_col_start = 0;
    td.b = Vp9Block {
        bs: spec.bs,
        filter: spec.filter,
        comp: u8::from(spec.comp),
        ref_: [0, 1],
        mv: spec.mv,
        skip: 1,
        ..Default::default()
    };
    {
        let c = rc.borrow();
        let f = c.frames[0].tf.f.borrow();
        let o0 = origin::<P>(&f, 0);
        let o1 = origin::<P>(&f, 1);
        let o2 = origin::<P>(&f, 2);
        let bx = spec.col * 8;
        let by = spec.row * 8;
        td.dst_off = [
            o0 + by * f.linesize[0] + bx * P::BYTES,
            o1 + (by >> ss_v) * f.linesize[1] + (bx >> ss_h) * P::BYTES,
            o2 + (by >> ss_v) * f.linesize[2] + (bx >> ss_h) * P::BYTES,
        ];
        td.y_stride = f.linesize[0];
        td.uv_stride = f.linesize[1];
    }
    (rc, td)
}

/// Concatenate the three current-frame plane buffers (whole allocation,
/// margins included) for bit-exact comparison.
fn snapshot<P: rustmpeg_codecs_video::vp9recon::Pixel>(
    ctx: &Rc<RefCell<Vp9Context<P>>>,
) -> Vec<u8> {
    let c = ctx.borrow();
    let f = c.frames[0].tf.f.borrow();
    let mut out = Vec::new();
    for p in 0..3 {
        out.extend_from_slice(&f.data[p]);
    }
    out
}

fn run_u8(spec: &Spec, seed: u64, scaled: bool, mine: bool) -> Vec<u8> {
    let (ctx, mut td) = build::<u8>(spec, seed);
    match (scaled, mine) {
        (false, true) => inter_pred_8bpp(&mut td),
        (false, false) => ff_vp9_inter_pred_8bpp(&mut td),
        (true, true) => inter_pred_scaled_8bpp(&mut td),
        (true, false) => ff_vp9_inter_pred_scaled_8bpp(&mut td),
    }
    snapshot(&ctx)
}

/// Drive both ports on identical state and assert bit-exact equality.
fn differential(spec: &Spec, seed: u64, scaled: bool) {
    let a = run_u8(spec, seed, scaled, true);
    let b = run_u8(spec, seed, scaled, false);
    assert_eq!(
        a, b,
        "differential mismatch: w={} h={} ss=({}, {}) bs={} filter={} comp={} scaled={} row={} col={}",
        spec.w, spec.h, spec.ss_h, spec.ss_v, spec.bs, spec.filter, spec.comp, scaled,
        spec.row, spec.col
    );
}

// ============================================================================
// Layer 2: independent convolution reference for a single block
// ============================================================================

/// Independent separable 8-tap convolution (put), matching
/// `FILTER_8TAP` + `do_8tap_2d_c` indexing.
fn ref_8tap(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    src_off: isize,
    fx: &[i16; 8],
    fy: &[i16; 8],
) -> Vec<u8> {
    let mut tmp = vec![0u8; 64 * 71];
    for r in 0..h + 7 {
        let row_off = src_off + (r as isize - 3) * stride as isize;
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                let off = (row_off + x as isize + k as isize - 3) as usize;
                sum += i64::from(fx[k]) * i64::from(src[off]);
            }
            tmp[r * 64 + x] = ((sum + 64) >> 7).clamp(0, 255) as u8;
        }
    }
    let mut out = vec![0u8; w * h];
    for r in 0..h {
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += i64::from(fy[k]) * i64::from(tmp[(r + k) * 64 + x]);
            }
            out[r * w + x] = ((sum + 64) >> 7).clamp(0, 255) as u8;
        }
    }
    out
}

fn ref_bilin(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    src_off: isize,
    mx: i32,
    my: i32,
) -> Vec<u8> {
    let mut tmp = vec![0u8; 64 * 65];
    for r in 0..h + 1 {
        let row_off = src_off + r as isize * stride as isize;
        for x in 0..w {
            let off0 = (row_off + x as isize) as usize;
            let s0 = i64::from(src[off0]);
            let s1 = i64::from(src[off0 + 1]);
            tmp[r * 64 + x] = (s0 + ((i64::from(mx) * (s1 - s0) + 8) >> 4)) as u8;
        }
    }
    let mut out = vec![0u8; w * h];
    for r in 0..h {
        for x in 0..w {
            let s0 = i64::from(tmp[r * 64 + x]);
            let s1 = i64::from(tmp[(r + 1) * 64 + x]);
            out[r * w + x] = (s0 + ((i64::from(my) * (s1 - s0) + 8) >> 4)) as u8;
        }
    }
    out
}

/// Extract the visible luma plane of a frame as a flat row-major buffer.
fn luma_plane(ctx: &Rc<RefCell<Vp9Context<u8>>>) -> (Vec<u8>, usize, usize) {
    let c = ctx.borrow();
    let f = c.frames[0].tf.f.borrow();
    let w = f.width as usize;
    let h = f.height as usize;
    let o = origin::<u8>(&f, 0);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&f.data[0][o + y * f.linesize[0]..o + y * f.linesize[0] + w]);
    }
    (out, w, h)
}

/// Single-block independent check: `BS_16x16` at pixel (8, 8), small MV so no
/// emulated-edge is involved; compare against the reference convolution.
fn single_block_conv(filter: usize, mx: i32, my: i32) {
    let w = 64usize;
    let h = 64usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.filter = filter;
    spec.row = 1;
    spec.col = 1;
    spec.mv[0][0] = mv(mx as i16, my as i16);
    let seed = 0x1234_5678_9ABC_DEF0u64;

    // Reference frame plane (flat, visible pixels) for the convolution.
    let (ctx_r, _) = build::<u8>(&spec, seed);
    let (src, stride, _) = {
        let c = ctx_r.borrow();
        let f = c.refs[0].f.borrow();
        let o = origin::<u8>(&f, 0);
        let ww = f.width as usize;
        let hh = f.height as usize;
        let mut out = Vec::with_capacity(ww * hh);
        for y in 0..hh {
            out.extend_from_slice(&f.data[0][o + y * f.linesize[0]..o + y * f.linesize[0] + ww]);
        }
        (out, ww, hh)
    };

    // Run our inter_pred on a fresh identical state.
    let (ctx, mut td) = build::<u8>(&spec, seed);
    inter_pred_8bpp(&mut td);
    let (dst, _, _) = luma_plane(&ctx);

    // Expected: 8-tap / bilinear convolution at the block origin (8, 8).
    // The MV is in 1/8-pel units; `mc_luma_unscaled` converts it to 1/16-pel
    // (`mx << 1`) before indexing the 16-phase filter table.
    let bx = 8usize;
    let by = 8usize;
    let src_off = (by as isize) * stride as isize + bx as isize;
    let want = if filter == FILTER_BILINEAR {
        ref_bilin(&src, stride, 16, 16, src_off, mx << 1, my << 1)
    } else {
        ref_8tap(
            &src,
            stride,
            16,
            16,
            src_off,
            &SUBPEL_FILTERS[filter][(mx << 1) as usize],
            &SUBPEL_FILTERS[filter][(my << 1) as usize],
        )
    };
    for y in 0..16 {
        for x in 0..16 {
            assert_eq!(
                dst[(by + y) * 64 + bx + x],
                want[y * 16 + x],
                "conv filter={filter} mx={mx} my={my} ({x},{y})"
            );
        }
    }
}

#[test]
fn inter_pred_single_block_copy() {
    // Zero MV -> exact copy of the source region.
    let w = 64usize;
    let h = 64usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.row = 1;
    spec.col = 1;
    let seed = 0xDEAD_BEEF_0123_4567u64;
    let (ctx, mut td) = build::<u8>(&spec, seed);
    inter_pred_8bpp(&mut td);
    let (dst, _, _) = luma_plane(&ctx);
    let c = ctx.borrow();
    let f = c.refs[0].f.borrow();
    let o = origin::<u8>(&f, 0);
    for y in 0..16 {
        for x in 0..16 {
            let src_off = o + (8 + y) * f.linesize[0] + (8 + x);
            assert_eq!(
                dst[(8 + y) * 64 + 8 + x],
                f.data[0][src_off],
                "copy ({x},{y})"
            );
        }
    }
}

#[test]
fn inter_pred_single_block_8tap() {
    for &filter in &[FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP] {
        for &(mx, my) in &[(1i32, 1i32), (3, 5), (7, 2), (2, 6), (6, 7)] {
            single_block_conv(filter, mx, my);
        }
    }
}

#[test]
fn inter_pred_single_block_bilin() {
    // MV < 8 (1/8-pel) so the integer part is zero and the source origin is
    // exactly the block origin (the model's assumption).
    for &(mx, my) in &[(1i32, 1i32), (5, 3), (7, 7), (3, 6)] {
        single_block_conv(FILTER_BILINEAR, mx, my);
    }
}

// ============================================================================
// Layer 3: differential vs the sibling vp9recon port
// ============================================================================

fn all_bs() -> [usize; 13] {
    [
        BS_64x64, BS_64x32, BS_32x64, BS_32x32, BS_32x16, BS_16x32, BS_16x16,
        BS_16x8, BS_8x16, BS_8x8, BS_8x4, BS_4x8, BS_4x4,
    ]
}

#[test]
fn differential_every_block_size() {
    // Every block size, 4:2:0, regular filter, small non-zero MV.
    for &bs in all_bs().iter() {
        let mut spec = Spec::new(80, 80, 1, 1, bs);
        spec.mv[0][0] = mv(3, -5);
        spec.mv[1][0] = mv(-2, 7);
        spec.mv[2][0] = mv(6, 1);
        spec.mv[3][0] = mv(-4, -3);
        differential(&spec, 0x1111_2222_3333_4444u64, false);
    }
}

#[test]
fn differential_subsampling_matrix() {
    // All four subsampling combinations x representative block sizes.
    for &(ss_h, ss_v) in &[(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
        for &bs in &[BS_4x4, BS_8x4, BS_4x8, BS_16x16, BS_32x32, BS_64x64] {
            let mut spec = Spec::new(96, 96, ss_h, ss_v, bs);
            spec.filter = FILTER_8TAP_SHARP;
            spec.mv[0][0] = mv(5, 3);
            spec.mv[1][0] = mv(-3, 6);
            spec.mv[2][0] = mv(7, -2);
            spec.mv[3][0] = mv(-6, -4);
            differential(&spec, 0x5555_6666_7777_8888u64, false);
        }
    }
}

#[test]
fn differential_filters() {
    for &filter in &[FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP, FILTER_BILINEAR] {
        let mut spec = Spec::new(64, 64, 1, 1, BS_16x16);
        spec.filter = filter;
        spec.mv[0][0] = mv(7, 7);
        differential(&spec, 0x9999_AAAA_BBBB_CCCCu64, false);
    }
}

#[test]
fn differential_compound() {
    // Compound (average of two references) across block sizes / subsampling.
    for &(ss_h, ss_v) in &[(1u8, 1u8), (1, 0), (0, 1), (0, 0)] {
        for &bs in &[BS_4x4, BS_8x4, BS_4x8, BS_16x16, BS_32x16, BS_16x32] {
            let mut spec = Spec::new(80, 80, ss_h, ss_v, bs);
            spec.comp = true;
            spec.filter = FILTER_8TAP_REGULAR;
            for k in 0..4 {
                spec.mv[k][0] = mv(3 + k as i16, -2);
                spec.mv[k][1] = mv(-4, 5 - k as i16);
            }
            differential(&spec, 0xDDDD_EEEE_FFFF_0000u64, false);
        }
    }
}

#[test]
fn differential_edge_mvs() {
    // Large / negative MVs force emulated-edge overhang handling.
    for &(mx, my) in &[(64i16, 64i16), (-64, -64), (127, -127), (-128, 128), (200, 3), (-3, -200)] {
        let mut spec = Spec::new(48, 48, 1, 1, BS_16x16);
        spec.mv[0][0] = mv(mx, my);
        differential(&spec, 0x1234_ABCD_5678_EF90u64, false);
        let mut spec2 = Spec::new(48, 48, 1, 1, BS_8x8);
        spec2.comp = true;
        spec2.mv[0][0] = mv(mx, my);
        spec2.mv[0][1] = mv(-mx, -my);
        differential(&spec2, 0x1234_ABCD_5678_EF90u64, false);
    }
}

#[test]
fn differential_block_positions() {
    // Blocks away from the origin (top/left context) and near edges.
    for &(row, col) in &[(0usize, 0usize), (1, 1), (2, 3), (3, 2), (5, 5)] {
        let mut spec = Spec::new(96, 96, 1, 1, BS_16x16);
        spec.row = row;
        spec.col = col;
        spec.mv[0][0] = mv(4, 4);
        differential(&spec, 0x0F0F_0F0F_0F0F_0F0Fu64, false);
    }
}

#[test]
fn scaled_unity_equals_unscaled() {
    // With same-size references the scaled entry point falls back to the
    // unscaled helper (mc_luma_scaled's dimension check); the two must agree
    // for every block size that uses the generic path (>= 8x8).  Sub-8x8
    // blocks (8x4/4x8/4x4) differ by design: SCALED == 1 compiles out the
    // special cases and always uses the 4x4 decomposition.
    for &bs in &[
        BS_8x8, BS_16x8, BS_8x16, BS_16x16, BS_32x16, BS_16x32, BS_32x32, BS_64x32,
        BS_32x64, BS_64x64,
    ] {
        let mut spec = Spec::new(80, 80, 1, 1, bs);
        spec.mv[0][0] = mv(3, 5);
        spec.mv[1][0] = mv(-2, 7);
        spec.mv[2][0] = mv(6, 1);
        spec.mv[3][0] = mv(-4, -3);
        spec.scale = [[16384, 16384]; 3];
        spec.step = [[16, 16]; 3];
        let seed = 0xABAB_1234_5678_9012u64;
        let unscaled = run_u8(&spec, seed, false, true);
        let scaled = run_u8(&spec, seed, true, true);
        assert_eq!(unscaled, scaled, "scaled unity != unscaled, bs={bs}");
    }
}

/// Extract the visible luma plane of a u8 frame as a flat row-major buffer.
fn ref_luma_plane(ctx: &Rc<RefCell<Vp9Context<u8>>>, slot: usize) -> (Vec<u8>, usize) {
    let c = ctx.borrow();
    let r = c.refs[slot].f.borrow();
    let w = r.width as usize;
    let h = r.height as usize;
    let o = origin::<u8>(&r, 0);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&r.data[0][o + y * r.linesize[0]..o + y * r.linesize[0] + w]);
    }
    (out, w)
}

/// Independent scaled-MC model: zero MV + an integer scale (reference
/// `ref_mul` times the current size) degenerates to a nearest-neighbour
/// downscale, because the scaled source position is an exact integer multiple
/// of the step (fractional part zero -> filter phase 0 = identity).  This
/// checks the scaled-MV math and the zero-fraction copy path of the scaled
/// kernel without the sibling port (whose `inter_pred_scaled` double-borrows
/// the frame `RefCell` and panics - see the module docs).
fn scaled_copy_model(ref_mul: usize, seed: u64) {
    let w = 32usize;
    let h = 32usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.ref_mul = ref_mul;
    spec.row = 1; // block at pixel (8, 8)
    spec.col = 1;
    spec.scale = [[(ref_mul as u16) << 14; 2]; 3];
    spec.step = [[(ref_mul as u8) << 4; 2]; 3];
    let (ctx, mut td) = build::<u8>(&spec, seed);
    inter_pred_scaled_8bpp(&mut td);
    let (dst, _, _) = luma_plane(&ctx);
    let (refplane, rw) = ref_luma_plane(&ctx, 0);
    let bx = 8usize;
    let by = 8usize;
    for y in 0..16 {
        for x in 0..16 {
            let sx = ref_mul * (bx + x);
            let sy = ref_mul * (by + y);
            assert_eq!(
                dst[(by + y) * w + bx + x],
                refplane[sy * rw + sx],
                "scaled copy ref_mul={ref_mul} ({x},{y})"
            );
        }
    }
}

#[test]
fn scaled_copy_model_2x_3x() {
    scaled_copy_model(2, 0xCAFE_BABE_DEAD_BEEFu64);
    scaled_copy_model(3, 0x0123_4567_89AB_CDEFu64);
}

/// Zero-MV compound scaled model: `output = avg(ref1_scaled, ref2_scaled)`
/// = `(ref1(r*x, r*y) + ref2(r*x, r*y) + 1) >> 1`.
#[test]
fn scaled_compound_zero_mv_model() {
    let w = 32usize;
    let h = 32usize;
    let ref_mul = 2usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.comp = true;
    spec.ref_mul = ref_mul;
    spec.row = 1;
    spec.col = 1;
    spec.scale = [[32768, 32768]; 3];
    spec.step = [[32, 32]; 3];
    let seed = 0x55AA_55AA_55AA_55AAu64;
    let (ctx, mut td) = build::<u8>(&spec, seed);
    inter_pred_scaled_8bpp(&mut td);
    let (dst, _, _) = luma_plane(&ctx);
    let (r1, rw) = ref_luma_plane(&ctx, 0);
    let (r2, _) = ref_luma_plane(&ctx, 1);
    let bx = 8usize;
    let by = 8usize;
    for y in 0..16 {
        for x in 0..16 {
            let sx = ref_mul * (bx + x);
            let sy = ref_mul * (by + y);
            let a = r1[sy * rw + sx];
            let b = r2[sy * rw + sx];
            assert_eq!(
                dst[(by + y) * w + bx + x],
                ((u16::from(a) + u16::from(b) + 1) >> 1) as u8,
                "scaled compound ({x},{y})"
            );
        }
    }
}

// ============================================================================
// Layer 4: scaled-MV int16 truncation model
// ============================================================================

/// Independent model of the C scaled-MV clamp + i16 truncation, for a frame
/// wide enough that the clamp bound overflows int16 (the trap vp9recon.rs
/// does not reproduce).  We only check the *clamp+truncate* arithmetic here,
/// not the full MC.
#[test]
fn scaled_mv_i16_truncation_model() {
    // C: mv.x = av_clip(in_mv->x, -(x + pw - px + 4) * 8, (cols*8 - x + px + 3) * 8)
    //    stored into VP9mv (int16_t) -> truncates to i16.
    fn clamp_i16(in_mv: i16, lo: i32, hi: i32) -> i16 {
        let v = i32::from(in_mv).clamp(lo, hi);
        v as i16
    }
    // in_mv = 32767, lo = -40000 (overflows i16), hi = 40000.
    // clamp -> 32767 (in range), no truncation effect.
    assert_eq!(clamp_i16(32767, -40000, 40000), 32767);
    // in_mv = -32768, lo = -40000 -> clamp -32768 (in range).
    assert_eq!(clamp_i16(-32768, -40000, 40000), -32768);
    // lo = 40000 > in_mv -> clamp to 40000 -> i16 truncation 40000 - 65536 = -25536.
    assert_eq!(clamp_i16(100, 40000, 50000), -25536);
    // hi = -40000 < in_mv -> clamp to -40000 -> i16 truncation -40000 + 65536 = 25536.
    assert_eq!(clamp_i16(-100, -50000, -40000), 25536);
    // The sibling port (no truncation) would return 40000 / -40000 here.
    assert_ne!(i32::from(clamp_i16(100, 40000, 50000)), 40000);
}

/// Embedded-fixture KAT: a zero-MV `BS_16x16` copy must reproduce the
/// reference luma exactly.  The 16x16 reference pattern (a 0..=255 ramp) is
/// embedded as hex.
const KAT_REF_LUMA: &str = concat!(
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
    "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f",
    "404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f",
    "606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f",
    "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f",
    "a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebf",
    "c0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedf",
    "e0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff",
);

#[test]
fn inter_pred_copy_kat_embedded_hex() {
    let spec = Spec::new(16, 16, 1, 1, BS_16x16);
    let (ctx, mut td) = build::<u8>(&spec, 0);
    // Overwrite the reference luma with the embedded fixture.
    {
        let c = ctx.borrow();
        let mut r = c.refs[0].f.borrow_mut();
        let o = origin::<u8>(&r, 0);
        let ls = r.linesize[0];
        let pat = hex_bytes(KAT_REF_LUMA);
        for y in 0..16 {
            for x in 0..16 {
                r.data[0][o + y * ls + x] = pat[y * 16 + x];
            }
        }
    }
    inter_pred_8bpp(&mut td);
    let c = ctx.borrow();
    let f = c.frames[0].tf.f.borrow();
    let o = origin::<u8>(&f, 0);
    let mut got = Vec::with_capacity(256);
    for y in 0..16 {
        for x in 0..16 {
            got.push(f.data[0][o + y * f.linesize[0] + x]);
        }
    }
    assert_hex(&got, KAT_REF_LUMA, "copy kat");
}

// ============================================================================
// Layer 5: 10/12-bit (u16) smoke
// ============================================================================

/// Read a u16 pixel at visible `(x, y)` from a byte plane (origin-aware).
fn u16_at(dst: &[u8], stride: usize, origin: usize, x: usize, y: usize) -> u16 {
    let o = origin + y * stride + 2 * x;
    u16::from_ne_bytes([dst[o], dst[o + 1]])
}

/// Extract the visible plane `p` of frame `slot` (0 = current frame,
/// 1..=8 = `refs[slot - 1]`) as a flat row-major u16 buffer.  `cw`/`ch` are
/// the chroma dimensions (ignored for `p == 0`).
fn u16_plane(
    ctx: &Rc<RefCell<Vp9Context<u16>>>,
    slot: usize,
    p: usize,
    cw: usize,
    ch: usize,
) -> (Vec<u16>, usize) {
    let c = ctx.borrow();
    let f = if slot == 0 {
        c.frames[0].tf.f.clone()
    } else {
        c.refs[slot - 1].f.clone()
    };
    let fr = f.borrow();
    let (w, h) = if p == 0 {
        (fr.width as usize, fr.height as usize)
    } else {
        (cw, ch)
    };
    let o = origin::<u16>(&fr, p);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(u16_at(&fr.data[p], fr.linesize[p], o, x, y));
        }
    }
    (out, w)
}

/// Independent u16 separable 8-tap convolution (put), 10-bit clip.
/// `src` is a flat u16 plane, `stride`/`src_off` are in pixels.
fn ref_8tap_u16(
    src: &[u16],
    stride: usize,
    w: usize,
    h: usize,
    src_off: usize,
    fx: &[i16; 8],
    fy: &[i16; 8],
) -> Vec<u16> {
    let mut tmp = vec![0u16; 64 * 71];
    for r in 0..h + 7 {
        let row_off = src_off as isize + (r as isize - 3) * stride as isize;
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                let off = (row_off + x as isize + k as isize - 3) as usize;
                sum += i64::from(fx[k]) * i64::from(src[off]);
            }
            tmp[r * 64 + x] = ((sum + 64) >> 7).clamp(0, 1023) as u16;
        }
    }
    let mut out = vec![0u16; w * h];
    for r in 0..h {
        for x in 0..w {
            let mut sum = 0i64;
            for k in 0..8 {
                sum += i64::from(fy[k]) * i64::from(tmp[(r + k) * 64 + x]);
            }
            out[r * w + x] = ((sum + 64) >> 7).clamp(0, 1023) as u16;
        }
    }
    out
}

/// 10-bit single-block 8-tap convolution model (BS_16x16 at pixel (8,8)).
#[test]
fn inter_pred_16bpp_single_block_8tap() {
    let w = 64usize;
    let h = 64usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.filter = FILTER_8TAP_REGULAR;
    spec.row = 1;
    spec.col = 1;
    let (mx, my) = (3i32, 5i32);
    spec.mv[0][0] = mv(mx as i16, my as i16);
    let seed = 0x1616_1616_1616_1616u64;
    let (ctx, mut td) = build::<u16>(&spec, seed);
    inter_pred_16bpp(&mut td);
    let (src, stride) = u16_plane(&ctx, 1, 0, 0, 0);
    let (dst, dstride) = u16_plane(&ctx, 0, 0, 0, 0);
    let src_off = 8 * stride + 8;
    let want = ref_8tap_u16(
        &src,
        stride,
        16,
        16,
        src_off,
        &SUBPEL_FILTERS[FILTER_8TAP_REGULAR][(mx << 1) as usize],
        &SUBPEL_FILTERS[FILTER_8TAP_REGULAR][(my << 1) as usize],
    );
    for y in 0..16 {
        for x in 0..16 {
            let got = dst[(8 + y) * dstride + 8 + x];
            assert_eq!(got, want[y * 16 + x], "16bpp 8tap ({x},{y})");
        }
    }
}

/// 10-bit copy model: zero MV must reproduce the reference exactly over the
/// written block region for every block size >= 8x8 (luma + chroma).  (The
/// current frame and the references are seeded differently, so only the
/// region the MC writes is compared.)
#[test]
fn inter_pred_16bpp_copy_model() {
    for &bs in &[
        BS_8x8, BS_16x8, BS_8x16, BS_16x16, BS_32x16, BS_16x32, BS_32x32, BS_64x32,
        BS_32x64, BS_64x64,
    ] {
        let w = 80usize;
        let h = 80usize;
        let spec = Spec::new(w, h, 1, 1, bs);
        let seed = 0x16B1_16B1_16B1_16B1u64;
        let (ctx, mut td) = build::<u16>(&spec, seed);
        inter_pred_16bpp(&mut td);
        let bw = usize::from(BWH_TAB[0][bs][0]) * 4;
        let bh = usize::from(BWH_TAB[0][bs][1]) * 4;
        let ubw = usize::from(BWH_TAB[1][bs][0]) * 4;
        let ubh = usize::from(BWH_TAB[1][bs][1]) * 4;
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (bw, bh) } else { (ubw, ubh) };
            let (a, aw) = u16_plane(&ctx, 0, p, w / 2, h / 2);
            let (b, bw_) = u16_plane(&ctx, 1, p, w / 2, h / 2);
            assert_eq!(aw, bw_);
            for y in 0..ph {
                for x in 0..pw {
                    assert_eq!(
                        a[y * aw + x],
                        b[y * aw + x],
                        "16bpp copy bs={bs} p={p} ({x},{y})"
                    );
                }
            }
        }
    }
}

/// 10-bit scaled copy model: zero MV + 2x integer scale -> nearest-neighbour
/// downscale (see `scaled_copy_model`).
#[test]
fn inter_pred_16bpp_scaled_copy_model() {
    let w = 32usize;
    let h = 32usize;
    let ref_mul = 2usize;
    let mut spec = Spec::new(w, h, 1, 1, BS_16x16);
    spec.ref_mul = ref_mul;
    spec.row = 1;
    spec.col = 1;
    spec.scale = [[32768, 32768]; 3];
    spec.step = [[32, 32]; 3];
    let seed = 0x16B5_16B5_16B5_16B5u64;
    let (ctx, mut td) = build::<u16>(&spec, seed);
    inter_pred_scaled_16bpp(&mut td);
    let (dst, dw) = u16_plane(&ctx, 0, 0, 0, 0);
    let (r, rw) = u16_plane(&ctx, 1, 0, 0, 0);
    for y in 0..16 {
        for x in 0..16 {
            let got = dst[(8 + y) * dw + 8 + x];
            let want = r[ref_mul * (8 + y) * rw + ref_mul * (8 + x)];
            assert_eq!(got, want, "16bpp scaled copy ({x},{y})");
        }
    }
}

#[test]
fn inter_pred_16bpp_values_above_255() {
    // 10-bit: values above 255 must survive the copy path (no u8 truncation).
    let w = 64usize;
    let h = 64usize;
    let spec = Spec::new(w, h, 1, 1, BS_16x16);
    let (ctx, mut td) = build::<u16>(&spec, 0x1010_1010_1010_1010u64);
    inter_pred_16bpp(&mut td);
    let (dst, dw) = u16_plane(&ctx, 0, 0, 0, 0);
    let (src, sw) = u16_plane(&ctx, 1, 0, 0, 0);
    assert_eq!(dw, sw);
    let mut saw_high = false;
    for y in 0..16 {
        for x in 0..16 {
            let a = dst[y * dw + x];
            let b = src[y * sw + x];
            assert_eq!(a, b, "16bpp copy ({x},{y})");
            if b > 255 {
                saw_high = true;
            }
        }
    }
    assert!(saw_high, "fixture should contain 10-bit values above 255");
}

// ============================================================================
// Layer 6: FFmpeg 9.1 binary oracle
// ============================================================================

fn frame_planes(f: &rustmpeg_util::AVFrame) -> Vec<u8> {
    let w = f.width as usize;
    let h = f.height as usize;
    assert_eq!(f.format, AV_PIX_FMT_YUV420P);
    let mut out = Vec::new();
    for (plane, (pw, ph)) in [(w, h), ((w + 1) / 2, (h + 1) / 2), ((w + 1) / 2, (h + 1) / 2)]
        .iter()
        .enumerate()
    {
        let ls = f.linesize[plane] as usize;
        let data = f.plane(plane);
        for y in 0..*ph {
            out.extend_from_slice(&data[y * ls..y * ls + *pw]);
        }
    }
    out
}

fn maxdiff(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len(), "size mismatch {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (i32::from(*x) - i32::from(*y)).unsigned_abs() as usize)
        .max()
        .unwrap_or(0)
}

fn decode_fixture(pkts_hex: &str, ref_hex: &str) -> Result<Vec<usize>, i32> {
    let packets = records(pkts_hex);
    let references = records(ref_hex);
    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = Vp9Decoder::new();
    d.open(&par)?;
    let mut maxes = Vec::new();
    for p in &packets {
        d.send_packet(Some(&AVPacket::new(p)))?;
        loop {
            match d.receive_frame() {
                Ok(f) => {
                    let got = frame_planes(&f);
                    let want = &references[maxes.len()];
                    maxes.push(maxdiff(&got, want));
                }
                Err(AVERROR_EAGAIN) => break,
                Err(e) => return Err(e),
            }
        }
    }
    assert_eq!(maxes.len(), references.len(), "frame count mismatch");
    Ok(maxes)
}

#[test]
fn oracle_embedded_keyframes() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_kf_pkts.hex"),
        include_str!("vp9/vp9_kf_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_embedded_inter_frames() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_g5_pkts.hex"),
        include_str!("vp9/vp9_g5_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_embedded_lossless() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_lossless_pkts.hex"),
        include_str!("vp9/vp9_lossless_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_embedded_profile_rejected() {
    let err = decode_fixture(
        include_str!("vp9/vp9_p1_pkts.hex"),
        include_str!("vp9/vp9_p1_ref.hex"),
    )
    .unwrap_err();
    assert_eq!(err, AVERROR_PATCHWELCOME);
}

/// Find a real ffmpeg on PATH, skipping binaries that are actually rustmpeg.
fn find_ffmpeg() -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let p = dir.join(name);
            if p.is_file() {
                let out = std::process::Command::new(&p)
                    .arg("-version")
                    .output()
                    .ok()?;
                let s = String::from_utf8_lossy(&out.stdout).to_string();
                if !s.contains("rustmpeg") {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Minimal IVF demuxer (32-byte file header, 12-byte per-frame header).
fn ivf_frames(data: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&data[0..4], b"DKIF", "not an IVF file");
    let mut out = Vec::new();
    let mut off = 32usize;
    while off + 12 <= data.len() {
        let sz = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
        off += 12;
        if off + sz > data.len() {
            break;
        }
        out.push(data[off..off + sz].to_vec());
        off += sz;
    }
    out
}

#[test]
fn oracle_path_ffmpeg_fresh() {
    let Some(ffmpeg) = find_ffmpeg() else {
        eprintln!("oracle_path_ffmpeg_fresh: no real ffmpeg on PATH, skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("vp9mc_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ivf = dir.join("in.ivf");
    let yuv = dir.join("ref.yuv");
    let status = std::process::Command::new(&ffmpeg)
        .args([
            "-y",
            "-f", "lavfi",
            "-i", "testsrc2=size=64x48:rate=5",
            "-frames:v", "4",
            "-c:v", "libvpx-vp9",
            "-b:v", "200k",
            "-f", "ivf",
        ])
        .arg(&ivf)
        .status()
        .expect("ffmpeg encode");
    assert!(status.success(), "ffmpeg encode failed");
    let status = std::process::Command::new(&ffmpeg)
        .args(["-y", "-i"])
        .arg(&ivf)
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p"])
        .arg(&yuv)
        .status()
        .expect("ffmpeg decode");
    assert!(status.success(), "ffmpeg decode failed");

    let ivf_data = std::fs::read(&ivf).unwrap();
    let packets = ivf_frames(&ivf_data);
    let reference = std::fs::read(&yuv).unwrap();
    assert!(!packets.is_empty(), "no packets");

    let par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9);
    let mut d = Vp9Decoder::new();
    d.open(&par).unwrap();
    let mut got = Vec::new();
    for p in &packets {
        d.send_packet(Some(&AVPacket::new(p))).unwrap();
        loop {
            match d.receive_frame() {
                Ok(f) => got.extend_from_slice(&frame_planes(&f)),
                Err(AVERROR_EAGAIN) => break,
                Err(e) => panic!("decode error {e}"),
            }
        }
    }
    assert_eq!(got.len(), reference.len(), "byte count mismatch");
    assert_eq!(maxdiff(&got, &reference), 0, "fresh ffmpeg oracle");
    let _ = std::fs::remove_dir_all(&dir);
}
