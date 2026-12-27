//! VP9 reconstruction (`libavcodec/vp9recon.c`) oracle tests.
//!
//! Two layers:
//!
//! 1. **Direct KAT / differential tests** of the ported reconstruction and
//!    DSP kernels (`rustmpeg_codecs_video::vp9recon::*`): every intra
//!    predictor at 4x4 (hand-computed expected bytes), the DC-only inverse
//!    transform fast path for all transform sizes, motion compensation
//!    (copy/avg, 8-tap smooth/regular/sharp, bilinear, scaled) against an
//!    independent reference convolution, and end-to-end `intra_recon` /
//!    `inter_recon` on synthetic frames.
//!
//! 2. **FFmpeg 9.1 oracle**: the crate's full VP9 decoder (which shares the
//!    reconstruction semantics) is run on embedded, FFmpeg-generated VP9
//!    fixtures and compared pixel-exact against the reference decode.  A
//!    second test walks `PATH` for a real `ffmpeg`/`ffprobe` (skipping any
//!    binary whose `-version` mentions `rustmpeg`), encodes a fresh stream
//!    and compares.  Tests never *require* the binary: they fall back to the
//!    embedded fixtures when it is absent.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_VP9};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder as _, AVERROR_EAGAIN};
use rustmpeg_codecs_video::vp9::Vp9Decoder;
use rustmpeg_codecs_video::vp9recon::{
    ff_vp9_inter_recon_8bpp, ff_vp9_intra_recon_8bpp, AvFrame, BS_32x32,
    BS_64x64, DC_127_PRED, DC_128_PRED, DC_129_PRED,
    DC_PRED, DIAG_DOWN_LEFT_PRED, DIAG_DOWN_RIGHT_PRED, FILTER_8TAP_REGULAR,
    FILTER_8TAP_SHARP, FILTER_8TAP_SMOOTH, FILTER_BILINEAR, HOR_DOWN_PRED, HOR_PRED,
    HOR_UP_PRED, LEFT_DC_PRED, SUBPEL_FILTERS, TM_VP8_PRED, TOP_DC_PRED, TX_4X4,
    TX_8X8, TX_16X16, TX_32X32, TxfmType, Vp9Block, Vp9Context, Vp9Dsp, Vp9Frame,
    Vp9Mv, Vp9TileData, VERT_LEFT_PRED, VERT_PRED, VERT_RIGHT_PRED,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVPacket, AVERROR_PATCHWELCOME};
use std::cell::RefCell;
use std::rc::Rc;

// ============================================================================
// Helpers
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

/// Build the C `a_buf` (96 bytes): `top[-1]` at byte 31, `top[i]` at 32+i.
fn a_buf(top: &[u8], tl: u8) -> [u8; 96] {
    let mut a = [0u8; 96];
    a[31] = tl;
    for (i, v) in top.iter().enumerate() {
        a[32 + i] = *v;
    }
    a
}

fn left_buf(left: &[u8]) -> [u8; 64] {
    let mut l = [0u8; 64];
    l[..left.len()].copy_from_slice(left);
    l
}

fn run_intra(mode: u8, tx: usize, top: &[u8], tl: u8, left: &[u8]) -> [u8; 16] {
    let mut dst = [0u8; 16];
    let a = a_buf(top, tl);
    let l = left_buf(left);
    Vp9Dsp.intra_pred::<u8>(
        8,
        tx,
        mode,
        &mut dst,
        4,
        &l,
        &a,
    );
    dst
}

fn assert_hex(got: &[u8], want: &str, msg: &str) {
    let want = hex_bytes(want);
    assert_eq!(got, &want[..], "{msg}: got {:02x?}, want {want:02x?}", got);
}

// ============================================================================
// Intra predictors: 4x4 known-answer tests (hand-computed from vp9dsp_template.c)
// ============================================================================

const KAT_LEFT: [u8; 4] = [10, 20, 30, 40];
const KAT_TOP: [u8; 8] = [50, 60, 70, 80, 90, 100, 110, 120];
const KAT_TL: u8 = 5;

#[test]
fn intra_pred_4x4_vert() {
    assert_hex(
        &run_intra(VERT_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "323c4650323c4650323c4650323c4650",
        "vert",
    );
}

#[test]
fn intra_pred_4x4_hor() {
    assert_hex(
        &run_intra(HOR_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "282828281e1e1e1e141414140a0a0a0a",
        "hor",
    );
}

#[test]
fn intra_pred_4x4_dc() {
    assert_hex(
        &run_intra(DC_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d",
        "dc",
    );
}

#[test]
fn intra_pred_4x4_tm() {
    assert_hex(
        &run_intra(TM_VP8_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "555f69734b555f69414b555f37414b55",
        "tm",
    );
}

#[test]
fn intra_pred_4x4_diag_downleft() {
    assert_hex(
        &run_intra(DIAG_DOWN_LEFT_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "3c46505a46505a64505a646e5a646e78",
        "diag_downleft",
    );
}

#[test]
fn intra_pred_4x4_diag_downright() {
    assert_hex(
        &run_intra(DIAG_DOWN_RIGHT_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "19293c461d19293c1e1d1929141e1d19",
        "diag_downright",
    );
}

#[test]
fn intra_pred_4x4_vert_right() {
    assert_hex(
        &run_intra(VERT_RIGHT_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "1c37414b19293c461d1c37411e19293c",
        "vert_right",
    );
}

#[test]
fn intra_pred_4x4_hor_down() {
    assert_hex(
        &run_intra(HOR_DOWN_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "1719293c231d1719191e231d0f14191e",
        "hor_down",
    );
}

#[test]
fn intra_pred_4x4_vert_left() {
    assert_hex(
        &run_intra(VERT_LEFT_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "37414b553c46505a414b555f46505a64",
        "vert_left",
    );
}

#[test]
fn intra_pred_4x4_hor_up() {
    assert_hex(
        &run_intra(HOR_UP_PRED, TX_4X4, &KAT_TOP, KAT_TL, &KAT_LEFT),
        "0f14191e191e23262326282828282828",
        "hor_up",
    );
}

#[test]
fn intra_pred_4x4_dc_variants() {
    // LEFT_DC / TOP_DC / DC_128 / DC_127 / DC_129 are reachable through the
    // mode conversion at tile edges; exercise the kernels directly.
    let a = a_buf(&KAT_TOP, KAT_TL);
    let l = left_buf(&KAT_LEFT);
    let mut dst = [0u8; 16];
    Vp9Dsp.intra_pred::<u8>(8, TX_4X4, LEFT_DC_PRED, &mut dst, 4, &l, &a);
    assert_hex(&dst, "19191919191919191919191919191919", "left_dc");
    Vp9Dsp.intra_pred::<u8>(8, TX_4X4, TOP_DC_PRED, &mut dst, 4, &l, &a);
    assert_hex(&dst, "41414141414141414141414141414141", "top_dc");
    Vp9Dsp.intra_pred::<u8>(8, TX_4X4, DC_128_PRED, &mut dst, 4, &l, &a);
    assert_hex(&dst, "80808080808080808080808080808080", "dc128");
    Vp9Dsp.intra_pred::<u8>(8, TX_4X4, DC_127_PRED, &mut dst, 4, &l, &a);
    assert_hex(&dst, "7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f", "dc127");
    Vp9Dsp.intra_pred::<u8>(8, TX_4X4, DC_129_PRED, &mut dst, 4, &l, &a);
    assert_hex(&dst, "81818181818181818181818181818181", "dc129");
}

/// The generic (non-4x4-special-cased) predictors at 8x8: verify the
/// defining properties on a deterministic ramp.
#[test]
fn intra_pred_8x8_properties() {
    let top: Vec<u8> = (0..32).map(|i| (i * 7 + 3) as u8).collect();
    let left: Vec<u8> = (0..8).map(|i| (i * 11 + 5) as u8).collect();
    let a = a_buf(&top, 9);
    let l = left_buf(&left);

    let mut dst = vec![0u8; 8 * 8];
    Vp9Dsp.intra_pred::<u8>(8, TX_8X8, VERT_PRED, &mut dst, 8, &l, &a);
    for y in 0..8 {
        assert_eq!(&dst[y * 8..y * 8 + 8], &top[..8], "vert row {y}");
    }

    Vp9Dsp.intra_pred::<u8>(8, TX_8X8, HOR_PRED, &mut dst, 8, &l, &a);
    for y in 0..8 {
        assert!(dst[y * 8..y * 8 + 8].iter().all(|v| *v == left[7 - y]), "hor row {y}");
    }

    // DC = (sum(left) + sum(top) + 8) >> 4
    let sum: u32 = left.iter().map(|v| u32::from(*v)).sum::<u32>()
        + top[..8].iter().map(|v| u32::from(*v)).sum::<u32>();
    let dc = ((sum + 8) >> 4) as u8;
    Vp9Dsp.intra_pred::<u8>(8, TX_8X8, DC_PRED, &mut dst, 8, &l, &a);
    assert!(dst.iter().all(|v| *v == dc), "dc");

    // TM: dst[y][x] = clip(top[x] + left[7-y] - tl)
    Vp9Dsp.intra_pred::<u8>(8, TX_8X8, TM_VP8_PRED, &mut dst, 8, &l, &a);
    for y in 0..8 {
        for x in 0..8 {
            let want = (i32::from(top[x]) + i32::from(left[7 - y]) - 9).clamp(0, 255) as u8;
            assert_eq!(dst[y * 8 + x], want, "tm ({x},{y})");
        }
    }
}

/// 16x16 / 32x32 DC and vert: the average/copy properties must hold.
#[test]
fn intra_pred_large_dc_vert() {
    for &(tx, size) in &[(TX_16X16, 16usize), (TX_32X32, 32usize)] {
        let top: Vec<u8> = (0..size).map(|i| (i * 3 + 1) as u8).collect();
        let left: Vec<u8> = (0..size).map(|i| (i * 5 + 2) as u8).collect();
        let a = a_buf(&top, 0);
        let l = left_buf(&left);
        let mut dst = vec![0u8; size * size];
        Vp9Dsp.intra_pred::<u8>(8, tx, VERT_PRED, &mut dst, size, &l, &a);
        for y in 0..size {
            assert_eq!(&dst[y * size..y * size + size], &top[..size], "vert {size}");
        }
        let sum: u32 = left.iter().map(|v| u32::from(*v)).sum::<u32>()
            + top.iter().map(|v| u32::from(*v)).sum::<u32>();
        let dc = ((sum + size as u32) >> (size.trailing_zeros() + 1)) as u8;
        Vp9Dsp.intra_pred::<u8>(8, tx, DC_PRED, &mut dst, size, &l, &a);
        assert!(dst.iter().all(|v| *v == dc), "dc {size}");
    }
}

// ============================================================================
// Inverse transforms: DC-only fast path (`has_dconly && eob == 1`)
// ============================================================================

fn itxfm_dc(tx: usize, block0: i16) -> Vec<u8> {
    let size = 4 << tx;
    let mut dst = vec![0u8; size * size];
    let mut block = vec![0u8; 64 * 64 * 2];
    block[0..2].copy_from_slice(&block0.to_ne_bytes());
    Vp9Dsp.itxfm_add::<u8>(
        8,
        tx,
        TxfmType::DctDct,
        &mut dst,
        size,
        &mut block,
        0,
        1,
    );
    dst
}

#[test]
fn itxfm_dc_only_kat() {
    // t = ((block0 * 11585 + 8192) >> 14) * 11585 + 8192) >> 14
    // add = (t + (1 << (bits-1))) >> bits, bits = 4/5/6 for 4/8/16/32.
    for &(tx, bits) in &[(TX_4X4, 4u32), (TX_8X8, 5), (TX_16X16, 6), (TX_32X32, 6)] {
        let block0: i16 = 100;
        let t = (((i32::from(block0) * 11585 + (1 << 13)) >> 14) * 11585 + (1 << 13)) >> 14;
        let add = (t + (1 << (bits - 1))) >> bits;
        let dst = itxfm_dc(tx, block0);
        let size = 4 << tx;
        for y in 0..size {
            for x in 0..size {
                assert_eq!(dst[y * size + x], add as u8, "dc-only tx={tx} ({x},{y})");
            }
        }
    }
}

#[test]
fn itxfm_dc_only_negative() {
    // Negative DC: arithmetic shift, clip at 0.
    let dst = itxfm_dc(TX_4X4, -100);
    assert!(dst[..16].iter().all(|v| *v == 0), "negative dc clips to 0");
}

#[test]
fn itxfm_wht_dc() {
    // Lossless WHT (tx index 4) with a DC-only block: full iwht4 path.
    // Hand-computed from iwht4_1d: pass0 column [100,0,0,0] -> [13,12,12,12],
    // pass1 columns [13,0,0,0] / [12,0,0,0] -> [7,6,6,6] / [6,6,6,6].
    let mut dst = [0u8; 16];
    let mut block = vec![0u8; 64 * 64 * 2];
    block[0..2].copy_from_slice(&100i16.to_ne_bytes());
    Vp9Dsp.itxfm_add::<u8>(8, 4, TxfmType::DctDct, &mut dst, 4, &mut block, 0, 1);
    assert_hex(
        &dst,
        "07060606060606060606060606060606",
        "wht dc",
    );
}

// ============================================================================
// Motion compensation
// ============================================================================

/// Independent reference: separable 8-tap convolution (put), matching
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

/// A deterministic non-linear source pattern (exercises the filter taps).
fn mc_source() -> (Vec<u8>, usize, isize) {
    let stride = 96usize;
    let mut src = vec![0u8; stride * 96];
    for y in 0..96 {
        for x in 0..96 {
            src[y * stride + x] = (((x as u32 * 37 + y as u32 * 11 + (x * y) as u32) % 251) as u8)
                .wrapping_mul(3)
                .wrapping_add((x ^ y) as u8);
        }
    }
    (src, stride, (8 * stride + 8) as isize)
}

#[test]
fn mc_copy_avg_kat() {
    let (src, stride, off) = mc_source();
    let w = 16;
    let h = 16;
    let mut dst = vec![0u8; w * h];
    Vp9Dsp.mc::<u8>(8, w, FILTER_8TAP_REGULAR, false, &mut dst, w, &src, off, stride, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            assert_eq!(dst[y * w + x], src[(off as usize) + y * stride + x], "copy");
        }
    }
    // avg: (dst + src + 1) >> 1
    let mut dst2 = vec![10u8; w * h];
    Vp9Dsp.mc::<u8>(8, w, FILTER_8TAP_REGULAR, true, &mut dst2, w, &src, off, stride, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let s = i32::from(src[(off as usize) + y * stride + x]);
            assert_eq!(dst2[y * w + x], ((10 + s + 1) >> 1) as u8, "avg");
        }
    }
}

#[test]
fn mc_8tap_differential() {
    let (src, stride, off) = mc_source();
    let w = 8;
    let h = 8;
    for &filter in &[FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP] {
        for &(mx, my) in &[(0i32, 1i32), (1, 0), (1, 1), (3, 5), (7, 7), (2, 6)] {
            let mut dst = vec![0u8; w * h];
            Vp9Dsp.mc::<u8>(
                8, w, filter, false, &mut dst, w, &src, off, stride, h, mx, my,
            );
            let want = ref_8tap(
                &src,
                stride,
                w,
                h,
                off,
                &SUBPEL_FILTERS[filter][mx as usize],
                &SUBPEL_FILTERS[filter][my as usize],
            );
            assert_eq!(dst, want, "8tap filter={filter} mx={mx} my={my}");
        }
    }
}

#[test]
fn mc_8tap_avg_differential() {
    let (src, stride, off) = mc_source();
    let w = 8;
    let h = 8;
    let filter = FILTER_8TAP_REGULAR;
    for &(mx, my) in &[(1i32, 1i32), (4, 2), (7, 3)] {
        let mut dst = vec![77u8; w * h];
        Vp9Dsp.mc::<u8>(8, w, filter, true, &mut dst, w, &src, off, stride, h, mx, my);
        let want = ref_8tap(
            &src,
            stride,
            w,
            h,
            off,
            &SUBPEL_FILTERS[filter][mx as usize],
            &SUBPEL_FILTERS[filter][my as usize],
        );
        for i in 0..w * h {
            assert_eq!(dst[i], ((77 + i32::from(want[i]) + 1) >> 1) as u8, "avg {i}");
        }
    }
}

#[test]
fn mc_bilin_differential() {
    let (src, stride, off) = mc_source();
    let w = 8;
    let h = 8;
    for &(mx, my) in &[(0i32, 1i32), (1, 0), (1, 1), (5, 3), (15, 15)] {
        let mut dst = vec![0u8; w * h];
        Vp9Dsp.mc::<u8>(
            8, w, FILTER_BILINEAR, false, &mut dst, w, &src, off, stride, h, mx, my,
        );
        let want = ref_bilin(&src, stride, w, h, off, mx, my);
        assert_eq!(dst, want, "bilin mx={mx} my={my}");
    }
}

/// Scaled MC: the scaled 8-tap with dx=dy=16 (1:1) must equal the unscaled
/// 8-tap (the per-column/row fractional step is zero).
#[test]
fn mc_scaled_unity_differential() {
    let (src, stride, off) = mc_source();
    let w = 8;
    let h = 8;
    for &filter in &[FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP] {
        for &(mx, my) in &[(1i32, 1i32), (3, 5), (7, 2)] {
            let mut dst = vec![0u8; w * h];
            Vp9Dsp.smc::<u8>(
                8, w, filter, false, &mut dst, w, &src, off, stride, h, mx, my, 16, 16,
            );
            let want = ref_8tap(
                &src,
                stride,
                w,
                h,
                off,
                &SUBPEL_FILTERS[filter][mx as usize],
                &SUBPEL_FILTERS[filter][my as usize],
            );
            assert_eq!(dst, want, "scaled unity filter={filter} mx={mx} my={my}");
        }
    }
}

// ============================================================================
// End-to-end intra_recon
// ============================================================================

fn new_context(w: usize, h: usize) -> (Rc<RefCell<Vp9Context<u8>>>, Vp9TileData<u8>) {
    let cw = (w + 1) / 2;
    let ch = (h + 1) / 2;
    let frame = AvFrame::new(w as i32, h as i32, cw as i32, ch as i32);
    let ctx = Vp9Context {
        ss_h: 1,
        ss_v: 1,
        bpp: 8,
        bytesperpixel: 1,
        cols: (w + 7) / 8,
        rows: (h + 7) / 8,
        lossless: false,
        refidx: [0; 3],
        frames: [
            Vp9Frame { tf: rustmpeg_codecs_video::vp9recon::ProgressFrame { f: Rc::new(RefCell::new(frame)) } },
            Vp9Frame { tf: rustmpeg_codecs_video::vp9recon::ProgressFrame { f: Rc::new(RefCell::new(AvFrame::new(w as i32, h as i32, cw as i32, ch as i32))) } },
            Vp9Frame { tf: rustmpeg_codecs_video::vp9recon::ProgressFrame { f: Rc::new(RefCell::new(AvFrame::new(w as i32, h as i32, cw as i32, ch as i32))) } },
            Vp9Frame { tf: rustmpeg_codecs_video::vp9recon::ProgressFrame { f: Rc::new(RefCell::new(AvFrame::new(w as i32, h as i32, cw as i32, ch as i32))) } },
        ],
        refs: std::array::from_fn(|_| rustmpeg_codecs_video::vp9recon::ProgressFrame {
            f: Rc::new(RefCell::new(AvFrame::new(w as i32, h as i32, cw as i32, ch as i32))),
        }),
        dsp: Vp9Dsp,
        vdsp: rustmpeg_codec_core::videodsp::VideoDSPContext::default(),
        intra_pred_data: vec![0; 3 * 8 * ((w + 7) / 8)],
        mvscale: [[0; 2]; 3],
        mvstep: [[0; 2]; 3],
        _marker: std::marker::PhantomData,
    };
    let rc = Rc::new(RefCell::new(ctx));
    let td = Vp9TileData::new(rc.clone());
    (rc, td)
}

/// Paint the visible frame (and a 1-pixel border) with a constant.
fn paint(frame: &mut AvFrame, v: u8) {
    for p in 0..3 {
        for y in 0..frame.data[p].len() / frame.linesize[p] {
            for x in 0..frame.linesize[p] {
                frame.data[p][y * frame.linesize[p] + x] = v;
            }
        }
    }
}

fn set_block(td: &mut Vp9TileData<u8>, ctx: &Rc<RefCell<Vp9Context<u8>>>, row: usize, col: usize, bs: usize, tx: usize, mode: u8, uvmode: u8) {
    td.row = row;
    td.col = col;
    td.tile_col_start = 0;
    td.b = Vp9Block {
        bs,
        tx,
        uvtx: tx,
        mode: [mode; 4],
        uvmode,
        skip: 1,
        ..Default::default()
    };
    let c = ctx.borrow();
    let f = c.frames[0].tf.f.borrow();
    let o0 = f.off(0, 0, 0);
    let o1 = f.off(1, 0, 0);
    let o2 = f.off(2, 0, 0);
    td.dst_off = [
        o0 + (row * 8) * f.linesize[0] + col * 8,
        o1 + (row * 8 / 2) * f.linesize[1] + col * 8 / 2,
        o2 + (row * 8 / 2) * f.linesize[2] + col * 8 / 2,
    ];
    td.y_stride = f.linesize[0];
    td.uv_stride = f.linesize[1];
}

/// Clone of the current frame's `Rc` (avoids `E0716` temporaries).
fn cur_frame(ctx: &Rc<RefCell<Vp9Context<u8>>>) -> Rc<RefCell<AvFrame>> {
    ctx.borrow().frames[0].tf.f.clone()
}

#[test]
fn intra_recon_dc_128() {
    // 32x32 frame, one BS_32x32 block at (0,0), no top/left -> DC_128.
    let (ctx, mut td) = new_context(32, 32);
    set_block(&mut td, &ctx, 0, 0, BS_32x32, TX_32X32, DC_PRED, DC_PRED);
    ff_vp9_intra_recon_8bpp(&mut td, 0, 0);
    let rc = cur_frame(&ctx);
    let f = rc.borrow();
    for y in 0..32 {
        for x in 0..32 {
            assert_eq!(f.get_clamped::<u8>(0, x as isize, y as isize), 128, "({x},{y})");
        }
    }
}

#[test]
fn intra_recon_top_dc() {
    // 32x64 frame, block at row=32: top row is all 100 -> TOP_DC = 100.
    let (ctx, mut td) = new_context(32, 64);
    {
        let rc = cur_frame(&ctx);
        let mut f = rc.borrow_mut();
        paint(&mut f, 100);
    }
    // td.row/col are in 8x8 units: pixel row 32 == 8x8 row 4.
    set_block(&mut td, &ctx, 4, 0, BS_32x32, TX_32X32, DC_PRED, DC_PRED);
    ff_vp9_intra_recon_8bpp(&mut td, 0, 0);
    let rc = cur_frame(&ctx);
    let f = rc.borrow();
    for y in 32..64 {
        for x in 0..32 {
            assert_eq!(f.get_clamped::<u8>(0, x as isize, y as isize), 100, "({x},{y})");
        }
    }
}

#[test]
fn intra_recon_dc_both() {
    // 64x64 frame, block at (32,32): top=100, left=50 -> DC = 75.
    let (ctx, mut td) = new_context(64, 64);
    {
        let rc = cur_frame(&ctx);
        let mut f = rc.borrow_mut();
        paint(&mut f, 100);
        // left column of the block region = 50
        for y in 32..64 {
            let off = f.off(0, 31, y);
            f.data[0][off] = 50;
        }
    }
    // td.row/col are in 8x8 units: pixel (32,32) == 8x8 (4,4).
    set_block(&mut td, &ctx, 4, 4, BS_32x32, TX_32X32, DC_PRED, DC_PRED);
    ff_vp9_intra_recon_8bpp(&mut td, 0, 0);
    let rc = cur_frame(&ctx);
    let f = rc.borrow();
    for y in 32..64 {
        for x in 32..64 {
            assert_eq!(f.get_clamped::<u8>(0, x as isize, y as isize), 75, "({x},{y})");
        }
    }
}

// ============================================================================
// End-to-end inter_recon
// ============================================================================

#[test]
fn inter_recon_copy_kat() {
    // 64x48 frame, BS_64x64 block at (0,0), zero MV -> copy of the reference.
    let (ctx, mut td) = new_context(64, 48);
    {
        let rc = cur_frame(&ctx);
        let mut f = rc.borrow_mut();
        paint(&mut f, 0);
        let rr = ctx.borrow().refs[0].f.clone();
        let mut r = rr.borrow_mut();
        for y in 0..48 {
            for x in 0..64 {
                let off = r.off(0, x, y);
                r.data[0][off] = ((x * 3 + y * 5) % 251) as u8;
            }
        }
    }
    td.row = 0;
    td.col = 0;
    td.tile_col_start = 0;
    td.b = Vp9Block {
        bs: BS_64x64,
        tx: TX_32X32,
        uvtx: TX_32X32,
        skip: 1,
        ref_: [0, 0],
        mv: [[Vp9Mv { x: 0, y: 0 }; 2]; 4],
        ..Default::default()
    };
    {
        let c = ctx.borrow();
        let f = c.frames[0].tf.f.borrow();
        let o0 = f.off(0, 0, 0);
        let o1 = f.off(1, 0, 0);
        let o2 = f.off(2, 0, 0);
        td.dst_off = [o0, o1, o2];
        td.y_stride = f.linesize[0];
        td.uv_stride = f.linesize[1];
    }
    ff_vp9_inter_recon_8bpp(&mut td);
    let frc = cur_frame(&ctx);
    let f = frc.borrow();
    let rrc = ctx.borrow().refs[0].f.clone();
    let r = rrc.borrow();
    for y in 0..48 {
        for x in 0..64 {
            assert_eq!(
                f.get_clamped::<u8>(0, x as isize, y as isize),
                r.get_clamped::<u8>(0, x as isize, y as isize),
                "luma ({x},{y})"
            );
        }
    }
    for y in 0..24 {
        for x in 0..32 {
            for p in 1..3 {
                assert_eq!(
                    f.get_clamped::<u8>(p, x as isize, y as isize),
                    r.get_clamped::<u8>(p, x as isize, y as isize),
                    "chroma p{p} ({x},{y})"
                );
            }
        }
    }
}

// ============================================================================
// FFmpeg 9.1 oracle: embedded fixtures, full decoder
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
fn oracle_keyframes() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_kf_pkts.hex"),
        include_str!("vp9/vp9_kf_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_odd_size() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_odd_pkts.hex"),
        include_str!("vp9/vp9_odd_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_lossless() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_lossless_pkts.hex"),
        include_str!("vp9/vp9_lossless_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_inter_frames() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_g5_pkts.hex"),
        include_str!("vp9/vp9_g5_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 5]);
}

#[test]
fn oracle_inter_g10() {
    let maxes = decode_fixture(
        include_str!("vp9/vp9_g10_pkts.hex"),
        include_str!("vp9/vp9_g10_ref.hex"),
    )
    .expect("decode");
    assert_eq!(maxes, vec![0; 50]);
}

#[test]
fn oracle_profile_rejected() {
    let err = decode_fixture(
        include_str!("vp9/vp9_p1_pkts.hex"),
        include_str!("vp9/vp9_p1_ref.hex"),
    )
    .unwrap_err();
    assert_eq!(err, AVERROR_PATCHWELCOME);
}

// ============================================================================
// FFmpeg 9.1 oracle: walk PATH, encode a fresh stream, compare
// ============================================================================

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
        // IVF frame header: u32 frame size (LE), u64 timestamp.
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
    let dir = std::env::temp_dir().join(format!("vp9recon_oracle_{}", std::process::id()));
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
        .args([
            "-y",
            "-i",
        ])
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

// ============================================================================
// 10/12-bit (u16) scalar DSP smoke tests
//
// The main decoder rejects profiles 2/3 (AVERROR_PATCHWELCOME), so the 16bpp
// kernels are exercised directly.  Values above 255 catch any u8 truncation
// of the DC predictors (the C splats the full pixel value).
// ============================================================================

fn a_buf16(top: &[u16], tl: u16) -> [u8; 96] {
    let mut a = [0u8; 96];
    a[30..32].copy_from_slice(&tl.to_ne_bytes());
    for (i, v) in top.iter().enumerate() {
        a[32 + 2 * i..34 + 2 * i].copy_from_slice(&v.to_ne_bytes());
    }
    a
}

fn left_buf16(left: &[u16]) -> [u8; 64] {
    let mut l = [0u8; 64];
    for (i, v) in left.iter().enumerate() {
        l[2 * i..2 * i + 2].copy_from_slice(&v.to_ne_bytes());
    }
    l
}

#[inline]
fn u16_at(dst: &[u8], stride: usize, x: usize, y: usize) -> u16 {
    u16::from_ne_bytes([dst[y * stride + 2 * x], dst[y * stride + 2 * x + 1]])
}

#[test]
fn intra_pred_16bpp_vert_dc() {
    // 10-bit 4x4: values above 255 must survive.
    let top = [1000u16, 1100, 1200, 1300];
    let left = [2000u16, 2100, 2200, 2300];
    let a = a_buf16(&top, 0);
    let l = left_buf16(&left);
    let mut dst = vec![0u8; 32];
    Vp9Dsp.intra_pred::<u16>(10, TX_4X4, VERT_PRED, &mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(u16_at(&dst, 8, x, y), top[x], "vert ({x},{y})");
        }
    }
    // DC = (sum(left) + sum(top) + 4) >> 3 = (8600 + 4600 + 4) >> 3 = 1650
    Vp9Dsp.intra_pred::<u16>(10, TX_4X4, DC_PRED, &mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(u16_at(&dst, 8, x, y), 1650, "dc ({x},{y})");
        }
    }
}

#[test]
fn intra_pred_16bpp_dc_left_top() {
    let top = [1000u16, 1100, 1200, 1300];
    let left = [2000u16, 2100, 2200, 2300];
    let a = a_buf16(&top, 0);
    let l = left_buf16(&left);
    let mut dst = vec![0u8; 32];
    // LEFT_DC = (8600 + 2) >> 2 = 2150; TOP_DC = (4600 + 2) >> 2 = 1150
    Vp9Dsp.intra_pred::<u16>(10, TX_4X4, LEFT_DC_PRED, &mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(u16_at(&dst, 8, x, y), 2150, "left_dc ({x},{y})");
        }
    }
    Vp9Dsp.intra_pred::<u16>(10, TX_4X4, TOP_DC_PRED, &mut dst, 8, &l, &a);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(u16_at(&dst, 8, x, y), 1150, "top_dc ({x},{y})");
        }
    }
    // DC_128/127/129 at 10-bit: 512 / 511 / 513
    for (mode, want) in [(DC_128_PRED, 512u16), (DC_127_PRED, 511), (DC_129_PRED, 513)] {
        Vp9Dsp.intra_pred::<u16>(10, TX_4X4, mode, &mut dst, 8, &l, &a);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(u16_at(&dst, 8, x, y), want, "mode {mode} ({x},{y})");
            }
        }
    }
}

#[test]
fn itxfm_dc_only_16bpp() {
    // 10-bit DC-only fast path:
    // t = ((1000*11585+8192)>>14)*11585+8192)>>14 = 500, add = (500+8)>>4 = 31.
    let mut dst = vec![0u8; 32];
    let mut block = vec![0u8; 64 * 64 * 4];
    block[0..4].copy_from_slice(&1000i32.to_ne_bytes());
    Vp9Dsp.itxfm_add::<u16>(10, TX_4X4, TxfmType::DctDct, &mut dst, 8, &mut block, 0, 1);
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(u16_at(&dst, 8, x, y), 31, "({x},{y})");
        }
    }
}

#[test]
fn mc_copy_avg_16bpp() {
    let stride = 16usize; // pixels
    let sb = stride * 2; // bytes
    let mut src = vec![0u8; sb * 16];
    for y in 0..16 {
        for x in 0..16 {
            let v = ((x * 37 + y * 11) % 1000) as u16 + 1;
            src[(y * stride + x) * 2..(y * stride + x) * 2 + 2]
                .copy_from_slice(&v.to_ne_bytes());
        }
    }
    let db = 8 * 2;
    let mut dst = vec![0u8; db * 8];
    Vp9Dsp.mc::<u16>(10, 8, FILTER_8TAP_REGULAR, false, &mut dst, db, &src, 0, sb, 8, 0, 0);
    for y in 0..8 {
        for x in 0..8 {
            let want =
                u16::from_ne_bytes([src[(y * stride + x) * 2], src[(y * stride + x) * 2 + 1]]);
            assert_eq!(u16_at(&dst, db, x, y), want, "copy ({x},{y})");
        }
    }
    let mut dst2 = vec![0u8; db * 8];
    for y in 0..8 {
        for x in 0..8 {
            dst2[(y * 8 + x) * 2..(y * 8 + x) * 2 + 2].copy_from_slice(&100u16.to_ne_bytes());
        }
    }
    Vp9Dsp.mc::<u16>(10, 8, FILTER_8TAP_REGULAR, true, &mut dst2, db, &src, 0, sb, 8, 0, 0);
    for y in 0..8 {
        for x in 0..8 {
            let s = u16::from_ne_bytes([src[(y * stride + x) * 2], src[(y * stride + x) * 2 + 1]]);
            assert_eq!(u16_at(&dst2, db, x, y), (100 + s + 1) >> 1, "avg ({x},{y})");
        }
    }
}
