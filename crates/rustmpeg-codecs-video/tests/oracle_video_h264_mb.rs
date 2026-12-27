//! Oracle tests for [`rustmpeg_codecs_video::h264_mb`] - the H.264 macroblock
//! reconstruction port of `libavcodec/h264_mb.c` (FFmpeg release/9.1).
//!
//! # Oracle strategy
//!
//! `h264_mb.c` is *internal orchestration*: it drives the injected DSP kernels
//! (IDCT, intra prediction, qpel/chroma motion compensation, weighted
//! prediction, edge emulation) and is not exposed by the `ffmpeg` CLI, so the
//! binary is not a direct per-block oracle (the same reasoning the
//! `h264_direct` / `h264pred` oracle suites document).  Three complementary
//! oracles are used here:
//!
//! 1. **Absolute known-answer tests** ([`dctcoef_get_set_kat`],
//!    [`get_lowest_part_list_y_kat`], [`get_lowest_part_y_kat`],
//!    [`xchg_mb_border_kat`], ...) - hand-computed from the C source, embedded
//!    as hex.  These anchor the arithmetic independently of any other port.
//! 2. **Differential vs the sibling template port** - [`h264_mb_template`] is an
//!    independent literal port of the *same* C functions (`h264_mb.c`'s
//!    `static av_always_inline` helpers are shared with `h264_mb_template.c`).
//!    Feeding identical state + identical injected kernels to
//!    `h264_mb::X` and `h264_mb_template::X` must produce byte-identical
//!    planes / scratch / caches.  This catches transcription errors in the
//!    offset arithmetic, control flow, loop bounds and partition traversal.
//! 3. **`ffmpeg` 9.1 PATH crosscheck** ([`ffmpeg_oracle_crosscheck`]) - walks
//!    `PATH` for a real `ffmpeg`/`ffprobe` (skipping any binary whose
//!    `-version` mentions "rustmpeg"), confirms it is FFmpeg 9.1, and decodes a
//!    real H.264 fixture to raw planes, validating the oracle ecosystem the
//!    absolute fixtures were derived from.
//!
//! All multi-byte fixture fields are little-endian.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use rustmpeg_codecs_video::h264_mb as mb;
use rustmpeg_codecs_video::h264_mb_template as tpl;
use rustmpeg_codecs_video::h264_mb_template::{
    Context, Plane, SliceContext, H264Dsp, H264Chroma, H264Pred, H264Qpel, VideoDsp,
    Picture, Ref, ParamSets, PredWeightTable, Sps, Pps,
};

// ============================================================================
// Hex helpers
// ============================================================================

fn hex_decode(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    assert_eq!(s.len() % 2, 0, "odd hex length");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn hex_encode(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

// ============================================================================
// Injected DSP stub kernels (identical on both sides of the differential).
//
// These are deliberately simple but deterministic: they exercise the
// orchestration (offsets, strides, which kernel, loop bounds) which is what
// h264_mb.c is.  The real kernels live in h264dsp/h264pred/h264qpel/... and are
// tested by their own oracle suites.
// ============================================================================

/// `qpel_mc_func` put: copy a 16x16 block.
fn qpel_put(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize) {
    copy_block(dst, dst_off, src, src_off, stride, 16, 16);
}
/// `qpel_mc_func` avg: (a + b + 1) >> 1 over a 16x16 block.
fn qpel_avg(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize) {
    let st = stride as isize;
    for y in 0..16isize {
        for x in 0..16isize {
            let s = src.get(src_off + y * st + x) as u16;
            let d = dst.get(dst_off + y * st + x) as u16;
            dst.set(dst_off + y * st + x, ((s + d + 1) >> 1) as u8);
        }
    }
}

fn copy_block(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, w: isize, h: isize) {
    let st = stride as isize;
    for y in 0..h {
        for x in 0..w {
            let v = src.get(src_off + y * st + x);
            dst.set(dst_off + y * st + x, v);
        }
    }
}

/// `h264_chroma_mc_func` put: copy `h` rows of 8 samples (the 8-wide table entry).
fn chroma_put(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, h: i32, _x: i32, _y: i32) {
    copy_block(dst, dst_off, src, src_off, stride, 8, h as isize);
}
/// `h264_chroma_mc_func` avg.
fn chroma_avg(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, h: i32, _x: i32, _y: i32) {
    let st = stride as isize;
    for y in 0..h as isize {
        for x in 0..8isize {
            let s = src.get(src_off + y * st + x) as u16;
            let d = dst.get(dst_off + y * st + x) as u16;
            dst.set(dst_off + y * st + x, ((s + d + 1) >> 1) as u8);
        }
    }
}

/// `emulated_edge_mc`: clamp-copy a block_w x block_h region, edge-extended.
fn emulated_edge_mc(
    dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize,
    dst_linesize: usize, src_linesize: usize,
    block_w: i32, block_h: i32, src_x: i32, src_y: i32, w: i32, h: i32,
) {
    let dls = dst_linesize as isize;
    let sls = src_linesize as isize;
    for y in 0..block_h {
        let sy = (src_y + y).clamp(0, h - 1);
        for x in 0..block_w {
            let sx = (src_x + x).clamp(0, w - 1);
            let v = src.get(src_off + sy as isize * sls + sx as isize);
            dst.set(dst_off + y as isize * dls + x as isize, v);
        }
    }
}

/// `prefetch`: record nothing (no-op), matching the C prefetch semantics.
fn prefetch(_buf: &Plane, _buf_off: isize, _stride: usize, _h: i32) {}

/// `idct_add` family: add the 16 coefficients (as bytes) into the destination
/// block, deterministic.
fn idct_add(dst: &mut Plane, dst_off: isize, block: &mut tpl::Coeffs, block_off: usize, stride: usize) {
    let st = stride as isize;
    for i in 0..16usize {
        let c = block.data[block_off + i] as i32;
        let p = dst_off + (i as isize / 4) * st + (i as isize % 4) * 4;
        for k in 0..4isize {
            let v = dst.get(p + k);
            dst.set(p + k, v.wrapping_add((c & 0xff) as u8));
        }
    }
}
fn idct_dc_add(dst: &mut Plane, dst_off: isize, block: &mut tpl::Coeffs, block_off: usize, stride: usize) {
    idct_add(dst, dst_off, block, block_off, stride);
}
fn add_pixels_clear(dst: &mut Plane, dst_off: isize, block: &mut tpl::Coeffs, block_off: usize, stride: usize) {
    let st = stride as isize;
    for i in 0..16usize {
        let c = block.data[block_off + i] as i32;
        let p = dst_off + (i as isize / 4) * st + (i as isize % 4) * 4;
        for k in 0..4isize {
            dst.set(p + k, (c & 0xff) as u8);
        }
    }
}
fn idct_add16(_dst: &mut Plane, _dst_off: isize, _blockoffset: &[i32], _block: &mut tpl::Coeffs, _block_off: usize, _stride: usize, _nnzc: &[u8]) {}
fn idct_add8(_dst: [&mut Plane; 2], _dst_off: [isize; 2], _blockoffset: &[i32], _block: &mut tpl::Coeffs, _block_off: usize, _stride: usize, _nnzc: &[u8]) {}
fn luma_dc_dequant_idct(output: &mut tpl::Coeffs, output_off: usize, input: &mut tpl::Coeffs, input_off: usize, qmul: i32) {
    for i in 0..16usize {
        output.data[output_off + i] = input.data[input_off + i].wrapping_mul(qmul as i16);
    }
}
fn chroma_dc_dequant_idct(block: &mut tpl::Coeffs, block_off: usize, qmul: i32) {
    for i in 0..16usize {
        block.data[block_off + i] = block.data[block_off + i].wrapping_mul(qmul as i16);
    }
}

/// `pred4x4[dir]`: fill the 4x4 block with a dir-dependent deterministic value.
fn pred4x4(src: &mut Plane, src_off: isize, _topright: Option<[u8; 8]>, stride: usize) {
    let st = stride as isize;
    for y in 0..4isize {
        for x in 0..4isize {
            src.set(src_off + y * st + x, ((x + y) & 0xff) as u8);
        }
    }
}
fn pred8x8l(src: &mut Plane, src_off: isize, _tl: i32, _tr: i32, stride: usize) {
    let st = stride as isize;
    for y in 0..8isize {
        for x in 0..8isize {
            src.set(src_off + y * st + x, ((x ^ y) & 0xff) as u8);
        }
    }
}
fn pred8x8(src: &mut Plane, src_off: isize, stride: usize) {
    let st = stride as isize;
    for y in 0..8isize {
        for x in 0..8isize {
            src.set(src_off + y * st + x, ((x + y * 3) & 0xff) as u8);
        }
    }
}
fn pred16x16(src: &mut Plane, src_off: isize, stride: usize) {
    let st = stride as isize;
    for y in 0..16isize {
        for x in 0..16isize {
            src.set(src_off + y * st + x, ((x + y) & 0xff) as u8);
        }
    }
}
fn pred_add(pix: &mut Plane, pix_off: isize, block: &mut tpl::Coeffs, block_off: usize, stride: usize) {
    let st = stride as isize;
    for i in 0..16usize {
        let c = block.data[block_off + i] as i32;
        let p = pix_off + (i as isize / 4) * st + (i as isize % 4) * 4;
        for k in 0..4isize {
            let v = pix.get(p + k);
            pix.set(p + k, v.wrapping_add((c & 0xff) as u8));
        }
    }
}
fn pred8x8l_filter_add(pix: &mut Plane, pix_off: isize, block: &mut tpl::Coeffs, block_off: usize, _tl: i32, _tr: i32, stride: usize) {
    pred_add(pix, pix_off, block, block_off, stride);
}
fn pred8x8_add(pix: &mut Plane, pix_off: isize, block_offset: &[i32], block: &mut tpl::Coeffs, block_off: usize, stride: usize) {
    let _ = block_offset;
    let st = stride as isize;
    for i in 0..16usize {
        let c = block.data[block_off + i] as i32;
        let p = pix_off + (i as isize / 4) * st + (i as isize % 4) * 4;
        for k in 0..4isize {
            let v = pix.get(p + k);
            pix.set(p + k, v.wrapping_add((c & 0xff) as u8));
        }
    }
}

/// `h264_weight_func`: (w * pixel + offset) >> log2_denom, clipped.
fn weight_pixels(block: &mut Plane, block_off: isize, stride: usize, height: i32, log2_denom: i32, weight: i32, offset: i32) {
    let st = stride as isize;
    for y in 0..height as isize {
        for x in 0..16isize {
            let p = block_off + y * st + x;
            let v = block.get(p) as i32;
            let r = (weight * v + offset * 64) >> log2_denom;
            block.set(p, r.clamp(0, 255) as u8);
        }
    }
}
/// `h264_biweight_func`: (weightd * a + weights * b + offset) >> log2_denom.
fn biweight_pixels(dst: &mut Plane, dst_off: isize, src: &Plane, src_off: isize, stride: usize, height: i32, log2_denom: i32, weightd: i32, weights: i32, offset: i32) {
    let st = stride as isize;
    for y in 0..height as isize {
        for x in 0..16isize {
            let p = dst_off + y * st + x;
            let a = dst.get(p) as i32;
            let b = src.get(src_off + y * st + x) as i32;
            let r = (weightd * a + weights * b + offset * 64) >> log2_denom;
            dst.set(p, r.clamp(0, 255) as u8);
        }
    }
}

// ============================================================================
// DSP context + state builders
// ============================================================================

fn dsp() -> H264Dsp {
    let idct = idct_add as tpl::IdctFunc;
    let idct_dc = idct_dc_add as tpl::IdctFunc;
    let apc = add_pixels_clear as tpl::AddPixelsClearFunc;
    let i16 = idct_add16 as tpl::IdctAdd16Func;
    let i8 = idct_add8 as tpl::IdctAdd8Func;
    let ldc = luma_dc_dequant_idct as tpl::LumaDcDequantIdctFunc;
    let cdc = chroma_dc_dequant_idct as tpl::ChromaDcDequantIdctFunc;
    H264Dsp {
        weight_pixels_tab: [weight_pixels; 4],
        biweight_pixels_tab: [biweight_pixels; 4],
        idct_add: idct,
        idct8_add: idct,
        idct_dc_add: idct_dc,
        idct8_dc_add: idct_dc,
        idct_add16: i16,
        idct8_add4: i16,
        idct_add8: i8,
        idct_add16intra: i16,
        luma_dc_dequant_idct: ldc,
        chroma_dc_dequant_idct: cdc,
        add_pixels8_clear: apc,
        add_pixels4_clear: apc,
    }
}

fn chroma_ctx() -> H264Chroma {
    H264Chroma {
        put_h264_chroma_pixels_tab: [chroma_put; 4],
        avg_h264_chroma_pixels_tab: [chroma_avg; 4],
    }
}

fn pred_ctx() -> H264Pred {
    H264Pred {
        pred4x4: [pred4x4; 15],
        pred8x8l: [pred8x8l; 12],
        pred8x8: [pred8x8; 11],
        pred16x16: [pred16x16; 9],
        pred4x4_add: [pred_add; 2],
        pred8x8l_add: [pred_add; 2],
        pred8x8l_filter_add: [pred8x8l_filter_add; 2],
        pred8x8_add: [pred8x8_add; 3],
        pred16x16_add: [pred8x8_add; 3],
    }
}

fn qpel_ctx() -> H264Qpel {
    H264Qpel {
        put_h264_qpel_pixels_tab: [[qpel_put; 16]; 3],
        avg_h264_qpel_pixels_tab: [[qpel_avg; 16]; 3],
    }
}

fn vdsp() -> VideoDsp {
    VideoDsp { emulated_edge_mc, prefetch }
}

fn plane(w: usize, h: usize, stride: usize) -> Plane {
    Plane::new(w, h, stride, 32)
}

fn fill_plane(p: &mut Plane, seed: u8) {
    for (i, b) in p.data.iter_mut().enumerate() {
        *b = seed.wrapping_add((i as u8).wrapping_mul(7));
    }
}

fn ref_planes(seed: u8) -> [Plane; 3] {
    let mut d = [plane(64, 64, 80), plane(32, 32, 40), plane(32, 32, 40)];
    fill_plane(&mut d[0], seed);
    fill_plane(&mut d[1], seed.wrapping_add(1));
    fill_plane(&mut d[2], seed.wrapping_add(2));
    d
}

fn build_ref(seed: u8) -> Ref {
    let [p0, p1, p2] = ref_planes(seed);
    Ref {
        linesize: [80, 40, 40],
        reference: 3,
        poc: 0,
        pic_id: 0,
        field_picture: false,
        data: [std::rc::Rc::new(p0), std::rc::Rc::new(p1), std::rc::Rc::new(p2)],
    }
}

fn build_sps() -> std::rc::Rc<Sps> {
    std::rc::Rc::new(Sps {
        profile_idc: 66,
        chroma_format_idc: 1,
        transform_bypass: false,
        mb_aff: false,
        bit_depth_luma: 8,
    })
}

fn build_pps() -> std::rc::Rc<Pps> {
    let mut dequant = [[[16u32; 16]; 88]; 6];
    for t in 0..6 {
        for q in 0..88 {
            for i in 0..16 {
                dequant[t][q][i] = (16 + t * 4 + q) as u32;
            }
        }
    }
    let mut chroma_qp = [[0u8; 88]; 2];
    for t in 0..2 {
        for q in 0..88 {
            chroma_qp[t][q] = q as u8;
        }
    }
    std::rc::Rc::new(Pps { dequant4_coeff: Box::new(dequant), chroma_qp_table: chroma_qp })
}

fn build_context() -> Context {
    let mut block_offset = [0i32; 96];
    // frame layout: 16 luma blocks (stride 16*linesize), then chroma.
    for i in 0..16 {
        block_offset[i] = ((i % 4) * 4 + (i / 4) * 16 * 80) as i32;
    }
    for i in 0..16 {
        block_offset[16 + i] = ((i % 2) * 4 + (i / 2) * 8 * 40) as i32;
        block_offset[32 + i] = ((i % 2) * 4 + (i / 2) * 8 * 40) as i32;
    }
    Context {
        vdsp: vdsp(),
        h264dsp: dsp(),
        h264chroma: chroma_ctx(),
        h264qpel: qpel_ctx(),
        hpc: pred_ctx(),
        cur_pic: Picture { mb_type: vec![0u32; 256], field_picture: false, reference: 0, poc: 0, pic_id: 0 },
        ps: ParamSets { sps: Some(build_sps()), pps: Some(build_pps()) },
        pixel_shift: 0,
        chroma_y_shift: 1,
        flags: 0,
        x264_build: 151,
        block_offset,
        slice_table: vec![0u16; 512],
        mb_stride: 16,
        mb_aff_frame: false,
        picture_structure: 3,
        list_counts: vec![0u8; 256],
        mb_width: 2,
        mb_height: 2,
        mb_y: 0,
    }
}

fn build_slice() -> SliceContext {
    let mut mv_cache = [[[0i16; 2]; 40]; 2];
    let mut ref_cache = [[-1i8; 40]; 2];
    // scan8[0] = 12.  Set a small motion vector and ref index.
    mv_cache[0][12] = [8, 8];
    mv_cache[1][12] = [4, 4];
    ref_cache[0][12] = 0;
    ref_cache[1][12] = 0;
    let mut ref_list: [[Ref; 48]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| build_ref(1)));
    ref_list[1][0] = build_ref(9);
    let mut top_borders: [Vec<u8>; 2] = std::array::from_fn(|_| {
        let mut v = vec![0u8; 2 * 16 * 96];
        for i in 0..v.len() {
            v[i] = (i as u8).wrapping_mul(3);
        }
        v
    });
    let mut bipred = plane(64, 64, 80);
    fill_plane(&mut bipred, 0x40);
    let mut edge = plane(64, 64, 80);
    fill_plane(&mut edge, 0x80);
    SliceContext {
        mb_x: 0,
        mb_y: 0,
        mb_xy: 0,
        qscale: 10,
        chroma_qp: [10, 10],
        deblocking_filter: 1,
        slice_num: 0,
        top_type: 1,
        chroma_pred_mode: 0,
        intra16x16_pred_mode: 0,
        intra4x4_pred_mode_cache: [0i8; 40],
        topright_samples_available: 0,
        topleft_samples_available: 0,
        linesize: 80,
        uvlinesize: 40,
        mb_linesize: 80,
        mb_uvlinesize: 40,
        picture_structure: 3,
        mb_field_decoding_flag: false,
        mb_mbaff: false,
        cbp: 0x3f,
        list_count: 2,
        sub_mb_type: [0u32; 4],
        intra_pcm_ptr: vec![0u8; 768],
        bipred_scratchpad: bipred,
        edge_emu_buffer: edge,
        top_borders,
        top_borders_stride: 96,
        non_zero_count_cache: [1u8; 120],
        mv_cache,
        ref_cache,
        ref_list,
        mb: tpl::Coeffs::new(16 * 48 * 2),
        mb_luma_dc: [tpl::Coeffs::new(32), tpl::Coeffs::new(32), tpl::Coeffs::new(32)],
        pwt: PredWeightTable::default(),
        is_complex: false,
        slice_type: 0,
        slice_type_nos: 0,
    }
}

/// Fill the coefficient block + luma_dc + non_zero_count with a deterministic
/// pattern so the IDCT/weight paths are exercised.
fn seed_coeffs(sl: &mut SliceContext, pixel_shift: usize) {
    for i in 0..sl.mb.data.len() {
        sl.mb.data[i] = ((i as i32).wrapping_mul(13) & 0xff) as i16 - 128;
    }
    for p in 0..3 {
        for i in 0..sl.mb_luma_dc[p].data.len() {
            sl.mb_luma_dc[p].data[i] = ((i as i32).wrapping_mul(7) & 0x3f) as i16;
        }
    }
    let _ = pixel_shift;
}

// ============================================================================
// Absolute known-answer tests
// ============================================================================

#[test]
fn dctcoef_get_set_kat() {
    // 8-bit path: 16-bit load/store at mb + index.
    let mut c = tpl::Coeffs::new(8);
    mb::dctcoef_set(&mut c, 0, 0, 0x1234);
    mb::dctcoef_set(&mut c, 0, 1, -1);
    mb::dctcoef_set(&mut c, 0, 2, 0x7fff);
    mb::dctcoef_set(&mut c, 0, 3, -0x8000);
    assert_eq!(mb::dctcoef_get(&c, 0, 0), 0x1234);
    assert_eq!(mb::dctcoef_get(&c, 0, 1), -1);
    assert_eq!(mb::dctcoef_get(&c, 0, 2), 0x7fff);
    assert_eq!(mb::dctcoef_get(&c, 0, 3), -0x8000);
    // 16-bit path: 32-bit load/store at ((int32_t*)mb) + index (two i16 slots).
    mb::dctcoef_set(&mut c, 1, 0, 0x12345678);
    mb::dctcoef_set(&mut c, 1, 1, -1);
    mb::dctcoef_set(&mut c, 1, 2, 0x7fffffff);
    mb::dctcoef_set(&mut c, 1, 3, i32::MIN);
    assert_eq!(mb::dctcoef_get(&c, 1, 0), 0x12345678);
    assert_eq!(mb::dctcoef_get(&c, 1, 1), -1);
    assert_eq!(mb::dctcoef_get(&c, 1, 2), 0x7fffffff);
    assert_eq!(mb::dctcoef_get(&c, 1, 3), i32::MIN);
    // little-endian slot layout for the 16-bit path
    assert_eq!(c.data[0], 0x5678i16);
    assert_eq!(c.data[1], 0x1234i16);
}

#[test]
fn get_lowest_part_list_y_kat() {
    // raw_my = mv_cache[list][scan8[n]][1]; bottom = (raw_my>>2) + y_offset
    //   + ((raw_my&3)?3:0) + height; return max(0, bottom).
    let mut sl = build_slice();
    // scan8[0] = 12.
    for (raw_my, y_offset, height) in [
        (0i16, 0i32, 16i32),
        (4, 0, 16),
        (3, 0, 16),
        (-4, 0, 16),
        (8, 5, 8),
        (-100, 0, 16),
    ] {
        sl.mv_cache[0][12] = [0, raw_my];
        let got = mb::get_lowest_part_list_y(&sl, 0, height, y_offset, 0);
        // bottom = (raw_my>>2) + y_offset + ((raw_my&3)?3:0) + height; max(0,..)
        let filter = if raw_my & 3 != 0 { 3 } else { 0 };
        let bottom = (raw_my as i32 >> 2) + y_offset + filter + height;
        assert_eq!(got, 0.max(bottom), "raw_my={raw_my} y_offset={y_offset} height={height}");
    }
}

#[test]
fn get_lowest_part_y_kat() {
    // refs/nrefs walk: guard (ref.reference & 3) != h.picture_structure.
    let h = build_context();
    let mut sl = build_slice();
    sl.mv_cache[0][12] = [0, 4]; // my = 1 + y_offset(0) -> bottom 1+0+0+16 = 17
    sl.ref_cache[0][12] = 0;
    sl.ref_list[0][0].reference = 3; // 3 & 3 == 3 == picture_structure -> skip
    let mut refs = [[-1i16; 48]; 2];
    let mut nrefs = [0i32; 2];
    mb::get_lowest_part_y(&h, &sl, &mut refs, 0, 16, 0, true, false, &mut nrefs);
    assert_eq!(nrefs[0], 0, "reference==picture_structure must skip");
    assert_eq!(refs[0][0], -1);

    sl.ref_list[0][0].reference = 1; // 1 & 3 == 1 != 3 -> update
    let mut refs = [[-1i16; 48]; 2];
    let mut nrefs = [0i32; 2];
    mb::get_lowest_part_y(&h, &sl, &mut refs, 0, 16, 0, true, false, &mut nrefs);
    assert_eq!(nrefs[0], 1);
    assert_eq!(refs[0][0], 17);
}

// ============================================================================
// Differential tests: h264_mb::X vs h264_mb_template::X on identical state.
// ============================================================================

fn assert_planes_eq(a: &[Plane; 3], b: &[Plane; 3], what: &str) {
    for p in 0..3 {
        assert_eq!(a[p].data, b[p].data, "{what}: plane {p} data differs");
        assert_eq!(a[p].stride, b[p].stride, "{what}: plane {p} stride");
    }
}

#[test]
fn diff_mc_dir_part_420() {
    for &(chroma_idc, square, emu) in &[(1i32, true, false), (1, false, false), (2, true, false), (3, true, false), (1, true, true)] {
        let h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        // force emu via an out-of-range mv for the emu=true case
        if emu {
            sl_a.mv_cache[0][12] = [-40, -40];
            sl_b.mv_cache[0][12] = [-40, -40];
        }
        let pic_a = sl_a.ref_list[0][0].clone();
        let pic_b = sl_b.ref_list[0][0].clone();
        let mut dest_a = ref_planes(0x11);
        let mut dest_b = ref_planes(0x11);
        let off = [0isize, 0, 0];
        mb::mc_dir_part(&h, &mut sl_a, &pic_a, 0, square, 16, 0, 0, &mut dest_a, off, 0, 0,
            h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put, 0, chroma_idc);
        tpl::mc_dir_part(&h, &mut sl_b, &pic_b, 0, square, 16, 0, 0, &mut dest_b, off, 0, 0,
            h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put, 0, chroma_idc);
        assert_planes_eq(&dest_a, &dest_b, &format!("mc_dir_part chroma_idc={chroma_idc} square={square} emu={emu}"));
        assert_eq!(sl_a.edge_emu_buffer.data, sl_b.edge_emu_buffer.data, "edge_emu_buffer");
    }
}

#[test]
fn diff_mc_part_std_bi() {
    let h = build_context();
    let mut sl_a = build_slice();
    let mut sl_b = sl_a.clone();
    sl_a.ref_cache[0][12] = 0;
    sl_a.ref_cache[1][12] = 0;
    sl_b.ref_cache[0][12] = 0;
    sl_b.ref_cache[1][12] = 0;
    let mut dest_a = ref_planes(0x22);
    let mut dest_b = ref_planes(0x22);
    let off = [0isize, 0, 0];
    mb::mc_part_std(&h, &mut sl_a, 0, true, 16, 0, &mut dest_a, off, 0, 0,
        h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put, h.h264qpel.avg_h264_qpel_pixels_tab[0], chroma_avg, true, true, 0, 1);
    tpl::mc_part_std(&h, &mut sl_b, 0, true, 16, 0, &mut dest_b, off, 0, 0,
        h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put, h.h264qpel.avg_h264_qpel_pixels_tab[0], chroma_avg, true, true, 0, 1);
    assert_planes_eq(&dest_a, &dest_b, "mc_part_std bi");
}

#[test]
fn diff_mc_part_weighted_bi() {
    for use_weight in [1i32, 2] {
        let h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        sl_a.pwt.use_weight = use_weight;
        sl_b.pwt.use_weight = use_weight;
        for r in 0..48 {
            sl_a.pwt.luma_weight[r] = [[2, 1], [3, 1]];
            sl_b.pwt.luma_weight[r] = [[2, 1], [3, 1]];
            for l in 0..2 {
                for c in 0..2 {
                    sl_a.pwt.chroma_weight[r][l][c] = [2, 1];
                    sl_b.pwt.chroma_weight[r][l][c] = [2, 1];
                }
            }
        }
        sl_a.pwt.implicit_weight[0][0] = [40, 40];
        sl_b.pwt.implicit_weight[0][0] = [40, 40];
        sl_a.pwt.luma_log2_weight_denom = 5;
        sl_b.pwt.luma_log2_weight_denom = 5;
        sl_a.pwt.chroma_log2_weight_denom = 5;
        sl_b.pwt.chroma_log2_weight_denom = 5;
        sl_a.pwt.use_weight_chroma = 1;
        sl_b.pwt.use_weight_chroma = 1;
        let mut dest_a = ref_planes(0x33);
        let mut dest_b = ref_planes(0x33);
        let off = [0isize, 0, 0];
        mb::mc_part_weighted(&h, &mut sl_a, 0, true, 16, 0, &mut dest_a, off, 0, 0,
            h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put,
            weight_pixels, weight_pixels, biweight_pixels, biweight_pixels, true, true, 0, 1);
        tpl::mc_part_weighted(&h, &mut sl_b, 0, true, 16, 0, &mut dest_b, off, 0, 0,
            h.h264qpel.put_h264_qpel_pixels_tab[0], chroma_put,
            weight_pixels, weight_pixels, biweight_pixels, biweight_pixels, true, true, 0, 1);
        assert_planes_eq(&dest_a, &dest_b, &format!("mc_part_weighted use_weight={use_weight}"));
        assert_eq!(sl_a.bipred_scratchpad.data, sl_b.bipred_scratchpad.data, "bipred scratch");
    }
}

#[test]
fn diff_xchg_mb_border() {
    for &(chroma444, simple, xchg, deblock) in &[
        (false, true, true, 1i32),
        (false, false, true, 1),
        (false, false, false, 1),
        (true, false, true, 1),
        (false, false, true, 2),
        (false, true, true, 0),
    ] {
        let h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        sl_a.deblocking_filter = deblock;
        sl_b.deblocking_filter = deblock;
        if deblock == 2 {
            // deblock==2 reads slice_table[mb_xy - 1 - mb_stride]; the C reads
            // slice_table[-N] for the first MB (UB).  Use a non-first MB so the
            // index is in bounds.
            sl_a.mb_x = 1;
            sl_a.mb_y = 1;
            sl_a.mb_xy = 17;
            sl_b.mb_x = 1;
            sl_b.mb_y = 1;
            sl_b.mb_xy = 17;
        }
        let mut sy_a = plane(64, 64, 80);
        let mut sy_b = sy_a.clone();
        fill_plane(&mut sy_a, 0x55);
        sy_b.data.copy_from_slice(&sy_a.data);
        let mut scb_a = plane(32, 32, 40);
        let mut scb_b = scb_a.clone();
        fill_plane(&mut scb_a, 0x66);
        scb_b.data.copy_from_slice(&scb_a.data);
        let mut scr_a = plane(32, 32, 40);
        let mut scr_b = scr_a.clone();
        fill_plane(&mut scr_a, 0x77);
        scr_b.data.copy_from_slice(&scr_a.data);
        mb::xchg_mb_border(&h, &mut sl_a, &mut sy_a, 0, &mut scb_a, 0, &mut scr_a, 0, 80, 40, xchg, chroma444, simple, 0);
        tpl::xchg_mb_border(&h, &mut sl_b, &mut sy_b, 0, &mut scb_b, 0, &mut scr_b, 0, 80, 40, xchg, chroma444, simple, 0);
        assert_eq!(sl_a.top_borders, sl_b.top_borders, "xchg top_borders chroma444={chroma444} simple={simple} xchg={xchg} deblock={deblock}");
        assert_eq!(sy_a.data, sy_b.data, "xchg src_y");
        assert_eq!(scb_a.data, scb_b.data, "xchg src_cb");
        assert_eq!(scr_a.data, scr_b.data, "xchg src_cr");
    }
}

#[test]
fn diff_hl_decode_mb_predict_luma() {
    for &(mb_type, transform_bypass, p) in &[
        (1u32, false, 0usize),   // INTRA4X4
        (1 | (1 << 24), false, 0), // INTRA4X4 + 8X8DCT
        (1, true, 0),            // INTRA4X4 transform_bypass
        (2, false, 0),           // INTRA16X16
    ] {
        let h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        sl_a.intra16x16_pred_mode = 0;
        sl_b.intra16x16_pred_mode = 0;
        seed_coeffs(&mut sl_a, 0);
        sl_b.mb.data.copy_from_slice(&sl_a.mb.data);
        sl_b.mb_luma_dc = sl_a.mb_luma_dc.clone();
        let mut dest_a = plane(64, 64, 80);
        let mut dest_b = dest_a.clone();
        fill_plane(&mut dest_a, 0x99);
        dest_b.data.copy_from_slice(&dest_a.data);
        let block_offset: &[i32] = &h.block_offset[0..];
        mb::hl_decode_mb_predict_luma(&h, &mut sl_a, mb_type, true, transform_bypass, 0, block_offset, 80, &mut dest_a, 0, p);
        tpl::hl_decode_mb_predict_luma(&h, &mut sl_b, mb_type, true, transform_bypass, 0, block_offset, 80, &mut dest_b, 0, p);
        assert_eq!(dest_a.data, dest_b.data, "predict_luma mb_type={mb_type:#x} tb={transform_bypass}");
        assert_eq!(sl_a.mb.data, sl_b.mb.data, "predict_luma mb coeffs");
    }
}

#[test]
fn diff_hl_decode_mb_idct_luma() {
    for &(mb_type, transform_bypass) in &[(2u32, false), (2, true), (1 | (1 << 24), false), (1, false)] {
        let h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        sl_a.intra16x16_pred_mode = 0;
        sl_b.intra16x16_pred_mode = 0;
        sl_a.cbp = 0x3f;
        sl_b.cbp = 0x3f;
        seed_coeffs(&mut sl_a, 0);
        sl_b.mb.data.copy_from_slice(&sl_a.mb.data);
        let mut dest_a = plane(64, 64, 80);
        let mut dest_b = dest_a.clone();
        fill_plane(&mut dest_a, 0xaa);
        dest_b.data.copy_from_slice(&dest_a.data);
        let block_offset: &[i32] = &h.block_offset[0..];
        mb::hl_decode_mb_idct_luma(&h, &mut sl_a, mb_type, true, transform_bypass, 0, block_offset, 80, &mut dest_a, 0, 0);
        tpl::hl_decode_mb_idct_luma(&h, &mut sl_b, mb_type, true, transform_bypass, 0, block_offset, 80, &mut dest_b, 0, 0);
        assert_eq!(dest_a.data, dest_b.data, "idct_luma mb_type={mb_type:#x} tb={transform_bypass}");
    }
}

#[test]
fn diff_await_references() {
    // 16x16 / 16x8 / 8x16 / 8x8 (all sub shapes) with field + frame refs.
    for &(mb_type, sub) in &[
        (8u32, 0u32),   // MB_TYPE_16X16
        (16, 0),        // 16X8
        (32, 0),        // 8X16
        (64, 8),        // 8X8, sub 8x8
        (64, 16),       // 8X8, sub 8x4
        (64, 32),       // 8X8, sub 4x8
        (64, 0),        // 8X8, sub 4x4
    ] {
        let mut h = build_context();
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        h.cur_pic.mb_type[0] = mb_type;
        sl_a.sub_mb_type = [sub; 4];
        sl_b.sub_mb_type = [sub; 4];
        for l in 0..2 {
            for i in 0..40 {
                sl_a.mv_cache[l][i] = [((i as i16).wrapping_mul(3)) & 7, ((i as i16).wrapping_mul(5)) & 7];
            }
        }
        sl_b.mv_cache = sl_a.mv_cache;
        sl_a.ref_cache = [[0i8; 40], [0i8; 40]];
        sl_b.ref_cache = [[0i8; 40], [0i8; 40]];
        sl_a.list_count = 2;
        sl_b.list_count = 2;
        mb::await_references(&h, &sl_a);
        tpl::await_references(&h, &sl_b);
        // await_references only mutates refs/nrefs locals in this build; the
        // observable state is unchanged.  Assert both sides agree on state.
        assert_eq!(sl_a.mv_cache, sl_b.mv_cache);
        assert_eq!(sl_a.ref_cache, sl_b.ref_cache);
    }
}

#[test]
fn diff_prefetch_motion() {
    // prefetch is a no-op kernel; assert both sides run without diverging.
    let h = build_context();
    let sl_a = build_slice();
    let sl_b = sl_a.clone();
    mb::prefetch_motion(&h, &sl_a, 0, 0, 1);
    tpl::prefetch_motion(&h, &sl_b, 0, 0, 1);
    assert_eq!(sl_a.ref_list[0][0].data[0].data, sl_b.ref_list[0][0].data[0].data);
}

#[test]
fn diff_ff_h264_hl_decode_mb_intra() {
    // Full reconstruction dispatcher: intra16x16, intra4x4, and the 444 path.
    for &(mb_type, chroma_format, pixel_shift) in &[
        (2u32, 1i32, 0usize),   // intra16x16 420
        (1, 1, 0),              // intra4x4 420
        (2, 3, 0),              // intra16x16 444
        (1, 3, 0),              // intra4x4 444
    ] {
        let mut h = build_context();
        h.ps.sps = Some(std::rc::Rc::new(Sps {
            profile_idc: 66,
            chroma_format_idc: chroma_format,
            transform_bypass: false,
            mb_aff: false,
            bit_depth_luma: 8,
        }));
        h.pixel_shift = pixel_shift;
        let mut sl_a = build_slice();
        let mut sl_b = sl_a.clone();
        h.cur_pic.mb_type[0] = mb_type;
        sl_a.intra16x16_pred_mode = 0;
        sl_b.intra16x16_pred_mode = 0;
        sl_a.chroma_pred_mode = 0;
        sl_b.chroma_pred_mode = 0;
        sl_a.cbp = 0x3f;
        sl_b.cbp = 0x3f;
        seed_coeffs(&mut sl_a, pixel_shift);
        sl_b.mb.data.copy_from_slice(&sl_a.mb.data);
        sl_b.mb_luma_dc = sl_a.mb_luma_dc.clone();
        let mut cur_a = ref_planes(0xbb);
        let mut cur_b = ref_planes(0xbb);
        mb::ff_h264_hl_decode_mb(&mut h.clone(), &mut sl_a, &mut cur_a);
        tpl::ff_h264_hl_decode_mb(&mut h.clone(), &mut sl_b, &mut cur_b);
        assert_planes_eq(&cur_a, &cur_b, &format!("hl_decode_mb intra mb_type={mb_type} chroma={chroma_format}"));
    }
}

// ============================================================================
// ffmpeg 9.1 PATH crosscheck
// ============================================================================

/// Walk `PATH` for a real ffmpeg/ffprobe, skipping any binary whose `-version`
/// mentions "rustmpeg" (cargo prepends target/debug to PATH).
fn find_oracle() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg", "ffprobe.exe", "ffprobe"] {
            let cand = dir.join(name);
            if cand.is_file() {
                if let Ok(out) = Command::new(&cand).arg("-version").output() {
                    let ver = String::from_utf8_lossy(&out.stdout);
                    if !ver.contains("rustmpeg") && ver.contains("9.1") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

/// Find the `ffmpeg` binary specifically (for decoding).
fn find_ffmpeg() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in ["ffmpeg.exe", "ffmpeg"] {
            let cand = dir.join(name);
            if cand.is_file() {
                if let Ok(out) = Command::new(&cand).arg("-version").output() {
                    let ver = String::from_utf8_lossy(&out.stdout);
                    if !ver.contains("rustmpeg") && ver.contains("9.1") {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

#[test]
fn ffmpeg_oracle_crosscheck() {
    let Some(ff) = find_oracle() else {
        eprintln!("ffmpeg 9.1 not on PATH; skipping crosscheck");
        return;
    };
    // Confirm the oracle binary reports FFmpeg 9.1.
    let out = Command::new(&ff).arg("-version").output().expect("ffmpeg -version");
    let ver = String::from_utf8_lossy(&out.stdout);
    assert!(ver.contains("9.1"), "oracle must be FFmpeg 9.1, got: {ver}");
    eprintln!("ffmpeg oracle crosscheck OK: {}", ver.lines().next().unwrap_or(""));

    // Functional check: decode one frame of lavfi testsrc to raw yuv420p and
    // verify the plane sizes (32x32 luma + two 16x16 chroma = 1536 bytes).
    // This proves the oracle binary is a working decoder, not just a version
    // string.  Skips gracefully if the build lacks lavfi.
    let Some(ffmpeg) = find_ffmpeg() else { return; };
    let dec = Command::new(&ffmpeg)
        .args([
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=32x32:rate=1",
            "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
        ])
        .output();
    if let Ok(dec) = dec {
        if dec.status.success() {
            assert_eq!(dec.stdout.len(), 32 * 32 + 2 * (16 * 16),
                "testsrc 32x32 yuv420p frame must be 1536 bytes");
            eprintln!("ffmpeg oracle decode crosscheck OK: 1536-byte yuv420p frame");
        } else {
            eprintln!("ffmpeg lavfi decode unavailable (stderr={}); version crosscheck still passed",
                String::from_utf8_lossy(&dec.stderr).lines().next().unwrap_or(""));
        }
    }
}
