//! `rustmpeg-simd` â€” DSP kernels translated from FFmpeg x86/ARM assembly
//! to `std::arch` intrinsics, behind runtime CPU dispatch.
//!
//! Contract (see `.rustmpeg/contexts/ctx_simd_asm.md`):
//! - Every kernel has a scalar reference implementation that is always
//!   correct and is the differential oracle for the SIMD paths.
//! - SIMD paths use unaligned loads only (results identical to the asm
//!   `movdqa` paths; never fault on unaligned frame pointers).
//! - Wrapping arithmetic matches asm two's-complement semantics exactly.
//! - `unsafe` is confined to this crate, each block with a `// SAFETY:` note.
//! - Dispatch respects `rustmpeg_util::cpu` force/mask overrides, mirroring
//!   `av_force_cpu_flags` / `av_set_cpu_flags_mask` test behavior.

pub mod alacdsp;
pub mod audiodsp;
pub mod blockdsp;
pub mod bswapdsp;
pub mod dispatch;
pub mod exrdsp;
pub mod flacdsp;
pub mod g722dsp;
pub mod hpeldsp;
pub mod huffyuvdsp;
pub mod kernels;
pub mod lossless_audiodsp;
pub mod lossless_videodsp;
pub mod lpcdsp;
pub mod me_cmp;
pub mod mpegvideoencdsp;
pub mod pixblockdsp;
pub mod pixelops;
pub mod pixelutils;
pub mod pngdsp;
pub mod range_convert;
pub mod sbcdsp;
pub mod svq1encdsp;
pub mod takdsp;
pub mod ttadsp;
pub mod utvideodsp;
pub mod videodsp;
pub mod vp3dsp;
pub mod vc1dsp_inv_trans;
pub mod vc1dsp_loopfilter;
pub mod vc1dsp_mc;
pub mod h263_loopfilter;
pub mod diracdsp;
pub mod dirac_dwt;
pub mod proresdsp;
pub mod jpeg2000dsp;
pub mod rv34dsp;
pub mod rv40dsp;
pub mod xvididct;
pub mod v210;
pub mod mlpdsp;
pub mod opusdsp;
pub mod synth_filter;
pub mod imdct36;
pub mod dnxhdenc;
pub mod bitpacked;
pub mod v210enc;
pub mod cavsidct;
pub mod cavs_qpel;
pub mod snowdsp;
pub mod vp6dsp;
pub mod vp8dsp;
pub mod h264dsp;
pub mod h264qpel;
pub mod h264intrapred;
pub mod h264deblock;
pub mod h264weight;
pub mod vorbisdsp;

pub use blockdsp::{
    clear_block, clear_block_scalar, clear_blocks, clear_blocks_scalar, fill_block_tab_16,
    fill_block_tab_16_scalar, fill_block_tab_8, fill_block_tab_8_scalar,
};
pub use bswapdsp::{bswap_buf, bswap_buf_scalar};
pub use dispatch::{cpu_flags, has_avx2, has_sse41, supports};
pub use lossless_audiodsp::{
    scalarproduct_and_madd_int16, scalarproduct_and_madd_int16_scalar,
    scalarproduct_and_madd_int32, scalarproduct_and_madd_int32_scalar,
};
pub use hpeldsp::{
    avg_no_rnd_pixels_x2, avg_no_rnd_pixels_x2_scalar, avg_no_rnd_pixels_xy2,
    avg_no_rnd_pixels_xy2_scalar, avg_no_rnd_pixels_y2, avg_no_rnd_pixels_y2_scalar, avg_pixels,
    avg_pixels_scalar, avg_pixels_x2, avg_pixels_x2_scalar, avg_pixels_xy2,
    avg_pixels_xy2_scalar, avg_pixels_y2, avg_pixels_y2_scalar, put_no_rnd_pixels_x2,
    put_no_rnd_pixels_x2_scalar, put_no_rnd_pixels_xy2, put_no_rnd_pixels_xy2_scalar,
    put_no_rnd_pixels_y2, put_no_rnd_pixels_y2_scalar, put_pixels, put_pixels_scalar,
    put_pixels_x2, put_pixels_x2_scalar, put_pixels_xy2, put_pixels_xy2_scalar, put_pixels_y2,
    put_pixels_y2_scalar,
};
pub use lossless_videodsp::{
    add_bytes, add_bytes_scalar, add_gradient_pred, add_gradient_pred_scalar, add_left_pred,
    add_left_pred_scalar,
};
pub use me_cmp::{
    block_sad, block_sad_scalar, block_sse, block_sse_scalar, hadamard8_diff,
    hadamard8_diff16, hadamard8_diff16_scalar, hadamard8_diff_scalar, hf_noise16,
    hf_noise16_scalar, hf_noise8, hf_noise8_scalar, median_sad16, median_sad16_scalar,
    median_sad8, median_sad8_scalar, sad_x2, sad_x2_scalar, sad_xy2, sad_xy2_scalar, sad_y2,
    sad_y2_scalar, sum_abs_dctelem, sum_abs_dctelem_scalar, vsad_intra, vsad_intra_scalar,
};
pub use mpegvideoencdsp::{
    pix_norm1, pix_norm1_scalar, pix_sum, pix_sum_scalar,
};
pub use pixblockdsp::{diff_pixels, diff_pixels_scalar, get_pixels, get_pixels_scalar};
pub use pixelops::{sad_u16, sad_u16_scalar, ssd_u8, ssd_u8_scalar, sum_u8, sum_u8_scalar};
pub use pixelutils::{
    sad_8x8, sad_8x8_scalar, sad_16x16, sad_16x16_scalar, sad_32x32, sad_32x32_scalar,
    sad_block_scalar,
};
pub use range_convert::{
    chr_range_from_jpeg8, chr_range_from_jpeg8_scalar, chr_range_from_jpeg16,
    chr_range_from_jpeg16_scalar, chr_range_to_jpeg8, chr_range_to_jpeg8_scalar,
    chr_range_to_jpeg16, chr_range_to_jpeg16_scalar, lum_range_from_jpeg8,
    lum_range_from_jpeg8_scalar, lum_range_from_jpeg16, lum_range_from_jpeg16_scalar,
    lum_range_to_jpeg8, lum_range_to_jpeg8_scalar, lum_range_to_jpeg16, lum_range_to_jpeg16_scalar,
};
pub use videodsp::{emulated_edge_mc, emulated_edge_mc_scalar};
pub use vp3dsp::{
    idct_add, idct_add_scalar, idct_dc_add, idct_dc_add_scalar, idct_put, idct_put_scalar,
    put_no_rnd_pixels_l2, put_no_rnd_pixels_l2_scalar,
};


pub use alacdsp::{
    append_extra_bits, append_extra_bits_scalar, append_extra_bits_stereo_scalar,
    decorrelate_stereo, decorrelate_stereo_scalar,
};
pub use audiodsp::{
    scalarproduct_int16, scalarproduct_int16_scalar, vector_clip_int32, vector_clip_int32_scalar,
    vector_clipf, vector_clipf_scalar,
};
pub use exrdsp::{
    predictor, predictor_scalar, reorder_pixels, reorder_pixels_scalar,
};
pub use flacdsp::{
    lpc_16, lpc_16_scalar, lpc_32, lpc_32_scalar, lpc_33, lpc_33_scalar, wasted_32,
    wasted_32_scalar, wasted_33, wasted_33_scalar,
};
pub use g722dsp::{apply_qmf, apply_qmf_scalar};
pub use huffyuvdsp::{
    add_hfyu_left_pred_bgr32, add_hfyu_left_pred_bgr32_scalar, add_hfyu_median_pred_int16,
    add_hfyu_median_pred_int16_scalar, add_int16, add_int16_scalar,
};
pub use takdsp::{
    decorrelate_ls, decorrelate_ls_scalar, decorrelate_sf, decorrelate_sf_scalar,
    decorrelate_sm, decorrelate_sm_scalar, decorrelate_sr, decorrelate_sr_scalar,
};
pub use ttadsp::{filter_process, filter_process_scalar};
pub use pngdsp::{
    add_bytes_l2, add_bytes_l2_scalar, add_paeth_prediction, add_paeth_prediction_scalar,
};
pub use svq1encdsp::{ssd_int8_vs_int16, ssd_int8_vs_int16_scalar};
pub use utvideodsp::{
    restore_rgb_planes, restore_rgb_planes10, restore_rgb_planes10_scalar,
    restore_rgb_planes_scalar,
};
pub use lpcdsp::{lpc_apply_welch_window, lpc_apply_welch_window_scalar};
pub use sbcdsp::{sbc_calc_scalefactors, sbc_calc_scalefactors_scalar};
