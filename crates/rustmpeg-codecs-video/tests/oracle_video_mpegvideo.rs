//! Oracle tests for `libavcodec/mpegvideo.c` (FFmpeg release/9.1).
//!
//! # Primary oracle: gcc-compiled C ground truth
//!
//! `oracle_video_mpegvideo_c.txt` is the output of a C harness that embeds
//! the *verbatim* release/9.1 `libavcodec/mpegvideo.c` function bodies
//! (`gray16` … `ff_set_qscale`, plus `ff_init_scantable` from
//! `mpegvideo_unquantize.c`, `ff_mpv_framesize_alloc` /
//! `ff_mpv_unref_picture` from `mpegpicture.c`, `ff_er_init` from
//! `error_resilience.c` and `ff_mpeg_er_init` from `mpeg_er.c`) with only
//! the surrounding struct definitions and external dependencies stubbed.
//! The harness was compiled with gcc 15.2.0 (MSYS2 ucrt64) and run
//! natively; every scalar, buffer and table below is compared against
//! that ground truth. The harness source lives in the porting agent's
//! scratch dir (it is not part of the repo); the fixture it produced is
//! committed here so the tests are self-contained.
//!
//! # Secondary oracle: system FFmpeg 9.1
//!
//! When a system `ffmpeg`/`ffprobe` is present on `PATH` (candidates whose
//! `-version` mentions "rustmpeg" are skipped — cargo puts the workspace
//! `target` dir on `PATH`), small MPEG-1/MPEG-2 streams are encoded and
//! probed, and the picture dimensions reported by real FFmpeg are
//! cross-checked against `ff_mpv_init_context_frame`.
//!
//! # Documented deviations from the C oracle
//!
//! * `thread_context[0]`: C sets it to `s` (self-pointer); safe Rust
//!   cannot self-reference, so the port uses `None`. Upstream only writes
//!   this slot, never reads it.
//! * `active_thread_type`: the crate has no slice-threading framework, so
//!   it is always 0. C-oracle cases that set
//!   `FF_THREAD_SLICE` (`ctx.17`…`ctx.19`) therefore differ in
//!   `slice_context_count` only; that key is skipped for them.
//! * `ff_update_duplicate_context` pointer-identity keys
//!   (`update.dc_restored`, `update.ac_restored`, `update.dc_base_is_src`,
//!   `update.ac_base_is_src`): the Rust port deep-clones buffers
//!   (C `memcpy` is shallow) and stores offsets, not pointers. The
//!   restored *offset* values are compared instead.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::doc_markdown,
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::type_complexity,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::unused_self,
    clippy::assert_is_empty,
    clippy::map_unwrap_or,
    clippy::redundant_closure
)]

use rustmpeg_codecs_video::mpegvideo::*;
use rustmpeg_codecs_video::h263_tables::{ALTERNATE_VERTICAL_SCAN, DEFAULT_CHROMA_QSCALE_TABLE};
use rustmpeg_codecs_video::mathtables::FF_ZIGZAG_DIRECT;
use rustmpeg_codec_core::avcodec::{
    avcodec_alloc_context3, AV_CODEC_EXPORT_DATA_MVS, AV_CODEC_FLAG_INTERLACED_ME,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_H263, AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4,
};
use rustmpeg_codec_core::mpegutils::{PICT_BOTTOM_FIELD, PICT_FRAME, PICT_TOP_FIELD};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Parse the C oracle fixture into `key -> value` (last occurrence wins).
fn c_oracle() -> HashMap<String, String> {
    let text = include_str!("oracle_video_mpegvideo_c.txt");
    let mut map = HashMap::new();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        map.insert(k.to_string(), v.to_string());
    }
    map
}

fn oracle<'a>(map: &'a HashMap<String, String>, key: &str) -> &'a str {
    map.get(key)
        .unwrap_or_else(|| panic!("C oracle missing key {key}"))
}

fn hex_bytes(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        use std::fmt::Write;
        let _ = write!(s, "{x:02x}");
    }
    s
}

fn hex_i32(v: &[i32]) -> String {
    let mut s = String::with_capacity(v.len() * 8);
    for &x in v {
        use std::fmt::Write;
        let _ = write!(s, "{:08x}", x as u32);
    }
    s
}

fn new_ctx(pix_fmt: i32) -> MpegEncContext {
    let s = MpegEncContext::default();
    s.avctx.borrow_mut().set_pix_fmt(pix_fmt);
    s
}

// ============================================================================
// ff_set_qscale
// ============================================================================

#[test]
fn c_ff_set_qscale_default_tables() {
    let map = c_oracle();
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.chroma_qscale_table = &DEFAULT_CHROMA_QSCALE_TABLE;
    s.y_dc_scale_table = &[8u8; 32];
    s.c_dc_scale_table = &[8u8; 32];
    for q in -3..=35 {
        ff_set_qscale(&mut s, q);
        let want = oracle(&map, &format!("qscale.{q}"));
        let got = format!("{},{},{},{}", s.qscale, s.chroma_qscale, s.y_dc_scale, s.c_dc_scale);
        assert_eq!(got, want, "qscale.{q}");
    }
}

#[test]
fn c_ff_set_qscale_h263_aic_tables() {
    let map = c_oracle();
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.chroma_qscale_table = &rustmpeg_codecs_video::h263_tables::H263_CHROMA_QSCALE_TABLE;
    s.y_dc_scale_table = &rustmpeg_codecs_video::h263_tables::AIC_DC_SCALE_TABLE;
    s.c_dc_scale_table = &rustmpeg_codecs_video::h263_tables::AIC_DC_SCALE_TABLE;
    for q in 0..=31 {
        ff_set_qscale(&mut s, q);
        let want = oracle(&map, &format!("qscale_aic.{q}"));
        let got = format!("{},{},{},{}", s.qscale, s.chroma_qscale, s.y_dc_scale, s.c_dc_scale);
        assert_eq!(got, want, "qscale_aic.{q}");
    }
}

// ============================================================================
// ff_init_scantable / ff_mpv_idct_init
// ============================================================================

#[test]
fn c_ff_mpv_idct_init() {
    let map = c_oracle();
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.codec_id = AV_CODEC_ID_MPEG4;
    s.studio_profile = 1;
    s.alternate_scan = 0;
    ff_mpv_idct_init(&mut s);
    assert_eq!(
        hex_bytes(&s.intra_scantable.permutated),
        oracle(&map, "idct_init.zigzag.permutated")
    );
    assert_eq!(
        hex_bytes(&s.intra_scantable.raster_end),
        oracle(&map, "idct_init.zigzag.raster_end")
    );
    assert_eq!(
        hex_bytes(&s.inter_scantable.permutated),
        oracle(&map, "idct_init.zigzag.inter_permutated")
    );
    assert_eq!(
        oracle(&map, "idct_init.mpeg4_studio"),
        if s.idsp.mpeg4_studio_profile { "1" } else { "0" }
    );

    s.alternate_scan = 1;
    ff_mpv_idct_init(&mut s);
    assert_eq!(
        hex_bytes(&s.intra_scantable.permutated),
        oracle(&map, "idct_init.alt.permutated")
    );
    assert_eq!(
        hex_bytes(&s.intra_scantable.raster_end),
        oracle(&map, "idct_init.alt.raster_end")
    );

    // non-MPEG4 codec: the flag is sticky (C never clears it)
    s.codec_id = AV_CODEC_ID_MPEG2VIDEO;
    s.studio_profile = 1;
    s.alternate_scan = 0;
    ff_mpv_idct_init(&mut s);
    assert_eq!(
        oracle(&map, "idct_init.mpeg2_studio"),
        if s.idsp.mpeg4_studio_profile { "1" } else { "0" }
    );
}

#[test]
fn c_ff_init_scantable_permutations() {
    let map = c_oracle();
    // libmpeg2 permutation (idct_algo == FF_IDCT_INT)
    let mut perm = [0u8; 64];
    for i in 0..64 {
        perm[i] = ((i & 0x38) | ((i & 6) >> 1) | ((i & 1) << 2)) as u8;
    }
    let mut st = ScanTable::default();
    ff_init_scantable(&perm, &mut st, &FF_ZIGZAG_DIRECT);
    assert_eq!(
        hex_bytes(&st.permutated),
        oracle(&map, "scantable.libmpeg2.permutated")
    );
    assert_eq!(
        hex_bytes(&st.raster_end),
        oracle(&map, "scantable.libmpeg2.raster_end")
    );
    // transpose permutation over the alternate vertical scan
    for i in 0..64 {
        perm[i] = (((i & 7) << 3) | (i >> 3)) as u8;
    }
    ff_init_scantable(&perm, &mut st, &ALTERNATE_VERTICAL_SCAN);
    assert_eq!(
        hex_bytes(&st.permutated),
        oracle(&map, "scantable.transpose_alt.permutated")
    );
    assert_eq!(
        hex_bytes(&st.raster_end),
        oracle(&map, "scantable.transpose_alt.raster_end")
    );
}

// ============================================================================
// ff_mpv_common_defaults
// ============================================================================

#[test]
fn c_ff_mpv_common_defaults() {
    let map = c_oracle();
    let mut s = MpegEncContext::default();
    s.slice_context_count = 7;
    s.progressive_frame = 0;
    s.progressive_sequence = 0;
    s.picture_structure = 0;
    ff_mpv_common_defaults(&mut s);
    assert_eq!(oracle(&map, "defaults.progressive_frame"), "1");
    assert_eq!(s.progressive_frame, 1);
    assert_eq!(oracle(&map, "defaults.progressive_sequence"), "1");
    assert_eq!(s.progressive_sequence, 1);
    assert_eq!(oracle(&map, "defaults.picture_structure"), "3");
    assert_eq!(s.picture_structure, PICT_FRAME);
    assert_eq!(oracle(&map, "defaults.slice_context_count"), "1");
    assert_eq!(s.slice_context_count, 1);
    assert_eq!(
        hex_bytes(&DEFAULT_CHROMA_QSCALE_TABLE),
        oracle(&map, "defaults.chroma_qscale_table")
    );
    assert_eq!(s.chroma_qscale_table, &DEFAULT_CHROMA_QSCALE_TABLE);
}

// ============================================================================
// ff_init_block_index
// ============================================================================

/// (w, h, mb_x, mb_y, bps, lowres, chroma_x, chroma_y, pict_struct,
/// linesize, uvlinesize) — mirrors the C harness case table.
const BLOCK_INDEX_CASES: [(i32, i32, i32, i32, i32, i32, i32, i32, i32, isize, isize); 20] = [
    (64, 48, 0, 0, 8, 0, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 0, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 3, 2, 8, 0, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 0, 1, 8, 0, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 2, 3, 8, 0, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 1, 1, 8, 0, 1, 1, PICT_BOTTOM_FIELD, 64, 32),
    /* mb_y even + PICT_TOP_FIELD (the av_assert1 parity check holds) */
    (64, 48, 0, 2, 8, 0, 1, 1, PICT_TOP_FIELD, 64, 32),
    /* mb_y even + PICT_TOP_FIELD, mb_x = 1 (parity check holds) */
    (64, 48, 1, 0, 8, 0, 1, 1, PICT_TOP_FIELD, 64, 32),
    (64, 48, 1, 0, 8, 1, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 2, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 3, 1, 1, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 10, 0, 1, 1, PICT_FRAME, 128, 64),
    (64, 48, 1, 0, 12, 0, 1, 1, PICT_FRAME, 128, 64),
    (64, 48, 1, 0, 9, 0, 1, 1, PICT_FRAME, 128, 64),
    (64, 48, 1, 0, 8, 0, 0, 0, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 0, 2, 2, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 0, 1, 0, PICT_FRAME, 64, 32),
    (64, 48, 1, 0, 8, 0, 0, 1, PICT_FRAME, 64, 32),
    (176, 144, 10, 8, 8, 0, 1, 1, PICT_FRAME, 176, 88),
    (1920, 1080, 119, 67, 8, 0, 1, 1, PICT_FRAME, 1920, 960),
];

#[test]
fn c_ff_init_block_index() {
    let map = c_oracle();
    for (ci, &(w, h, mb_x, mb_y, bps, lowres, cx, cy, ps, ls, uls)) in
        BLOCK_INDEX_CASES.iter().enumerate()
    {
        let mut s = new_ctx(AV_PIX_FMT_YUV420P);
        s.avctx.borrow_mut().set_option_int("bits_per_raw_sample", i64::from(bps));
        s.avctx.borrow_mut().set_option_int("lowres", i64::from(lowres));
        s.width = w;
        s.height = h;
        s.mb_width = (w + 15) / 16;
        s.mb_height = (h + 15) / 16;
        s.mb_stride = s.mb_width + 1;
        s.b8_stride = s.mb_width * 2 + 1;
        s.mb_x = mb_x;
        s.mb_y = mb_y;
        s.chroma_x_shift = cx;
        s.chroma_y_shift = cy;
        s.picture_structure = ps;
        s.cur_pic.linesize[0] = ls;
        s.cur_pic.linesize[1] = uls;
        s.cur_pic.data_offset = [0x1000, 0x2000, 0x3000];
        ff_init_block_index(&mut s);
        assert_eq!(
            hex_i32(&s.block_index),
            oracle(&map, &format!("block_index.{ci}")),
            "block_index.{ci}"
        );
        // dest offsets relative to the plane origins (the C harness prints
        // the pointer difference minus the fixed base offset)
        let got = format!(
            "{},{},{}",
            s.dest[0] - 0x1000,
            s.dest[1] - 0x2000,
            s.dest[2] - 0x3000
        );
        assert_eq!(got, oracle(&map, &format!("dest.{ci}")), "dest.{ci}");
    }
}

// ============================================================================
// ff_clean_intra_table_entries
// ============================================================================

#[test]
fn c_ff_clean_intra_table_entries() {
    let map = c_oracle();
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.b8_stride = 9;
    s.mb_stride = 5;
    s.mb_height = 4;
    s.mb_width = 4;
    s.mb_x = 1;
    s.mb_y = 1;
    s.block_index[0] = 9 * 2 - 2 + 2;
    s.block_index[1] = 9 * 2 - 1 + 2;
    s.block_index[2] = 9 * 3 - 2 + 2;
    s.block_index[3] = 9 * 3 - 1 + 2;
    s.block_index[4] = 5 * 2 + 9 * 4 * 2 + 1 - 1;
    s.block_index[5] = 5 * 7 + 9 * 4 * 2 + 1 - 1;
    s.dc_val_base = vec![-1i16; 512];
    s.dc_val = 10;
    s.ac_val_base = vec![[-1i16; 16]; 512];
    s.ac_val = 10;
    ff_clean_intra_table_entries(&mut s);
    // the C harness dumps the first 128 i32 of dc (256 i16) as raw
    // little-endian 32-bit words: i32_k = dc[2k] | dc[2k+1] << 16
    let dc_i32: Vec<i32> = s.dc_val_base[..256]
        .chunks_exact(2)
        .map(|c| {
            let lo = c[0] as u16 as u32;
            let hi = c[1] as u16 as u32;
            (lo | (hi << 16)) as i32
        })
        .collect();
    assert_eq!(hex_i32(&dc_i32), oracle(&map, "clean.dc"));
    for &row in &[0i32, 1, 18, 19, 27, 28, 29, 37, 38, 82, 92, 107, 117, 118, 130] {
        let bytes: Vec<u8> = s.ac_val_base[row as usize]
            .iter()
            .flat_map(|&x| x.to_ne_bytes())
            .collect();
        assert_eq!(
            hex_bytes(&bytes),
            oracle(&map, &format!("clean.ac{row}")),
            "clean.ac{row}"
        );
    }
}

// ============================================================================
// ff_mpv_init_context_frame
// ============================================================================

/// Mirrors the C harness `ctx` case table:
/// (w, h, codec_id, encoding, progressive_seq, msmpeg4_ver, h263_pred,
///  h263_aic, out_format, flags, export_side_data, active_thread_type,
///  thread_count, slices).
const CTX_CASES: [(i32, i32, i32, i32, i32, i32, i32, i32, i32, i64, i64, i64, i64, i64); 23] = [
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (62, 46, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (176, 144, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 1, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 1, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 1, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_H263, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_H263, 1, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 3, 0, 0, 0, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 6, 0, 0, 0, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, AV_CODEC_FLAG_INTERLACED_ME, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, AV_CODEC_EXPORT_DATA_MVS, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 1, 1, 0, 0, 0, 2, 0, 0, 0, 1, 4),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 0, 2, 0, 0, 2, 4, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 0, 2, 0, 0, 2, 64, 0),
    (64, 48, AV_CODEC_ID_MPEG4, 0, 1, 0, 0, 0, 2, 0, 0, 2, 2, 0),
    (0, 0, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (16, 16, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    (1920, 1088, AV_CODEC_ID_MPEG2VIDEO, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
];

#[test]
fn c_ff_mpv_init_context_frame() {
    let map = c_oracle();
    for (ci, &(w, h, codec_id, encoding, pseq, msmp, hpred, haic, fmt, flags, exp, atype, tc, sl)) in
        CTX_CASES.iter().enumerate()
    {
        let mut s = new_ctx(AV_PIX_FMT_YUV420P);
        s.avctx.borrow_mut().set_option_int("flags", flags);
        s.avctx.borrow_mut().set_option_int("export_side_data", exp);
        // active_thread_type is not settable in this port (always 0).
        s.avctx.borrow_mut().set_option_int("threads", tc);
        s.avctx.borrow_mut().set_option_int("slices", sl);
        s.width = w;
        s.height = h;
        s.codec_id = codec_id;
        s.encoding = encoding;
        s.progressive_sequence = pseq;
        s.msmpeg4_version = msmp;
        s.h263_pred = hpred;
        s.h263_aic = haic;
        s.out_format = match fmt {
            0 => OutputFormat::FmtMpeg1,
            1 => OutputFormat::FmtH261,
            2 => OutputFormat::FmtH263,
            3 => OutputFormat::FmtMjpeg,
            _ => OutputFormat::FmtSpeedhq,
        };
        let ret = ff_mpv_init_context_frame(&mut s);
        let tag = format!("ctx.{ci}");
        assert_eq!(ret, 0, "{tag}.ret");
        assert_eq!(oracle(&map, &format!("{tag}.ret")), "0");
        macro_rules! cmp {
            ($field:expr, $key:expr) => {
                assert_eq!(
                    $field.to_string(),
                    oracle(&map, &format!("{tag}.{}", $key)),
                    "{tag}.{}", $key
                );
            };
        }
        cmp!(s.mb_width, "mb_width");
        cmp!(s.mb_height, "mb_height");
        cmp!(s.mb_stride, "mb_stride");
        cmp!(s.b8_stride, "b8_stride");
        cmp!(s.h_edge_pos, "h_edge_pos");
        cmp!(s.v_edge_pos, "v_edge_pos");
        cmp!(s.mb_num, "mb_num");
        // active_thread_type != 0 in C: nb_slices differs (see module docs)
        if atype == 0 {
            cmp!(s.slice_context_count, "slice_context_count");
        }
        assert_eq!(
            format!(
                "{},{},{},{},{},{}",
                s.block_wrap[0], s.block_wrap[1], s.block_wrap[2],
                s.block_wrap[3], s.block_wrap[4], s.block_wrap[5]
            ),
            oracle(&map, &format!("{tag}.block_wrap")),
            "{tag}.block_wrap"
        );
        assert_eq!(
            format!(
                "{},{},{}",
                s.buffer_pools.alloc_mb_width,
                s.buffer_pools.alloc_mb_height,
                s.buffer_pools.alloc_mb_stride
            ),
            oracle(&map, &format!("{tag}.alloc_mb")),
            "{tag}.alloc_mb"
        );
        assert_eq!(
            format!(
                "{},{},{},{},{}",
                s.buffer_pools.mbskip_table_pool.is_some() as i32,
                s.buffer_pools.qscale_table_pool.is_some() as i32,
                s.buffer_pools.mb_type_pool.is_some() as i32,
                s.buffer_pools.motion_val_pool.is_some() as i32,
                s.buffer_pools.ref_index_pool.is_some() as i32
            ),
            oracle(&map, &format!("{tag}.pools")),
            "{tag}.pools"
        );
        assert_eq!(
            format!(
                "{},{}",
                (!s.cbp_table.is_empty()) as i32,
                (!s.pred_dir_table.is_empty()) as i32
            ),
            oracle(&map, &format!("{tag}.cbp")),
            "{tag}.cbp"
        );
        assert_eq!(
            (!s.coded_block_base.is_empty()) as i32,
            oracle(&map, &format!("{tag}.coded_block")).parse::<i32>().unwrap(),
            "{tag}.coded_block"
        );
        assert_eq!(
            (!s.ac_val_base.is_empty()) as i32,
            oracle(&map, &format!("{tag}.ac_val")).parse::<i32>().unwrap(),
            "{tag}.ac_val"
        );
        assert_eq!(
            (!s.dc_val_base.is_empty()) as i32,
            oracle(&map, &format!("{tag}.dc_val")).parse::<i32>().unwrap(),
            "{tag}.dc_val"
        );
        assert_eq!(
            format!(
                "{},{}",
                s.mbskip_table.len(),
                s.mbintra_table.len()
            ),
            oracle(&map, &format!("{tag}.mbskip_len")),
            "{tag}.mbskip_len"
        );
        assert_eq!(
            (!s.p_field_mv_table_base.is_empty()) as i32,
            oracle(&map, &format!("{tag}.field_mv")).parse::<i32>().unwrap(),
            "{tag}.field_mv"
        );
        if !s.p_field_mv_table_base.is_empty() {
            assert_eq!(
                format!(
                    "{},{},{},{}",
                    s.p_field_mv_table[0][0],
                    s.p_field_mv_table[0][1],
                    s.p_field_mv_table[1][0],
                    s.p_field_mv_table[1][1]
                ),
                oracle(&map, &format!("{tag}.field_mv_off")),
                "{tag}.field_mv_off"
            );
        }
        if !s.dc_val_base.is_empty() {
            assert_eq!(
                s.dc_val.to_string(),
                oracle(&map, &format!("{tag}.dc_val_off")),
                "{tag}.dc_val_off"
            );
            assert_eq!(
                s.dc_val_base.len().to_string(),
                oracle(&map, &format!("{tag}.dc_val_n")),
                "{tag}.dc_val_n"
            );
            assert_eq!(
                s.dc_val_base[0].to_string(),
                oracle(&map, &format!("{tag}.dc_val_first")),
                "{tag}.dc_val_first"
            );
            assert_eq!(
                s.dc_val_base[s.dc_val_base.len() - 1].to_string(),
                oracle(&map, &format!("{tag}.dc_val_last")),
                "{tag}.dc_val_last"
            );
            assert_eq!(
                s.dc_val_base[s.dc_val_base.len() / 2].to_string(),
                oracle(&map, &format!("{tag}.dc_val_mid")),
                "{tag}.dc_val_mid"
            );
        }
        if !s.ac_val_base.is_empty() {
            assert_eq!(
                s.ac_val.to_string(),
                oracle(&map, &format!("{tag}.ac_val_off")),
                "{tag}.ac_val_off"
            );
        }
        assert_eq!(
            hex_i32(&s.mb_index2xy),
            oracle(&map, &format!("{tag}.mb_index2xy")),
            "{tag}.mb_index2xy"
        );
        // ff_mpv_free_context_frame + common_end exercise the free paths
        ff_mpv_free_context_frame(&mut s);
        assert!(s.dc_val_base.is_empty());
        assert!(s.ac_val_base.is_empty());
        assert!(s.mb_index2xy.is_empty());
        assert!(s.mbskip_table.is_empty());
        assert!(s.mbintra_table.is_empty());
        assert!(s.buffer_pools.qscale_table_pool.is_none());
        assert!(s.buffer_pools.mb_type_pool.is_none());
        assert!(s.buffer_pools.motion_val_pool.is_none());
        assert!(s.buffer_pools.ref_index_pool.is_none());
        assert!(s.buffer_pools.mbskip_table_pool.is_none());
        assert_eq!(s.linesize, 0);
        assert_eq!(s.uvlinesize, 0);
    }
}

// ============================================================================
// ff_mpv_init_duplicate_contexts
// ============================================================================

const DUP_CASES: [(i32, i32); 15] = [
    (3, 1), (3, 2), (3, 3), (3, 4), (4, 3), (5, 2), (5, 3), (5, 4), (5, 5), (7, 3), (1, 2),
    (2, 2), (10, 4), (10, 7), (10, 32),
];

#[test]
fn c_ff_mpv_init_duplicate_contexts() {
    let map = c_oracle();
    for (ci, &(mb_height, nb_slices)) in DUP_CASES.iter().enumerate() {
        let mut s = new_ctx(AV_PIX_FMT_YUV420P);
        s.mb_height = mb_height;
        s.slice_context_count = nb_slices;
        s.slice_ctx_size = 0;
        let ret = ff_mpv_init_duplicate_contexts(&mut s);
        let tag = format!("dup.{ci}");
        assert_eq!(ret, 0, "{tag}.ret");
        assert_eq!(oracle(&map, &format!("{tag}.ret")), "0");
        assert_eq!(
            s.start_mb_y.to_string(),
            oracle(&map, &format!("{tag}.start")),
            "{tag}.start"
        );
        assert_eq!(
            s.end_mb_y.to_string(),
            oracle(&map, &format!("{tag}.end")),
            "{tag}.end"
        );
        for i in 1..nb_slices {
            let ctx = s.thread_context[i as usize]
                .as_ref()
                .expect("duplicate context");
            let c = ctx.borrow();
            assert_eq!(
                format!("{},{}", c.start_mb_y, c.end_mb_y),
                oracle(&map, &format!("{tag}.ctx{i}")),
                "{tag}.ctx{i}"
            );
        }
    }
}

// ============================================================================
// ff_update_duplicate_context / ff_mpv_framesize_alloc
// ============================================================================

#[test]
fn c_ff_update_duplicate_context() {
    let map = c_oracle();
    let mut src = new_ctx(AV_PIX_FMT_YUV420P);
    let mut dst = new_ctx(AV_PIX_FMT_YUV420P);
    src.width = 64;
    src.height = 48;
    src.linesize = 64;
    src.uvlinesize = 32;
    src.mb_width = 4;
    src.mb_height = 3;
    src.mb_stride = 5;
    src.b8_stride = 9;
    src.start_mb_y = 11;
    src.end_mb_y = 22;
    src.dc_val_base = vec![0i16; 256];
    src.dc_val = 10;
    src.ac_val_base = vec![[0i16; 16]; 256];
    src.ac_val = 10;
    dst.dc_val_base = vec![0i16; 256];
    dst.dc_val = 20;
    dst.ac_val_base = vec![[0i16; 16]; 256];
    dst.ac_val = 20;
    dst.start_mb_y = 1;
    dst.end_mb_y = 2;
    let ret = ff_update_duplicate_context(&mut dst, &src);
    assert_eq!(ret, 0, "update.ret");
    assert_eq!(oracle(&map, "update.ret"), "0");
    // the backup/restore keeps dst's own dc_val/ac_val offsets
    assert_eq!(dst.start_mb_y, 1, "update.start");
    assert_eq!(dst.end_mb_y, 2, "update.end");
    assert_eq!(dst.dc_val, 20, "update.dc_val restored");
    assert_eq!(dst.ac_val, 20, "update.ac_val restored");
    assert_eq!(oracle(&map, "update.start"), "1");
    assert_eq!(oracle(&map, "update.end"), "2");
    assert_eq!(oracle(&map, "update.dc_restored"), "1");
    assert_eq!(oracle(&map, "update.ac_restored"), "1");
    assert_eq!(dst.mb_width.to_string(), oracle(&map, "update.mb_width"));
    assert_eq!(dst.linesize.to_string(), oracle(&map, "update.linesize"));
    assert_eq!(
        dst.sc.linesize.to_string(),
        oracle(&map, "update.sc_linesize")
    );
    assert_eq!(
        (dst.sc.edge_emu_buffer.is_some()) as i32,
        oracle(&map, "update.sc_edge").parse::<i32>().unwrap()
    );
    assert_eq!(
        (dst.sc.scratchpad_buf.is_some()) as i32,
        oracle(&map, "update.sc_scratch").parse::<i32>().unwrap()
    );
    assert_eq!(
        dst.sc.obmc_scratchpad.map(|v| v as i64).unwrap_or(-1),
        oracle(&map, "update.sc_obmc").parse::<i64>().unwrap()
    );
    // larger linesize -> reallocation
    src.linesize = 128;
    let ret = ff_update_duplicate_context(&mut dst, &src);
    assert_eq!(ret, 0, "update2.ret");
    assert_eq!(
        dst.sc.linesize.to_string(),
        oracle(&map, "update2.sc_linesize")
    );
    // too-small linesize -> AVERROR_PATCHWELCOME
    src.linesize = 8;
    dst.sc.linesize = 0;
    let ret = ff_update_duplicate_context(&mut dst, &src);
    assert_eq!(
        ret,
        rustmpeg_util::AVERROR_PATCHWELCOME,
        "update3.ret"
    );
    assert_eq!(
        oracle(&map, "update3.ret"),
        rustmpeg_util::AVERROR_PATCHWELCOME.to_string()
    );
}

#[test]
fn c_ff_mpv_framesize_alloc() {
    let map = c_oracle();
    let avctx = avcodec_alloc_context3(None);
    let mut sc = ScratchpadContext::default();
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 0), 0);
    assert_eq!(oracle(&map, "framesize.0.ret"), "0");
    assert_eq!(
        ff_mpv_framesize_alloc(&avctx, &mut sc, 8),
        rustmpeg_util::AVERROR_PATCHWELCOME
    );
    assert_eq!(
        oracle(&map, "framesize.8.ret"),
        rustmpeg_util::AVERROR_PATCHWELCOME.to_string()
    );
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
    assert_eq!(sc.linesize.to_string(), oracle(&map, "framesize.24.linesize"));
    assert_eq!(
        (sc.edge_emu_buffer.is_some()) as i32,
        oracle(&map, "framesize.24.edge").parse::<i32>().unwrap()
    );
    assert_eq!(
        (sc.scratchpad_buf.is_some()) as i32,
        oracle(&map, "framesize.24.scratch").parse::<i32>().unwrap()
    );
    assert_eq!(
        sc.obmc_scratchpad.map(|v| v as i64).unwrap_or(-1),
        oracle(&map, "framesize.24.obmc_off").parse::<i64>().unwrap()
    );
    // same linesize again: no-op (early return)
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 24), 0);
    // smaller linesize: no-op
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 16), 0);
    assert_eq!(
        sc.linesize.to_string(),
        oracle(&map, "framesize.16b.linesize")
    );
    // larger linesize: realloc
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, 100), 0);
    assert_eq!(
        sc.linesize.to_string(),
        oracle(&map, "framesize.100.linesize")
    );
    // negative linesize
    assert_eq!(ff_mpv_framesize_alloc(&avctx, &mut sc, -100), 0);
    assert_eq!(
        sc.linesize.to_string(),
        oracle(&map, "framesize.-100.linesize")
    );
}

// ============================================================================
// ff_mpv_common_init / ff_mpv_common_end
// ============================================================================

#[test]
fn c_ff_mpv_common_init_end() {
    let map = c_oracle();
    // pix_fmt NONE -> EINVAL
    let mut s = MpegEncContext::default();
    let ret = ff_mpv_common_init(&mut s);
    assert_eq!(ret, rustmpeg_util::averror(22), "common.none.ret");
    assert_eq!(oracle(&map, "common.none.ret"), "-22");
    // zero dimensions + valid pix_fmt -> OK
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    let ret = ff_mpv_common_init(&mut s);
    assert_eq!(ret, 0, "common.zero.ret");
    assert_eq!(oracle(&map, "common.zero.ret"), "0");
    assert_eq!(
        s.context_initialized.to_string(),
        oracle(&map, "common.zero.initialized")
    );
    assert_eq!(
        s.chroma_x_shift.to_string(),
        oracle(&map, "common.zero.cx"),
        "common.zero.cx"
    );
    assert_eq!(
        s.chroma_y_shift.to_string(),
        oracle(&map, "common.zero.cy"),
        "common.zero.cy"
    );
    assert_eq!(
        s.slice_context_count.to_string(),
        oracle(&map, "common.zero.tc")
    );
    // C: thread_context[0] == s; the port uses None (self-pointer).
    assert!(s.thread_context[0].is_none());
    ff_mpv_common_end(&mut s);
    assert_eq!(
        s.context_initialized.to_string(),
        oracle(&map, "common.zero.after_end.initialized")
    );
    assert_eq!(
        s.slice_context_count.to_string(),
        oracle(&map, "common.zero.after_end.tc")
    );
    // 64x48 decoder
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.width = 64;
    s.height = 48;
    let ret = ff_mpv_common_init(&mut s);
    assert_eq!(ret, 0, "common.64x48.ret");
    assert_eq!(
        s.mb_width.to_string(),
        oracle(&map, "common.64x48.mb_width"),
        "common.64x48.mb_width"
    );
    assert_eq!(
        s.mb_height.to_string(),
        oracle(&map, "common.64x48.mb_height"),
        "common.64x48.mb_height"
    );
    assert_eq!(
        s.chroma_x_shift.to_string(),
        oracle(&map, "common.64x48.cx"),
        "common.64x48.cx"
    );
    assert_eq!(
        s.chroma_y_shift.to_string(),
        oracle(&map, "common.64x48.cy"),
        "common.64x48.cy"
    );
    assert_eq!(
        s.slice_context_count.to_string(),
        oracle(&map, "common.64x48.tc")
    );
    assert_eq!(
        s.start_mb_y.to_string(),
        oracle(&map, "common.64x48.start"),
        "common.64x48.start"
    );
    assert_eq!(
        s.end_mb_y.to_string(),
        oracle(&map, "common.64x48.end"),
        "common.64x48.end"
    );
    ff_mpv_common_end(&mut s);
    // invalid dimensions -> EINVAL
    let mut s = new_ctx(AV_PIX_FMT_YUV420P);
    s.width = i32::MAX;
    s.height = i32::MAX;
    let ret = ff_mpv_common_init(&mut s);
    assert_eq!(ret, rustmpeg_util::averror(22), "common.big.ret");
    assert_eq!(oracle(&map, "common.big.ret"), "-22");
}

// ============================================================================
// Secondary oracle: system FFmpeg 9.1 (skipped when absent)
// ============================================================================

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool. Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped.
fn system_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Encode a 2-frame `testsrc2` stream with the system ffmpeg, probe it with
/// ffprobe, and check that `ff_mpv_init_context_frame` derives the same
/// picture geometry real FFmpeg reports.
#[test]
fn system_ffmpeg_mpeg12_geometry() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };
    let Some(ffprobe) = system_bin("ffprobe") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };
    let dir = std::env::temp_dir().join(format!("rustmpeg_mpegvideo_oracle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // (width, height, codec, extra args, expected mb_height formula)
    let cases: [(&str, &str, &str, &[&str], fn(i32) -> i32); 4] = [
        ("64", "48", "mpeg1video", &[], |h| (h + 15) / 16),
        ("64", "48", "mpeg2video", &[], |h| (h + 15) / 16),
        ("62", "46", "mpeg1video", &[], |h| (h + 15) / 16),
        (
            "64",
            "48",
            "mpeg2video",
            &["-flags", "+ildct+ilme"],
            |h| (h + 31) / 32 * 2,
        ),
    ];

    for (ci, (w, h, codec, extra, mb_h)) in cases.iter().enumerate() {
        let w: i32 = w.parse().unwrap();
        let h: i32 = h.parse().unwrap();
        let ext = if *codec == "mpeg1video" { "m1v" } else { "m2v" };
        let out = dir.join(format!("case{ci}.{codec}.{ext}"));
        let mut args: Vec<String> = vec![
            "-hide_banner".into(),
            "-loglevel".into(),
            "error".into(),
            "-y".into(),
            "-f".into(),
            "lavfi".into(),
            "-i".into(),
            format!("testsrc2=size={w}x{h}:rate=25"),
            "-t".into(),
            "0.08".into(),
            "-c:v".into(),
            (*codec).into(),
            "-q:v".into(),
            "5".into(),
            // raw elementary stream muxer (same name as the codec)
            "-f".into(),
            (*codec).into(),
        ];
        args.extend(extra.iter().map(ToString::to_string));
        args.push(out.to_string_lossy().into_owned());
        let status = Command::new(&ffmpeg).args(&args).status().unwrap();
        assert!(status.success(), "ffmpeg encode case {ci} failed");

        // ffprobe the stream geometry
        let probe = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,codec_name",
                "-of",
                "csv=p=0",
            ])
            .arg(&out)
            .output()
            .unwrap();
        assert!(probe.status.success(), "ffprobe case {ci} failed");
        let text = String::from_utf8_lossy(&probe.stdout);
        let line = text.lines().next().unwrap_or("");
        // -of csv=p=0 emits the fields in stream-struct order:
        // codec_name,width,height
        let parts: Vec<&str> = line.split(',').collect();
        assert_eq!(parts.len(), 3, "ffprobe output {line:?}");
        assert_eq!(parts[0], *codec, "ffprobe codec case {ci}");
        let pw: i32 = parts[1].parse().unwrap();
        let ph: i32 = parts[2].parse().unwrap();
        assert_eq!(pw, w, "ffprobe width case {ci}");
        assert_eq!(ph, h, "ffprobe height case {ci}");

        // our context init must derive the same geometry
        let mut s = new_ctx(AV_PIX_FMT_YUV420P);
        s.width = pw;
        s.height = ph;
        s.codec_id = if *codec == "mpeg1video" {
            AV_CODEC_ID_MPEG1VIDEO
        } else {
            AV_CODEC_ID_MPEG2VIDEO
        };
        s.encoding = 0;
        ff_mpv_common_defaults(&mut s);
        // ff_mpv_common_defaults forces progressive_sequence = 1; the
        // interlaced case overrides it afterwards (like mpeg12dec.c does).
        s.progressive_sequence = i32::from(extra.is_empty());
        assert_eq!(ff_mpv_common_init(&mut s), 0, "case {ci}");
        assert_eq!(s.mb_width, (pw + 15) / 16, "mb_width case {ci}");
        assert_eq!(s.mb_height, mb_h(ph), "mb_height case {ci}");
        assert_eq!(s.h_edge_pos, s.mb_width * 16);
        assert_eq!(s.v_edge_pos, s.mb_height * 16);
        ff_mpv_common_end(&mut s);

        // decode with the system ffmpeg: the raw frame size must match
        let raw = Command::new(&ffmpeg)
            .args([
                "-v",
                "error",
                "-i",
            ])
            .arg(&out)
            .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
            .output()
            .unwrap();
        assert!(raw.status.success(), "ffmpeg decode case {ci} failed");
        let frame_size = (w * h * 3 / 2) as usize;
        assert!(
            raw.stdout.len() >= frame_size && raw.stdout.len() % frame_size == 0,
            "case {ci}: raw size {} not a multiple of {frame_size}",
            raw.stdout.len()
        );
        eprintln!(
            "case {ci}: {codec} {w}x{h} mb={},{} frames={}",
            (pw + 15) / 16,
            mb_h(ph),
            raw.stdout.len() / frame_size
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The C oracle fixture must be non-empty and well-formed (guard against a
/// truncated fixture silently passing).
#[test]
fn c_oracle_fixture_sanity() {
    let map = c_oracle();
    assert!(map.len() > 500, "oracle fixture too small: {}", map.len());
    for key in [
        "qscale.0",
        "idct_init.zigzag.permutated",
        "block_index.0",
        "clean.dc",
        "ctx.0.mb_index2xy",
        "dup.0.end",
        "update.ret",
        "common.64x48.mb_width",
        "framesize.24.obmc_off",
    ] {
        let _ = oracle(&map, key);
    }
}
