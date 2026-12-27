//! ITU H.263 bitstream encoder — literal port of FFmpeg release/9.1
//! `libavcodec/ituh263enc.c` (the H.263 / H.263+ / FLV1 / MSMPEG4 / RV10 /
//! RV20 / MPEG-4 shared bitstream writer).
//!
//! # Provenance
//!
//! The primary source is `libavcodec/ituh263enc.c` (release/9.1,
//! `6f15ff604593a812df10eb506960fe870557fc76`).  Every function defined in
//! that file is ported here:
//!
//! * `init_mv_penalty`, `init_uni_h263_rl_tab`, `h263_encode_init_static`,
//!   `ff_h263_get_mv_penalty` — the lazily-initialised static tables.
//! * `ff_h263_encode_motion`, `ff_h263_aspect_to_info`,
//!   `ff_h263_mpeg4_reset_dc`, `ff_h263_encode_gob_header`,
//!   `ff_clean_h263_qscales`, `ff_h263_update_mb`, `ff_h263_encode_init`,
//!   `ff_h263_encode_mba` — the public entry points.
//! * `h263_encode_picture_header`, `h263_encode_block`, `h263_encode_mb`,
//!   `h263p_encode_umotion`, `h263_pred_dc`, `flv2_encode_ac_esc` — the
//!   static bitstream writers (made `pub` so the oracle tests can drive
//!   them directly; upstream declares them `static`).
//! * `wrong_run[102]`, `dquant_code[5]`, `mv_penalty`, `umv_fcode_tab`,
//!   `uni_h263_intra_aic_rl_len`, `uni_h263_inter_rl_len` — the file-static
//!   tables.
//! * `h263_options` / `h263p_options` / `ff_h263_encoder` /
//!   `ff_h263p_encoder` — ported as data (`H263Option` + name/id/caps
//!   constants); the `AVOption`/`AVClass`/`FFCodec` registration machinery
//!   does not exist in this crate (see *Documented limits*).
//!
//! The inline helpers the file calls are ported from their own translation
//! units, verbatim:
//!
//! * `ff_h263_encode_motion_vector`, `get_p_cbp` — `libavcodec/h263enc.h`.
//! * `ff_h263_pred_motion` — `libavcodec/h263.c` (re-used from
//!   `crate::mpegvideo_enc`, which ports it literally).
//! * `ff_h263_update_motion_val` — `libavcodec/h263.c` (re-used from
//!   `crate::mpegvideo_enc`).
//! * `ff_h263dsp_init` — `libavcodec/h263dsp.c` (re-used from
//!   `crate::mpegvideo_enc`).
//! * `get_bits_diff` — inline in `libavcodec/mpegvideoenc.h`.
//! * `ff_match_2uint16` — `libavcodec/h263data.c` (private in
//!   `crate::mpegvideo_enc`; re-ported here).
//! * `ff_rl_init` / `RLTable` / `get_rl_index` — `libavcodec/rl.c` /
//!   `rl.h` (re-used from `rustmpeg_codec_core::rl`).
//! * `ff_permute_scantable` — `libavcodec/idctdsp.c` (re-used from
//!   `rustmpeg_codec_core::idctdsp`).
//!
//! The static table data comes from `crate::h263_tables` (a verbatim port of
//! release/9.1 `libavcodec/h263data.c` / `mpegvideodata.c`), verified
//! byte-for-byte against those headers.
//!
//! # Coverage / mapping onto the local model
//!
//! * The generic DCT encoder core (`libavcodec/mpegvideo_enc.c`) is ported in
//!   `crate::mpegvideo_enc`; this module is the codec-specific bitstream
//!   layer on top of it, exactly like upstream.  The full
//!   `MpegEncContext` / `MPVEncContext` / `MPVMainEncContext` / `Pb`
//!   (fixed-buffer `PutBitContext`) types from `crate::mpegvideo_enc` are
//!   used directly, so `ff_mpv_encode_init` / `ff_mpv_encode_picture` can
//!   drive this layer by installing `encode_picture_header =
//!   h263_encode_picture_header` and `encode_mb = h263_encode_mb`.
//! * C file-static globals (`mv_penalty`, `umv_fcode_tab`,
//!   `uni_h263_*_rl_len`, `ff_rl_intra_aic`, `ff_h263_rl_inter`) live in one
//!   `OnceLock<H263Statics>` initialised by `h263_encode_init_static()` —
//!   the Rust equivalent of upstream's `ff_thread_once(init_static_once,
//!   h263_encode_init_static)`.
//! * `s->c.dc_val` (a centred `int16_t*`) is `s.c.dc_val_base: OffTable<i16>`;
//!   every C index `k` becomes `dc_val_base.base[dc_val_base.off + k]`.
//! * `s->c.cur_pic.motion_val[dir]` / `.qscale_table` / `.mb_type` /
//!   `.mbskip_table` live inside the shared `MPVPicture`
//!   (`s.c.cur_pic.ptr: Option<Rc<RefCell<MPVPicture>>>`); access clones the
//!   `Rc` first (the crate forbids `unsafe`, so no self-referential
//!   pointers).
//! * `s->me.mv_penalty` is `Vec<[i32; 2*MAX_DMV+1]>` in this crate (upstream
//!   is `const uint8_t (*)[2*MAX_DMV+1]`); the rows are widened `u8 -> i32`
//!   at init, matching `crate::motion_est`'s centred-row convention.
//! * `s->intra_ac_vlc_length` etc. are `Vec<u8>` here (upstream `const
//!   uint8_t*`); the unified tables are copied out of the statics at init.
//!   The `+ 128*64` "last" pointer offset becomes a slice offset.
//! * `m->fcode_tab = umv_fcode_tab + MAX_MV` becomes
//!   `umv_fcode_tab[MAX_MV..].to_vec()` — the same convention
//!   `crate::mpegvideo_enc::mpv_encode_defaults` uses for
//!   `default_fcode_tab`.
//!
//! # Documented limits
//!
//! * **`CONFIG_H263_ENCODER` / `CONFIG_FLV_ENCODER` are assumed `1`.**  The
//!   crate has no `config_components.h`; the reference Gyan 9.1-full build
//!   enables both.  `CONFIG_H263_ENCODER` guards most of the file (the
//!   whole module is the H.263 encoder); `CONFIG_FLV_ENCODER` only selects
//!   the escape-code flavour inside `h263_encode_block` when
//!   `codec_id == AV_CODEC_ID_FLV1` (the FLV1 writer itself, `flvenc.c`, is
//!   not ported, so `ff_h263_encode_init`'s `AV_CODEC_ID_FLV1` case sets
//!   only `min_qcoeff`/`max_qcoeff` and leaves `encode_picture_header`
//!   unset — the generic core then returns `AVERROR_PATCHWELCOME`, exactly
//!   as it does for any unwired codec).
//! * **`ff_h263_encode_init` vs `crate::mpegvideo_enc::ff_h263_encode_init`.**
//!   `mpegvideo_enc.rs` already contains a *generic-fields-only* copy of
//!   `ff_h263_encode_init` (it sets `ac_esc_length`, `gob_index`,
//!   `min_qcoeff`/`max_qcoeff`, the DSP init and the permuted scan tables,
//!   but deliberately leaves the `encode_picture_header` / `encode_mb`
//!   callbacks unset and does not touch the RL / mv_penalty / fcode tables).
//!   `ff_mpv_encode_init` calls that copy.  This module's
//!   `ff_h263_encode_init` is the *full* upstream function; calling it after
//!   `ff_mpv_encode_init` installs the callbacks and the H.263-specific
//!   tables (it is idempotent w.r.t. the generic fields).  The two coexist
//!   because they live in different modules; wiring `ff_mpv_encode_init` to
//!   call this one is `mpegvideo_enc.rs`'s concern (forbidden to edit here).
//! * **`ff_h263_encode_mba` is *not* the MPEG-4 MBA.**  The private
//!   `crate::mpegvideo_enc::ff_h263_encode_mba` is a different (MPEG-4
//!   video-packet-style `mba % 33` / `mba / 33`) writer; upstream
//!   `ituh263enc.c::ff_h263_encode_mba` is the trivial `ff_mba_max` /
//!   `ff_mba_length` table lookup ported here.  Do not confuse them.
//! * **`ff_clean_h263_qscales` is the ituh263enc.c version.**  The private
//!   `crate::mpegvideo_enc::ff_clean_h263_qscales` ports the *mpeg4videoenc.c*
//!   variant (B-frame parity fixup); the `ituh263enc.c` variant (forward +
//!   backward smoothing plus the `CANDIDATE_MB_TYPE_INTER4V -> INTER`
//!   fixup for non-H263P) is ported here.
//! * **`av_assert1` / `av_assert2`.**  Upstream `av_assert1` is a
//!   `debug_assert!` here (ASSERT_LEVEL >= 1); `av_assert2` is compiled out
//!   (no-op), matching the crate convention.
//! * **`h263p_encode_umotion` shift width.**  `put_bits(pb, n_bits + 1,
//!   code)` with `n_bits` growing by 2 per loop iteration is only valid for
//!   `n_bits + 1 <= 31` (the C `put_bits` asserts `n <= 31`).  H.263+ UMV
//!   magnitudes are bounded well below that; adversarial `val` near
//!   `i32::MIN` is UB in C (`-val`) and is made wrapping here.
//! * **SIMD DSP overrides are not ported** (they belong to
//!   `rustmpeg-simd`); the C reference DSP paths from `rustmpeg_codec_core`
//!   are used, which are bit-exact with the asm kernels for all valid
//!   inputs.
//!
//! # Traps
//!
//! * `init_uni_h263_rl_tab` advances `len_tab` by **64** *before* indexing
//!   with the signed `level` (`len_tab += 64; // simplifies addressing`), so
//!   negative levels land at `64 + UNI_MPEG4_ENC_INDEX(last, run, -level)`.
//!   The port reproduces the `+64` offset explicitly (a plain
//!   `UNI_MPEG4_ENC_INDEX` would underflow for `run == 0`).
//! * `UNI_MPEG4_ENC_INDEX(last,run,level)` here is
//!   `last*128*64 + run*128 + level` — the *H.263* unified index, not
//!   mpeg4videoenc.c's `UNI_AC_ENC_INDEX(run,level) = run*128 + level`.
//! * `init_mv_penalty` uses `av_log2(code>>5)` only for `code >= 33`
//!   (the escape-length branch); `ff_mvtab[32][1] == 12` is hard-coded as
//!   the `12 /* ff_mvtab[32][1] */` comment says.
//! * `ff_h263_encode_motion` uses `sign_extend(val, 6 + f_code - 1)`
//!   (modulo encoding) before sign extraction; the shift count is
//!   `f_code - 1`, not `f_code`.
//! * `h263_encode_block`'s DC coefficient clamps to `[1, 254]` *in place*
//!   (`block[0] = ...`) and special-cases `level == 128` -> `0xff`.
//! * `h263_encode_block`'s escape writes `put_bits(8, 128)` then
//!   `put_sbits(5, slevel)` + `put_sbits(6, slevel>>5)` for `level >= 128`
//!   (the 8+5+6-bit escape), not the MPEG-4 12-bit escape.
//! * `h263_encode_mb`'s AIC DC prediction keeps `level` in `int16_t`
//!   (every arithmetic step truncates back to i16, exactly like C); the
//!   reconstruction `scale*level + pred_dc` is oddified (`|= 1`) then
//!   clipped to `[0, 2047]`.
//! * `h263_encode_mb`'s skip test is
//!   `(cbp | motion_x | motion_y | s->dquant | (s->c.mv_type - MV_TYPE_16X16)) == 0`
//!   — the `mv_type - 16x16` term, not just `mv_type`.
//! * `ff_h263_encode_mba`'s loop leaves `i == 6` when `mb_num - 1` exceeds
//!   every `ff_mba_max` entry; `ff_mba_length` has 7 entries precisely for
//!   that case.
//! * `ff_clean_h263_qscales` reads/writes `int8_t` qscale entries; the
//!   subtractions must be done in `int` (Rust `i8 - i8` would panic on
//!   overflow in debug).
//! * `ff_h263_update_mb` writes `MB_TYPE_8x8` = `1 << 6` = 64 (mpegutils.h).
//!   `crate::h263_tables::MB_TYPE_8X8` is `0x20` (that is `MB_TYPE_8x16`);
//!   the local constants here use the upstream values.
//! * `h263_encode_picture_header` computes `div`/`error`/`temp_ref` in
//!   64-bit then truncates to `int` (C implicit conversion) — the
//!   truncations are reproduced with explicit `as i32`.
//! * `ff_h263_aspect_to_info` returns `FF_ASPECT_EXTENDED` (15) for any SAR
//!   not in `ff_h263_pixel_aspect[1..5]`, and treats `num == 0 || den == 0`
//!   as `1/1`.

// This is a bit-exact port of C code: explicit narrowing/wrapping casts,
// short register names and C-style table indexing are intentional.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::items_after_statements,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_div_ceil,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::wildcard_imports,
    clippy::float_cmp,
    clippy::excessive_precision,
    clippy::missing_panics_doc,
    clippy::missing_errors_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::unused_self
)]

use crate::h263_tables as h263t;
use crate::mpegvideo_enc::{
    ff_h263_pred_motion, ff_h263_update_motion_val, ff_h263dsp_init, MpegEncContext, MPVEncContext,
    MPVMainEncContext, Pb,
};
use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_FLV1, AV_CODEC_ID_H263, AV_CODEC_ID_H263P, AV_CODEC_ID_MPEG4,
};
use rustmpeg_codec_core::idctdsp::ff_permute_scantable;
use rustmpeg_codec_core::rl::{ff_rl_init, RLTable, MAX_LEVEL, MAX_RUN};
use rustmpeg_util::{av_clip, av_cmp_q, av_log2, av_rescale_rnd, AVRational, AvRounding};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Constants (mpegvideo.h / mpegvideoenc.h / mpegutils.h / h263.h / h263data.h /
//            motion_est.h / avcodec.h / common.h / mathops.h)
// ---------------------------------------------------------------------------

/// `AV_PICTURE_TYPE_I` (avcodec.h).
const AV_PICTURE_TYPE_I: i32 = 1;
/// `AV_PICTURE_TYPE_P` (avcodec.h).
const AV_PICTURE_TYPE_P: i32 = 2;

/// `MV_TYPE_16X16` (mpegvideo.h).
const MV_TYPE_16X16: i32 = 0;
/// `MV_TYPE_8X8` (mpegvideo.h).
const MV_TYPE_8X8: i32 = 1;

/// `CANDIDATE_MB_TYPE_INTER` (mpegvideoenc.h).
const CANDIDATE_MB_TYPE_INTER: u16 = 1 << 1;
/// `CANDIDATE_MB_TYPE_INTER4V` (mpegvideoenc.h).
const CANDIDATE_MB_TYPE_INTER4V: u16 = 1 << 2;

/// `AV_CODEC_FLAG_PASS1` (avcodec.h).
const AV_CODEC_FLAG_PASS1: i32 = 1 << 9;

/// `FF_LAMBDA_SHIFT` (mpegvideoenc.h).
const FF_LAMBDA_SHIFT: i32 = 7;
/// `FF_MPV_FLAG_CBP_RD` (mpegvideoenc.h).
const FF_MPV_FLAG_CBP_RD: i32 = 0x0008;

/// `MAX_FCODE` (mpegvideoenc.h).
const MAX_FCODE: i32 = 7;
/// `MAX_MV` (motion_est.h, non-IA64).
const MAX_MV: i32 = 4096;
/// `MAX_DMV` (motion_est.h) = `2*MAX_MV`.
const MAX_DMV: i32 = 2 * MAX_MV;

/// `FF_ASPECT_EXTENDED` (h263.h).
const FF_ASPECT_EXTENDED: i32 = 15;
/// `H263_ESCAPE_CODE_LENGTH` (h263data.h).
const H263_ESCAPE_CODE_LENGTH: i32 = 7;

/// `MB_TYPE_INTRA` = `MB_TYPE_INTRA4x4` = `1 << 0` (mpegutils.h).
const MB_TYPE_INTRA: u32 = 1 << 0;
/// `MB_TYPE_16X16` = `1 << 3` (mpegutils.h).
const MB_TYPE_16X16: u32 = 1 << 3;
/// `MB_TYPE_8X8` = `1 << 6` (mpegutils.h).
const MB_TYPE_8X8: u32 = 1 << 6;
/// `MB_TYPE_FORWARD_MV` = `1 << 12` (mpegutils.h).
const MB_TYPE_FORWARD_MV: u32 = 1 << 12;

/// `CONFIG_H263_ENCODER` (config_components.h) — the reference build has it.
const CONFIG_H263_ENCODER: bool = true;
/// `CONFIG_FLV_ENCODER` (config_components.h) — the reference build has it.
const CONFIG_FLV_ENCODER: bool = true;

/// `H263_GOB_HEIGHT(h)` (h263.h).
#[inline]
fn h263_gob_height(h: i32) -> i32 {
    if h <= 400 {
        1
    } else if h <= 800 {
        2
    } else {
        4
    }
}

/// `sign_extend(val, bits)` (mathops.h).
#[inline]
fn sign_extend(val: i32, bits: u32) -> i32 {
    let shift = 32 - bits;
    (((val as u32) << shift) as i32) >> shift
}

/// `av_assert2` is compiled out in release FFmpeg; a no-op here.
#[inline]
fn av_assert2(_cond: bool) {}

/// `get_bits_diff(s)` (mpegvideoenc.h inline).
#[inline]
fn get_bits_diff(s: &mut MPVEncContext) -> i32 {
    let bits = s.pb.put_bits_count();
    let last = s.last_bits;
    s.last_bits = bits;
    bits - last
}

/// `ff_match_2uint16(tab, n, w, h)` (h263data.c).
fn ff_match_2uint16(tab: &[[u16; 2]], w: i32, h: i32) -> usize {
    for (i, ent) in tab.iter().enumerate() {
        if ent[0] as i32 == w && ent[1] as i32 == h {
            return i;
        }
    }
    tab.len()
}

// ---------------------------------------------------------------------------
// File-static tables
// ---------------------------------------------------------------------------

/// `dquant_code[5]` (ituh263enc.c).
const DQUANT_CODE: [i32; 5] = [1, 0, 9, 2, 3];

/// `wrong_run[102]` (ituh263enc.c).
const WRONG_RUN: [u8; 102] = [
    1, 2, 3, 5, 4, 10, 9, 8, 11, 15, 17, 16, 23, 22, 21, 20, 19, 18, 25, 24, 27, 26, 11, 7, 6, 1, 2,
    13, 2, 2, 2, 2, 6, 12, 3, 9, 1, 3, 4, 3, 7, 4, 1, 1, 5, 5, 14, 6, 1, 7, 1, 8, 1, 1, 1, 1, 10, 1,
    1, 5, 9, 17, 25, 24, 29, 33, 32, 41, 2, 23, 28, 31, 3, 22, 30, 4, 27, 40, 8, 26, 6, 39, 7, 38,
    16, 37, 15, 10, 11, 12, 13, 14, 1, 21, 20, 18, 19, 2, 1, 34, 35, 36,
];

/// Flatten a `[[u16; 2]; N]` VLC table into the flat `(code, len)` layout
/// `RLTable::table_vlc` expects (same `flat_vlc!` trick as `msmpeg4enc.rs`;
/// a generic `const fn` cannot use `N` in `2 * N` on the MSRV).
macro_rules! flat_vlc {
    ($name:ident, $n:expr, $src:expr) => {
        const $name: [u16; $n] = {
            let mut out = [0u16; $n];
            let mut i = 0;
            while i < $n / 2 {
                out[2 * i] = $src[i][0];
                out[2 * i + 1] = $src[i][1];
                i += 1;
            }
            out
        };
    };
}

flat_vlc!(INTER_VLC_FLAT, 206, h263t::INTER_VLC);
flat_vlc!(INTRA_VLC_AIC_FLAT, 206, h263t::INTRA_VLC_AIC);

/// `UNI_MPEG4_ENC_INDEX(last,run,level)` (ituh263enc.c) =
/// `last*128*64 + run*128 + level`.
#[inline]
fn uni_h263_enc_index(last: i32, run: i32, level: i32) -> i32 {
    last * 128 * 64 + run * 128 + level
}

/// The C file-static globals, owned by one `OnceLock` (the
/// `ff_thread_once(init_static_once, h263_encode_init_static)` equivalent).
#[derive(Debug)]
pub struct H263Statics {
    /// `mv_penalty[MAX_FCODE+1][MAX_DMV*2+1]` (u8 upstream).
    pub mv_penalty: [[u8; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize],
    /// `umv_fcode_tab[MAX_MV*2+1]`.
    pub umv_fcode_tab: [u8; (2 * MAX_MV + 1) as usize],
    /// `uni_h263_intra_aic_rl_len[64*64*2*2]`.
    pub uni_h263_intra_aic_rl_len: [u8; 64 * 64 * 2 * 2],
    /// `uni_h263_inter_rl_len[64*64*2*2]`.
    pub uni_h263_inter_rl_len: [u8; 64 * 64 * 2 * 2],
    /// `ff_rl_intra_aic` (h263data.c), `ff_rl_init`-initialised.
    pub rl_intra_aic: RLTable<'static>,
    /// `ff_h263_rl_inter` (h263data.c), `ff_rl_init`-initialised.
    pub rl_inter: RLTable<'static>,
}

/// `h263_encode_init_static()` (ituh263enc.c) — builds every static table.
fn h263_encode_init_static() -> H263Statics {
    let mut st = H263Statics {
        mv_penalty: [[0; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize],
        umv_fcode_tab: [0; (2 * MAX_MV + 1) as usize],
        uni_h263_intra_aic_rl_len: [0; 64 * 64 * 2 * 2],
        uni_h263_inter_rl_len: [0; 64 * 64 * 2 * 2],
        rl_intra_aic: RLTable::new(
            h263t::H263_RL_NB_ELEMS as i32,
            h263t::H263_RL_NON_LAST_CODES as i32,
            &INTRA_VLC_AIC_FLAT,
            &h263t::INTRA_RUN_AIC,
            &h263t::INTRA_LEVEL_AIC,
        ),
        rl_inter: RLTable::new(
            h263t::H263_RL_NB_ELEMS as i32,
            h263t::H263_RL_NON_LAST_CODES as i32,
            &INTER_VLC_FLAT,
            &h263t::INTER_RUN,
            &h263t::INTER_LEVEL,
        ),
    };
    if CONFIG_H263_ENCODER {
        // ff_rl_init(&ff_rl_intra_aic, rl_intra_table);
        ff_rl_init(&mut st.rl_intra_aic);
        // ff_h263_init_rl_inter() (h263.c) -> ff_rl_init(&ff_h263_rl_inter, ...)
        ff_rl_init(&mut st.rl_inter);

        init_uni_h263_rl_tab(&st.rl_intra_aic, &mut st.uni_h263_intra_aic_rl_len);
        init_uni_h263_rl_tab(&st.rl_inter, &mut st.uni_h263_inter_rl_len);

        // memset(umv_fcode_tab, 1, sizeof(umv_fcode_tab));
        st.umv_fcode_tab.fill(1);
    }
    init_mv_penalty(&mut st.mv_penalty);
    st
}

/// `h263_encode_init_static()` result (lazily initialised once).
pub fn h263_statics() -> &'static H263Statics {
    static ST: OnceLock<H263Statics> = OnceLock::new();
    ST.get_or_init(h263_encode_init_static)
}

/// `init_mv_penalty()` (ituh263enc.c).
fn init_mv_penalty(mv_penalty: &mut [[u8; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize]) {
    for f_code in 1..=MAX_FCODE {
        for mv in -MAX_DMV..=MAX_DMV {
            let len;
            if mv == 0 {
                len = 1; // ff_mvtab[0][1]
            } else {
                let bit_size = f_code - 1;
                let mut val = mv;
                if val < 0 {
                    val = -val;
                }
                val -= 1;
                let code = (val >> bit_size) + 1;
                if code < 33 {
                    len = i32::from(h263t::MVTAB[code as usize][1]) + 1 + bit_size;
                } else {
                    len = 12 /* ff_mvtab[32][1] */ + av_log2((code >> 5) as u32) + 2 + bit_size;
                }
            }
            mv_penalty[f_code as usize][(mv + MAX_DMV) as usize] = len as u8;
        }
    }
}

/// `init_uni_h263_rl_tab(rl, len_tab)` (ituh263enc.c).
///
/// The C `len_tab += 64` pointer advance is reproduced in [`uni_h263_enc_index`]'s
/// caller as a `+64` offset (see module docs *Traps*).
fn init_uni_h263_rl_tab(rl: &RLTable<'_>, len_tab: &mut [u8]) {
    av_assert2(MAX_LEVEL >= 64);
    av_assert2(MAX_RUN >= 63);

    // memset(len_tab, H263_ESCAPE_CODE_LENGTH + 1 + 6 + 8, sizeof(...));
    for b in len_tab.iter_mut() {
        *b = (H263_ESCAPE_CODE_LENGTH + 1 + 6 + 8) as u8;
    }

    // len_tab += 64; // simplifies addressing
    let idx = |last: i32, run: i32, level: i32| -> usize {
        let i = 64 + uni_h263_enc_index(last, run, level);
        debug_assert!(i >= 0 && (i as usize) < 64 * 64 * 2 * 2);
        i as usize
    };

    for i in 0..h263t::H263_RL_NB_ELEMS {
        let run = i32::from(rl.table_run[i]);
        let level = i32::from(rl.table_level[i]);
        let last = i32::from(i >= h263t::H263_RL_NON_LAST_CODES);
        let len = i32::from(rl.table_vlc[2 * i + 1]);

        len_tab[idx(last, run, level)] = (len + 1 /* sign */) as u8;
        len_tab[idx(last, run, -level)] = (len + 1) as u8;
    }
    for run in 0..MAX_RUN {
        let run = run as i32;
        len_tab[idx(0, run, 0)] = 0; // is this necessary?
        len_tab[idx(1, run, 0)] = 0;
    }
}

/// `ff_h263_get_mv_penalty()` (ituh263enc.c / h263enc.h).
pub fn ff_h263_get_mv_penalty()
-> &'static [[u8; (2 * MAX_DMV + 1) as usize]; (MAX_FCODE + 1) as usize] {
    &h263_statics().mv_penalty
}

// ---------------------------------------------------------------------------
// ff_h263_encode_motion / ff_h263_aspect_to_info
// ---------------------------------------------------------------------------

/// `ff_h263_encode_motion(pb, val, f_code)` (ituh263enc.c).
pub fn ff_h263_encode_motion(pb: &mut Pb, val: i32, f_code: i32) {
    if val == 0 {
        /* zero vector -- corresponds to ff_mvtab[0] */
        pb.put_bits(1, 1);
    } else {
        let bit_size = f_code - 1;
        let range = 1 << bit_size;
        /* modulo encoding */
        let mut val = sign_extend(val, (6 + bit_size) as u32);
        let mut sign = val >> 31;
        val = (val ^ sign) - sign;
        sign &= 1;

        val -= 1;
        let code = (val >> bit_size) + 1;
        let bits = val & (range - 1);

        pb.put_bits(
            i32::from(h263t::MVTAB[code as usize][1]) + 1,
            (u64::from(h263t::MVTAB[code as usize][0]) << 1) | u64::from(sign as u32),
        );
        if bit_size > 0 {
            pb.put_bits(bit_size, bits as u64);
        }
    }
}

/// `ff_h263_encode_motion_vector(s, x, y, f_code)` (h263enc.h inline).
pub fn ff_h263_encode_motion_vector(s: &mut MPVEncContext, x: i32, y: i32, f_code: i32) {
    ff_h263_encode_motion(&mut s.pb, x, f_code);
    ff_h263_encode_motion(&mut s.pb, y, f_code);
}

/// `ff_h263_aspect_to_info(aspect)` (ituh263enc.c / h263.h).
pub fn ff_h263_aspect_to_info(aspect: AVRational) -> i32 {
    let aspect = if aspect.num == 0 || aspect.den == 0 {
        AVRational::new(1, 1)
    } else {
        aspect
    };
    for i in 1..6 {
        if av_cmp_q(h263t::H263_PIXEL_ASPECT[i], aspect) == 0 {
            return i as i32;
        }
    }
    FF_ASPECT_EXTENDED
}

// ---------------------------------------------------------------------------
// h263_encode_picture_header
// ---------------------------------------------------------------------------

/// `h263_encode_picture_header(m)` (ituh263enc.c, `static` upstream).
pub fn h263_encode_picture_header(m: &mut MPVMainEncContext) -> i32 {
    let s = &mut m.s;
    let format;
    let temp_ref;
    let mut best_clock_code = 1;
    let mut best_divisor = 60;
    let mut best_error = i32::MAX;
    let custom_pcf;

    s.pb.assume_flushed();

    if s.c.codec_id == AV_CODEC_ID_H263P {
        for i in 0..2i32 {
            let div = (s.c.avctx.time_base.num as i64 * 1800000
                + 500 * s.c.avctx.time_base.den as i64)
                / ((1000 + i) as i64 * s.c.avctx.time_base.den as i64);
            let div = av_clip(div as i32, 1, 127);
            let error = (s.c.avctx.time_base.num as i64 * 1800000
                - (1000 + i) as i64 * s.c.avctx.time_base.den as i64 * div as i64)
                .abs()
                as i32;
            if error < best_error {
                best_error = error;
                best_divisor = div;
                best_clock_code = i;
            }
        }
    }
    custom_pcf = i32::from(best_clock_code != 1 || best_divisor != 60);
    let coded_frame_rate: i32 = 1800000;
    let coded_frame_rate_base: i32 = (1000 + best_clock_code) * best_divisor;

    s.pb.put_bits(22, 0x20); /* PSC */
    temp_ref = av_rescale_rnd(
        s.picture_number as i64,
        coded_frame_rate as i64 * s.c.avctx.time_base.num as i64, // FIXME use timestamp
        coded_frame_rate_base as i64 * s.c.avctx.time_base.den as i64,
        AvRounding::Zero,
    ) as i32;
    s.pb.put_sbits(8, temp_ref); /* TemporalReference */

    s.pb.put_bits(1, 1); /* marker */
    s.pb.put_bits(1, 0); /* H.263 id */
    s.pb.put_bits(1, 0); /* split screen off */
    s.pb.put_bits(1, 0); /* camera  off */
    s.pb.put_bits(1, 0); /* freeze picture release off */

    format = ff_match_2uint16(&h263t::H263_FORMAT, s.c.width, s.c.height) as i32;
    if s.c.codec_id != AV_CODEC_ID_H263P {
        /* H.263v1 */
        s.pb.put_bits(3, format as u64);
        s.pb.put_bits(
            1,
            i32::from(s.c.pict_type == AV_PICTURE_TYPE_P) as u64,
        );
        /* By now UMV IS DISABLED ON H.263v1, since the restrictions
         * of H.263v1 UMV implies to check the predicted MV after
         * calculation of the current MB to see if we're on the limits */
        s.pb.put_bits(1, 0); /* Unrestricted Motion Vector: off */
        s.pb.put_bits(1, 0); /* SAC: off */
        s.pb.put_bits(1, s.c.obmc as u64); /* Advanced Prediction */
        s.pb.put_bits(1, 0); /* only I/P-frames, no PB-frame */
        s.pb.put_bits(5, s.c.qscale as u64);
        s.pb.put_bits(1, 0); /* Continuous Presence Multipoint mode: off */
    } else {
        let ufep = 1;
        /* H.263v2 */
        /* H.263 Plus PTYPE */

        s.pb.put_bits(3, 7);
        s.pb.put_bits(3, ufep); /* Update Full Extended PTYPE */
        if format == 8 {
            s.pb.put_bits(3, 6); /* Custom Source Format */
        } else {
            s.pb.put_bits(3, format as u64);
        }

        s.pb.put_bits(1, custom_pcf as u64);
        s.pb.put_bits(1, s.umvplus as u64); /* Unrestricted Motion Vector */
        s.pb.put_bits(1, 0); /* SAC: off */
        s.pb.put_bits(1, s.c.obmc as u64); /* Advanced Prediction Mode */
        s.pb.put_bits(1, s.c.h263_aic as u64); /* Advanced Intra Coding */
        s.pb.put_bits(1, s.loop_filter as u64); /* Deblocking Filter */
        s.pb.put_bits(1, s.h263_slice_structured as u64); /* Slice Structured */
        s.pb.put_bits(1, 0); /* Reference Picture Selection: off */
        s.pb.put_bits(1, 0); /* Independent Segment Decoding: off */
        s.pb.put_bits(1, s.alt_inter_vlc as u64); /* Alternative Inter VLC */
        s.pb.put_bits(1, s.modified_quant as u64); /* Modified Quantization: */
        s.pb.put_bits(1, 1); /* "1" to prevent start code emulation */
        s.pb.put_bits(3, 0); /* Reserved */

        s.pb.put_bits(
            3,
            i32::from(s.c.pict_type == AV_PICTURE_TYPE_P) as u64,
        );

        s.pb.put_bits(1, 0); /* Reference Picture Resampling: off */
        s.pb.put_bits(1, 0); /* Reduced-Resolution Update: off */
        s.pb.put_bits(1, s.c.no_rounding as u64); /* Rounding Type */
        s.pb.put_bits(2, 0); /* Reserved */
        s.pb.put_bits(1, 1); /* "1" to prevent start code emulation */

        /* This should be here if PLUSPTYPE */
        s.pb.put_bits(1, 0); /* Continuous Presence Multipoint mode: off */

        if format == 8 {
            /* Custom Picture Format (CPFMT) */
            let aspect_ratio_info =
                ff_h263_aspect_to_info(s.c.avctx.sample_aspect_ratio) as u32;

            s.pb.put_bits(4, aspect_ratio_info as u64);
            s.pb.put_bits(9, ((s.c.width >> 2) - 1) as u64);
            s.pb.put_bits(1, 1); /* "1" to prevent start code emulation */
            s.pb.put_bits(9, (s.c.height >> 2) as u64);
            if aspect_ratio_info == FF_ASPECT_EXTENDED as u32 {
                s.pb.put_bits(8, s.c.avctx.sample_aspect_ratio.num as u64);
                s.pb.put_bits(8, s.c.avctx.sample_aspect_ratio.den as u64);
            }
        }
        if custom_pcf != 0 {
            if ufep != 0 {
                s.pb.put_bits(1, best_clock_code as u64);
                s.pb.put_bits(7, best_divisor as u64);
            }
            s.pb.put_sbits(2, temp_ref >> 8);
        }

        /* Unlimited Unrestricted Motion Vectors Indicator (UUI) */
        if s.umvplus != 0 {
            //            put_bits(&s->pb,1,1); /* Limited according tables of Annex D */
            // FIXME check actual requested range
            s.pb.put_bits(2, 1); /* unlimited */
        }
        if s.h263_slice_structured != 0 {
            s.pb.put_bits(2, 0); /* no weird submodes */
        }

        s.pb.put_bits(5, s.c.qscale as u64);
    }

    s.pb.put_bits(1, 0); /* no PEI */

    if s.h263_slice_structured != 0 {
        s.pb.put_bits(1, 1);

        debug_assert!(s.c.mb_x == 0 && s.c.mb_y == 0); // av_assert1
        ff_h263_encode_mba(s);

        s.pb.put_bits(1, 1);
    }

    0
}

// ---------------------------------------------------------------------------
// ff_h263_mpeg4_reset_dc / ff_h263_encode_gob_header / ff_clean_h263_qscales
// ---------------------------------------------------------------------------

/// `ff_h263_mpeg4_reset_dc(s)` (ituh263enc.c).
pub fn ff_h263_mpeg4_reset_dc(s: &mut MPVEncContext) {
    let l_xy = s.c.block_index[2];
    let b8_stride = s.c.b8_stride;
    let u_xy = s.c.block_index[4];
    let v_xy = s.c.block_index[5];
    let mb_stride = s.c.mb_stride;
    let dc = &mut s.c.dc_val_base;
    let off = dc.off as i32;

    // The "- 1" is for the top-left entry
    let mut i = l_xy - 2 * b8_stride - 1;
    while i < l_xy {
        // AV_WN32A(dc + i, 1024 << 16 | 1024);  (little-endian: two i16 = 1024)
        let idx = (off + i) as usize;
        dc.base[idx] = 1024;
        dc.base[idx + 1] = 1024;
        i += 2;
    }

    let dc2 = v_xy - u_xy;
    let mut i = u_xy - mb_stride - 1;
    while i < u_xy {
        let idx = (off + i) as usize;
        dc.base[idx] = 1024;
        dc.base[(off + i + dc2) as usize] = 1024;
        i += 1;
    }
}

/// `ff_h263_encode_gob_header(s, mb_line)` (ituh263enc.c).
pub fn ff_h263_encode_gob_header(s: &mut MPVEncContext, mb_line: i32) {
    s.pb.put_bits(17, 1); /* GBSC */

    if s.h263_slice_structured != 0 {
        s.pb.put_bits(1, 1);

        ff_h263_encode_mba(s);

        if s.c.mb_num > 1583 {
            s.pb.put_bits(1, 1);
        }
        s.pb.put_bits(5, s.c.qscale as u64); /* GQUANT */
        s.pb.put_bits(1, 1);
        s.pb.put_bits(
            2,
            i32::from(s.c.pict_type == AV_PICTURE_TYPE_I) as u64,
        ); /* GFID */
    } else {
        let gob_number = mb_line / s.gob_index;

        s.pb.put_bits(5, gob_number as u64); /* GN */
        s.pb.put_bits(
            2,
            i32::from(s.c.pict_type == AV_PICTURE_TYPE_I) as u64,
        ); /* GFID */
        s.pb.put_bits(5, s.c.qscale as u64); /* GQUANT */
    }
}

/// `ff_clean_h263_qscales(s)` (ituh263enc.c).
pub fn ff_clean_h263_qscales(s: &mut MPVEncContext) {
    let pic = s.c.cur_pic.ptr.as_ref().unwrap().clone();
    let mb_num = s.c.mb_num;
    {
        let mut b = pic.borrow_mut();
        let off = b.qscale_table_off;
        let qst = &mut b.qscale_table_base;
        let mb_index2xy = &s.c.mb_index2xy;
        for i in 1..mb_num {
            let xy = mb_index2xy[i as usize];
            let prev = mb_index2xy[(i - 1) as usize];
            let prev_q = i32::from(qst[off + prev as usize]);
            let xy_q = i32::from(qst[off + xy as usize]);
            if xy_q - prev_q > 2 {
                qst[off + xy as usize] = (prev_q + 2) as i8;
            }
        }
        for i in (0..mb_num - 2).rev() {
            let xy = mb_index2xy[i as usize];
            let next = mb_index2xy[(i + 1) as usize];
            let next_q = i32::from(qst[off + next as usize]);
            let xy_q = i32::from(qst[off + xy as usize]);
            if xy_q - next_q > 2 {
                qst[off + xy as usize] = (next_q + 2) as i8;
            }
        }
    }

    if s.c.codec_id != AV_CODEC_ID_H263P {
        for i in 1..s.c.mb_num {
            let mb_xy = s.c.mb_index2xy[i as usize];
            let prev = s.c.mb_index2xy[(i - 1) as usize];
            let (q, qp) = {
                let b = pic.borrow();
                let off = b.qscale_table_off;
                (
                    b.qscale_table_base[off + mb_xy as usize],
                    b.qscale_table_base[off + prev as usize],
                )
            };
            if q != qp && s.mb_type[mb_xy as usize] & CANDIDATE_MB_TYPE_INTER4V != 0 {
                s.mb_type[mb_xy as usize] |= CANDIDATE_MB_TYPE_INTER;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// flv2_encode_ac_esc / h263_encode_block / h263p_encode_umotion / h263_pred_dc
// ---------------------------------------------------------------------------

/// `flv2_encode_ac_esc(pb, slevel, level, run, last)` (ituh263enc.c,
/// `static` upstream).
pub fn flv2_encode_ac_esc(pb: &mut Pb, slevel: i32, level: i32, run: i32, last: i32) {
    let bits;
    let code;
    if level < 64 {
        // 7-bit level
        bits = 1 + 1 + 6 + 7;
        code = (0 << (1 + 6 + 7))
            | (last << (6 + 7))
            | (run << 7)
            | (slevel & 0x7f);
    } else {
        /* 11-bit level */
        bits = 1 + 1 + 6 + 11;
        code = (1 << (1 + 6 + 11))
            | (last << (6 + 11))
            | (run << 11)
            | (slevel & 0x7ff);
    }
    pb.put_bits(bits, code as u64);
}

/// `h263_encode_block(s, block, n)` (ituh263enc.c, `static` upstream).
///
/// `block` is one 8x8 block; `n` is the block index (0-3 luma, 4-5 chroma).
pub fn h263_encode_block(s: &mut MPVEncContext, block: &mut [i16; 64], n: usize) {
    let statics = h263_statics();
    let mut rl: &RLTable<'static> = &statics.rl_inter;
    let mut i;

    if s.c.mb_intra != 0 && s.c.h263_aic == 0 {
        /* DC coef */
        let mut level = block[0];
        /* 255 cannot be represented, so we clamp */
        if level > 254 {
            level = 254;
            block[0] = 254;
        }
        /* 0 cannot be represented also */
        else if level < 1 {
            level = 1;
            block[0] = 1;
        }
        if level == 128 {
            // FIXME check rv10
            s.pb.put_bits(8, 0xff);
        } else {
            s.pb.put_bits(8, level as u64);
        }
        i = 1;
    } else {
        i = 0;
        if s.c.h263_aic != 0 && s.c.mb_intra != 0 {
            rl = &statics.rl_intra_aic;
        }

        if s.alt_inter_vlc != 0 && s.c.mb_intra == 0 {
            let mut aic_vlc_bits = 0;
            let mut inter_vlc_bits = 0;
            let mut wrong_pos = -1;
            let last_index = s.c.block_last_index[n];
            let mut last_non_zero = i - 1;
            while i <= last_index {
                let j = s.c.intra_scantable.permutated[i as usize];
                let level = block[j as usize];
                if level != 0 {
                    let run = i - last_non_zero - 1;
                    let last = i == last_index;

                    let level_abs = if level < 0 { -level } else { level };

                    let code = rl.get_rl_index(i32::from(last), run, level_abs as i32);
                    let aic_code =
                        statics
                            .rl_intra_aic
                            .get_rl_index(i32::from(last), run, level_abs as i32);
                    inter_vlc_bits += i32::from(rl.table_vlc[2 * code as usize + 1]) + 1;
                    aic_vlc_bits +=
                        i32::from(statics.rl_intra_aic.table_vlc[2 * aic_code as usize + 1]) + 1;

                    if code == rl.n {
                        inter_vlc_bits += 1 + 6 + 8 - 1;
                    }
                    if aic_code == statics.rl_intra_aic.n {
                        aic_vlc_bits += 1 + 6 + 8 - 1;
                        wrong_pos += run + 1;
                    } else {
                        wrong_pos += i32::from(WRONG_RUN[aic_code as usize]);
                    }
                    last_non_zero = i;
                }
                i += 1;
            }
            i = 0;
            if aic_vlc_bits < inter_vlc_bits && wrong_pos > 63 {
                rl = &statics.rl_intra_aic;
            }
        }
    }

    /* AC coefs */
    let last_index = s.c.block_last_index[n];
    let mut last_non_zero = i - 1;
    while i <= last_index {
        let j = s.c.intra_scantable.permutated[i as usize];
        let level = block[j as usize];
        if level != 0 {
            let run = i - last_non_zero - 1;
            let last = i == last_index;
            let mut sign = 0;
            let slevel = level;
            let mut level = level;
            if level < 0 {
                sign = 1;
                level = -level;
            }
            let code = rl.get_rl_index(i32::from(last), run, level as i32);
            s.pb.put_bits(
                i32::from(rl.table_vlc[2 * code as usize + 1]),
                u64::from(rl.table_vlc[2 * code as usize]),
            );
            if code == rl.n {
                if !CONFIG_FLV_ENCODER || s.c.codec_id != AV_CODEC_ID_FLV1 {
                    s.pb.put_bits(1, i32::from(last) as u64);
                    s.pb.put_bits(6, run as u64);

                    av_assert2(slevel != 0);

                    if level < 128 {
                        s.pb.put_sbits(8, slevel as i32);
                    } else {
                        s.pb.put_bits(8, 128);
                        s.pb.put_sbits(5, slevel as i32);
                        s.pb.put_sbits(6, (slevel as i32) >> 5);
                    }
                } else {
                    flv2_encode_ac_esc(&mut s.pb, slevel as i32, level as i32, run, i32::from(last));
                }
            } else {
                s.pb.put_bits(1, sign as u64);
            }
            last_non_zero = i;
        }
        i += 1;
    }
}

/// `h263p_encode_umotion(pb, val)` (ituh263enc.c, `static` upstream).
pub fn h263p_encode_umotion(pb: &mut Pb, val: i32) {
    if val == 0 {
        pb.put_bits(1, 1);
    } else {
        let mut code: u32 = u32::from((val < 0) as u32) << 1;
        let mut aval: u32 = val.wrapping_neg() as u32;
        if val >= 0 {
            aval = val as u32;
        }
        let mut n_bits: u32 = 2;

        while aval != 1 {
            // The leading digit is implicitly coded via length
            let tmp = (aval & 1) << 1 | 1;
            aval >>= 1;
            code |= tmp << n_bits;
            n_bits += 2;
        }
        pb.put_bits((n_bits + 1) as i32, code as u64);
    }
}

/// `h263_pred_dc(s, n, dc_val_ptr)` (ituh263enc.c, `static` upstream).
///
/// Returns `(pred_dc, dc_idx)` where `dc_idx` is the absolute index into
/// `s.c.dc_val_base.base` of the block's DC entry (the C `*dc_val_ptr`).
fn h263_pred_dc(s: &MpegEncContext, n: usize) -> (i32, usize) {
    let wrap = s.block_wrap[n];
    let xy = s.block_index[n];
    let dc = &s.dc_val_base;
    let base = dc.off as i32;

    /* find prediction */
    /* B C
     * A X
     */
    let a = i32::from(dc.base[(base + xy - 1) as usize]);
    let c = i32::from(dc.base[(base + xy - wrap) as usize]);

    /* just DC prediction */
    let pred_dc = if a != 1024 && c != 1024 {
        (a + c) >> 1
    } else if a != 1024 {
        a
    } else {
        c
    };

    /* we assume pred is positive */
    (pred_dc, (base + xy) as usize)
}

// ---------------------------------------------------------------------------
// get_p_cbp / h263_encode_mb
// ---------------------------------------------------------------------------

/// `get_p_cbp(s, block, motion_x, motion_y)` (h263enc.h inline).
pub fn get_p_cbp(
    s: &mut MPVEncContext,
    block: &mut [[i16; 64]; 12],
    motion_x: i32,
    motion_y: i32,
) -> i32 {
    if s.mpv_flags & FF_MPV_FLAG_CBP_RD != 0 {
        let mut best_cbpy_score = i32::MAX;
        let mut best_cbpc_score = i32::MAX;
        let mut cbpc: i32 = -1;
        let mut cbpy: i32 = -1;
        let offset = if s.c.mv_type == MV_TYPE_16X16 {
            0
        } else {
            16
        } + if s.dquant != 0 { 8 } else { 0 };
        let lambda = (s.lambda2 >> (FF_LAMBDA_SHIFT - 6)) as i32;

        for i in 0..4 {
            let mut score = i32::from(h263t::INTER_MCBPC_BITS[i + offset as usize]) * lambda;
            if i & 1 != 0 {
                score += s.coded_score[5];
            }
            if i & 2 != 0 {
                score += s.coded_score[4];
            }

            if score < best_cbpc_score {
                best_cbpc_score = score;
                cbpc = i as i32;
            }
        }

        for i in 0..16 {
            let mut score = i32::from(h263t::CBPY_TAB[i ^ 0xF][1]) * lambda;
            if i & 1 != 0 {
                score += s.coded_score[3];
            }
            if i & 2 != 0 {
                score += s.coded_score[2];
            }
            if i & 4 != 0 {
                score += s.coded_score[1];
            }
            if i & 8 != 0 {
                score += s.coded_score[0];
            }

            if score < best_cbpy_score {
                best_cbpy_score = score;
                cbpy = i as i32;
            }
        }
        let mut cbp = cbpc + 4 * cbpy;
        if (motion_x | motion_y | s.dquant) == 0 && s.c.mv_type == MV_TYPE_16X16 {
            if best_cbpy_score + best_cbpc_score + 2 * lambda >= 0 {
                cbp = 0;
            }
        }

        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 && ((cbp >> (5 - i)) & 1) == 0 {
                s.c.block_last_index[i] = -1;
                // C: s->c.bdsp.clear_block(s->block[i]); s->block aliases block.
                block[i] = [0; 64];
            }
        }
        cbp
    } else {
        let mut cbp = 0;
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 {
                cbp |= 1 << (5 - i);
            }
        }
        cbp
    }
}

/// `h263_encode_mb(s, block, motion_x, motion_y)` (ituh263enc.c, `static`
/// upstream; made `pub` so it can be installed as the `encode_mb` callback
/// and driven by the oracle tests).
pub fn h263_encode_mb(
    s: &mut MPVEncContext,
    block: &mut [[i16; 64]; 12],
    mut motion_x: i32,
    mut motion_y: i32,
) {
    let mut cbpc;
    let mut cbpy;
    let cbp;
    let mut pred_x;
    let mut pred_y;
    let mut rec_intradc = [0i16; 6];
    let interleaved_stats = (s.c.avctx.flags & AV_CODEC_FLAG_PASS1) != 0;

    if s.c.mb_intra == 0 {
        /* compute cbp */
        let cbp_v = get_p_cbp(s, block, motion_x, motion_y);
        cbp = cbp_v;

        if (cbp | motion_x | motion_y | s.dquant | (s.c.mv_type - MV_TYPE_16X16)) == 0 {
            /* skip macroblock */
            s.pb.put_bits(1, 1);
            if interleaved_stats {
                s.misc_bits += 1;
                s.last_bits += 1;
            }

            return;
        }
        s.pb.put_bits(1, 0); /* mb coded */

        cbpc = cbp & 3;
        cbpy = cbp >> 2;
        if s.alt_inter_vlc == 0 || cbpc != 3 {
            cbpy ^= 0xF;
        }
        if s.dquant != 0 {
            cbpc += 8;
        }
        if s.c.mv_type == MV_TYPE_16X16 {
            s.pb.put_bits(
                i32::from(h263t::INTER_MCBPC_BITS[cbpc as usize]),
                u64::from(h263t::INTER_MCBPC_CODE[cbpc as usize]),
            );

            s.pb.put_bits(
                i32::from(h263t::CBPY_TAB[cbpy as usize][1]),
                u64::from(h263t::CBPY_TAB[cbpy as usize][0]),
            );
            if s.dquant != 0 {
                s.pb.put_bits(2, DQUANT_CODE[(s.dquant + 2) as usize] as u64);
            }

            if interleaved_stats {
                s.misc_bits += get_bits_diff(s);
            }

            /* motion vectors: 16x16 mode */
            pred_x = 0;
            pred_y = 0;
            ff_h263_pred_motion(&mut s.c, 0, 0, &mut pred_x, &mut pred_y);
            if std::env::var_os("ITUH263_DEBUG").is_some() {
                eprintln!(
                    "DBG mb16 mv=({},{}) pred=({},{}) mvtype={} dq={} alt={} intra={}",
                    motion_x, motion_y, pred_x, pred_y, s.c.mv_type, s.dquant, s.alt_inter_vlc, s.c.mb_intra
                );
            }

            if s.umvplus == 0 {
                ff_h263_encode_motion_vector(s, motion_x - pred_x, motion_y - pred_y, 1);
            } else {
                h263p_encode_umotion(&mut s.pb, motion_x - pred_x);
                h263p_encode_umotion(&mut s.pb, motion_y - pred_y);
                if (motion_x - pred_x) == 1 && (motion_y - pred_y) == 1 {
                    /* To prevent Start Code emulation */
                    s.pb.put_bits(1, 1);
                }
            }
        } else {
            s.pb.put_bits(
                i32::from(h263t::INTER_MCBPC_BITS[(cbpc + 16) as usize]),
                u64::from(h263t::INTER_MCBPC_CODE[(cbpc + 16) as usize]),
            );
            s.pb.put_bits(
                i32::from(h263t::CBPY_TAB[cbpy as usize][1]),
                u64::from(h263t::CBPY_TAB[cbpy as usize][0]),
            );
            if s.dquant != 0 {
                s.pb.put_bits(2, DQUANT_CODE[(s.dquant + 2) as usize] as u64);
            }

            if interleaved_stats {
                s.misc_bits += get_bits_diff(s);
            }

            for i in 0..4 {
                /* motion vectors: 8x8 mode*/
                pred_x = 0;
                pred_y = 0;
                ff_h263_pred_motion(&mut s.c, i, 0, &mut pred_x, &mut pred_y);

                let mv = {
                    let p = s.c.cur_pic.ptr.as_ref().unwrap().borrow();
                    let off = p.motion_val_base[0].off;
                    let idx = (off as i32 + s.c.block_index[i as usize]) as usize;
                    p.motion_val_base[0].base[idx]
                };
                motion_x = i32::from(mv[0]);
                motion_y = i32::from(mv[1]);
                if s.umvplus == 0 {
                    ff_h263_encode_motion_vector(s, motion_x - pred_x, motion_y - pred_y, 1);
                } else {
                    h263p_encode_umotion(&mut s.pb, motion_x - pred_x);
                    h263p_encode_umotion(&mut s.pb, motion_y - pred_y);
                    if (motion_x - pred_x) == 1 && (motion_y - pred_y) == 1 {
                        /* To prevent Start Code emulation */
                        s.pb.put_bits(1, 1);
                    }
                }
            }
        }

        if interleaved_stats {
            s.mv_bits += get_bits_diff(s);
        }
    } else {
        debug_assert!(s.c.mb_intra != 0); // av_assert2

        let mut cbp = 0;
        if s.c.h263_aic != 0 {
            /* Predict DC */
            for i in 0..6 {
                let mut level = block[i][0];
                let scale = if i < 4 {
                    s.c.y_dc_scale
                } else {
                    s.c.c_dc_scale
                };

                let (pred_dc, dc_idx) = h263_pred_dc(&s.c, i);
                level = (level as i32 - pred_dc) as i16;
                /* Quant */
                if level >= 0 {
                    level = ((level as i32 + (scale >> 1)) / scale) as i16;
                } else {
                    level = ((level as i32 - (scale >> 1)) / scale) as i16;
                }

                if s.modified_quant == 0 {
                    if level < -127 {
                        level = -127;
                    } else if level > 127 {
                        level = 127;
                    }
                }

                block[i][0] = level;
                /* Reconstruction */
                let mut rec = (scale * level as i32 + pred_dc) as i16;
                /* Oddify */
                rec |= 1;
                //if ((rec_intradc[i] % 2) == 0)
                //    rec_intradc[i]++;
                /* Clipping */
                if rec < 0 {
                    rec = 0;
                } else if rec > 2047 {
                    rec = 2047;
                }

                /* Update AC/DC tables */
                rec_intradc[i] = rec;
                s.c.dc_val_base.base[dc_idx] = rec_intradc[i];
                /* AIC can change CBP */
                if s.c.block_last_index[i] > 0
                    || (s.c.block_last_index[i] == 0 && level != 0)
                {
                    cbp |= 1 << (5 - i);
                }
            }
        } else {
            for i in 0..6 {
                /* compute cbp */
                if s.c.block_last_index[i] >= 1 {
                    cbp |= 1 << (5 - i);
                }
            }
        }

        cbpc = cbp & 3;
        if s.c.pict_type == AV_PICTURE_TYPE_I {
            if s.dquant != 0 {
                cbpc += 4;
            }
            s.pb.put_bits(
                i32::from(h263t::INTRA_MCBPC_BITS[cbpc as usize]),
                u64::from(h263t::INTRA_MCBPC_CODE[cbpc as usize]),
            );
        } else {
            if s.dquant != 0 {
                cbpc += 8;
            }
            s.pb.put_bits(1, 0); /* mb coded */
            s.pb.put_bits(
                i32::from(h263t::INTER_MCBPC_BITS[(cbpc + 4) as usize]),
                u64::from(h263t::INTER_MCBPC_CODE[(cbpc + 4) as usize]),
            );
        }
        if s.c.h263_aic != 0 {
            /* XXX: currently, we do not try to use ac prediction */
            s.pb.put_bits(1, 0); /* no AC prediction */
        }
        cbpy = cbp >> 2;
        s.pb.put_bits(
            i32::from(h263t::CBPY_TAB[cbpy as usize][1]),
            u64::from(h263t::CBPY_TAB[cbpy as usize][0]),
        );
        if s.dquant != 0 {
            s.pb.put_bits(2, DQUANT_CODE[(s.dquant + 2) as usize] as u64);
        }

        if interleaved_stats {
            s.misc_bits += get_bits_diff(s);
        }
    }

    for i in 0..6 {
        /* encode each block */
        h263_encode_block(s, &mut block[i], i);

        /* Update INTRADC for decoding */
        if s.c.h263_aic != 0 && s.c.mb_intra != 0 {
            block[i][0] = rec_intradc[i];
        }
    }

    if interleaved_stats {
        if s.c.mb_intra == 0 {
            s.p_tex_bits += get_bits_diff(s);
        } else {
            s.i_tex_bits += get_bits_diff(s);
            s.i_count += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// ff_h263_update_mb / ff_h263_encode_init / ff_h263_encode_mba
// ---------------------------------------------------------------------------

/// `ff_h263_update_mb(s)` (ituh263enc.c).
pub fn ff_h263_update_mb(s: &mut MPVEncContext) {
    let mb_xy = s.c.mb_y * s.c.mb_stride + s.c.mb_x;

    let pic = s.c.cur_pic.ptr.as_ref().unwrap().clone();
    {
        let mut b = pic.borrow_mut();
        if !b.mbskip_table.is_empty() {
            b.mbskip_table[mb_xy as usize] = s.c.mb_skipped as u8;
        }

        let off = b.mb_type_off;
        b.mb_type_base[off + mb_xy as usize] = if s.c.mv_type == MV_TYPE_8X8 {
            MB_TYPE_FORWARD_MV | MB_TYPE_8X8
        } else if s.c.mb_intra != 0 {
            MB_TYPE_INTRA
        } else {
            MB_TYPE_FORWARD_MV | MB_TYPE_16X16
        };
    }
    ff_h263_update_motion_val(&mut s.c);
}

/// `ff_h263_encode_init(m)` (ituh263enc.c) — the full upstream function.
///
/// See the module docs for how this relates to
/// `crate::mpegvideo_enc::ff_h263_encode_init` (the generic-fields-only copy
/// that `ff_mpv_encode_init` calls).
pub fn ff_h263_encode_init(m: &mut MPVMainEncContext) {
    let s = &mut m.s;
    let statics = h263_statics();

    // s->me.mv_penalty = ff_h263_get_mv_penalty(); // FIXME exact table for MSMPEG4 & H.263+
    // (upstream is const uint8_t(*)[...]; this crate widens to i32 rows)
    s.me.mv_penalty = statics
        .mv_penalty
        .iter()
        .map(|row| {
            let mut r = [0i32; (2 * MAX_DMV + 1) as usize];
            for (i, &v) in row.iter().enumerate() {
                r[i] = i32::from(v);
            }
            r
        })
        .collect();

    ff_h263dsp_init(&mut s.c.h263dsp);

    ff_permute_scantable(
        &mut s.permutated_intra_h_scantable,
        &h263t::ALTERNATE_HORIZONTAL_SCAN,
        &s.c.idsp.idct_permutation,
    );
    ff_permute_scantable(
        &mut s.permutated_intra_v_scantable,
        &h263t::ALTERNATE_VERTICAL_SCAN,
        &s.c.idsp.idct_permutation,
    );

    if s.c.codec_id == AV_CODEC_ID_MPEG4 {
        return;
    }

    s.intra_ac_vlc_length = statics.uni_h263_inter_rl_len.to_vec();
    s.inter_ac_vlc_length = s.intra_ac_vlc_length.clone();
    s.intra_ac_vlc_last_length = statics.uni_h263_inter_rl_len[128 * 64..].to_vec();
    s.inter_ac_vlc_last_length = s.intra_ac_vlc_last_length.clone();
    if s.c.h263_aic != 0 {
        s.intra_ac_vlc_length = statics.uni_h263_intra_aic_rl_len.to_vec();
        s.intra_ac_vlc_last_length = statics.uni_h263_intra_aic_rl_len[128 * 64..].to_vec();

        s.c.y_dc_scale_table = &h263t::AIC_DC_SCALE_TABLE;
        s.c.c_dc_scale_table = &h263t::AIC_DC_SCALE_TABLE;
    }
    s.ac_esc_length = 7 + 1 + 6 + 8;

    if s.modified_quant != 0 {
        s.c.chroma_qscale_table = &h263t::H263_CHROMA_QSCALE_TABLE;
    }

    // Only used for H.263 and H.263+
    s.gob_index = h263_gob_height(s.c.height);

    // use fcodes >1 only for MPEG-4 & H.263 & H.263+ FIXME
    match s.c.codec_id {
        AV_CODEC_ID_H263P => {
            if s.umvplus != 0 {
                m.fcode_tab = statics.umv_fcode_tab[MAX_MV as usize..].to_vec();
            }
            if s.modified_quant != 0 {
                s.min_qcoeff = -2047;
                s.max_qcoeff = 2047;
            } else {
                s.min_qcoeff = -127;
                s.max_qcoeff = 127;
            }
        }
        // Note for MPEG-4 & H.263 the dc-scale table will be set per frame as needed later
        #[allow(unreachable_patterns)]
        AV_CODEC_ID_FLV1 => {
            // m->encode_picture_header = ff_flv_encode_picture_header; (flvenc.c, not ported)
            /* format = 1; 11-bit codes */
            s.min_qcoeff = -1023;
            s.max_qcoeff = 1023;
        }
        _ => {
            // default: nothing needed - default table already set in mpegvideo.c
            s.min_qcoeff = -127;
            s.max_qcoeff = 127;
        }
    }
    // H.263, H.263+; will be overwritten for MSMPEG-4 later
    if m.encode_picture_header.is_none() {
        m.encode_picture_header = Some(h263_encode_picture_header);
    }
    if s.encode_mb.is_none() {
        s.encode_mb = Some(h263_encode_mb);
    }
}

/// `ff_h263_encode_mba(s)` (ituh263enc.c).
pub fn ff_h263_encode_mba(s: &mut MPVEncContext) {
    // for(i=0; i<6; i++){ if(s->c.mb_num-1 <= ff_mba_max[i]) break; }
    // If the loop never breaks, i == 6 (ff_mba_length has 7 entries).
    let mut i = 6usize;
    for j in 0..6usize {
        if s.c.mb_num - 1 <= i32::from(h263t::MBA_MAX[j]) {
            i = j;
            break;
        }
    }
    let mb_pos = s.c.mb_x + s.c.mb_width * s.c.mb_y;
    s.pb.put_bits(i32::from(h263t::MBA_LENGTH[i]), mb_pos as u64);
}

// ---------------------------------------------------------------------------
// options[] tables + FFCodec descriptors — ported as data; AVOption/AVClass/
// FFCodec registration is not wired (see module docs).
// ---------------------------------------------------------------------------

/// `AV_OPT_TYPE_*` subset used by the tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H263OptType {
    Bool,
    Int,
}

/// One `AVOption` row (the fields relevant to the encoder).
#[derive(Clone, Copy, Debug)]
pub struct H263Option {
    pub name: &'static str,
    pub help: &'static str,
    pub type_: H263OptType,
    pub default_i64: i64,
    pub min: i64,
    pub max: i64,
}

/// `h263_options[]` (ituh263enc.c).  The `FF_MPV_COMMON_OPTS` and
/// `FF_MPV_COMMON_MOTION_EST_OPTS` macro groups expand to the shared
/// mpegvideo option tables (mpegvideoenc.h); only the inline rows are
/// listed here (same convention as `mpeg4videoenc.rs`).
pub const H263_OPTIONS: [H263Option; 2] = [
    H263Option {
        name: "obmc",
        help: "use overlapped block motion compensation.",
        type_: H263OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    H263Option {
        name: "mb_info",
        help: "emit macroblock info for RFC 2190 packetization, the parameter value is the maximum payload size",
        type_: H263OptType::Int,
        default_i64: 0,
        min: 0,
        max: i64::MAX,
    },
];

/// `h263p_options[]` (ituh263enc.c).  See [`H263_OPTIONS`] for the macro
/// groups.
pub const H263P_OPTIONS: [H263Option; 4] = [
    H263Option {
        name: "umv",
        help: "Use unlimited motion vectors.",
        type_: H263OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    H263Option {
        name: "aiv",
        help: "Use alternative inter VLC.",
        type_: H263OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    H263Option {
        name: "obmc",
        help: "use overlapped block motion compensation.",
        type_: H263OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
    H263Option {
        name: "structured_slices",
        help: "Write slice start position at every GOB header instead of just GOB number.",
        type_: H263OptType::Bool,
        default_i64: 0,
        min: 0,
        max: 1,
    },
];

/// `AV_CODEC_CAP_*` subset (avcodec.h).
pub const AV_CODEC_CAP_DR1: i32 = 1 << 0;
/// `AV_CODEC_CAP_SLICE_THREADS`.
pub const AV_CODEC_CAP_SLICE_THREADS: i32 = 1 << 2;
/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE`.
pub const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i32 = 1 << 21;
/// `AVCOL_RANGE_MPEG` (pixfmt.h).
pub const AVCOL_RANGE_MPEG: i32 = 1;
/// `AV_PIX_FMT_YUV420P` (pixfmt.h).
pub const AV_PIX_FMT_YUV420P: i32 = 0;

/// `ff_h263_encoder` registerable surface (the `FFCodec` struct itself is
/// not wired).
pub const H263_ENCODER_NAME: &str = "h263";
pub const H263_ENCODER_LONG_NAME: &str = "H.263 / H.263-1996";
pub const H263_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_H263;
pub const H263_ENCODER_PIX_FMT: i32 = AV_PIX_FMT_YUV420P;
pub const H263_ENCODER_COLOR_RANGE: i32 = AVCOL_RANGE_MPEG;
pub const H263_ENCODER_CAPS: i32 =
    AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;

/// `ff_h263p_encoder` registerable surface.
pub const H263P_ENCODER_NAME: &str = "h263p";
pub const H263P_ENCODER_LONG_NAME: &str = "H.263+ / H.263-1998 / H.263 version 2";
pub const H263P_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_H263P;
pub const H263P_ENCODER_PIX_FMT: i32 = AV_PIX_FMT_YUV420P;
pub const H263P_ENCODER_COLOR_RANGE: i32 = AVCOL_RANGE_MPEG;
pub const H263P_ENCODER_CAPS: i32 =
    AV_CODEC_CAP_DR1 | AV_CODEC_CAP_SLICE_THREADS | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;

// ---------------------------------------------------------------------------
// Unit tests (table sanity; the full oracle lives in
// tests/oracle_video_ituh263enc.rs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mv_penalty_zero_vector_is_one_bit() {
        let st = ff_h263_get_mv_penalty();
        for f_code in 1..=MAX_FCODE as usize {
            assert_eq!(st[f_code][MAX_DMV as usize], 1, "f_code {f_code}");
        }
    }

    #[test]
    fn mv_penalty_matches_direct_formula() {
        let st = ff_h263_get_mv_penalty();
        for f_code in 1..=MAX_FCODE {
            for mv in -MAX_DMV..=MAX_DMV {
                let want = if mv == 0 {
                    1
                } else {
                    let bit_size = f_code - 1;
                    let mut val = mv.abs();
                    val -= 1;
                    let code = (val >> bit_size) + 1;
                    if code < 33 {
                        i32::from(h263t::MVTAB[code as usize][1]) + 1 + bit_size
                    } else {
                        12 + av_log2((code >> 5) as u32) + 2 + bit_size
                    }
                };
                assert_eq!(
                    i32::from(st[f_code as usize][(mv + MAX_DMV) as usize]),
                    want,
                    "f_code {f_code} mv {mv}"
                );
            }
        }
    }

    #[test]
    fn umv_fcode_tab_all_ones() {
        let st = h263_statics();
        assert!(st.umv_fcode_tab.iter().all(|&v| v == 1));
    }

    #[test]
    fn uni_h263_rl_len_escape_default() {
        let st = h263_statics();
        let esc = (H263_ESCAPE_CODE_LENGTH + 1 + 6 + 8) as u8;
        // An unreachable (run, level) pair keeps the memset value: run=63 is
        // beyond every table entry (inter max run 40, AIC max run 23), and
        // level=1 != 0 so the second loop's (run, 0) zeroing doesn't touch it.
        // idx = 64 + 1*8192 + 63*128 + 1 = 16321.
        assert_eq!(st.uni_h263_inter_rl_len[16321], esc);
        assert_eq!(st.uni_h263_intra_aic_rl_len[16321], esc);
        // The (last, run, 0) slots are explicitly zeroed by the second loop.
        assert_eq!(st.uni_h263_inter_rl_len[64 + 63 * 128], 0);
        assert_eq!(st.uni_h263_inter_rl_len[64 + 8192 + 63 * 128], 0);
    }

    #[test]
    fn aspect_to_info_standard_ratios() {
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(1, 1)), 1);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(12, 11)), 2);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(10, 11)), 3);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(16, 11)), 4);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(40, 33)), 5);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(9, 11)), FF_ASPECT_EXTENDED);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(0, 1)), 1);
        assert_eq!(ff_h263_aspect_to_info(AVRational::new(1, 0)), 1);
    }

    #[test]
    fn encode_motion_roundtrip_values() {
        // Spot-check the VLC payloads against hand-computed ff_mvtab entries.
        let mut pb = Pb::with_size(64);
        ff_h263_encode_motion(&mut pb, 0, 1);
        assert_eq!(pb.put_bits_count(), 1);
        let mut pb = Pb::with_size(64);
        ff_h263_encode_motion(&mut pb, 1, 1);
        // ff_mvtab[1] = {1, 2} -> 3 bits, code (1<<1)|sign = 2
        assert_eq!(pb.put_bits_count(), 3);
        let mut pb = Pb::with_size(64);
        ff_h263_encode_motion(&mut pb, -1, 1);
        assert_eq!(pb.put_bits_count(), 3);
        let mut pb = Pb::with_size(64);
        ff_h263_encode_motion(&mut pb, 2, 1);
        // ff_mvtab[2] = {1, 3} -> 4 bits
        assert_eq!(pb.put_bits_count(), 4);
    }

    #[test]
    fn gob_height_table() {
        assert_eq!(h263_gob_height(0), 1);
        assert_eq!(h263_gob_height(400), 1);
        assert_eq!(h263_gob_height(401), 2);
        assert_eq!(h263_gob_height(800), 2);
        assert_eq!(h263_gob_height(801), 4);
    }
}
