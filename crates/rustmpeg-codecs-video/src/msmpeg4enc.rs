//! MSMPEG4 encoder backend — literal port of `libavcodec/msmpeg4enc.c`
//! (FFmpeg release/9.1) plus the MSMPEG4 support code it calls from
//! `libavcodec/msmpeg4.c` / `libavcodec/msmpeg4data.c`.
//!
//! # Provenance
//!
//! The primary source is `libavcodec/msmpeg4enc.c` (release/9.1,
//! `6f15ff604593a812df10eb506960fe870557fc76`).  The following upstream
//! helpers that the file calls are ported inline here because their own
//! translation units are decoder-side or shared:
//!
//! * `ff_msmpeg4_common_init`, `ff_msmpeg4_coded_block_pred`,
//!   `ff_msmpeg4_pred_dc`, `init_h263_dc_for_msmpeg4`,
//!   `msmpeg4_common_init_static` — `libavcodec/msmpeg4.c`.
//! * `ff_rl_init` — `libavcodec/rl.c` (the crate's
//!   `rustmpeg_codec_core::rl` owns the `RLTable` type; the six static
//!   tables are built once from `msmpeg4data.c`'s `ff_rl_table[]`).
//! * `get_bits_diff` — inline in `libavcodec/mpegvideoenc.h`.
//! * `ff_init_scantable` / `ff_permute_scantable` —
//!   `libavcodec/mpegvideo_unquantize.c` / `libavcodec/idctdsp.c`
//!   (re-exported by `crate::mpegvideo_enc` / `rustmpeg_codec_core`).
//!
//! The static tables come from the crate's generated
//! `crate::msmpeg4::tables` (`msmpeg4data.c`, `msmpeg4_vc1_data.c`,
//! `h263data.c`, `mpeg4data.h`) and `crate::h263_tables`.
//!
//! # Coverage
//!
//! Every function defined in `msmpeg4enc.c` is ported:
//! `init_mv_table`, `ff_msmpeg4_code012`, `get_size_of_code`,
//! `msmpeg4_encode_init_static`, `find_best_tables`,
//! `msmpeg4_encode_picture_header`, `ff_msmpeg4_encode_ext_header`,
//! `ff_msmpeg4_encode_motion`, `ff_msmpeg4_handle_slices`,
//! `msmpeg4v2_encode_motion`, `msmpeg4_encode_mb`, `msmpeg4_encode_dc`,
//! `ff_msmpeg4_encode_block`, `ff_msmpeg4_encode_init`, plus the three
//! `FFCodec` descriptors (`msmpeg4v2`, `msmpeg4`, `wmv1`) as data.
//!
//! # Mapping onto the local model
//!
//! * The generic DCT/H.263 encoder core (`libavcodec/mpegvideo_enc.c`) is
//!   ported in `crate::mpegvideo_enc`; this module is the codec-specific
//!   layer on top of it, exactly like upstream.  `MsMpeg4Encoder` drives
//!   `ff_mpv_encode_init` / `ff_mpv_encode_picture` and installs
//!   `encode_picture_header` / `encode_mb` callbacks.
//! * **`mpv_to_msmpeg4()` struct-layout cast.**  Upstream casts
//!   `MPVEncContext*` back to `MSMPEG4EncContext*` (the latter's first
//!   member is `MPVMainEncContext m`, whose first member is
//!   `MPVEncContext s`).  Safe Rust cannot express that cast, so the
//!   MSMPEG4-specific state (`mv_table_index`, `rl_table_index`,
//!   `rl_chroma_table_index`, `dc_table_index`, `use_skip_mb_code`,
//!   `per_mb_rl_table`, `esc3_run_length`, `ac_stats`) lives in a
//!   `thread_local!` `RefCell<MsState>` while the generic core runs.  The
//!   encoder is single-threaded (upstream defines `NO_SLICE_THREADING_HERE`
//!   and the `Encoder` trait is not `Send`), so the thread-local is
//!   per-thread state, not a global.  `MsMpeg4Encoder` moves its state
//!   into the thread-local around each `ff_mpv_encode_picture` call and
//!   moves it back afterwards (no clone).  The public functions that take
//!   `&mut MSMPEG4EncContext` operate on the struct directly.
//! * `ff_msmpeg4_encode_ext_header` reads `m->bit_rate` upstream via
//!   `slice_to_mainenc(s)`.  `MPVMainEncContext::bit_rate` is a copy of
//!   `avctx->bit_rate` made by `ff_mpv_encode_init` and never diverges
//!   (nothing mutates `avctx->bit_rate` during encoding), so the port reads
//!   `s->c.avctx.bit_rate` — the same value.
//! * C pixel pointers are byte offsets into the owning `AVFrame` buffer
//!   (the `mpegvideo_enc` model); `ff_msmpeg4_pred_dc`'s `inter_intra_pred`
//!   `get_dc()` reads the current picture through
//!   `s->cur_pic.data[plane]` + block offset.
//!
//! # Documented limits
//!
//! * **`ff_msmpeg4_encode_ext_header` call site.**  Upstream
//!   `encode_slice()` (mpegvideo_enc.c) calls
//!   `ff_msmpeg4_encode_ext_header(s)` at the end of the slice for
//!   `msmpeg4_version < MSMP4_WMV1 && pict_type == I`.  The local
//!   `mpegvideo_enc.rs` owns that call site and its stub is a no-op (this
//!   task may not edit it).  `MsMpeg4Encoder` therefore writes the
//!   extension header at the end of the last macroblock of the frame
//!   (`mb_x == mb_width-1 && mb_y == mb_height-1`), which is the exact
//!   bit position where upstream writes it (nothing is emitted between the
//!   last MB and the end-of-slice call).  The public
//!   `ff_msmpeg4_encode_ext_header` is still the literal port and is
//!   exercised directly by the unit tests.
//! * `MSMP4_WMV2` / `MSMP4_VC1` are not encoders here (WMV2 has its own
//!   `wmv2enc.c`; VC-1 is decoder-only).  `ff_msmpeg4_common_init` falls
//!   through the WMV2 case to the WMV1 case (the `ff_wmv2dsp_init` call is
//!   a DSP-table no-op for the C reference path).
//! * `ff_msmpeg4_encode_init` is also declared (as a no-op stub) in
//!   `crate::mpegvideo_enc`; `ff_mpv_encode_init` calls that stub.  The
//!   real initialisation happens when `MsMpeg4Encoder::open` calls
//!   `crate::msmpeg4enc::ff_msmpeg4_encode_init` right after
//!   `ff_mpv_encode_init` (the same order as upstream, where
//!   `ff_mpv_encode_init` calls the real one).
//! * `workaround_bugs`: upstream's *encoder* never assigns
//!   `MpegEncContext.workaround_bugs` (it is zero-initialised and
//!   `mpegvideo_enc.c` does not touch it), so the `MSMP4_V3` branch of
//!   `ff_msmpeg4_common_init` selects the MPEG-4 DC scale tables.  The
//!   decoder (`msmpeg4.rs`) uses `FF_BUG_AUTODETECT` and therefore the old
//!   tables — an upstream encoder/decoder asymmetry that is preserved here.
//! * SIMD DSP overrides are not ported (they belong to `rustmpeg-simd`);
//!   the C reference DSP paths from `rustmpeg_codec_core` are used, which
//!   are bit-exact with the asm kernels for all valid inputs.
//!
//! # Traps
//!
//! * `init_mv_table` initialises every one of the 4096 entries to the
//!   escape code `(escape_code << 20) | (i << 8) | escape_length`, then
//!   overwrites the reachable `(x,y)` entries, then *restores* entry 0 to
//!   the escape code (the escape symbol itself is in the MV table and
//!   would otherwise clobber it).
//! * `get_size_of_code` / `ff_msmpeg4_encode_block` share the three-escape
//!   VLC logic: the first escape re-indexes with `level - max_level`, the
//!   second with `run - max_run - run_diff` (and for WMV1 additionally
//!   re-checks `run1 + 1`), the third writes 6-bit run + 8-bit signed
//!   level (or the WMV1 6/8-bit run/level escape with the
//!   `esc3_level_length`/`esc3_run_length` state).
//! * `find_best_tables` breaks out of the `run` loop as soon as a `(level,
//!   run)` pair adds no bits (`last_size == size + chroma_size`); the
//!   `ac_stats` array is zeroed at the end.  For P pictures
//!   `chroma_best = best`; when the picture type changes from the previous
//!   non-B picture the table indices are forced to 2 (and chroma 1 for I).
//! * `msmpeg4_encode_picture_header` writes `0x16 + mb_height/slice_height`
//!   (always `0x17`) in 5 bits for I frames and sets
//!   `slice_height = mb_height / 1`.
//! * `ff_msmpeg4_encode_ext_header` uses `framerate.num/den` when both are
//!   positive, else `time_base.den/num`; the fps is clamped to 31 (29.97
//!   becomes 29) and the bitrate to `bit_rate/1024 <= 2047`.
//! * `msmpeg4v2_encode_motion` is *not* H.263's `ff_h263_encode_motion`:
//!   it uses the H.263 MV VLC table with `ff_mvtab[code][1] + 1` bits and
//!   `(ff_mvtab[code][0] << 1) | sign`, after the modulo-64 encoding and
//!   `val--`.
//! * `ff_msmpeg4_encode_block` recalculates `block_last_index` for WMV1
//!   (`>= MSMP4_WMV1`) by scanning the *permuted* scantable for the last
//!   non-zero coefficient.
//! * `ac_stats` is indexed `[mb_intra][n > 3][level][run][last]` with
//!   `level <= MAX_LEVEL && run <= MAX_RUN` guarded, plus an unconditional
//!   `[40][63][0]` "esc3 like" counter.
//! * `ff_msmpeg4_pred_dc` uses `<=` (not `<`) in the `MSMP4_V3`-and-below
//!   branch, and the `inter_intra_pred` branch reads the *current*
//!   picture's 8x8 block averages for chroma.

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
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::unused_self,
    clippy::must_use_candidate
)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::OnceLock;

use crate::h263_tables as h263t;
use crate::msmpeg4::tables as mst;
use crate::mpegvideo_enc::{
    ff_h263_pred_motion, ff_init_scantable, ff_mpeg4_clean_buffers, ff_mpv_encode_init,
    ff_mpv_encode_picture, Avctx, MpegEncContext, MPVEncContext, MPVMainEncContext, Pb,
};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSMPEG4V2, AV_CODEC_ID_MSMPEG4V3, AV_CODEC_ID_WMV1,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::idctdsp::ff_permute_scantable;
use rustmpeg_codec_core::rl::{ff_rl_init, RLTable, MAX_LEVEL, MAX_RUN};
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVRational, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

// ---------------------------------------------------------------------------
// Constants (msmpeg4.h / mpegvideo.h / mpegvideoenc.h / avcodec.h / rl.h)
// ---------------------------------------------------------------------------

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;

const MSMP4_UNUSED: i32 = 0;
const MSMP4_V1: i32 = 1;
const MSMP4_V2: i32 = 2;
const MSMP4_V3: i32 = 3;
const MSMP4_WMV1: i32 = 4;
const MSMP4_WMV2: i32 = 5;
const MSMP4_VC1: i32 = 6;

/// `II_BITRATE` (msmpeg4.h).
const II_BITRATE: i64 = 128 * 1024;
/// `MBAC_BITRATE` (msmpeg4.h).
const MBAC_BITRATE: i64 = 50 * 1024;
/// `DC_MAX` (msmpeg4.h).
const DC_MAX: i32 = 119;

/// `NB_RL_TABLES` (msmpeg4data.h).
const NB_RL_TABLES: usize = 6;
/// `MSMPEG4_MV_TABLES_NB_ELEMS` (msmpeg4data.h).
const MSMPEG4_MV_TABLES_NB_ELEMS: usize = 1100;

/// `AV_CODEC_FLAG_QSCALE`.
const AV_CODEC_FLAG_QSCALE: i32 = 1 << 1;
/// `AV_CODEC_CAP_DR1`.
const AV_CODEC_CAP_DR1: i32 = 1 << 0;
/// `AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE`.
const AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE: i32 = 1 << 21;
/// `FF_QP2LAMBDA` (mpegvideoenc.h).
const FF_QP2LAMBDA: i32 = 118;

/// `ac_stats` flat length: `2 * 2 * (MAX_LEVEL+1) * (MAX_RUN+1) * 2`.
const AC_STATS_LEN: usize = 2 * 2 * (MAX_LEVEL + 1) * (MAX_RUN + 1) * 2;

/// `ac_stats[mb_intra][is_chroma][level][run][last]` flat index.
#[inline]
fn ac_stats_idx(
    mb_intra: usize,
    is_chroma: usize,
    level: usize,
    run: usize,
    last: usize,
) -> usize {
    ((mb_intra * 2 + is_chroma) * (MAX_LEVEL + 1) + level) * (MAX_RUN + 1) * 2 + run * 2 + last
}

/// `FASTDIV(a, b)` (libavutil/mathematics.h) for the DC predictor.
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    a / b
}

// ---------------------------------------------------------------------------
// Static tables: ff_rl_table[6], rl_length, mv_vector_tables, DC tables
// ---------------------------------------------------------------------------

/// Flatten a `[[u16; 2]; N]` VLC table into the flat `(code, len)` byte
/// pair layout `RLTable::table_vlc` expects.  (A generic `const fn` cannot
/// use `N` in `2 * N` on the MSRV, so each table is expanded explicitly.)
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

flat_vlc!(TABLE0_VLC_FLAT, 266, mst::TABLE0_VLC);
flat_vlc!(TABLE1_VLC_FLAT, 298, mst::TABLE1_VLC);
flat_vlc!(TABLE2_VLC_FLAT, 372, mst::TABLE2_VLC);
flat_vlc!(TABLE4_VLC_FLAT, 338, mst::TABLE4_VLC);
flat_vlc!(MPEG4_INTRA_VLC_FLAT, 206, mst::MPEG4_INTRA_VLC);
flat_vlc!(INTER_VLC_FLAT, 206, mst::INTER_VLC);

/// `ff_rl_table[NB_RL_TABLES]` (msmpeg4data.c), initialised once by
/// `msmpeg4_common_init_static`'s `ff_rl_init` loop.
fn rl_tables() -> &'static [RLTable<'static>; NB_RL_TABLES] {
    static RL: OnceLock<[RLTable<'static>; NB_RL_TABLES]> = OnceLock::new();
    RL.get_or_init(|| {
        let mut t: [RLTable<'static>; NB_RL_TABLES] = [
            RLTable::new(132, 85, &TABLE0_VLC_FLAT, &mst::TABLE0_RUN, &mst::TABLE0_LEVEL),
            RLTable::new(185, 119, &TABLE2_VLC_FLAT, &mst::TABLE2_RUN, &mst::TABLE2_LEVEL),
            RLTable::new(
                102,
                67,
                &MPEG4_INTRA_VLC_FLAT,
                &mst::MPEG4_INTRA_RUN,
                &mst::MPEG4_INTRA_LEVEL,
            ),
            RLTable::new(148, 81, &TABLE1_VLC_FLAT, &mst::TABLE1_RUN, &mst::TABLE1_LEVEL),
            RLTable::new(168, 99, &TABLE4_VLC_FLAT, &mst::TABLE4_RUN, &mst::TABLE4_LEVEL),
            RLTable::new(102, 58, &INTER_VLC_FLAT, &mst::INTER_RUN, &mst::INTER_LEVEL),
        ];
        for rl in &mut t {
            ff_rl_init(rl);
        }
        t
    })
}

/// `ff_v2_dc_lum_table` / `ff_v2_dc_chroma_table` (msmpeg4.c
/// `init_h263_dc_for_msmpeg4`), built once.
struct DcTables {
    v2_dc_lum: [[u32; 2]; 512],
    v2_dc_chroma: [[u32; 2]; 512],
}

fn dc_tables() -> &'static DcTables {
    static DC: OnceLock<DcTables> = OnceLock::new();
    DC.get_or_init(|| {
        let mut t = DcTables {
            v2_dc_lum: [[0; 2]; 512],
            v2_dc_chroma: [[0; 2]; 512],
        };
        for level in -256i32..256 {
            let mut size = 0i32;
            let mut v = level.unsigned_abs();
            while v != 0 {
                v >>= 1;
                size += 1;
            }
            let l = if level < 0 {
                (-level) ^ ((1i32 << size) - 1)
            } else {
                level
            };
            let mut uni_code = i32::from(mst::MPEG4_DCTAB_LUM[size as usize][0]);
            let mut uni_len = i32::from(mst::MPEG4_DCTAB_LUM[size as usize][1]);
            uni_code ^= (1i32 << uni_len) - 1;
            if size > 0 {
                uni_code <<= size;
                uni_code |= l;
                uni_len += size;
                if size > 8 {
                    uni_code <<= 1;
                    uni_code |= 1;
                    uni_len += 1;
                }
            }
            t.v2_dc_lum[(level + 256) as usize] = [uni_code as u32, uni_len as u32];

            let mut uni_code = i32::from(mst::MPEG4_DCTAB_CHROM[size as usize][0]);
            let mut uni_len = i32::from(mst::MPEG4_DCTAB_CHROM[size as usize][1]);
            uni_code ^= (1i32 << uni_len) - 1;
            if size > 0 {
                uni_code <<= size;
                uni_code |= l;
                uni_len += size;
                if size > 8 {
                    uni_code <<= 1;
                    uni_code |= 1;
                    uni_len += 1;
                }
            }
            t.v2_dc_chroma[(level + 256) as usize] = [uni_code as u32, uni_len as u32];
        }
        t
    })
}

/// `rl_length[NB_RL_TABLES][MAX_LEVEL+1][MAX_RUN+1][2]` and
/// `mv_vector_tables[2][4096]` (msmpeg4enc.c statics).
struct EncStatic {
    rl_length: [[[[u8; 2]; MAX_RUN + 1]; MAX_LEVEL + 1]; NB_RL_TABLES],
    mv_vector_tables: [[u32; 4096]; 2],
}

fn enc_static() -> &'static EncStatic {
    static ST: OnceLock<EncStatic> = OnceLock::new();
    ST.get_or_init(|| {
        let mut st = EncStatic {
            rl_length: [[[[0u8; 2]; MAX_RUN + 1]; MAX_LEVEL + 1]; NB_RL_TABLES],
            mv_vector_tables: [[0u32; 4096]; 2],
        };
        init_mv_table(
            &mst::MSMP4_MV_TABLE0,
            &mst::MSMP4_MV_TABLE0_LENS,
            &mut st.mv_vector_tables[0],
            0x0000,
            8 + 12,
        );
        init_mv_table(
            &mst::MSMP4_MV_TABLE1,
            &mst::MSMP4_MV_TABLE1_LENS,
            &mut st.mv_vector_tables[1],
            0x000b,
            4 + 12,
        );
        let rls = rl_tables();
        for i in 0..NB_RL_TABLES {
            for level in 1..=MAX_LEVEL as i32 {
                for run in 0..=MAX_RUN as i32 {
                    for last in 0..2 {
                        st.rl_length[i][level as usize][run as usize][last] =
                            get_size_of_code(&rls[i], last as i32, run, level, 0) as u8;
                    }
                }
            }
        }
        st
    })
}

/// `init_mv_table` (msmpeg4enc.c): build the `(mx,my)` -> VLC table.
pub fn init_mv_table(
    mv_table: &[u16],
    mv_table_lens: &[u8],
    mv_vector_table: &mut [u32; 4096],
    escape_code: u32,
    escape_length: u32,
) {
    for i in 0..4096 {
        // (escape_code << 20) | (i << 8) | escape_length
        mv_vector_table[i] = (escape_code << 20) | (i as u32 * 256) | escape_length;
    }
    let mut code: u32 = 0;
    for i in 0..MSMPEG4_MV_TABLES_NB_ELEMS {
        let sym = mv_table[i];
        let len = u32::from(mv_table_lens[i]);
        let x = u32::from(sym >> 8);
        let y = u32::from(sym & 0xFF);
        // We ignore the escape value here and restore it after the loop.
        mv_vector_table[((x << 6) | y) as usize] = (code >> (24 - len)) | len;
        // C: uint32_t code; code += 1U << (32 - len) — unsigned wrap.
        code = code.wrapping_add(1u32 << (32 - len));
    }
    mv_vector_table[0] = (escape_code << 20) | escape_length;
}

/// `ff_msmpeg4_code012` (msmpeg4enc.c).
pub fn ff_msmpeg4_code012(pb: &mut Pb, n: i32) {
    if n == 0 {
        pb.put_bits(1, 0);
    } else {
        pb.put_bits(2, (2 | i32::from(n >= 2)) as u64);
    }
}

/// `get_size_of_code` (msmpeg4enc.c).
pub fn get_size_of_code(rl: &RLTable, last: i32, run: i32, level: i32, intra: i32) -> i32 {
    let mut size = 0i32;
    let run_diff = if intra != 0 { 0 } else { 1 };

    let mut code = rl.get_rl_index(last, run, level);
    size += i32::from(rl.table_vlc[code as usize * 2 + 1]);
    if code == rl.n {
        let level1 = level - i32::from(rl.max_level[last as usize][run as usize]);
        if level1 >= 1 {
            code = rl.get_rl_index(last, run, level1);
        }
        if code == rl.n {
            // esc2
            size += 1;
            if level > MAX_LEVEL as i32 {
                // esc3
                size += 1 + 1 + 6 + 8;
            } else {
                let run1 = run - i32::from(rl.max_run[last as usize][level as usize]) - run_diff;
                if run1 < 0 {
                    // esc3
                    size += 1 + 1 + 6 + 8;
                } else {
                    code = rl.get_rl_index(last, run1, level);
                    if code == rl.n {
                        // esc3
                        size += 1 + 1 + 6 + 8;
                    } else {
                        // second escape
                        size += 1 + 1 + i32::from(rl.table_vlc[code as usize * 2 + 1]);
                    }
                }
            }
        } else {
            // first escape
            size += 1 + 1 + i32::from(rl.table_vlc[code as usize * 2 + 1]);
        }
    } else {
        size += 1;
    }
    size
}

/// `msmpeg4_encode_init_static` (msmpeg4enc.c): force the one-time static
/// table build.
pub fn msmpeg4_encode_init_static() {
    let _ = enc_static();
}

// ---------------------------------------------------------------------------
// MSMPEG4EncContext / MsState
// ---------------------------------------------------------------------------

/// The MSMPEG4-specific encoder state (the fields after `MPVMainEncContext m`
/// in upstream's `MSMPEG4EncContext`).  Kept separate from
/// `MPVMainEncContext` because safe Rust cannot perform the upstream
/// `mpv_to_msmpeg4()` struct-layout cast; see the module docs.
#[derive(Default, Clone)]
pub struct MsState {
    pub mv_table_index: i32,
    pub rl_table_index: i32,
    pub rl_chroma_table_index: i32,
    pub dc_table_index: i32,
    pub use_skip_mb_code: i32,
    pub per_mb_rl_table: i32,
    pub esc3_run_length: i32,
    /// Flat `ac_stats[mb_intra][is_chroma][level][run][last]`.
    pub ac_stats: Vec<u32>,
}

impl MsState {
    const fn new() -> Self {
        Self {
            mv_table_index: 0,
            rl_table_index: 0,
            rl_chroma_table_index: 0,
            dc_table_index: 0,
            use_skip_mb_code: 0,
            per_mb_rl_table: 0,
            esc3_run_length: 0,
            ac_stats: Vec::new(),
        }
    }
}

thread_local! {
    /// The MSMPEG4-specific state while the generic core runs (see the
    /// module docs).  The initial value already owns a zeroed `ac_stats`
    /// so the state can be moved in/out of the thread-local without ever
    /// losing the allocation.
    static MS_STATE: RefCell<MsState> = RefCell::new(MsState {
        ac_stats: vec![0; AC_STATS_LEN],
        ..MsState::new()
    });
}

/// `MSMPEG4EncContext` (msmpeg4enc.h): `MPVMainEncContext m` followed by the
/// MSMPEG4-specific fields.
pub struct MSMPEG4EncContext {
    pub m: MPVMainEncContext,
    pub state: MsState,
}

impl MSMPEG4EncContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            m: MPVMainEncContext::default(),
            state: MsState::new(),
        }
    }
}

impl Default for MSMPEG4EncContext {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// find_best_tables (msmpeg4enc.c)
// ---------------------------------------------------------------------------

fn find_best_tables_state(st: &mut MsState, pict_type: i32, last_non_b_pict_type: i32) {
    let enc = enc_static();
    let mut best = 0i32;
    let mut best_size = i32::MAX;
    let mut chroma_best = 0i32;
    let mut best_chroma_size = i32::MAX;

    for i in 0..3i32 {
        let mut chroma_size = 0i32;
        let mut size = 0i32;

        if i > 0 {
            // ;)
            size += 1;
            chroma_size += 1;
        }
        for level in 0..=MAX_LEVEL as i32 {
            'run: for run in 0..=MAX_RUN as i32 {
                let last_size = size + chroma_size;
                for last in 0..2usize {
                    let inter_count = st.ac_stats[ac_stats_idx(0, 0, level as usize, run as usize, last)]
                        + st.ac_stats[ac_stats_idx(0, 1, level as usize, run as usize, last)];
                    let intra_luma_count =
                        st.ac_stats[ac_stats_idx(1, 0, level as usize, run as usize, last)];
                    let intra_chroma_count =
                        st.ac_stats[ac_stats_idx(1, 1, level as usize, run as usize, last)];

                    if pict_type == AV_PICTURE_TYPE_I {
                        size += intra_luma_count as i32
                            * i32::from(enc.rl_length[i as usize][level as usize][run as usize][last]);
                        chroma_size += intra_chroma_count as i32
                            * i32::from(enc.rl_length[(i + 3) as usize][level as usize][run as usize][last]);
                    } else {
                        size += intra_luma_count as i32
                            * i32::from(enc.rl_length[i as usize][level as usize][run as usize][last])
                            + intra_chroma_count as i32
                                * i32::from(enc.rl_length[(i + 3) as usize][level as usize][run as usize][last])
                            + inter_count as i32
                                * i32::from(enc.rl_length[(i + 3) as usize][level as usize][run as usize][last]);
                    }
                }
                if last_size == size + chroma_size {
                    break 'run;
                }
            }
        }
        if size < best_size {
            best_size = size;
            best = i;
        }
        if chroma_size < best_chroma_size {
            best_chroma_size = chroma_size;
            chroma_best = i;
        }
    }

    if pict_type == AV_PICTURE_TYPE_P {
        chroma_best = best;
    }

    st.ac_stats.fill(0);

    st.rl_table_index = best;
    st.rl_chroma_table_index = chroma_best;

    if pict_type != last_non_b_pict_type {
        st.rl_table_index = 2;
        if pict_type == AV_PICTURE_TYPE_I {
            st.rl_chroma_table_index = 1;
        } else {
            st.rl_chroma_table_index = 2;
        }
    }
}

/// `find_best_tables` (msmpeg4enc.c).
pub fn find_best_tables(ms: &mut MSMPEG4EncContext) {
    let pict_type = ms.m.s.c.pict_type;
    let last_non_b_pict_type = ms.m.last_non_b_pict_type;
    find_best_tables_state(&mut ms.state, pict_type, last_non_b_pict_type);
}

// ---------------------------------------------------------------------------
// msmpeg4_encode_picture_header (msmpeg4enc.c)
// ---------------------------------------------------------------------------

/// `msmpeg4_encode_picture_header` (msmpeg4enc.c).  The MSMPEG4 state is
/// taken from the thread-local (see the module docs).
pub fn msmpeg4_encode_picture_header(m: &mut MPVMainEncContext) -> i32 {
    MS_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        find_best_tables_state(&mut st, m.s.c.pict_type, m.last_non_b_pict_type);

        let s = &mut m.s;
        s.pb.assume_flushed();

        s.pb.put_bits(2, (s.c.pict_type - 1) as u64);

        s.pb.put_bits(5, s.c.qscale as u64);
        if s.c.msmpeg4_version <= MSMP4_V2 {
            st.rl_table_index = 2;
            st.rl_chroma_table_index = 2;
        }

        st.dc_table_index = 1;
        st.mv_table_index = 1; /* only if P-frame */
        st.use_skip_mb_code = 1; /* only if P-frame */
        st.per_mb_rl_table = 0;
        if s.c.msmpeg4_version == MSMP4_WMV1 {
            s.c.inter_intra_pred = i32::from(
                s.c.width.wrapping_mul(s.c.height) < 320 * 240
                    && m.bit_rate <= II_BITRATE
                    && s.c.pict_type == AV_PICTURE_TYPE_P,
            );
        }

        if s.c.pict_type == AV_PICTURE_TYPE_I {
            s.slice_height = s.c.mb_height / 1;
            s.pb.put_bits(5, (0x16 + s.c.mb_height / s.slice_height) as u64);

            if s.c.msmpeg4_version == MSMP4_WMV1 {
                ff_msmpeg4_encode_ext_header(s);
                if m.bit_rate > MBAC_BITRATE {
                    s.pb.put_bits(1, st.per_mb_rl_table as u64);
                }
            }

            if s.c.msmpeg4_version > MSMP4_V2 {
                if st.per_mb_rl_table == 0 {
                    ff_msmpeg4_code012(&mut s.pb, st.rl_chroma_table_index);
                    ff_msmpeg4_code012(&mut s.pb, st.rl_table_index);
                }

                s.pb.put_bits(1, st.dc_table_index as u64);
            }
        } else {
            s.pb.put_bits(1, st.use_skip_mb_code as u64);

            if s.c.msmpeg4_version == MSMP4_WMV1 && m.bit_rate > MBAC_BITRATE {
                s.pb.put_bits(1, st.per_mb_rl_table as u64);
            }

            if s.c.msmpeg4_version > MSMP4_V2 {
                if st.per_mb_rl_table == 0 {
                    ff_msmpeg4_code012(&mut s.pb, st.rl_table_index);
                }

                s.pb.put_bits(1, st.dc_table_index as u64);

                s.pb.put_bits(1, st.mv_table_index as u64);
            }
        }

        s.esc3_level_length = 0;
        st.esc3_run_length = 0;
    });
    0
}

/// `ff_msmpeg4_encode_ext_header` (msmpeg4enc.c).
pub fn ff_msmpeg4_encode_ext_header(s: &mut MPVEncContext) {
    let fps: u32 = if s.c.avctx.framerate.num > 0 && s.c.avctx.framerate.den > 0 {
        (s.c.avctx.framerate.num as u32) / (s.c.avctx.framerate.den as u32)
    } else {
        (s.c.avctx.time_base.den as u32) / (s.c.avctx.time_base.num as u32)
    };

    s.pb.put_bits(5, fps.min(31) as u64); // yes 29.97 -> 29

    let bit_rate = s.c.avctx.bit_rate / 1024;
    s.pb.put_bits(11, bit_rate.min(2047) as u64);

    if s.c.msmpeg4_version >= MSMP4_V3 {
        s.pb.put_bits(1, s.flipflop_rounding as u64);
    } else {
        debug_assert_eq!(s.flipflop_rounding, 0);
    }
}

// ---------------------------------------------------------------------------
// ff_msmpeg4_encode_motion / ff_msmpeg4_handle_slices / msmpeg4v2_encode_motion
// ---------------------------------------------------------------------------

/// `ff_msmpeg4_encode_motion`'s bit writer (the table index is passed
/// explicitly because the public entry point owns the state).
fn encode_motion(pb: &mut Pb, mv_table_index: i32, mut mx: i32, mut my: i32) {
    let enc = enc_static();
    let mv_vector_table = &enc.mv_vector_tables[mv_table_index as usize];

    /* modulo encoding */
    /* WARNING : you cannot reach all the MVs even with the modulo
       encoding. This is a somewhat strange compromise they took !!!  */
    if mx <= -64 {
        mx += 64;
    } else if mx >= 64 {
        mx -= 64;
    }
    if my <= -64 {
        my += 64;
    } else if my >= 64 {
        my -= 64;
    }

    mx += 32;
    my += 32;

    let code = mv_vector_table[((mx << 6) | my) as usize];
    pb.put_bits((code & 0xff) as i32, (code >> 8) as u64);
}

/// `ff_msmpeg4_encode_motion` (msmpeg4enc.c).
pub fn ff_msmpeg4_encode_motion(ms: &mut MSMPEG4EncContext, mx: i32, my: i32) {
    let idx = ms.state.mv_table_index;
    encode_motion(&mut ms.m.s.pb, idx, mx, my);
}

/// `ff_msmpeg4_handle_slices` (msmpeg4enc.c).
pub fn ff_msmpeg4_handle_slices(s: &mut MPVEncContext) {
    if s.c.mb_x == 0 {
        if s.slice_height != 0 && s.c.mb_y % s.slice_height == 0 {
            if s.c.msmpeg4_version < MSMP4_WMV1 {
                ff_mpeg4_clean_buffers(&mut s.c);
            }
            s.c.first_slice_line = 1;
        } else {
            s.c.first_slice_line = 0;
        }
    }
}

/// `msmpeg4v2_encode_motion` (msmpeg4enc.c).
pub fn msmpeg4v2_encode_motion(s: &mut MPVEncContext, mut val: i32) {
    if val == 0 {
        /* zero vector; corresponds to ff_mvtab[0] */
        s.pb.put_bits(1, 0x1);
    } else {
        let bit_size = s.f_code - 1;
        let range = 1 << bit_size;
        if val <= -64 {
            val += 64;
        } else if val >= 64 {
            val -= 64;
        }

        let sign;
        if val >= 0 {
            sign = 0;
        } else {
            val = -val;
            sign = 1;
        }
        val -= 1;
        let code = (val >> bit_size) + 1;
        let bits = val & (range - 1);

        let len = i32::from(h263t::MVTAB[code as usize][1]) + 1;
        let v = (i32::from(h263t::MVTAB[code as usize][0]) << 1) | sign;
        s.pb.put_bits(len, v as u64);
        if bit_size > 0 {
            s.pb.put_bits(bit_size, bits as u64);
        }
    }
}

// ---------------------------------------------------------------------------
// msmpeg4_encode_dc / ff_msmpeg4_encode_block (msmpeg4enc.c)
// ---------------------------------------------------------------------------

/// `get_bits_diff` (inline in mpegvideoenc.h).
#[inline]
fn get_bits_diff(s: &mut MPVEncContext) -> i32 {
    let bits = s.pb.put_bits_count();
    let last = s.last_bits;
    s.last_bits = bits;
    bits - last
}

/// Third escape writer (shared by `ff_msmpeg4_encode_block`).
fn encode_esc3(
    s: &mut MPVEncContext,
    st: &mut MsState,
    last: i32,
    run: i32,
    sign: i32,
    slevel: i32,
    level: i32,
) {
    s.pb.put_bits(1, 0);
    s.pb.put_bits(1, last as u64);
    if s.c.msmpeg4_version >= MSMP4_WMV1 {
        if s.esc3_level_length == 0 {
            s.esc3_level_length = 8;
            st.esc3_run_length = 6;
            // ESCLVLSZ + ESCRUNSZ
            if s.c.qscale < 8 {
                s.pb.put_bits(6, 3);
            } else {
                s.pb.put_bits(8, 3);
            }
        }
        s.pb.put_bits(st.esc3_run_length, run as u64);
        s.pb.put_bits(1, sign as u64);
        s.pb.put_bits(s.esc3_level_length, level as u64);
    } else {
        s.pb.put_bits(6, run as u64);
        s.pb.put_sbits(8, slevel);
    }
}

/// `msmpeg4_encode_dc` (msmpeg4enc.c).
pub fn msmpeg4_encode_dc(ms: &mut MSMPEG4EncContext, level: i32, n: i32, dir_ptr: &mut i32) {
    let s = &mut ms.m.s;
    let st = &mut ms.state;
    let (pred, dc_idx) = ff_msmpeg4_pred_dc(&s.c, n, dir_ptr);

    /* update predictor */
    let scale = if n < 4 { s.c.y_dc_scale } else { s.c.c_dc_scale };
    *s.c.dc_val_base.get_mut(dc_idx as isize) = level.wrapping_mul(scale) as i16;

    /* do the prediction */
    let mut level = level.wrapping_sub(pred);

    if s.c.msmpeg4_version <= MSMP4_V2 {
        let e = if n < 4 {
            dc_tables().v2_dc_lum[(level + 256) as usize]
        } else {
            dc_tables().v2_dc_chroma[(level + 256) as usize]
        };
        s.pb.put_bits(e[1] as i32, e[0] as u64);
    } else {
        let mut sign = 0;
        if level < 0 {
            level = -level;
            sign = 1;
        }
        let mut code = level;
        if code > DC_MAX {
            code = DC_MAX;
        }

        let e = mst::MSMP4_DC_TABLES[st.dc_table_index as usize][(n >= 4) as usize]
            [code as usize];
        s.pb.put_bits(e[1] as i32, e[0] as u64);

        if code == DC_MAX {
            s.pb.put_bits(8, level as u64);
        }

        if level != 0 {
            s.pb.put_bits(1, sign as u64);
        }
    }
}

/// `ff_msmpeg4_encode_block` (msmpeg4enc.c).  The MSMPEG4 state is taken
/// from the thread-local (see the module docs).
pub fn ff_msmpeg4_encode_block(s: &mut MPVEncContext, block: &mut [i16; 64], n: i32) {
    MS_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        encode_block(s, &mut st, block, n);
    });
}

fn encode_block(s: &mut MPVEncContext, st: &mut MsState, block: &mut [i16; 64], n: i32) {
    let mut dc_pred_dir = 0i32;
    let rl_idx: i32;
    let run_diff: i32;
    let scantable: [u8; 64];
    let mut i: i32;

    if s.c.mb_intra != 0 {
        msmpeg4_encode_dc_state(s, st, i32::from(block[0]), n, &mut dc_pred_dir);
        i = 1;
        rl_idx = if n < 4 {
            st.rl_table_index
        } else {
            3 + st.rl_chroma_table_index
        };
        run_diff = i32::from(s.c.msmpeg4_version >= MSMP4_WMV1);
        scantable = s.c.intra_scantable.permutated;
    } else {
        i = 0;
        rl_idx = 3 + st.rl_table_index;
        run_diff = i32::from(s.c.msmpeg4_version > MSMP4_V2);
        scantable = s.c.inter_scantable.permutated;
    }

    let rls = rl_tables();
    let rl = &rls[rl_idx as usize];

    /* recalculate block_last_index for M$ wmv1 */
    let mut last_index;
    if s.c.msmpeg4_version >= MSMP4_WMV1 && s.c.block_last_index[n as usize] > 0 {
        last_index = 63i32;
        while last_index >= 0 {
            if block[scantable[last_index as usize] as usize] != 0 {
                break;
            }
            last_index -= 1;
        }
        s.c.block_last_index[n as usize] = last_index;
    } else {
        last_index = s.c.block_last_index[n as usize];
    }

    /* AC coefs */
    let mut last_non_zero = i - 1;
    while i <= last_index {
        let j = scantable[i as usize] as i32;
        let mut level = i32::from(block[j as usize]);
        if level != 0 {
            let run = i - last_non_zero - 1;
            let last = i32::from(i == last_index);
            let mut sign = 0;
            let slevel = level;
            if level < 0 {
                sign = 1;
                level = -level;
            }

            if level <= MAX_LEVEL as i32 && run <= MAX_RUN as i32 {
                st.ac_stats[ac_stats_idx(
                    s.c.mb_intra as usize,
                    (n > 3) as usize,
                    level as usize,
                    run as usize,
                    last as usize,
                )] += 1;
            }

            st.ac_stats[ac_stats_idx(
                s.c.mb_intra as usize,
                (n > 3) as usize,
                40,
                63,
                0,
            )] += 1; // esc3 like

            let mut code = rl.get_rl_index(last, run, level);
            s.pb.put_bits(
                i32::from(rl.table_vlc[code as usize * 2 + 1]),
                rl.table_vlc[code as usize * 2] as u64,
            );
            if code == rl.n {
                let level1 = level - i32::from(rl.max_level[last as usize][run as usize]);
                if level1 >= 1 {
                    code = rl.get_rl_index(last, run, level1);
                }
                if code == rl.n {
                    // esc2
                    s.pb.put_bits(1, 0);
                    if level > MAX_LEVEL as i32 {
                        encode_esc3(s, st, last, run, sign, slevel, level);
                    } else {
                        let run1 =
                            run - i32::from(rl.max_run[last as usize][level as usize]) - run_diff;
                        if run1 < 0 {
                            encode_esc3(s, st, last, run, sign, slevel, level);
                        } else {
                            let code1 = rl.get_rl_index(last, run1 + 1, level);
                            if s.c.msmpeg4_version == MSMP4_WMV1 && code1 == rl.n {
                                encode_esc3(s, st, last, run, sign, slevel, level);
                            } else {
                                let code2 = rl.get_rl_index(last, run1, level);
                                if code2 == rl.n {
                                    encode_esc3(s, st, last, run, sign, slevel, level);
                                } else {
                                    /* second escape */
                                    s.pb.put_bits(1, 1);
                                    s.pb.put_bits(
                                        i32::from(rl.table_vlc[code2 as usize * 2 + 1]),
                                        rl.table_vlc[code2 as usize * 2] as u64,
                                    );
                                    s.pb.put_bits(1, sign as u64);
                                }
                            }
                        }
                    }
                } else {
                    /* first escape */
                    s.pb.put_bits(1, 1);
                    s.pb.put_bits(
                        i32::from(rl.table_vlc[code as usize * 2 + 1]),
                        rl.table_vlc[code as usize * 2] as u64,
                    );
                    s.pb.put_bits(1, sign as u64);
                }
            } else {
                s.pb.put_bits(1, sign as u64);
            }
            last_non_zero = i;
        }
        i += 1;
    }
}

/// `msmpeg4_encode_dc` with the state passed explicitly (the block encoder
/// already holds `&mut MsState`).
fn msmpeg4_encode_dc_state(
    s: &mut MPVEncContext,
    st: &mut MsState,
    level: i32,
    n: i32,
    dir_ptr: &mut i32,
) {
    let (pred, dc_idx) = ff_msmpeg4_pred_dc(&s.c, n, dir_ptr);

    /* update predictor */
    let scale = if n < 4 { s.c.y_dc_scale } else { s.c.c_dc_scale };
    *s.c.dc_val_base.get_mut(dc_idx as isize) = level.wrapping_mul(scale) as i16;

    /* do the prediction */
    let mut level = level.wrapping_sub(pred);

    if s.c.msmpeg4_version <= MSMP4_V2 {
        let e = if n < 4 {
            dc_tables().v2_dc_lum[(level + 256) as usize]
        } else {
            dc_tables().v2_dc_chroma[(level + 256) as usize]
        };
        s.pb.put_bits(e[1] as i32, e[0] as u64);
    } else {
        let mut sign = 0;
        if level < 0 {
            level = -level;
            sign = 1;
        }
        let mut code = level;
        if code > DC_MAX {
            code = DC_MAX;
        }

        let e = mst::MSMP4_DC_TABLES[st.dc_table_index as usize][(n >= 4) as usize]
            [code as usize];
        s.pb.put_bits(e[1] as i32, e[0] as u64);

        if code == DC_MAX {
            s.pb.put_bits(8, level as u64);
        }

        if level != 0 {
            s.pb.put_bits(1, sign as u64);
        }
    }
}

// ---------------------------------------------------------------------------
// msmpeg4_encode_mb (msmpeg4enc.c)
// ---------------------------------------------------------------------------

/// `msmpeg4_encode_mb` (msmpeg4enc.c).  The MSMPEG4 state is taken from the
/// thread-local (see the module docs).
pub fn msmpeg4_encode_mb(
    s: &mut MPVEncContext,
    block: &mut [[i16; 64]; 12],
    motion_x: i32,
    motion_y: i32,
) {
    MS_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        encode_mb(s, &mut st, block, motion_x, motion_y);
    });
}

fn encode_mb(
    s: &mut MPVEncContext,
    st: &mut MsState,
    block: &mut [[i16; 64]; 12],
    motion_x: i32,
    motion_y: i32,
) {
    let mut cbp;
    let mut coded_cbp;
    let mut pred_x;
    let mut pred_y;

    ff_msmpeg4_handle_slices(s);

    if s.c.mb_intra == 0 {
        /* compute cbp */
        cbp = 0;
        for i in 0..6 {
            if s.c.block_last_index[i] >= 0 {
                cbp |= 1 << (5 - i);
            }
        }
        if st.use_skip_mb_code != 0 && (cbp | motion_x | motion_y) == 0 {
            /* skip macroblock */
            s.pb.put_bits(1, 1);
            s.last_bits += 1;
            s.misc_bits += 1;

            return;
        }
        if st.use_skip_mb_code != 0 {
            s.pb.put_bits(1, 0); /* mb coded */
        }

        if s.c.msmpeg4_version <= MSMP4_V2 {
            s.pb.put_bits(
                i32::from(mst::V2_MB_TYPE[(cbp & 3) as usize][1]),
                mst::V2_MB_TYPE[(cbp & 3) as usize][0] as u64,
            );
            if cbp & 3 != 3 {
                coded_cbp = cbp ^ 0x3C;
            } else {
                coded_cbp = cbp;
            }

            s.pb.put_bits(
                i32::from(h263t::CBPY_TAB[(coded_cbp >> 2) as usize][1]),
                h263t::CBPY_TAB[(coded_cbp >> 2) as usize][0] as u64,
            );

            s.misc_bits += get_bits_diff(s);

            pred_x = 0;
            pred_y = 0;
            ff_h263_pred_motion(&mut s.c, 0, 0, &mut pred_x, &mut pred_y);
            msmpeg4v2_encode_motion(s, motion_x - pred_x);
            msmpeg4v2_encode_motion(s, motion_y - pred_y);
        } else {
            s.pb.put_bits(
                mst::TABLE_MB_NON_INTRA[(cbp + 64) as usize][1] as i32,
                mst::TABLE_MB_NON_INTRA[(cbp + 64) as usize][0] as u64,
            );

            s.misc_bits += get_bits_diff(s);

            /* motion vector */
            pred_x = 0;
            pred_y = 0;
            ff_h263_pred_motion(&mut s.c, 0, 0, &mut pred_x, &mut pred_y);
            encode_motion(
                &mut s.pb,
                st.mv_table_index,
                motion_x - pred_x,
                motion_y - pred_y,
            );
        }

        s.mv_bits += get_bits_diff(s);

        for i in 0..6 {
            encode_block(s, st, &mut block[i as usize], i);
        }
        s.p_tex_bits += get_bits_diff(s);
    } else {
        /* compute cbp */
        cbp = 0;
        for i in 0..6 {
            let val = i32::from(s.c.block_last_index[i] >= 1);
            cbp |= val << (5 - i);
        }
        if s.c.msmpeg4_version <= MSMP4_V2 {
            if s.c.pict_type == AV_PICTURE_TYPE_I {
                s.pb.put_bits(
                    i32::from(mst::V2_INTRA_CBPC[(cbp & 3) as usize][1]),
                    mst::V2_INTRA_CBPC[(cbp & 3) as usize][0] as u64,
                );
            } else {
                if st.use_skip_mb_code != 0 {
                    s.pb.put_bits(1, 0); /* mb coded */
                }
                s.pb.put_bits(
                    i32::from(mst::V2_MB_TYPE[((cbp & 3) + 4) as usize][1]),
                    mst::V2_MB_TYPE[((cbp & 3) + 4) as usize][0] as u64,
                );
            }
            s.pb.put_bits(1, 0); /* no AC prediction yet */
            s.pb.put_bits(
                i32::from(h263t::CBPY_TAB[(cbp >> 2) as usize][1]),
                h263t::CBPY_TAB[(cbp >> 2) as usize][0] as u64,
            );
        } else {
            if s.c.pict_type == AV_PICTURE_TYPE_I {
                /* compute coded_cbp; the 0x3 corresponds to chroma cbp;
                 * luma coded_cbp are set in the loop below */
                coded_cbp = cbp & 0x3;
                for i in 0..4 {
                    let mut cb_idx = 0usize;
                    let pred = ff_msmpeg4_coded_block_pred(&s.c, i, &mut cb_idx);
                    let val = i32::from(s.c.block_last_index[i as usize] >= 1);
                    // `*coded_block = val` in C writes through the pointer into
                    // the padded b8 array; corner (out-of-range) writes land in
                    // the zero padding and are never read back by a real block.
                    if let Some(slot) = s.c.coded_block.get_mut(cb_idx) {
                        *slot = val as u8;
                    }
                    let val = val ^ pred;
                    coded_cbp |= val << (5 - i);
                }

                s.pb.put_bits(
                    i32::from(mst::MSMP4_MB_I_TABLE[coded_cbp as usize][1]),
                    mst::MSMP4_MB_I_TABLE[coded_cbp as usize][0] as u64,
                );
            } else {
                if st.use_skip_mb_code != 0 {
                    s.pb.put_bits(1, 0); /* mb coded */
                }
                s.pb.put_bits(
                    mst::TABLE_MB_NON_INTRA[cbp as usize][1] as i32,
                    mst::TABLE_MB_NON_INTRA[cbp as usize][0] as u64,
                );
            }
            s.pb.put_bits(1, 0); /* no AC prediction yet */
            if s.c.inter_intra_pred != 0 {
                s.c.h263_aic_dir = 0;
                s.pb.put_bits(
                    i32::from(mst::TABLE_INTER_INTRA[s.c.h263_aic_dir as usize][1]),
                    mst::TABLE_INTER_INTRA[s.c.h263_aic_dir as usize][0] as u64,
                );
            }
        }
        s.misc_bits += get_bits_diff(s);

        for i in 0..6 {
            encode_block(s, st, &mut block[i as usize], i);
        }
        s.i_tex_bits += get_bits_diff(s);
        s.i_count += 1;
    }
}

// ---------------------------------------------------------------------------
// ff_msmpeg4_encode_init (msmpeg4enc.c)
// ---------------------------------------------------------------------------

/// `ff_msmpeg4_encode_init` (msmpeg4enc.c).
pub fn ff_msmpeg4_encode_init(m: &mut MPVMainEncContext) {
    let version = m.s.c.msmpeg4_version;
    ff_msmpeg4_common_init(
        &mut m.s.c,
        &mut m.s.permutated_intra_h_scantable,
        &mut m.s.permutated_intra_v_scantable,
    );

    if version <= MSMP4_WMV1 {
        m.encode_picture_header = Some(msmpeg4_encode_picture_header);
        m.s.encode_mb = Some(msmpeg4_encode_mb);
    }

    if version >= MSMP4_WMV1 {
        m.s.min_qcoeff = -255;
        m.s.max_qcoeff = 255;
    }

    msmpeg4_encode_init_static();
}

// ---------------------------------------------------------------------------
// msmpeg4.c support: ff_msmpeg4_common_init / coded_block_pred / pred_dc
// ---------------------------------------------------------------------------

/// `ff_msmpeg4_common_init` (msmpeg4.c).
pub fn ff_msmpeg4_common_init(
    s: &mut MpegEncContext,
    permutated_intra_h_scantable: &mut [u8; 64],
    permutated_intra_v_scantable: &mut [u8; 64],
) {
    match s.msmpeg4_version {
        MSMP4_V1 | MSMP4_V2 => {
            // Correct *_dc_scale_tables (ff_mpeg1_dc_scale_table) is the default
        }
        MSMP4_V3 => {
            if s.workaround_bugs != 0 {
                s.y_dc_scale_table = &mst::OLD_Y_DC_SCALE;
                s.c_dc_scale_table = &mst::WMV1_C_DC_SCALE;
            } else {
                s.y_dc_scale_table = &mst::MPEG4_Y_DC_SCALE;
                s.c_dc_scale_table = &mst::MPEG4_C_DC_SCALE;
            }
        }
        // MSMP4_WMV2 falls through to MSMP4_WMV1 (ff_wmv2dsp_init is a
        // DSP-table no-op for the C reference path).
        MSMP4_WMV2 | MSMP4_WMV1 => {
            s.y_dc_scale_table = &mst::WMV1_Y_DC_SCALE;
            s.c_dc_scale_table = &mst::WMV1_C_DC_SCALE;
            ff_init_scantable(
                &s.idsp.idct_permutation,
                &mut s.intra_scantable,
                &mst::WMV1_SCANTABLE[1],
            );
            ff_init_scantable(
                &s.idsp.idct_permutation,
                &mut s.inter_scantable,
                &mst::WMV1_SCANTABLE[0],
            );
            ff_permute_scantable(
                permutated_intra_h_scantable,
                &mst::WMV1_SCANTABLE[2],
                &s.idsp.idct_permutation,
            );
            ff_permute_scantable(
                permutated_intra_v_scantable,
                &mst::WMV1_SCANTABLE[3],
                &s.idsp.idct_permutation,
            );
        }
        _ => {}
    }

    // msmpeg4_common_init_static: ff_rl_init on all six tables +
    // init_h263_dc_for_msmpeg4.
    let _ = rl_tables();
    let _ = dc_tables();
}

/// `ff_msmpeg4_coded_block_pred` (msmpeg4.c).  Returns the prediction and
/// stores the raw `coded_block` index in `coded_block_ptr` (the C code
/// returns a pointer into `s->coded_block`).
pub fn ff_msmpeg4_coded_block_pred(s: &MpegEncContext, n: i32, coded_block_ptr: &mut usize) -> i32 {
    let xy = s.block_index[n as usize];
    let wrap = s.b8_stride;

    /* B C
     * A X
     */
    // The C code reads through `s->coded_block`, a pointer into the
    // zero-initialised b8 array, so the neighbours above/left of the first
    // macroblock row are the zero padding.  The local model keeps the slice
    // that starts at that pointer, hence out-of-range indices are the zero
    // padding (a real block never reads a corner write back).
    let get = |idx: i32| -> i32 {
        if idx >= 0 {
            s.coded_block.get(idx as usize).copied().unwrap_or(0) as i32
        } else {
            0
        }
    };
    let a = get(xy - 1);
    let b = get(xy - 1 - wrap);
    let c = get(xy - wrap);

    let pred = if b == c { a } else { c };

    /* store value */
    *coded_block_ptr = xy as usize;
    pred
}

/// `get_dc` (msmpeg4.c): 8x8 block average, `FASTDIV((sum + (scale>>1)), scale)`.
fn get_dc(plane: &[u8], origin: i64, stride: isize, scale: i32, block_size: i32) -> i32 {
    let mut sum = 0i32;
    for y in 0..block_size {
        for x in 0..block_size {
            let idx = origin + y as i64 * stride as i64 + x as i64;
            if idx >= 0 && (idx as usize) < plane.len() {
                sum += i32::from(plane[idx as usize]);
            }
        }
    }
    fastdiv((sum + (scale >> 1)) as u32, scale as u32) as i32
}

/// `ff_msmpeg4_pred_dc` (msmpeg4.c).  Returns `(pred, dc_val_index)` where
/// `dc_val_index` is the raw index into `s->dc_val` (the C code returns
/// `&dc_val[0]`).
pub fn ff_msmpeg4_pred_dc(s: &MpegEncContext, n: i32, dir_ptr: &mut i32) -> (i32, i32) {
    let n_us = n as usize;
    let scale = if n < 4 { s.y_dc_scale } else { s.c_dc_scale };
    let wrap = s.block_wrap[n_us];
    let base = s.block_index[n_us];

    /* find prediction */
    let mut a = i32::from(*s.dc_val_base.get((base - 1) as isize));
    let mut b = i32::from(*s.dc_val_base.get((base - 1 - wrap) as isize));
    let mut c = i32::from(*s.dc_val_base.get((base - wrap) as isize));

    /* B C
     * A X
     */
    if s.first_slice_line != 0 && (n & 2) == 0 && s.msmpeg4_version < MSMP4_WMV1 {
        b = 1024;
        c = 1024;
    }

    /* Divisions are costly everywhere; optimize the most common case. */
    if scale == 8 {
        a = (a + (8 >> 1)) / 8;
        b = (b + (8 >> 1)) / 8;
        c = (c + (8 >> 1)) / 8;
    } else {
        a = fastdiv((a + (scale >> 1)) as u32, scale as u32) as i32;
        b = fastdiv((b + (scale >> 1)) as u32, scale as u32) as i32;
        c = fastdiv((c + (scale >> 1)) as u32, scale as u32) as i32;
    }

    let pred;
    /* XXX: WARNING: they did not choose the same test as MPEG-4. This
       is very important ! */
    if s.msmpeg4_version > MSMP4_V3 {
        if s.inter_intra_pred != 0 {
            if n == 1 {
                pred = a;
                *dir_ptr = 0;
            } else if n == 2 {
                pred = c;
                *dir_ptr = 1;
            } else if n == 3 {
                if (a - b).abs() < (b - c).abs() {
                    pred = c;
                    *dir_ptr = 1;
                } else {
                    pred = a;
                    *dir_ptr = 0;
                }
            } else {
                let bs = 8 >> s.avctx.lowres;
                let (wrap2, block_off, pidx);
                if n < 4 {
                    wrap2 = s.linesize as i32;
                    block_off = ((n >> 1) + 2 * s.mb_y) * bs * wrap2
                        + ((n & 1) + 2 * s.mb_x) * bs;
                    pidx = 0usize;
                } else {
                    wrap2 = s.uvlinesize as i32;
                    block_off = s.mb_y * bs * wrap2 + s.mb_x * bs;
                    pidx = (n - 3) as usize;
                }
                let origin = s.cur_pic.data[pidx] as i64;
                let dest = origin + block_off as i64;
                let scale8 = scale * 8 >> (2 * s.avctx.lowres);
                let (plane, wrap_us) = {
                    let pic = s.cur_pic.ptr.as_ref().unwrap().borrow();
                    (pic.f.plane(pidx).to_vec(), wrap2)
                };
                let a2 = if s.mb_x == 0 {
                    (1024 + (scale >> 1)) / scale
                } else {
                    get_dc(&plane, dest - bs as i64, wrap_us as isize, scale8, bs)
                };
                let c2 = if s.mb_y == 0 {
                    (1024 + (scale >> 1)) / scale
                } else {
                    get_dc(
                        &plane,
                        dest - bs as i64 * wrap_us as i64,
                        wrap_us as isize,
                        scale8,
                        bs,
                    )
                };
                if s.h263_aic_dir == 0 {
                    pred = a2;
                    *dir_ptr = 0;
                } else if s.h263_aic_dir == 1 {
                    if n == 0 {
                        pred = c2;
                        *dir_ptr = 1;
                    } else {
                        pred = a2;
                        *dir_ptr = 0;
                    }
                } else if s.h263_aic_dir == 2 {
                    if n == 0 {
                        pred = a2;
                        *dir_ptr = 0;
                    } else {
                        pred = c2;
                        *dir_ptr = 1;
                    }
                } else {
                    pred = c2;
                    *dir_ptr = 1;
                }
            }
        } else {
            if (a - b).abs() < (b - c).abs() {
                pred = c;
                *dir_ptr = 1;
            } else {
                pred = a;
                *dir_ptr = 0;
            }
        }
    } else {
        if (a - b).abs() <= (b - c).abs() {
            pred = c;
            *dir_ptr = 1;
        } else {
            pred = a;
            *dir_ptr = 0;
        }
    }

    /* update predictor */
    (pred, base)
}

// ---------------------------------------------------------------------------
// MsMpeg4Encoder — the Encoder-trait surface
// ---------------------------------------------------------------------------

/// `ff_msmpeg4v2_encoder` / `ff_msmpeg4v3_encoder` / `ff_wmv1_encoder`
/// (msmpeg4enc.c) driven through the generic `mpegvideo_enc` core.
pub struct MsMpeg4Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    ms: MSMPEG4EncContext,
    avctx: Avctx,
    width: i32,
    height: i32,
    /// `avctx->gop_size` (default 12).
    pub gop_size: i32,
    /// `avctx->max_b_frames` (default 0).
    pub max_b_frames: i32,
    /// `avctx->bit_rate` (default 200000).
    pub bit_rate: i64,
    /// `avctx->flags` (`AV_CODEC_FLAG_QSCALE` for `-q:v`).
    pub flags: i32,
    /// `avctx->global_quality` in lambda units (`qscale * FF_QP2LAMBDA`).
    pub global_quality: i32,
    /// `avctx->time_base` (default 1/25).
    pub time_base: AVRational,
    /// `avctx->framerate` (default 25/1).
    pub framerate: AVRational,
}

impl Default for MsMpeg4Encoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: AV_CODEC_ID_MSMPEG4V2,
            ms: MSMPEG4EncContext::new(),
            avctx: Avctx::default(),
            width: 0,
            height: 0,
            gop_size: 12,
            max_b_frames: 0,
            bit_rate: 200_000,
            flags: 0,
            global_quality: FF_QP2LAMBDA * 2,
            time_base: AVRational::new(1, 25),
            framerate: AVRational::new(25, 1),
        }
    }
}

impl MsMpeg4Encoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            codec_id,
            ..Self::default()
        }
    }

    /// Fixed-quantizer encoder (`-q:v qscale`, `AV_CODEC_FLAG_QSCALE`).
    #[must_use]
    pub fn with_qscale(codec_id: i32, qscale: i32) -> Self {
        Self {
            codec_id,
            flags: AV_CODEC_FLAG_QSCALE,
            global_quality: FF_QP2LAMBDA * qscale,
            ..Self::default()
        }
    }

    /// Move the MSMPEG4 state into the thread-local, run `f`, move it back.
    fn with_state<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let prev = {
            let state = std::mem::take(&mut self.ms.state);
            MS_STATE.with(|st| st.replace(state))
        };
        let ret = f(self);
        self.ms.state = MS_STATE.with(|st| st.replace(prev));
        ret
    }
}

/// Copy the core's packet into an owning `AVPacket`.
fn packet_from(pkt: AVPacket) -> AVPacket {
    let mut out = AVPacket::new(pkt.data());
    out.pts = pkt.pts;
    out.dts = pkt.dts;
    out.duration = pkt.duration;
    out.flags = pkt.flags;
    out.time_base = pkt.time_base;
    out.side_data = pkt.side_data;
    out
}

impl Encoder for MsMpeg4Encoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // CODEC_PIXFMTS(AV_PIX_FMT_YUV420P): the generic open check rejects
        // everything else with AVERROR(EINVAL).
        if par.format != AV_PIX_FMT_YUV420P {
            return Err(AVERROR_EINVAL);
        }
        // encode_preinit_video: "dimensions not set".
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_EINVAL);
        }
        self.codec_id = par.codec_id;
        self.width = par.width;
        self.height = par.height;

        let mut avctx = Avctx::default();
        avctx.codec_type = AVMEDIA_TYPE_VIDEO;
        avctx.codec_id = par.codec_id;
        avctx.codec_name = self.name();
        avctx.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;
        avctx.width = par.width;
        avctx.height = par.height;
        avctx.pix_fmt = par.format;
        avctx.bit_rate = self.bit_rate;
        avctx.gop_size = self.gop_size;
        avctx.max_b_frames = self.max_b_frames;
        avctx.flags = self.flags;
        avctx.time_base = self.time_base;
        avctx.framerate = self.framerate;

        let ret = ff_mpv_encode_init(&mut avctx, &mut self.ms.m);
        if ret < 0 {
            return Err(ret);
        }
        // ff_mpv_encode_init calls the local ff_msmpeg4_encode_init stub;
        // run the real initialisation now (same order as upstream).
        ff_msmpeg4_encode_init(&mut self.ms.m);

        self.avctx = avctx;
        self.ms.state = MsState::new();
        self.ms.state.ac_stats = vec![0; AC_STATS_LEN];
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                let mut pkt = AVPacket::default();
                let ret = self.with_state(|this| {
                    ff_mpv_encode_picture(&mut this.avctx, &mut this.ms.m, &mut pkt, None)
                });
                if ret < 0 {
                    return Err(ret);
                }
                if pkt.size() > 0 {
                    self.queue.push_back(packet_from(pkt));
                }
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut pkt = AVPacket::default();
                let ret = self.with_state(|this| {
                    ff_mpv_encode_picture(&mut this.avctx, &mut this.ms.m, &mut pkt, Some(f))
                });
                if ret < 0 {
                    return Err(ret);
                }
                if pkt.size() > 0 {
                    self.queue.push_back(packet_from(pkt));
                }
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        match self.codec_id {
            AV_CODEC_ID_MSMPEG4V2 => "msmpeg4v2",
            AV_CODEC_ID_MSMPEG4V3 => "msmpeg4",
            AV_CODEC_ID_WMV1 => "wmv1",
            _ => "msmpeg4",
        }
    }
}

// ---------------------------------------------------------------------------
// FFCodec descriptors (msmpeg4enc.c) — ported as data
// ---------------------------------------------------------------------------

/// `ff_msmpeg4v2_encoder.p.name` / `.p.id` / pixfmt / capabilities.
pub const MSMPEG4V2_ENCODER_NAME: &str = "msmpeg4v2";
pub const MSMPEG4V2_ENCODER_LONG_NAME: &str = "MPEG-4 part 2 Microsoft variant version 2";
pub const MSMPEG4V2_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_MSMPEG4V2;
pub const MSMPEG4V2_ENCODER_PIX_FMT_YUV420P: i32 = AV_PIX_FMT_YUV420P;
pub const MSMPEG4V2_ENCODER_CAPS: i32 = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;

/// `ff_msmpeg4v3_encoder.p.name` / `.p.id` / pixfmt / capabilities.
pub const MSMPEG4V3_ENCODER_NAME: &str = "msmpeg4";
pub const MSMPEG4V3_ENCODER_LONG_NAME: &str = "MPEG-4 part 2 Microsoft variant version 3";
pub const MSMPEG4V3_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_MSMPEG4V3;
pub const MSMPEG4V3_ENCODER_PIX_FMT_YUV420P: i32 = AV_PIX_FMT_YUV420P;
pub const MSMPEG4V3_ENCODER_CAPS: i32 = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;

/// `ff_wmv1_encoder.p.name` / `.p.id` / pixfmt / capabilities.
pub const WMV1_ENCODER_NAME: &str = "wmv1";
pub const WMV1_ENCODER_LONG_NAME: &str = "Windows Media Video 7";
pub const WMV1_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_WMV1;
pub const WMV1_ENCODER_PIX_FMT_YUV420P: i32 = AV_PIX_FMT_YUV420P;
pub const WMV1_ENCODER_CAPS: i32 = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE;

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(pb: &mut Pb) -> Vec<u8> {
        pb.flush_put_bits();
        pb.output().to_vec()
    }

    fn new_state() -> MsState {
        let mut s = MsState::new();
        s.ac_stats = vec![0; AC_STATS_LEN];
        s
    }

    fn set_state(st: &mut MsState) {
        MS_STATE.with(|cell| *cell.borrow_mut() = st.clone());
    }

    fn get_state() -> MsState {
        MS_STATE.with(|cell| cell.borrow().clone())
    }

    #[test]
    fn code012_known() {
        let mut pb = Pb::with_size(256);
        ff_msmpeg4_code012(&mut pb, 0);
        assert_eq!(bytes(&mut pb), vec![0x00]);
        let mut pb = Pb::with_size(256);
        ff_msmpeg4_code012(&mut pb, 1);
        assert_eq!(bytes(&mut pb), vec![0x80]); // 10
        let mut pb = Pb::with_size(256);
        ff_msmpeg4_code012(&mut pb, 2);
        assert_eq!(bytes(&mut pb), vec![0xC0]); // 11
        let mut pb = Pb::with_size(256);
        ff_msmpeg4_code012(&mut pb, 3);
        assert_eq!(bytes(&mut pb), vec![0xC0]); // 11
    }

    #[test]
    fn mv_vector_table0_known() {
        // init_mv_table(ff_msmp4_mv_table0, ..., escape 0x0000, 8+12):
        // entry 0 is the escape (0x0000 << 20 | 20).
        let mut tab = [0u32; 4096];
        init_mv_table(
            &mst::MSMP4_MV_TABLE0,
            &mst::MSMP4_MV_TABLE0_LENS,
            &mut tab,
            0x0000,
            8 + 12,
        );
        assert_eq!(tab[0], 20); // escape: code 0, len 20
        // The escape symbol (index 0, len 8) consumes canonical code 0 and
        // advances the accumulator to 1<<24.  The first real symbol
        // E(31,39) = (31<<8)|39 lands at (31<<6)|39 = 2023 with len 12 and
        // code (1<<24)>>(24-12) = 1<<12 = 4096.
        let sym = mst::MSMP4_MV_TABLE0[1];
        let idx = ((u32::from(sym >> 8) << 6) | u32::from(sym & 0xFF)) as usize;
        assert_eq!(idx, 2023);
        assert_eq!(tab[idx], (16 << 8) | 12);
        // The escape length is 20 bits and the code is 0.
        assert_eq!(tab[0] >> 8, 0);
        assert_eq!(tab[0] & 0xff, 20);
    }

    #[test]
    fn mv_vector_table1_known() {
        let mut tab = [0u32; 4096];
        init_mv_table(
            &mst::MSMP4_MV_TABLE1,
            &mst::MSMP4_MV_TABLE1_LENS,
            &mut tab,
            0x000b,
            4 + 12,
        );
        assert_eq!(tab[0], (0x000b << 20) | 16); // escape code 0x0b, len 16
        // Every entry is either the escape or a real code; spot-check that
        // the real codes have len <= 15 and the escape has len 16.
        for &e in tab.iter() {
            let l = e & 0xff;
            assert!(l == 16 || l <= 15);
        }
    }

    #[test]
    fn get_size_of_code_known() {
        let rls = rl_tables();
        // (last=1, run=0, level=1) is the shortest VLC in every table.
        for i in 0..NB_RL_TABLES {
            let sz = get_size_of_code(&rls[i], 1, 0, 1, 0);
            assert!(sz > 0 && sz < 30, "table {i} size {sz}");
        }
        // The escape path: a huge level/run must take the third escape
        // (1 + 1 + 6 + 8 = 16 bits plus the initial VLC length).
        let sz = get_size_of_code(&rls[0], 1, 63, 64, 0);
        assert!(sz >= 16);
    }

    #[test]
    fn msmpeg4v2_encode_motion_known() {
        let mut s = MPVEncContext::default();
        s.f_code = 1;
        s.pb = Pb::with_size(256);
        msmpeg4v2_encode_motion(&mut s, 0);
        assert_eq!(bytes(&mut s.pb), vec![0x80]); // '1'

        let mut s = MPVEncContext::default();
        s.f_code = 1;
        s.pb = Pb::with_size(256);
        msmpeg4v2_encode_motion(&mut s, 1);
        // ff_mvtab[1] = {1,2}: put_bits(3, (1<<1)|0 = 2) = 010
        assert_eq!(bytes(&mut s.pb), vec![0x40]);

        let mut s = MPVEncContext::default();
        s.f_code = 1;
        s.pb = Pb::with_size(256);
        msmpeg4v2_encode_motion(&mut s, -1);
        // ff_mvtab[1] = {1,2}: put_bits(3, (1<<1)|1 = 3) = 011
        assert_eq!(bytes(&mut s.pb), vec![0x60]);

        // f_code 2: val 1 -> bit_size 1, range 2, val-- = 0,
        // code = 1, bits = 0 -> ff_mvtab[1]={1,2} -> put_bits(3,2) then
        // put_bits(1, 0) = 0100
        let mut s = MPVEncContext::default();
        s.f_code = 2;
        s.pb = Pb::with_size(256);
        msmpeg4v2_encode_motion(&mut s, 1);
        assert_eq!(bytes(&mut s.pb), vec![0x40]);
    }

    #[test]
    fn encode_motion_known() {
        let enc = enc_static();
        // mv_vector_tables[0][(0+32)<<6 | (0+32)] = [32<<6|32]
        let code = enc.mv_vector_tables[0][(32 << 6) | 32];
        let mut pb = Pb::with_size(256);
        encode_motion(&mut pb, 0, 0, 0);
        let mut want = Pb::with_size(256);
        want.put_bits((code & 0xff) as i32, (code >> 8) as u64);
        assert_eq!(bytes(&mut pb), bytes(&mut want));

        // Modulo encoding: mx = 64 -> 0, my = -64 -> 0.
        let mut pb = Pb::with_size(256);
        encode_motion(&mut pb, 0, 64, -64);
        let mut want = Pb::with_size(256);
        want.put_bits((code & 0xff) as i32, (code >> 8) as u64);
        assert_eq!(bytes(&mut pb), bytes(&mut want));
    }

    #[test]
    fn encode_dc_known() {
        // MSMPEG4v2 luma DC: level 0 -> v2_dc_lum[256] = {code, len}.
        let mut ms = MSMPEG4EncContext::new();
        ms.m.s.c.msmpeg4_version = MSMP4_V2;
        ms.m.s.c.y_dc_scale = 8;
        ms.m.s.c.c_dc_scale = 8;
        ms.m.s.c.block_index = [8, 0, 0, 0, 0, 0];
        ms.m.s.c.block_wrap = [4, 0, 0, 0, 0, 0];
        ms.m.s.c.dc_val_base = crate::mpegvideo_enc::OffTable::new(64, 0);
        ms.m.s.c.first_slice_line = 0;
        ms.m.s.pb = Pb::with_size(256);
        let mut dir = 0;
        msmpeg4_encode_dc(&mut ms, 0, 0, &mut dir);
        let e = dc_tables().v2_dc_lum[256];
        let mut want = Pb::with_size(256);
        want.put_bits(e[1] as i32, e[0] as u64);
        assert_eq!(bytes(&mut ms.m.s.pb), bytes(&mut want));
    }

    #[test]
    fn pred_dc_known() {
        // scale 8 divides the DC values: A=80->10, B=160->20, C=240->30.
        // |A-B| = 10 <= |B-C| = 10 -> top (c), dir 1.
        let mut s = MpegEncContext::default();
        s.block_index = [8, 0, 0, 0, 0, 0];
        s.block_wrap = [4, 0, 0, 0, 0, 0];
        s.dc_val_base = crate::mpegvideo_enc::OffTable::new(64, 0);
        s.y_dc_scale = 8;
        s.c_dc_scale = 8;
        s.first_slice_line = 0;
        s.msmpeg4_version = MSMP4_V2;
        *s.dc_val_base.get_mut(7) = 80; // a = dc[8-1]
        *s.dc_val_base.get_mut(3) = 160; // b = dc[8-1-4]
        *s.dc_val_base.get_mut(4) = 240; // c = dc[8-4]
        let mut dir = 99;
        let (pred, idx) = ff_msmpeg4_pred_dc(&s, 0, &mut dir);
        assert_eq!(pred, 30);
        assert_eq!(dir, 1);
        assert_eq!(idx, 8);
    }

    #[test]
    fn coded_block_pred_known() {
        let mut s = MpegEncContext::default();
        s.block_index = [8, 0, 0, 0, 0, 0];
        s.b8_stride = 4;
        s.coded_block = vec![0u8; 64];
        s.coded_block[7] = 1; // a
        s.coded_block[3] = 0; // b
        s.coded_block[4] = 0; // c
        let mut idx = 0usize;
        // b == c -> pred = a.
        let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
        assert_eq!(pred, 1);
        assert_eq!(idx, 8);
        s.coded_block[3] = 1; // b != c -> pred = c = 0
        let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
        assert_eq!(pred, 0);
        s.coded_block[4] = 1; // b == c -> pred = a = 1
        let pred = ff_msmpeg4_coded_block_pred(&s, 0, &mut idx);
        assert_eq!(pred, 1);
    }

    #[test]
    fn ext_header_known() {
        let mut s = MPVEncContext::default();
        s.c.avctx.framerate = AVRational::new(25, 1);
        s.c.avctx.time_base = AVRational::new(1, 25);
        s.c.avctx.bit_rate = 200_000;
        s.c.msmpeg4_version = MSMP4_V3;
        s.flipflop_rounding = 1;
        s.pb = Pb::with_size(256);
        ff_msmpeg4_encode_ext_header(&mut s);
        // 5 bits fps=25, 11 bits 200000/1024=195, 1 bit flipflop=1
        let mut want = Pb::with_size(256);
        want.put_bits(5, 25);
        want.put_bits(11, 195);
        want.put_bits(1, 1);
        assert_eq!(bytes(&mut s.pb), bytes(&mut want));
    }

    #[test]
    fn ext_header_framerate_zero_uses_time_base() {
        let mut s = MPVEncContext::default();
        s.c.avctx.framerate = AVRational::new(0, 0);
        s.c.avctx.time_base = AVRational::new(1, 30000);
        s.c.avctx.bit_rate = 0;
        s.c.msmpeg4_version = MSMP4_V2;
        s.flipflop_rounding = 0;
        s.pb = Pb::with_size(256);
        ff_msmpeg4_encode_ext_header(&mut s);
        // fps = 30000/1 = 30000 -> clamped to 31; bitrate 0.
        let mut want = Pb::with_size(256);
        want.put_bits(5, 31);
        want.put_bits(11, 0);
        assert_eq!(bytes(&mut s.pb), bytes(&mut want));
    }

    #[test]
    fn picture_header_i_frame_v2() {
        let mut m = MPVMainEncContext::default();
        m.s.c.msmpeg4_version = MSMP4_V2;
        m.s.c.pict_type = AV_PICTURE_TYPE_I;
        m.s.c.qscale = 2;
        m.s.c.mb_height = 3;
        m.s.c.width = 64;
        m.s.c.height = 48;
        m.last_non_b_pict_type = AV_PICTURE_TYPE_I;
        m.bit_rate = 200_000;
        m.s.pb = Pb::with_size(256);
        set_state(&mut new_state());
        let ret = msmpeg4_encode_picture_header(&mut m);
        assert_eq!(ret, 0);
        // 2 bits pict_type-1 = 0, 5 bits qscale = 2, 5 bits 0x17.
        let mut want = Pb::with_size(256);
        want.put_bits(2, 0);
        want.put_bits(5, 2);
        want.put_bits(5, 0x17);
        assert_eq!(bytes(&mut m.s.pb), bytes(&mut want));
        let st = get_state();
        assert_eq!(st.rl_table_index, 2);
        assert_eq!(st.rl_chroma_table_index, 2);
        assert_eq!(st.dc_table_index, 1);
        assert_eq!(st.mv_table_index, 1);
        assert_eq!(st.use_skip_mb_code, 1);
        assert_eq!(st.per_mb_rl_table, 0);
        assert_eq!(st.esc3_run_length, 0);
        assert_eq!(m.s.esc3_level_length, 0);
    }

    #[test]
    fn picture_header_p_frame_v3() {
        let mut m = MPVMainEncContext::default();
        m.s.c.msmpeg4_version = MSMP4_V3;
        m.s.c.pict_type = AV_PICTURE_TYPE_P;
        m.s.c.qscale = 2;
        m.s.c.mb_height = 3;
        m.last_non_b_pict_type = AV_PICTURE_TYPE_I;
        m.bit_rate = 200_000;
        m.s.pb = Pb::with_size(256);
        set_state(&mut new_state());
        let ret = msmpeg4_encode_picture_header(&mut m);
        assert_eq!(ret, 0);
        // 2 bits pict_type-1 = 1, 5 bits qscale = 2, 1 bit skip = 1,
        // code012(rl_table_index) (v3: find_best_tables on empty stats ->
        // best = 0, but last_non_b != pict_type -> forced to 2),
        // 1 bit dc = 1, 1 bit mv = 1.
        let mut want = Pb::with_size(256);
        want.put_bits(2, 1);
        want.put_bits(5, 2);
        want.put_bits(1, 1);
        ff_msmpeg4_code012(&mut want, 2);
        want.put_bits(1, 1);
        want.put_bits(1, 1);
        assert_eq!(bytes(&mut m.s.pb), bytes(&mut want));
        let st = get_state();
        assert_eq!(st.rl_table_index, 2);
        assert_eq!(st.rl_chroma_table_index, 2);
    }

    #[test]
    fn picture_header_wmv1_i_frame() {
        let mut m = MPVMainEncContext::default();
        m.s.c.msmpeg4_version = MSMP4_WMV1;
        m.s.c.pict_type = AV_PICTURE_TYPE_I;
        m.s.c.qscale = 2;
        m.s.c.mb_height = 3;
        m.s.c.width = 64;
        m.s.c.height = 48;
        m.s.c.avctx.framerate = AVRational::new(25, 1);
        m.s.c.avctx.time_base = AVRational::new(1, 25);
        m.s.c.avctx.bit_rate = 200_000;
        m.s.flipflop_rounding = 1;
        // Different from the I picture type -> the table indices are forced
        // to rl_table_index = 2, rl_chroma_table_index = 1.
        m.last_non_b_pict_type = AV_PICTURE_TYPE_P;
        m.bit_rate = 200_000;
        m.s.pb = Pb::with_size(256);
        set_state(&mut new_state());
        let ret = msmpeg4_encode_picture_header(&mut m);
        assert_eq!(ret, 0);
        // 2 bits 0, 5 bits 2, 5 bits 0x17, ext header (5+11+1 bits),
        // bit_rate 200000 > MBAC_BITRATE -> 1 bit per_mb_rl_table = 0,
        // code012(1) code012(2) (forced 2/1), 1 bit dc.
        let mut want = Pb::with_size(256);
        want.put_bits(2, 0);
        want.put_bits(5, 2);
        want.put_bits(5, 0x17);
        want.put_bits(5, 25);
        want.put_bits(11, 195);
        want.put_bits(1, 1); // flipflop_rounding
        want.put_bits(1, 0); // per_mb_rl_table
        ff_msmpeg4_code012(&mut want, 1);
        ff_msmpeg4_code012(&mut want, 2);
        want.put_bits(1, 1);
        assert_eq!(bytes(&mut m.s.pb), bytes(&mut want));
        let st = get_state();
        assert_eq!(st.rl_table_index, 2);
        assert_eq!(st.rl_chroma_table_index, 1);
    }

    #[test]
    fn handle_slices_known() {
        let mut s = MPVEncContext::default();
        s.c.mb_x = 0;
        s.c.mb_y = 0;
        s.slice_height = 2;
        s.c.msmpeg4_version = MSMP4_V2;
        s.c.first_slice_line = 0;
        ff_msmpeg4_handle_slices(&mut s);
        assert_eq!(s.c.first_slice_line, 1);
        s.c.mb_y = 1;
        ff_msmpeg4_handle_slices(&mut s);
        assert_eq!(s.c.first_slice_line, 0);
        s.c.mb_x = 1;
        s.c.mb_y = 0;
        s.c.first_slice_line = 0;
        ff_msmpeg4_handle_slices(&mut s);
        assert_eq!(s.c.first_slice_line, 0);
    }

    #[test]
    fn common_init_v3_tables() {
        let mut s = MpegEncContext::default();
        s.msmpeg4_version = MSMP4_V3;
        s.workaround_bugs = 0;
        let mut h = [0u8; 64];
        let mut v = [0u8; 64];
        ff_msmpeg4_common_init(&mut s, &mut h, &mut v);
        assert_eq!(s.y_dc_scale_table, &mst::MPEG4_Y_DC_SCALE);
        assert_eq!(s.c_dc_scale_table, &mst::MPEG4_C_DC_SCALE);
    }

    #[test]
    fn common_init_wmv1_tables() {
        let mut s = MpegEncContext::default();
        s.msmpeg4_version = MSMP4_WMV1;
        let mut h = [0u8; 64];
        let mut v = [0u8; 64];
        ff_msmpeg4_common_init(&mut s, &mut h, &mut v);
        assert_eq!(s.y_dc_scale_table, &mst::WMV1_Y_DC_SCALE);
        assert_eq!(s.c_dc_scale_table, &mst::WMV1_C_DC_SCALE);
        assert_eq!(s.intra_scantable.scantable, &mst::WMV1_SCANTABLE[1]);
        assert_eq!(s.inter_scantable.scantable, &mst::WMV1_SCANTABLE[0]);
        assert_eq!(h, mst::WMV1_SCANTABLE[2]);
        assert_eq!(v, mst::WMV1_SCANTABLE[3]);
    }

    #[test]
    fn rl_init_known() {
        let rls = rl_tables();
        // Table 0: n = 132, last = 85.  The first run/level pair is
        // (run=0, level=1) at index 0, so index_run[0][0] = 0 and
        // max_level[0][0] = 16 (the largest level with run 0).
        let rl = &rls[0];
        assert_eq!(rl.n, 132);
        assert_eq!(rl.last, 85);
        assert_eq!(rl.index_run[0][0], 0);
        assert_eq!(rl.max_level[0][0], 16);
        // Table 5 (inter): n = 102, last = 58.
        assert_eq!(rls[5].n, 102);
        assert_eq!(rls[5].last, 58);
    }

    #[test]
    fn dc_tables_known() {
        let t = dc_tables();
        // level 0 -> size 0, MPEG4_DCTAB_LUM[0] = {3,3}: code 3 ^ 0b111 = 4,
        // len 3 (the M$ inversion).
        assert_eq!(t.v2_dc_lum[256], [4, 3]);
        // level 1 -> size 1, MPEG4_DCTAB_LUM[1] = {3,2}: code 3 ^ 0b11 = 0,
        // then (0<<1)|1 = 1, len 2+1 = 3.
        assert_eq!(t.v2_dc_lum[257], [1, 3]);
        // level -1 -> l = 1 ^ 1 = 0, code 0, then (0<<1)|0 = 0, len 3.
        assert_eq!(t.v2_dc_lum[255], [0, 3]);
        // chroma level 0 -> MPEG4_DCTAB_CHROM[0] = {3,2}: code 3 ^ 0b11 = 0,
        // len 2.
        assert_eq!(t.v2_dc_chroma[256], [0, 2]);
    }

    #[test]
    fn find_best_tables_known() {
        let mut ms = MSMPEG4EncContext::new();
        ms.m.s.c.pict_type = AV_PICTURE_TYPE_I;
        ms.m.last_non_b_pict_type = AV_PICTURE_TYPE_I;
        ms.state.ac_stats = vec![0; AC_STATS_LEN];
        // One intra-luma (last=1, run=0, level=1) coefficient.
        ms.state.ac_stats[ac_stats_idx(1, 0, 1, 0, 1)] = 1;
        find_best_tables(&mut ms);
        // Table 0 is the intra-luma low-motion table; with a single
        // coefficient the sizes are equal, so the first table wins.
        assert_eq!(ms.state.rl_table_index, 0);
        assert_eq!(ms.state.rl_chroma_table_index, 0);
        // ac_stats is zeroed.
        assert!(ms.state.ac_stats.iter().all(|&v| v == 0));
    }

    #[test]
    fn encoder_rejects_bad_params() {
        let mut enc = MsMpeg4Encoder::new(AV_CODEC_ID_MSMPEG4V2);
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MSMPEG4V2);
        par.format = AV_PIX_FMT_YUV420P;
        par.width = 64;
        par.height = 48;
        // Not opened yet.
        let f = AVFrame::new();
        assert!(enc.send_frame(Some(&f)).is_err());
        // Wrong pixel format.
        par.format = 1; // AV_PIX_FMT_YUV422P
        assert!(enc.open(&par).is_err());
        // Zero dimensions.
        par.format = AV_PIX_FMT_YUV420P;
        par.width = 0;
        assert!(enc.open(&par).is_err());
    }
}
