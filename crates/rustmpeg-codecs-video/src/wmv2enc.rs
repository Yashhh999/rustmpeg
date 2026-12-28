//! WMV2 (Windows Media Video 8) encoder — literal port of
//! `libavcodec/wmv2enc.c` (FFmpeg release/9.1).
//!
//! # Provenance
//!
//! The primary source is `libavcodec/wmv2enc.c` (release/9.1,
//! `08fe2071998dc8ea181888b49a03b40ae0c003f6`).  In release/9.1 the file
//! still lives under `libavcodec/` (the `libavvideo/` rename is not part of
//! that branch); the task's `libavvideo/wmv2enc.c` path resolves to this
//! file.  Every function defined in it is ported:
//!
//! * [`encode_ext_header`] — the 4-byte WMV2 extradata writer
//!   (`WMV2_EXTRADATA_SIZE`).
//! * [`wmv2_encode_picture_header`] — the picture-header writer.
//! * [`wmv2_encode_mb`] — the macroblock writer.
//! * [`wmv2_encode_init`] — the codec init (callback install +
//!   `ff_mpv_encode_init` + extradata).
//! * [`WMV2_ENCODER_NAME`] & friends — the `const FFCodec ff_wmv2_encoder`
//!   descriptor, ported as data (the live codec registry lives in
//!   [`crate::allcodecs`]).
//! * [`Wmv2Encoder`] — the [`Encoder`] trait surface driving the generic
//!   core, exactly like upstream's `.init` / `FF_CODEC_ENCODE_CB` / `.close`.
//!
//! The following upstream helpers that `wmv2enc.c` calls are ported inline
//! here (see #Mapping for why):
//!
//! * `wmv2_get_cbp_table_index` — `libavcodec/wmv2.h` (static inline),
//!   [`wmv2_get_cbp_table_index`].
//! * `ff_msmpeg4_code012`, `ff_msmpeg4_handle_slices`,
//!   `ff_msmpeg4_coded_block_pred`, `ff_msmpeg4_pred_dc`,
//!   `ff_msmpeg4_encode_init`, `init_mv_table` — the *public* ports in
//!   [`crate::msmpeg4enc`] (called directly).
//! * `ff_h263_pred_motion` — the public port in [`crate::mpegvideo_enc`].
//! * `ff_msmpeg4_encode_motion`, `ff_msmpeg4_encode_block`,
//!   `msmpeg4_encode_dc`, `encode_esc3`, `get_bits_diff`, `ac_stats_idx`,
//!   `rl_tables`, `dc_tables`, the motion-vector tables — re-homed inline
//!   (see #Mapping / #Documented limits).
//!
//! The static tables come from [`crate::msmpeg4::tables`] (the
//! `msmpeg4data.c` / `msmpeg4_vc1_data.c` / `h263data.c` / `mpeg4data.h`
//! copies), [`crate::msmpeg4data`] (`ff_wmv2_inter_table`,
//! `ff_rl_table`) and [`crate::h263_tables`].
//!
//! # Mapping onto the local model
//!
//! * The generic DCT/H.263 encoder core (`libavcodec/mpegvideo_enc.c`) is
//!   ported in [`crate::mpegvideo_enc`]; this module is the codec-specific
//!   layer on top of it, exactly like upstream.  `Wmv2Encoder` drives
//!   [`crate::mpegvideo_enc::ff_mpv_encode_init`] /
//!   [`crate::mpegvideo_enc::ff_mpv_encode_picture`] /
//!   [`crate::mpegvideo_enc::ff_mpv_encode_end`] and installs the
//!   `encode_picture_header` / `encode_mb` callbacks.
//! * **`mpv_to_wmv2()` struct-layout cast.**  Upstream casts
//!   `MPVEncContext*` / `MPVMainEncContext*` back to `WMV2EncContext*`
//!   (whose first member is `MSMPEG4EncContext msmpeg4`, whose first member
//!   is `MPVMainEncContext m`, whose first member is `MPVEncContext s`).
//!   Safe Rust cannot express that cast, so the WMV2-specific state
//!   (`j_type_bit`, `j_type`, `abt_flag`, `abt_type`, `per_mb_abt`,
//!   `mspel_bit`, `cbp_table_index`, `top_left_mv_flag`, `per_mb_rl_bit`)
//!   and the MSMPEG4-specific state (a [`crate::msmpeg4enc::MsState`]) live
//!   in a `thread_local!` `RefCell<Wmv2State>` while the generic core runs.
//!   The encoder is single-threaded (the `Encoder` trait is not `Send`), so
//!   the thread-local is per-thread state, not a global.  `Wmv2Encoder`
//!   moves its state into the thread-local around each
//!   `ff_mpv_encode_picture` call and moves it back afterwards (no clone),
//!   mirroring `MsMpeg4Encoder`.  The public functions that take
//!   `&mut WMV2EncContext` operate on the struct directly.
//! * **Re-homed MSMPEG4 primitives.**  `wmv2_encode_picture_header` writes
//!   `ms->dc_table_index = 1` / `ms->mv_table_index = 1` /
//!   `ms->per_mb_rl_table = 0` and `wmv2_encode_mb` calls
//!   `ff_msmpeg4_encode_motion` / `ff_msmpeg4_encode_block`, which read the
//!   MSMPEG4 state.  The crate's [`crate::msmpeg4enc`] keeps its
//!   `MS_STATE` thread-local *private* (no public accessor), and its
//!   `ff_msmpeg4_encode_block` / `ff_msmpeg4_encode_motion` take either
//!   `&mut MPVEncContext` (reading the private state) or
//!   `&mut MSMPEG4EncContext` (which cannot alias the caller's
//!   `MPVEncContext` in safe Rust).  The small set of `msmpeg4enc.c`
//!   primitives that `wmv2enc.c` calls and that need the state is therefore
//!   ported inline here, operating on the *public* [`MsState`] type, so the
//!   WMV2 encoder is fully self-contained and bit-exact.  This is the same
//!   approach `crate::rv20enc` uses for the private `ff_h263_encode_mba`.
//!   The RL tables are rebuilt from the public
//!   [`crate::msmpeg4data::ff_rl_table`] + `ff_rl_init`; the DC tables from
//!   `crate::msmpeg4::tables::MPEG4_DCTAB_LUM/CHROM`; the motion-vector
//!   tables from the public `init_mv_table` +
//!   `crate::msmpeg4::tables::MSMP4_MV_TABLE1/LENS`.
//! * `encode_ext_header` writes `s->c.avctx->extradata` upstream.  The local
//!   [`crate::mpegvideo_enc::Avctx`] has no `extradata` field, so the bytes
//!   are stored in [`WMV2EncContext::extradata`] (a Rust-only mirror of
//!   `avctx->extradata`; see #Documented limits).
//! * C pixel pointers are byte offsets into the owning `AVFrame` buffer
//!   (the `mpegvideo_enc` model); `ff_msmpeg4_coded_block_pred`'s
//!   `*coded_block = val` writes through the index it returns into
//!   `s->coded_block` (corner writes land in the zero padding and are never
//!   read back by a real block).
//!
//! # Documented limits
//!
//! * **`ff_msmpeg4_encode_init` call site.**  Upstream `ff_mpv_encode_init`
//!   calls the real `ff_msmpeg4_encode_init` (which runs
//!   `ff_msmpeg4_common_init` and sets `min_qcoeff`/`max_qcoeff`).  The
//!   local `mpegvideo_enc.rs` owns a no-op `ff_msmpeg4_encode_init` stub
//!   (this task may not edit it).  `wmv2_encode_init` therefore calls the
//!   real [`crate::msmpeg4enc::ff_msmpeg4_encode_init`] right after
//!   `ff_mpv_encode_init` — the same effective order (the MSMPEG4 tables
//!   are only read at encode time, and `ff_mpv_idct_init` has already set
//!   `idct_permutation` before this point, exactly as upstream).
//! * **`avctx->extradata` is not modeled.**  The local `Avctx` has no
//!   `extradata` / `extradata_size` fields.  The 4 header bytes live in
//!   [`WMV2EncContext::extradata`] (and [`Wmv2Encoder::extradata`]); a
//!   container muxer must read them from there.  Upstream also allocates
//!   `WMV2_EXTRADATA_SIZE + AV_INPUT_BUFFER_PADDING_SIZE` (64) zeroed
//!   bytes so bitstream readers can overread; only the first 4 bytes are
//!   meaningful and those are what is stored here.
//! * **No SIMD DSP overrides** (they belong to `rustmpeg-simd`); the C
//!   reference DSP paths from `rustmpeg_codec_core` are used, which are
//!   bit-exact with the asm kernels for all valid inputs.
//! * **`ff_wmv2_encoder.p.priv_class`** (`&ff_mpv_enc_class`) is not
//!   modeled (the local `AVCodec` has no `priv_class`); the mpegvideo-private
//!   options are mirrored by [`crate::mpegvideo_enc::Avctx`] and the
//!   `Wmv2Encoder` builder fields.
//! * **`ff_wmv2_encoder.priv_data_size`** is the *local* mirror's
//!   `size_of::<WMV2EncContext>()`, not the C ABI `sizeof` (the Rust struct
//!   layout differs; the value is only used for allocation upstream).
//!
//! # Traps
//!
//! * **WMV2 never calls `find_best_tables`.**  Unlike
//!   `msmpeg4_encode_picture_header`, `wmv2_encode_picture_header` does not
//!   call `find_best_tables`, so `rl_table_index` / `rl_chroma_table_index`
//!   stay at their zero-initialised value **0** for the whole stream (the
//!   picture header writes `code012(0)` for both).  The AC-statistics
//!   accumulator is still updated by `ff_msmpeg4_encode_block` but is never
//!   read.  Seeding the state from `msmpeg4_encode_picture_header` would be
//!   wrong (it forces table 2 / chroma 1 on the first I-frame).
//! * `wmv2_get_cbp_table_index` indexes `map[(qscale > 10) + (qscale > 20)]
//!   [cbp_index]` — a 3x3 table; `cbp_index` is always 0 here (the only
//!   caller passes 0), giving column 0 = `{0, 1, 2}`.
//! * `encode_ext_header` uses `time_base.den / time_base.num` (integer
//!   division, 29.97 -> 29) — *not* `framerate` (unlike
//!   `ff_msmpeg4_encode_ext_header`, which prefers `framerate` when both
//!   are positive).  The bitrate field is `min(bit_rate / 1024, 2047)`.
//!   The feature bits are assigned as side effects:
//!   `mspel_bit = abt_flag = j_type_bit = per_mb_rl_bit = 1`,
//!   `top_left_mv_flag = 0`, `code = 1` (so `slice_height = mb_height`).
//!   `loop_filter` is the only input-dependent bit.
//! * The picture header writes `pict_type - 1` in **1** bit (not 2 like
//!   MSMPEG4), then 7 zero bits for I-frames, then `qscale` in 5 bits.
//!   `av_assert0(s->flipflop_rounding)` and (I-frame)
//!   `av_assert0(s->c.no_rounding == 1)` hold because `ff_mpv_encode_init`'s
//!   `AV_CODEC_ID_WMV2` arm sets `flipflop_rounding = 1` and the I-frame
//!   path sets `no_rounding = 1`.
//! * `wmv2_encode_mb`'s intra `coded_cbp` loop runs over **all 6** blocks
//!   with `coded_cbp |= val << (5 - i)` *outside* the `i < 4` prediction
//!   branch (chroma bits are not predicted), unlike
//!   `msmpeg4_encode_mb` which seeds `coded_cbp = cbp & 0x3` and only loops
//!   over the 4 luma blocks.  There is no skip-MB code and no `i_count++`.
//! * `ff_msmpeg4_encode_block`'s WMV1-only second-escape re-check is
//!   `msmpeg4_version == MSMP4_WMV1` (4), *not* `>=` — it is skipped for
//!   WMV2 (5).  The `run_diff`, the third-escape `esc3_level_length` /
//!   `esc3_run_length` path and the `block_last_index` re-scan are all
//!   `>= MSMP4_WMV1` and therefore active for WMV2.
//! * **`put_bits` vs `put_bits_no_assert`.**  Upstream `put_bits()` is
//!   `av_assert2(n <= 31 && value < (1U << n))` + `put_bits_no_assert()`;
//!   `av_assert2` is compiled out (`ASSERT_LEVEL=0`), so the C oracle
//!   silently accepts out-of-range values.  The local `Pb::put_bits`
//!   models the assertion as a `debug_assert!`, which would fire in test
//!   builds.  Every `put_bits` call in the ported functions therefore
//!   uses [`Pb::put_bits_no_assert`] — the literal C behaviour.  This is
//!   not theoretical: `encode_ext_header` writes `time_base.den /
//!   time_base.num` in 5 bits (fps >= 32 overflows), and the DC escape /
//!   third escape write 8 bits of a level that can exceed 255.  With
//!   out-of-range values the high bits of `value` leak into the
//!   already-pending bits (or are shifted out at flush), so the exact
//!   `BUF_BITS` width matters — see the fixture provenance below.
//! * **Fixture provenance / `BUF_BITS` trap.**  The gcc oracle fixtures
//!   (`tests/oracle_video_wmv2enc/*.hex`) are generated from a
//!   `--disable-asm` release/9.1 build whose `libavcodec/put_bits.h` is
//!   patched to force the 64-bit `BitBuf` (`#if ARCH_X86_64` → `#if 1`).
//!   A stock `--disable-asm` build forces `arch=c` → `ARCH_X86_64=0` →
//!   `BUF_BITS=32`, which changes the out-of-range `put_bits` result; a
//!   stock asm-enabled x86-64 build uses the `ff_msmpeg4_pred_dc` inline
//!   asm FASTDIV path, which floors negative quotients where the C
//!   reference truncates toward zero.  The Rust model is `BUF_BITS=64`
//!   (`Pb`) + the C reference DSP / `ff_msmpeg4_pred_dc` path, so the
//!   patched `--disable-asm` build is the matching oracle.  See
//!   `tests/oracle_video_wmv2enc/harness/README.md`.
//! * `ff_msmpeg4_encode_motion`'s modulo-64 wrap (`mx <= -64` / `mx >= 64`)
//!   uses `<=` / `>=` (not `<` / `>`), then adds 32 and indexes
//!   `mv_vector_tables[mv_table_index][(mx << 6) | my]`.
//! * `put_bits_assume_flushed` is a debug assertion in C; the local `Pb`
//!   models it as [`Pb::assume_flushed`].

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

use crate::mpegvideo_enc::{
    ff_h263_pred_motion, ff_mpv_encode_init, ff_mpv_encode_picture, Avctx, MPVEncContext,
    MPVMainEncContext, Pb,
};
use crate::msmpeg4::tables as mst;
use crate::msmpeg4enc::{
    ff_msmpeg4_coded_block_pred, ff_msmpeg4_code012, ff_msmpeg4_encode_init,
    ff_msmpeg4_handle_slices, ff_msmpeg4_pred_dc, init_mv_table, MsState, MSMPEG4EncContext,
};
use rustmpeg_codec_core::codec_id::{
    AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2,
};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::decode::{AV_CODEC_CAP_DR1, AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE};
use rustmpeg_codec_core::rl::{ff_rl_init, RLTable, MAX_LEVEL, MAX_RUN};
use rustmpeg_codec_core::traits::{Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVRational, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

// ---------------------------------------------------------------------------
// Constants (wmv2.h / msmpeg4.h / mpegvideo.h / mpegvideoenc.h / avcodec.h)
// ---------------------------------------------------------------------------

/// `WMV2_EXTRADATA_SIZE` (wmv2enc.c).
const WMV2_EXTRADATA_SIZE: usize = 4;

/// `SKIP_TYPE_NONE` (wmv2.h).
const SKIP_TYPE_NONE: i32 = 0;

// AVPictureType (avcodec.h): NONE=0, I=1, P=2, B=3.
const AV_PICTURE_TYPE_I: i32 = 1;
const AV_PICTURE_TYPE_P: i32 = 2;

// MSMPEG4 version (msmpeg4.h): UNUSED=0, V1=1, V2=2, V3=3, WMV1=4, WMV2=5,
// VC1=6.  Only V2 and WMV1 are reachable from the WMV2 encoder
// (`ff_mpv_encode_init` sets `msmpeg4_version = MSMP4_WMV2 = 5`).
const MSMP4_V2: i32 = 2;
const MSMP4_WMV1: i32 = 4;
const MSMP4_WMV2: i32 = 5;

/// `AV_CODEC_FLAG_QSCALE`.
const AV_CODEC_FLAG_QSCALE: i32 = 1 << 1;
/// `FF_QP2LAMBDA` (mpegvideoenc.h).
const FF_QP2LAMBDA: i32 = 118;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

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

/// `get_bits_diff` (inline in mpegvideoenc.h).
#[inline]
fn get_bits_diff(s: &mut MPVEncContext) -> i32 {
    let bits = s.pb.put_bits_count();
    let last = s.last_bits;
    s.last_bits = bits;
    bits - last
}

// ---------------------------------------------------------------------------
// Static tables: RL tables, DC tables, motion-vector tables
// ---------------------------------------------------------------------------

/// `ff_rl_table[NB_RL_TABLES]` after `ff_rl_init` (msmpeg4.c
/// `msmpeg4_common_init_static`).  Rebuilt from the public
/// `crate::msmpeg4data::ff_rl_table` (the C static-initializer state).
fn rl_tables() -> &'static [RLTable<'static>; 6] {
    static RL: OnceLock<[RLTable<'static>; 6]> = OnceLock::new();
    RL.get_or_init(|| {
        let mut t: [RLTable<'static>; 6] = std::array::from_fn(|i| {
            let src = &crate::msmpeg4data::ff_rl_table[i];
            RLTable::new(
                src.n,
                src.last,
                src.table_vlc,
                src.table_run,
                src.table_level,
            )
        });
        for rl in &mut t {
            ff_rl_init(rl);
        }
        t
    })
}

/// `ff_v2_dc_lum_table` / `ff_v2_dc_chroma_table` (msmpeg4.c
/// `init_h263_dc_for_msmpeg4`), built once from `MPEG4_DCTAB_LUM/CHROM`.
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

/// `mv_vector_tables[2][4096]` (msmpeg4enc.c `msmpeg4_encode_init_static`).
struct MvTables {
    table: [[u32; 4096]; 2],
}

fn mv_tables() -> &'static MvTables {
    static MV: OnceLock<MvTables> = OnceLock::new();
    MV.get_or_init(|| {
        let mut t = MvTables {
            table: [[0u32; 4096]; 2],
        };
        init_mv_table(
            &mst::MSMP4_MV_TABLE0,
            &mst::MSMP4_MV_TABLE0_LENS,
            &mut t.table[0],
            0x0000,
            8 + 12,
        );
        init_mv_table(
            &mst::MSMP4_MV_TABLE1,
            &mst::MSMP4_MV_TABLE1_LENS,
            &mut t.table[1],
            0x000b,
            4 + 12,
        );
        t
    })
}

// ---------------------------------------------------------------------------
// Re-homed msmpeg4enc.c primitives (see module docs #Mapping)
// ---------------------------------------------------------------------------

/// `ff_msmpeg4_encode_motion`'s bit writer (the table index is passed
/// explicitly because the public entry point owns the state).
fn encode_motion(pb: &mut Pb, mv_table_index: i32, mut mx: i32, mut my: i32) {
    let mv_vector_table = &mv_tables().table[mv_table_index as usize];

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
    pb.put_bits_no_assert((code & 0xff) as i32, (code >> 8) as u64);
}

/// Third escape writer (shared by `encode_block`).
fn encode_esc3(
    s: &mut MPVEncContext,
    st: &mut MsState,
    last: i32,
    run: i32,
    sign: i32,
    slevel: i32,
    level: i32,
) {
    s.pb.put_bits_no_assert(1, 0);
    s.pb.put_bits_no_assert(1, last as u64);
    if s.c.msmpeg4_version >= MSMP4_WMV1 {
        if s.esc3_level_length == 0 {
            s.esc3_level_length = 8;
            st.esc3_run_length = 6;
            // ESCLVLSZ + ESCRUNSZ
            if s.c.qscale < 8 {
                s.pb.put_bits_no_assert(6, 3);
            } else {
                s.pb.put_bits_no_assert(8, 3);
            }
        }
        s.pb.put_bits_no_assert(st.esc3_run_length, run as u64);
        s.pb.put_bits_no_assert(1, sign as u64);
        s.pb.put_bits_no_assert(s.esc3_level_length, level as u64);
    } else {
        s.pb.put_bits_no_assert(6, run as u64);
        s.pb.put_sbits(8, slevel);
    }
}

/// `msmpeg4_encode_dc` (msmpeg4enc.c) with the state passed explicitly.
fn msmpeg4_encode_dc_state(
    s: &mut MPVEncContext,
    st: &mut MsState,
    level: i32,
    n: i32,
    dir_ptr: &mut i32,
) {
    const DC_MAX: i32 = 119;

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
        s.pb.put_bits_no_assert(e[1] as i32, e[0] as u64);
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
        s.pb.put_bits_no_assert(e[1] as i32, e[0] as u64);

        if code == DC_MAX {
            s.pb.put_bits_no_assert(8, level as u64);
        }

        if level != 0 {
            s.pb.put_bits_no_assert(1, sign as u64);
        }
    }
}

/// `ff_msmpeg4_encode_block` (msmpeg4enc.c) with the state passed
/// explicitly (the WMV2 macroblock writer already holds `&mut MsState`).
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
            s.pb.put_bits_no_assert(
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
                    s.pb.put_bits_no_assert(1, 0);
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
                                    s.pb.put_bits_no_assert(1, 1);
                                    s.pb.put_bits_no_assert(
                                        i32::from(rl.table_vlc[code2 as usize * 2 + 1]),
                                        rl.table_vlc[code2 as usize * 2] as u64,
                                    );
                                    s.pb.put_bits_no_assert(1, sign as u64);
                                }
                            }
                        }
                    }
                } else {
                    /* first escape */
                    s.pb.put_bits_no_assert(1, 1);
                    s.pb.put_bits_no_assert(
                        i32::from(rl.table_vlc[code as usize * 2 + 1]),
                        rl.table_vlc[code as usize * 2] as u64,
                    );
                    s.pb.put_bits_no_assert(1, sign as u64);
                }
            } else {
                s.pb.put_bits_no_assert(1, sign as u64);
            }
            last_non_zero = i;
        }
        i += 1;
    }
}

// ---------------------------------------------------------------------------
// WMV2EncContext / Wmv2State
// ---------------------------------------------------------------------------

/// The WMV2-specific encoder state (the fields after
/// `MSMPEG4EncContext msmpeg4` in upstream's `WMV2EncContext`) plus the
/// MSMPEG4-specific state.  Kept in a thread-local while the generic core
/// runs (see the module docs).
#[derive(Default, Clone)]
pub struct Wmv2State {
    pub j_type_bit: i32,
    pub j_type: i32,
    pub abt_flag: i32,
    pub abt_type: i32,
    pub per_mb_abt: i32,
    pub mspel_bit: i32,
    pub cbp_table_index: i32,
    pub top_left_mv_flag: i32,
    pub per_mb_rl_bit: i32,
    /// The MSMPEG4-specific state (`ms->` fields upstream).
    pub ms: MsState,
}

impl Wmv2State {
    /// A freshly zeroed state (the C static-initializer / `av_mallocz`
    /// state), with the `ac_stats` accumulator allocated.
    #[must_use]
    pub fn new() -> Self {
        let mut ms = MsState::default();
        ms.ac_stats = vec![0; AC_STATS_LEN];
        Self {
            j_type_bit: 0,
            j_type: 0,
            abt_flag: 0,
            abt_type: 0,
            per_mb_abt: 0,
            mspel_bit: 0,
            cbp_table_index: 0,
            top_left_mv_flag: 0,
            per_mb_rl_bit: 0,
            ms,
        }
    }
}

/// Test/oracle hook (not part of the upstream API): replace the thread-local
/// WMV2 state with `state`, returning the previous one.  The gcc-compiled C
/// oracle in `tests/oracle_video_wmv2enc.rs` uses this to replay the
/// hand-built-context fixtures for [`wmv2_encode_picture_header`] /
/// [`wmv2_encode_mb`], which read the state exactly the way the C code reads
/// the `WMV2EncContext` fields.  Mirrors `MsMpeg4Encoder`'s private
/// `with_state` move.
pub fn wmv2_state_replace(state: Wmv2State) -> Wmv2State {
    WMV2_STATE.with(|st| st.replace(state))
}

thread_local! {
    /// The WMV2 + MSMPEG4 state while the generic core runs (see the module
    /// docs).  The initial value already owns a zeroed `ac_stats` so the
    /// state can be moved in/out of the thread-local without ever losing
    /// the allocation.
    static WMV2_STATE: RefCell<Wmv2State> = RefCell::new(Wmv2State::new());
}

/// `WMV2EncContext` (wmv2enc.c): `MSMPEG4EncContext msmpeg4` followed by
/// the WMV2-specific fields.  `extradata` is a Rust-only mirror of
/// `avctx->extradata` (the local `Avctx` has no such field).
pub struct WMV2EncContext {
    pub msmpeg4: MSMPEG4EncContext,
    pub j_type_bit: i32,
    pub j_type: i32,
    pub abt_flag: i32,
    pub abt_type: i32,
    pub per_mb_abt: i32,
    pub mspel_bit: i32,
    pub cbp_table_index: i32,
    pub top_left_mv_flag: i32,
    pub per_mb_rl_bit: i32,
    /// `avctx->extradata` (the 4-byte WMV2 header; upstream also pads with
    /// `AV_INPUT_BUFFER_PADDING_SIZE` zero bytes for overreads).
    pub extradata: Vec<u8>,
}

impl WMV2EncContext {
    #[must_use]
    pub fn new() -> Self {
        Self {
            msmpeg4: MSMPEG4EncContext::new(),
            j_type_bit: 0,
            j_type: 0,
            abt_flag: 0,
            abt_type: 0,
            per_mb_abt: 0,
            mspel_bit: 0,
            cbp_table_index: 0,
            top_left_mv_flag: 0,
            per_mb_rl_bit: 0,
            extradata: Vec::new(),
        }
    }
}

impl Default for WMV2EncContext {
    fn default() -> Self {
        Self::new()
    }
}

/// `wmv2_get_cbp_table_index` (wmv2.h, static inline).
#[must_use]
pub fn wmv2_get_cbp_table_index(qscale: i32, cbp_index: i32) -> i32 {
    const MAP: [[i32; 3]; 3] = [[0, 2, 1], [1, 0, 2], [2, 1, 0]];
    MAP[usize::from(qscale > 10) + usize::from(qscale > 20)][cbp_index.clamp(0, 2) as usize]
}

// ---------------------------------------------------------------------------
// encode_ext_header (wmv2enc.c)
// ---------------------------------------------------------------------------

/// `encode_ext_header` (wmv2enc.c): write the 4-byte WMV2 extradata header
/// into [`WMV2EncContext::extradata`] and set `slice_height`.
///
/// The feature bits are assigned as side effects, exactly like the C
/// `put_bits(&pb, 1, w->mspel_bit = 1)` forms.
pub fn encode_ext_header(w: &mut WMV2EncContext) -> i32 {
    let WMV2EncContext {
        msmpeg4,
        mspel_bit,
        abt_flag,
        j_type_bit,
        top_left_mv_flag,
        per_mb_rl_bit,
        extradata,
        ..
    } = w;
    let s = &mut msmpeg4.m.s;

    let mut pb = Pb::with_size(WMV2_EXTRADATA_SIZE);

    // yes 29.97 -> 29
    pb.put_bits_no_assert(
        5,
        (s.c.avctx.time_base.den / s.c.avctx.time_base.num) as u64,
    );
    pb.put_bits_no_assert(
        11,
        (msmpeg4.m.bit_rate / 1024).min(2047) as u64,
    );

    *mspel_bit = 1;
    pb.put_bits_no_assert(1, *mspel_bit as u64);
    pb.put_bits_no_assert(1, s.loop_filter as u64);
    *abt_flag = 1;
    pb.put_bits_no_assert(1, *abt_flag as u64);
    *j_type_bit = 1;
    pb.put_bits_no_assert(1, *j_type_bit as u64);
    *top_left_mv_flag = 0;
    pb.put_bits_no_assert(1, *top_left_mv_flag as u64);
    *per_mb_rl_bit = 1;
    pb.put_bits_no_assert(1, *per_mb_rl_bit as u64);
    let code = 1;
    pb.put_bits_no_assert(3, code as u64);

    pb.flush_put_bits();

    *extradata = pb.output().to_vec();

    s.slice_height = s.c.mb_height / code;

    0
}

// ---------------------------------------------------------------------------
// wmv2_encode_picture_header (wmv2enc.c)
// ---------------------------------------------------------------------------

/// `wmv2_encode_picture_header` (wmv2enc.c).  The WMV2 + MSMPEG4 state is
/// taken from the thread-local (see the module docs).
pub fn wmv2_encode_picture_header(m: &mut MPVMainEncContext) -> i32 {
    WMV2_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        let s = &mut m.s;

        s.pb.assume_flushed();

        s.pb.put_bits_no_assert(1, (s.c.pict_type - 1) as u64);
        if s.c.pict_type == AV_PICTURE_TYPE_I {
            s.pb.put_bits_no_assert(7, 0);
        }
        s.pb.put_bits_no_assert(5, s.c.qscale as u64);

        st.ms.dc_table_index = 1;
        st.ms.mv_table_index = 1; /* only if P-frame */
        st.ms.per_mb_rl_table = 0;
        s.c.mspel = 0;
        st.per_mb_abt = 0;
        st.abt_type = 0;
        st.j_type = 0;

        debug_assert_eq!(s.flipflop_rounding, 1); // av_assert0

        if s.c.pict_type == AV_PICTURE_TYPE_I {
            debug_assert_eq!(s.c.no_rounding, 1); // av_assert0
            if st.j_type_bit != 0 {
                s.pb.put_bits_no_assert(1, st.j_type as u64);
            }

            if st.per_mb_rl_bit != 0 {
                s.pb.put_bits_no_assert(1, st.ms.per_mb_rl_table as u64);
            }

            if st.ms.per_mb_rl_table == 0 {
                ff_msmpeg4_code012(&mut s.pb, st.ms.rl_chroma_table_index);
                ff_msmpeg4_code012(&mut s.pb, st.ms.rl_table_index);
            }

            s.pb.put_bits_no_assert(1, st.ms.dc_table_index as u64);

            s.c.inter_intra_pred = 0;
        } else {
            s.pb.put_bits_no_assert(2, SKIP_TYPE_NONE as u64);

            ff_msmpeg4_code012(&mut s.pb, 0); // cbp_index = 0
            st.cbp_table_index = wmv2_get_cbp_table_index(s.c.qscale, 0);

            if st.mspel_bit != 0 {
                s.pb.put_bits_no_assert(1, s.c.mspel as u64);
            }

            if st.abt_flag != 0 {
                s.pb.put_bits_no_assert(1, (st.per_mb_abt ^ 1) as u64);
                if st.per_mb_abt == 0 {
                    ff_msmpeg4_code012(&mut s.pb, st.abt_type);
                }
            }

            if st.per_mb_rl_bit != 0 {
                s.pb.put_bits_no_assert(1, st.ms.per_mb_rl_table as u64);
            }

            if st.ms.per_mb_rl_table == 0 {
                ff_msmpeg4_code012(&mut s.pb, st.ms.rl_table_index);
                st.ms.rl_chroma_table_index = st.ms.rl_table_index;
            }
            s.pb.put_bits_no_assert(1, st.ms.dc_table_index as u64);
            s.pb.put_bits_no_assert(1, st.ms.mv_table_index as u64);

            s.c.inter_intra_pred = 0; // (s->c.width * s->c.height < 320 * 240 && m->bit_rate <= II_BITRATE);
        }
        s.esc3_level_length = 0;
        st.ms.esc3_run_length = 0;
    });
    0
}

// ---------------------------------------------------------------------------
// wmv2_encode_mb (wmv2enc.c)
// ---------------------------------------------------------------------------

/// `wmv2_encode_mb` (wmv2enc.c).  The WMV2 + MSMPEG4 state is taken from
/// the thread-local (see the module docs).
pub fn wmv2_encode_mb(
    s: &mut MPVEncContext,
    block: &mut [[i16; 64]; 12],
    motion_x: i32,
    motion_y: i32,
) {
    WMV2_STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        encode_mb(s, &mut st, block, motion_x, motion_y);
    });
}

fn encode_mb(
    s: &mut MPVEncContext,
    st: &mut Wmv2State,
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

        let t = crate::msmpeg4data::ff_wmv2_inter_table[st.cbp_table_index as usize]
            [(cbp + 64) as usize];
        s.pb.put_bits_no_assert(t[1] as i32, t[0] as u64);

        s.misc_bits += get_bits_diff(s);
        /* motion vector */
        pred_x = 0;
        pred_y = 0;
        ff_h263_pred_motion(&mut s.c, 0, 0, &mut pred_x, &mut pred_y);
        encode_motion(
            &mut s.pb,
            st.ms.mv_table_index,
            motion_x - pred_x,
            motion_y - pred_y,
        );
        s.mv_bits += get_bits_diff(s);
    } else {
        /* compute cbp */
        cbp = 0;
        coded_cbp = 0;
        for i in 0..6 {
            let mut val = i32::from(s.c.block_last_index[i] >= 1);

            cbp |= val << (5 - i);
            if i < 4 {
                /* predict value for close blocks only for luma */
                let mut cb_idx = 0usize;
                let pred = ff_msmpeg4_coded_block_pred(&s.c, i as i32, &mut cb_idx);
                // `*coded_block = val` in C writes through the pointer into
                // the padded b8 array; corner (out-of-range) writes land in
                // the zero padding and are never read back by a real block.
                if let Some(slot) = s.c.coded_block.get_mut(cb_idx) {
                    *slot = val as u8;
                }
                val ^= pred;
            }
            coded_cbp |= val << (5 - i);
        }

        if s.c.pict_type == AV_PICTURE_TYPE_I {
            let t = mst::MSMP4_MB_I_TABLE[coded_cbp as usize];
            s.pb.put_bits_no_assert(t[1] as i32, t[0] as u64);
        } else {
            let t = crate::msmpeg4data::ff_wmv2_inter_table[st.cbp_table_index as usize]
                [cbp as usize];
            s.pb.put_bits_no_assert(t[1] as i32, t[0] as u64);
        }
        s.pb.put_bits_no_assert(1, 0); /* no AC prediction yet */
        if s.c.inter_intra_pred != 0 {
            s.c.h263_aic_dir = 0;
            let t = mst::TABLE_INTER_INTRA[s.c.h263_aic_dir as usize];
            s.pb.put_bits_no_assert(t[1] as i32, t[0] as u64);
        }
        s.misc_bits += get_bits_diff(s);
    }

    for i in 0..6 {
        encode_block(s, &mut st.ms, &mut block[i], i as i32);
    }
    if s.c.mb_intra != 0 {
        s.i_tex_bits += get_bits_diff(s);
    } else {
        s.p_tex_bits += get_bits_diff(s);
    }
}

// ---------------------------------------------------------------------------
// wmv2_encode_init (wmv2enc.c)
// ---------------------------------------------------------------------------

/// `wmv2_encode_init` (wmv2enc.c).  Installs the callbacks, runs the
/// generic [`ff_mpv_encode_init`] + the real
/// [`ff_msmpeg4_encode_init`] and writes the extradata header.
pub fn wmv2_encode_init(avctx: &mut Avctx, w: &mut WMV2EncContext) -> i32 {
    w.msmpeg4.m.encode_picture_header = Some(wmv2_encode_picture_header);
    w.msmpeg4.m.s.encode_mb = Some(wmv2_encode_mb);

    let ret = ff_mpv_encode_init(avctx, &mut w.msmpeg4.m);
    if ret < 0 {
        return ret;
    }

    // ff_mpv_encode_init calls the local ff_msmpeg4_encode_init stub; run
    // the real initialisation now (same effective order as upstream).
    ff_msmpeg4_encode_init(&mut w.msmpeg4.m);

    w.extradata = vec![0u8; WMV2_EXTRADATA_SIZE];
    encode_ext_header(w);

    0
}

// ---------------------------------------------------------------------------
// Wmv2Encoder — the Encoder-trait surface
// ---------------------------------------------------------------------------

/// `ff_wmv2_encoder` (wmv2enc.c) driven through the generic
/// `mpegvideo_enc` core.
pub struct Wmv2Encoder {
    queue: VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    codec_id: i32,
    w: WMV2EncContext,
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
    /// `avctx->global_quality` in lambda units (`qscale * FF_QP2LAMBDA`);
    /// copied into each input frame's `quality` (the CLI's
    /// `frame->quality = avctx->global_quality`).
    pub global_quality: i32,
    /// `avctx->time_base` (default 1/25).
    pub time_base: AVRational,
    /// `avctx->framerate` (default 25/1).
    pub framerate: AVRational,
}

impl Default for Wmv2Encoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            codec_id: AV_CODEC_ID_WMV2,
            w: WMV2EncContext::new(),
            avctx: Avctx::default(),
            width: 0,
            height: 0,
            gop_size: 12,
            max_b_frames: 0,
            bit_rate: 200_000,
            flags: 0,
            global_quality: 0,
            time_base: AVRational::new(1, 25),
            framerate: AVRational::new(25, 1),
        }
    }
}

impl Wmv2Encoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fixed-quantizer encoder (`-q:v qscale`, `AV_CODEC_FLAG_QSCALE`).
    #[must_use]
    pub fn with_qscale(mut self, qscale: i32) -> Self {
        self.flags = AV_CODEC_FLAG_QSCALE;
        self.global_quality = FF_QP2LAMBDA * qscale;
        self
    }

    #[must_use]
    pub fn with_gop_size(mut self, gop_size: i32) -> Self {
        self.gop_size = gop_size;
        self
    }

    #[must_use]
    pub fn with_bit_rate(mut self, bit_rate: i64) -> Self {
        self.bit_rate = bit_rate;
        self
    }

    #[must_use]
    pub fn with_max_b_frames(mut self, max_b_frames: i32) -> Self {
        self.max_b_frames = max_b_frames;
        self
    }

    /// The 4-byte WMV2 extradata header (empty before [`Encoder::open`]).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.w.extradata
    }

    /// Move the WMV2 + MSMPEG4 state into the thread-local, run `f`, move
    /// it back (see the module docs).
    fn with_state<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let prev = WMV2_STATE.with(|st| {
            st.replace(Wmv2State {
                j_type_bit: self.w.j_type_bit,
                j_type: self.w.j_type,
                abt_flag: self.w.abt_flag,
                abt_type: self.w.abt_type,
                per_mb_abt: self.w.per_mb_abt,
                mspel_bit: self.w.mspel_bit,
                cbp_table_index: self.w.cbp_table_index,
                top_left_mv_flag: self.w.top_left_mv_flag,
                per_mb_rl_bit: self.w.per_mb_rl_bit,
                ms: std::mem::take(&mut self.w.msmpeg4.state),
            })
        });
        let ret = f(self);
        let cur = WMV2_STATE.with(|st| st.replace(prev));
        self.w.j_type_bit = cur.j_type_bit;
        self.w.j_type = cur.j_type;
        self.w.abt_flag = cur.abt_flag;
        self.w.abt_type = cur.abt_type;
        self.w.per_mb_abt = cur.per_mb_abt;
        self.w.mspel_bit = cur.mspel_bit;
        self.w.cbp_table_index = cur.cbp_table_index;
        self.w.top_left_mv_flag = cur.top_left_mv_flag;
        self.w.per_mb_rl_bit = cur.per_mb_rl_bit;
        self.w.msmpeg4.state = cur.ms;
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

impl Encoder for Wmv2Encoder {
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
        avctx.capabilities =
            (AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE) as i32;
        avctx.width = par.width;
        avctx.height = par.height;
        avctx.pix_fmt = par.format;
        avctx.bit_rate = self.bit_rate;
        avctx.gop_size = self.gop_size;
        avctx.max_b_frames = self.max_b_frames;
        avctx.flags = self.flags;
        avctx.time_base = self.time_base;
        avctx.framerate = self.framerate;

        self.avctx = avctx;
        let ret = wmv2_encode_init(&mut self.avctx, &mut self.w);
        if ret < 0 {
            return Err(ret);
        }
        // Re-arm the MSMPEG4 state (fresh zeroed ac_stats), as upstream's
        // zero-initialised priv_data.
        self.w.msmpeg4.state = MsState::default();
        self.w.msmpeg4.state.ac_stats = vec![0; AC_STATS_LEN];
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
                    ff_mpv_encode_picture(&mut this.avctx, &mut this.w.msmpeg4.m, &mut pkt, None)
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
                // The CLI sets `frame->quality = avctx->global_quality`
                // before feeding the encoder (ffmpeg_enc.c); the QSCALE
                // path reads the quantiser from the frame quality.
                let mut frame = f.clone();
                frame.quality = self.global_quality;
                let ret = self.with_state(|this| {
                    ff_mpv_encode_picture(
                        &mut this.avctx,
                        &mut this.w.msmpeg4.m,
                        &mut pkt,
                        Some(&frame),
                    )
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
        "wmv2"
    }
}

// ---------------------------------------------------------------------------
// FFCodec descriptor (wmv2enc.c) — ported as data
// ---------------------------------------------------------------------------
//
// C:
//   const FFCodec ff_wmv2_encoder = {
//       .p.name         = "wmv2",
//       CODEC_LONG_NAME("Windows Media Video 8"),
//       .p.type         = AVMEDIA_TYPE_VIDEO,
//       .p.id           = AV_CODEC_ID_WMV2,
//       .p.priv_class   = &ff_mpv_enc_class,
//       .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
//       .priv_data_size = sizeof(WMV2EncContext),
//       .init           = wmv2_encode_init,
//       FF_CODEC_ENCODE_CB(ff_mpv_encode_picture),
//       .close          = ff_mpv_encode_end,
//       .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
//       .color_ranges   = AVCOL_RANGE_MPEG,
//       CODEC_PIXFMTS(AV_PIX_FMT_YUV420P),
//   };

/// `ff_wmv2_encoder.p.name`.
pub const WMV2_ENCODER_NAME: &str = "wmv2";
/// `CODEC_LONG_NAME("Windows Media Video 8")` (non-`CONFIG_SMALL` build).
pub const WMV2_ENCODER_LONG_NAME: &str = "Windows Media Video 8";
/// `ff_wmv2_encoder.p.type`.
pub const WMV2_ENCODER_MEDIA_TYPE: i32 = AVMEDIA_TYPE_VIDEO;
/// `ff_wmv2_encoder.p.id`.
pub const WMV2_ENCODER_CODEC_ID: i32 = AV_CODEC_ID_WMV2;
/// `ff_wmv2_encoder.p.capabilities`.
pub const WMV2_ENCODER_CAPABILITIES: i32 =
    (AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE) as i32;
/// `ff_wmv2_encoder.priv_data_size` — the *local* mirror's size, see the
/// module-level #Documented limits.
pub const WMV2_ENCODER_PRIV_DATA_SIZE: usize = core::mem::size_of::<WMV2EncContext>();
/// `ff_wmv2_encoder.caps_internal` = `FF_CODEC_CAP_INIT_CLEANUP`.
pub const WMV2_ENCODER_CAPS_INTERNAL: u32 = 1 << 1;
/// `CODEC_PIXFMTS(AV_PIX_FMT_YUV420P)`.
pub const WMV2_ENCODER_PIX_FMT: i32 = AV_PIX_FMT_YUV420P;
/// `ff_wmv2_encoder.color_ranges` = `AVCOL_RANGE_MPEG`.
pub const WMV2_ENCODER_COLOR_RANGES: u32 = 1;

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

    fn set_state(st: &Wmv2State) {
        WMV2_STATE.with(|cell| *cell.borrow_mut() = st.clone());
    }

    fn get_state() -> Wmv2State {
        WMV2_STATE.with(|cell| cell.borrow().clone())
    }

    /// The state `encode_ext_header` installs (all feature bits on), which
    /// is what the picture-header tests' expected bitstreams assume.
    fn fresh_state() -> Wmv2State {
        let mut st = Wmv2State::new();
        st.mspel_bit = 1;
        st.abt_flag = 1;
        st.j_type_bit = 1;
        st.top_left_mv_flag = 0;
        st.per_mb_rl_bit = 1;
        st
    }

    #[test]
    fn cbp_table_index_known() {
        // map[(qscale>10)+(qscale>20)][0] = {0, 1, 2}.
        for q in 0..=10 {
            assert_eq!(wmv2_get_cbp_table_index(q, 0), 0, "q={q}");
        }
        for q in 11..=20 {
            assert_eq!(wmv2_get_cbp_table_index(q, 0), 1, "q={q}");
        }
        for q in 21..=31 {
            assert_eq!(wmv2_get_cbp_table_index(q, 0), 2, "q={q}");
        }
        // The other columns (cbp_index 1/2) are the wmv2.h map rows.
        assert_eq!(wmv2_get_cbp_table_index(2, 1), 2);
        assert_eq!(wmv2_get_cbp_table_index(2, 2), 1);
        assert_eq!(wmv2_get_cbp_table_index(15, 1), 0);
        assert_eq!(wmv2_get_cbp_table_index(15, 2), 2);
        assert_eq!(wmv2_get_cbp_table_index(25, 1), 1);
        assert_eq!(wmv2_get_cbp_table_index(25, 2), 0);
    }

    #[test]
    fn ext_header_known() {
        let mut w = WMV2EncContext::new();
        w.msmpeg4.m.s.c.avctx.time_base = AVRational::new(1, 25);
        w.msmpeg4.m.bit_rate = 200_000;
        w.msmpeg4.m.s.c.mb_height = 3;
        w.msmpeg4.m.s.loop_filter = 0;
        let ret = encode_ext_header(&mut w);
        assert_eq!(ret, 0);
        // 5 bits 25, 11 bits 195, 1 1 0 1 1 0 1 001 -> c8 c3 b4 80.
        assert_eq!(w.extradata, vec![0xc8, 0xc3, 0xb4, 0x80]);
        assert_eq!(w.mspel_bit, 1);
        assert_eq!(w.abt_flag, 1);
        assert_eq!(w.j_type_bit, 1);
        assert_eq!(w.top_left_mv_flag, 0);
        assert_eq!(w.per_mb_rl_bit, 1);
        assert_eq!(w.msmpeg4.m.s.slice_height, 3);
    }

    #[test]
    fn ext_header_loop_filter_and_clamps() {
        // loop_filter propagates; bitrate clamps to 2047; fps truncates.
        let mut w = WMV2EncContext::new();
        w.msmpeg4.m.s.c.avctx.time_base = AVRational::new(1, 30000);
        w.msmpeg4.m.s.c.avctx.time_base.num = 1001; // 30000/1001 -> 29
        w.msmpeg4.m.bit_rate = 10_000_000;
        w.msmpeg4.m.s.c.mb_height = 1;
        w.msmpeg4.m.s.loop_filter = 1;
        encode_ext_header(&mut w);
        let mut want = Pb::with_size(WMV2_EXTRADATA_SIZE);
        want.put_bits(5, 29);
        want.put_bits(11, 2047);
        want.put_bits(1, 1); // mspel
        want.put_bits(1, 1); // loop_filter
        want.put_bits(1, 1); // abt
        want.put_bits(1, 1); // j_type
        want.put_bits(1, 0); // top_left_mv
        want.put_bits(1, 1); // per_mb_rl
        want.put_bits(3, 1); // code
        want.flush_put_bits();
        assert_eq!(w.extradata, want.output());
    }

    #[test]
    fn picture_header_i_frame() {
        let mut m = MPVMainEncContext::default();
        m.s.c.pict_type = AV_PICTURE_TYPE_I;
        m.s.c.qscale = 2;
        m.s.c.mb_height = 3;
        m.s.c.width = 64;
        m.s.c.height = 48;
        m.s.flipflop_rounding = 1;
        m.s.c.no_rounding = 1;
        m.s.pb = Pb::with_size(256);
        set_state(&fresh_state());
        let ret = wmv2_encode_picture_header(&mut m);
        assert_eq!(ret, 0);
        // 1 bit pict_type-1 = 0, 7 zero bits, 5 bits qscale = 2,
        // j_type(0), per_mb_rl_table(0), code012(rl_chroma=0),
        // code012(rl_table=0), dc_table_index(1).
        let mut want = Pb::with_size(256);
        want.put_bits(1, 0);
        want.put_bits(7, 0);
        want.put_bits(5, 2);
        want.put_bits(1, 0);
        want.put_bits(1, 0);
        ff_msmpeg4_code012(&mut want, 0);
        ff_msmpeg4_code012(&mut want, 0);
        want.put_bits(1, 1);
        assert_eq!(bytes(&mut m.s.pb), bytes(&mut want));
        let st = get_state();
        assert_eq!(st.ms.dc_table_index, 1);
        assert_eq!(st.ms.mv_table_index, 1);
        assert_eq!(st.ms.per_mb_rl_table, 0);
        assert_eq!(st.ms.esc3_run_length, 0);
        assert_eq!(m.s.esc3_level_length, 0);
        assert_eq!(m.s.c.inter_intra_pred, 0);
        assert_eq!(m.s.c.mspel, 0);
    }

    #[test]
    fn picture_header_p_frame() {
        let mut m = MPVMainEncContext::default();
        m.s.c.pict_type = AV_PICTURE_TYPE_P;
        m.s.c.qscale = 2;
        m.s.c.mb_height = 3;
        m.s.flipflop_rounding = 1;
        m.s.pb = Pb::with_size(256);
        set_state(&fresh_state());
        let ret = wmv2_encode_picture_header(&mut m);
        assert_eq!(ret, 0);
        // 1 bit pict_type-1 = 1, 5 bits qscale = 2, 2 bits SKIP_TYPE_NONE,
        // code012(cbp_index=0), mspel(0), per_mb_abt^1 = 1,
        // code012(abt_type=0), per_mb_rl_table(0), code012(rl_table=0),
        // dc(1), mv(1).
        let mut want = Pb::with_size(256);
        want.put_bits(1, 1);
        want.put_bits(5, 2);
        want.put_bits(2, 0);
        ff_msmpeg4_code012(&mut want, 0);
        want.put_bits(1, 0); // mspel
        want.put_bits(1, 1); // per_mb_abt ^ 1
        ff_msmpeg4_code012(&mut want, 0); // abt_type
        want.put_bits(1, 0); // per_mb_rl_table
        ff_msmpeg4_code012(&mut want, 0); // rl_table_index
        want.put_bits(1, 1); // dc
        want.put_bits(1, 1); // mv
        assert_eq!(bytes(&mut m.s.pb), bytes(&mut want));
        let st = get_state();
        assert_eq!(st.cbp_table_index, 0); // qscale 2 -> row 0
        assert_eq!(st.ms.rl_chroma_table_index, 0);
        assert_eq!(st.ms.rl_table_index, 0);
    }

    #[test]
    fn picture_header_p_frame_high_qscale_cbp_index() {
        // qscale 31 -> cbp_table_index 2.
        let mut m = MPVMainEncContext::default();
        m.s.c.pict_type = AV_PICTURE_TYPE_P;
        m.s.c.qscale = 31;
        m.s.flipflop_rounding = 1;
        m.s.pb = Pb::with_size(256);
        set_state(&fresh_state());
        wmv2_encode_picture_header(&mut m);
        let st = get_state();
        assert_eq!(st.cbp_table_index, 2);
    }

    #[test]
    fn picture_header_is_idempotent() {
        for pict in [AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P] {
            let mut a = MPVMainEncContext::default();
            a.s.c.pict_type = pict;
            a.s.c.qscale = 2;
            a.s.flipflop_rounding = 1;
            a.s.c.no_rounding = 1;
            a.s.pb = Pb::with_size(256);
            let mut b = MPVMainEncContext::default();
            b.s.c.pict_type = pict;
            b.s.c.qscale = 2;
            b.s.flipflop_rounding = 1;
            b.s.c.no_rounding = 1;
            b.s.pb = Pb::with_size(256);
            set_state(&fresh_state());
            wmv2_encode_picture_header(&mut a);
            wmv2_encode_picture_header(&mut b);
            assert_eq!(bytes(&mut a.s.pb), bytes(&mut b.s.pb));
        }
    }

    #[test]
    fn encoder_rejects_bad_params() {
        let mut enc = Wmv2Encoder::new();
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2);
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

    #[test]
    fn encoder_open_sets_wmv2_state() {
        let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_WMV2);
        par.width = 64;
        par.height = 48;
        par.format = AV_PIX_FMT_YUV420P;
        let mut enc = Wmv2Encoder::new().with_qscale(2);
        enc.open(&par).unwrap();
        // ff_mpv_encode_init's AV_CODEC_ID_WMV2 arm.
        assert_eq!(enc.w.msmpeg4.m.s.c.msmpeg4_version, MSMP4_WMV2);
        assert_eq!(enc.w.msmpeg4.m.s.flipflop_rounding, 1);
        assert_eq!(enc.w.msmpeg4.m.s.c.out_format, 2); // FMT_H263
        assert_eq!(enc.w.msmpeg4.m.s.c.h263_pred, 1);
        assert_eq!(enc.w.msmpeg4.m.s.me.unrestricted_mv, 1);
        // The WMV1 DC scale tables + scantables (ff_msmpeg4_common_init).
        assert_eq!(
            enc.w.msmpeg4.m.s.c.y_dc_scale_table,
            &mst::WMV1_Y_DC_SCALE
        );
        assert_eq!(
            enc.w.msmpeg4.m.s.c.c_dc_scale_table,
            &mst::WMV1_C_DC_SCALE
        );
        // min/max_qcoeff = +/-255 (ff_msmpeg4_encode_init, >= WMV1).
        assert_eq!(enc.w.msmpeg4.m.s.min_qcoeff, -255);
        assert_eq!(enc.w.msmpeg4.m.s.max_qcoeff, 255);
        // Callbacks installed.
        assert!(enc.w.msmpeg4.m.encode_picture_header.is_some());
        assert!(enc.w.msmpeg4.m.s.encode_mb.is_some());
        // Extradata header (25 fps, 200 kbit/s, no loop filter).
        assert_eq!(enc.extradata(), &[0xc8, 0xc3, 0xb4, 0x80]);
        assert_eq!(enc.w.msmpeg4.m.s.slice_height, 3); // mb_height / 1
        // msmpeg4_version is WMV2 (5), so the WMV1-only second-escape
        // re-check (== MSMP4_WMV1) is inactive.
        assert_ne!(MSMP4_WMV2, MSMP4_WMV1);
        assert_eq!(AV_PICTURE_TYPE_P, 2);
    }

    #[test]
    fn descriptor_values() {
        assert_eq!(WMV2_ENCODER_NAME, "wmv2");
        assert_eq!(WMV2_ENCODER_LONG_NAME, "Windows Media Video 8");
        assert_eq!(WMV2_ENCODER_MEDIA_TYPE, AVMEDIA_TYPE_VIDEO);
        assert_eq!(WMV2_ENCODER_CODEC_ID, AV_CODEC_ID_WMV2);
        assert_eq!(
            WMV2_ENCODER_CAPABILITIES,
            (AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE) as i32
        );
        assert_eq!(
            WMV2_ENCODER_PRIV_DATA_SIZE,
            core::mem::size_of::<WMV2EncContext>()
        );
        assert_eq!(WMV2_ENCODER_CAPS_INTERNAL, 1 << 1);
        assert_eq!(WMV2_ENCODER_PIX_FMT, AV_PIX_FMT_YUV420P);
        assert_eq!(WMV2_ENCODER_COLOR_RANGES, 1);
    }
}
