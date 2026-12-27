//! AC-3 / E-AC-3 floating-point decoder.
//!
//! Literal port of `libavcodec/ac3dec_float.c` (FFmpeg release/9.1), which
//! `#include`s `ac3dec.c` (the shared decoder body, `USE_FIXED = 0`) and
//! `eac3dec.c` (E-AC-3 extensions), plus the pieces they pull in:
//! `ac3_parser.c` (`ff_ac3_parse_header`, `ff_ac3_find_syncword`),
//! `ac3dsp.c` (`ac3_bit_alloc_calc_bap_c`, `ff_ac3dsp_downmix`), `kbdwin.c`
//! (`ff_kbd_window_init`) and the static tables from `ac3tab.c`,
//! `ac3dec_data.c`, `eac3_data.c` and `ac3.c`.
//!
//! Reused infrastructure (already oracle-verified against release/9.1):
//! * bit-exact exponent/PSD/masking: [`rustmpeg_codec_core::ac3`]
//!   (`ff_ac3_bit_alloc_calc_psd`, `ff_ac3_bit_alloc_calc_mask`);
//! * IMDCT: [`rustmpeg_util::tx`] (`AV_TX_FLOAT_MDCT`, inverse, len 128/256,
//!   scale 1.0 â€” the same `av_tx_init` call as the C decoder);
//! * overlap-add: [`rustmpeg_util::float_dsp::vector_fmul_window`] and
//!   [`rustmpeg_util::float_dsp::vector_fmul_scalar`];
//! * KBD window (alpha = 5.0, n = 256) generated with
//!   [`rustmpeg_util::mathematics::av_bessel_i0`];
//! * dither noise: [`rustmpeg_util::lfg`] (`AVLFG`, `av_lfg_init`,
//!   `av_lfg_get`, `av_lfg_init_from_data`);
//! * byte swap: the LE `0x770B` path swaps each byte pair, identical to
//!   `bswapdsp::bswap16_buf` on any host endianness;
//! * bit reader: [`rustmpeg_bitstream::reader::GetBitContext`].
//!
//! # Documented limits
//!
//! * `av_log()` / `avpriv_request_sample()` calls are omitted (the port has no
//!   log context); the error returns are kept.
//! * The C `GetBitContext` lives in `AC3DecodeContext` and is passed by
//!   pointer; here it is a `&mut GetBitContext` parameter (safe-Rust borrow
//!   model). The bit reader is bounds-checked and zero-fills past the slice;
//!   valid streams never overread, so this only affects malformed input where
//!   C would read stale padding bytes.
//! * `ff_get_buffer` / `AVCodecContext` plumbing is replaced by building the
//!   `AVFrame` planes directly (FLTP, `nb_samples = num_blocks * 256`,
//!   `ch_layout` from the acmod mask). `AVCodecContext.err_recognition` is
//!   kept as a field (default 0, so the optional CRC-16 check is off).
//! * AVOption setters (`drc_scale`, `heavy_compr`, `target_level`,
//!   `cons_noisegen`, `downmix`, `dmix_mode`, `ltrt_*`, `loro_*`) are plain
//!   public fields on the decoder.
//! * x86/SIMD DSP and tx codelet overrides are not ported. **The ffmpeg 9.1
//!   x86 SIMD float MDCT is NOT bit-exact with the C reference path** (ULP-level
//!   differences; verified by building release/9.1 with `--disable-asm` and
//!   diffing against the CLI). The oracle fixtures therefore use
//!   `ffmpeg -cpuflags 0` to force the C path this port targets.
//! * `ff_side_data_update_matrix_encoding` is reproduced by adding an
//!   `AV_FRAME_SIDE_DATA_MATRIXENCODING` entry (the util crate has no helper);
//!   `av_downmix_info_update_side_data` is reused.
//!
//! # Traps
//!
//! * `ac3_bit_alloc_calc_bap`: the C `(FFMAX(x,0) & 0x1FE0) + floor` must be
//!   parenthesized — Rust `+` binds tighter than `&`, so
//!   `.max(0) & 0x1fe0 + floor` silently means `.max(0) & (0x1fe0 + floor)`.
//! * `EAC3_VQ_OFFSETS` is indexed by hebap and must hold the *start* row of
//!   each VQ codebook (`[0,0,4,12,28,60,188,444]`), not the cumulative ends.
//! * `ff_eac3_apply_spectral_extension`: C initializes
//!   `uint8_t wrapflag[SPX_MAX_BANDS]={1,0,}` — band 0 always gets the notch
//!   filter.
//! * `eac3_parse_header_bsi` additional-bitstream-info: C does an extra `i++`
//!   inside the loop body when `eac3_extension_type_a` is set (skips one 8-bit
//!   chunk).
//! * `decode_exponents` rejects `expacc >= 125` and `prevexp > 24U`
//!   (unsigned compare: negative `prevexp` also errors) with
//!   `AVERROR_INVALIDDATA`.
//! * `ff_ac3_bit_alloc_calc_mask` returns `-1` (not `AVERROR_INVALIDDATA`)
//!   for a bad DBA; the caller treats any nonzero as an error.
//! * `bap > 15` in plain AC-3 is clamped to 15.
//! * The `bap >= 6` mantissa is `(unsigned)get_sbits(...) << (24 - qbits)`:
//!   an unsigned shift of a possibly-negative value, reinterpreted as i32.
//! * `decode_band_structure` writes `band_struct[start_subband + 1 ..]` and
//!   the first 4 enhanced-coupling subbands span 6 bins (ecpl = 0 here).
//! * `spx_coordinates` uses `av_clipf` (NaN passes through) and the noise
//!   scale `nscale * (1.0f / INT32_MIN)` (negative).
//! * `ff_eac3_apply_spectral_extension` copies with `memcpy` into
//!   `transform_coeffs[ch]` and the wrap/notch logic depends on
//!   `spx_dst_start_freq` / `spx_src_start_freq`.
//! * `ac3_decode_frame` byte-swaps when the sync word is `0x770B` (LE AC-3).
//! * The dependent-frame (`goto dependent_frame`) path accumulates
//!   `superframe_size` and re-parses; `offset = AC3_MAX_CHANNELS` selects the
//!   second half of the delay/output arrays.
//! * `dynamic_range` uses `powf(range, drc_scale)`; with the default
//!   `drc_scale = 1.0` this is the identity, so the default path is exact.
//! * The C `output_mode` is overwritten to MONO/STEREO when a downmix layout
//!   is requested, which changes `channel_map` to the simple identity map.

// Casts mirror the C implicit int<->float/int<->short conversions of the
// original code. C-style loops and single-letter names are kept for a
// literal 1:1 port.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::similar_names,
    clippy::unnecessary_cast,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::identity_op,
    clippy::erasing_op,
    clippy::op_ref,
    clippy::float_cmp,
    clippy::unreadable_literal,
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::assign_op_pattern,
    clippy::single_match,
    clippy::if_same_then_else,
    clippy::comparison_chain,
    clippy::bool_assert_comparison,
    clippy::len_zero,
    clippy::neg_multiply,
    clippy::explicit_counter_loop,
    clippy::manual_range_contains,
    clippy::redundant_closure,
    clippy::redundant_field_names,
    clippy::uninlined_format_args,
    clippy::items_after_statements,
    clippy::needless_pass_by_value,
    clippy::return_self_not_must_use,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools,
    clippy::type_complexity,
    clippy::too_many_lines,
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::ac3::{
    ff_ac3_bit_alloc_calc_mask, ff_ac3_bit_alloc_calc_psd, AC3BitAllocParameters, DBA_NEW,
    DBA_NONE, DBA_RESERVED, FF_AC3_BAND_START_TAB, FF_AC3_BIN_TO_BAND_TAB,
};
use rustmpeg_codec_core::avcodec::{AV_EF_CAREFUL, AV_EF_CRCCHECK, AV_EF_EXPLODE};
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AC3, AV_CODEC_ID_EAC3};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::profiles::{AV_PROFILE_EAC3_DDP_ATMOS, AV_PROFILE_UNKNOWN};
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::char::{av_clip, av_log2};
use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::downmix_info::{av_downmix_info_update_side_data, downmix_type, AVDownmixInfo};
use rustmpeg_util::error::{averror, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use rustmpeg_util::float_dsp::{vector_fmul_scalar, vector_fmul_window};
use rustmpeg_util::frame::{
    frame_side_data, AVBuffer, AVChannelLayout, AVFrame, AV_NUM_DATA_POINTERS,
};
use rustmpeg_util::intreadwrite::av_rb16;
use rustmpeg_util::lfg::{av_lfg_get, av_lfg_init, av_lfg_init_from_data, AVLFG};
use rustmpeg_util::mathematics::av_bessel_i0;
use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_FLTP;
use rustmpeg_util::tx::{av_tx_init, TxHandle, TxKind};
use std::collections::VecDeque;
use std::sync::OnceLock;

// ===========================================================================
// ac3defs.h / ac3dec.h constants
// ===========================================================================

/// `EAC3_MAX_CHANNELS`.
pub const EAC3_MAX_CHANNELS: usize = 16;
/// `AC3_MAX_CHANNELS` (including the coupling channel).
pub const AC3_MAX_CHANNELS: usize = 7;
/// `CPL_CH`.
pub const CPL_CH: usize = 0;
/// `AC3_MAX_COEFS`.
pub const AC3_MAX_COEFS: usize = 256;
/// `AC3_BLOCK_SIZE`.
pub const AC3_BLOCK_SIZE: usize = 256;
/// `AC3_MAX_BLOCKS`.
pub const AC3_MAX_BLOCKS: usize = 6;
/// `AC3_CRITICAL_BANDS`.
pub const AC3_CRITICAL_BANDS: usize = 50;
/// `AC3_MAX_CPL_BANDS`.
pub const AC3_MAX_CPL_BANDS: usize = 18;
/// `SPX_MAX_BANDS`.
pub const SPX_MAX_BANDS: usize = 17;
/// `AC3_FRAME_BUFFER_SIZE`.
pub const AC3_FRAME_BUFFER_SIZE: usize = 32768;
/// `AC3_OUTPUT_LFEON`.
pub const AC3_OUTPUT_LFEON: i32 = 8;
/// `EAC3_SR_CODE_REDUCED`.
pub const EAC3_SR_CODE_REDUCED: i32 = 3;
/// `AC3_HEADER_SIZE` (ac3_parser.c).
pub const AC3_HEADER_SIZE: i32 = 7;

// pre-defined gain values (ac3defs.h)
const LEVEL_PLUS_3DB: f32 = core::f32::consts::SQRT_2;
const LEVEL_PLUS_1POINT5DB: f32 = 1.1892071150027209;
const LEVEL_MINUS_1POINT5DB: f32 = 0.8408964152537145;
const LEVEL_MINUS_3DB: f32 = core::f32::consts::FRAC_1_SQRT_2;
const LEVEL_MINUS_4POINT5DB: f32 = 0.5946035575013605;
const LEVEL_MINUS_6DB: f32 = 0.5;
const LEVEL_MINUS_9DB: f32 = 0.3535533905932738;
const LEVEL_ZERO: f32 = 0.0;
const LEVEL_ONE: f32 = 1.0;

// exponent encoding strategy (ac3defs.h)
const EXP_REUSE: i32 = 0;
/// `EXP_D15`.
pub const EXP_D15: i32 = 1;
/// `EXP_D25`.
pub const EXP_D25: i32 = 2;
const EXP_D45: i32 = 3;

// channel mode (acmod)
const AC3_CHMODE_DUALMONO: i32 = 0;
const AC3_CHMODE_MONO: i32 = 1;
const AC3_CHMODE_STEREO: i32 = 2;
const AC3_CHMODE_3F: i32 = 3;
const AC3_CHMODE_2F1R: i32 = 4;
const AC3_CHMODE_3F1R: i32 = 5;
const AC3_CHMODE_2F2R: i32 = 6;
const AC3_CHMODE_3F2R: i32 = 7;

// Dolby Surround mode
const AC3_DSURMOD_NOTINDICATED: i32 = 0;
const AC3_DSURMOD_ON: i32 = 2;

// Dolby Surround EX mode
const AC3_DSUREXMOD_NOTINDICATED: i32 = 0;
const AC3_DSUREXMOD_ON: i32 = 2;
const AC3_DSUREXMOD_PLIIZ: i32 = 3;

// Dolby Headphone mode
const AC3_DHEADPHONMOD_NOTINDICATED: i32 = 0;
const AC3_DHEADPHONMOD_ON: i32 = 2;

// Preferred Stereo Downmix mode
const AC3_DMIXMOD_NOTINDICATED: i32 = 0;
const AC3_DMIXMOD_LTRT: i32 = 1;
const AC3_DMIXMOD_LORO: i32 = 2;
const AC3_DMIXMOD_DPLII: i32 = 3;

// E-AC-3 frame types
const EAC3_FRAME_TYPE_INDEPENDENT: i32 = 0;
const EAC3_FRAME_TYPE_DEPENDENT: i32 = 1;
const EAC3_FRAME_TYPE_AC3_CONVERT: i32 = 2;
const EAC3_FRAME_TYPE_RESERVED: i32 = 3;

// E-AC-3 GAQ modes (eac3dec.c)
const EAC3_GAQ_NO: i32 = 0;
const EAC3_GAQ_12: i32 = 1;
const EAC3_GAQ_14: i32 = 2;
const EAC3_GAQ_124: i32 = 3;

// ac3_parser_internal.h
const AC3_PARSE_ERROR_SYNC: i32 = -0x1030c0a;
const AC3_PARSE_ERROR_BSID: i32 = -0x2030c0a;
const AC3_PARSE_ERROR_SAMPLE_RATE: i32 = -0x3030c0a;
const AC3_PARSE_ERROR_FRAME_SIZE: i32 = -0x4030c0a;
const AC3_PARSE_ERROR_FRAME_TYPE: i32 = -0x5030c0a;
const AC3_PARSE_ERROR_CRC: i32 = -0x6030c0a;
const AC3_PARSE_ERROR_CHANNEL_MAP: i32 = -0x7030c0a;

// libavutil/channel_layout.h bit masks (only the ones AC-3 uses)
const AV_CH_FRONT_LEFT: u64 = 1 << 0;
const AV_CH_FRONT_RIGHT: u64 = 1 << 1;
const AV_CH_FRONT_CENTER: u64 = 1 << 2;
const AV_CH_LOW_FREQUENCY: u64 = 1 << 3;
const AV_CH_BACK_LEFT: u64 = 1 << 4;
const AV_CH_BACK_RIGHT: u64 = 1 << 5;
const AV_CH_FRONT_LEFT_OF_CENTER: u64 = 1 << 6;
const AV_CH_FRONT_RIGHT_OF_CENTER: u64 = 1 << 7;
const AV_CH_BACK_CENTER: u64 = 1 << 8;
const AV_CH_SIDE_LEFT: u64 = 1 << 9;
const AV_CH_SIDE_RIGHT: u64 = 1 << 10;
const AV_CH_TOP_CENTER: u64 = 1 << 11;
const AV_CH_TOP_FRONT_LEFT: u64 = 1 << 12;
const AV_CH_TOP_FRONT_CENTER: u64 = 1 << 13;
const AV_CH_TOP_FRONT_RIGHT: u64 = 1 << 14;
const AV_CH_TOP_BACK_LEFT: u64 = 1 << 15;
const AV_CH_TOP_BACK_RIGHT: u64 = 1 << 17;
const AV_CH_WIDE_LEFT: u64 = 1 << 31;
const AV_CH_WIDE_RIGHT: u64 = 1 << 32;
const AV_CH_SURROUND_DIRECT_LEFT: u64 = 1 << 33;
const AV_CH_SURROUND_DIRECT_RIGHT: u64 = 1 << 34;
const AV_CH_LOW_FREQUENCY_2: u64 = 1 << 35;

const AV_CH_LAYOUT_MONO: u64 = AV_CH_FRONT_CENTER;
const AV_CH_LAYOUT_STEREO: u64 = AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT;

// libavutil/channel_layout.h enum AVMatrixEncoding
const AV_MATRIX_ENCODING_NONE: i32 = 0;
const AV_MATRIX_ENCODING_DOLBY: i32 = 1;
const AV_MATRIX_ENCODING_DPLIIZ: i32 = 4;
const AV_MATRIX_ENCODING_DOLBYEX: i32 = 5;
const AV_MATRIX_ENCODING_DOLBYHEADPHONE: i32 = 6;

// libavcodec/decode.h
const FF_DECODE_ERROR_INVALID_BITSTREAM: i32 = 1 << 0;

// libavcodec/avcodec.h audio service type (karaoke)
const AV_AUDIO_SERVICE_TYPE_KARAOKE: i32 = 8;

// ===========================================================================
// ac3tab.c / ac3dec_data.c / eac3_data.c / ac3.c tables
// ===========================================================================

/// `ff_ac3_frame_size_tab[38][3]` (ATSC A/52 Table 5.18).
pub const FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96], [64, 70, 96], [80, 87, 120], [80, 88, 120],
    [96, 104, 144], [96, 105, 144], [112, 121, 168], [112, 122, 168],
    [128, 139, 192], [128, 140, 192], [160, 174, 240], [160, 175, 240],
    [192, 208, 288], [192, 209, 288], [224, 243, 336], [224, 244, 336],
    [256, 278, 384], [256, 279, 384], [320, 348, 480], [320, 349, 480],
    [384, 417, 576], [384, 418, 576], [448, 487, 672], [448, 488, 672],
    [512, 557, 768], [512, 558, 768], [640, 696, 960], [640, 697, 960],
    [768, 835, 1152], [768, 836, 1152], [896, 975, 1344], [896, 976, 1344],
    [1024, 1114, 1536], [1024, 1115, 1536], [1152, 1253, 1728], [1152, 1254, 1728],
    [1280, 1393, 1920], [1280, 1394, 1920],
];

/// `ff_ac3_channels_tab[8]` (ATSC A/52 Table 5.8).
pub const CHANNELS_TAB: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// `ff_ac3_dec_channel_map[8][2][6]` (decode order -> SMPTE output plane).
/// Unspecified entries are zero, exactly as the C aggregate initializer.
pub const DEC_CHANNEL_MAP: [[[u8; 6]; 2]; 8] = [
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]],
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 2, 1, 0, 0, 0], [0, 2, 1, 3, 0, 0]],
    [[0, 1, 2, 0, 0, 0], [0, 1, 3, 2, 0, 0]],
    [[0, 2, 1, 3, 0, 0], [0, 2, 1, 4, 3, 0]],
    [[0, 1, 2, 3, 0, 0], [0, 1, 4, 2, 3, 0]],
    [[0, 2, 1, 3, 4, 0], [0, 2, 1, 5, 3, 4]],
];

/// `ff_ac3_sample_rate_tab[]`.
pub const SAMPLE_RATE_TAB: [i32; 4] = [48000, 44100, 32000, 0];

/// `ff_ac3_bitrate_tab[19]` (kbps).
pub const BITRATE_TAB: [i32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// `ff_ac3_rematrix_band_tab[5]` (Section 7.5.2).
pub const REMATRIX_BAND_TAB: [u8; 5] = [13, 25, 37, 61, 253];

/// `ff_eac3_default_cpl_band_struct[18]` (Table E2.16).
pub const DEFAULT_CPL_BAND_STRUCT: [u8; 18] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1,
];

/// `ff_ac3_bap_tab[64]`.
pub const BAP_TAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3,
    3, 4, 4, 5, 5, 6, 6, 6, 6, 7,
    7, 7, 7, 8, 8, 8, 8, 9, 9, 9,
    9, 10, 10, 10, 10, 11, 11, 11, 11, 12,
    12, 12, 12, 13, 13, 13, 13, 14, 14, 14,
    14, 14, 14, 14, 14, 15, 15, 15, 15, 15,
    15, 15, 15, 15,
];

/// `ff_ac3_slow_decay_tab[4]`.
pub const SLOW_DECAY_TAB: [u8; 4] = [0x0f, 0x11, 0x13, 0x15];
/// `ff_ac3_fast_decay_tab[4]`.
pub const FAST_DECAY_TAB: [u8; 4] = [0x3f, 0x53, 0x67, 0x7b];
/// `ff_ac3_slow_gain_tab[4]`.
pub const SLOW_GAIN_TAB: [u16; 4] = [0x540, 0x4d8, 0x478, 0x410];
/// `ff_ac3_db_per_bit_tab[4]`.
pub const DB_PER_BIT_TAB: [u16; 4] = [0x000, 0x700, 0x900, 0xb00];
/// `ff_ac3_floor_tab[8]`.
pub const FLOOR_TAB: [i16; 8] = [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -2048];
/// `ff_ac3_fast_gain_tab[8]`.
pub const FAST_GAIN_TAB: [u16; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

/// `ff_ac3_gain_levels[9]`.
pub const GAIN_LEVELS: [f32; 9] = [
    LEVEL_PLUS_3DB,
    LEVEL_PLUS_1POINT5DB,
    LEVEL_ONE,
    LEVEL_MINUS_1POINT5DB,
    LEVEL_MINUS_3DB,
    LEVEL_MINUS_4POINT5DB,
    LEVEL_MINUS_6DB,
    LEVEL_ZERO,
    LEVEL_MINUS_9DB,
];

/// `ff_eac3_gain_levels_lfe[32]` (+10 to -21 dB).
pub const GAIN_LEVELS_LFE: [f32; 32] = [
    3.162275, 2.818382, 2.511886, 2.238719, 1.995261, 1.778278, 1.584893,
    1.412536, 1.258924, 1.122018, 1.000000, 0.891251, 0.794328, 0.707946,
    0.630957, 0.562341, 0.501187, 0.446683, 0.398107, 0.354813, 0.316227,
    0.281838, 0.251188, 0.223872, 0.199526, 0.177828, 0.158489, 0.141253,
    0.125892, 0.112201, 0.100000, 0.089125,
];

/// `ff_eac3_custom_channel_map_locations[16][2]` (ac3tab.c).
pub const CUSTOM_CHANNEL_MAP_LOCATIONS: [[u64; 2]; 16] = [
    [1, AV_CH_FRONT_LEFT],
    [1, AV_CH_FRONT_CENTER],
    [1, AV_CH_FRONT_RIGHT],
    [1, AV_CH_SIDE_LEFT],
    [1, AV_CH_SIDE_RIGHT],
    [0, AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER],
    [0, AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT],
    [0, AV_CH_BACK_CENTER],
    [0, AV_CH_TOP_CENTER],
    [0, AV_CH_SURROUND_DIRECT_LEFT | AV_CH_SURROUND_DIRECT_RIGHT],
    [0, AV_CH_WIDE_LEFT | AV_CH_WIDE_RIGHT],
    [0, AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT],
    [0, AV_CH_TOP_FRONT_CENTER],
    [0, AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT],
    [0, AV_CH_LOW_FREQUENCY_2],
    [1, AV_CH_LOW_FREQUENCY],
];

/// `ff_ac3_channel_layout_tab[8]` (ac3_channel_layout_tab.c).
pub const CHANNEL_LAYOUT_TAB: [u64; 8] = [
    AV_CH_LAYOUT_STEREO,          // 0 dual mono
    AV_CH_LAYOUT_MONO,            // 1 mono
    AV_CH_LAYOUT_STEREO,          // 2 stereo
    AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT | AV_CH_FRONT_CENTER, // 3 3F
    AV_CH_LAYOUT_STEREO | AV_CH_BACK_CENTER,                   // 4 2F1R
    AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT | AV_CH_FRONT_CENTER | AV_CH_BACK_CENTER, // 5 3F1R
    AV_CH_LAYOUT_STEREO | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT,  // 6 2F2R
    AV_CH_FRONT_LEFT | AV_CH_FRONT_RIGHT | AV_CH_FRONT_CENTER | AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT, // 7 3F2R
];

/// `center_levels[4]` (ac3_parser.c, Section 5.4.2.4 cmixlev).
pub const CENTER_LEVELS: [u8; 4] = [4, 5, 6, 5];
/// `surround_levels[4]` (ac3_parser.c, Section 5.4.2.5 surmixlev).
pub const SURROUND_LEVELS: [u8; 4] = [4, 6, 7, 6];

/// `ff_ac3_quantization_tab[16]` (Table 7.18).
pub const QUANTIZATION_TAB: [u8; 16] = [
    0, 3, 5, 7, 11, 15, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16,
];

/// `ff_ac3_ungroup_3_in_5_bits_tab[32][3]` (ac3dec_data.c).
pub const UNGROUP_3_IN_5_TAB: [[u8; 3]; 32] = [
    [0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 2, 0], [0, 2, 1],
    [0, 2, 2], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 2, 0],
    [1, 2, 1], [1, 2, 2], [2, 0, 0], [2, 0, 1], [2, 0, 2], [2, 1, 0], [2, 1, 1], [2, 1, 2],
    [2, 2, 0], [2, 2, 1], [2, 2, 2], [3, 0, 0], [3, 0, 1], [3, 0, 2], [3, 1, 0], [3, 1, 1],
];

/// `ff_ac3_ungroup_3_in_7_bits_tab[128][3]` (generated: i/25, (i%25)/5, (i%25)%5).
pub const UNGROUP_3_IN_7_TAB: [[u8; 3]; 128] = build_ungroup7();

const fn build_ungroup7() -> [[u8; 3]; 128] {
    let mut t = [[0u8; 3]; 128];
    let mut i = 0usize;
    while i < 128 {
        t[i] = [
            (i / 25) as u8,
            ((i % 25) / 5) as u8,
            ((i % 25) % 5) as u8,
        ];
        i += 1;
    }
    t
}

/// `SYMMETRIC_DEQUANT(code, levels) = ((code - (levels>>1)) * (1<<24)) / levels`
/// (C int division, truncating toward zero).
pub const fn sym_dequant(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) * (1 << 24)) / levels
}

/// `ff_ac3_bap1_mantissas[32][3]` (Table 7.19, generated).
pub const BAP1_MANTISSAS: [[i32; 3]; 32] = build_bap1();
/// `ff_ac3_bap2_mantissas[128][3]` (Table 7.20, generated).
pub const BAP2_MANTISSAS: [[i32; 3]; 128] = build_bap2();
/// `ff_ac3_bap4_mantissas[128][2]` (Table 7.22, generated).
pub const BAP4_MANTISSAS: [[i32; 2]; 128] = build_bap4();
/// `ff_ac3_bap3_mantissas[8]` (Table 7.21, generated; entry 7 is padding).
pub const BAP3_MANTISSAS: [i32; 8] = build_bap3();
/// `ff_ac3_bap5_mantissas[16]` (Table 7.23, generated; entry 15 is padding).
pub const BAP5_MANTISSAS: [i32; 16] = build_bap5();

const fn build_bap1() -> [[i32; 3]; 32] {
    let mut t = [[0i32; 3]; 32];
    let mut i = 0usize;
    while i < 32 {
        let u = UNGROUP_3_IN_5_TAB[i];
        t[i] = [
            sym_dequant(u[0] as i32, 3),
            sym_dequant(u[1] as i32, 3),
            sym_dequant(u[2] as i32, 3),
        ];
        i += 1;
    }
    t
}

const fn build_bap2() -> [[i32; 3]; 128] {
    let mut t = [[0i32; 3]; 128];
    let mut i = 0usize;
    while i < 128 {
        let u = UNGROUP_3_IN_7_TAB[i];
        t[i] = [
            sym_dequant(u[0] as i32, 5),
            sym_dequant(u[1] as i32, 5),
            sym_dequant(u[2] as i32, 5),
        ];
        i += 1;
    }
    t
}

const fn build_bap4() -> [[i32; 2]; 128] {
    let mut t = [[0i32; 2]; 128];
    let mut i = 0usize;
    while i < 128 {
        t[i] = [sym_dequant((i / 11) as i32, 11), sym_dequant((i % 11) as i32, 11)];
        i += 1;
    }
    t
}

const fn build_bap3() -> [i32; 8] {
    let mut t = [0i32; 8];
    let mut i = 0usize;
    while i < 7 {
        t[i] = sym_dequant(i as i32, 7);
        i += 1;
    }
    t
}

const fn build_bap5() -> [i32; 16] {
    let mut t = [0i32; 16];
    let mut i = 0usize;
    while i < 15 {
        t[i] = sym_dequant(i as i32, 15);
        i += 1;
    }
    t
}

/// `ff_ac3_default_coeffs[8][5][2]` (Section 7.8.2).
pub const DEFAULT_COEFFS: [[[u8; 2]; 5]; 8] = [
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[4, 4], [0, 0], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [0, 0], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [0, 0], [0, 0]],
    [[2, 7], [7, 2], [6, 6], [0, 0], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [8, 8], [0, 0]],
    [[2, 7], [7, 2], [6, 7], [7, 6], [0, 0]],
    [[2, 7], [5, 5], [7, 2], [6, 7], [7, 6]],
];

/// `ff_eac3_hebap_tab[64]`.
pub const EAC3_HEBAP_TAB: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 16,
    16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19,
];

/// `ff_eac3_default_spx_band_struct[17]` (Table E2.15).
pub const EAC3_DEFAULT_SPX_BAND_STRUCT: [u8; 17] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
];

/// `ff_eac3_bits_vs_hebap[20]`.
pub const EAC3_BITS_VS_HEBAP: [u8; 20] = [
    0, 2, 3, 4, 5, 7, 8, 9, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16,
];

/// `ff_eac3_gaq_remap_1[12]` (Table E3.6, Gk=1).
pub const EAC3_GAQ_REMAP_1: [i16; 12] = [
    4681, 2185, 1057, 520, 258, 129, 64, 32, 16, 8, 2, 0,
];

/// `ff_eac3_gaq_remap_2_4_a[9][2]` (Table E3.6, Gk=2 & Gk=4, A).
pub const EAC3_GAQ_REMAP_2_4_A: [[i16; 2]; 9] = [
    [-10923, -4681], [-14043, -6554], [-15292, -7399], [-15855, -7802], [-16124, -7998],
    [-16255, -8096], [-16320, -8144], [-16352, -8168], [-16368, -8180],
];

/// `ff_eac3_gaq_remap_2_4_b[9][2]` (Table E3.6, Gk=2 & Gk=4, B).
pub const EAC3_GAQ_REMAP_2_4_B: [[i16; 2]; 9] = [
    [-5461, -1170], [-11703, -4915], [-14199, -6606], [-15327, -7412], [-15864, -7805],
    [-16126, -7999], [-16255, -8096], [-16320, -8144], [-16352, -8168],
];

/// `ff_eac3_mantissa_vq` flattened: the C type is
/// `const int16_t (* const [8])[6]` = { NULL, vq_hebap1[4], vq_hebap2[8],
/// vq_hebap3[16], vq_hebap4[32], vq_hebap5[128], vq_hebap6[256],
/// vq_hebap7[512] }. Entry 0 is unused (hebap 0 never indexes it).
pub const EAC3_MANTISSA_VQ: [[i16; 6]; 956] = [
    [7167, 4739, 1106, 4269, 10412, 4820],
    [-5702, -3187, -14483, -1392, -2027, 849],
    [633, 6199, 7009, -12779, -2306, -2636],
    [-1468, -7031, 7592, 10617, -5946, -3062],
    [-12073, 608, -7019, 590, 4000, 869],
    [6692, 15689, -6178, -9239, -74, 133],
    [1855, -989, 20596, -2920, -4475, 225],
    [-1194, -3901, -821, -6566, -875, -20298],
    [-2762, -3181, -4094, -5623, -16945, 9765],
    [1547, 6839, 1980, 20233, -1071, -4986],
    [6221, -17915, -5516, 6266, 358, 1162],
    [3753, -1066, 4283, -3227, 15928, 10186],
    [-10028, 20779, 10982, -4560, 798, -68],
    [11050, 20490, -6617, -5342, -1797, -1631],
    [3977, -542, 7118, -1166, 18844, 14678],
    [-4320, -96, -7295, -492, -22050, -4277],
    [2692, 5856, 5530, 21862, -7212, -5325],
    [-135, -23391, 962, 8115, -644, 382],
    [-1563, 3400, -3299, 4693, -6892, 22398],
    [3535, 3030, 7296, 6214, 20476, -12099],
    [57, -6823, 1848, -22349, -5919, 6823],
    [-821, -3655, -387, -6253, -1735, -22373],
    [-6046, 1586, -18890, -14392, 9214, 705],
    [-5716, 264, -17964, 14618, 7921, -337],
    [-110, 108, 8, 74, -89, -50],
    [6612, -1517, 21687, -1658, -7949, -246],
    [21667, -6335, -8290, -101, -1349, -22],
    [-22003, -6476, 7974, 648, 2054, -331],
    [6636, -4593, 14173, -17297, -16523, 864],
    [3658, 22540, 104, -1763, -84, 6],
    [21580, -17815, -7282, -1575, -2078, -320],
    [-2233, 10017, -2728, 14938, -13640, -17659],
    [-1564, -17738, -19161, 13735, 2757, 2951],
    [4520, 5510, 7393, 10799, 19231, -13770],
    [399, 2976, -1099, 5013, -1159, 22095],
    [3624, -2359, 4680, -2238, 22702, 3765],
    [-4201, -8285, -6810, -12390, -18414, 15382],
    [-5198, -6869, -10047, -8364, -16022, -20562],
    [-142, -22671, -368, 4391, -464, -13],
    [814, -1118, -1089, -22019, 74, 1553],
    [-1618, 19222, -17642, -13490, 842, -2309],
    [4689, 16490, 20813, -15387, -4164, -3968],
    [-3308, 11214, -13542, 13599, -19473, 13770],
    [1817, 854, 21225, -966, -1643, -268],
    [-2587, -107, -20154, 376, 1174, -304],
    [-2919, 453, -5390, 750, -22034, -978],
    [-19012, 16839, 10000, -3580, 2211, 1459],
    [1363, -2658, -33, -4067, 1165, -21985],
    [-8592, -2760, -17520, -15985, 14897, 1323],
    [652, -9331, 3253, -14622, 12181, 19692],
    [-6361, 5773, -15395, 17291, 16590, -2922],
    [-661, -601, 1609, 22610, 992, -1045],
    [4961, 9107, 11225, 7829, 16320, 18627],
    [-21872, -1433, 138, 1470, -1891, -196],
    [-19499, -18203, 11056, -516, 2543, -2249],
    [-1196, -17574, 20150, 11462, -401, 2619],
    [4638, -8154, 11891, -15759, 17615, -14955],
    [-83, 278, 323, 55, -154, 232],
    [7788, 1462, 18395, 15296, -15763, -1131],
    [0, 0, 0, 0, 0, 0],
    [-3394, -19730, 2963, 9590, 4660, 19673],
    [-15665, -6405, 17671, 3860, -8232, -19429],
    [4467, 412, -17873, -8037, 691, -17307],
    [3580, 2363, 6886, 3763, 6379, -20522],
    [-17230, -14133, -1396, -23939, 8373, -12537],
    [-8073, -21469, -15638, 3214, 8105, -5965],
    [4343, 5169, 2683, -16822, -5146, -16558],
    [6348, -10668, 12995, -25500, -22090, 4091],
    [-2880, -8366, -5968, -17158, -2638, 23132],
    [-5095, -14281, -22371, 21741, 3689, 2961],
    [-2443, -17739, 25155, 2707, 1594, 7],
    [-18379, 9010, 4270, 731, -426, -640],
    [-23695, 24732, 5642, 612, -308, -964],
    [-767, 1268, 225, 1635, 173, 916],
    [5455, 6493, 4902, 10560, 23041, -17140],
    [17219, -21054, -18716, 4936, -3420, 3357],
    [-1390, 15488, -21946, -14611, 1339, 542],
    [-6866, -2254, -12070, -3075, -19981, -20622],
    [-1803, 11775, 1343, 8917, 693, 24497],
    [-21610, 9462, 4681, 9254, -7815, 15904],
    [-5559, -3018, -9169, -1347, -22547, 12868],
    [-366, 5076, -1727, 20427, -283, -2923],
    [-1886, -6313, -939, -2081, -1399, 3513],
    [-3161, -537, -5075, 11268, 19396, 989],
    [2345, 4153, 5769, -4273, 233, -399],
    [-21894, -1138, -16474, 5902, 5488, -3211],
    [10007, -12530, 18829, 20932, -1158, 1790],
    [-1165, 5014, -1199, 6415, -8418, -21038],
    [1892, -3534, 3815, -5846, 16427, 20288],
    [-2664, -11627, -4147, -18311, -22710, 14848],
    [17256, 10419, 7764, 12040, 18956, 2525],
    [-21419, -18685, -10897, 4368, -7051, 4539],
    [-1574, 2050, 5760, 24756, 15983, 17678],
    [-538, -22867, 11067, 10301, 385, 528],
    [-8465, -3025, -16357, -23237, 16491, 3654],
    [5840, 575, 11890, 1947, 25157, 6653],
    [6625, -3516, -1964, 3850, -390, -116],
    [18005, 20900, 14323, -7621, -10922, 11802],
    [-4857, -2932, -13334, -7815, 21622, 2267],
    [-579, -9431, -748, -21321, 12367, 8265],
    [-8317, 1375, -17847, 2921, 9062, 22046],
    [18398, 8635, -1503, -2418, -18295, -14734],
    [-2987, 15129, -3331, 22300, 13878, -13639],
    [5874, -19026, 15587, 11350, -20738, 1971],
    [1581, -6955, -21440, 2455, 65, 414],
    [515, -4468, -665, -4672, 125, -19222],
    [21495, -20301, -1872, -1926, -211, -1022],
    [5189, -12250, -1775, -23550, -4546, 5813],
    [321, -6331, 14646, 6975, -1773, 867],
    [-13814, 3180, 7927, 444, 19552, 3146],
    [-6660, 12252, -1972, 17408, -24280, -12956],
    [-745, 14356, -1107, 23742, -9631, -18344],
    [18284, -7909, -7531, 19118, 7721, -12659],
    [1926, 15101, -12848, 2153, 21631, 1864],
    [-2130, 23416, 17056, -15597, -1544, 87],
    [8314, -11824, 14581, -20591, 7891, -2099],
    [19600, 22814, -17304, -2040, 285, -3863],
    [-8214, -18322, 10724, -13744, -13469, -1666],
    [14351, 4880, -20034, 964, -4221, -180],
    [-24598, -16635, 19724, 5925, 4777, 4414],
    [-2495, 23493, -16141, 2918, -1038, -2010],
    [18974, -2540, 13343, 1405, -6194, -1136],
    [2489, 13670, 22638, -7311, -129, -2792],
    [-13962, 16775, 23012, 728, 3397, 162],
    [3038, 993, 8774, -21969, -6609, 910],
    [-12444, -22386, -2626, -5295, 19520, 9872],
    [-1911, -18274, -18506, -14962, 4760, 7119],
    [8298, -2978, 25886, 7660, -7897, 1020],
    [6132, 15127, 18757, -24370, -6529, -6627],
    [7924, 12125, -9459, -23962, 5502, 937],
    [-17056, -5373, 2522, 327, 1129, -390],
    [15774, 19955, -10380, 11172, -3107, 14853],
    [-11904, -8091, -17928, -22287, -17237, -6803],
    [-12862, -2172, -6509, 5927, 12458, -22355],
    [-497, 322, 1038, -6643, -5404, 20311],
    [1083, -22984, -8494, 12130, -762, 2623],
    [5067, 19712, -1901, -30, -325, 85],
    [987, -5830, 4212, -9030, 9121, -25038],
    [-7868, 7284, -12292, 12914, -21592, 20941],
    [-1630, -7694, -2187, -8525, -5604, -25196],
    [-6668, 388, -22535, 1526, 9082, 193],
    [-7867, -22308, 5163, 362, 944, -259],
    [3824, -11850, 7591, -23176, 25342, 23771],
    [-10504, 4123, -21111, 21173, 22439, -838],
    [-4723, 21795, 6184, -122, 1642, -717],
    [24504, 19887, -2043, 986, 7, -55],
    [-27313, -135, 2437, 259, 89, 307],
    [24446, -3873, -5391, -820, -2387, 361],
    [5529, 5784, 18682, 242, -21896, -4003],
    [22304, 4483, 722, -12242, 7570, 15448],
    [8673, 3009, 20437, 21108, -21100, -3080],
    [-1132, 2705, -1825, 5420, -785, 18532],
    [16932, -13517, -16509, -14858, -20327, -14221],
    [2219, 1380, 21474, -1128, 327, 83],
    [-2177, 21517, -3856, -14180, -204, -2191],
    [953, -9426, 15874, -10710, -3231, 21030],
    [-421, -1377, 640, -8239, -20976, 2174],
    [4309, 18514, -9100, -18319, -15518, 3704],
    [-5943, 449, -8387, 1075, -22210, -4992],
    [2953, 12788, 18285, 1430, 14937, 21731],
    [-2913, 401, -4739, -20105, 1699, -1147],
    [3449, 5241, 8853, 22134, -7547, 1451],
    [-2154, 8584, 18120, -15614, 19319, -5991],
    [3501, 2841, 5897, 6397, 8630, 23018],
    [2467, 2956, 379, 5703, -22047, -2189],
    [-16963, -594, 18822, -5295, 1640, 774],
    [2896, -1424, 3586, -2292, 19910, -1822],
    [-18575, 21219, -14001, -12573, 16466, 635],
    [-1998, -19314, -16527, 12208, -16576, -7854],
    [-9674, 1012, -21645, 2883, -12712, 2321],
    [-1005, 471, -3629, 8045, -11087, 25533],
    [4141, -21472, -2673, 756, -663, -523],
    [6490, 8531, 19289, 18949, 6092, -9347],
    [16965, 24599, 14024, 10072, -536, -10438],
    [-8147, 2145, -23028, -17073, 5451, -4401],
    [-14873, 20520, -18303, -9717, -11885, -17831],
    [-2290, -14120, 2070, 22467, 1671, 725],
    [-8538, 14629, 3521, -20577, 6673, 8200],
    [20248, 4410, -1366, -585, 1229, -2449],
    [7467, -7148, 13667, -8246, 22392, -17320],
    [-1932, 3875, -9064, -3812, 958, 265],
    [-4399, 2959, -15911, 19598, 4954, -1105],
    [18009, -9923, -18137, -3862, 11178, 5821],
    [-14596, -1227, 9660, 21619, 11228, -11721],
    [-721, -1700, 109, -2142, 61, -6772],
    [-24619, -22520, 5608, -1957, -1761, -1012],
    [-23728, -4451, -2688, -14679, -4266, 9919],
    [8495, -894, 20438, -13820, -17267, 139],
    [10154, 7365, 16861, 18681, -22893, -3636],
    [-2619, -3788, -5529, -5192, -9009, -20298],
    [-5583, -22800, 21297, 7012, 745, 720],
    [428, -1459, 109, -3082, 361, -8403],
    [8161, 22401, 241, 1755, -874, -2824],
    [1140, 12643, 2306, 22263, -25146, -17557],
    [-2609, 3379, 10337, -19730, -15468, -23944],
    [-4040, -12796, -25772, 13096, 3905, 1315],
    [4624, -23799, 13608, 25317, -1175, 2173],
    [-97, 13747, -5122, 23255, 4214, -22145],
    [6878, -322, 18264, -854, -11916, -733],
    [17280, -12669, -9693, 23563, -16240, -1309],
    [5802, -4968, 19526, -21194, -24622, -183],
    [5851, -16137, 15229, -9496, -1538, 377],
    [14096, 25057, 13419, 8290, 23320, 16818],
    [-7261, 118, -15867, 19097, 9781, -277],
    [-4288, 21589, -13288, -16259, 16633, -4862],
    [4909, -19217, 23411, 14705, -722, 125],
    [19462, -4732, -1928, -11527, 20770, 5425],
    [-27562, -2881, -4331, 384, -2103, 1367],
    [-266, -9175, 5441, 26333, -1924, 4221],
    [-2970, -20170, -21816, 5450, -7426, 5344],
    [-221, -6696, 603, -9140, 1308, -27506],
    [9621, -8380, -1967, 9403, -1651, 22817],
    [7566, -5250, -4165, 1385, -990, 560],
    [-1262, 24738, -19057, 10741, 7585, -7098],
    [451, 20130, -9949, -6015, -2188, -1458],
    [22249, 9380, 9096, 10959, -2365, -3724],
    [18668, -650, -1234, 11092, 7678, 5969],
    [19207, -1485, -1076, -731, -684, 43],
    [-4973, 13430, 20139, 60, 476, -935],
    [-20029, 8710, 2499, 1016, -1158, 335],
    [-26413, 18598, -2201, -669, 3409, 793],
    [-4726, 8875, -24607, -9646, 3643, -283],
    [13303, -21404, -3691, -1184, -1970, 1612],
    [173, 60, 919, 1229, 6942, -665],
    [16377, 16991, 5341, -14015, -2304, -20390],
    [25334, -10609, 11947, -7653, -6363, 14058],
    [23929, -13259, -7226, -937, 234, -187],
    [6311, -1877, 12506, -1879, 18751, -23341],
    [621, 6445, 3354, -24274, 8406, 5315],
    [-3297, -5034, -4704, -5080, -25730, 5347],
    [-1275, -13295, -965, -23318, 1214, 26259],
    [-6252, 10035, -20105, 15301, -16073, 5136],
    [9562, -3911, -19510, 4745, 22270, -4171],
    [7978, -19600, 14024, -5745, -20855, 8939],
    [7, -4039, 991, -6065, 52, -19423],
    [3485, 2969, 7732, 7786, 25312, 6206],
    [-959, -12812, -1840, -22743, 7324, 10830],
    [-4686, 1678, -10172, -5205, 4294, -1271],
    [3889, 1302, 7450, 638, 20374, -3133],
    [-12496, -9123, 18463, -12343, -7238, 18552],
    [-6185, 8649, -6903, -895, 17109, 16604],
    [-9896, 28579, 2845, 1640, 2925, -298],
    [14968, -25988, 14878, -24012, 1815, -6474],
    [26107, 5166, 21225, 15873, 21617, 14825],
    [-21684, 16438, 20504, -14346, -7114, -4162],
    [28647, 90, -1572, 789, -902, -75],
    [-1479, 2471, -4061, 3612, -2240, 10914],
    [8616, 17491, 17255, -17456, 17022, -16357],
    [-20722, -18597, 25274, 17720, -3573, 1695],
    [-997, 6129, -6303, 11250, -11359, -19739],
    [-74, -4001, -1584, 13384, 162, -144],
    [-529, 21068, 7923, -11396, 422, -26],
    [7102, -13531, -20055, 2629, -178, -429],
    [9201, 1368, -22238, 2623, -20499, 24889],
    [-432, 6675, -266, 8723, 80, 28024],
    [19493, -3108, -9261, 1910, -21777, 5345],
    [14079, -11489, 12604, 6079, 19877, 1315],
    [10947, 9837, -18612, 15742, 4792, 605],
    [-1777, 3758, -4087, 21696, 6024, -576],
    [3567, -3578, 16379, 2680, -1752, 716],
    [-5049, -1399, -4550, -652, -17721, -3366],
    [-3635, -4372, -6522, -22152, 7382, 1458],
    [12242, 19190, 5646, -7815, -20289, 21344],
    [-7508, 19952, 23542, -9753, 5669, -1990],
    [-2275, 15438, 10907, -17879, 6497, 13582],
    [-15894, -15646, -4716, 6019, 24250, -6179],
    [-2049, -6856, -1208, 918, 17735, -69],
    [-3721, 9099, -16065, -23621, 5981, -2344],
    [7862, -8918, 24033, 25508, -11033, -741],
    [-12588, 19468, 14649, 15451, -21226, 1171],
    [2102, 1147, 2789, 4096, 2179, 8750],
    [-18214, -17758, -10366, -5203, -1066, -3541],
    [-2819, -19958, -11921, 6032, 8315, 10374],
    [-9078, -2100, 19431, -17, 732, -689],
    [-14512, -19224, -7095, 18727, 1870, 22906],
    [3912, 659, 25597, -4006, 9619, 877],
    [2616, 22695, -5770, 17920, 3812, 20220],
    [2561, 26847, -5245, -10908, 2256, -517],
    [-4974, 198, -21983, -3608, 22174, -18924],
    [21308, -1211, 19144, 16691, -1588, 11390],
    [-1790, 3959, -3488, 7003, -7107, 20877],
    [-6108, -17955, -18722, 24763, 16508, 3211],
    [20462, -24987, -20361, 4484, -5111, -478],
    [-6378, -1998, -10229, -561, -22039, -22339],
    [3047, -18850, 7586, 14743, -19862, 6351],
    [-5047, 1405, -9672, 1055, -21881, 11170],
    [3481, -9699, 6526, -16655, 22813, 21907],
    [-18570, 17501, 14664, 1291, 5026, 19676],
    [16134, -19810, -16956, -17939, -16933, 5800],
    [-8224, 4908, 8935, 2272, -1140, -23217],
    [1572, 2753, -1598, 2143, -3346, -21926],
    [-9832, -1060, -27818, 1214, 7289, 150],
    [98, 1538, 535, 17429, -23198, -901],
    [21340, -20146, 3297, -1744, -8207, -21462],
    [-4166, -4633, -17902, 5478, 1285, 136],
    [18713, 21003, 24818, 11421, 1282, -4618],
    [-3535, 7636, -265, 2141, -829, -2035],
    [-3184, 19713, 2775, -2, 1090, 104],
    [-6771, -20185, 2938, -2125, -36, 1268],
    [9560, 9430, 9586, 22100, 13827, 6296],
    [-535, -20018, 4276, -1868, -448, -17183],
    [-24352, 14244, -13647, -21040, 2271, 11555],
    [-2646, 15437, -4589, 18638, -4299, -622],
    [-20064, 4169, 18115, -1404, 13722, -1825],
    [-16359, 9080, 744, 22021, 125, 10794],
    [9644, -14607, -18479, -14714, 11174, -20754],
    [-326, -23762, 6144, 7909, 602, 1540],
    [-6650, 6634, -12683, 21396, 20785, -6839],
    [4252, -21043, 5628, 18687, 23860, 8328],
    [17986, 5704, -5245, -18093, -555, 3219],
    [6091, 14232, -5117, -17456, -19452, -11649],
    [-21586, 11302, 15434, 25590, 6777, -26683],
    [21355, -8244, 5877, -3540, 6079, -2567],
    [2603, -2455, 5421, -12286, -19100, 5574],
    [-1721, -26393, -23664, 22904, -349, 3787],
    [2189, -1203, 5340, 3249, -22617, 104],
    [-1664, -11020, -2857, -20723, -24049, 19900],
    [22873, -7345, -18481, -14616, -8400, -12965],
    [3777, 3958, 8239, 20494, -6991, -1201],
    [-160, -1613, -793, -8681, 573, 776],
    [4297, -3786, 20373, 6082, -5321, -18400],
    [18745, 2463, 12546, -7749, -7734, -2183],
    [11074, -4720, 22119, 1825, -24351, 4080],
    [1503, -19178, -1569, 13, -313, 375],
    [318, -575, 2544, 178, 102, 40],
    [-15996, -26897, 5008, 3320, 686, 1159],
    [25755, 26886, 574, -5930, -3916, 1407],
    [-9148, -7665, -2875, -8384, -18663, 26400],
    [-7445, -18040, -18396, 8802, -2252, -21886],
    [7851, 11773, 27485, -12847, -1410, 19590],
    [2240, 5947, 11247, 15980, -6499, 24280],
    [21673, -18515, 9771, 6550, -2730, 334],
    [-4149, 1576, -11010, 89, -24429, -5710],
    [7720, 1478, 21412, -25025, -8385, 9],
    [-2448, 10218, -12756, -16079, 1161, -21284],
    [-8757, -14429, -22918, -14812, 2629, 13844],
    [-7252, 2843, -9639, 2882, -14625, 24497],
    [-674, -6530, 414, -23333, -21343, 454],
    [2104, -6312, 10887, 18087, -1199, 175],
    [-493, -562, -2739, 118, -1074, 93],
    [-10011, -4075, -28071, 22180, 15077, -636],
    [-4637, -16408, -9003, -20418, -11608, -20932],
    [4815, 15892, 24238, -13634, -3074, -1059],
    [-6724, 4610, -18772, -15283, -16685, 23988],
    [15349, -674, -3682, 21679, 4475, -12088],
    [4756, 2593, 5354, 6001, 15063, 26490],
    [-23815, -17251, 6944, 378, 694, 670],
    [23392, -8839, -14713, 7544, -876, 11088],
    [3640, 3336, 22593, -3495, -2328, -113],
    [284, 6914, 3097, 10171, 6638, -18621],
    [2472, 5976, 11054, -11936, -603, -663],
    [16175, 16441, 13164, -4043, 4667, 7431],
    [19338, 15534, -6533, 1681, -4857, 17048],
    [17027, 532, -19064, -1441, -5130, 1085],
    [-12617, -17609, 2062, -25332, 19009, -16121],
    [10056, -21000, -13634, -2949, 15367, 19934],
    [-648, -1605, 10046, -1592, 13296, 19808],
    [-1054, 10744, 538, 24938, 9630, -9052],
    [-10099, 3042, -25076, -24052, 13971, 100],
    [6547, 6907, 7031, 10348, 23775, -17886],
    [-22793, -1984, -1393, -3330, 9267, 14317],
    [-14346, -3967, 3042, 16254, -17303, 9646],
    [-21393, 23628, 16773, 716, 2663, 114],
    [-19016, -3038, 1574, -245, 1463, -793],
    [22410, 23441, -14637, -530, 17310, 13617],
    [-11582, 7935, -13954, 23465, -24628, 26550],
    [-1045, 3679, -2218, 10572, 20999, -3702],
    [-15513, 197, 16718, -24603, 4945, 5],
    [10781, 4335, 26790, -9059, -16152, -2840],
    [16075, -24100, -3933, -6833, 12645, -7029],
    [2096, -25572, -8370, 6814, 11, 1178],
    [-11848, -583, -8889, -20543, -10471, -380],
    [-2487, 24777, -21639, -19341, 1660, -732],
    [2313, 13679, 4085, 24549, 24691, -21179],
    [-2366, -504, -4130, -10570, 23668, 1961],
    [20379, 17809, -9506, 3733, -18954, -6292],
    [-3856, 16802, -929, -20310, -17739, 6797],
    [12431, 6078, -11272, -14450, 6913, 23476],
    [7636, -1655, 23017, 10719, -8292, 838],
    [-8559, -1235, -18096, 3897, 16093, 1490],
    [-3586, 8276, 15165, -3791, -21149, 1741],
    [-4497, 21739, 2366, -278, -4792, 15549],
    [-23122, -13708, 7668, 16232, 24120, 15025],
    [-20043, 12821, -20160, 16691, -11655, -16081],
    [-12601, 20239, 3496, -2549, -6745, -11850],
    [4441, 7812, 20783, 17080, 11523, -9643],
    [24766, 8494, -23298, -3262, 11101, -7120],
    [-10107, -7623, -22152, -18303, 26645, 9550],
    [-25549, 477, 7874, -1538, 1123, -168],
    [470, 9834, -347, 23945, -10381, -9467],
    [-4096, -9702, -6856, -21544, 20845, 7174],
    [5370, 9748, -23765, -1190, 512, -1538],
    [-1006, -10046, -12649, 19234, -1790, -890],
    [15108, 23620, -15646, -2522, -1203, -1325],
    [-7406, -2605, 1095, -247, -473, 177],
    [8089, 4, 12424, -22284, 10405, -7728],
    [22196, 10775, -5043, 690, 534, -212],
    [-3153, -1418, -16835, 18426, 15821, 22956],
    [5681, -2229, 3196, -3414, -21817, -14807],
    [19, 787, 1032, 170, -8295, -645],
    [-882, -2319, -27105, 432, -4392, 1499],
    [-1354, -11819, -76, -20380, -10293, 11328],
    [211, -4753, -4675, -6933, -13538, 14479],
    [6043, 5260, -459, -462, 143, -65],
    [-2572, 7256, -3317, 9212, -23184, -9990],
    [-24882, -9532, 18874, 6101, 2429, -14482],
    [8314, 2277, 14192, 3512, 25881, 22000],
    [208, 20218, -281, -24778, -63, -1183],
    [1095, -6034, 2706, -21935, -2655, 563],
    [23, -5930, 243, -8989, 5345, 20558],
    [-15466, 12699, 4160, 11087, 20621, -10416],
    [20995, -85, -8468, 194, 1003, -9515],
    [-19637, -3335, -14081, 3574, -23381, -667],
    [-2076, 3489, -3192, -19367, 539, -1530],
    [7352, -15213, 22596, 19369, 1043, 16627],
    [-1872, -413, 1235, -5276, -3550, 21903],
    [7931, -2008, 16968, -6799, 29393, -2475],
    [-13589, 8389, -23636, -22091, -14178, -14297],
    [-11575, -20090, 16056, -1848, 15721, 4500],
    [3849, -16581, 20161, -21155, 7778, 11864],
    [-6547, -1273, -18837, -11218, 11636, 1044],
    [2528, -6691, -17917, -11362, -4894, -1008],
    [1241, 4260, 2319, 6111, 3485, 20209],
    [3014, -3048, 5316, -4539, 20831, 8702],
    [-1790, -14683, 278, 13956, -10065, -10547],
    [-22732, -7957, -1154, 13821, -1484, -1247],
    [-7317, -615, 13094, 18927, 9897, 1452],
    [2552, -2338, 3424, -4630, 11124, -19584],
    [-11125, -20553, -10855, -10783, -20767, 6833],
    [984, -15095, 5775, 25125, 5377, -19799],
    [517, 13272, -7458, -1711, 20612, -6013],
    [-21417, 13251, -20795, 13449, 17281, 13104],
    [-15811, -16248, 23093, -4037, -8195, 871],
    [582, 12571, -21129, -14766, -9187, 5685],
    [4318, -1776, 11425, -17763, -9921, 577],
    [6013, 16830, 17655, -25766, -4400, -3550],
    [-13744, -16541, 3636, -3330, -21091, -15886],
    [6565, -11147, 8649, -13114, 23345, -13565],
    [-2542, -9046, -7558, 29240, 3701, -383],
    [-10612, 24995, 1893, -8210, 20920, -16210],
    [5276, 16726, 10659, 19940, -4799, -19324],
    [-532, -9300, 27856, 4965, -241, 536],
    [-765, -20706, -3412, 18870, 2765, 1420],
    [-3059, 2708, -19022, -331, 3537, 116],
    [-21173, 21893, 10390, 13646, 10718, -9177],
    [-22519, -8193, 18328, -6629, 25518, -10848],
    [6800, -13758, -13278, 22418, 14667, -20938],
    [2347, 10516, 1125, -3455, 5569, 27136],
    [-6617, 11851, -24524, 22937, 20362, -6019],
    [-21768, 10681, -19615, -15021, -8478, -2081],
    [-2745, 8684, -4895, 27739, 7554, -11961],
    [-1020, 2460, -954, 4754, -627, -16368],
    [-19702, 23097, 75, -13684, -2644, 2108],
    [4049, -2872, 5851, -4459, 22150, 12560],
    [-21304, -17129, -730, 7419, -11658, -10523],
    [11332, 1792, 26666, 23518, -19561, -491],
    [-17827, -16777, -13606, -14389, -22029, -2464],
    [1091, -5967, -7975, -16977, -20432, -21931],
    [18388, -1103, 1933, 13342, -17463, 18114],
    [22646, 17345, -9966, 17919, 18274, 698],
    [1484, 20297, -5754, -26515, 4941, -22263],
    [-2603, 4587, -5842, 18464, 8767, -2568],
    [-2797, -1602, 21713, 3099, -25683, 3224],
    [-19027, 4693, -5007, 6060, 1972, -15095],
    [-2189, 9516, -530, 20669, -4662, -8301],
    [-22325, -8887, 2529, -11352, 5476, 998],
    [22100, -5052, 1651, -2657, 4615, 2319],
    [20855, -3078, -3330, 4105, 13470, 3069],
    [85, 17289, 10264, -14752, 214, 90],
    [-26365, -18849, -19352, 19244, -10218, 9909],
    [-9739, 20497, -6579, -6983, 2891, -738],
    [20575, -15860, -22913, 6870, 76, 327],
    [8744, -12877, -22945, -2372, -19424, -9771],
    [-12886, 16183, 21084, 3821, 749, -13792],
    [-15995, 18399, 2391, -17661, 19484, -6018],
    [1423, 11734, 4051, 19290, 6857, -19681],
    [-5200, 9766, 18246, 2463, 18764, -4852],
    [-597, 19498, 1323, -9096, -308, -1104],
    [-3099, -25731, -15665, 25332, 4634, 2635],
    [19623, -2384, -7913, 11796, -9333, -14084],
    [2642, 26453, -21091, -10354, -1693, -1711],
    [22031, 21625, 11580, -22915, -4141, 129],
    [-6122, 3542, 915, -261, -17, -383],
    [1696, 6704, -1425, 20838, 857, -4416],
    [1423, -15280, -8550, -9667, 5210, 5687],
    [-4520, -613, -11683, 5618, 4230, 619],
    [937, -4963, -14102, -17104, -6906, -5952],
    [-15068, -481, -7237, -14894, 18876, 21673],
    [-25658, 2910, 1143, -327, -458, -995],
    [-9656, -819, -24900, 2804, 20225, 1083],
    [-1111, -3682, -1788, -19492, 966, 821],
    [7293, -21759, 10790, -7059, -23293, -1723],
    [-282, -11093, 170, -20950, -28926, 12615],
    [17938, 3713, -1563, 885, 5, 564],
    [6116, 22696, 2242, -6951, 9975, -6132],
    [4338, 26808, -3705, 1976, -1079, -2570],
    [-661, -7901, -2668, -15194, 17722, 4375],
    [-4174, -11053, 717, -22506, 1562, 12252],
    [-6405, 18334, 6103, 6983, 5956, 18195],
    [9851, 5370, 23604, -6861, -6569, -62],
    [21964, 13359, -683, 3785, 2168, 209],
    [-3569, -1127, -19724, -1544, 1308, -803],
    [-3083, 16049, -13791, -3077, 4294, 23713],
    [-9999, 9943, -15872, 12934, -23631, 21699],
    [9722, 22837, 12192, 15091, 5533, 4837],
    [2243, 2099, 1243, 4089, 4748, 12956],
    [4007, -2468, 3353, -3092, 8843, 17024],
    [4330, 6127, 5549, 9249, 11226, 28592],
    [-9586, -8825, 236, 1009, 455, -964],
    [6829, 19290, -1018, 200, 1821, 578],
    [5196, 957, 10372, 3330, -12800, -127],
    [-3022, -8193, -14557, 22061, 5920, 1053],
    [10982, 25942, -24546, -23278, -11905, -6789],
    [22667, -11010, 5736, 2567, 23705, -10253],
    [-3343, -4233, -5458, 20667, -10843, -3605],
    [-4131, -3612, 4575, -829, -350, -847],
    [-3303, 3451, -7398, -11604, 3023, 455],
    [3200, -9547, 3202, -22893, 11184, -26466],
    [-14093, -4117, 15382, 14295, -10915, -20377],
    [3807, -11016, 22052, 14370, -15328, -7733],
    [-6291, -17719, -1560, 12048, -19805, -443],
    [-6147, -4234, -160, 8363, 22638, 11911],
    [19197, 1175, 7422, -9875, -4136, 4704],
    [-72, -7652, -112, -11955, -3230, 27175],
    [3274, 5963, 7501, -17019, 866, -25452],
    [737, 1861, 1833, 2022, 2384, 4755],
    [-5217, 7512, 3323, 2715, 3065, -1606],
    [4247, 565, 5629, 2497, 18019, -4920],
    [-2833, -17920, -8062, 15738, -1018, 2136],
    [3050, -19483, 16930, 29835, -10222, 15153],
    [-11346, 118, -25796, -13761, 15320, -468],
    [-4824, 4960, -4263, 1575, -10593, 19561],
    [-8203, -1409, -763, -1139, -607, 1408],
    [-2203, -11415, 2021, -6388, -2600, 711],
    [-413, -2511, -216, -3519, -28267, 1719],
    [-14446, 17050, 13917, 13499, -25762, -16121],
    [19228, 7341, -12301, 682, -3791, -199],
    [-4193, 20746, -15651, 11349, 5860, -824],
    [-21490, -3546, -3, -1705, -3959, 9213],
    [15445, -1876, 2012, -19627, 16228, -4845],
    [-2867, -3733, -7354, -175, -20119, 11174],
    [-3571, -24587, 19700, 6654, 979, -654],
    [21820, -7430, -6639, -10767, -8362, 15543],
    [14827, 17977, -7204, -3409, 1906, -17288],
    [3525, -3947, -1415, -2798, 17648, 2082],
    [-6580, -15255, -17913, 1337, 15338, 21158],
    [6210, 9698, 15155, -24666, -22507, -3999],
    [-1740, -593, 1095, -7779, 25058, 5601],
    [21415, -432, -1658, -6898, -1438, -14454],
    [-6943, 700, -12139, -745, -24187, 22466],
    [6287, 3283, 11006, 3844, 19184, 14781],
    [-22502, 15274, 5443, -2808, -970, -3343],
    [3257, -3708, 4744, -8301, 22814, -10208],
    [24346, -20970, 19846, 987, -11958, -6277],
    [3906, -19701, 13060, -1609, 18641, 7466],
    [-26409, -22549, 16305, 2014, 10975, 18032],
    [-7039, 4655, -14818, 18739, 15789, 1296],
    [9310, -1681, 14667, -3326, 26535, -11853],
    [5728, 5917, 13400, 10020, -2236, -24704],
    [1741, -6727, 12695, -22009, 4080, 5450],
    [-2621, 9393, 21143, -25938, -3162, -2529],
    [20672, 18894, -13939, 6990, -8260, 15811],
    [-23818, 11183, -13639, 11868, 16045, 2630],
    [18361, -10220, 829, 856, -1010, 157],
    [14400, -4678, 5153, -13290, -27434, -11028],
    [21613, 11256, 17453, 7604, 13130, -484],
    [7, 1236, 573, 4214, 5576, -3081],
    [916, -9092, 1285, -8958, 1185, -28699],
    [21587, 23695, 19116, -2885, -14282, -8438],
    [23414, -6161, 12978, 3061, -9351, 2236],
    [-3070, -7344, -20140, 5788, 582, -551],
    [-3993, 315, -7773, 8224, -28082, -12465],
    [13766, -15357, 19205, -20624, 13043, -19247],
    [3777, -177, 8029, -1001, 17812, 5162],
    [-7308, -4327, -18096, -620, -1350, 14932],
    [14756, -1221, -12819, -14922, -547, 27125],
    [2234, 1708, 2764, 5416, 7986, -25163],
    [2873, 3636, 3992, 5344, 10142, 21259],
    [1158, 5379, 508, -10514, 290, -1615],
    [1114, 24789, 16575, -25168, -298, -2832],
    [-1107, -6144, -1918, -7791, -2971, -23276],
    [4016, 10793, 17317, -4342, -20982, -3383],
    [-4494, -207, -9951, -3575, 7947, 1154],
    [-7576, 8117, -14047, 16982, -26457, -27540],
    [-15164, 16096, -16844, -8886, -23720, 15906],
    [24922, 5680, -1874, 420, 132, 117],
    [-506, -19310, -198, 412, -311, 752],
    [-1906, 3981, -7688, 16566, -19291, -14722],
    [-399, -729, -3807, -4196, -12395, 7639],
    [3368, 2330, 9092, 23686, -10290, -1705],
    [-3148, 2596, -7986, 14602, -4807, 16627],
    [8057, 1481, 49, 17205, 24869, 7474],
    [-19304, -513, 11905, 2346, 5588, 3365],
    [-5063, -21812, 11370, 10896, 4881, 261],
    [4794, 20577, 5109, -6025, -8049, -1521],
    [8125, -14756, 20639, -14918, 23941, -3650],
    [12451, 1381, 3613, 8687, -24002, 4848],
    [6726, 10643, 10086, 25217, -25159, -1065],
    [6561, 13977, 2911, 21737, 16465, -26050],
    [-1776, 2575, -19606, -16800, 3032, 6679],
    [15012, -17910, -8438, -21554, -27111, 11808],
    [3448, -924, -15913, -1135, 5126, -20613],
    [7720, 2226, 17463, 5434, 28942, 17552],
    [1246, 15614, -11743, 24618, -17539, 3272],
    [3215, 17950, 2783, -722, -22672, 5979],
    [-5678, -3184, -26087, 26034, 6583, 3302],
    [20310, -3555, -2715, -444, -1487, 1526],
    [-20640, -21970, -12207, -25793, 8863, -1036],
    [17888, 570, -16102, 8329, -2553, 15275],
    [-2677, 9950, -1879, 16477, -12762, -29007],
    [-120, -2221, 219, 97, 365, 35],
    [1270, -718, 1480, -2689, 1930, -7527],
    [1896, 8750, 1906, 18235, -12692, -6174],
    [-3733, 13713, -9882, -15960, -1376, -7146],
    [-10600, 8496, 15967, -8792, 7532, 20439],
    [3041, -13457, 1032, -26952, 5787, 24984],
    [-4590, -8220, -9322, -6112, -17243, 25745],
    [-17808, 6970, 3752, 626, -114, 2178],
    [4449, -4862, 7054, -5404, 4738, -2827],
    [4922, -651, 18939, -9866, 848, 1886],
    [-336, -5410, 7234, 20444, -9583, -600],
    [781, -19474, -12648, 6634, 1414, 450],
    [-3399, -16770, 11107, 13200, -5498, 21663],
    [-3265, 4859, -5961, 7530, -10837, 28086],
    [10350, -12901, 25699, 25640, -639, 351],
    [1163, 18763, -5466, -15087, -145, -1377],
    [-14477, 27229, -31383, -32653, 21439, -2894],
    [15420, 18823, 22128, 19398, 22583, 13587],
    [-10674, 10710, 5089, -4756, 909, -20760],
    [-12948, -20660, 7410, 2722, 3427, 11585],
    [-1105, 18374, 19731, -9650, 22442, 19634],
    [-296, -6798, -14677, 21603, 19796, 21399],
    [-19350, -7501, 25446, 13144, 8588, -25298],
    [3092, -10618, 20896, 9249, -3326, 1796],
    [-811, 1449, 3106, 4748, 12073, -14262],
    [-20720, 14275, -4332, -25838, -5781, -21149],
    [-5132, 10554, -14020, -22150, 2840, -554],
    [25533, 17648, 14886, -21074, 2459, 25142],
    [-9370, -1788, -12862, -5870, -25811, -11023],
    [6698, 819, 10313, 166, 27581, 523],
    [101, -19388, 3413, 9638, 64, 806],
    [-2742, -17931, -2576, 22818, 8553, 1126],
    [2972, 15203, 1792, 25434, -5728, -17265],
    [-1419, 1604, 4398, 11452, 1731, 23787],
    [-5136, 4625, -10653, 27981, 9897, -2510],
    [-10528, -28033, 2999, -1530, -832, -830],
    [-11133, -12511, 22206, -7243, -23578, -21698],
    [16935, -21892, 1861, -9606, 9432, 19026],
    [10277, 9516, 26815, 2010, -4943, -9080],
    [5547, -2210, 14270, -15300, -19316, 1822],
    [-4850, -783, -8959, -3076, -20056, -3197],
    [8232, -2794, -17752, 13308, 3229, -991],
    [-12237, -6581, 10315, -9552, 2260, -20648],
    [-7000, 5529, -7553, -7490, -10342, -10266],
    [3641, 19479, -5972, -19097, -18570, 12805],
    [1283, -4164, 4198, -28473, -2498, 1866],
    [16047, 26826, -13053, -6316, 985, -1597],
    [-403, 13680, 6457, 25070, 27124, -20710],
    [-18070, -1790, -24986, 5953, -954, 26600],
    [-24224, -15383, 24788, 1953, -1136, 187],
    [-2289, 12505, -20738, -904, 18324, 21258],
    [2658, -6140, 16179, 22276, -556, 2154],
    [-6087, 13950, -25682, -27713, 4049, -4795],
    [-21452, 26473, 19435, -9124, 895, 303],
    [-22200, -26177, -6026, 24729, -22926, -9030],
    [-14276, -15982, 23732, -22851, 9268, -3841],
    [29482, 21923, -6213, 1679, -2059, -1120],
    [-435, 9802, -3891, 12359, -4288, -18971],
    [19768, -86, 2467, 1990, -1021, -5354],
    [20986, -8783, -5329, -23562, -4730, 2673],
    [-5095, 5605, -4629, 19150, 26037, -12259],
    [972, 6858, 4551, 27949, -4025, -2272],
    [6075, -3260, -4989, -373, -1571, -3730],
    [-7256, -12992, -8820, -5109, 23054, 5054],
    [920, 2615, 7912, -7353, -4905, 20186],
    [-250, 5454, 3140, 6928, -18723, -2051],
    [-10299, -4372, 19608, 4879, -661, -1885],
    [14816, -8603, -19815, 6135, -21210, 14108],
    [-11945, -2223, 5018, 11892, 22741, 406],
    [-13184, -2613, -13256, -22433, -12482, -8380],
    [17066, 25267, -2273, 5056, -342, 145],
    [8401, -17683, 19112, 10615, -19453, 17083],
    [20821, -5700, 12298, -25598, 10391, 7692],
    [4550, 15779, 17338, -19379, -4768, 1206],
    [-7723, 10836, -27164, -11439, 6835, -1776],
    [2542, 3199, 4442, 17513, -3711, -914],
    [20960, -16774, -5814, 11087, -70, 22961],
    [3305, 2919, 6256, -4800, -20966, -3230],
    [5924, -16547, 2183, 2733, 3446, -23306],
    [-6061, -194, -13852, -10971, 19488, 1029],
    [4467, -5964, -19004, 1519, -359, 855],
    [-1581, -7607, 22070, -11580, -10032, 17102],
    [-12412, 2553, 4324, 22500, 5751, 12170],
    [-25127, 17996, -6384, 1180, 1182, 9622],
    [23462, -8471, -4392, -2669, 7638, -16835],
    [-5511, -2887, -10757, -20883, 7246, 1053],
    [2703, -20602, -7554, 7516, -7740, 5868],
    [20670, 21901, 457, 14969, -17657, -11921],
    [3603, -1595, -2177, -157, -43, 605],
    [2513, 8954, 10527, 22559, -16100, -16041],
    [6002, 4951, 6795, -4862, -22400, 18849],
    [7590, -1693, -24688, -3404, 14169, 1214],
    [-4398, -6663, -6870, -10083, -24596, 9253],
    [10468, 17751, -7748, 147, -6314, 4419],
    [16187, -16557, -4119, 4302, 7625, 5409],
    [3303, 2735, 7458, -19902, -2254, -3702],
    [-2077, 21609, 14870, 12545, -6081, -1764],
    [4678, 11740, 2859, 6953, 1919, -3871],
    [3522, -21853, -2469, -10453, 18893, -10742],
    [3759, -10191, -4866, -2659, -17831, -1242],
    [14991, 9351, 11870, -1573, -4848, 22549],
    [9509, -27152, 10734, 20851, -26185, -17878],
    [-7170, -1392, -19495, 12746, 8198, -1988],
    [1883, 28158, -846, -7235, 249, 233],
    [-7200, 669, -371, -2948, 23234, -5635],
    [3141, 288, 3223, -1258, -98, -27607],
    [17373, -23235, 5110, -11199, -2574, -11487],
    [-4928, 1518, -5456, 670, -18278, 1951],
    [10334, -19865, -4649, 361, -160, -923],
    [18732, 14264, -3155, -7485, -3328, 5959],
    [-3614, 21077, 7276, 3536, 8121, -1528],
    [-8422, 500, -19182, 18929, 26392, -1039],
    [15639, 25668, 8375, 1903, 1945, -11979],
    [-2716, 3389, 26850, -4587, 1803, 22],
    [1177, -655, 1233, -2128, 7844, 1767],
    [-761, 8209, -19290, -4593, 1923, -343],
    [-689, -3530, -3267, -3804, -2753, 18566],
    [-2110, 1962, -1353, 16643, 2765, -23102],
    [-433, 4905, 302, 13016, 15933, -5905],
    [3203, 4126, 11181, -5496, -2529, -1160],
    [-1091, -6469, -1415, 5682, -268, 583],
    [-9405, -19572, 6216, 1658, 993, -75],
    [-1695, -4504, -2289, -4088, -6556, -16577],
    [4760, -892, -10902, 6516, 24199, -6011],
    [-253, 1000, 63, -81, -115, -382],
    [-1333, 24224, -698, -4667, -2801, -19144],
    [-876, -28866, -21873, 12677, -6344, 3235],
    [16847, 21145, -26172, -3183, -396, 230],
    [18296, -7790, -12857, -679, -1473, 5],
    [-10488, 11429, 25805, -1122, 1401, -438],
    [3782, -7429, 26720, 17567, 19257, 12542],
    [6332, -746, 12789, 9316, -22542, -5354],
    [3418, -22728, 26978, 18303, 1076, 956],
    [-27315, -2988, 920, 235, 2233, 81],
    [6199, 5296, 16093, 14768, -8429, -1112],
    [-6432, 19244, 9921, -3253, 1278, -954],
    [24213, 2049, -22931, 2585, -2410, -4216],
    [9286, 14282, -19735, -3985, -2344, 1028],
    [-20128, 17993, -9458, 23012, -16983, 8625],
    [-6896, -20730, 3762, 17415, 22341, 19024],
    [842, 24181, 25062, -5839, -78, 937],
    [-621, 19722, -24204, -1962, -14854, -56],
    [22766, -5119, 17365, 23868, -19480, -6558],
    [-2158, 17490, -21435, 3340, -12819, -20295],
    [-9621, 17325, 715, 2265, -4123, -492],
    [9156, 12947, 27303, -21175, -6072, -9457],
    [-13164, -23269, -14006, -4184, 6978, 2],
    [938, -13381, 3520, -24297, 22902, 19589],
    [-4911, -19774, 19764, -9310, -12650, 3819],
    [-5462, -4249, -6987, -6260, -13943, -25150],
    [9341, 10369, -13862, -6704, 22556, -519],
    [6651, 18768, -4855, 12570, 14730, -10209],
    [-823, 18119, 398, -1582, -116, -363],
    [-6935, -12694, -28392, 8552, 6961, -239],
    [-2602, -4704, -1021, 2015, 5129, 23670],
    [-12559, -8190, -25028, 18544, 14179, 1663],
    [3813, 21036, -9620, -5051, -1800, -1087],
    [-22057, 16675, 14960, 9459, 2786, 16991],
    [-26040, -19318, -6414, 1104, 5798, -18039],
    [-1737, 24825, 10417, -11087, 896, -5273],
    [-1855, 11661, -2803, 24809, -21435, -19792],
    [-23473, -16729, -5782, 5643, 2636, 4940],
    [-1724, 4388, -26673, -13695, 10570, -25895],
    [15358, -19496, 26242, -18493, 1736, 8054],
    [5684, 20890, 4091, -19100, -14588, -10468],
    [17260, -16291, 14859, -17711, -19174, 12435],
    [-27185, -12573, 6743, -562, 976, -257],
    [12395, -8618, -22248, -19843, 11013, 7762],
    [3799, 11853, -27622, -8473, 1089, -1495],
    [4141, -2182, -26720, -735, -774, 1469],
    [3125, 13762, 4606, 29257, 18771, -9958],
    [-17465, -9445, -17562, -2530, -6435, -3726],
    [-1742, 4351, -6841, -19773, 9627, -10654],
    [7251, 3525, 10835, 5601, 25198, -23348],
    [-10300, -17830, 631, 11640, 2044, -20878],
    [-873, -8502, -1063, -15674, -10693, 14934],
    [-15957, 28137, 5268, 477, -1053, 1158],
    [-1495, -8814, -5764, -24965, 25988, 7907],
    [-1038, -114, -2308, -1319, -6480, 1472],
    [4895, -17897, -25850, 5301, -188, 1581],
    [3200, 17225, 4346, 22101, -18543, 22028],
    [-10250, 545, -10932, 2276, -28070, 8118],
    [15343, 2329, 9316, 20537, 14908, 21021],
    [6329, 6130, -24508, 837, -8637, -5844],
    [7386, -501, 10503, 20131, 11435, -4755],
    [-2745, 24174, -9274, 15273, -8389, -5835],
    [2992, -2864, 6048, -7473, 11687, -19996],
    [-883, -11954, -9976, -21829, -4436, -27178],
    [3458, 19626, 1280, 2597, 19849, 5255],
    [-5315, 19133, -14518, -8946, 13749, -1352],
    [18642, 17655, 11001, 6817, -18418, 6336],
    [-1697, 2244, -4640, 3948, -12890, -5273],
    [20428, 10542, 4170, -1012, 19439, 21691],
    [-2943, -19735, -4208, 1320, 909, -8897],
    [9351, -8066, -2618, -12933, 26582, 3507],
    [9705, -22628, 8311, 8167, -13293, 5608],
    [3222, 3749, -1508, 165, -52, -196],
    [102, -22744, -8832, 903, -11421, -14662],
    [-120, 5998, 19765, 13401, 3628, 5197],
    [8528, 5827, -1066, 774, -39, -166],
    [9411, -9476, 9581, -13004, 24456, 24900],
    [17878, 2235, -21639, 20478, 4716, -7190],
    [-2482, 9511, 1611, -21943, 14230, -1289],
    [9288, -2291, 23215, -3452, -10842, 11],
    [9496, 3041, 5130, -3890, -21219, -22589],
    [14262, -9838, 20195, 14019, 91, -17200],
    [-18591, 980, 17, 821, 120, -574],
    [12285, -19269, 13742, 16373, -161, 6025],
    [-3364, 1530, -4005, 2454, -10872, -23839],
    [105, 5085, -260, 5790, -588, 19170],
    [4121, 4169, 13439, 14644, 20899, 7434],
    [-175, 13101, -3704, 23233, 3907, 10106],
    [-6101, 23467, 5204, -1341, 1599, 13174],
    [-3217, -3494, 15117, -8387, -11762, -4750],
    [1146, 4675, -19378, 14917, -5091, 249],
    [-21506, 10136, -16473, -13305, 18382, -8601],
    [628, 2447, 3344, 3130, -5115, 119],
    [17900, -22422, -17633, 21967, -16293, -7676],
    [16863, 24214, 5612, -3858, -809, 3822],
    [-2291, 10091, -2360, -25109, -1226, 312],
    [2957, 11256, 26745, -13266, -3455, -1128],
    [-19762, -2708, 4604, 6355, 1638, 25501],
    [-19593, -7753, 3159, -85, -489, -1855],
    [814, 12510, 19077, -4681, -2610, -1474],
    [-23408, -19027, 8137, 19878, 7912, -282],
    [839, -19652, 11927, 27278, -3211, 2266],
    [4020, -1110, 8226, -1274, 20922, 25060],
    [26576, 325, -8693, -232, -2218, -699],
    [-11293, -4200, 1805, -6673, -22940, -1339],
    [-2005, -15886, -1047, -27687, -13235, 14370],
    [-22073, 1949, 13175, -15656, -1846, 8055],
    [3039, 12025, 7132, -24632, 413, -2347],
    [-24048, -206, 12459, -6654, -417, -10091],
    [18179, -23688, -20515, -16396, 7230, 763],
    [5659, -5085, 13878, -23729, -11077, -19587],
    [11340, 501, 25040, 7616, -19658, 1605],
    [-26650, 8878, 10544, 417, 1299, 261],
    [14460, 11369, -3263, 9990, 8194, 18111],
    [1355, -20838, -9196, -16060, -8559, -730],
    [-1918, -20937, -18293, -2461, -2651, 4316],
    [-2810, 24521, -10996, -25721, 308, -1234],
    [-9075, -17280, -1833, -29342, -24213, -16631],
    [-2843, 10165, -5339, -2888, 21858, -21340],
    [-15832, 14849, -23780, 5184, 10113, -20639],
    [-19535, -11361, 8413, 1486, -23658, -5759],
    [-7512, 1027, -20794, 13732, 19892, -21934],
    [-12132, -7022, -19175, -8840, 22125, -16490],
    [1937, 5210, -6318, -23788, 13141, 11082],
    [-205, 6036, -380, 8658, -233, 28020],
    [-5523, 7477, 7635, 23595, 9763, -2590],
    [21658, -28313, -3086, -300, -1032, 1744],
    [-22352, 16646, 208, 6665, -17400, -3028],
    [18482, 9336, -2737, -19372, 407, -4389],
    [-4913, -17370, 18819, -17654, 13416, 15232],
    [7749, 6368, 23135, -18174, 7584, -4248],
    [-1489, -6523, 586, -10157, 14964, 25568],
    [3844, -6156, 4897, -13045, -22526, 5647],
    [-8491, -2105, -24774, 905, -9326, 1456],
    [-3040, -1476, 1166, -4428, 11236, 9204],
    [3397, -1451, 13598, -15841, 24540, 5819],
    [8483, -2993, 21547, -16916, 7741, 24018],
    [-14932, -23758, -5332, -6664, -4497, 13267],
    [19379, 12916, -2142, -737, 21100, -22101],
    [3393, -4629, 5735, -18913, -6969, 2687],
    [1148, -16147, -21433, -28095, -630, -14449],
    [7300, 672, 18530, -17452, -10149, 351],
    [11356, -10974, 17212, 4624, 145, 17791],
    [-711, -3479, -2238, 15887, 2027, 0],
    [-28048, 1794, -593, -2758, -21852, 11535],
    [-19683, 4937, 22004, 21523, -3148, 1790],
    [813, 8231, 2633, 11981, -3043, 22201],
    [8952, -24760, -690, 14873, -2366, -5372],
    [8406, -5439, -274, -642, -145, 778],
    [-6605, 7258, 20780, -23507, -18625, 22782],
    [-22896, -25488, 10020, -1614, 1508, -1393],
    [7607, 407, -24678, -16385, -1804, -4699],
    [-10592, -19139, 10462, -3747, 8721, -6919],
    [13010, 5292, -6230, -4884, -20904, -1797],
    [16891, -13770, -465, 19343, -10741, -12959],
    [25193, -14799, -5681, -521, -321, -1211],
    [6917, -3093, 20183, -26903, -12026, 1295],
    [305, 1992, 19457, -985, 25, -521],
    [6707, -3698, 8365, -8687, 21921, -27166],
    [4668, 5997, 7117, 11696, 24401, -10794],
    [744, -9416, 19893, 1963, 7922, -9824],
    [3430, 21282, -1736, 10844, 8821, 27015],
    [-8813, 1521, -24038, 1651, 7838, -1208],
    [3911, -11221, 3273, -12541, 7168, 18402],
    [21642, 9117, -11536, -5256, 7077, 2382],
    [100, 3817, -6713, 1244, 1518, -321],
    [7946, -18670, 10667, -4866, 727, 776],
    [-15883, -8150, -2087, 22739, 1567, -3482],
    [4380, -2735, 8469, -7025, -11424, 1317],
    [26970, 4393, 7665, 17561, -714, 650],
    [-16191, -835, 8365, 1795, -14314, 16297],
    [4504, -10048, 7662, -26690, -17428, 2580],
    [48, -3984, 564, -5871, 2658, -18658],
    [12579, -26016, -15642, 2672, -1347, -887],
    [-4950, 4208, -6811, 2569, -20621, -8658],
    [-1836, -14818, -5571, -23322, -14800, 25867],
    [5434, -28139, -2357, -2883, -570, 2431],
    [13096, -2771, 24994, -12496, -24723, -1025],
    [-5676, -4339, 1908, 18628, -21323, 17366],
    [27660, -27897, -15409, 1436, -7112, -2241],
    [8019, 3847, 24568, -469, 9674, 10683],
    [-903, -10149, 1801, -21260, 4795, -8751],
    [1122, -9582, 2625, 22791, 956, 882],
    [7876, 19075, -9900, -24266, 7496, 9277],
    [980, -26764, -5386, 5396, 1086, 1648],
    [28838, -1270, -447, 5, -429, -20],
    [-15283, 6132, 22812, 1252, -9963, 511],
    [851, 7925, -457, -12210, 4261, 7579],
    [-4530, 8452, -1246, 14501, -24951, -5760],
    [-17814, -10727, 9887, -23929, -13432, 1878],
    [-15049, 10165, 16491, -14603, -11712, -21156],
    [-3317, 840, -5683, 22413, 1994, 586],
    [23158, -5788, -15043, -10372, -9271, -13523],
    [-773, -9509, -3993, -24264, 8463, 5804],
    [-8545, -703, -12440, -3985, -25122, -28147],
    [-16659, 16001, 2746, 1611, 5097, -1043],
    [41, -7181, 19903, 31555, -32237, 13927],
    [-5658, 845, -12774, 5705, 16695, -86],
    [5282, 14875, 27026, 21124, 15776, -10477],
    [14712, 19648, -11487, -13361, -20196, -15229],
    [8597, -9138, -626, 10891, -6015, 6346],
    [-1488, -1272, -1479, -1303, -3704, -5485],
    [-3370, 17871, -6604, 24930, 25886, -3127],
    [8416, 27783, -1385, 5350, -4260, 19993],
    [5688, 362, 17246, 3809, -3246, 1088],
    [-105, -29607, 2747, 15223, -167, 3722],
    [3502, -3195, 8602, 7772, -1566, -915],
    [-491, 3257, -2423, 5522, 20606, -100],
    [-13948, -11368, -15375, -21866, -8520, 12221],
    [-616, 2424, -2023, 4398, -3805, 8108],
    [-7204, 21043, 21211, -9395, -19391, 896],
    [-5737, -15160, -21298, 17066, -1006, -366],
    [6261, 3240, -11937, -16213, -15820, 6581],
    [-3155, 24796, 2733, -1257, -875, -1597],
    [-20469, 11094, 24071, -8987, 14136, 2220],
    [-14106, 11959, -22495, 4135, -1055, -5420],
    [801, -2655, 60, -5324, -790, 5937],
    [-7372, -1764, -22433, -26060, 21707, 4178],
    [-5715, -6648, -14908, 1325, -24044, 1493],
    [-6024, -12488, 23930, 2950, 1601, 1173],
    [19067, 17630, 17929, -10654, 10928, -4958],
    [3231, -3284, 27336, 4174, -1683, 497],
];

/// Start row of each hebap's VQ codebook inside the flattened
/// `EAC3_MANTISSA_VQ`, indexed by hebap (0 is unused: hebap 0 never indexes
/// the VQ table). Cumulative sizes of `vq_hebap1..7` are
/// 4, 8, 16, 32, 128, 256, 512 rows, so the starts are
/// 0, 4, 12, 28, 60, 188, 444 (total 956).
pub const EAC3_VQ_OFFSETS: [usize; 8] = [0, 0, 4, 12, 28, 60, 188, 444];
/// Number of VQ codewords per hebap (`vq_hebap1..7` sizes).
pub const EAC3_VQ_SIZES: [usize; 8] = [0, 4, 8, 16, 32, 128, 256, 512];

/// `ff_eac3_frm_expstr[32][6]` (Table E2.14).
pub const EAC3_FRM_EXPSTR: [[u8; 6]; 32] = [
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 3],
    [1, 0, 0, 0, 2, 0],
    [1, 0, 0, 0, 3, 3],
    [2, 0, 0, 2, 0, 0],
    [2, 0, 0, 2, 0, 3],
    [2, 0, 0, 3, 2, 0],
    [2, 0, 0, 3, 3, 3],
    [2, 0, 1, 0, 0, 0],
    [2, 0, 2, 0, 0, 3],
    [2, 0, 2, 0, 2, 0],
    [2, 0, 2, 0, 3, 3],
    [2, 0, 3, 2, 0, 0],
    [2, 0, 3, 2, 0, 3],
    [2, 0, 3, 3, 2, 0],
    [2, 0, 3, 3, 3, 3],
    [3, 1, 0, 0, 0, 0],
    [3, 1, 0, 0, 0, 3],
    [3, 2, 0, 0, 2, 0],
    [3, 2, 0, 0, 3, 3],
    [3, 2, 0, 2, 0, 0],
    [3, 2, 0, 2, 0, 3],
    [3, 2, 0, 3, 2, 0],
    [3, 2, 0, 3, 3, 3],
    [3, 3, 1, 0, 0, 0],
    [3, 3, 2, 0, 0, 3],
    [3, 3, 2, 0, 2, 0],
    [3, 3, 2, 0, 3, 3],
    [3, 3, 3, 2, 0, 0],
    [3, 3, 3, 2, 0, 3],
    [3, 3, 3, 3, 2, 0],
    [3, 3, 3, 3, 3, 3],
];

/// `ff_eac3_spx_atten_tab[32][3]` (Table E.25).
pub const EAC3_SPX_ATTEN_TAB: [[f32; 3]; 32] = [
    [0.954841603910416503, 0.911722488558216804, 0.870550563296124125],
    [0.911722488558216804, 0.831237896142787758, 0.757858283255198995],
    [0.870550563296124125, 0.757858283255198995, 0.659753955386447100],
    [0.831237896142787758, 0.690956439983888004, 0.574349177498517438],
    [0.793700525984099792, 0.629960524947436595, 0.500000000000000000],
    [0.757858283255198995, 0.574349177498517438, 0.435275281648062062],
    [0.723634618720189082, 0.523647061410313364, 0.378929141627599553],
    [0.690956439983888004, 0.477420801955208307, 0.329876977693223550],
    [0.659753955386447100, 0.435275281648062062, 0.287174588749258719],
    [0.629960524947436595, 0.396850262992049896, 0.250000000000000000],
    [0.601512518041058319, 0.361817309360094541, 0.217637640824031003],
    [0.574349177498517438, 0.329876977693223550, 0.189464570813799776],
    [0.548412489847312945, 0.300756259020529160, 0.164938488846611775],
    [0.523647061410313364, 0.274206244923656473, 0.143587294374629387],
    [0.500000000000000000, 0.250000000000000000, 0.125000000000000000],
    [0.477420801955208307, 0.227930622139554201, 0.108818820412015502],
    [0.455861244279108402, 0.207809474035696939, 0.094732285406899888],
    [0.435275281648062062, 0.189464570813799776, 0.082469244423305887],
    [0.415618948071393879, 0.172739109995972029, 0.071793647187314694],
    [0.396850262992049896, 0.157490131236859149, 0.062500000000000000],
    [0.378929141627599553, 0.143587294374629387, 0.054409410206007751],
    [0.361817309360094541, 0.130911765352578369, 0.047366142703449930],
    [0.345478219991944002, 0.119355200488802049, 0.041234622211652958],
    [0.329876977693223550, 0.108818820412015502, 0.035896823593657347],
    [0.314980262473718298, 0.099212565748012460, 0.031250000000000000],
    [0.300756259020529160, 0.090454327340023621, 0.027204705103003875],
    [0.287174588749258719, 0.082469244423305887, 0.023683071351724965],
    [0.274206244923656473, 0.075189064755132290, 0.020617311105826479],
    [0.261823530705156682, 0.068551561230914118, 0.017948411796828673],
    [0.250000000000000000, 0.062500000000000000, 0.015625000000000000],
    [0.238710400977604098, 0.056982655534888536, 0.013602352551501938],
    [0.227930622139554201, 0.051952368508924235, 0.011841535675862483],
];

/// `scale_factors[25]`: 2^-exp for each decoded exponent (ac3dec.c).
/// The C source writes these as hex float literals (`0x1p-0f` .. `0x1p-24f`);
/// Rust has no hex floats, so they are rebuilt from the exact IEEE-754 bits
/// of the powers of two (identical values, bit for bit).
pub const SCALE_FACTORS: [f32; 25] = build_scale_factors();

const fn build_scale_factors() -> [f32; 25] {
    let mut t = [0.0f32; 25];
    let mut i = 0u32;
    while i < 25 {
        // 2^-i: exponent field 127-i, mantissa 0.
        t[i as usize] = f32::from_bits((127 - i) << 23);
        i += 1;
    }
    t
}

/// `dynamic_range_tab[256]` (Section 7.7.1), generated with
/// `powf(2.0f, v) * ((i & 0x1F) | 0x20)`.
fn dynamic_range_tab() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let v_i = (i >> 5) as i32 - (((i >> 7) as i32) << 3) - 5;
        *v = (2.0f32).powf(v_i as f32) * (((i & 0x1f) | 0x20) as f32);
    }
    t
}

/// `ff_ac3_heavy_dynamic_range_tab[256]` (Section 7.7.2).
fn heavy_dynamic_range_tab() -> [f32; 256] {
    let mut t = [0f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        let v_i = (i >> 4) as i32 - (((i >> 7) as i32) << 4) - 4;
        *v = (2.0f32).powf(v_i as f32) * (((i & 0xf) | 0x10) as f32);
    }
    t
}

fn dyn_tab() -> &'static [f32; 256] {
    static TAB: OnceLock<[f32; 256]> = OnceLock::new();
    TAB.get_or_init(dynamic_range_tab)
}

fn heavy_dyn_tab() -> &'static [f32; 256] {
    static TAB: OnceLock<[f32; 256]> = OnceLock::new();
    TAB.get_or_init(heavy_dynamic_range_tab)
}

// ===========================================================================
// kbdwin.c
// ===========================================================================

/// `kbd_window_init(float_window, NULL, alpha, n)` / `ff_kbd_window_init`.
pub fn kbd_window_init(window: &mut [f32], alpha: f32, n: usize) {
    let mut temp = [0f64; 256 / 2 + 1];
    let mut sum = 0.0f64;
    let mut scale = 0.0f64;
    let alpha2 = 4.0 * (f64::from(alpha) * core::f64::consts::PI / n as f64)
        * (f64::from(alpha) * core::f64::consts::PI / n as f64);

    let half = n / 2;
    let mut i = 0usize;
    while i <= half {
        let tmp = f64::from(i as i32 * (n as i32 - i as i32)) * alpha2;
        temp[i] = av_bessel_i0(tmp.sqrt());
        scale += temp[i] * (1.0 + if i != 0 && i < half { 1.0 } else { 0.0 });
        i += 1;
    }
    scale = 1.0 / (scale + 1.0);

    i = 0;
    while i <= half {
        sum += temp[i];
        window[i] = (sum * scale).sqrt() as f32;
        i += 1;
    }
    while i < n {
        sum += temp[n - i];
        window[i] = (sum * scale).sqrt() as f32;
        i += 1;
    }
}

// ===========================================================================
// ac3dsp.c (float reference kernels)
// ===========================================================================

/// `av_clip_uintp2_c(a, p)` (libavutil/common.h).
fn av_clip_uintp2(a: i32, p: u32) -> i32 {
    let mask = (1i32 << p) - 1;
    if a & !mask != 0 {
        (!a >> 31) & mask
    } else {
        a
    }
}

/// `av_clipf_c(a, amin, amax)` (libavutil/common.h). NaN passes through.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ac3_bit_alloc_calc_bap_c()` (ac3dsp.c).
pub fn ac3_bit_alloc_calc_bap(
    mask: &[i16],
    psd: &[i16],
    start: i32,
    end: i32,
    snr_offset: i32,
    floor: i32,
    bap_tab: &[u8],
    bap: &mut [u8],
) {
    let mut bin = start;

    /* special case, if snr offset is -960, set all bap's to zero */
    if snr_offset == -960 {
        for b in bap.iter_mut().take(AC3_MAX_COEFS) {
            *b = 0;
        }
        return;
    }

    /* the first 28 bands have one coefficient each */
    while bin < end.min(28) {
        let m = ((mask[bin as usize] as i32 - snr_offset - floor).max(0) & 0x1fe0) + floor;
        let address = av_clip_uintp2((psd[bin as usize] as i32 - m) >> 5, 6);
        bap[bin as usize] = bap_tab[address as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }

    let mut band = FF_AC3_BIN_TO_BAND_TAB[bin as usize] as i32;
    loop {
        let m = ((mask[band as usize] as i32 - snr_offset - floor).max(0) & 0x1fe0) + floor;
        band += 1;
        let mut band_end = FF_AC3_BAND_START_TAB[band as usize] as i32;
        band_end = band_end.min(end);

        while bin < band_end {
            let address = av_clip_uintp2((psd[bin as usize] as i32 - m) >> 5, 6);
            bap[bin as usize] = bap_tab[address as usize];
            bin += 1;
        }
        if !(end > band_end) {
            break;
        }
    }
}

/// `ac3_downmix_c()` (ac3dsp.c): generic out_ch 1/2 downmix.
/// `samples[j]` are `len`-float planes; `matrix[0..2][0..in_ch]`.
pub fn ac3_downmix_c(samples: &mut [&mut [f32]], matrix: &[[f32; AC3_MAX_CHANNELS]; 2], out_ch: i32, in_ch: i32, len: i32) {
    let in_ch = in_ch as usize;
    let len = len as usize;
    if out_ch == 2 {
        for i in 0..len {
            let mut v0 = 0.0f32;
            let mut v1 = 0.0f32;
            for j in 0..in_ch {
                v0 += samples[j][i] * matrix[0][j];
                v1 += samples[j][i] * matrix[1][j];
            }
            samples[0][i] = v0;
            samples[1][i] = v1;
        }
    } else if out_ch == 1 {
        for i in 0..len {
            let mut v0 = 0.0f32;
            for j in 0..in_ch {
                v0 += samples[j][i] * matrix[0][j];
            }
            samples[0][i] = v0;
        }
    }
}

/// `ac3_downmix_5_to_2_symmetric_c()` (ac3dsp.c).
fn ac3_downmix_5_to_2_symmetric(samples: &mut [&mut [f32]], matrix: &[[f32; AC3_MAX_CHANNELS]; 2], len: usize) {
    let front_mix = matrix[0][0];
    let center_mix = matrix[0][1];
    let surround_mix = matrix[0][3];
    for i in 0..len {
        let v0 = samples[0][i] * front_mix + samples[1][i] * center_mix + samples[3][i] * surround_mix;
        let v1 = samples[1][i] * center_mix + samples[2][i] * front_mix + samples[4][i] * surround_mix;
        samples[0][i] = v0;
        samples[1][i] = v1;
    }
}

/// `ac3_downmix_5_to_1_symmetric_c()` (ac3dsp.c).
fn ac3_downmix_5_to_1_symmetric(samples: &mut [&mut [f32]], matrix: &[[f32; AC3_MAX_CHANNELS]; 2], len: usize) {
    let front_mix = matrix[0][0];
    let center_mix = matrix[0][1];
    let surround_mix = matrix[0][3];
    for i in 0..len {
        samples[0][i] = samples[0][i] * front_mix
            + samples[1][i] * center_mix
            + samples[2][i] * front_mix
            + samples[3][i] * surround_mix
            + samples[4][i] * surround_mix;
    }
}

/// `ff_ac3dsp_downmix()` (ac3dsp.c) with the symmetric-kernel dispatch.
/// The C caches the kernel choice per (in_ch, out_ch); the dispatch result is
/// a pure function of the matrix, so it is recomputed here.
pub fn ff_ac3dsp_downmix(
    in_channels: &mut i32,
    out_channels: &mut i32,
    downmix52: &mut bool,
    downmix51: &mut bool,
    samples: &mut [&mut [f32]],
    matrix: &[[f32; AC3_MAX_CHANNELS]; 2],
    out_ch: i32,
    in_ch: i32,
    len: i32,
) {
    if *in_channels != in_ch || *out_channels != out_ch {
        *in_channels = in_ch;
        *out_channels = out_ch;
        *downmix52 = false;
        *downmix51 = false;

        if in_ch == 5 && out_ch == 2 {
            let m = matrix;
            if m[1][0] == 0.0
                && m[0][2] == 0.0
                && m[1][3] == 0.0
                && m[0][4] == 0.0
                && m[0][1] == m[1][1]
                && m[0][0] == m[1][2]
            {
                *downmix52 = true;
            }
        } else if in_ch == 5 && out_ch == 1 {
            let m = matrix;
            if m[0][0] == m[0][2] && m[0][3] == m[0][4] {
                *downmix51 = true;
            }
        }
    }

    let len = len as usize;
    if *downmix52 {
        ac3_downmix_5_to_2_symmetric(samples, matrix, len);
    } else if *downmix51 {
        ac3_downmix_5_to_1_symmetric(samples, matrix, len);
    } else {
        ac3_downmix_c(samples, matrix, out_ch, in_ch, len as i32);
    }
}

// ===========================================================================
// ac3_parser_internal.h / ac3_parser.c
// ===========================================================================

/// `AC3HeaderInfo` (ac3_parser_internal.h).
#[derive(Clone, Copy, Default)]
pub struct AC3HeaderInfo {
    pub sync_word: u16,
    pub crc1: u16,
    pub sr_code: u8,
    pub bitstream_id: u8,
    pub bitstream_mode: u8,
    pub channel_mode: u8,
    pub lfe_on: u8,
    pub frame_type: u8,
    pub substreamid: i32,
    pub center_mix_level: i32,
    pub surround_mix_level: i32,
    pub channel_map_present: u8,
    pub channel_map: u16,
    pub num_blocks: i32,
    pub dolby_surround_mode: i32,
    pub sr_shift: u8,
    pub sample_rate: u16,
    pub bit_rate: u32,
    pub channels: u8,
    pub frame_size: u16,
    pub channel_layout: u64,
    pub ac3_bit_rate_code: i8,
    pub dialog_normalization: [i8; 2],
    pub compression_exists: [u8; 2],
    pub heavy_dynamic_range: [u8; 2],
    pub center_mix_level_ltrt: u8,
    pub surround_mix_level_ltrt: u8,
    pub dolby_headphone_mode: u8,
    pub dolby_surround_ex_mode: u8,
    pub lfe_mix_level_exists: u8,
    pub lfe_mix_level: u8,
    pub preferred_downmix: u8,
    pub eac3_extension_type_a: u8,
    pub complexity_index_type_a: u8,
}

/// `ff_ac3_find_syncword()` (ac3_parser.c). Returns the byte offset of the
/// sync word, or [`AVERROR_INVALIDDATA`] when none is found.
pub fn ff_ac3_find_syncword(buf: &[u8], buf_size: i32) -> i32 {
    let byte = |i: i32| -> u8 { buf.get(i as usize).copied().unwrap_or(0) };
    let mut i: i32 = 1;
    while i < buf_size {
        if byte(i) == 0x77 || byte(i) == 0x0B {
            if (byte(i) ^ byte(i - 1)) == (0x77 ^ 0x0B) {
                i -= 1;
                break;
            } else if (byte(i) ^ byte(i + 1)) == (0x77 ^ 0x0B) {
                break;
            }
        }
        i += 2;
    }
    if i >= buf_size {
        return AVERROR_INVALIDDATA;
    }
    i
}

/// `ac3_parse_header()` (ac3_parser.c, static): the AC-3 'bit stream info'
/// syntax after the syncinfo. Returns 0.
fn ac3_parse_header_bsi(gbc: &mut GetBitContext, hdr: &mut AC3HeaderInfo) -> i32 {
    /* read the rest of the bsi. read twice for dual mono mode. */
    for i in 0..if hdr.channel_mode != 0 { 1 } else { 2 } {
        hdr.dialog_normalization[i] = -(gbc.get_bits(5) as i8);
        hdr.compression_exists[i] = gbc.get_bits1() as u8;
        if hdr.compression_exists[i] != 0 {
            hdr.heavy_dynamic_range[i] = gbc.get_bits(8) as u8;
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(8); // skip language code
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(7); // skip audio production information
        }
    }

    gbc.skip_bits(2); // skip copyright bit and original bitstream bit

    /* skip the timecodes or parse the Alternate Bit Stream Syntax */
    if hdr.bitstream_id != 6 {
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode1
        }
        if gbc.get_bits1() != 0 {
            gbc.skip_bits(14); // skip timecode2
        }
    } else {
        if gbc.get_bits1() != 0 {
            hdr.preferred_downmix = gbc.get_bits(2) as u8;
            hdr.center_mix_level_ltrt = gbc.get_bits(3) as u8;
            hdr.surround_mix_level_ltrt = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
            hdr.center_mix_level = gbc.get_bits(3) as i32;
            hdr.surround_mix_level = av_clip(gbc.get_bits(3) as i32, 3, 7) as i32;
        }
        if gbc.get_bits1() != 0 {
            hdr.dolby_surround_ex_mode = gbc.get_bits(2) as u8;
            hdr.dolby_headphone_mode = gbc.get_bits(2) as u8;
            gbc.skip_bits(10); // skip adconvtyp (1), xbsi2 (8), encinfo (1)
        }
    }

    /* skip additional bitstream info */
    if gbc.get_bits1() != 0 {
        let mut i = gbc.get_bits(6) as i32;
        loop {
            gbc.skip_bits(8);
            let prev = i;
            i -= 1;
            if prev == 0 {
                break;
            }
        }
    }
    0
}

/// `eac3_parse_header()` (ac3_parser.c, static): the E-AC-3 bitstream-info
/// syntax. Returns 0 or an `AC3_PARSE_ERROR_*`.
fn eac3_parse_header_bsi(gbc: &mut GetBitContext, hdr: &mut AC3HeaderInfo) -> i32 {
    if hdr.frame_type as i32 == EAC3_FRAME_TYPE_RESERVED {
        return AC3_PARSE_ERROR_FRAME_TYPE;
    }
    if hdr.substreamid != 0 {
        return AC3_PARSE_ERROR_FRAME_TYPE;
    }

    gbc.skip_bits(5); // skip bitstream id

    /* volume control params */
    for i in 0..if hdr.channel_mode != 0 { 1 } else { 2 } {
        hdr.dialog_normalization[i] = -(gbc.get_bits(5) as i8);
        hdr.compression_exists[i] = gbc.get_bits1() as u8;
        if hdr.compression_exists[i] != 0 {
            hdr.heavy_dynamic_range[i] = gbc.get_bits(8) as u8;
        }
    }

    /* dependent stream channel map */
    if hdr.frame_type as i32 == EAC3_FRAME_TYPE_DEPENDENT {
        hdr.channel_map_present = gbc.get_bits1() as u8;
        if hdr.channel_map_present != 0 {
            let mut channel_layout: u64 = 0;
            let channel_map = gbc.get_bits(16);
            for i in 0..16i32 {
                if channel_map & (1 << (EAC3_MAX_CHANNELS as i32 - i - 1)) != 0 {
                    channel_layout |= CUSTOM_CHANNEL_MAP_LOCATIONS[i as usize][1];
                }
            }
            if channel_layout.count_ones() > EAC3_MAX_CHANNELS as u32 {
                return AC3_PARSE_ERROR_CHANNEL_MAP;
            }
            hdr.channel_map = channel_map as u16;
        }
    }

    /* mixing metadata */
    if gbc.get_bits1() != 0 {
        /* center and surround mix levels */
        if (hdr.channel_mode as i32) > AC3_CHMODE_STEREO {
            hdr.preferred_downmix = gbc.get_bits(2) as u8;
            if hdr.channel_mode & 1 != 0 {
                /* if three front channels exist */
                hdr.center_mix_level_ltrt = gbc.get_bits(3) as u8;
                hdr.center_mix_level = gbc.get_bits(3) as i32;
            }
            if hdr.channel_mode & 4 != 0 {
                /* if a surround channel exists */
                hdr.surround_mix_level_ltrt = av_clip(gbc.get_bits(3) as i32, 3, 7) as u8;
                hdr.surround_mix_level = av_clip(gbc.get_bits(3) as i32, 3, 7);
            }
        }

        /* lfe mix level */
        if hdr.lfe_on != 0 {
            hdr.lfe_mix_level_exists = gbc.get_bits1() as u8;
            if hdr.lfe_mix_level_exists != 0 {
                hdr.lfe_mix_level = gbc.get_bits(5) as u8;
            }
        }

        /* info for mixing with other streams and substreams */
        if hdr.frame_type as i32 == EAC3_FRAME_TYPE_INDEPENDENT {
            for _ in 0..if hdr.channel_mode != 0 { 1 } else { 2 } {
                // TODO: apply program scale factor
                if gbc.get_bits1() != 0 {
                    gbc.skip_bits(6); // skip program scale factor
                }
            }
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(6); // skip external program scale factor
            }
            /* skip mixing parameter data */
            match gbc.get_bits(2) {
                1 => gbc.skip_bits(5),
                2 => gbc.skip_bits(12),
                3 => {
                    let mix_data_size = (gbc.get_bits(5) + 2) << 3;
                    gbc.skip_bits_long(mix_data_size as i32);
                }
                _ => {}
            }
            /* skip pan information for mono or dual mono source */
            if (hdr.channel_mode as i32) < AC3_CHMODE_STEREO {
                for _ in 0..if hdr.channel_mode != 0 { 1 } else { 2 } {
                    if gbc.get_bits1() != 0 {
                        /* note: this is not in the ATSC A/52B specification
                           reference: ETSI TS 102 366 V1.1.1
                                      section: E.1.3.1.25 */
                        gbc.skip_bits(8); // skip pan mean direction index
                        gbc.skip_bits(6); // skip reserved paninfo bits
                    }
                }
            }
            /* skip mixing configuration information */
            if gbc.get_bits1() != 0 {
                for _ in 0..hdr.num_blocks {
                    if hdr.num_blocks == 1 || gbc.get_bits1() != 0 {
                        gbc.skip_bits(5);
                    }
                }
            }
        }
    }

    /* informational metadata */
    if gbc.get_bits1() != 0 {
        hdr.bitstream_mode = gbc.get_bits(3) as u8;
        gbc.skip_bits(2); // skip copyright bit and original bitstream bit
        if hdr.channel_mode as i32 == AC3_CHMODE_STEREO {
            hdr.dolby_surround_mode = gbc.get_bits(2) as i32;
            hdr.dolby_headphone_mode = gbc.get_bits(2) as u8;
        }
        if (hdr.channel_mode as i32) >= AC3_CHMODE_2F2R {
            hdr.dolby_surround_ex_mode = gbc.get_bits(2) as u8;
        }
        for _ in 0..if hdr.channel_mode != 0 { 1 } else { 2 } {
            if gbc.get_bits1() != 0 {
                gbc.skip_bits(8); // skip mix level, room type, and A/D converter type
            }
        }
        if hdr.sr_code as i32 != EAC3_SR_CODE_REDUCED {
            gbc.skip_bits1(); // skip source sample rate code
        }
    }

    /* converter synchronization flag
       If frames are less than six blocks, this bit should be turned on
       once every 6 blocks to indicate the start of a frame set.
       reference: RFC 4598, Section 2.1.3  Frame Sets */
    if hdr.frame_type as i32 == EAC3_FRAME_TYPE_INDEPENDENT && hdr.num_blocks != 6 {
        gbc.skip_bits1(); // skip converter synchronization flag
    }

    /* original frame size code if this stream was converted from AC-3 */
    if hdr.frame_type as i32 == EAC3_FRAME_TYPE_AC3_CONVERT
        && (hdr.num_blocks == 6 || gbc.get_bits1() != 0)
    {
        gbc.skip_bits(6); // skip frame size code
    }

    /* additional bitstream info */
    if gbc.get_bits1() != 0 {
        let addbsil = gbc.get_bits(6) as i32;
        // C: `for (int i = 0; i < addbsil + 1; i++)` with an extra `i++` in
        // the i==0 body when eac3_extension_type_a is set.
        let mut i = 0i32;
        while i < addbsil + 1 {
            if i == 0 {
                /* In this 8 bit chunk, the LSB is equal to flag_ec3_extension_type_a
                   which can be used to detect Atmos presence */
                gbc.skip_bits(7);
                hdr.eac3_extension_type_a = gbc.get_bits1() as u8;
                if hdr.eac3_extension_type_a != 0 {
                    hdr.complexity_index_type_a = gbc.get_bits(8) as u8;
                    i += 1;
                }
            } else {
                gbc.skip_bits(8); // skip additional bit stream info
            }
            i += 1;
        }
    }
    0
}

/// `ff_ac3_parse_header()` (ac3_parser.c). Fills `hdr`; returns 0 or an
/// `AC3_PARSE_ERROR_*`.
pub fn ff_ac3_parse_header(gbc: &mut GetBitContext, hdr: &mut AC3HeaderInfo) -> i32 {
    let frame_size_code;

    *hdr = AC3HeaderInfo::default();

    hdr.sync_word = gbc.get_bits(16) as u16;
    if hdr.sync_word != 0x0B77 {
        return AC3_PARSE_ERROR_SYNC;
    }

    /* read ahead to bsid to distinguish between AC-3 and E-AC-3 */
    hdr.bitstream_id = (gbc.show_bits_long(29) & 0x1F) as u8;
    if hdr.bitstream_id > 16 {
        return AC3_PARSE_ERROR_BSID;
    }

    hdr.num_blocks = 6;
    hdr.ac3_bit_rate_code = -1;

    /* set default mix levels */
    hdr.center_mix_level = 5; // -4.5dB
    hdr.surround_mix_level = 6; // -6.0dB

    /* set default dolby surround mode */
    hdr.dolby_surround_mode = AC3_DSURMOD_NOTINDICATED;

    if hdr.bitstream_id <= 10 {
        /* Normal AC-3 */
        hdr.crc1 = gbc.get_bits(16) as u16;
        hdr.sr_code = gbc.get_bits(2) as u8;
        if hdr.sr_code == 3 {
            return AC3_PARSE_ERROR_SAMPLE_RATE;
        }

        frame_size_code = gbc.get_bits(6) as i32;
        if frame_size_code > 37 {
            return AC3_PARSE_ERROR_FRAME_SIZE;
        }

        hdr.ac3_bit_rate_code = (frame_size_code >> 1) as i8;

        gbc.skip_bits(5); // skip bsid, already got it

        hdr.bitstream_mode = gbc.get_bits(3) as u8;
        hdr.channel_mode = gbc.get_bits(3) as u8;

        if hdr.channel_mode as i32 == AC3_CHMODE_STEREO {
            hdr.dolby_surround_mode = gbc.get_bits(2) as i32;
        } else {
            if hdr.channel_mode & 1 != 0 && hdr.channel_mode as i32 != AC3_CHMODE_MONO {
                hdr.center_mix_level = i32::from(CENTER_LEVELS[gbc.get_bits(2) as usize]);
            }
            if hdr.channel_mode & 4 != 0 {
                hdr.surround_mix_level = i32::from(SURROUND_LEVELS[gbc.get_bits(2) as usize]);
            }
        }
        hdr.lfe_on = gbc.get_bits1() as u8;

        hdr.sr_shift = (hdr.bitstream_id.max(8) - 8) as u8;
        hdr.sample_rate = (SAMPLE_RATE_TAB[hdr.sr_code as usize] >> hdr.sr_shift) as u16;
        hdr.bit_rate = ((BITRATE_TAB[hdr.ac3_bit_rate_code as usize] * 1000) >> hdr.sr_shift) as u32;
        hdr.channels = CHANNELS_TAB[hdr.channel_mode as usize] + hdr.lfe_on;
        hdr.frame_size = (FRAME_SIZE_TAB[frame_size_code as usize][hdr.sr_code as usize] * 2) as u16;
        hdr.frame_type = EAC3_FRAME_TYPE_AC3_CONVERT as u8; //EAC3_FRAME_TYPE_INDEPENDENT;
        hdr.substreamid = 0;

        let ret = ac3_parse_header_bsi(gbc, hdr);
        if ret < 0 {
            return ret;
        }
    } else {
        /* Enhanced AC-3 */
        hdr.crc1 = 0;
        hdr.frame_type = gbc.get_bits(2) as u8;
        if hdr.frame_type as i32 == EAC3_FRAME_TYPE_RESERVED {
            return AC3_PARSE_ERROR_FRAME_TYPE;
        }

        hdr.substreamid = gbc.get_bits(3) as i32;

        hdr.frame_size = ((gbc.get_bits(11) + 1) << 1) as u16;
        if hdr.frame_size < AC3_HEADER_SIZE as u16 {
            return AC3_PARSE_ERROR_FRAME_SIZE;
        }

        hdr.sr_code = gbc.get_bits(2) as u8;
        if hdr.sr_code as i32 == EAC3_SR_CODE_REDUCED {
            let sr_code2 = gbc.get_bits(2) as u8;
            if sr_code2 == 3 {
                return AC3_PARSE_ERROR_SAMPLE_RATE;
            }
            hdr.sample_rate = (SAMPLE_RATE_TAB[sr_code2 as usize] / 2) as u16;
            hdr.sr_shift = 1;
        } else {
            hdr.num_blocks = [1, 2, 3, 6][gbc.get_bits(2) as usize];
            hdr.sample_rate = SAMPLE_RATE_TAB[hdr.sr_code as usize] as u16;
            hdr.sr_shift = 0;
        }

        hdr.channel_mode = gbc.get_bits(3) as u8;
        hdr.lfe_on = gbc.get_bits1() as u8;

        hdr.bit_rate = (8i64 * i64::from(hdr.frame_size) * i64::from(hdr.sample_rate)
            / (i64::from(hdr.num_blocks) * 256)) as u32;
        hdr.channels = CHANNELS_TAB[hdr.channel_mode as usize] + hdr.lfe_on;

        let ret = eac3_parse_header_bsi(gbc, hdr);
        if ret < 0 {
            return ret;
        }
    }
    hdr.channel_layout = CHANNEL_LAYOUT_TAB[hdr.channel_mode as usize];
    if hdr.lfe_on != 0 {
        hdr.channel_layout |= AV_CH_LOW_FREQUENCY;
    }

    0
}

// ===========================================================================
// ac3dec.h: AC3DecodeContext
// ===========================================================================

/// `INTFLOAT` / `SHORTFLOAT` are `float` on the float path.
pub type IntFloat = f32;

/// Output-plane pointer (`s->outptr[]`): either the 256-float `output`
/// scratch/last-block plane or the 1536-float `output_buffer` plane, plus an
/// element offset that advances by `AC3_BLOCK_SIZE` per block.
#[derive(Clone, Copy, Debug)]
struct OutPtr {
    /// 0 = `output`, 1 = `output_buffer`.
    buf: u8,
    plane: usize,
    off: usize,
}

impl OutPtr {
    const fn output(plane: usize) -> Self {
        Self { buf: 0, plane, off: 0 }
    }
    const fn output_buffer(plane: usize) -> Self {
        Self { buf: 1, plane, off: 0 }
    }
    fn advance(&mut self, n: usize) {
        self.off += n;
    }
}

/// `AC3DecodeContext` (ac3dec.h). AVOption fields are public; the rest is
/// `pub(crate)` so the oracle tests can inspect state.
pub struct AC3DecodeContext {
    // AVOptions (must survive flush)
    pub preferred_stereo_downmix: i32,
    pub ltrt_center_mix_level: f32,
    pub ltrt_surround_mix_level: f32,
    pub loro_center_mix_level: f32,
    pub loro_surround_mix_level: f32,
    pub target_level: i32,
    pub drc_scale: f32,
    pub heavy_compression: i32,
    pub consistent_noise_generation: i32,
    // downmix layout request (AV_OPT_TYPE_CHLAYOUT "downmix")
    pub downmix_layout: AVChannelLayout,

    // AVCodecContext-derived
    pub err_recognition: i32,
    pub sample_rate: i32,
    pub bit_rate: i32,
    pub profile: i32,
    pub audio_service_type: i32,
    pub ch_layout: AVChannelLayout,

    // DSP / transforms
    tx_128: Option<TxHandle<f32>>,
    tx_256: Option<TxHandle<f32>>,
    // ac3dsp downmix dispatch cache (ff_ac3dsp_downmix)
    dsp_in_channels: i32,
    dsp_out_channels: i32,
    dsp_downmix52: bool,
    dsp_downmix51: bool,

    // flushable fields (frame_type must be first, like the C struct)
    frame_type: i32,
    substreamid: i32,
    superframe_size: i32,
    frame_size: i32,
    bit_rate_ctx: i32,
    sample_rate_ctx: i32,
    num_blocks: i32,
    bitstream_id: i32,
    bitstream_mode: i32,
    channel_mode: i32,
    lfe_on: i32,
    dialog_normalization: [i32; 2],
    compression_exists: [i32; 2],
    channel_map: i32,
    preferred_downmix: i32,
    center_mix_level: i32,
    center_mix_level_ltrt: i32,
    surround_mix_level: i32,
    surround_mix_level_ltrt: i32,
    lfe_mix_level_exists: i32,
    lfe_mix_level: i32,
    eac3: i32,
    eac3_subsbtreamid_found: i32,
    eac3_extension_type_a: i32,
    dolby_surround_mode: i32,
    dolby_surround_ex_mode: i32,
    dolby_headphone_mode: i32,
    level_gain: [f32; 2],

    snr_offset_strategy: i32,
    block_switch_syntax: i32,
    dither_flag_syntax: i32,
    bit_allocation_syntax: i32,
    fast_gain_syntax: i32,
    dba_syntax: i32,
    skip_syntax: i32,

    cpl_in_use: [i32; AC3_MAX_BLOCKS],
    cpl_strategy_exists: [i32; AC3_MAX_BLOCKS],
    channel_in_cpl: [i32; AC3_MAX_CHANNELS],
    phase_flags_in_use: i32,
    phase_flags: [i32; AC3_MAX_CPL_BANDS],
    num_cpl_bands: i32,
    cpl_band_struct: [u8; AC3_MAX_CPL_BANDS],
    cpl_band_sizes: [u8; AC3_MAX_CPL_BANDS],
    firstchincpl: i32,
    first_cpl_coords: [i32; AC3_MAX_CHANNELS],
    cpl_coords: [[i32; AC3_MAX_CPL_BANDS]; AC3_MAX_CHANNELS],

    spx_in_use: i32,
    channel_uses_spx: [u8; AC3_MAX_CHANNELS],
    spx_atten_code: [i8; AC3_MAX_CHANNELS],
    spx_src_start_freq: i32,
    spx_dst_end_freq: i32,
    spx_dst_start_freq: i32,
    num_spx_bands: i32,
    spx_band_struct: [u8; SPX_MAX_BANDS],
    spx_band_sizes: [u8; SPX_MAX_BANDS],
    first_spx_coords: [u8; AC3_MAX_CHANNELS],
    spx_noise_blend: [[f32; SPX_MAX_BANDS]; AC3_MAX_CHANNELS],
    spx_signal_blend: [[f32; SPX_MAX_BANDS]; AC3_MAX_CHANNELS],

    channel_uses_aht: [i32; AC3_MAX_CHANNELS],
    pre_mantissa: [[[i32; AC3_MAX_BLOCKS]; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],

    fbw_channels: i32,
    channels: i32,
    lfe_ch: i32,
    downmixed: i32,
    output_mode: i32,
    prev_output_mode: i32,
    out_channels: i32,
    prev_bit_rate: i32,

    dynamic_range: [f32; 2],
    heavy_dynamic_range: [f32; 2],

    start_freq: [i32; AC3_MAX_CHANNELS],
    end_freq: [i32; AC3_MAX_CHANNELS],

    num_rematrixing_bands: i32,
    rematrixing_flags: [i32; 4],

    num_exp_groups: [i32; AC3_MAX_CHANNELS],
    dexps: [[i8; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    exp_strategy: [[i32; AC3_MAX_CHANNELS]; AC3_MAX_BLOCKS],

    bit_alloc_params: AC3BitAllocParameters,
    first_cpl_leak: i32,
    snr_offset: [i32; AC3_MAX_CHANNELS],
    fast_gain: [i32; AC3_MAX_CHANNELS],
    bap: [[u8; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    psd: [[i16; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    band_psd: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    mask: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    dba_mode: [i32; AC3_MAX_CHANNELS],
    dba_nsegs: [i32; AC3_MAX_CHANNELS],
    dba_offsets: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_lengths: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_values: [[u8; 8]; AC3_MAX_CHANNELS],

    dither_flag: [i32; AC3_MAX_CHANNELS],
    dith_state: AVLFG,

    block_switch: [i32; AC3_MAX_CHANNELS],

    outptr: [OutPtr; AC3_MAX_CHANNELS],

    coeffs: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    transform_coeffs: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    delay: [[f32; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS],
    window: [f32; AC3_BLOCK_SIZE],
    tmp_output: [f32; AC3_BLOCK_SIZE],
    output: [[f32; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS],
    output_buffer: [[f32; AC3_BLOCK_SIZE * AC3_MAX_BLOCKS]; EAC3_MAX_CHANNELS],
    xcfptr: [usize; AC3_MAX_CHANNELS],
    dlyptr: [usize; AC3_MAX_CHANNELS],
    downmix_coeffs: [[f32; AC3_MAX_CHANNELS]; 2],
    /// Frame produced by the last `ac3_decode_frame` (moved out by the
    /// `Decoder` impl). The C `AVFrame *frame` out-parameter has no field
    /// equivalent in the context.
    pub pending_frame: Option<AVFrame>,
}

impl AC3DecodeContext {
    /// `ac3_decode_init()` (ac3dec_float.c). Builds the KBD window, the two
    /// inverse MDCTs and seeds the dither generator.
    pub fn new() -> Result<Self, i32> {
        let tx_128 = av_tx_init::<f32>(TxKind::Mdct, true, 128, Some(1.0), 0)
            .ok();
        let tx_256 = av_tx_init::<f32>(TxKind::Mdct, true, 256, Some(1.0), 0)
            .ok();
        if tx_128.is_none() || tx_256.is_none() {
            return Err(rustmpeg_util::error::averror(12)); // AVERROR(ENOMEM)
        }
        let mut window = [0f32; AC3_BLOCK_SIZE];
        kbd_window_init(&mut window, 5.0, AC3_BLOCK_SIZE);
        let mut dith_state = AVLFG::default();
        av_lfg_init(&mut dith_state, 0);

        let mut s = Self {
            preferred_stereo_downmix: -1,
            ltrt_center_mix_level: -1.0,
            ltrt_surround_mix_level: -1.0,
            loro_center_mix_level: -1.0,
            loro_surround_mix_level: -1.0,
            target_level: 0,
            drc_scale: 1.0,
            heavy_compression: 0,
            consistent_noise_generation: 0,
            downmix_layout: AVChannelLayout::EMPTY,
            err_recognition: 0,
            sample_rate: 0,
            bit_rate: 0,
            profile: 0,
            audio_service_type: 0,
            ch_layout: AVChannelLayout::EMPTY,
            tx_128,
            tx_256,
            dsp_in_channels: 0,
            dsp_out_channels: 0,
            dsp_downmix52: false,
            dsp_downmix51: false,
            frame_type: 0,
            substreamid: 0,
            superframe_size: 0,
            frame_size: 0,
            bit_rate_ctx: 0,
            sample_rate_ctx: 0,
            num_blocks: 6,
            bitstream_id: 0,
            bitstream_mode: 0,
            channel_mode: 0,
            lfe_on: 0,
            dialog_normalization: [0; 2],
            compression_exists: [0; 2],
            channel_map: 0,
            preferred_downmix: AC3_DMIXMOD_NOTINDICATED,
            center_mix_level: 5,
            center_mix_level_ltrt: 4,
            surround_mix_level: 6,
            surround_mix_level_ltrt: 4,
            lfe_mix_level_exists: 0,
            lfe_mix_level: 0,
            eac3: 0,
            eac3_subsbtreamid_found: 0,
            eac3_extension_type_a: 0,
            dolby_surround_mode: AC3_DSURMOD_NOTINDICATED,
            dolby_surround_ex_mode: AC3_DSUREXMOD_NOTINDICATED,
            dolby_headphone_mode: AC3_DHEADPHONMOD_NOTINDICATED,
            level_gain: [1.0; 2],
            snr_offset_strategy: 2,
            block_switch_syntax: 1,
            dither_flag_syntax: 1,
            bit_allocation_syntax: 1,
            fast_gain_syntax: 0,
            dba_syntax: 1,
            skip_syntax: 1,
            cpl_in_use: [0; AC3_MAX_BLOCKS],
            cpl_strategy_exists: [0; AC3_MAX_BLOCKS],
            channel_in_cpl: [0; AC3_MAX_CHANNELS],
            phase_flags_in_use: 0,
            phase_flags: [0; AC3_MAX_CPL_BANDS],
            num_cpl_bands: 0,
            cpl_band_struct: [0; AC3_MAX_CPL_BANDS],
            cpl_band_sizes: [0; AC3_MAX_CPL_BANDS],
            firstchincpl: 0,
            first_cpl_coords: [0; AC3_MAX_CHANNELS],
            cpl_coords: [[0; AC3_MAX_CPL_BANDS]; AC3_MAX_CHANNELS],
            spx_in_use: 0,
            channel_uses_spx: [0; AC3_MAX_CHANNELS],
            spx_atten_code: [-1; AC3_MAX_CHANNELS],
            spx_src_start_freq: 0,
            spx_dst_end_freq: 0,
            spx_dst_start_freq: 0,
            num_spx_bands: 0,
            spx_band_struct: [0; SPX_MAX_BANDS],
            spx_band_sizes: [0; SPX_MAX_BANDS],
            first_spx_coords: [1; AC3_MAX_CHANNELS],
            spx_noise_blend: [[0.0; SPX_MAX_BANDS]; AC3_MAX_CHANNELS],
            spx_signal_blend: [[0.0; SPX_MAX_BANDS]; AC3_MAX_CHANNELS],
            channel_uses_aht: [0; AC3_MAX_CHANNELS],
            pre_mantissa: [[[0; AC3_MAX_BLOCKS]; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            fbw_channels: 0,
            channels: 0,
            lfe_ch: 0,
            downmixed: 1,
            output_mode: 0,
            prev_output_mode: 0,
            out_channels: 0,
            prev_bit_rate: 0,
            dynamic_range: [1.0; 2],
            heavy_dynamic_range: [1.0; 2],
            start_freq: [0; AC3_MAX_CHANNELS],
            end_freq: [0; AC3_MAX_CHANNELS],
            num_rematrixing_bands: 0,
            rematrixing_flags: [0; 4],
            num_exp_groups: [0; AC3_MAX_CHANNELS],
            dexps: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            exp_strategy: [[0; AC3_MAX_CHANNELS]; AC3_MAX_BLOCKS],
            bit_alloc_params: AC3BitAllocParameters::default(),
            first_cpl_leak: 0,
            snr_offset: [0; AC3_MAX_CHANNELS],
            fast_gain: [0; AC3_MAX_CHANNELS],
            bap: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            psd: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            band_psd: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            mask: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            dba_mode: [0; AC3_MAX_CHANNELS],
            dba_nsegs: [0; AC3_MAX_CHANNELS],
            dba_offsets: [[0; 8]; AC3_MAX_CHANNELS],
            dba_lengths: [[0; 8]; AC3_MAX_CHANNELS],
            dba_values: [[0; 8]; AC3_MAX_CHANNELS],
            dither_flag: [0; AC3_MAX_CHANNELS],
            dith_state,
            block_switch: [0; AC3_MAX_CHANNELS],
            outptr: [OutPtr::output(0); AC3_MAX_CHANNELS],
            coeffs: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            transform_coeffs: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            delay: [[0.0; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS],
            window,
            tmp_output: [0.0; AC3_BLOCK_SIZE],
            output: [[0.0; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS],
            output_buffer: [[0.0; AC3_BLOCK_SIZE * AC3_MAX_BLOCKS]; EAC3_MAX_CHANNELS],
            xcfptr: [0; AC3_MAX_CHANNELS],
            dlyptr: [0; AC3_MAX_CHANNELS],
            downmix_coeffs: [[0.0; AC3_MAX_CHANNELS]; 2],
            pending_frame: None,
        };
        for i in 0..AC3_MAX_CHANNELS {
            s.xcfptr[i] = i;
            s.dlyptr[i] = i;
        }
        Ok(s)
    }

    /// `ac3_decode_flush()` (ac3dec_float.c): zero everything from
    /// `frame_type` down and re-seed the window/dither.
    pub fn ac3_decode_flush(&mut self) {
        // memset(&s->frame_type, 0, sizeof(*s) - offsetof(AC3DecodeContext, frame_type))
        self.frame_type = 0;
        self.substreamid = 0;
        self.superframe_size = 0;
        self.frame_size = 0;
        self.bit_rate_ctx = 0;
        self.sample_rate_ctx = 0;
        self.num_blocks = 0;
        self.bitstream_id = 0;
        self.bitstream_mode = 0;
        self.channel_mode = 0;
        self.lfe_on = 0;
        self.dialog_normalization = [0; 2];
        self.compression_exists = [0; 2];
        self.channel_map = 0;
        self.preferred_downmix = 0;
        self.center_mix_level = 0;
        self.center_mix_level_ltrt = 0;
        self.surround_mix_level = 0;
        self.surround_mix_level_ltrt = 0;
        self.lfe_mix_level_exists = 0;
        self.lfe_mix_level = 0;
        self.eac3 = 0;
        self.eac3_subsbtreamid_found = 0;
        self.eac3_extension_type_a = 0;
        self.dolby_surround_mode = 0;
        self.dolby_surround_ex_mode = 0;
        self.dolby_headphone_mode = 0;
        self.level_gain = [0.0; 2];
        self.snr_offset_strategy = 0;
        self.block_switch_syntax = 0;
        self.dither_flag_syntax = 0;
        self.bit_allocation_syntax = 0;
        self.fast_gain_syntax = 0;
        self.dba_syntax = 0;
        self.skip_syntax = 0;
        self.cpl_in_use = [0; AC3_MAX_BLOCKS];
        self.cpl_strategy_exists = [0; AC3_MAX_BLOCKS];
        self.channel_in_cpl = [0; AC3_MAX_CHANNELS];
        self.phase_flags_in_use = 0;
        self.phase_flags = [0; AC3_MAX_CPL_BANDS];
        self.num_cpl_bands = 0;
        self.cpl_band_struct = [0; AC3_MAX_CPL_BANDS];
        self.cpl_band_sizes = [0; AC3_MAX_CPL_BANDS];
        self.firstchincpl = 0;
        self.first_cpl_coords = [0; AC3_MAX_CHANNELS];
        self.cpl_coords = [[0; AC3_MAX_CPL_BANDS]; AC3_MAX_CHANNELS];
        self.spx_in_use = 0;
        self.channel_uses_spx = [0; AC3_MAX_CHANNELS];
        self.spx_atten_code = [0; AC3_MAX_CHANNELS];
        self.spx_src_start_freq = 0;
        self.spx_dst_end_freq = 0;
        self.spx_dst_start_freq = 0;
        self.num_spx_bands = 0;
        self.spx_band_struct = [0; SPX_MAX_BANDS];
        self.spx_band_sizes = [0; SPX_MAX_BANDS];
        self.first_spx_coords = [0; AC3_MAX_CHANNELS];
        self.spx_noise_blend = [[0.0; SPX_MAX_BANDS]; AC3_MAX_CHANNELS];
        self.spx_signal_blend = [[0.0; SPX_MAX_BANDS]; AC3_MAX_CHANNELS];
        self.channel_uses_aht = [0; AC3_MAX_CHANNELS];
        self.pre_mantissa = [[[0; AC3_MAX_BLOCKS]; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.fbw_channels = 0;
        self.channels = 0;
        self.lfe_ch = 0;
        self.downmixed = 0;
        self.output_mode = 0;
        self.prev_output_mode = 0;
        self.out_channels = 0;
        self.prev_bit_rate = 0;
        self.dynamic_range = [0.0; 2];
        self.heavy_dynamic_range = [0.0; 2];
        self.start_freq = [0; AC3_MAX_CHANNELS];
        self.end_freq = [0; AC3_MAX_CHANNELS];
        self.num_rematrixing_bands = 0;
        self.rematrixing_flags = [0; 4];
        self.num_exp_groups = [0; AC3_MAX_CHANNELS];
        self.dexps = [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.exp_strategy = [[0; AC3_MAX_CHANNELS]; AC3_MAX_BLOCKS];
        self.bit_alloc_params = AC3BitAllocParameters::default();
        self.first_cpl_leak = 0;
        self.snr_offset = [0; AC3_MAX_CHANNELS];
        self.fast_gain = [0; AC3_MAX_CHANNELS];
        self.bap = [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.psd = [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.band_psd = [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS];
        self.mask = [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS];
        self.dba_mode = [0; AC3_MAX_CHANNELS];
        self.dba_nsegs = [0; AC3_MAX_CHANNELS];
        self.dba_offsets = [[0; 8]; AC3_MAX_CHANNELS];
        self.dba_lengths = [[0; 8]; AC3_MAX_CHANNELS];
        self.dba_values = [[0; 8]; AC3_MAX_CHANNELS];
        self.dither_flag = [0; AC3_MAX_CHANNELS];
        self.block_switch = [0; AC3_MAX_CHANNELS];
        self.outptr = [OutPtr::output(0); AC3_MAX_CHANNELS];
        self.coeffs = [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.transform_coeffs = [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        self.delay = [[0.0; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS];
        self.tmp_output = [0.0; AC3_BLOCK_SIZE];
        self.output = [[0.0; AC3_BLOCK_SIZE]; EAC3_MAX_CHANNELS];
        self.output_buffer = [[0.0; AC3_BLOCK_SIZE * AC3_MAX_BLOCKS]; EAC3_MAX_CHANNELS];
        self.pending_frame = None;
        kbd_window_init(&mut self.window, 5.0, AC3_BLOCK_SIZE);
        av_lfg_init(&mut self.dith_state, 0);
    }
}

// ===========================================================================
// ac3dec_float.c / ac3dec.c: decoder body
// ===========================================================================

/// `ac3_downmix()` (ac3dec_float.c): apply the requested mono/stereo
/// downmix layout to the output channel layout.
fn ac3_downmix_layout(s: &mut AC3DecodeContext) {
    let mono = AVChannelLayout::from_mask(AV_CH_LAYOUT_MONO).unwrap_or_default();
    let stereo = AVChannelLayout::from_mask(AV_CH_LAYOUT_STEREO).unwrap_or_default();

    /* allow downmixing to stereo or mono */
    if s.ch_layout.nb_channels > 1 && s.downmix_layout.compare(&mono) == 0 {
        s.ch_layout = mono;
    } else if s.ch_layout.nb_channels > 2 && s.downmix_layout.compare(&stereo) == 0 {
        s.ch_layout = stereo;
    }
}

impl AC3DecodeContext {
    /// `parse_frame_header()` (ac3dec.c): parse the AC-3/E-AC-3 frame header
    /// and copy the decoding parameters into the context.
    fn parse_frame_header(&mut self, gbc: &mut GetBitContext) -> i32 {
        let mut hdr = AC3HeaderInfo::default();
        let err = ff_ac3_parse_header(gbc, &mut hdr);
        if err != 0 {
            return err;
        }

        /* get decoding parameters from header info */
        self.bit_alloc_params.sr_code = hdr.sr_code as i32;
        self.bitstream_id = hdr.bitstream_id as i32;
        self.bitstream_mode = hdr.bitstream_mode as i32;
        self.channel_mode = hdr.channel_mode as i32;
        self.lfe_on = hdr.lfe_on as i32;
        self.bit_alloc_params.sr_shift = hdr.sr_shift as i32;
        self.sample_rate_ctx = hdr.sample_rate as i32;
        self.bit_rate_ctx = hdr.bit_rate as i32;
        self.channels = hdr.channels as i32;
        self.fbw_channels = self.channels - self.lfe_on;
        self.lfe_ch = self.fbw_channels + 1;
        self.frame_size = hdr.frame_size as i32;
        self.superframe_size += self.frame_size;
        self.preferred_downmix = AC3_DMIXMOD_NOTINDICATED;
        if hdr.bitstream_id <= 10 {
            self.center_mix_level = hdr.center_mix_level;
            self.surround_mix_level = hdr.surround_mix_level;
        }
        self.center_mix_level_ltrt = 4; // -3.0dB
        self.surround_mix_level_ltrt = 4; // -3.0dB
        self.lfe_mix_level_exists = 0;
        self.num_blocks = hdr.num_blocks;
        self.frame_type = hdr.frame_type as i32;
        self.substreamid = hdr.substreamid;
        self.dolby_surround_mode = hdr.dolby_surround_mode;
        self.dolby_surround_ex_mode = AC3_DSUREXMOD_NOTINDICATED;
        self.dolby_headphone_mode = AC3_DHEADPHONMOD_NOTINDICATED;

        if self.lfe_on != 0 {
            let lc = self.lfe_ch as usize;
            self.start_freq[lc] = 0;
            self.end_freq[lc] = 7;
            self.num_exp_groups[lc] = 2;
            self.channel_in_cpl[lc] = 0;
        }

        if self.bitstream_id <= 10 {
            self.eac3 = 0;
            self.snr_offset_strategy = 2;
            self.block_switch_syntax = 1;
            self.dither_flag_syntax = 1;
            self.bit_allocation_syntax = 1;
            self.fast_gain_syntax = 0;
            self.first_cpl_leak = 0;
            self.dba_syntax = 1;
            self.skip_syntax = 1;
            self.channel_uses_aht = [0; AC3_MAX_CHANNELS];
            /* volume control params */
            for i in 0..if self.channel_mode != 0 { 1 } else { 2 } {
                self.dialog_normalization[i] = hdr.dialog_normalization[i] as i32;
                if self.dialog_normalization[i] == 0 {
                    self.dialog_normalization[i] = -31;
                }
                if self.target_level != 0 {
                    self.level_gain[i] = (2.0f32).powf(
                        (self.target_level - self.dialog_normalization[i]) as f32 / 6.0f32,
                    );
                }
                self.compression_exists[i] = hdr.compression_exists[i] as i32;
                if self.compression_exists[i] != 0 {
                    self.heavy_dynamic_range[i] =
                        heavy_dyn_tab()[hdr.heavy_dynamic_range[i] as usize];
                }
            }
            return 0;
        }
        // CONFIG_EAC3_DECODER is always on in this build.
        self.eac3 = 1;
        self.ff_eac3_parse_header(&hdr, gbc)
    }

    /// `set_downmix_coeffs()` (ac3dec.c): stereo downmixing coefficients
    /// (Section 7.8.2).
    fn set_downmix_coeffs(&mut self) -> i32 {
        let cmix = GAIN_LEVELS[self.center_mix_level as usize];
        let smix = GAIN_LEVELS[self.surround_mix_level as usize];
        let mut downmix_coeffs = [[0.0f32; AC3_MAX_CHANNELS]; 2];

        for i in 0..self.fbw_channels as usize {
            let dc = DEFAULT_COEFFS[self.channel_mode as usize][i];
            downmix_coeffs[0][i] = GAIN_LEVELS[dc[0] as usize];
            downmix_coeffs[1][i] = GAIN_LEVELS[dc[1] as usize];
        }
        if self.channel_mode > 1 && self.channel_mode & 1 != 0 {
            downmix_coeffs[0][1] = cmix;
            downmix_coeffs[1][1] = cmix;
        }
        if self.channel_mode == AC3_CHMODE_2F1R || self.channel_mode == AC3_CHMODE_3F1R {
            let nf = (self.channel_mode - 2) as usize;
            downmix_coeffs[0][nf] = smix * LEVEL_MINUS_3DB;
            downmix_coeffs[1][nf] = smix * LEVEL_MINUS_3DB;
        }
        if self.channel_mode == AC3_CHMODE_2F2R || self.channel_mode == AC3_CHMODE_3F2R {
            let nf = (self.channel_mode - 4) as usize;
            downmix_coeffs[0][nf] = smix;
            downmix_coeffs[1][nf + 1] = smix;
        }

        /* renormalize */
        let mut norm0 = 0.0f32;
        let mut norm1 = 0.0f32;
        for i in 0..self.fbw_channels as usize {
            norm0 += downmix_coeffs[0][i];
            norm1 += downmix_coeffs[1][i];
        }
        norm0 = 1.0f32 / norm0;
        norm1 = 1.0f32 / norm1;
        for i in 0..self.fbw_channels as usize {
            downmix_coeffs[0][i] *= norm0;
            downmix_coeffs[1][i] *= norm1;
        }

        if self.output_mode == AC3_CHMODE_MONO {
            for i in 0..self.fbw_channels as usize {
                downmix_coeffs[0][i] = (downmix_coeffs[0][i] + downmix_coeffs[1][i]) * LEVEL_MINUS_3DB;
            }
        }
        for i in 0..self.fbw_channels as usize {
            // FIXR12(x) == (float)(x) on the float path.
            self.downmix_coeffs[0][i] = downmix_coeffs[0][i];
            self.downmix_coeffs[1][i] = downmix_coeffs[1][i];
        }
        0
    }

    /// `decode_exponents()` (ac3dec.c): grouped exponent decoding
    /// (Section 7.1.3). `dexps` is the channel slice starting at the write
    /// offset (`start_freq + !!ch` upstream). An associated function (no
    /// `&self`) so the caller can pass `&mut self.dexps[..]` without a
    /// double borrow.
    fn decode_exponents(
        gbc: &mut GetBitContext,
        exp_strategy: i32,
        ngrps: i32,
        absexp: i32,
        dexps: &mut [i8],
    ) -> i32 {
        let mut dexp = [0i32; 256];
        let group_size = exp_strategy + if exp_strategy == EXP_D45 { 1 } else { 0 };

        /* unpack groups */
        let mut i = 0usize;
        for _grp in 0..ngrps {
            let expacc = gbc.get_bits(7) as i32;
            if expacc >= 125 {
                return AVERROR_INVALIDDATA;
            }
            let u = UNGROUP_3_IN_7_TAB[expacc as usize];
            dexp[i] = i32::from(u[0]);
            dexp[i + 1] = i32::from(u[1]);
            dexp[i + 2] = i32::from(u[2]);
            i += 3;
        }

        /* convert to absolute exps and expand groups */
        let mut prevexp = absexp;
        let mut j = 0usize;
        for i in 0..(ngrps * 3) as usize {
            prevexp += dexp[i] - 2;
            if prevexp as u32 > 24 {
                return AVERROR_INVALIDDATA;
            }
            match group_size {
                4 => {
                    dexps[j] = prevexp as i8;
                    j += 1;
                    dexps[j] = prevexp as i8;
                    j += 1;
                    dexps[j] = prevexp as i8;
                    j += 1;
                    dexps[j] = prevexp as i8;
                    j += 1;
                }
                2 => {
                    dexps[j] = prevexp as i8;
                    j += 1;
                    dexps[j] = prevexp as i8;
                    j += 1;
                }
                _ => {
                    dexps[j] = prevexp as i8;
                    j += 1;
                }
            }
        }
        0
    }

    /// `calc_transform_coeffs_cpl()` (ac3dec.c): uncouple the coupled
    /// channels (Section 7.4.3).
    fn calc_transform_coeffs_cpl(&mut self) {
        let mut bin = self.start_freq[CPL_CH];
        for band in 0..self.num_cpl_bands {
            let band_start = bin;
            let band_end = bin + self.cpl_band_sizes[band as usize] as i32;
            for ch in 1..=self.fbw_channels {
                if self.channel_in_cpl[ch as usize] != 0 {
                    let cpl_coord = self.cpl_coords[ch as usize][band as usize] as f32
                        * (1.0f32 / (1i32 << 23) as f32);
                    for b in band_start..band_end {
                        let bu = b as usize;
                        self.coeffs[ch as usize][bu] = self.coeffs[CPL_CH][bu] * cpl_coord;
                    }
                    if ch == 2 && self.phase_flags[band as usize] != 0 {
                        for b in band_start..band_end {
                            let bu = b as usize;
                            self.coeffs[2][bu] = -self.coeffs[2][bu];
                        }
                    }
                }
            }
            bin = band_end;
        }
    }

    /// `dequantize_coeff()` (ac3dec.c): `mantissa * 2^-exponent`.
    #[inline]
    fn dequantize_coeff(mantissa: i32, exponent: i32, _coeff_bits: i32) -> f32 {
        mantissa as f32 * SCALE_FACTORS[exponent as usize]
    }

    /// `ac3_decode_transform_coeffs_ch()` (ac3dec.c): mantissa decoding for
    /// one channel (Section 7.3).
    fn ac3_decode_transform_coeffs_ch(
        &mut self,
        ch_index: usize,
        m: &mut MantGroups,
        gbc: &mut GetBitContext,
    ) {
        let start_freq = self.start_freq[ch_index];
        let end_freq = self.end_freq[ch_index];
        let dither = ch_index == CPL_CH || self.dither_flag[ch_index] != 0;

        for freq in start_freq..end_freq {
            let fu = freq as usize;
            let bap = self.bap[ch_index][fu];
            let mantissa: i32;
            match bap {
                0 => {
                    /* random noise with approximate range of -0.707 to 0.707 */
                    if dither {
                        mantissa = (((av_lfg_get(&mut self.dith_state) >> 8) * 181) >> 8) as i32
                            - 5931008;
                    } else {
                        mantissa = 0;
                    }
                }
                1 => {
                    if m.b1 != 0 {
                        m.b1 -= 1;
                        mantissa = m.b1_mant[m.b1 as usize];
                    } else {
                        let bits = gbc.get_bits(5) as usize;
                        let mm = BAP1_MANTISSAS[bits];
                        mantissa = mm[0];
                        m.b1_mant[1] = mm[1];
                        m.b1_mant[0] = mm[2];
                        m.b1 = 2;
                    }
                }
                2 => {
                    if m.b2 != 0 {
                        m.b2 -= 1;
                        mantissa = m.b2_mant[m.b2 as usize];
                    } else {
                        let bits = gbc.get_bits(7) as usize;
                        let mm = BAP2_MANTISSAS[bits];
                        mantissa = mm[0];
                        m.b2_mant[1] = mm[1];
                        m.b2_mant[0] = mm[2];
                        m.b2 = 2;
                    }
                }
                3 => {
                    mantissa = BAP3_MANTISSAS[gbc.get_bits(3) as usize];
                }
                4 => {
                    if m.b4 != 0 {
                        m.b4 = 0;
                        mantissa = m.b4_mant;
                    } else {
                        let bits = gbc.get_bits(7) as usize;
                        let mm = BAP4_MANTISSAS[bits];
                        mantissa = mm[0];
                        m.b4_mant = mm[1];
                        m.b4 = 1;
                    }
                }
                5 => {
                    mantissa = BAP5_MANTISSAS[gbc.get_bits(4) as usize];
                }
                _ => {
                    /* 6 to 15: shift mantissa and sign-extend it. */
                    let mut bap = bap as i32;
                    if bap > 15 {
                        bap = 15;
                    }
                    let qbits = QUANTIZATION_TAB[bap as usize] as i32;
                    mantissa = (gbc.get_sbits(qbits) as u32).wrapping_shl((24 - qbits) as u32)
                        as i32;
                }
            }
            let exp = self.dexps[ch_index][fu] as i32;
            let coeff = Self::dequantize_coeff(mantissa, exp, 0);
            self.coeffs[ch_index][fu] = coeff;
        }
    }

    /// `remove_dithering()` (ac3dec.c): zero the dithered coupling-range
    /// coefficients of non-dithered coupled channels (Section 7.3.4).
    fn remove_dithering(&mut self) {
        for ch in 1..=self.fbw_channels {
            let cu = ch as usize;
            if self.dither_flag[cu] == 0 && self.channel_in_cpl[cu] != 0 {
                for i in self.start_freq[CPL_CH]..self.end_freq[CPL_CH] {
                    let iu = i as usize;
                    if self.bap[CPL_CH][iu] == 0 {
                        self.coeffs[cu][iu] = 0.0;
                    }
                }
            }
        }
    }

    /// `decode_transform_coeffs_ch()` (ac3dec.c): per-block wrapper
    /// (AHT-aware).
    fn decode_transform_coeffs_ch(
        &mut self,
        blk: i32,
        ch: usize,
        m: &mut MantGroups,
        gbc: &mut GetBitContext,
    ) {
        if self.channel_uses_aht[ch] == 0 {
            self.ac3_decode_transform_coeffs_ch(ch, m, gbc);
        } else {
            /* if AHT is used, mantissas for all blocks are encoded in the first
               block of the frame. */
            if blk == 0 {
                self.ff_eac3_decode_transform_coeffs_aht_ch(ch, gbc);
            }
            for bin in self.start_freq[ch]..self.end_freq[ch] {
                let bu = bin as usize;
                let coeff = Self::dequantize_coeff(
                    self.pre_mantissa[ch][bu][blk as usize],
                    self.dexps[ch][bu] as i32,
                    0,
                );
                self.coeffs[ch][bu] = coeff;
            }
        }
    }

    /// `decode_transform_coeffs()` (ac3dec.c): all channels + coupling +
    /// zero padding.
    fn decode_transform_coeffs(&mut self, blk: i32, gbc: &mut GetBitContext) {
        let mut m = MantGroups::default();
        let mut got_cplchan = false;

        for ch in 1..=self.channels {
            let cu = ch as usize;
            /* transform coefficients for full-bandwidth channel */
            self.decode_transform_coeffs_ch(blk, cu, &mut m, gbc);
            /* transform coefficients for coupling channel come right after the
               coefficients for the first coupled channel */
            let end;
            if self.channel_in_cpl[cu] != 0 {
                if !got_cplchan {
                    self.decode_transform_coeffs_ch(blk, CPL_CH, &mut m, gbc);
                    self.calc_transform_coeffs_cpl();
                    got_cplchan = true;
                }
                end = self.end_freq[CPL_CH];
            } else {
                end = self.end_freq[cu];
            }
            let mut e = end;
            while e < AC3_MAX_COEFS as i32 {
                self.coeffs[cu][e as usize] = 0.0;
                e += 1;
            }
        }

        /* zero the dithered coefficients for appropriate channels */
        self.remove_dithering();
    }

    /// `do_rematrixing()` (ac3dec.c): stereo rematrixing (Section 7.5.4).
    fn do_rematrixing(&mut self) {
        let end = self.end_freq[1].min(self.end_freq[2]);
        for bnd in 0..self.num_rematrixing_bands {
            if self.rematrixing_flags[bnd as usize] != 0 {
                let bndend = end.min(REMATRIX_BAND_TAB[(bnd + 1) as usize] as i32);
                for i in REMATRIX_BAND_TAB[bnd as usize] as i32..bndend {
                    let iu = i as usize;
                    let tmp0 = self.coeffs[1][iu];
                    self.coeffs[1][iu] += self.coeffs[2][iu];
                    self.coeffs[2][iu] = tmp0 - self.coeffs[2][iu];
                }
            }
        }
    }

    /// `do_imdct()` (ac3dec.c): inverse MDCT + window overlap-add
    /// (Section 7.9.4).
    fn do_imdct(&mut self, channels: i32, offset: i32) {
        let AC3DecodeContext {
            tx_128,
            tx_256,
            block_switch,
            transform_coeffs,
            delay,
            tmp_output,
            window,
            outptr,
            output,
            output_buffer,
            ..
        } = self;

        for ch in 1..=channels {
            let chu = ch as usize;
            let du = (ch - 1 + offset) as usize;
            if block_switch[chu] != 0 {
                let tx = tx_128.as_mut().expect("tx_128 initialized");
                /* even coefficients -> tmp_output[0..128] */
                for i in 0..128 {
                    tmp_output[128 + i] = transform_coeffs[chu][2 * i];
                }
                {
                    let (dst, src) = tmp_output.split_at_mut(128);
                    tx.run(dst, src, 4);
                }
                {
                    let p = outptr[chu - 1];
                    let dst: &mut [f32] = match p.buf {
                        0 => &mut output[p.plane][p.off..p.off + AC3_BLOCK_SIZE],
                        _ => &mut output_buffer[p.plane][p.off..p.off + AC3_BLOCK_SIZE],
                    };
                    vector_fmul_window(dst, &delay[du][..128], &tmp_output[..128], window, 128);
                }
                /* odd coefficients -> delay */
                for i in 0..128 {
                    tmp_output[128 + i] = transform_coeffs[chu][2 * i + 1];
                }
                {
                    let (_, src) = tmp_output.split_at_mut(128);
                    tx.run(&mut delay[du][..128], src, 4);
                }
            } else {
                let tx = tx_256.as_mut().expect("tx_256 initialized");
                tx.run(tmp_output, &transform_coeffs[chu][..AC3_BLOCK_SIZE], 4);
                {
                    let p = outptr[chu - 1];
                    let dst: &mut [f32] = match p.buf {
                        0 => &mut output[p.plane][p.off..p.off + AC3_BLOCK_SIZE],
                        _ => &mut output_buffer[p.plane][p.off..p.off + AC3_BLOCK_SIZE],
                    };
                    vector_fmul_window(dst, &delay[du][..128], &tmp_output[..128], window, 128);
                }
                delay[du][..128].copy_from_slice(&tmp_output[128..256]);
            }
        }
    }

    /// `ac3_upmix_delay()` (ac3dec.c): upmix delay samples from stereo to
    /// the original channel layout.
    fn ac3_upmix_delay(&mut self) {
        match self.channel_mode {
            AC3_CHMODE_DUALMONO | AC3_CHMODE_STEREO => {
                /* upmix mono to stereo */
                let (d0, rest) = self.delay.split_at_mut(1);
                rest[0].copy_from_slice(&d0[0]);
            }
            AC3_CHMODE_2F2R => {
                self.delay[3] = [0.0; AC3_BLOCK_SIZE];
                self.delay[2] = [0.0; AC3_BLOCK_SIZE];
            }
            AC3_CHMODE_2F1R => {
                self.delay[2] = [0.0; AC3_BLOCK_SIZE];
            }
            AC3_CHMODE_3F2R => {
                self.delay[4] = [0.0; AC3_BLOCK_SIZE];
                self.delay[3] = [0.0; AC3_BLOCK_SIZE];
                let (d01, rest) = self.delay.split_at_mut(2);
                rest[0].copy_from_slice(&d01[1]);
                self.delay[1] = [0.0; AC3_BLOCK_SIZE];
            }
            AC3_CHMODE_3F1R => {
                self.delay[3] = [0.0; AC3_BLOCK_SIZE];
                let (d01, rest) = self.delay.split_at_mut(2);
                rest[0].copy_from_slice(&d01[1]);
                self.delay[1] = [0.0; AC3_BLOCK_SIZE];
            }
            AC3_CHMODE_3F => {
                let (d01, rest) = self.delay.split_at_mut(2);
                rest[0].copy_from_slice(&d01[1]);
                self.delay[1] = [0.0; AC3_BLOCK_SIZE];
            }
            _ => {}
        }
    }
}

/// `mant_groups` (ac3dec.c).
#[derive(Default, Clone, Copy)]
struct MantGroups {
    b1_mant: [i32; 2],
    b2_mant: [i32; 2],
    b4_mant: i32,
    b1: i32,
    b2: i32,
    b4: i32,
}

/// `decode_band_structure()` (ac3dec.c): decode the band structure for
/// coupling / spectral extension / enhanced coupling.
///
/// `band_struct` is the full array; the C pointer is advanced by
/// `start_subband + 1`, reproduced with the offset here.
#[allow(clippy::too_many_arguments)]
fn decode_band_structure(
    gbc: &mut GetBitContext,
    blk: i32,
    eac3: i32,
    ecpl: i32,
    start_subband: i32,
    end_subband: i32,
    default_band_struct: &[u8],
    num_bands: Option<&mut i32>,
    band_sizes: Option<&mut [u8]>,
    band_struct: &mut [u8],
    band_struct_size: usize,
) {
    let n_subbands = end_subband - start_subband;
    let mut bnd_sz = [0u8; 22];

    if blk == 0 {
        band_struct[..band_struct_size].copy_from_slice(&default_band_struct[..band_struct_size]);
    }

    debug_assert!(band_struct_size >= start_subband as usize + n_subbands as usize);

    let base = (start_subband + 1) as usize;

    /* decode band structure from bitstream or use default */
    if eac3 == 0 || gbc.get_bits1() != 0 {
        for subbnd in 0..n_subbands - 1 {
            band_struct[base + subbnd as usize] = gbc.get_bits1() as u8;
        }
    }

    /* calculate number of bands and band sizes based on band structure.
       note that the first 4 subbands in enhanced coupling span only 6 bins
       instead of 12. */
    let mut n_bands = 0i32;
    if num_bands.is_some() || band_sizes.is_some() {
        n_bands = n_subbands;
        bnd_sz[0] = if ecpl != 0 { 6 } else { 12 };
        let mut bnd = 0usize;
        for subbnd in 1..n_subbands {
            let subbnd_size = if ecpl != 0 && subbnd < 4 { 6 } else { 12 };
            if band_struct[base + (subbnd - 1) as usize] != 0 {
                n_bands -= 1;
                bnd_sz[bnd] += subbnd_size as u8;
            } else {
                bnd += 1;
                bnd_sz[bnd] = subbnd_size as u8;
            }
        }
    }

    /* set optional output params */
    if let Some(nb) = num_bands {
        *nb = n_bands;
    }
    if let Some(bs) = band_sizes {
        let n = n_bands as usize;
        bs[..n].copy_from_slice(&bnd_sz[..n]);
    }
}

impl AC3DecodeContext {
    /// `spx_strategy()` (ac3dec.c): spectral extension strategy.
    fn spx_strategy(&mut self, blk: i32, gbc: &mut GetBitContext) -> i32 {
        /* determine which channels use spx */
        if self.channel_mode == AC3_CHMODE_MONO {
            self.channel_uses_spx[1] = 1;
        } else {
            let mut channel_uses_spx = gbc.get_bits(self.fbw_channels);
            for ch in (1..=self.fbw_channels).rev() {
                self.channel_uses_spx[ch as usize] = (channel_uses_spx & 1) as u8;
                channel_uses_spx >>= 1;
            }
        }

        /* get the frequency bins of the spx copy region and the spx start
           and end subbands */
        let dst_start_freq = gbc.get_bits(2) as i32;
        let mut start_subband = gbc.get_bits(3) as i32 + 2;
        if start_subband > 7 {
            start_subband += start_subband - 7;
        }
        let mut end_subband = gbc.get_bits(3) as i32 + 5;
        if end_subband > 7 {
            end_subband += end_subband - 7;
        }
        let dst_start_freq = dst_start_freq * 12 + 25;
        let src_start_freq = start_subband * 12 + 25;
        let dst_end_freq = end_subband * 12 + 25;

        /* check validity of spx ranges */
        if start_subband >= end_subband {
            return AVERROR_INVALIDDATA;
        }
        if dst_start_freq >= src_start_freq {
            return AVERROR_INVALIDDATA;
        }

        self.spx_dst_start_freq = dst_start_freq;
        self.spx_src_start_freq = src_start_freq;
        self.spx_dst_end_freq = dst_end_freq;

        let mut nb = 0i32;
        let mut sizes = [0u8; SPX_MAX_BANDS];
        let mut bstruct = [0u8; SPX_MAX_BANDS];
        decode_band_structure(
            gbc,
            blk,
            self.eac3,
            0,
            start_subband,
            end_subband,
            &EAC3_DEFAULT_SPX_BAND_STRUCT,
            Some(&mut nb),
            Some(&mut sizes),
            &mut bstruct,
            SPX_MAX_BANDS,
        );
        self.num_spx_bands = nb;
        self.spx_band_sizes = sizes;
        self.spx_band_struct = bstruct;
        0
    }

    /// `spx_coordinates()` (ac3dec.c): spectral extension coordinates.
    fn spx_coordinates(&mut self, gbc: &mut GetBitContext) {
        let fbw_channels = self.fbw_channels;
        for ch in 1..=fbw_channels {
            let cu = ch as usize;
            if self.channel_uses_spx[cu] != 0 {
                if self.first_spx_coords[cu] != 0 || gbc.get_bits1() != 0 {
                    self.first_spx_coords[cu] = 0;
                    let spx_blend = gbc.get_bits(5) as f32 * (1.0f32 / 32.0f32);
                    let master_spx_coord = gbc.get_bits(2) as i32 * 3;

                    let mut bin = self.spx_src_start_freq;
                    for bnd in 0..self.num_spx_bands {
                        let bu = bnd as usize;
                        let bandsize = self.spx_band_sizes[bu] as i32;
                        /* calculate blending factors */
                        let mut nratio = (bin + (bandsize >> 1)) as f32
                            / self.spx_dst_end_freq as f32
                            - spx_blend;
                        nratio = av_clipf(nratio, 0.0f32, 1.0f32);
                        let nblend = (3.0f32 * nratio).sqrt();
                        let sblend = (1.0f32 - nratio).sqrt();

                        bin += bandsize;

                        /* decode spx coordinates */
                        let spx_coord_exp = gbc.get_bits(4) as i32;
                        let mut spx_coord_mant = gbc.get_bits(2) as i32;
                        if spx_coord_exp == 15 {
                            spx_coord_mant <<= 1;
                        } else {
                            spx_coord_mant += 4;
                        }
                        spx_coord_mant <<= 25 - spx_coord_exp - master_spx_coord;

                        /* multiply noise and signal blending factors by spx coordinate */
                        let spx_coord = spx_coord_mant as f32 * (1.0f32 / (1i32 << 23) as f32);
                        self.spx_noise_blend[cu][bu] = nblend * spx_coord;
                        self.spx_signal_blend[cu][bu] = sblend * spx_coord;
                    }
                }
            } else {
                self.first_spx_coords[cu] = 1;
            }
        }
    }

    /// `coupling_strategy()` (ac3dec.c).
    fn coupling_strategy(
        &mut self,
        blk: i32,
        bit_alloc_stages: &mut [u8],
        gbc: &mut GetBitContext,
    ) -> i32 {
        let fbw_channels = self.fbw_channels;
        let channel_mode = self.channel_mode;

        bit_alloc_stages[..AC3_MAX_CHANNELS].fill(3);
        if self.eac3 == 0 {
            self.cpl_in_use[blk as usize] = gbc.get_bits1() as i32;
        }
        if self.cpl_in_use[blk as usize] != 0 {
            /* coupling in use */
            let cpl_start_subband;
            let cpl_end_subband;

            if channel_mode < AC3_CHMODE_STEREO {
                return AVERROR_INVALIDDATA;
            }

            /* check for enhanced coupling */
            if self.eac3 != 0 && gbc.get_bits1() != 0 {
                return AVERROR_PATCHWELCOME;
            }

            /* determine which channels are coupled */
            if self.eac3 != 0 && self.channel_mode == AC3_CHMODE_STEREO {
                self.channel_in_cpl[1] = 1;
                self.channel_in_cpl[2] = 1;
            } else {
                for ch in 1..=fbw_channels {
                    self.channel_in_cpl[ch as usize] = gbc.get_bits1() as i32;
                }
            }

            /* phase flags in use */
            if channel_mode == AC3_CHMODE_STEREO {
                self.phase_flags_in_use = gbc.get_bits1() as i32;
            }

            /* coupling frequency range */
            cpl_start_subband = gbc.get_bits(4) as i32;
            cpl_end_subband = if self.spx_in_use != 0 {
                (self.spx_src_start_freq - 37) / 12
            } else {
                gbc.get_bits(4) as i32 + 3
            };
            if cpl_start_subband >= cpl_end_subband {
                return AVERROR_INVALIDDATA;
            }
            self.start_freq[CPL_CH] = cpl_start_subband * 12 + 37;
            self.end_freq[CPL_CH] = cpl_end_subband * 12 + 37;

            let mut nb = 0i32;
            let mut sizes = [0u8; AC3_MAX_CPL_BANDS];
            let mut bstruct = [0u8; AC3_MAX_CPL_BANDS];
            decode_band_structure(
                gbc,
                blk,
                self.eac3,
                0,
                cpl_start_subband,
                cpl_end_subband,
                &DEFAULT_CPL_BAND_STRUCT,
                Some(&mut nb),
                Some(&mut sizes),
                &mut bstruct,
                AC3_MAX_CPL_BANDS,
            );
            self.num_cpl_bands = nb;
            self.cpl_band_sizes = sizes;
            self.cpl_band_struct = bstruct;
        } else {
            /* coupling not in use */
            for ch in 1..=fbw_channels {
                let cu = ch as usize;
                self.channel_in_cpl[cu] = 0;
                self.first_cpl_coords[cu] = 1;
            }
            self.first_cpl_leak = self.eac3;
            self.phase_flags_in_use = 0;
        }
        0
    }

    /// `coupling_coordinates()` (ac3dec.c).
    fn coupling_coordinates(&mut self, blk: i32, gbc: &mut GetBitContext) -> i32 {
        let fbw_channels = self.fbw_channels;
        let mut cpl_coords_exist = 0;

        for ch in 1..=fbw_channels {
            let cu = ch as usize;
            if self.channel_in_cpl[cu] != 0 {
                if (self.eac3 != 0 && self.first_cpl_coords[cu] != 0) || gbc.get_bits1() != 0 {
                    self.first_cpl_coords[cu] = 0;
                    cpl_coords_exist = 1;
                    let master_cpl_coord = 3 * gbc.get_bits(2) as i32;
                    for bnd in 0..self.num_cpl_bands {
                        let bu = bnd as usize;
                        let cpl_coord_exp = gbc.get_bits(4) as i32;
                        let cpl_coord_mant = gbc.get_bits(4) as i32;
                        let mut v = if cpl_coord_exp == 15 {
                            cpl_coord_mant << 22
                        } else {
                            (cpl_coord_mant + 16) << 21
                        };
                        v >>= cpl_coord_exp + master_cpl_coord;
                        self.cpl_coords[cu][bu] = v;
                    }
                } else if blk == 0 {
                    return AVERROR_INVALIDDATA;
                }
            } else {
                /* channel not in coupling */
                self.first_cpl_coords[cu] = 1;
            }
        }
        /* phase flags */
        if self.channel_mode == AC3_CHMODE_STEREO && cpl_coords_exist != 0 {
            for bnd in 0..self.num_cpl_bands {
                let bu = bnd as usize;
                self.phase_flags[bu] = if self.phase_flags_in_use != 0 {
                    gbc.get_bits1() as i32
                } else {
                    0
                };
            }
        }
        0
    }

    /// `ff_ac3dsp_downmix()` kernel dispatch over gathered sample slices.
    fn ff_ac3dsp_downmix_slices(
        &mut self,
        samples: &mut [&mut [f32]],
        out_ch: i32,
        in_ch: i32,
        len: i32,
    ) {
        if self.dsp_in_channels != in_ch || self.dsp_out_channels != out_ch {
            let m = &self.downmix_coeffs;
            let mut d52 = false;
            let mut d51 = false;
            if in_ch == 5 && out_ch == 2 {
                if m[1][0] == 0.0
                    && m[0][2] == 0.0
                    && m[1][3] == 0.0
                    && m[0][4] == 0.0
                    && m[0][1] == m[1][1]
                    && m[0][0] == m[1][2]
                {
                    d52 = true;
                }
            } else if in_ch == 5 && out_ch == 1 {
                if m[0][0] == m[0][2] && m[0][3] == m[0][4] {
                    d51 = true;
                }
            }
            self.dsp_in_channels = in_ch;
            self.dsp_out_channels = out_ch;
            self.dsp_downmix52 = d52;
            self.dsp_downmix51 = d51;
        }
        let m = &self.downmix_coeffs;
        let len_u = len as usize;
        if self.dsp_downmix52 {
            ac3_downmix_5_to_2_symmetric(samples, m, len_u);
        } else if self.dsp_downmix51 {
            ac3_downmix_5_to_1_symmetric(samples, m, len_u);
        } else {
            ac3_downmix_c(samples, m, out_ch, in_ch, len);
        }
    }

    /// Downmix the transform coefficients (`xcfptr + 1` upstream).
    fn downmix_transform_coeffs(&mut self, out_ch: i32, in_ch: i32, len: i32) {
        let in_ch_u = in_ch as usize;
        let len_u = len as usize;
        let mut tmp = [[0.0f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS];
        for j in 0..in_ch_u {
            tmp[j][..len_u].copy_from_slice(&self.transform_coeffs[j + 1][..len_u]);
        }
        {
            let mut refs: Vec<&mut [f32]> = tmp
                .iter_mut()
                .take(in_ch_u)
                .map(|v| v.as_mut_slice())
                .collect();
            let r = refs.as_mut_slice();
            self.ff_ac3dsp_downmix_slices(r, out_ch, in_ch, len);
        }
        for j in 0..out_ch as usize {
            self.transform_coeffs[j + 1][..len_u].copy_from_slice(&tmp[j][..len_u]);
        }
    }

    /// Downmix the delay samples (`dlyptr` upstream).
    fn downmix_delay(&mut self, out_ch: i32, in_ch: i32, len: i32) {
        let in_ch_u = in_ch as usize;
        let len_u = len as usize;
        let mut tmp = [[0.0f32; AC3_BLOCK_SIZE]; AC3_MAX_CHANNELS];
        for j in 0..in_ch_u {
            tmp[j][..len_u].copy_from_slice(&self.delay[j][..len_u]);
        }
        {
            let mut refs: Vec<&mut [f32]> = tmp
                .iter_mut()
                .take(in_ch_u)
                .map(|v| v.as_mut_slice())
                .collect();
            let r = refs.as_mut_slice();
            self.ff_ac3dsp_downmix_slices(r, out_ch, in_ch, len);
        }
        for j in 0..out_ch as usize {
            self.delay[j][..len_u].copy_from_slice(&tmp[j][..len_u]);
        }
    }

    /// Downmix the time-domain output planes (`outptr` upstream).
    fn downmix_outptr(&mut self, out_ch: i32, in_ch: i32, len: i32) {
        let in_ch_u = in_ch as usize;
        let len_u = len as usize;
        let mut tmp = [[0.0f32; AC3_BLOCK_SIZE]; AC3_MAX_CHANNELS];
        for j in 0..in_ch_u {
            let p = self.outptr[j];
            for i in 0..len_u {
                tmp[j][i] = if p.buf == 0 {
                    self.output[p.plane][p.off + i]
                } else {
                    self.output_buffer[p.plane][p.off + i]
                };
            }
        }
        {
            let mut refs: Vec<&mut [f32]> = tmp
                .iter_mut()
                .take(in_ch_u)
                .map(|v| v.as_mut_slice())
                .collect();
            let r = refs.as_mut_slice();
            self.ff_ac3dsp_downmix_slices(r, out_ch, in_ch, len);
        }
        for j in 0..out_ch as usize {
            let p = self.outptr[j];
            for i in 0..len_u {
                let v = tmp[j][i];
                if p.buf == 0 {
                    self.output[p.plane][p.off + i] = v;
                } else {
                    self.output_buffer[p.plane][p.off + i] = v;
                }
            }
        }
    }

    /// Copy `len` samples from an `OutPtr` into `output_buffer[dst_plane]`
    /// at `dst_off` (the C `memcpy(s->output_buffer[ch+offset] + ..., output[ch], ...)`).
    fn copy_outptr_to_output_buffer(
        &mut self,
        src: OutPtr,
        dst_plane: usize,
        dst_off: usize,
        len: usize,
    ) {
        for i in 0..len {
            let v = if src.buf == 0 {
                self.output[src.plane][src.off + i]
            } else {
                self.output_buffer[src.plane][src.off + i]
            };
            self.output_buffer[dst_plane][dst_off + i] = v;
        }
    }
}

impl AC3DecodeContext {
    /// `decode_audio_block()` (ac3dec.c): decode one audio block.
    fn decode_audio_block(&mut self, blk: i32, offset: i32, gbc: &mut GetBitContext) -> i32 {
        let fbw_channels = self.fbw_channels;
        let channel_mode = self.channel_mode;
        let mut bit_alloc_stages = [0u8; AC3_MAX_CHANNELS];

        /* block switch flags */
        let mut different_transforms = 0;
        if self.block_switch_syntax != 0 {
            for ch in 1..=fbw_channels {
                let cu = ch as usize;
                self.block_switch[cu] = gbc.get_bits1() as i32;
                if ch > 1 && self.block_switch[cu] != self.block_switch[1] {
                    different_transforms = 1;
                }
            }
        }

        /* dithering flags */
        if self.dither_flag_syntax != 0 {
            for ch in 1..=fbw_channels {
                self.dither_flag[ch as usize] = gbc.get_bits1() as i32;
            }
        }

        /* dynamic range */
        let mut i = if self.channel_mode == 0 { 1 } else { 0 };
        loop {
            if gbc.get_bits1() != 0 {
                /* Allow asymmetric application of DRC when drc_scale > 1.
                   Amplification of quiet sounds is enhanced */
                let range_bits = gbc.get_bits(8) as i32;
                let range = dyn_tab()[range_bits as usize];
                if range_bits <= 127 || self.drc_scale <= 1.0 {
                    self.dynamic_range[i] = range.powf(self.drc_scale);
                } else {
                    self.dynamic_range[i] = range;
                }
            } else if blk == 0 {
                self.dynamic_range[i] = 1.0f32; // AC3_DYNAMIC_RANGE1
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }

        /* spectral extension strategy */
        if self.eac3 != 0 && (blk == 0 || gbc.get_bits1() != 0) {
            self.spx_in_use = gbc.get_bits1() as i32;
            if self.spx_in_use != 0 {
                let ret = self.spx_strategy(blk, gbc);
                if ret < 0 {
                    return ret;
                }
            }
        }
        if self.eac3 == 0 || self.spx_in_use == 0 {
            self.spx_in_use = 0;
            for ch in 1..=fbw_channels {
                let cu = ch as usize;
                self.channel_uses_spx[cu] = 0;
                self.first_spx_coords[cu] = 1;
            }
        }

        /* spectral extension coordinates */
        if self.spx_in_use != 0 {
            self.spx_coordinates(gbc);
        }

        /* coupling strategy */
        let cpl_strategy_present = if self.eac3 != 0 {
            self.cpl_strategy_exists[blk as usize] != 0
        } else {
            gbc.get_bits1() != 0
        };
        if cpl_strategy_present {
            let ret = self.coupling_strategy(blk, &mut bit_alloc_stages, gbc);
            if ret < 0 {
                return ret;
            }
        } else if self.eac3 == 0 {
            if blk == 0 {
                return AVERROR_INVALIDDATA;
            } else {
                self.cpl_in_use[blk as usize] = self.cpl_in_use[(blk - 1) as usize];
            }
        }
        let cpl_in_use = self.cpl_in_use[blk as usize];

        /* coupling coordinates */
        if cpl_in_use != 0 {
            let ret = self.coupling_coordinates(blk, gbc);
            if ret < 0 {
                return ret;
            }
        }

        /* stereo rematrixing strategy and band structure */
        if channel_mode == AC3_CHMODE_STEREO {
            if (self.eac3 != 0 && blk == 0) || gbc.get_bits1() != 0 {
                self.num_rematrixing_bands = 4;
                if cpl_in_use != 0 && self.start_freq[CPL_CH] <= 61 {
                    self.num_rematrixing_bands -= 1 + if self.start_freq[CPL_CH] == 37 { 1 } else { 0 };
                } else if self.spx_in_use != 0 && self.spx_src_start_freq <= 61 {
                    self.num_rematrixing_bands -= 1;
                }
                for bnd in 0..self.num_rematrixing_bands {
                    self.rematrixing_flags[bnd as usize] = gbc.get_bits1() as i32;
                }
            } else if blk == 0 {
                self.num_rematrixing_bands = 0;
            }
        }

        /* exponent strategies for each channel */
        let ch_start = if cpl_in_use != 0 { 0 } else { 1 };
        for ch in ch_start..=self.channels {
            let cu = ch as usize;
            if self.eac3 == 0 {
                self.exp_strategy[blk as usize][cu] =
                    gbc.get_bits(2 - if ch == self.lfe_ch { 1 } else { 0 }) as i32;
            }
            if self.exp_strategy[blk as usize][cu] != EXP_REUSE {
                bit_alloc_stages[cu] = 3;
            }
        }

        /* channel bandwidth */
        for ch in 1..=fbw_channels {
            let cu = ch as usize;
            self.start_freq[cu] = 0;
            if self.exp_strategy[blk as usize][cu] != EXP_REUSE {
                let prev = self.end_freq[cu];
                if self.channel_in_cpl[cu] != 0 {
                    self.end_freq[cu] = self.start_freq[CPL_CH];
                } else if self.channel_uses_spx[cu] != 0 {
                    self.end_freq[cu] = self.spx_src_start_freq;
                } else {
                    let bandwidth_code = gbc.get_bits(6) as i32;
                    if bandwidth_code > 60 {
                        return AVERROR_INVALIDDATA;
                    }
                    self.end_freq[cu] = bandwidth_code * 3 + 73;
                }
                let group_size = 3 << (self.exp_strategy[blk as usize][cu] - 1);
                self.num_exp_groups[cu] = (self.end_freq[cu] + group_size - 4) / group_size;
                if blk > 0 && self.end_freq[cu] != prev {
                    bit_alloc_stages[..AC3_MAX_CHANNELS].fill(3);
                }
            }
        }
        if cpl_in_use != 0 && self.exp_strategy[blk as usize][CPL_CH] != EXP_REUSE {
            self.num_exp_groups[CPL_CH] = (self.end_freq[CPL_CH] - self.start_freq[CPL_CH])
                / (3 << (self.exp_strategy[blk as usize][CPL_CH] - 1));
        }

        /* decode exponents for each channel */
        for ch in ch_start..=self.channels {
            let cu = ch as usize;
            if self.exp_strategy[blk as usize][cu] != EXP_REUSE {
                self.dexps[cu][0] = (gbc.get_bits(4) << if ch == 0 { 1 } else { 0 }) as i8;
                let absexp = self.dexps[cu][0] as i32;
                let start = (self.start_freq[cu] + if ch != 0 { 1 } else { 0 }) as usize;
                let strategy = self.exp_strategy[blk as usize][cu];
                let ngrps = self.num_exp_groups[cu];
                let ret =
                    Self::decode_exponents(gbc, strategy, ngrps, absexp, &mut self.dexps[cu][start..]);
                if ret != 0 {
                    return AVERROR_INVALIDDATA;
                }
                if ch != CPL_CH as i32 && ch != self.lfe_ch {
                    gbc.skip_bits(2); /* skip gainrng */
                }
            }
        }

        /* bit allocation information */
        if self.bit_allocation_syntax != 0 {
            if gbc.get_bits1() != 0 {
                self.bit_alloc_params.slow_decay =
                    i32::from(SLOW_DECAY_TAB[gbc.get_bits(2) as usize]) >> self.bit_alloc_params.sr_shift;
                self.bit_alloc_params.fast_decay =
                    i32::from(FAST_DECAY_TAB[gbc.get_bits(2) as usize]) >> self.bit_alloc_params.sr_shift;
                self.bit_alloc_params.slow_gain = i32::from(SLOW_GAIN_TAB[gbc.get_bits(2) as usize]);
                self.bit_alloc_params.db_per_bit = i32::from(DB_PER_BIT_TAB[gbc.get_bits(2) as usize]);
                self.bit_alloc_params.floor = i32::from(FLOOR_TAB[gbc.get_bits(3) as usize]);
                for ch in ch_start..=self.channels {
                    let cu = ch as usize;
                    bit_alloc_stages[cu] = bit_alloc_stages[cu].max(2);
                }
            } else if blk == 0 {
                return AVERROR_INVALIDDATA;
            }
        }

        /* signal-to-noise ratio offsets and fast gains (signal-to-mask ratios) */
        if self.eac3 == 0 || blk == 0 {
            if self.snr_offset_strategy != 0 && gbc.get_bits1() != 0 {
                let mut snr = 0i32;
                let csnr = (gbc.get_bits(6) as i32 - 15) << 4;
                for ch in ch_start..=self.channels {
                    let cu = ch as usize;
                    /* snr offset */
                    if ch == ch_start || self.snr_offset_strategy == 2 {
                        snr = (csnr + gbc.get_bits(4) as i32) << 2;
                    }
                    /* run at least last bit allocation stage if snr offset changes */
                    if blk != 0 && self.snr_offset[cu] != snr {
                        bit_alloc_stages[cu] = bit_alloc_stages[cu].max(1);
                    }
                    self.snr_offset[cu] = snr;

                    /* fast gain (normal AC-3 only) */
                    if self.eac3 == 0 {
                        let prev = self.fast_gain[cu];
                        self.fast_gain[cu] = i32::from(FAST_GAIN_TAB[gbc.get_bits(3) as usize]);
                        /* run last 2 bit allocation stages if fast gain changes */
                        if blk != 0 && prev != self.fast_gain[cu] {
                            bit_alloc_stages[cu] = bit_alloc_stages[cu].max(2);
                        }
                    }
                }
            } else if self.eac3 == 0 && blk == 0 {
                return AVERROR_INVALIDDATA;
            }
        }

        /* fast gain (E-AC-3 only) */
        if self.fast_gain_syntax != 0 && gbc.get_bits1() != 0 {
            for ch in ch_start..=self.channels {
                let cu = ch as usize;
                let prev = self.fast_gain[cu];
                self.fast_gain[cu] = i32::from(FAST_GAIN_TAB[gbc.get_bits(3) as usize]);
                /* run last 2 bit allocation stages if fast gain changes */
                if blk != 0 && prev != self.fast_gain[cu] {
                    bit_alloc_stages[cu] = bit_alloc_stages[cu].max(2);
                }
            }
        } else if self.eac3 != 0 && blk == 0 {
            for ch in ch_start..=self.channels {
                self.fast_gain[ch as usize] = i32::from(FAST_GAIN_TAB[4]);
            }
        }

        /* E-AC-3 to AC-3 converter SNR offset */
        if self.frame_type == EAC3_FRAME_TYPE_INDEPENDENT && gbc.get_bits1() != 0 {
            gbc.skip_bits(10); // skip converter snr offset
        }

        /* coupling leak information */
        if cpl_in_use != 0 {
            if self.first_cpl_leak != 0 || gbc.get_bits1() != 0 {
                let fl = gbc.get_bits(3) as i32;
                let sl = gbc.get_bits(3) as i32;
                /* run last 2 bit allocation stages for coupling channel if
                   coupling leak changes */
                if blk != 0
                    && (fl != self.bit_alloc_params.cpl_fast_leak
                        || sl != self.bit_alloc_params.cpl_slow_leak)
                {
                    bit_alloc_stages[CPL_CH] = bit_alloc_stages[CPL_CH].max(2);
                }
                self.bit_alloc_params.cpl_fast_leak = fl;
                self.bit_alloc_params.cpl_slow_leak = sl;
            } else if self.eac3 == 0 && blk == 0 {
                return AVERROR_INVALIDDATA;
            }
            self.first_cpl_leak = 0;
        }

        /* delta bit allocation information */
        if self.dba_syntax != 0 && gbc.get_bits1() != 0 {
            /* delta bit allocation exists (strategy) */
            for ch in ch_start..=fbw_channels {
                let cu = ch as usize;
                self.dba_mode[cu] = gbc.get_bits(2) as i32;
                if self.dba_mode[cu] == DBA_RESERVED {
                    return AVERROR_INVALIDDATA;
                }
                bit_alloc_stages[cu] = bit_alloc_stages[cu].max(2);
            }
            /* channel delta offset, len and bit allocation */
            for ch in ch_start..=fbw_channels {
                let cu = ch as usize;
                if self.dba_mode[cu] == DBA_NEW {
                    self.dba_nsegs[cu] = gbc.get_bits(3) as i32 + 1;
                    for seg in 0..self.dba_nsegs[cu] {
                        let su = seg as usize;
                        self.dba_offsets[cu][su] = gbc.get_bits(5) as u8;
                        self.dba_lengths[cu][su] = gbc.get_bits(4) as u8;
                        self.dba_values[cu][su] = gbc.get_bits(3) as u8;
                    }
                    /* run last 2 bit allocation stages if new dba values */
                    bit_alloc_stages[cu] = bit_alloc_stages[cu].max(2);
                }
            }
        } else if blk == 0 {
            for ch in 0..=self.channels {
                self.dba_mode[ch as usize] = DBA_NONE;
            }
        }

        /* Bit allocation */
        for ch in ch_start..=self.channels {
            let cu = ch as usize;
            if bit_alloc_stages[cu] > 2 {
                /* Exponent mapping into PSD and PSD integration */
                ff_ac3_bit_alloc_calc_psd(
                    &self.dexps[cu],
                    self.start_freq[cu],
                    self.end_freq[cu],
                    &mut self.psd[cu],
                    &mut self.band_psd[cu],
                );
            }
            if bit_alloc_stages[cu] > 1 {
                /* Compute excitation function, Compute masking curve, and
                   Apply delta bit allocation */
                let is_lfe = if ch == self.lfe_ch { 1 } else { 0 };
                let ret = ff_ac3_bit_alloc_calc_mask(
                    &self.bit_alloc_params,
                    &self.band_psd[cu],
                    self.start_freq[cu],
                    self.end_freq[cu],
                    self.fast_gain[cu],
                    is_lfe,
                    self.dba_mode[cu],
                    self.dba_nsegs[cu],
                    &self.dba_offsets[cu],
                    &self.dba_lengths[cu],
                    &self.dba_values[cu],
                    &mut self.mask[cu],
                );
                if ret != 0 {
                    return AVERROR_INVALIDDATA;
                }
            }
            if bit_alloc_stages[cu] > 0 {
                /* Compute bit allocation */
                let bap_tab: &[u8] = if self.channel_uses_aht[cu] != 0 {
                    &EAC3_HEBAP_TAB
                } else {
                    &BAP_TAB
                };
                ac3_bit_alloc_calc_bap(
                    &self.mask[cu],
                    &self.psd[cu],
                    self.start_freq[cu],
                    self.end_freq[cu],
                    self.snr_offset[cu],
                    self.bit_alloc_params.floor,
                    bap_tab,
                    &mut self.bap[cu],
                );
            }
        }

        /* unused dummy data */
        if self.skip_syntax != 0 && gbc.get_bits1() != 0 {
            let skipl = gbc.get_bits(9);
            gbc.skip_bits_long(8 * skipl as i32);
        }

        /* unpack the transform coefficients
           this also uncouples channels if coupling is in use. */
        self.decode_transform_coeffs(blk, gbc);

        /* recover coefficients if rematrixing is in use */
        if self.channel_mode == AC3_CHMODE_STEREO {
            self.do_rematrixing();
        }

        /* apply scaling to coefficients (headroom, dynrng) */
        for ch in 1..=self.channels {
            let cu = ch as usize;
            let mut audio_channel = 0usize;
            let mut gain;
            if self.channel_mode == AC3_CHMODE_DUALMONO && ch <= 2 {
                audio_channel = (2 - ch) as usize;
            }
            if self.heavy_compression != 0 && self.compression_exists[audio_channel] != 0 {
                gain = self.heavy_dynamic_range[audio_channel];
            } else {
                gain = self.dynamic_range[audio_channel];
            }
            if self.target_level != 0 {
                gain = gain * self.level_gain[audio_channel];
            }
            gain *= 1.0f32 / 4194304.0f32;
            vector_fmul_scalar(
                &mut self.transform_coeffs[cu],
                &self.coeffs[cu],
                gain,
                AC3_MAX_COEFS,
            );
        }

        /* apply spectral extension to high frequency bins */
        if self.spx_in_use != 0 {
            self.ff_eac3_apply_spectral_extension();
        }

        /* downmix and MDCT. order depends on whether block switching is used for
           any channel in this block. this is because coefficients for the long
           and short transforms cannot be mixed. */
        let downmix_output = self.channels != self.out_channels
            && !((self.output_mode & AC3_OUTPUT_LFEON) != 0
                && self.fbw_channels == self.out_channels);
        if different_transforms != 0 {
            /* the delay samples have already been downmixed, so we upmix the delay
               samples in order to reconstruct all channels before downmixing. */
            if self.downmixed != 0 {
                self.downmixed = 0;
                self.ac3_upmix_delay();
            }

            self.do_imdct(self.channels, offset);

            if downmix_output {
                self.downmix_outptr(self.out_channels, self.fbw_channels, AC3_BLOCK_SIZE as i32);
            }
        } else {
            if downmix_output {
                self.downmix_transform_coeffs(self.out_channels, self.fbw_channels, AC3_BLOCK_SIZE as i32);
            }

            if downmix_output && self.downmixed == 0 {
                self.downmixed = 1;
                self.downmix_delay(self.out_channels, self.fbw_channels, 128);
            }

            self.do_imdct(self.out_channels, offset);
        }

        0
    }
}

// ===========================================================================
// eac3dec.c: E-AC-3 extensions
// ===========================================================================

/// `ff_eac3_apply_spectral_extension()` (eac3dec.c).
impl AC3DecodeContext {
    fn ff_eac3_apply_spectral_extension(&mut self) {
        // C: `uint8_t wrapflag[SPX_MAX_BANDS]={1,0,};` — band 0 always gets a
        // notch filter at the normal/extension transition.
        let mut wrapflag = [false; SPX_MAX_BANDS];
        wrapflag[0] = true;
        let mut copy_sizes = [0u8; SPX_MAX_BANDS];
        let mut num_copy_sections = 0usize;
        let mut rms_energy = [0f32; SPX_MAX_BANDS];

        /* Set copy index mapping table. Set wrap flags to apply a notch filter at
           wrap points later on. */
        let mut bin = self.spx_dst_start_freq;
        for bnd in 0..self.num_spx_bands {
            let bu = bnd as usize;
            let bandsize = self.spx_band_sizes[bu] as i32;
            if bin + bandsize > self.spx_src_start_freq {
                copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
                num_copy_sections += 1;
                bin = self.spx_dst_start_freq;
                wrapflag[bu] = true;
            }
            let mut i = 0i32;
            while i < bandsize {
                if bin == self.spx_src_start_freq {
                    copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
                    num_copy_sections += 1;
                    bin = self.spx_dst_start_freq;
                }
                let copysize = (bandsize - i).min(self.spx_src_start_freq - bin);
                bin += copysize;
                i += copysize;
            }
        }
        copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
        num_copy_sections += 1;

        for ch in 1..=self.fbw_channels {
            let cu = ch as usize;
            if self.channel_uses_spx[cu] == 0 {
                continue;
            }

            /* Copy coeffs from normal bands to extension bands */
            let mut bin = self.spx_src_start_freq;
            for i in 0..num_copy_sections {
                let n = copy_sizes[i] as usize;
                let src_start = self.spx_dst_start_freq as usize;
                self.transform_coeffs[cu].copy_within(src_start..src_start + n, bin as usize);
                bin += n as i32;
            }

            /* Calculate RMS energy for each SPX band. */
            let mut bin = self.spx_src_start_freq;
            for bnd in 0..self.num_spx_bands {
                let bu = bnd as usize;
                let bandsize = self.spx_band_sizes[bu] as i32;
                let mut accum = 0.0f32;
                for _ in 0..bandsize {
                    let coeff = self.transform_coeffs[cu][bin as usize];
                    accum += coeff * coeff;
                    bin += 1;
                }
                rms_energy[bu] = (accum / bandsize as f32).sqrt();
            }

            /* Apply a notch filter at transitions between normal and extension
               bands and at all wrap points. */
            if self.spx_atten_code[cu] >= 0 {
                let atten_tab = EAC3_SPX_ATTEN_TAB[self.spx_atten_code[cu] as usize];
                let mut bin = self.spx_src_start_freq - 2;
                for bnd in 0..self.num_spx_bands {
                    let bu = bnd as usize;
                    if wrapflag[bu] {
                        let b = bin as usize;
                        self.transform_coeffs[cu][b] *= atten_tab[0];
                        self.transform_coeffs[cu][b + 1] *= atten_tab[1];
                        self.transform_coeffs[cu][b + 2] *= atten_tab[2];
                        self.transform_coeffs[cu][b + 3] *= atten_tab[1];
                        self.transform_coeffs[cu][b + 4] *= atten_tab[0];
                    }
                    bin += self.spx_band_sizes[bu] as i32;
                }
            }

            /* Apply noise-blended coefficient scaling based on previously
               calculated RMS energy, blending factors, and SPX coordinates for
               each band. */
            let mut bin = self.spx_src_start_freq;
            for bnd in 0..self.num_spx_bands {
                let bu = bnd as usize;
                let nscale = self.spx_noise_blend[cu][bu] * rms_energy[bu] * (1.0f32 / i32::MIN as f32);
                let sscale = self.spx_signal_blend[cu][bu];
                for _ in 0..self.spx_band_sizes[bu] {
                    let lfg = av_lfg_get(&mut self.dith_state) as i32;
                    let noise = nscale * lfg as f32;
                    let b = bin as usize;
                    self.transform_coeffs[cu][b] *= sscale;
                    self.transform_coeffs[cu][b] += noise;
                    bin += 1;
                }
            }
        }
    }

    /// `ff_eac3_decode_transform_coeffs_aht_ch()` (eac3dec.c): AHT mantissas
    /// for all 6 blocks, decoded in block 0 into `pre_mantissa`.
    fn ff_eac3_decode_transform_coeffs_aht_ch(&mut self, ch: usize, gbc: &mut GetBitContext) {
        let mut gaq_gain = [0i32; AC3_MAX_COEFS];

        let gaq_mode = gbc.get_bits(2) as i32;
        let end_bap = if gaq_mode < 2 { 12 } else { 17 };

        /* if GAQ gain is used, decode gain codes for bins with hebap between
           8 and end_bap */
        let mut gs = 0usize;
        if gaq_mode == EAC3_GAQ_12 || gaq_mode == EAC3_GAQ_14 {
            /* read 1-bit GAQ gain codes */
            for bin in self.start_freq[ch]..self.end_freq[ch] {
                let bu = bin as usize;
                let hebap = self.bap[ch][bu];
                if hebap > 7 && hebap < end_bap as u8 {
                    gaq_gain[gs] = (gbc.get_bits1() << (gaq_mode - 1)) as i32;
                    gs += 1;
                }
            }
        } else if gaq_mode == EAC3_GAQ_124 {
            /* read 1.67-bit GAQ gain codes (3 codes in 5 bits) */
            let mut gc = 2i32;
            for bin in self.start_freq[ch]..self.end_freq[ch] {
                let bu = bin as usize;
                let hebap = self.bap[ch][bu];
                if hebap > 7 && hebap < 17 {
                    // C: `if (gc++ == 2)` — post-increment: test the old value,
                    // always bump, and the body's `gc = 0` wins when taken.
                    let old = gc;
                    gc += 1;
                    if old == 2 {
                        let mut group_code = gbc.get_bits(5) as i32;
                        if group_code > 26 {
                            group_code = 26;
                        }
                        let u = UNGROUP_3_IN_5_TAB[group_code as usize];
                        gaq_gain[gs] = i32::from(u[0]);
                        gaq_gain[gs + 1] = i32::from(u[1]);
                        gaq_gain[gs + 2] = i32::from(u[2]);
                        gs += 3;
                        gc = 0;
                    }
                }
            }
        }

        gs = 0;
        for bin in self.start_freq[ch]..self.end_freq[ch] {
            let bu = bin as usize;
            let hebap = self.bap[ch][bu] as i32;
            let bits = EAC3_BITS_VS_HEBAP[hebap as usize] as i32;
            if hebap == 0 {
                /* zero-mantissa dithering */
                for blk in 0..6 {
                    self.pre_mantissa[ch][bu][blk] =
                        ((av_lfg_get(&mut self.dith_state) & 0x7FFFFF) as i32) - 0x400000;
                }
            } else if hebap < 8 {
                /* Vector Quantization */
                let v = gbc.get_bits(bits) as usize;
                for blk in 0..6 {
                    let row = &EAC3_MANTISSA_VQ[EAC3_VQ_OFFSETS[hebap as usize] + v];
                    self.pre_mantissa[ch][bu][blk] = i32::from(row[blk]) * (1 << 8);
                }
            } else {
                /* Gain Adaptive Quantization */
                let log_gain = if gaq_mode != EAC3_GAQ_NO && hebap < end_bap {
                    let g = gaq_gain[gs];
                    gs += 1;
                    g
                } else {
                    0
                };
                let gbits = bits - log_gain;

                for blk in 0..6 {
                    let mut mant = gbc.get_sbits(gbits);
                    if log_gain != 0 && mant == -(1 << (gbits - 1)) {
                        /* large mantissa */
                        let mbits = bits - (2 - log_gain);
                        mant = gbc.get_sbits(mbits);
                        mant = ((mant as u32) << (23 - (mbits - 1)) as u32) as i32;
                        /* remap mantissa value to correct for asymmetric quantization */
                        let b = if mant >= 0 {
                            1 << (23 - log_gain)
                        } else {
                            i32::from(
                                EAC3_GAQ_REMAP_2_4_B[(hebap - 8) as usize][(log_gain - 1) as usize],
                            ) * (1 << 8)
                        };
                        let a = i64::from(
                            EAC3_GAQ_REMAP_2_4_A[(hebap - 8) as usize][(log_gain - 1) as usize],
                        );
                        let x = ((a * mant as i64) >> 15) + i64::from(b);
                        mant = (mant as i64 + x) as i32;
                    } else {
                        /* small mantissa, no GAQ, or Gk=1 */
                        mant = mant.wrapping_mul(1 << (24 - bits));
                        if log_gain == 0 {
                            /* remap mantissa value for no GAQ or Gk=1 */
                            let r = i64::from(EAC3_GAQ_REMAP_1[(hebap - 8) as usize]);
                            let x = (r * mant as i64) >> 15;
                            mant = (mant as i64 + x) as i32;
                        }
                    }
                    self.pre_mantissa[ch][bu][blk] = mant;
                }
            }
            idct6(&mut self.pre_mantissa[ch][bu]);
        }
    }

    /// `ff_eac3_parse_header()` (eac3dec.c): the E-AC-3 audio-frame syntax
    /// after the syncinfo. Returns 0 or an `AC3_PARSE_ERROR_*`.
    fn ff_eac3_parse_header(&mut self, hdr: &AC3HeaderInfo, gbc: &mut GetBitContext) -> i32 {
        let ac3_exponent_strategy;
        let parse_aht_info;
        let parse_spx_atten_data;
        let parse_transient_proc_info;
        let mut num_cpl_blocks;

        /* An E-AC-3 stream can have multiple independent streams which the
           application can select from. each independent stream can also contain
           dependent streams which are used to add or replace channels. */
        if self.frame_type == EAC3_FRAME_TYPE_RESERVED {
            return AC3_PARSE_ERROR_FRAME_TYPE;
        }

        /* The substream id indicates which substream this frame belongs to. each
           independent stream has its own substream id, and the dependent streams
           associated to an independent stream have matching substream id's. */
        if self.substreamid != 0 {
            /* only decode substream with id=0. skip any additional substreams. */
            if self.eac3_subsbtreamid_found == 0 {
                self.eac3_subsbtreamid_found = 1;
            }
            return AC3_PARSE_ERROR_FRAME_TYPE;
        }

        if self.bit_alloc_params.sr_code == EAC3_SR_CODE_REDUCED {
            return AVERROR_PATCHWELCOME;
        }

        /* volume control params */
        for i in 0..if self.channel_mode != 0 { 1 } else { 2 } {
            self.dialog_normalization[i] = hdr.dialog_normalization[i] as i32;
            if self.dialog_normalization[i] == 0 {
                self.dialog_normalization[i] = -31;
            }
            if self.target_level != 0 {
                self.level_gain[i] = (2.0f32).powf(
                    (self.target_level - self.dialog_normalization[i]) as f32 / 6.0f32,
                );
            }
            if hdr.compression_exists[i] != 0 {
                self.heavy_dynamic_range[i] = heavy_dyn_tab()[hdr.heavy_dynamic_range[i] as usize];
            }
        }

        self.channel_map = hdr.channel_map as i32;

        /* mixing metadata */
        self.preferred_downmix = hdr.preferred_downmix as i32;
        self.center_mix_level_ltrt = hdr.center_mix_level_ltrt as i32;
        self.center_mix_level = hdr.center_mix_level as i32;
        self.surround_mix_level_ltrt = hdr.surround_mix_level_ltrt as i32;
        self.surround_mix_level = hdr.surround_mix_level as i32;
        self.lfe_mix_level_exists = hdr.lfe_mix_level_exists as i32;
        self.lfe_mix_level = hdr.lfe_mix_level as i32;
        self.dolby_surround_mode = hdr.dolby_surround_mode;
        self.dolby_headphone_mode = hdr.dolby_headphone_mode as i32;
        self.dolby_surround_ex_mode = hdr.dolby_surround_ex_mode as i32;

        /* informational metadata */
        self.bitstream_mode = hdr.bitstream_mode as i32;

        /* additional bitstream info */
        self.eac3_extension_type_a = hdr.eac3_extension_type_a as i32;

        /* audio frame syntax flags, strategy data, and per-frame data */
        if self.num_blocks == 6 {
            ac3_exponent_strategy = gbc.get_bits1() as i32;
            parse_aht_info = gbc.get_bits1() as i32;
        } else {
            /* less than 6 blocks, so use AC-3-style exponent strategy syntax, and
               do not use AHT */
            ac3_exponent_strategy = 1;
            parse_aht_info = 0;
        }

        self.snr_offset_strategy = gbc.get_bits(2) as i32;
        parse_transient_proc_info = gbc.get_bits1() as i32;

        self.block_switch_syntax = gbc.get_bits1() as i32;
        if self.block_switch_syntax == 0 {
            self.block_switch = [0; AC3_MAX_CHANNELS];
        }

        self.dither_flag_syntax = gbc.get_bits1() as i32;
        if self.dither_flag_syntax == 0 {
            for ch in 1..=self.fbw_channels {
                self.dither_flag[ch as usize] = 1;
            }
        }
        self.dither_flag[CPL_CH] = 0;
        self.dither_flag[self.lfe_ch as usize] = 0;

        self.bit_allocation_syntax = gbc.get_bits1() as i32;
        if self.bit_allocation_syntax == 0 {
            /* set default bit allocation parameters */
            self.bit_alloc_params.slow_decay = i32::from(SLOW_DECAY_TAB[2]);
            self.bit_alloc_params.fast_decay = i32::from(FAST_DECAY_TAB[1]);
            self.bit_alloc_params.slow_gain = i32::from(SLOW_GAIN_TAB[1]);
            self.bit_alloc_params.db_per_bit = i32::from(DB_PER_BIT_TAB[2]);
            self.bit_alloc_params.floor = i32::from(FLOOR_TAB[7]);
        }

        self.fast_gain_syntax = gbc.get_bits1() as i32;
        self.dba_syntax = gbc.get_bits1() as i32;
        self.skip_syntax = gbc.get_bits1() as i32;
        parse_spx_atten_data = gbc.get_bits1() as i32;

        /* coupling strategy occurrence and coupling use per block */
        num_cpl_blocks = 0;
        if self.channel_mode > 1 {
            for blk in 0..self.num_blocks {
                let bu = blk as usize;
                self.cpl_strategy_exists[bu] = if blk == 0 || gbc.get_bits1() != 0 { 1 } else { 0 };
                if self.cpl_strategy_exists[bu] != 0 {
                    self.cpl_in_use[bu] = gbc.get_bits1() as i32;
                } else {
                    self.cpl_in_use[bu] = self.cpl_in_use[(blk - 1) as usize];
                }
                num_cpl_blocks += self.cpl_in_use[bu];
            }
        } else {
            self.cpl_in_use = [0; AC3_MAX_BLOCKS];
        }

        /* exponent strategy data */
        if ac3_exponent_strategy != 0 {
            /* AC-3-style exponent strategy syntax */
            for blk in 0..self.num_blocks {
                let bu = blk as usize;
                let ch_start = if self.cpl_in_use[bu] != 0 { 0 } else { 1 };
                for ch in ch_start..=self.fbw_channels {
                    self.exp_strategy[bu][ch as usize] = gbc.get_bits(2) as i32;
                }
            }
        } else {
            /* LUT-based exponent strategy syntax */
            let ch_start = if self.channel_mode > 1 && num_cpl_blocks != 0 { 0 } else { 1 };
            for ch in ch_start..=self.fbw_channels {
                let cu = ch as usize;
                let frmchexpstr = gbc.get_bits(5) as usize;
                for blk in 0..6 {
                    self.exp_strategy[blk][cu] = EAC3_FRM_EXPSTR[frmchexpstr][blk] as i32;
                }
            }
        }
        /* LFE exponent strategy */
        if self.lfe_on != 0 {
            let lc = self.lfe_ch as usize;
            for blk in 0..self.num_blocks {
                self.exp_strategy[blk as usize][lc] = gbc.get_bits1() as i32;
            }
        }
        /* original exponent strategies if this stream was converted from AC-3 */
        if self.frame_type == EAC3_FRAME_TYPE_INDEPENDENT
            && (self.num_blocks == 6 || gbc.get_bits1() != 0)
        {
            gbc.skip_bits(5 * self.fbw_channels); // skip converter channel exponent strategy
        }

        /* determine which channels use AHT */
        if parse_aht_info != 0 {
            /* For AHT to be used, all non-zero blocks must reuse exponents from
               the first block.  Furthermore, for AHT to be used in the coupling
               channel, all blocks must use coupling and use the same coupling
               strategy. */
            self.channel_uses_aht[CPL_CH] = 0;
            let ch_start = if num_cpl_blocks != 6 { 1 } else { 0 };
            for ch in ch_start..=self.channels {
                let cu = ch as usize;
                let mut use_aht = 1;
                for blk in 1..6 {
                    if self.exp_strategy[blk][cu] != EXP_REUSE
                        || (ch == 0 && self.cpl_strategy_exists[blk as usize] != 0)
                    {
                        use_aht = 0;
                        break;
                    }
                }
                // C short-circuits: get_bits1 is only consumed when use_aht.
                self.channel_uses_aht[cu] = if use_aht != 0 {
                    gbc.get_bits1() as i32
                } else {
                    0
                };
            }
        } else {
            self.channel_uses_aht = [0; AC3_MAX_CHANNELS];
        }

        /* per-frame SNR offset */
        if self.snr_offset_strategy == 0 {
            let csnroffst = (gbc.get_bits(6) as i32 - 15) << 4;
            let snroffst = (csnroffst + gbc.get_bits(4) as i32) << 2;
            for ch in 0..=self.channels {
                self.snr_offset[ch as usize] = snroffst;
            }
        }

        /* transient pre-noise processing data */
        if parse_transient_proc_info != 0 {
            for _ch in 1..=self.fbw_channels {
                if gbc.get_bits1() != 0 {
                    // channel in transient processing
                    gbc.skip_bits(10); // skip transient processing location
                    gbc.skip_bits(8); // skip transient processing length
                }
            }
        }

        /* spectral extension attenuation data */
        for ch in 1..=self.fbw_channels {
            let cu = ch as usize;
            if parse_spx_atten_data != 0 && gbc.get_bits1() != 0 {
                self.spx_atten_code[cu] = gbc.get_bits(5) as i8;
            } else {
                self.spx_atten_code[cu] = -1;
            }
        }

        /* block start information */
        if self.num_blocks > 1 && gbc.get_bits1() != 0 {
            /* reference: Section E2.3.2.27
               nblkstrtbits = (numblks - 1) * (4 + ceiling(log2(words_per_frame)))
               The spec does not say what this data is or what it's used for.
               It is likely the offset of each block within the frame. */
            let block_start_bits = (self.num_blocks - 1) * (4 + av_log2((self.frame_size - 2) as u32));
            gbc.skip_bits_long(block_start_bits);
        }

        /* syntax state initialization */
        for ch in 1..=self.fbw_channels {
            let cu = ch as usize;
            self.first_spx_coords[cu] = 1;
            self.first_cpl_coords[cu] = 1;
        }
        self.first_cpl_leak = 1;

        0
    }
}

/// `idct6()` (eac3dec.c): 6-point IDCT of the pre-mantissas (24-bit
/// fixed point).
pub fn idct6(pre_mant: &mut [i32; 6]) {
    const COEFF_0: i64 = 10273905;
    const COEFF_1: i64 = 11863283;
    const COEFF_2: i64 = 3070444;

    let odd1 = pre_mant[1] - pre_mant[3] - pre_mant[5];

    let even2 = ((pre_mant[2] as i64 * COEFF_0) >> 23) as i32;
    let tmp4 = ((pre_mant[4] as i64 * COEFF_1) >> 23) as i32;
    let odd0 = (((pre_mant[1] + pre_mant[5]) as i64 * COEFF_2) >> 23) as i32;

    let even0 = pre_mant[0] + (tmp4 >> 1);
    let even1 = pre_mant[0] - tmp4;

    let tmp = even0;
    let even0 = tmp + even2;
    let even2 = tmp - even2;

    let tmp = odd0;
    let odd0 = tmp + pre_mant[1] + pre_mant[3];
    let odd2 = tmp + pre_mant[5] - pre_mant[3];

    pre_mant[0] = even0 + odd0;
    pre_mant[1] = even1 + odd1;
    pre_mant[2] = even2 + odd2;
    pre_mant[3] = even2 - odd2;
    pre_mant[4] = even1 - odd1;
    pre_mant[5] = even0 - odd0;
}

// ===========================================================================
// ac3dec_float.c: frame decode + codec definitions
// ===========================================================================

/// `init_get_bits8()` size guard (libavcodec/get_bits.h).
fn init_get_bits8_checked(buf: &[u8], buf_size: i32) -> Result<GetBitContext<'_>, i32> {
    if buf_size > i32::MAX / 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let n = buf_size.max(0) as usize;
    Ok(GetBitContext::init_get_bits(&buf[..n.min(buf.len())]))
}

impl AC3DecodeContext {
    /// `ac3_decode_frame()` (ac3dec_float.c). Returns `(consumed_bytes,
    /// got_frame)`; negative `consumed_bytes` is an error code.
    pub fn ac3_decode_frame(&mut self, avpkt: &[u8]) -> (i32, bool) {
        let full_buf_size = avpkt.len() as i32;
        let mut skip = 0i32;
        let mut got_independent_frame = false;

        self.superframe_size = 0;

        let mut buf_size = full_buf_size;
        let i = ff_ac3_find_syncword(avpkt, buf_size);
        if i < 0 || i > 10 {
            return (i, false);
        }
        let pkt_off = i as usize;
        buf_size -= i;

        /* copy input buffer to decoder context to avoid reading past the end
           of the buffer, which can be caused by a damaged input stream. */
        let copy_len = buf_size.min(AC3_FRAME_BUFFER_SIZE as i32) as usize;
        let mut input_buffer = vec![0u8; AC3_FRAME_BUFFER_SIZE + 64];
        if buf_size >= 2 && av_rb16(&avpkt[pkt_off..]) == 0x770B {
            // seems to be byte-swapped AC-3
            let cnt = copy_len >> 1;
            let src = &avpkt[pkt_off..];
            for k in 0..cnt {
                let v = u16::from_ne_bytes([src[2 * k], src[2 * k + 1]]);
                input_buffer[2 * k..2 * k + 2].copy_from_slice(&v.swap_bytes().to_ne_bytes());
            }
        } else {
            input_buffer[..copy_len].copy_from_slice(&avpkt[pkt_off..pkt_off + copy_len]);
        }

        /* if consistent noise generation is enabled, seed the linear feedback
           generator with the contents of the AC-3 frame so that the noise is
           identical across decodes given the same AC-3 frame data. */
        if self.consistent_noise_generation != 0 {
            av_lfg_init_from_data(&mut self.dith_state, &input_buffer[..copy_len]);
        }

        let mut buf_off = 0usize;
        // Function-scope locals mirroring the C declarations (used after the
        // dependent_frame loop too).
        let mut err = 0i32;
        let mut mask = 0u64;
        let mut channel_map: &[u8; 6] = &DEC_CHANNEL_MAP[0][0];
        let mut offset = 0usize;
        'dependent_frame: loop {
            /* initialize the GetBitContext with the start of valid AC-3 Frame */
            let gbc = match init_get_bits8_checked(&input_buffer[buf_off..], buf_size) {
                Ok(g) => g,
                Err(e) => return (e, false),
            };
            let mut gbc = gbc;

            /* parse the syncinfo */
            err = self.parse_frame_header(&mut gbc);

            if err != 0 {
                match err {
                    AC3_PARSE_ERROR_SYNC => return (AVERROR_INVALIDDATA, false),
                    AC3_PARSE_ERROR_BSID | AC3_PARSE_ERROR_SAMPLE_RATE | AC3_PARSE_ERROR_FRAME_SIZE => {}
                    AC3_PARSE_ERROR_FRAME_TYPE => {
                        /* skip frame if CRC is ok. otherwise use error concealment. */
                        /* TODO: add support for substreams */
                        if self.substreamid != 0 {
                            return (buf_size, false);
                        }
                    }
                    AC3_PARSE_ERROR_CHANNEL_MAP => return (AVERROR_INVALIDDATA, false),
                    AC3_PARSE_ERROR_CRC => {}
                    _ => {
                        // Normal AVERROR do not try to recover.
                        return (err, false);
                    }
                }
            } else {
                /* check that reported frame size fits in input buffer */
                if self.frame_size > buf_size {
                    err = AC3_PARSE_ERROR_FRAME_SIZE;
                } else if self.err_recognition & (AV_EF_CRCCHECK | AV_EF_CAREFUL) as i32 != 0 {
                    /* check for crc mismatch */
                    let crc = av_crc(
                        av_crc_get_table(AvCrcId::Crc16Ansi).expect("CRC-16 ANSI table"),
                        0,
                        &input_buffer[buf_off + 2..buf_off + self.frame_size as usize],
                    );
                    if crc != 0 {
                        if self.err_recognition & AV_EF_EXPLODE as i32 != 0 {
                            return (AVERROR_INVALIDDATA, false);
                        }
                        err = AC3_PARSE_ERROR_CRC;
                    }
                }
            }

            if self.frame_type == EAC3_FRAME_TYPE_DEPENDENT && !got_independent_frame {
                return (full_buf_size.min(self.frame_size), false);
            }

            /* channel config */
            if err == 0 || (self.channels != 0 && self.out_channels != self.channels) {
                self.out_channels = self.channels;
                self.output_mode = self.channel_mode;
                if self.lfe_on != 0 {
                    self.output_mode |= AC3_OUTPUT_LFEON;
                }
                let mono = AVChannelLayout::from_mask(AV_CH_LAYOUT_MONO).unwrap_or_default();
                let stereo = AVChannelLayout::from_mask(AV_CH_LAYOUT_STEREO).unwrap_or_default();
                if self.channels > 1 && self.downmix_layout.compare(&mono) == 0 {
                    self.out_channels = 1;
                    self.output_mode = AC3_CHMODE_MONO;
                } else if self.channels > 2 && self.downmix_layout.compare(&stereo) == 0 {
                    self.out_channels = 2;
                    self.output_mode = AC3_CHMODE_STEREO;
                }

                self.loro_center_mix_level = GAIN_LEVELS[self.center_mix_level as usize];
                self.loro_surround_mix_level = GAIN_LEVELS[self.surround_mix_level as usize];
                self.ltrt_center_mix_level = GAIN_LEVELS[self.center_mix_level_ltrt as usize];
                self.ltrt_surround_mix_level = GAIN_LEVELS[self.surround_mix_level_ltrt as usize];
                self.preferred_stereo_downmix = match self.preferred_downmix {
                    AC3_DMIXMOD_LTRT => downmix_type::LTRT,
                    AC3_DMIXMOD_LORO => downmix_type::LORO,
                    AC3_DMIXMOD_DPLII => downmix_type::DPLII,
                    _ => downmix_type::UNKNOWN,
                };
                /* set downmixing coefficients if needed */
                if self.channels != self.out_channels
                    && !((self.output_mode & AC3_OUTPUT_LFEON) != 0
                        && self.fbw_channels == self.out_channels)
                {
                    let ret = self.set_downmix_coeffs();
                    if ret < 0 {
                        return (ret, false);
                    }
                }
            } else if self.channels == 0 {
                return (AVERROR_INVALIDDATA, false);
            }

            mask = CHANNEL_LAYOUT_TAB[(self.output_mode & !AC3_OUTPUT_LFEON) as usize];
            if (self.output_mode & AC3_OUTPUT_LFEON) != 0 {
                mask |= AV_CH_LOW_FREQUENCY;
            }

            self.ch_layout = AVChannelLayout::from_mask(mask).unwrap_or_default();

            /* set audio service type based on bitstream mode for AC-3 */
            self.audio_service_type = self.bitstream_mode;
            if self.bitstream_mode == 0x7 && self.channels > 1 {
                self.audio_service_type = AV_AUDIO_SERVICE_TYPE_KARAOKE;
            }

            /* decode the audio blocks */
            channel_map =
                &DEC_CHANNEL_MAP[(self.output_mode & !AC3_OUTPUT_LFEON) as usize]
                    [self.lfe_on as usize];
            offset = if self.frame_type == EAC3_FRAME_TYPE_DEPENDENT {
                AC3_MAX_CHANNELS
            } else {
                0
            };
            let mut output = [OutPtr::output(0); AC3_MAX_CHANNELS];
            for ch in 0..AC3_MAX_CHANNELS {
                output[ch] = OutPtr::output(ch + offset);
                self.outptr[ch] = OutPtr::output(ch + offset);
            }
            for ch in 0..self.channels {
                let cu = ch as usize;
                if ch < self.out_channels {
                    self.outptr[channel_map[cu] as usize] = OutPtr::output_buffer(cu + offset);
                }
            }
            for blk in 0..self.num_blocks {
                if err == 0 {
                    let ret = self.decode_audio_block(blk, offset as i32, &mut gbc);
                    if ret != 0 {
                        err = 1;
                    }
                }
                if err != 0 {
                    for ch in 0..self.out_channels {
                        let cu = ch as usize;
                        self.copy_outptr_to_output_buffer(
                            output[cu],
                            cu + offset,
                            blk as usize * AC3_BLOCK_SIZE,
                            AC3_BLOCK_SIZE,
                        );
                    }
                }
                for ch in 0..self.out_channels {
                    let cu = ch as usize;
                    output[cu] = self.outptr[channel_map[cu] as usize];
                }
                for ch in 0..self.out_channels {
                    let cu = ch as usize;
                    if ch == 0 || channel_map[cu] != 0 {
                        self.outptr[channel_map[cu] as usize].advance(AC3_BLOCK_SIZE);
                    }
                }
            }

            /* keep last block for error concealment in next frame */
            for ch in 0..self.out_channels {
                let cu = ch as usize;
                let src = output[cu];
                let dst_plane = cu + offset;
                for i in 0..AC3_BLOCK_SIZE {
                    let v = if src.buf == 0 {
                        self.output[src.plane][src.off + i]
                    } else {
                        self.output_buffer[src.plane][src.off + i]
                    };
                    self.output[dst_plane][i] = v;
                }
            }

            /* check if there is dependent frame */
            if buf_size > self.frame_size {
                if buf_size - self.frame_size <= 16 {
                    skip = buf_size - self.frame_size;
                    break 'dependent_frame;
                }

                let gbc2 = match init_get_bits8_checked(
                    &input_buffer[buf_off + self.frame_size as usize..],
                    buf_size - self.frame_size,
                ) {
                    Ok(g) => g,
                    Err(e) => return (e, false),
                };
                let mut gbc2 = gbc2;
                let mut hdr = AC3HeaderInfo::default();
                let err2 = ff_ac3_parse_header(&mut gbc2, &mut hdr);
                if err2 != 0 {
                    return (err2, false);
                }

                if hdr.frame_type as i32 == EAC3_FRAME_TYPE_DEPENDENT {
                    if hdr.num_blocks != self.num_blocks
                        || self.sample_rate_ctx != hdr.sample_rate as i32
                    {
                        // Ignoring non-compatible dependent frame.
                    } else {
                        buf_off += self.frame_size as usize;
                        buf_size -= self.frame_size;
                        self.prev_output_mode = self.output_mode;
                        self.prev_bit_rate = self.bit_rate_ctx;
                        got_independent_frame = true;
                        continue 'dependent_frame;
                    }
                }
            }
            break 'dependent_frame;
        }

        // skip:
        let decode_error_flags = if err != 0 {
            FF_DECODE_ERROR_INVALID_BITSTREAM
        } else {
            0
        };

        /* if frame is ok, set audio parameters */
        if err == 0 {
            self.sample_rate = self.sample_rate_ctx;
            self.bit_rate = self.bit_rate_ctx + self.prev_bit_rate;
            self.profile = if self.eac3_extension_type_a == 1 {
                AV_PROFILE_EAC3_DDP_ATMOS
            } else {
                AV_PROFILE_UNKNOWN
            };
        }

        if self.sample_rate == 0 {
            return (AVERROR_INVALIDDATA, false);
        }

        let mut extended_channel_map = [0u8; EAC3_MAX_CHANNELS];
        for ch in 0..EAC3_MAX_CHANNELS {
            extended_channel_map[ch] = ch as u8;
        }

        if self.frame_type == EAC3_FRAME_TYPE_DEPENDENT {
            let mut ich_layout =
                CHANNEL_LAYOUT_TAB[(self.prev_output_mode & !AC3_OUTPUT_LFEON) as usize];
            let channel_map_size = CHANNELS_TAB
                [(self.output_mode & !AC3_OUTPUT_LFEON) as usize] as i32
                + self.lfe_on;
            let mut channel_layout;
            let mut extend = 0i32;

            if (self.prev_output_mode & AC3_OUTPUT_LFEON) != 0 {
                ich_layout |= AV_CH_LOW_FREQUENCY;
            }

            channel_layout = ich_layout;
            for ch in 0..16i32 {
                if self.channel_map & (1 << (EAC3_MAX_CHANNELS as i32 - ch - 1)) != 0 {
                    channel_layout |= CUSTOM_CHANNEL_MAP_LOCATIONS[ch as usize][1];
                }
            }
            if channel_layout.count_ones() > EAC3_MAX_CHANNELS as u32 {
                return (AVERROR_INVALIDDATA, false);
            }

            self.ch_layout = AVChannelLayout::from_mask(channel_layout).unwrap_or_default();

            'outer: for ch in 0..EAC3_MAX_CHANNELS as i32 {
                if self.channel_map & (1 << (EAC3_MAX_CHANNELS as i32 - ch - 1)) == 0 {
                    continue;
                }
                if CUSTOM_CHANNEL_MAP_LOCATIONS[ch as usize][0] != 0 {
                    let index = self.ch_layout.index_from_channel(
                        CUSTOM_CHANNEL_MAP_LOCATIONS[ch as usize][1].trailing_zeros() as i32,
                    );
                    if index < 0 {
                        return (AVERROR_INVALIDDATA, false);
                    }
                    if extend >= channel_map_size {
                        break 'outer;
                    }
                    extended_channel_map[index as usize] =
                        (offset as i32 + channel_map[extend as usize] as i32) as u8;
                    extend += 1;
                } else {
                    for i in 0..64 {
                        if (1u64 << i) & CUSTOM_CHANNEL_MAP_LOCATIONS[ch as usize][1] != 0 {
                            let index = self.ch_layout.index_from_channel(i as i32);
                            if index < 0 {
                                return (AVERROR_INVALIDDATA, false);
                            }
                            if extend >= channel_map_size {
                                break;
                            }
                            extended_channel_map[index as usize] =
                                (offset as i32 + channel_map[extend as usize] as i32) as u8;
                            extend += 1;
                        }
                    }
                }
            }

            ac3_downmix_layout(self);
        }

        /* get output buffer */
        let nb_samples = self.num_blocks * AC3_BLOCK_SIZE as i32;
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = nb_samples;
        frame.sample_rate = self.sample_rate;
        frame.ch_layout = self.ch_layout.clone();
        frame.channels = frame.ch_layout.nb_channels;
        frame.channel_layout = mask;
        frame.decode_error_flags = decode_error_flags;
        frame.time_base = rustmpeg_util::rational::AVRational::new(1, self.sample_rate.max(1));

        let n = nb_samples as usize;
        for ch in 0..frame.ch_layout.nb_channels.max(0) as usize {
            let map = extended_channel_map[ch] as usize;
            let bytes: Vec<u8> = self.output_buffer[map][..n]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            if ch < AV_NUM_DATA_POINTERS {
                frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[ch] = bytes.len() as i32;
            } else {
                frame.extended_data_offset.push(0);
                frame.extended_buf.push(AVBuffer::from_bytes(&bytes));
            }
        }

        /* AVMatrixEncoding side data */
        let mut matrix_encoding = AV_MATRIX_ENCODING_NONE;
        if self.channel_mode == AC3_CHMODE_STEREO
            && self.channel_mode == (self.output_mode & !AC3_OUTPUT_LFEON)
        {
            if self.dolby_surround_mode == AC3_DSURMOD_ON {
                matrix_encoding = AV_MATRIX_ENCODING_DOLBY;
            } else if self.dolby_headphone_mode == AC3_DHEADPHONMOD_ON {
                matrix_encoding = AV_MATRIX_ENCODING_DOLBYHEADPHONE;
            }
        } else if self.channel_mode >= AC3_CHMODE_2F2R
            && self.channel_mode == (self.output_mode & !AC3_OUTPUT_LFEON)
        {
            match self.dolby_surround_ex_mode {
                AC3_DSUREXMOD_ON => matrix_encoding = AV_MATRIX_ENCODING_DOLBYEX,
                AC3_DSUREXMOD_PLIIZ => matrix_encoding = AV_MATRIX_ENCODING_DPLIIZ,
                _ => {}
            }
        }
        if matrix_encoding != AV_MATRIX_ENCODING_NONE {
            if let Some(sd) = rustmpeg_util::side_data::av_frame_side_data_new(
                &mut frame.side_data,
                frame_side_data::MATRIXENCODING,
                4,
                rustmpeg_util::side_data::AV_FRAME_SIDE_DATA_FLAG_UNIQUE,
            ) {
                sd.buf.make_mut()[..4].copy_from_slice(&matrix_encoding.to_ne_bytes());
            }
        }

        /* AVDownmixInfo side data */
        if self.channel_mode > AC3_CHMODE_STEREO
            && (self.output_mode & !AC3_OUTPUT_LFEON) > AC3_CHMODE_STEREO
        {
            if let Some(sd) = av_downmix_info_update_side_data(&mut frame) {
                let mut info = AVDownmixInfo::default();
                info.preferred_downmix_type = match self.preferred_downmix {
                    AC3_DMIXMOD_LTRT => downmix_type::LTRT,
                    AC3_DMIXMOD_LORO => downmix_type::LORO,
                    AC3_DMIXMOD_DPLII => downmix_type::DPLII,
                    _ => downmix_type::UNKNOWN,
                };
                info.center_mix_level = f64::from(GAIN_LEVELS[self.center_mix_level as usize]);
                info.center_mix_level_ltrt =
                    f64::from(GAIN_LEVELS[self.center_mix_level_ltrt as usize]);
                info.surround_mix_level = f64::from(GAIN_LEVELS[self.surround_mix_level as usize]);
                info.surround_mix_level_ltrt =
                    f64::from(GAIN_LEVELS[self.surround_mix_level_ltrt as usize]);
                info.lfe_mix_level = if self.lfe_mix_level_exists != 0 {
                    f64::from(GAIN_LEVELS_LFE[self.lfe_mix_level as usize])
                } else {
                    0.0 // -inf dB
                };
                info.write_to(sd.buf.make_mut());
            } else {
                return (averror(12), false); // AVERROR(ENOMEM)
            }
        }

        let consumed = if self.superframe_size == 0 {
            full_buf_size.min(self.frame_size + skip)
        } else {
            full_buf_size.min(self.superframe_size + skip)
        };
        self.pending_frame = Some(frame);
        (consumed, true)
    }
}

// ===========================================================================
// Public decoders (ff_ac3_decoder / ff_eac3_decoder)
// ===========================================================================

/// `ff_ac3_decoder` (`AV_CODEC_ID_AC3`). The float AC-3/E-AC-3 decoder body
/// is shared with [`Eac3Decoder`] exactly like the C `ac3_decode_frame`.
pub struct Ac3Decoder {
    /// The `AC3DecodeContext` (public so oracle tests can inspect state and
    /// call the literal C functions directly). Heap-allocated: the context is
    /// ~220 KB (the `pre_mantissa`/`output_buffer`/`delay` arrays), which would
    /// overflow the default test-thread stack if stored inline.
    pub s: Box<AC3DecodeContext>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    is_eac3: bool,
}

impl Ac3Decoder {
    /// `ff_ac3_decoder` instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: Box::new(AC3DecodeContext::new().expect("ac3 decode init")),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            is_eac3: false,
        }
    }

    /// `ff_eac3_decoder` instance (same body, E-AC-3 codec id).
    #[must_use]
    pub fn new_eac3() -> Self {
        let mut d = Self::new();
        d.is_eac3 = true;
        d
    }

    /// Decode one packet (one AC-3/E-AC-3 frame). Returns the produced frame
    /// (if any). Negative return is an error code.
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let (consumed, got) = self.s.ac3_decode_frame(data);
        if consumed < 0 {
            return Err(consumed);
        }
        if got {
            Ok(self.s.pending_frame.take())
        } else {
            Ok(None)
        }
    }

    /// Direct access to the literal `ac3_decode_frame()` (returns
    /// `(consumed, got_frame)`; the frame is left in `self.s.pending_frame`).
    pub fn ac3_decode_frame(&mut self, data: &[u8]) -> (i32, bool) {
        self.s.ac3_decode_frame(data)
    }
}

impl Default for Ac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for Ac3Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.opened = true;
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&rustmpeg_util::AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let (consumed, got) = self.s.ac3_decode_frame(pkt.data());
                if consumed < 0 {
                    return Err(consumed);
                }
                if got {
                    if let Some(f) = self.s.pending_frame.take() {
                        self.queue.push_back(f);
                    }
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.s.ac3_decode_flush();
    }

    fn codec_id(&self) -> i32 {
        if self.is_eac3 {
            AV_CODEC_ID_EAC3
        } else {
            AV_CODEC_ID_AC3
        }
    }

    fn name(&self) -> &'static str {
        if self.is_eac3 {
            "eac3"
        } else {
            "ac3"
        }
    }
}

/// `ff_eac3_decoder` (`AV_CODEC_ID_EAC3`).
pub struct Eac3Decoder(Ac3Decoder);

impl Eac3Decoder {
    /// `ff_eac3_decoder` instance.
    #[must_use]
    pub fn new() -> Self {
        Self(Ac3Decoder::new_eac3())
    }
}

impl Default for Eac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for Eac3Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.0.open(par)
    }

    fn send_packet(&mut self, packet: Option<&rustmpeg_util::AVPacket>) -> Result<(), i32> {
        self.0.send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.0.receive_frame()
    }

    fn flush(&mut self) {
        self.0.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_EAC3
    }

    fn name(&self) -> &'static str {
        "eac3"
    }
}

// ===========================================================================
// Unit tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn hexdec(s: &str) -> Vec<u8> {
        let s = s.as_bytes();
        let mut out = Vec::with_capacity(s.len() / 2);
        let mut i = 0;
        while i + 1 < s.len() {
            let hi = (s[i] as char).to_digit(16).unwrap() as u8;
            let lo = (s[i + 1] as char).to_digit(16).unwrap() as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        out
    }

    #[test]
    fn kbd_window_matches_ffmpeg() {
        let mut w = [0f32; 256];
        kbd_window_init(&mut w, 5.0, 256);
        // Exact bit patterns from ff_kbd_window_init(5.0, 256) (C reference).
        assert_eq!(w[0].to_bits(), 0x390e_9922);
        assert_eq!(w[1].to_bits(), 0x397f_bf9c);
        assert_eq!(w[128].to_bits(), 0x3f36_24a4);
        assert_eq!(w[255].to_bits(), 0x3f80_0000);
        for i in 1..256 {
            assert!(w[i] >= w[i - 1], "non-monotonic at {i}");
        }
    }

    #[test]
    fn find_syncword_basic() {
        let mut buf = [0u8; 32];
        buf[4] = 0x0B;
        buf[5] = 0x77;
        assert_eq!(ff_ac3_find_syncword(&buf, 32), 4);
        // byte-swapped
        let mut buf2 = [0u8; 32];
        buf2[6] = 0x77;
        buf2[7] = 0x0B;
        assert_eq!(ff_ac3_find_syncword(&buf2, 32), 6);
        // none
        let zeros = [0u8; 32];
        assert_eq!(ff_ac3_find_syncword(&zeros, 32), AVERROR_INVALIDDATA);
    }

    #[test]
    fn sym_dequant_values() {
        // SYMMETRIC_DEQUANT(code, levels) = ((code - (levels>>1)) * (1<<24)) / levels
        assert_eq!(sym_dequant(0, 7), ((0 - 3) * (1 << 24)) / 7);
        assert_eq!(BAP3_MANTISSAS[0], ((0 - 3) * (1 << 24)) / 7);
        assert_eq!(BAP3_MANTISSAS[6], ((6 - 3) * (1 << 24)) / 7);
        assert_eq!(BAP5_MANTISSAS[0], ((0 - 7) * (1 << 24)) / 15);
        assert_eq!(BAP1_MANTISSAS[0][0], ((0 - 1) * (1 << 24)) / 3);
        assert_eq!(BAP2_MANTISSAS[0][0], ((0 - 2) * (1 << 24)) / 5);
        assert_eq!(BAP4_MANTISSAS[0][0], ((0 - 5) * (1 << 24)) / 11);
    }

    #[test]
    fn ungroup_tables() {
        assert_eq!(UNGROUP_3_IN_7_TAB[0], [0, 0, 0]);
        assert_eq!(UNGROUP_3_IN_7_TAB[1], [0, 0, 1]);
        assert_eq!(UNGROUP_3_IN_7_TAB[25], [1, 0, 0]);
        assert_eq!(UNGROUP_3_IN_7_TAB[127], [5, 0, 2]);
        assert_eq!(UNGROUP_3_IN_5_TAB[31], [3, 1, 1]);
    }

    #[test]
    fn bit_alloc_calc_bap_special_case() {
        let mask = [0i16; AC3_CRITICAL_BANDS];
        let psd = [0i16; AC3_MAX_COEFS];
        let mut bap = [0xffu8; AC3_MAX_COEFS];
        ac3_bit_alloc_calc_bap(&mask, &psd, 0, 256, -960, 0, &BAP_TAB, &mut bap);
        assert!(bap.iter().all(|&b| b == 0));
    }

    #[test]
    fn downmix_5_to_2_symmetric() {
        // matrix[0] = [f, c, 0, s, 0], matrix[1] = [0, c, f, 0, s]
        let mut matrix = [[0.0f32; AC3_MAX_CHANNELS]; 2];
        matrix[0][0] = 0.5;
        matrix[0][1] = 0.5;
        matrix[0][3] = 0.5;
        matrix[1][1] = 0.5;
        matrix[1][2] = 0.5;
        matrix[1][4] = 0.5;
        let mut s: Vec<Vec<f32>> = (0..5).map(|j| vec![j as f32 + 1.0; 4]).collect();
        let mut refs: Vec<&mut [f32]> = s.iter_mut().map(|v| v.as_mut_slice()).collect();
        let r = refs.as_mut_slice();
        ac3_downmix_5_to_2_symmetric(r, &matrix, 4);
        // v0 = s0*0.5 + s1*0.5 + s3*0.5 = (1+2+4)*0.5 = 3.5
        assert_eq!(s[0][0], 3.5);
        // v1 = s1*0.5 + s2*0.5 + s4*0.5 = (2+3+5)*0.5 = 5.0
        assert_eq!(s[1][0], 5.0);
    }

    /// C-verified known-answer for `ac3_bit_alloc_calc_bap_c` (ac3dsp.c).
    #[test]
    fn bit_alloc_calc_bap_known_answer() {
        let txt = include_str!("../tests/ac3dec_float/bap_known_answer.txt");
        let mut mask = [0i16; AC3_CRITICAL_BANDS];
        let mut psd = [0i16; AC3_MAX_COEFS];
        let mut want = [[0u8; AC3_MAX_COEFS]; 3];
        for line in txt.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let vals: Vec<i32> = parts[1..].iter().map(|v| v.parse().unwrap()).collect();
            match parts[0] {
                "MASK" => {
                    for (i, &v) in vals.iter().enumerate() {
                        mask[i] = v as i16;
                    }
                }
                "PSD" => {
                    for (i, &v) in vals.iter().enumerate() {
                        psd[i] = v as i16;
                    }
                }
                "BAP" => {
                    for (i, &v) in vals.iter().enumerate() {
                        want[0][i] = v as u8;
                    }
                }
                "BAP960" => {
                    for (i, &v) in vals.iter().enumerate() {
                        want[1][i] = v as u8;
                    }
                }
                "BAP100" => {
                    for (i, &v) in vals.iter().enumerate() {
                        want[2][i] = v as u8;
                    }
                }
                _ => {}
            }
        }
        let args: [(i32, i32, i32, i32); 3] = [
            (0, 253, -450, 0x2f0),
            (40, 200, -960, 0x2f0),
            (100, 253, -100, 0x170),
        ];
        for (k, &(start, end, snr, floor)) in args.iter().enumerate() {
            let mut bap = [0xffu8; AC3_MAX_COEFS];
            ac3_bit_alloc_calc_bap(&mask, &psd, start, end, snr, floor, &BAP_TAB, &mut bap);
            assert_eq!(bap, want[k], "case {k}");
        }
    }

    /// `idct6()` known-answer vectors (C reference, eac3dec.c).
    #[test]
    fn idct6_known_answer() {
        let cases: [[i32; 6]; 4] = [
            [1, 2, 3, 4, 5, 6],
            [0, 0, 0, 0, 0, 0],
            [-1000000, 2000000, -3000000, 4000000, -5000000, 6000000],
            [8388607, -8388608, 1234567, -7654321, 999999, -999999],
        ];
        let want: [[i32; 6]; 4] = [
            [15, -14, 5, -3, 2, -1],
            [0, 0, 0, 0, 0, 0],
            [718434, -1928932, 4066904, -5789502, 14071068, -17137972],
            [-8871657, 7240107, 10801536, 4365832, 6708683, 30087141],
        ];
        for (c, case) in cases.iter().enumerate() {
            let mut v = *case;
            idct6(&mut v);
            assert_eq!(v, want[c], "case {c}");
        }
    }

    /// The flattened E-AC-3 VQ codebook offsets are the *start* row of each
    /// hebap (vq_hebap1..7 sizes 4,8,16,32,128,256,512).
    #[test]
    fn eac3_vq_offsets() {
        assert_eq!(EAC3_VQ_OFFSETS, [0, 0, 4, 12, 28, 60, 188, 444]);
        assert_eq!(EAC3_VQ_SIZES, [0, 4, 8, 16, 32, 128, 256, 512]);
        assert_eq!(EAC3_MANTISSA_VQ.len(), 956);
        assert_eq!(EAC3_MANTISSA_VQ[0], [7167, 4739, 1106, 4269, 10412, 4820]);
        assert_eq!(EAC3_MANTISSA_VQ[4], [-12073, 608, -7019, 590, 4000, 869]);
    }

    /// `av_log2_c` / `av_clip_c` edge cases (libavutil/intmath.h, common.h).
    #[test]
    fn log2_clip_edges() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(4), 2);
        assert_eq!(av_log2(0x7fff_ffff), 30);
        assert_eq!(av_log2(0x8000_0000), 31);
        assert_eq!(av_log2(0xffff_ffff), 31);
        assert_eq!(av_clip(5, 0, 10), 5);
        assert_eq!(av_clip(-5, 0, 10), 0);
        assert_eq!(av_clip(15, 0, 10), 10);
    }

    /// `ff_ac3dsp_downmix` symmetric-kernel dispatch (ac3dsp.c).
    #[test]
    fn ff_ac3dsp_downmix_dispatch() {
        let mut in_ch = 0i32;
        let mut out_ch = 0i32;
        let mut d52 = false;
        let mut d51 = false;
        let mut matrix = [[0.0f32; AC3_MAX_CHANNELS]; 2];
        matrix[0][0] = 0.5;
        matrix[0][1] = 0.5;
        matrix[0][3] = 0.5;
        matrix[1][1] = 0.5;
        matrix[1][2] = 0.5;
        matrix[1][4] = 0.5;
        let mut s5: Vec<Vec<f32>> = (0..5).map(|j| vec![j as f32 + 1.0; 2]).collect();
        let mut refs5: Vec<&mut [f32]> = s5.iter_mut().map(|v| v.as_mut_slice()).collect();
        let r5 = refs5.as_mut_slice();
        ff_ac3dsp_downmix(&mut in_ch, &mut out_ch, &mut d52, &mut d51, r5, &matrix, 2, 5, 2);
        assert!(d52);
        assert!(!d51);
        assert_eq!(s5[0][0], 3.5);
        assert_eq!(s5[1][0], 5.0);
    }

    /// Decode the real mono fixture's first frame and compare against the
    /// ffmpeg 9.1 C-path reference (bit-exact).
    #[test]
    fn ac3_decode_mono_frame() {
        let bitstream = hexdec(include_str!("../tests/ac3dec_float/ac3_mono48_96.bitstream.hex"));
        let reference: Vec<f32> = {
            let b = hexdec(include_str!("../tests/ac3dec_float/ac3_mono48_96.f32.hex"));
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut dec = Ac3Decoder::new();
        let (consumed, got) = dec.s.ac3_decode_frame(&bitstream[..384]);
        assert_eq!(consumed, 384);
        assert!(got);
        let f = dec.s.pending_frame.take().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_FLTP);
        assert_eq!(f.nb_samples, 1536);
        assert_eq!(f.sample_rate, 48000);
        assert_eq!(f.ch_layout.nb_channels, 1);
        let plane = f.plane(0);
        assert_eq!(plane.len(), 1536 * 4);
        let got: Vec<f32> = plane
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for i in 0..1536 {
            assert_eq!(got[i].to_bits(), reference[i].to_bits(), "sample {i}");
        }
    }
}

// @@APPEND@@
